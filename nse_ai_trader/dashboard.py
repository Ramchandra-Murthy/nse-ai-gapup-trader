"""Live dashboard: `python -m nse_ai_trader dashboard` then open http://localhost:8000

A tiny standard-library web server (no extra dependencies). A background thread re-runs the scanner every
`refresh` seconds and the page polls /api/scan, showing the top-N gap-ups, AI probability, live move and your
watchlist. Runs on YOUR computer so it can reach Yahoo Finance; with --synthetic it shows clearly-labelled fake data.
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd

from .config import IST, MARKET_CLOSE, MARKET_OPEN
from .scanner import Scanner
from .technical_scanner import TechnicalScanner
from .watchlist import Watchlist

log = logging.getLogger(__name__)


def market_status(now: datetime) -> str:
    if now.weekday() >= 5:
        return "closed (weekend)"
    t = now.time()
    if t < MARKET_OPEN:
        return "pre-open"
    if t <= MARKET_CLOSE:
        return "open"
    return "closed"


def _records(df: pd.DataFrame) -> list[dict]:
    return [] if df is None or df.empty else json.loads(df.to_json(orient="records"))


class DashboardState:
    def __init__(self, cfg, provider, model, universe, now_fn, demo: bool, refresh: int):
        self.cfg, self.provider, self.universe, self.now_fn = cfg, provider, universe, now_fn
        self.scanner = Scanner(provider, model, cfg)
        self.technical_scanner = TechnicalScanner(provider, cfg.exchange)
        self.watchlist = Watchlist(cfg.watchlist_path)
        self.demo, self.refresh = demo, refresh
        self.lock = threading.Lock()
        self.payload: dict = {"status": "loading", "rows": [], "watchlist": [], "technical_rows": []}
        self._first = True

    def refresh_once(self) -> None:
        now = self.now_fn()
        errors = []
        scan = pd.DataFrame()
        technical = pd.DataFrame()
        wl = pd.DataFrame()
        added = []
        try:
            scan = self.scanner.scan(self.universe, now=now, refresh=self._first)
        except Exception as exc:
            log.exception("gap-up scan failed")
            errors.append(f"Gap-up scan: {type(exc).__name__}: {exc}")
        try:
            technical = self.technical_scanner.scan(self.universe, force_history=self._first)
        except Exception as exc:
            log.exception("technical scan failed")
            errors.append(f"Technical scan: {type(exc).__name__}: {exc}")
        self._first = False
        try:
            self.watchlist = Watchlist(self.cfg.watchlist_path)
            added = self.watchlist.auto_add(scan) if len(scan) else []
            wl = self.watchlist.refresh(self.provider, now.date()) if self.watchlist.items else pd.DataFrame()
        except Exception as exc:
            log.exception("watchlist refresh failed")
            errors.append(f"Watchlist: {type(exc).__name__}: {exc}")
        payload = {
            "status": "error" if errors and technical.empty else "ok",
            "rows": _records(scan),
            "watchlist": _records(wl),
            "technical_rows": _records(technical),
            "technical_count": len(technical),
            "auto_added": added,
            "error": " | ".join(errors) if errors else None,
        }
        payload.update(asof=now.strftime("%Y-%m-%d %H:%M:%S IST"), market=market_status(now), demo=self.demo,
                       provider=self.provider.name, symbols=len(self.universe), refresh=self.refresh,
                       model="trained" if self.scanner.model is not None else "none (gap+volume ranking only)",
                       top_n=self.cfg.top_n, technical_history_refresh_seconds=self.technical_scanner.history_ttl)
        with self.lock:
            self.payload = payload

    def loop(self, stop: threading.Event) -> None:
        while not stop.is_set():
            self.refresh_once()
            stop.wait(self.refresh)

    def snapshot(self) -> dict:
        with self.lock:
            return self.payload


def _handler(state: DashboardState):
    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            path = self.path.split("?")[0]
            if path == "/api/scan":
                self._send(200, json.dumps(state.snapshot()).encode(), "application/json")
            elif path in ("/", "/index.html"):
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, *a):  # quiet
            pass

    return H


def serve(state: DashboardState, host: str = "127.0.0.1", port: int = 8000) -> None:
    stop = threading.Event()
    threading.Thread(target=state.loop, args=(stop,), daemon=True).start()
    srv = ThreadingHTTPServer((host, port), _handler(state))
    print(f"Dashboard running at http://{'localhost' if host == '127.0.0.1' else host}:{port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        srv.server_close()


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>NSE AI Gap-up Scanner</title>
<style>
:root{--bg:#fff;--fg:#14161a;--mut:#6b7280;--line:#e5e7eb;--hd:#f3f4f6;--up:#0a7d3b;--dn:#c0262d;--warn:#fff3cd;--warnfg:#664d03;--pill:#e5e7eb}
@media(prefers-color-scheme:dark){:root{--bg:#14161a;--fg:#e8e8e8;--mut:#9aa1ad;--line:#2b2f36;--hd:#1f2227;--up:#3ecf7a;--dn:#ff6b72;--warn:#4a3b0a;--warnfg:#ffe08a;--pill:#2b2f36}}
*{box-sizing:border-box}body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,-apple-system,Segoe UI,sans-serif}
h1{font-size:18px;margin:0}h2{font-size:15px;margin:22px 0 8px}
.top{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin-bottom:10px}
.pill{background:var(--pill);border-radius:999px;padding:2px 10px;font-size:12px}.pill.open{background:#d1f0dc;color:#0a5c2b}
.mut{color:var(--mut);font-size:12px}.warn{background:var(--warn);color:var(--warnfg);padding:8px 10px;border-radius:6px;margin:8px 0}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:640px}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th{background:var(--hd);font-weight:600;position:sticky;top:0}
td.l,th.l{text-align:left}.sym{font-weight:600}.up{color:var(--up)}.dn{color:var(--dn)}
.b{padding:1px 8px;border-radius:10px;font-size:12px;background:var(--pill)}.b.sig{background:#d1f0dc;color:#0a5c2b}
</style></head><body>
<div class="top"><h1>AI Gap-up Scanner</h1><span id="mkt" class="pill">…</span><span id="asof" class="mut"></span>
<span id="next" class="mut"></span></div>
<div id="demo" class="warn" style="display:none">DEMO DATA: fake symbols generated offline. Not a market view.</div>
<div id="err" class="warn" style="display:none"></div>
<div class="mut" id="meta"></div>
<h2>Technical market scan</h2>
<div class="mut" id="techmeta">Technical score is a rules-based composite, not a trained ML prediction. Sector is unclassified where no sector master is available.</div>
<div class="scroll"><table id="tech"><thead><tr><th class="l">Symbol</th><th>Exchange</th><th class="l">Sector</th><th>Price</th><th>Avg Turnover (₹)</th><th>Trend</th><th>RSI</th><th>MACD</th><th>ATR</th><th>AI Score*</th><th>Confidence</th><th>Risk</th><th>Recommendation</th></tr></thead><tbody></tbody></table></div>
<h2>AI gap-up scanner (separate model)</h2>
<div class="scroll"><table id="t"><thead><tr><th>#</th><th class="l">Symbol</th><th>Price</th><th>Gap</th><th>Live vs prev close</th><th>Since open</th><th>AI prob</th><th>Rel. volume</th><th>Flag</th></tr></thead><tbody></tbody></table></div>
<h2>Watchlist</h2>
<div class="scroll"><table id="w"><thead><tr><th class="l">Symbol</th><th>Last</th><th>Day</th><th>Since added</th><th class="l">Added</th><th class="l">Why</th></tr></thead><tbody></tbody></table></div>
<p class="mut">* AI Score in the technical table is a transparent rules-based technical composite (trend 30, MACD 20, RSI 20, momentum 15, liquidity 15); it is not the trained gap-up model. Confidence is the percentage of four technical checks aligned. Risk uses ATR as a percentage of price. Recommendation thresholds: 80+ STRONG BUY, 65+ BUY, 45+ HOLD, 25+ SELL, below 25 STRONG SELL. Sector remains Unclassified until a reliable sector master is added.
<br>Rank in the separate gap-up table = 50% model probability + 30% gap size + 20% volume. FLAG = probability above threshold and passes the cost check. Research tool, not investment advice; data from Yahoo Finance can be delayed.</p>
<script>
const f=(v,d=2)=>v==null||isNaN(v)?'–':Number(v).toFixed(d);
const money=v=>v==null||isNaN(v)?'–':Number(v).toLocaleString('en-IN',{maximumFractionDigits:0});
const pct=v=>v==null||isNaN(v)?'<td>–</td>':`<td class="${v>=0?'up':'dn'}">${v>=0?'+':''}${Number(v).toFixed(2)}%</td>`;
let DEMO=false;const sym=s=>(DEMO?'DEMO\u00b7':'')+String(s).replace(/\.(NS|BO)$/,'');
let refresh=60,last=0;
async function load(){
 try{const r=await fetch('/api/scan');const d=await r.json();refresh=d.refresh||60;last=Date.now();DEMO=!!d.demo;
  const m=document.getElementById('mkt');m.textContent='Market '+d.market;m.className='pill'+(d.market==='open'?' open':'');
  document.getElementById('asof').textContent='as of '+d.asof;
  document.getElementById('demo').style.display=d.demo?'block':'none';
  const e=document.getElementById('err');e.style.display=d.error?'block':'none';e.textContent=d.error||'';
  document.getElementById('techmeta').textContent=`${d.technical_count||0} technical candidates · daily indicators cached for ${Math.round((d.technical_history_refresh_seconds||900)/60)} minutes · live quote refresh follows the ${refresh}s scan`;
  document.querySelector('#tech tbody').innerHTML=d.technical_rows&&d.technical_rows.length?d.technical_rows.map(r=>`<tr><td class=\"l sym\">${sym(r.Symbol)}</td><td>${r.Exchange}</td><td class=\"l\">${r.Sector}</td><td>${f(r.Price)}</td><td>${money(r['Avg Turnover (₹)'])}</td><td class=\"${r.Trend==='Bullish'?'up':r.Trend==='Bearish'?'dn':''}\">${r.Trend}</td><td>${f(r.RSI)}</td><td>${f(r.MACD)}</td><td>${f(r.ATR)}</td><td>${r['AI Score']}</td><td>${r.Confidence}%</td><td>${r.Risk}</td><td>${r.Recommendation}</td></tr>`).join(''):'<tr><td colspan=\"13\" class=\"l mut\">No technical rows available yet. Check data source and universe.</td></tr>';
  document.getElementById('meta').textContent=`${d.symbols} symbols · source: ${d.provider} · model: ${d.model} · showing top ${d.top_n}`+(d.status==='loading'?' · first scan loading history, please wait…':'');
  document.querySelector('#t tbody').innerHTML=d.rows.length?d.rows.map(r=>`<tr><td>${r.rank}</td><td class="l sym">${sym(r.symbol)}</td><td>${f(r.price)}</td>${pct(r.gap_pct)}${pct(r.live_pct)}${pct(r.since_open_pct)}<td>${f(r.prob)}</td><td>${f(r.rvol_live)}x</td><td><span class="b ${r.signal?'sig':''}">${r.signal?'SIGNAL':'watch'}</span></td></tr>`).join(''):'<tr><td colspan="9" class="l mut">No candidates yet (market not open, or still loading).</td></tr>';
  document.querySelector('#w tbody').innerHTML=d.watchlist.length?d.watchlist.map(r=>`<tr><td class="l sym">${sym(r.symbol)}</td><td>${f(r.last)}</td>${pct(r['day_%'])}${pct(r['since_added_%'])}<td class="l">${r.added}</td><td class="l mut">${r.reason}</td></tr>`).join(''):'<tr><td colspan="6" class="l mut">Empty. Flagged signals are added automatically.</td></tr>';
 }catch(x){document.getElementById('err').style.display='block';document.getElementById('err').textContent='Cannot reach the dashboard server: '+x}
}
setInterval(()=>{const s=Math.max(0,Math.round(refresh-(Date.now()-last)/1000));document.getElementById('next').textContent='next update ~'+s+'s'},1000);
load();setInterval(load,15000);
</script></body></html>
"""
