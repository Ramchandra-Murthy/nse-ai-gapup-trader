"""Live dashboard (whole market): `python -m nse_ai_trader dashboard` then open http://localhost:8000

A tiny standard-library web server (no extra dependencies). A background thread re-runs the scanner every
`refresh` seconds and the page polls /api/scan, showing the top-N gap-ups, AI probability, live move and your
watchlist. Runs on YOUR computer so it can reach Yahoo Finance; with --synthetic it shows clearly-labelled fake data.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd

from .config import IST, MARKET_CLOSE, MARKET_OPEN
from .intraday import IntradayDesk
from .recorder import SnapshotRecorder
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


def model_quality(model) -> dict:
    """Plain-language label so nobody over-trusts the AI column. Uses the hold-out numbers saved by `train`."""
    if model is None:
        return {"level": "none", "text": "No model trained: the AI probability column is empty (run train)."}
    h = getattr(model, "holdout", None) or {}
    auc = h.get("auc")
    if auc is None or auc != auc:
        return {"level": "unverified", "text": "AI model quality is unverified: re-run train to measure it."}
    level = "weak" if auc < 0.55 else "modest" if auc < 0.60 else "decent"
    top, allg = h.get("avg_ret_top_by_prob_%"), h.get("avg_ret_all_gapups_%")
    extra = (f" Its top-ranked gap-ups returned {top:+.2f}% open-to-close vs {allg:+.2f}% for all gap-ups."
             if top is not None and allg is not None else "")
    tail = (" Do not trade on the AI column; use this page as a screener." if level == "weak"
            else " Confirm with `backtest` before relying on it.")
    return {"level": level, "auc": round(float(auc), 3),
            "text": f"AI model quality: {level.upper()} (hold-out AUC {auc:.2f}; 0.50 = coin flip).{extra}{tail}"}


def _records(df: pd.DataFrame) -> list[dict]:
    return [] if df is None or df.empty else json.loads(df.round(3).to_json(orient="records"))


class DashboardState:
    """Each cycle (default 30 s): re-fetch the HOT set (biggest movers + watchlist) and the next rotating SLICE of
    the rest of the market, then re-evaluate everything vectorised. Yahoo cannot serve ~4,500 stocks in 30 s, so
    movers stay fresh every cycle and the whole market refreshes every few minutes (the page shows coverage)."""

    def __init__(self, cfg, provider, model, universe, now_fn, demo: bool, refresh: int | None = None, meta=None):
        self.cfg, self.provider, self.universe, self.now_fn = cfg, provider, universe, now_fn
        self.scanner = Scanner(provider, model, cfg)
        self.technical_scanner = TechnicalScanner(history_ttl=900)
        self._technical_ready = False
        self.watchlist = Watchlist(cfg.watchlist_path)
        self.demo, self.refresh = demo, int(refresh or cfg.refresh_seconds)
        self.meta = meta or {}
        self.lock = threading.Lock()
        self.cur = pd.DataFrame(columns=["open", "high", "low", "last", "volume"], dtype=float)
        self.full = pd.DataFrame()
        self.ptr = 0
        self.cycle = 0
        self.payload: dict = {"status": "loading", "phase": "starting", "all": [], "top": [], "watchlist": []}
        self._base_ready = False
        self.live_universe: list[str] = []
        self.recorder = SnapshotRecorder(cfg)
        self.desk = IntradayDesk(cfg, provider)
        self.recorded_today = 0
        self.fetched: dict[str, datetime] = {}          # when each symbol's quote was last downloaded

    # ------------------------------------------------------------------ helpers
    def _pick(self) -> tuple[list[str], int]:
        hot: list[str] = []
        if len(self.full):
            hot = self.full.sort_values("live_pct", ascending=False).index[: self.cfg.hot_size].tolist()
        hot += [s for s in self.watchlist.items if s not in hot]
        uni = self.live_universe or self.universe
        n, k = len(uni), self.cfg.slice_size
        idx = [(self.ptr + i) % n for i in range(min(k, n))]
        self.ptr = (self.ptr + k) % n
        rot = [uni[i] for i in idx]
        seen, out = set(), []
        for s in hot + rot:
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out, len(hot)

    def _name(self, sym: str) -> tuple[str, str]:
        m = self.meta.get(sym)
        return (m["name"], m["exchange"]) if m else ("", "BSE" if sym.endswith(".BO") else "NSE")

    def _set(self, **kw) -> None:
        with self.lock:
            self.payload = {**self.payload, **kw}

    # ------------------------------------------------------------------ one cycle
    def refresh_once(self) -> None:
        t0 = time.time()
        now = self.now_fn()
        try:
            if not self._base_ready:
                self._set(status="loading", phase="downloading price history (first run only - can take 10-30 min "
                          "for the whole market; cached afterwards)")
            base = self.scanner.base(self.universe, now.date())
            if not self._base_ready:
                self.live_universe = [s for s in self.universe if s in base.index]
                dead = len(self.universe) - len(self.live_universe)
                print(f"Universe: {len(self.universe)} symbols, {len(self.live_universe)} with usable history"
                      + (f"; {dead} skipped (renamed, delisted, or too new) and will not be retried" if dead else ""))
            self._base_ready = True
            self._set(phase="fetching live prices")
            syms, n_hot = self._pick()
            new = self.scanner.fetch_current(syms, now.date())
            for s_ in new.index:
                self.fetched[s_] = now
            self.cur = pd.concat([self.cur.drop(index=new.index.intersection(self.cur.index)), new])
            self.full = self.scanner.evaluate(base, self.cur, now)
            top = self.scanner.rank(self.full)
            technical_error = None
            try:
                technical = self.technical_scanner.scan(
                    self.scanner.history_data, self.full, now,
                    force_history=not self._technical_ready,
                )
                self._technical_ready = True
            except Exception as exc:
                log.exception("technical scan failed")
                technical = pd.DataFrame()
                technical_error = f"{type(exc).__name__}: {exc}"
            if self.cfg.record_snapshots and market_status(now) == "open" and len(new):
                fresh = self.full.loc[self.full.index.intersection(new.index)]
                self.recorded_today += self.recorder.write(now, fresh)
            try:
                intraday = self.desk.update(self.full, now, force=self.demo)
            except Exception as exc:
                log.exception("intraday desk failed")
                intraday = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            self.watchlist = Watchlist(self.cfg.watchlist_path)
            added = self.watchlist.auto_add(top) if len(top) else []
            wl = self.watchlist.refresh_from(self.full) if self.watchlist.items else pd.DataFrame()
            rows = []
            if len(self.full):
                f = self.full
                for sym, r in zip(f.index, f[["open", "price", "prev_close", "gap_pct", "live_pct", "since_open_pct",
                                              "volume", "rvol_live", "prob", "liquid"]].itertuples(index=False)):
                    name, exch = self._name(sym)
                    rows.append({"s": sym, "n": name, "x": exch, "op": r.open, "p": r.price, "pc": r.prev_close,
                                 "g": r.gap_pct,
                                 "l": r.live_pct, "o": r.since_open_pct, "v": r.volume, "r": r.rvol_live,
                                 "pr": r.prob, "lq": bool(r.liquid),
                                 "qa": (round((now - self.fetched[sym]).total_seconds())
                                        if sym in self.fetched else None)})
            payload = {"status": "ok", "phase": "", "error": None, "all": _clean(rows), "top": _records(top),
                       "watchlist": _records(wl), "technical_rows": _records(technical),
                       "technical_count": int(len(technical)), "technical_error": technical_error, "intraday": intraday,
                       "auto_added": added, "loaded": int(len(self.full)),
                       "no_history": int(len(self.universe) - len(base)),
                       "hot": n_hot, "fetched": len(syms),
                       "recorded_today": self.recorded_today}
        except Exception as exc:  # keep serving; show the problem on the page
            log.exception("scan failed")
            payload = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        self.cycle += 1
        payload.update(asof=now.strftime("%Y-%m-%d %H:%M:%S IST"), market=market_status(now), demo=self.demo,
                       provider=self.provider.name, symbols=len(self.universe), refresh=self.refresh,
                       cycle=self.cycle, cycle_s=round(time.time() - t0, 1),
                       model="trained" if self.scanner.model is not None else "none (gap+volume ranking only)",
                       top_n=self.cfg.top_n, quality=model_quality(self.scanner.model))
        self._set(**payload)

    def loop(self, stop: threading.Event) -> None:
        while not stop.is_set():
            t = time.time()
            self.refresh_once()
            stop.wait(max(0.0, self.refresh - (time.time() - t)))

    def snapshot(self) -> dict:
        with self.lock:
            return self.payload


CSV_COLUMNS = [("s", "symbol"), ("n", "company"), ("x", "exchange"), ("op", "open_price"), ("p", "current_price"),
               ("pc", "prev_close"), ("g", "gap_pct"), ("l", "live_pct_vs_prev_close"), ("o", "since_open_pct"),
               ("v", "volume"), ("r", "rel_volume"), ("pr", "ai_prob"), ("lq", "liquid"),
               ("qa", "quote_age_s")]


def all_stocks_csv(payload: dict) -> str:
    """Every loaded stock as CSV (open + current price included), biggest live % gain first."""
    import csv
    import io

    rows = sorted(payload.get("all") or [], key=lambda r: (r.get("l") is None, -(r.get("l") or 0)))
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([h for _, h in CSV_COLUMNS] + ["as_of"])
    for r in rows:
        vals = ["" if r.get(k) is None else (str(r[k]).lower() if isinstance(r[k], bool) else r[k])
                for k, _ in CSV_COLUMNS]
        w.writerow(vals + [payload.get("asof", "")])
    return buf.getvalue()


def _clean(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if isinstance(v, float):
                d[k] = None if v != v or v in (float("inf"), float("-inf")) else round(v, 3)
            else:
                d[k] = v
        out.append(d)
    return out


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
            elif path == "/download/all.csv":
                snap = state.snapshot()
                stamp = str(snap.get("asof", "")).replace(" IST", "").replace(":", "").replace(" ", "_")
                body = ("﻿" + all_stocks_csv(snap)).encode("utf-8")   # BOM so Excel reads UTF-8 names
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="all_stocks_{stamp or "latest"}.csv"')
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/download/desk.csv":
                body = ("\ufeff" + state.desk.setups_csv()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="day_trade_desk_now.csv"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/download/journal.csv":
                body = ("\ufeff" + state.desk.journal_csv()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="paper_trade_journal.csv"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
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
<meta name="viewport" content="width=device-width,initial-scale=1"><title>NSE + BSE AI Scanner</title>
<style>
:root{--bg:#fff;--fg:#14161a;--mut:#6b7280;--line:#e5e7eb;--hd:#f3f4f6;--up:#0a7d3b;--dn:#c0262d;--warn:#fff3cd;--warnfg:#664d03;--pill:#e5e7eb;--sig:#d1f0dc;--sigfg:#0a5c2b;--inp:#fff}
@media(prefers-color-scheme:dark){:root{--bg:#14161a;--fg:#e8e8e8;--mut:#9aa1ad;--line:#2b2f36;--hd:#1f2227;--up:#3ecf7a;--dn:#ff6b72;--warn:#4a3b0a;--warnfg:#ffe08a;--pill:#2b2f36;--sig:#12351f;--sigfg:#7be0a4;--inp:#1b1e23}}
*{box-sizing:border-box}body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,-apple-system,Segoe UI,sans-serif}
h1{font-size:18px;margin:0}h2{font-size:15px;margin:22px 0 6px}
.top{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin-bottom:8px}
.pill{background:var(--pill);border-radius:999px;padding:2px 10px;font-size:12px}.pill.open{background:var(--sig);color:var(--sigfg)}
.mut{color:var(--mut);font-size:12px}.warn{background:var(--warn);color:var(--warnfg);padding:8px 10px;border-radius:6px;margin:8px 0}
.scroll{overflow-x:auto;max-height:70vh;overflow-y:auto;border:1px solid var(--line);border-radius:6px}
table{border-collapse:collapse;width:100%;min-width:760px}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{background:var(--hd);font-weight:600;position:sticky;top:0;cursor:pointer;user-select:none}th.ns{cursor:default}
td.l,th.l{text-align:left}.sym{font-weight:600}.up{color:var(--up)}.dn{color:var(--dn)}
.b{padding:1px 8px;border-radius:10px;font-size:12px;background:var(--pill)}.b.sig{background:var(--sig);color:var(--sigfg)}
.ctl{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;margin:6px 0}
.ctl select,.ctl input[type=text]{background:var(--inp);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:4px 8px;font:inherit}
.dim{opacity:.55}.arrow{font-size:10px;margin-left:3px}
</style></head><body>
<div class="top"><h1>NSE + BSE AI Scanner</h1><span id="mkt" class="pill">...</span><span id="asof" class="mut"></span><span id="next" class="mut"></span></div>
<div id="demo" class="warn" style="display:none">DEMO DATA: fake prices generated offline for symbols marked DEMO. Not a market view.</div>
<div id="err" class="warn" style="display:none"></div>
<div id="load" class="warn" style="display:none"></div>
<div id="mq" class="warn" style="display:none"></div>
<div class="mut" id="meta"></div>

<h2>Day-trade desk <span class="pill" id="deskmode">PAPER</span> <span class="mut" id="deskinfo"></span></h2>
<div class="warn" id="deskwarn">Paper trading only: this page never places real orders. The ORB / VWAP rules below are NOT proven to make money; judge them on the paper record (scorecard) over 20+ days, after costs, before risking real money. Wait for a BUY to be confirmed on your own chart; never chase.</div>
<div id="desksum" class="mut"></div>
<div class="mut" style="margin:4px 0"><a href="/download/desk.csv" download>Download desk table CSV (with column headings)</a> · P&amp;L figures include estimated costs and exit slippage</div>
<div class="scroll" style="max-height:none"><table id="setups"><thead><tr><th class="l">Symbol</th><th class="l">Strategy</th><th class="l">Status</th><th>Price</th><th>Entry</th><th>Stop</th><th>Target</th><th>Qty</th><th>Max loss Rs</th><th>Costs Rs</th><th>Range hi / lo</th><th>VWAP</th><th class="l">Why</th></tr></thead><tbody></tbody></table></div>
<h3 style="font-size:14px;margin:14px 0 4px">Open paper positions</h3>
<div class="scroll" style="max-height:none"><table id="pos"><thead><tr><th class="l">Symbol</th><th class="l">Strategy</th><th>Qty</th><th>Entry</th><th>Now</th><th>Stop</th><th>Target</th><th>Open P&amp;L Rs (after est. costs)</th><th class="l">Since</th></tr></thead><tbody></tbody></table></div>
<h3 style="font-size:14px;margin:14px 0 4px">Valid setups blocked today (trade limit / halt)</h3>
<div class="scroll" style="max-height:none"><table id="blk"><thead><tr><th class="l">Symbol</th><th class="l">Strategy</th><th class="l">First blocked</th><th class="l">Signal candle</th><th>Entry</th><th>Stop</th><th>Target</th><th>Qty</th><th class="l">Why</th></tr></thead><tbody></tbody></table></div>
<h3 style="font-size:14px;margin:14px 0 4px">Closed paper trades today <a href="/download/journal.csv" download style="font-weight:400;font-size:12px">Download journal CSV (all days)</a></h3>
<div class="scroll" style="max-height:none"><table id="cl"><thead><tr><th class="l">Symbol</th><th class="l">Strategy</th><th>Qty</th><th>Entry</th><th>Exit</th><th>Net P&amp;L Rs</th><th>R</th><th class="l">Reason</th><th class="l">Exit time</th></tr></thead><tbody></tbody></table></div>

<h2>Technical market scan <span class="mut" id="techcnt"></span></h2>
<div class="mut">Daily EMA20/EMA50, RSI14, MACD, ATR14, momentum and turnover. Technical Score is a transparent rules-based score, not an AI prediction. Live prices reuse the main scanner's cached quotes.</div>
<div class="scroll"><table id="tech"><thead><tr><th class="l">Symbol</th><th>Exch</th><th>Open</th><th>Current price</th><th>Price source</th><th>Avg turnover (₹)</th><th>Trend</th><th>RSI</th><th>MACD</th><th>ATR</th><th>Technical score</th><th>Signal alignment</th><th>Risk</th><th>Momentum</th></tr></thead><tbody></tbody></table></div>

<h2>AI top picks <span class="mut">(liquid stocks only: price above Rs 20 and enough turnover; ranked by model probability, gap and volume)</span></h2>
<div class="scroll" style="max-height:none"><table id="t"><thead><tr><th>#</th><th class="l">Symbol</th><th>Open</th><th>Current price</th><th>Gap</th><th>Live vs prev close</th><th>Since open</th><th>AI prob</th><th>Rel. volume</th><th>Flag</th></tr></thead><tbody></tbody></table></div>

<h2>All stocks <span class="mut" id="cnt"></span></h2>
<div class="ctl">
 <label>Exchange <select id="ex"><option value="">All</option><option>NSE</option><option>BSE</option></select></label>
 <label>Show <select id="show"><option value="50">Top 50</option><option value="200">Top 200</option><option value="1000">Top 1000</option><option value="0" selected>All</option></select></label>
 <label>Search <input type="text" id="q" placeholder="symbol or name"></label>
 <label><input type="checkbox" id="liq"> liquid only</label>
 <label><input type="checkbox" id="up"> gainers only</label>
 <span class="mut">Click a column heading to sort. Default: biggest % gain first.</span>
 <button id="csvv" type="button">Download CSV (this view)</button>
 <a id="csva" href="/download/all.csv" download>Download CSV (all stocks)</a>
</div>
<div class="scroll"><table id="w"><thead><tr id="hr"></tr></thead><tbody></tbody></table></div>

<h2>Watchlist</h2>
<div class="scroll" style="max-height:none"><table id="wl"><thead><tr><th class="l">Symbol</th><th>Last</th><th>Day</th><th>Since added</th><th class="l">Added</th><th class="l">Why</th></tr></thead><tbody></tbody></table></div>
<p class="mut">Technical Score is a rules-based composite (trend, MACD, RSI, momentum and liquidity); signal alignment is the percentage of four checks that pass, not a calibrated probability. It is separate from the trained gap-up model. Rank = 50% model probability + 30% gap size + 20% volume. AI probability is trained on liquid stocks, so treat it as unreliable for tiny illiquid names. Research tool, not investment advice; Yahoo data can be delayed.</p>
<script>
const COLS=[['n','Company','l'],['s','Symbol','l'],['x','Exch','l'],['op','Open'],['p','Current price'],['pc','Prev close'],['g','Gap %'],['l','Live %'],['o','Since open %'],['v','Volume'],['r','Rel. vol'],['pr','AI prob'],['qa','Quote age s']];
let VIEW=[],D={all:[],top:[],watchlist:[]},sortKey='l',sortDir=-1,DEMO=false,refresh=30,last=Date.now();
const $=id=>document.getElementById(id);
const f=(v,d=2)=>v==null||isNaN(v)?'-':Number(v).toFixed(d);
const pct=v=>v==null||isNaN(v)?'<td>-</td>':`<td class="${v>=0?'up':'dn'}">${v>=0?'+':''}${Number(v).toFixed(2)}%</td>`;
const sym=s=>(DEMO?'DEMO·':'')+String(s).replace(/\.(NS|BO)$/,'');
const vol=v=>v==null?'-':Intl.NumberFormat('en-IN',{notation:'compact',maximumFractionDigits:1}).format(v);
const rs=v=>v==null?'<td>-</td>':`<td class="${v>=0?'up':'dn'}">${v>=0?'+':''}${Number(v).toFixed(2)}</td>`;
function renderDesk(i){
 if(!i){return}
 const L=i.limits||{},D2=i.day||{};
 $('deskinfo').textContent=i.status==='ok'?`as of ${i.asof} · limits: capital Rs ${L.capital}, max loss/trade Rs ${L.max_risk_per_trade}, daily loss Rs ${L.daily_loss_limit}, ${L.max_trades_per_day} trades/day, no entries after ${L.last_entry}, square-off ${L.square_off}`:(i.status==='closed'?'market closed':(i.error||i.status||''));
 const sc=i.scorecard||{};
 $('desksum').innerHTML=(D2.net!=null?`Today: net <b class="${D2.net>=0?'up':'dn'}">Rs ${D2.net}</b> (after est. costs: realised ${D2.realized}, open ${D2.unrealized}; open before costs ${D2.unrealized_gross}) · trades ${D2.trades_taken}/${L.max_trades_per_day}${D2.halted?` · <b class="dn">HALTED: ${D2.halt_reason}</b>`:''} · `:'')+`Paper record: ${sc.trades||0} trades over ${sc.days||0} day(s)${sc.trades?`, net Rs ${sc.net_pnl}, win rate ${sc.win_rate_pct}%, avg ${sc.avg_r}R, profit factor ${sc.profit_factor??'-'}`:''}. ${sc.verdict||''}`+((i.notes||[]).length?` <b class="dn">${i.notes.join('; ')}</b>`:'');
 const st=(i.setups||[]);
 $('setups').querySelector('tbody').innerHTML=st.length?st.map(r=>`<tr><td class="l sym">${sym(r.symbol)}</td><td class="l">${r.strategy||'-'}</td><td class="l"><span class="b ${r.status==='BUY'||r.status==='ENTERED'?'sig':''}">${r.status}</span></td><td>${f(r.price)}</td><td>${f(r.entry)}</td><td>${f(r.stop)}</td><td>${f(r.target)}</td><td>${r.qty||'-'}</td><td>${f(r.risk_rs,0)}</td><td>${f(r.cost_rs,1)}</td><td>${r.or_high!=null?f(r.or_high)+' / '+f(r.or_low):'-'}</td><td>${f(r.vwap)}</td><td class="l mut" style="white-space:normal;min-width:260px">${r.reason||''}</td></tr>`).join(''):`<tr><td colspan="13" class="l mut">${i.status==='closed'?'Market closed.':'No setups yet. Entries are considered from 09:30 once the 15-minute opening range is complete.'}</td></tr>`;
 const ps=i.positions||[];
 $('pos').querySelector('tbody').innerHTML=ps.length?ps.map(p=>`<tr><td class="l sym">${sym(p.symbol)}</td><td class="l">${p.strategy}</td><td>${p.qty}</td><td>${f(p.entry)}</td><td>${f(p.now)}</td><td>${f(p.stop)}${p.be_moved?' (BE)':''}</td><td>${f(p.target)}</td>${rs(p.unrealized)}<td class="l">${String(p.entry_time).slice(11,16)}</td></tr>`).join(''):'<tr><td colspan="9" class="l mut">None.</td></tr>';
 const bl=i.blocked||[];
 $('blk').querySelector('tbody').innerHTML=bl.length?bl.map(b=>`<tr><td class="l sym">${sym(b.symbol)}</td><td class="l">${b.strategy}</td><td class="l">${b.time}</td><td class="l">${b.bar||''}</td><td>${f(b.entry)}</td><td>${f(b.stop)}</td><td>${f(b.target)}</td><td>${b.qty||'-'}</td><td class="l mut">${b.why||''}</td></tr>`).join(''):'<tr><td colspan="9" class="l mut">None.</td></tr>';
 const cl=i.closed||[];
 $('cl').querySelector('tbody').innerHTML=cl.length?cl.map(p=>`<tr><td class="l sym">${sym(p.symbol)}</td><td class="l">${p.strategy}</td><td>${p.qty}</td><td>${f(p.entry)}</td><td>${f(p.exit)}</td>${rs(p.pnl)}<td>${f(p.r_multiple)}</td><td class="l">${p.reason}</td><td class="l">${String(p.exit_time).slice(11,16)}</td></tr>`).join(''):'<tr><td colspan="9" class="l mut">None yet.</td></tr>';
}
function head(){ $('hr').innerHTML='<th class="ns">#</th>'+COLS.map(([k,t,c])=>`<th class="${c||''}" data-k="${k}">${t}<span class="arrow">${sortKey===k?(sortDir<0?'▼':'▲'):''}</span></th>`).join('');
 document.querySelectorAll('#hr th[data-k]').forEach(th=>th.onclick=()=>{const k=th.dataset.k;if(sortKey===k)sortDir*=-1;else{sortKey=k;sortDir=(k==='n'||k==='s'||k==='x')?1:-1}head();renderAll()})}
function renderAll(){
 let r=D.all;const ex=$('ex').value,q=$('q').value.trim().toLowerCase(),n=+$('show').value;
 if(ex)r=r.filter(x=>x.x===ex);if(q)r=r.filter(x=>(x.s+' '+x.n).toLowerCase().includes(q));
 if($('liq').checked)r=r.filter(x=>x.lq);if($('up').checked)r=r.filter(x=>x.l>0);
 const k=sortKey,d=sortDir;
 r=[...r].sort((a,b)=>{const x=a[k],y=b[k];if(x==null&&y==null)return 0;if(x==null)return 1;if(y==null)return -1;return typeof x==='string'?d*x.localeCompare(y):d*(x-y)});
 const tot=r.length;if(n)r=r.slice(0,n);VIEW=r;
 $('cnt').textContent=`showing ${r.length} of ${tot} matching (${D.all.length} loaded)`;
 $('w').querySelector('tbody').innerHTML=r.length?r.map((x,i)=>`<tr class="${x.lq?'':'dim'}"><td>${i+1}</td><td class="l">${(x.n||'').slice(0,34)}</td><td class="l sym">${sym(x.s)}</td><td class="l">${x.x}</td><td>${f(x.op)}</td><td>${f(x.p)}</td><td>${f(x.pc)}</td>${pct(x.g)}${pct(x.l)}${pct(x.o)}<td>${vol(x.v)}</td><td>${f(x.r)}x</td><td>${f(x.pr)}</td></tr>`).join(''):'<tr><td colspan="13" class="l mut">Nothing to show yet.</td></tr>'}
async function load(){
 try{const d=await (await fetch('/api/scan')).json();
  if(d.asof!==D.asof){D=d;DEMO=!!d.demo;refresh=d.refresh||30;last=Date.now();
   const m=$('mkt');m.textContent='Market '+d.market;m.className='pill'+(d.market==='open'?' open':'');
   $('asof').textContent='as of '+d.asof;$('demo').style.display=d.demo?'block':'none';
   $('err').style.display=d.error?'block':'none';$('err').textContent=d.error||'';
   $('load').style.display=d.status==='loading'?'block':'none';$('load').textContent=d.phase||'';
   const q=d.quality||{};$('mq').style.display=q.text?'block':'none';$('mq').textContent=q.text||'';
   $('meta').textContent=`${d.symbols} symbols (NSE+BSE) · live data for ${d.loaded??0}${d.no_history?` (${d.no_history} skipped: under 80 days of history)`:''} · source: ${d.provider} · model: ${d.model} · recording ${d.recorded_today??0} price points today · cycle ${d.cycle} took ${d.cycle_s}s (re-fetched ${d.fetched??0}: ${d.hot??0} top movers + rotating slice)`;
   renderDesk(d.intraday);
   const OP={};(d.all||[]).forEach(x=>{OP[x.s]=x.op});
   const tr=d.technical_rows||[];
   $('techcnt').textContent=`(${tr.length} stocks)`;
   $('tech').querySelector('tbody').innerHTML=tr.length?tr.map(r=>`<tr><td class="l sym">${sym(r.symbol)}</td><td>${r.exchange}</td><td>${f(OP[r.symbol])}</td><td>${f(r.price)}</td><td>${r.price_source}</td><td>${vol(r.avg_turnover)}</td><td class="${r.trend==='Bullish'?'up':r.trend==='Bearish'?'dn':''}">${r.trend}</td><td>${f(r.rsi)}</td><td>${f(r.macd,4)}</td><td>${f(r.atr)}</td><td>${r.technical_score}</td><td>${r.signal_alignment_pct}%</td><td>${r.risk_band}</td>${pct(r.momentum_pct)}</tr>`).join(''):'<tr><td colspan="14" class="l mut">Technical scan is not available yet.</td></tr>';
   if(d.technical_error){$('techcnt').textContent+=' · '+d.technical_error}
   $('t').querySelector('tbody').innerHTML=(d.top||[]).length?d.top.map(r=>`<tr><td>${r.rank}</td><td class="l sym">${sym(r.symbol)}</td><td>${f(r.open)}</td><td>${f(r.price)}</td>${pct(r.gap_pct)}${pct(r.live_pct)}${pct(r.since_open_pct)}<td>${f(r.prob)}</td><td>${f(r.rvol_live)}x</td><td><span class="b ${r.signal?'sig':''}">${r.signal?'SIGNAL':'watch'}</span></td></tr>`).join(''):'<tr><td colspan="10" class="l mut">No candidates yet (market not open, or still loading).</td></tr>';
   $('wl').querySelector('tbody').innerHTML=(d.watchlist||[]).length?d.watchlist.map(r=>`<tr><td class="l sym">${sym(r.symbol)}</td><td>${f(r.last)}</td>${pct(r['day_%'])}${pct(r['since_added_%'])}<td class="l">${r.added}</td><td class="l mut">${r.reason}</td></tr>`).join(''):'<tr><td colspan="6" class="l mut">Empty. Flagged signals are added automatically.</td></tr>';
   renderAll();}
 }catch(x){$('err').style.display='block';$('err').textContent='Cannot reach the dashboard server: '+x}
}
const q2=v=>{v=v==null?'':String(v);return /[",\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v};
$('csvv').onclick=()=>{const H=['symbol','company','exchange','open_price','current_price','prev_close','gap_pct','live_pct_vs_prev_close','since_open_pct','volume','rel_volume','ai_prob','liquid','as_of'];
 const L=[H.join(',')].concat(VIEW.map(x=>[x.s,x.n,x.x,x.op,x.p,x.pc,x.g,x.l,x.o,x.v,x.r,x.pr,x.lq,D.asof].map(q2).join(',')));
 const b=new Blob(['\ufeff'+L.join('\r\n')],{type:'text/csv;charset=utf-8'});const a=document.createElement('a');
 a.href=URL.createObjectURL(b);a.download='stocks_view_'+String(D.asof||'').replace(' IST','').replace(/[: ]/g,(c)=>c===' '?'_':'')+'.csv';
 document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
['ex','show','q','liq','up'].forEach(i=>$(i).addEventListener(i==='q'?'input':'change',renderAll));
setInterval(()=>{const s=Math.max(0,Math.round(refresh-(Date.now()-last)/1000));$('next').textContent='next update ~'+s+'s'},1000);
head();load();setInterval(load,5000);
</script></body></html>
"""
