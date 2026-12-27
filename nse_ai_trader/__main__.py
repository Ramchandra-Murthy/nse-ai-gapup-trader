"""CLI:  python -m nse_ai_trader <command> [--synthetic]

  universe [--fetch]          show / refresh the stock universe
  update                      append the latest daily bars to the local history store (run after close)
  train                       fit the AI model on daily history, save to data/model.joblib
  backtest                    walk-forward backtest incl. stop/target variant, profit factor, drawdown
  optimize                    two-stage parameter search with a held-out forward test -> data/best_params.json
  dashboard [--port N]        live web dashboard, whole NSE+BSE market, refreshes every 30s (http://localhost:8000)
  desktop                     launch the RunTUI desktop workstation (paper/research only)
  snapshots                   what the dashboard has recorded so far (data/snapshots)
  study [--entry 09:30]       test 'wait, then buy gap-ups that hold above the open' etc. on your recorded data
  doctor                      check internet access to Yahoo/NSE/BSE, packages, folders (run this first)
  monitor                     live signal precision + retrain triggers
  readiness                   go-live checklist from paper-trading journal (Packt / Bardol thresholds)
  retrain [--force]           retrain if the monitor says the model has degraded
  scan [--all]                top-N AI picks right now (--all prints every stock, biggest gain first)
  watch add SYM|remove SYM|list|refresh
  run                         full paper-trading day (waits for 09:15, scans, trades, squares off)
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, time
from pathlib import Path

import pandas as pd

from .backtest import walk_forward
from .broker import PaperBroker
from .config import IST, Config
from .data import SyntheticProvider, YFinanceProvider
from .engine import Engine
from .features import build_panel, liquid_subset
from .model import GapModel
from .metrics import scorecard
from .monitor import live_signal_stats, readiness, retrain, should_retrain
from .optimize import optimize
from .scanner import Scanner
from .universe import ensure_universe, fetch_universe, load_meta, load_universe
from .watchlist import Watchlist

pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")


def _provider(args):
    return SyntheticProvider() if args.synthetic else YFinanceProvider()


def _now(args, provider) -> datetime:
    if args.synthetic:  # demo mode: pretend it is 09:20 on the synthetic trading day
        return datetime.combine(provider.today, time(9, 20), tzinfo=IST)
    return datetime.now(IST)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="nse_ai_trader", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="use fake data (offline demo)")
    ap.add_argument("--exchange", default="BOTH", choices=["NSE", "BSE", "BOTH"],
                    help="BOTH = all NSE stocks + BSE-only stocks (default)")
    ap.add_argument("--demo-size", type=int, default=0, help="with --synthetic: number of fake symbols (e.g. 3000)")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--params", help="JSON file of Config overrides, e.g. data/best_params.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("universe"); u.add_argument("--fetch", action="store_true")
    sub.add_parser("update")
    sub.add_parser("train")
    sub.add_parser("optimize")
    d = sub.add_parser("dashboard"); d.add_argument("--port", type=int, default=8000); d.add_argument("--refresh", type=int, default=30)
    sub.add_parser("desktop", help="launch the RunTUI desktop workstation")
    d.add_argument("--hot", type=int, help="top movers re-fetched every cycle (default 250)")
    d.add_argument("--slice", type=int, help="rest of market refreshed in slices of this size (default 500)")
    sub.add_parser("doctor")
    sub.add_parser("snapshots")
    st = sub.add_parser("study"); st.add_argument("--entry", default="09:30"); st.add_argument("--exit", default="15:15")
    st.add_argument("--min-gap", type=float, default=0.5); st.add_argument("--top-n", type=int, default=10)
    sub.add_parser("monitor")
    sub.add_parser("readiness")
    rt = sub.add_parser("retrain"); rt.add_argument("--force", action="store_true")
    sub.add_parser("backtest")
    sc = sub.add_parser("scan"); sc.add_argument("--all", action="store_true")
    w = sub.add_parser("watch"); w.add_argument("action", choices=["add", "remove", "list", "refresh"])
    w.add_argument("symbol", nargs="?")
    sub.add_parser("run")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)   # Yahoo logs one error per renamed/delisted symbol
    cfg = Config(data_dir=Path(args.data_dir), exchange=args.exchange, top_n=args.top)
    if args.params:
        cfg = cfg.with_params(json.loads(Path(args.params).read_text()))
    cfg.ensure_dirs()
    if args.synthetic and args.demo_size > 0:
        universe = [f"DEMO{i:04d}.{'NS' if i % 2 == 0 else 'BO'}" for i in range(args.demo_size)]
    else:
        if not args.synthetic and args.cmd != "universe":
            ensure_universe(cfg)
        universe = load_universe(cfg)
    provider = _provider(args)
    from . import __version__
    print(f"nse_ai_trader {__version__} | exchange={cfg.exchange} | {len(universe)} symbols in universe")

    if args.cmd == "desktop":
        from .desktop import main as desktop_main
        desktop_main()

    elif args.cmd == "universe":
        if args.fetch:
            print("Downloaded:", fetch_universe(cfg))
            universe = load_universe(cfg)
        n_bse = sum(s.endswith(".BO") for s in universe)
        print(f"{len(universe)} symbols ({len(universe) - n_bse} NSE, {n_bse} BSE-only), e.g. {universe[:8]}")
        if len(universe) <= 100:
            print("Only the built-in large-cap fallback is loaded. Run with --fetch on a machine with internet "
                  "access, or save NSE's EQUITY_L.csv as data/EQUITY_L.csv and BSE codes in data/universe_bse.txt.")

    elif args.cmd == "snapshots":
        from .recorder import SnapshotRecorder
        s = SnapshotRecorder(cfg).summary()
        print(s.to_string(index=False) if len(s) else
              "Nothing recorded yet. Run the dashboard while the market is open (9:15-15:30 IST); it records automatically.")

    elif args.cmd == "study":
        from .snapshot_study import load_snapshots, study
        snaps = load_snapshots(cfg)
        if snaps.empty:
            print("No snapshots yet. Run the dashboard during market hours first (python -m nse_ai_trader dashboard).")
        else:
            res, rows = study(snaps, cfg, args.entry, args.exit, args.min_gap, args.top_n)
            print(pd.DataFrame(rows).T[["trades", "active_days", "avg_daily_% (expectancy)", "hit_rate_%",
                                          "profit_factor", "total_return_%", "t_stat"]].to_string())
            n = res.shape[0]
            print(f"\n{n} recorded trading day(s). " + ("Fewer than 20 days: treat every number as anecdotal."
                  if n < 20 else "Look for t_stat above 2 AND a positive result in both halves of the period."))
            res.to_csv(cfg.data_dir / "study_daily.csv")

    elif args.cmd == "doctor":
        from .doctor import run as run_doctor
        results = run_doctor(cfg, universe)
        for name, ok, detail in results:
            print(f"[{'OK' if ok else 'PROBLEM'}] {name}: {detail}")
        print("\nAll good." if all(ok for _, ok, _ in results[:-1]) else
              "\nFix the PROBLEM lines (top to bottom), then re-run doctor. Send me this output if stuck.")

    elif args.cmd == "update":
        hist = Scanner(provider, None, cfg).load_history(universe, datetime.now(IST).date(), refresh=True)
        print(f"Store updated: {len(hist)} symbols, latest bar {max(d.index[-1] for d in hist.values()).date()}")

    elif args.cmd == "train":
        hist = Scanner(provider, None, cfg).load_history(universe, datetime.now(IST).date(), refresh=True)
        hist = liquid_subset(hist, cfg.train_symbols)
        print(f"Training on the {len(hist)} most liquid stocks (scanning covers the whole market).")
        panel = build_panel(hist)
        rep = GapModel().evaluate(panel)
        print("Hold-out evaluation (chronological, last 20%):")
        for k, v in rep.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
        final = GapModel().fit(panel)
        final.holdout = {k: rep[k] for k in ("auc", "avg_ret_top_by_prob_%", "avg_ret_all_gapups_%", "test_start")}
        final.save(cfg.model_path)
        print(f"Saved {cfg.model_path}")

    elif args.cmd == "backtest":
        hist = Scanner(provider, None, cfg).load_history(universe, datetime.now(IST).date())
        res, summary = walk_forward(build_panel(liquid_subset(hist, cfg.train_symbols)), cfg)
        print(pd.DataFrame(summary).T.to_string())
        print(f"\nBracket trades/day (avg): {res['n_bracket_trades'].mean():.2f}")
        print("\nScorecard for ai_signals_bracket (Bardol thresholds):")
        print(scorecard(summary["ai_signals_bracket"]).to_string())
        res.to_csv(cfg.data_dir / "backtest_daily.csv")

    elif args.cmd == "optimize":
        hist = Scanner(provider, None, cfg).load_history(universe, datetime.now(IST).date())
        out = optimize(build_panel(liquid_subset(hist, cfg.train_symbols)), cfg)
        for k in ("default_in_sample", "best_in_sample", "default_forward_test", "best_forward_test"):
            print(f"\n{k}:"); print(pd.Series(out[k]).to_string())
        (cfg.data_dir / "best_params.json").write_text(json.dumps(out["best_params"], indent=2))
        print(f"\nSaved data/best_params.json (forward test starts {out['split_date']}). Adopt it only if "
              f"best_forward_test beats default_forward_test; then run with --params data/best_params.json")

    elif args.cmd == "monitor":
        print(live_signal_stats(cfg, provider.name)); print(should_retrain(cfg, provider.name))

    elif args.cmd == "dashboard":
        from .dashboard import DashboardState, serve
        model = GapModel.load(cfg.model_path)
        if model is None:
            print("No trained model yet (run `train`) - dashboard will rank by gap + volume only.")
        fixed = _now(args, provider)
        now_fn = (lambda: fixed) if args.synthetic else (lambda: datetime.now(IST))
        from dataclasses import replace
        cfg = replace(cfg, refresh_seconds=args.refresh, hot_size=args.hot or cfg.hot_size,
                      slice_size=args.slice or cfg.slice_size)
        serve(DashboardState(cfg, provider, model, universe, now_fn, args.synthetic, args.refresh,
                             meta=load_meta(cfg)), port=args.port)

    elif args.cmd == "readiness":
        checks = readiness(cfg, provider.name)
        for name, ok, val in checks:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: {val}")
        print("\nGo-live candidate" if all(ok for _, ok, _ in checks) else "\nNot ready - keep paper trading")

    elif args.cmd == "retrain":
        print(retrain(cfg, provider, universe, force=args.force))

    elif args.cmd == "scan":
        model = GapModel.load(cfg.model_path)
        if model is None:
            print("No trained model (run `train`) - falling back to gap + volume ranking.")
        if len(universe) > 1000 and not args.synthetic:
            print(f"Fetching live prices for {len(universe)} symbols - this can take a few minutes. "
                  f"For continuous updates use `dashboard` instead.")
        scan, full = Scanner(provider, model, cfg).scan(universe, now=_now(args, provider), refresh=True,
                                                       return_all=True)
        print(scan.to_string(index=False) if not scan.empty else "No candidates (market not open yet?)")
        if len(full):
            print(f"\nAll {len(full)} stocks saved to {cfg.data_dir / 'latest_all.csv'} (biggest % gain first).")
            if args.all:
                print(full.sort_values("live_pct", ascending=False)[
                    ["price", "prev_close", "gap_pct", "live_pct", "since_open_pct", "volume", "prob"]].to_string())

    elif args.cmd == "watch":
        wl = Watchlist(cfg.watchlist_path)
        if args.action == "add" and args.symbol:
            wl.add(args.symbol.upper() if "." in args.symbol else args.symbol.upper() + ".NS")
        elif args.action == "remove" and args.symbol:
            wl.remove(args.symbol.upper() if "." in args.symbol else args.symbol.upper() + ".NS")
        elif args.action == "refresh":
            print(wl.refresh(provider, _now(args, provider).date()).to_string(index=False))
        else:
            print(pd.DataFrame(wl.items).T if wl.items else "Watchlist is empty")

    elif args.cmd == "run":
        model = GapModel.load(cfg.model_path)
        hist = Scanner(provider, None, cfg).load_history(universe, datetime.now(IST).date())
        universe = list(liquid_subset(hist, cfg.train_symbols))     # paper-trade only the most liquid names
        print(f"Paper trading universe: {len(universe)} most liquid stocks")
        eng = Engine(cfg, provider, model, PaperBroker(cfg.capital, cfg.slippage_bps),
                     Watchlist(cfg.watchlist_path), universe)
        trades = eng.run_day()
        print(trades.to_string(index=False) if len(trades) else "No trades today.")


if __name__ == "__main__":
    main()
