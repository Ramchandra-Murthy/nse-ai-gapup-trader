# NSE/BSE AI Gap-Up Scanner + Paper Trader

Python system that, right after the 09:15 IST open, throws up the **top 20 NSE/BSE stocks** ranked by
opening gain *and* an ML estimate of whether the move will hold, keeps a **watchlist**, and can paper-trade
the signals with risk controls. Data: **yfinance** (`.NS` = NSE, `.BO` = BSE).

## Quick start

```bash
pip install -r requirements.txt
python -m nse_ai_trader doctor               # RUN THIS FIRST: checks Yahoo / NSE / BSE access, packages, folders
python -m nse_ai_trader universe --fetch      # download ALL NSE stocks + BSE-only stocks (names included); done automatically on first run
python -m nse_ai_trader update                # append latest daily bars to the local store (run after close)
python -m nse_ai_trader train                 # fit the model; prints hold-out AUC, precision/recall, confusion counts
python -m nse_ai_trader backtest              # walk-forward: AI vs plain gap ranking, with/without stop+target
python -m nse_ai_trader optimize              # 2-stage parameter search, scored on an untouched forward block
python -m nse_ai_trader --params data/best_params.json scan   # use optimised parameters (only if forward test improved)
python -m nse_ai_trader monitor               # live signal precision + retrain triggers
python -m nse_ai_trader retrain [--force]     # retrain only when the monitor says the model degraded
python -m nse_ai_trader readiness             # go-live checklist from your paper-trading journal
python -m nse_ai_trader scan                  # run at ~09:16 IST on a trading day -> top 20
python -m nse_ai_trader dashboard             # LIVE page at http://localhost:8000, whole market, updates every 30s
python -m nse_ai_trader --synthetic --demo-size 3000 dashboard   # offline demo with 3,000 fake stocks
python -m nse_ai_trader watch list|refresh|add TCS|remove TCS
python -m nse_ai_trader run                   # full paper-trading day (start before 09:15)
python -m nse_ai_trader --exchange NSE dashboard   # NSE only (default is BOTH = NSE + BSE-only)
python -m nse_ai_trader scan --all            # every stock, biggest % gain first; also saved to data/latest_all.csv
python -m nse_ai_trader --synthetic scan      # offline demo with fake data
python -m unittest discover -s tests -v       # offline tests
```

> **Windows:** keep the project in your user folder (e.g. `C:\\Users\\<you>\\nse-ai-gapup-trader`), not in
> `C:\\Windows\\system32`. If the full stock list cannot be downloaded the program prints a boxed warning and scans only
> ~100 large caps; `doctor` shows why.
> Renamed or delisted tickers (for example `TATAMOTORS` became `TMPV` after the October 2025 demerger) are skipped
> automatically and not retried.

## Whole-market coverage and the 30-second refresh

* **Universe:** every NSE stock (EQ/BE/BZ/SM/ST series) plus BSE-listed stocks that are not on NSE, with company names. The
  lists are downloaded from the exchanges on first run. If a download is blocked, save NSE's `EQUITY_L.csv` as
  `data/EQUITY_L.csv` and put BSE scrip codes (one per line) in `data/universe_bse.txt`. Without either, the system falls
  back to ~100 large caps and says so. (I could not test the exchange downloads from my sandbox, only the parsers.)
* **Nothing is filtered out of the "All stocks" table**, including penny and illiquid names; they are shown dimmed. The
  "AI top picks" box is restricted to liquid stocks (price above Rs 20 and enough turnover) because the model is trained
  on liquid stocks and its probability is not reliable for tiny names. Sort or search the full table instead.
* **Why a cycle is not a full re-scan:** Yahoo cannot serve ~4,500 stocks every 30 seconds. Each 30-second cycle re-fetches
  the top ~250 movers plus your watchlist, and rotates through the rest of the market in slices of 500 (so everything
  refreshes every few minutes). The header shows how long each cycle took and how many stocks were re-fetched. The first
  run downloads price history for the whole market (10-30 minutes, cached afterwards).
* **Training** uses the 500 most liquid stocks (`Config.train_symbols`); scanning covers everything. Paper trading
  (`run`) also uses those 500 so entries are not delayed by a market-wide download.

## How it works

```
yfinance daily history ─► features (known at 09:15 only) ─► HistGradientBoosting model
                                                              │ P(close > open + 0.2% | gapped up)
09:15 1-min bars ─► gap %, live price ─► filters ─► score = 0.5·rank(prob)+0.3·rank(gap)+0.2·rank(volume)
                                                    │
                          top 20 table ─► watchlist.json ─► (signal = prob ≥ 0.52) ─► risk sizing ─► PaperBroker
                                                                 ATR stop / 2R target / 15:15 square-off / -2% day halt
```

| File | Role |
|---|---|
| `data.py` | `YFinanceProvider`, `SyntheticProvider` (tests), quotes |
| `features.py` | gap, gap/ATR, momentum, RSI, ATR%, volume ratio, 52w-high distance, market-relative gap |
| `model.py` | competing models (GB / RF / logistic) -> soft-vote, train/save/load, hold-out evaluation |
| `costmodel.py` | pre-trade cost veto in units of risk (R) |
| `metrics.py` | classifier stats, performance, Bardol scorecard, paper-trade report |
| `ranking.py` | the single ranking function used by both live scan and backtest |
| `dashboard.py` | live browser dashboard (stdlib server, no extra dependencies): top-20, watchlist, market status |
| `scanner.py` | 09:15 scan -> top-N table, saved to `data/scans/` |
| `watchlist.py` | persistent JSON watchlist, auto-add of AI signals, live refresh |
| `risk.py`, `broker.py`, `engine.py` | sizing, Indian cost model, paper broker, daily loop |
| `backtest.py` | walk-forward (retrain monthly), costs + slippage |

## What came from your books

Sections actually read (targeted reading, not cover-to-cover):
* QuantInsti *Machine Learning in Trading*: ch. 2 (problem/target/features), 4 (split), 6 (metrics), 7 (backtesting), 8 (live challenges).
* Dolzhenko *Algorithmic Trading Systems and Strategies*: the risk-control, testing, metrics and optimisation passages.
* Bardol *High-performance Algorithmic Trading using ML*: the meta-strategy section (ch.1), and ch.3 on system design:
  feature correlation, competing/ensemble models, performance ratings.
* Narang *Inside the Black Box*: the system-architecture chapter (alpha / risk / transaction-cost models -> portfolio
  construction -> execution) and the table of contents; the rest was not read.
* Packt ch. 10-11 (paper / real trading): strategy configuration and the paper-trading metrics list.
Not read in depth: the remainder of each book, Rathore (extractable text was mostly Python/yfinance basics), the
HFT titles. Treat this table as what I verified, not a full digest of your library.

| Idea | Source | Where |
|---|---|---|
| Precise problem statement + target (closes above open?) | QuantInsti ch.2 | `model.py` docstring |
| Stationary, relevant, **uncorrelated** features (drop one of a correlated pair) | QuantInsti ch.2 | `features.py`, `prune_correlated` |
| Never shuffle time series; train on past, test on future | QuantInsti ch.4 | `evaluate`, `oos_probabilities` |
| Accuracy is not enough: per-class precision/recall, confusion matrix; >50% needed | QuantInsti ch.6 | `metrics.classification_stats` |
| Equity curve, annualised return, Sharpe, drawdown | QuantInsti ch.7 | `metrics.performance` |
| Save model, keep data locally and append daily, retrain after close | QuantInsti ch.8 | `store.py`, `GapModel.save` |
| Retrain when capital loss or accuracy falls below a cutoff; pause meanwhile | QuantInsti ch.8 | `monitor.py` |
| Profit factor, expected value, recovery factor, relative drawdown | Dolzhenko | `metrics.performance` |
| Daily / weekly / monthly loss limits, stop trading for the period | Dolzhenko | `risk.py`, `monitor.period_limits_breached` |
| Two-stage optimisation (coarse -> narrow), constrained ranges, check on unseen data | Dolzhenko | `optimize.py` |
| Separate rules from parameters (theory vs strategy) | Dolzhenko (architecture) | `Config` + `--params` |
| Rule proposes the trade, a learned model predicts whether it pays (meta-strategy) | Bardol ch.1 | `model.py`, `ranking.py` |
| Competing models compared on later data, survivors soft-vote | Bardol ch.3 | `GapModel.fit` (hgb / rf / logit) |
| Spearman (not just Pearson) correlation pruning | Bardol ch.3 | `prune_correlated` |
| Rating thresholds: Sharpe, Calmar, max drawdown, t-stat, win rate, profit factor | Bardol ch.3 | `metrics.scorecard` |
| System = alpha model + risk model + **transaction-cost model** -> portfolio construction -> execution | Narang ch.2 | `model.py`, `risk.py`, `costmodel.py`, `engine.py` |
| Veto trades whose costs swallow the expected edge (cost measured in R) | Narang | `costmodel.passes_cost_gate` |
| Strategy configuration recorded with each paper-trading day | Packt ch.10 | `journal/config_<date>.json` |
| Paper-trading metrics: P&L, max drawdown, trade counts, avg win/loss | Packt ch.10 | `metrics.trade_report` |
| Paper trade until the metrics meet requirements, then (maybe) real | Packt ch.10-11 | `readiness` command |
| Fixed-fraction risk sizing (Kelly/optimal-f/martingale rejected: need history, aggressive) | Dolzhenko | `risk.size` |

Workflow: backtest -> paper trade -> (only then) live.

## Build your own intraday history, then test ideas on it

Yahoo only keeps about a week of 1-minute data, so the dashboard **records every price it fetches while the market is
open** (`data/snapshots/snap_<date>.csv.gz`, roughly 5-10 MB a day; switch off with `record_snapshots=False`).

```
python -m nse_ai_trader snapshots          # what has been recorded so far
python -m nse_ai_trader study              # wait until 09:30, then test: buy gap-ups holding above the open,
                                           # top-10 of those, AI-filtered, and shorting gap-ups that fail
python -m nse_ai_trader study --entry 09:45 --min-gap 1.0
```
Results are net of costs. With fewer than ~20 recorded days treat them as anecdotes; look for a t-stat above 2.

The dashboard also shows a **model quality** banner built from the hold-out AUC saved by `train`
(under 0.55 = WEAK: use the page as a screener, not as a signal). In `backtest`, `hit_rate_%` now counts only
days on which a trade happened; `active_days` and `exposure_%` show how often the strategy trades at all.

## AI research agent (`trader_agent`)

An LLM analyst that sits on top of this analyser. It reads your scans, the model's quality, your signal track record and
your recorded snapshots, then writes a short briefing. **Analysis only: it never places orders.**

```bash
pip install -r requirements-agent.txt                 # litellm, pydantic, python-dotenv, tavily-python
copy .env.example .env     # Windows  (Mac/Linux: cp)   then put MODEL and your API key in .env (never commit it)
python -m trader_agent brief                          # morning briefing -> data/briefings/<date>.md
python -m trader_agent chat                           # ask it things; it uses the same tools
python -m trader_agent selftest                       # LIVE check on your PC: LLM tool calling + structured output + Yahoo data
python -m trader_agent edge --entry 09:45             # no LLM: do the model's top picks beat ALL liquid gap-ups?
python -m trader_agent paper backfill --days 30       # ORB+VWAP paper-trading replay (simulation); also run|sweep|stats|review
```

What makes it more than a chatbot:

* **Workflow, not guesswork:** memory -> model quality -> latest scan -> market breadth -> signal track record -> edge study -> per-pick stats/news.
* **Hard guardrails in code:** if the model's hold-out AUC is below 0.55 (or unknown) the briefing's confidence is forced to LOW,
  whatever the LLM wrote.
* **Grounding check:** every number in the answer must appear in a tool output; otherwise the agent is sent back to fix or drop it,
  and anything still unsupported is flagged in the report.
* **Staleness awareness:** scans from an earlier day are labelled STALE.
* **Evidence-based about the scanner itself:** `edge` compares the model's top-N picks with buying all liquid gap-ups, net of costs,
  per recorded day (needs the dashboard's snapshots; under 20 days is anecdotal).
* **Memory:** flagged names and notes are kept in `data/agent_memory.json` for next time.
* **Read-only research agent:** its complete toolset is an allowlist (`ALLOWED_TOOL_NAMES`, enforced by a test). It has no
  file-writing, journal-writing or order tools; its only write is its own memory notes. Tool failures are listed in the
  briefing and a failed critical tool forces LOW confidence.

### Paper-trading risk policy (`trader_agent/risk_policy.py`)

One central policy governs every paper trade; neither the LLM nor a strategy variant can loosen it (callers can only
tighten it). Defaults: capital Rs 10,000; at most Rs 100 risked per trade **including costs and slippage**; at most
**2 trades per day across all symbols** (taken in the order they trigger, never chosen by outcome); capital shared while
trades overlap; no shorting; no leverage; costs 0.10% round trip plus 0.03% slippage per side (estimates: check your broker's
contract note). Stops that are gapped through fill at the open, so a real loss can exceed the Rs 100 sizing budget. To change
the policy, create `data/risk_policy.json` yourself, e.g. `{"capital": 20000, "max_risk_per_trade": 150}`.

Offline tests (no internet, no API key): `python -m unittest discover -s tests -v`.

## Read this before trusting any number

* **Gap-ups are not free money.** Many fade after the open. The model's job is to separate the ones that
  hold from the ones that fade; verify it does so in `backtest` on real data before anything else. If AI-ranked
  results don't beat plain gap ranking after costs, don't trade it.
* **yfinance is unofficial** and Indian data can be delayed or patchy. Check that your 1-minute bars at 09:16
  actually reflect today. For real money use your broker's market-data API.
* **Backtest limits:** survivorship bias (today's constituents), fills at the open print are optimistic,
  no stops modelled (daily bars). Treat results as an upper bound.
* **Live execution is intentionally not implemented** (`LiveBrokerStub`). Paper trade for weeks first. Check
  current SEBI/NSE retail algo-trading rules with your broker (API access, registration, order limits).
* NSE holidays are not encoded; the loop simply finds no bars on a holiday.
* Not investment advice.

## Extending

* Shorting gap-downs: mirror `levels()` and the entry rule (MIS shorts).
* Better edge: add sector/index gap, pre-open (09:00-09:08) auction data, news/earnings flags, FII/DII data.
* Scheduling: cron `10 9 * * 1-5 cd /path && python -m nse_ai_trader run` (set TZ=Asia/Kolkata).
