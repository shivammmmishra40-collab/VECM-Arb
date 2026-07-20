# VECM-ARB — Distributed Cross-Asset Statistical Arbitrage

A production-shaped statistical-arbitrage engine built around a **Vector
Error-Correction Model (VECM)**. It tests a basket for cointegration
(Johansen), trades the mean reversion of the cointegrating spread, continuously
re-validates that the relationship still holds, re-hedges around illiquid legs
with convex optimisation, and backtests the whole thing under realistic
microstructure costs — all wired together over a non-blocking pub/sub pipeline.

> **Headline econometric finding (real data, 2015–2024).** The six US sector
> ETFs the brief specifies (XLF, XLE, XLK, XLI, XLV, XLY) are **not
> cointegrated in levels** — Johansen returns **rank 0** for the full basket and
> for every size-2..4 subset at 95% with `det_order=0`. They all ride the market
> factor but drift apart at very different slopes (tech ran away). The system
> does **not** fabricate a spread: it reports the rank-0 verdict, then, using a
> trend-in-cointegration model (`det_order=1`, justified below), **selects the
> genuinely cointegrated core `XLF + XLI + XLV`** (rank 1, half-life ≈ 40 days)
> and trades only that. The value of the risk controls is the real story — see
> [Results](#results).

---

## Table of contents
- [Why these econometric choices](#why-these-econometric-choices)
- [Distributed architecture](#distributed-architecture)
- [Repository layout (four installable modules)](#repository-layout)
- [Setup](#setup)
- [Running it](#running-it)
- [Results](#results)
- [Testing](#testing)
- [Design notes & limitations](#design-notes--limitations)

---

## Why these econometric choices

**Johansen, not pairwise Engle–Granger.** With ≥3 assets there can be more than
one cointegrating relationship; Johansen estimates the whole cointegration
*rank* and gives every cointegrating vector at once. We decide the rank by
requiring **both** the trace and max-eigenvalue tests to agree (the conservative
`min` of the two), which guards against trading a weak, one-test-only relation.
The eigenvalues are the mean-reversion strength of each relation: a large `λ_i`
is a fast-reverting spread; `λ_i ≈ 0` is a random walk. See the docstring in
`src/vecm/vecm/johansen.py` for the full eigenvalue interpretation.

**`det_order = 1` (a linear trend inside the cointegration relation).** Sector
ETFs share the market factor but have heterogeneous deterministic drift. With a
constant-only relation (`det_order=0`) nothing cointegrates; allowing a trend in
the long-run relation — the textbook model for series with different drift
slopes — recovers 7 cointegrated subsets, of which `XLF+XLI+XLV` (cyclical
financials/industrials/health) is the strongest and most stable.

**Subset selection instead of forcing all six.** `select_cointegrated_subset`
enumerates subsets, keeps those with Johansen rank ≥ 1 and a *tradeable*
half-life (5–250 bars), and picks the best trace-test margin. The full-basket
verdict is always reported alongside. If nothing qualifies it falls back to the
dominant eigenvector of the whole basket, **clearly flagged as statistically
weak** — never silently.

**The Cointegration Breakdown Protocol.** Cointegration is not forever (index
reconstitutions, mergers, regime shifts). A `CointegrationMonitor` re-runs
Johansen on a rolling window; a **sustained** rank drop (N consecutive failing
re-tests — persistence, so one noisy window doesn't whipsaw the book) raises a
`BreakdownEvent`, which liquidates all positions and suspends trading until the
relationship re-establishes. In the backtest this is what turns a losing naive
spread into a capital-preserving one (see [Results](#results)).

**VECM outputs.** From the fitted VECM we read **β** (the cointegrating vectors =
hedge ratios; `βᵀP` is the traded spread) and **α** (speed of adjustment: how
hard each leg is pulled back to equilibrium). The dominant relation's half-life
is `-ln2 / ln(1 + α·β)`.

---

## Distributed architecture

Full diagram and rationale: [`docs/architecture.md`](docs/architecture.md);
rendered PNG: [`docs/architecture.png`](docs/architecture.png).

```
 feeds (1 asyncio task/asset) ──publish prices.<ASSET>──▶ BROKER ──subscribe prices.*──▶ MATH ENGINE
   yfinance / Binance / CSV replay        Redis│ZeroMQ│in-memory        last-known-state cache,
                                                                        computes on its own clock
                                                                          │            ▲
                                              rolling Johansen monitor ◀──┘            │
                                                    │ BreakdownEvent                   │
                                                    ▼                                  │
                                RISK ENGINE (CVXPY market-neutral re-hedge) ◀──flagged leg
                                                    │
                                                    ▼
                              PORTFOLIO ALLOCATOR / BACKTESTER (z-score bands) ─▶ tear sheet + capacity
```

Design decisions:

- **Pub/sub, one feed per asset.** Feeds are independent microservices; the math
  engine subscribes to `prices.*` and is never coupled to any single feed's
  liveness.
- **Non-blocking by construction.** A background consumer folds ticks into a
  per-asset last-known-state cache; the signal loop reads a snapshot on its own
  timer. A slow/halted feed just yields a slightly stale entry — never a stall.
- **Swappable transport behind one interface.** `Broker` has three
  implementations: **Redis** (production default), **ZeroMQ** (XSUB/XPUB proxy),
  and **in-memory** (`--no-broker`, zero deps, used by the tests). Overflowing
  subscribers drop oldest, so publishers never block.
- **Cointegration re-validation runs on *sequence-aligned* bars**, reconstructed
  from per-asset sequence numbers — the async cache is right for signals, but
  Johansen needs coherent same-instant cross-asset observations.

---

## Repository layout

Four independently installable modules with clean interfaces:

| Module | Package | Responsibility |
|---|---|---|
| `src/vecm` | `vecm` | Johansen test, VECM (β/α), rolling breakdown monitor, subset selection, synthetic generator |
| `src/pipeline` | `pipeline` | Broker interface (Redis/ZeroMQ/in-memory), feed handlers, sources (Binance/replay), non-blocking math engine |
| `src/risk` | `risk` | CVXPY market-neutral re-hedging on leg removal |
| `src/backtest` | `backtest` | Microstructure cost model, z-score backtester, tear sheet, capacity analysis, data loader |

Dependency direction: `pipeline`, `risk`, `backtest` each depend only on `vecm`
and stdlib/numeric libs — no cross-dependencies between them. The math engine
takes the hedger as an *injected* object, so `pipeline` never imports `risk`.

```
VECM-ARB/
├── run_demo.py            # unified CLI (johansen | backtest | tearsheet | pipeline | live | diagram)
├── config.yaml            # all strategy / cost / infra parameters
├── docker-compose.yml     # starts Redis for the distributed path
├── install.sh             # editable install of the four modules
├── requirements.txt
├── src/{vecm,pipeline,risk,backtest}/   # four pip-installable modules
├── scripts/               # thin wrappers + architecture PNG renderer
├── tests/                 # pytest suite (22 tests)
└── docs/                  # architecture.md/.png, tearsheet.png
```

---

## Setup

Requires **Python 3.9+** (developed and verified on 3.14; 3.12 also fine).

### Option A — no Docker (in-memory broker)
```bash
python -m pip install -r requirements.txt
# optional: install the four modules as editable packages
bash install.sh                     # or: pip install -e src/vecm -e src/risk -e src/pipeline -e src/backtest
```
Everything runs without Docker — the pipeline demo uses the in-memory broker
via `--no-broker`.

### Option B — with Docker (Redis broker for the distributed path)
```bash
docker compose up -d                # starts Redis on :6379
python -m pip install -r requirements.txt
```
Set `infra.broker: redis` in `config.yaml` (or pass `--broker redis`) and the
feeds/engine communicate over Redis pub/sub.

> **Windows note:** the ZeroMQ backend needs the selector event loop; `run_demo.py`
> sets `WindowsSelectorEventLoopPolicy` automatically for the `zmq` broker.

---

## Running it

All commands go through `run_demo.py` (it bootstraps `src/*` onto the path, so it
works before installation too):

```bash
# 1. Cointegration analysis of the configured universe (downloads real ETF data)
python run_demo.py johansen

# 2. Backtest on the auto-selected cointegrated basket, + AUM capacity sweep
python run_demo.py backtest --capacity

# 3. Render the performance tear sheet -> docs/tearsheet.png
python run_demo.py tearsheet

# 4. Distributed replay demo (no Docker): feeds -> broker -> engine -> risk
python run_demo.py pipeline --no-broker
#    over Redis (needs `docker compose up -d`):   python run_demo.py pipeline --broker redis
#    over ZeroMQ (in-process proxy, no Docker):    python run_demo.py pipeline --broker zmq

# 5. Live crypto demo (needs internet): Johansen on a live Binance basket
python run_demo.py live --symbols BTCUSDT ETHUSDT BNBUSDT LTCUSDT

# 6. Re-render the architecture diagram
python run_demo.py diagram
```

Offline / CI: set `VECMARB_OFFLINE=1` to use a deterministic synthetic basket
instead of hitting the network (the tests do this automatically).

Everything is parameterised in `config.yaml` — universe, entry/exit z-bands,
cost model, ADV per asset, monitor windows, broker, AUM grid.

---

## Results

Real sector-ETF data, 2015-01 → 2024-12, basket auto-selected as **XLF+XLI+XLV**,
$10M AUM, entry/exit z = ±2.0 / ±0.5 (from `config.yaml`):

| Metric | With breakdown monitor | Monitor OFF |
|---|---|---|
| Sharpe | **+0.11** | −0.05 |
| Ann. return | **+0.73%** | −0.58% |
| Max drawdown | **−18.5%** | −42.0% |
| Breakdown events | 76 | 0 |

**The point is not a blockbuster Sharpe** — six sector ETFs barely cointegrate,
and honestly so. **The point is that the risk controls matter**: with the
breakdown protocol switched off, trading the spread through the frequent
decoupling regimes *loses money and draws down 42%*; the monitor keeps the book
flat when the relationship is dead and flips the strategy net-positive. That is
the entire thesis of cointegration arbitrage — the edge is fragile and must be
policed. *(Figures from the current data download; regenerate with
`python run_demo.py backtest --capacity`.)*

### Capacity analysis ($1M → $500M)

Square-root market impact (`impact ∝ σ·√(size/ADV)`) makes net alpha decay as
AUM grows, because gross PnL scales ~linearly with AUM while impact cost scales
~AUM^1.5, so net-return/AUM ≈ `a − b·√AUM`:

```
   AUM      net Sharpe   ann ret     impact (bps/yr)
   $1M         0.12       0.83%          ~5
   $10M        0.11       0.73%         ~14
   $50M        0.08       0.54%         ~33
   $150M       0.04       0.29%         ~58
   $500M      -0.02      -0.16%        ~103
```

**Capacity conclusion:** net alpha turns **negative near ~$500M**, and the Sharpe
has already **halved by ~$150M** — the impact bps grow ~22× as AUM grows 500×
(≈ √500, confirming the square-root law). Practical capacity for this thin edge
is well under $150M. The full sweep and plot are in the tear sheet
(`docs/tearsheet.png`, bottom panel). *(Exact figures depend on the current data
download; regenerate with `python run_demo.py backtest --capacity`.)*

---

## Testing

```bash
python -m pytest -q          # 22 tests, ~15s, no network (VECMARB_OFFLINE auto-set)
```

Coverage of the load-bearing claims:

- **Johansen recovery** — build a synthetic system with a *known* β and assert
  the wrapper and the VECM both recover it; independent random walks give rank 0.
- **Breakdown protocol** — the monitor fires after an injected structural break
  (and stays quiet while cointegrated); the backtester liquidates to flat on the
  breakdown bar.
- **Hedge neutrality** — after removing a leg, net market beta ≈ 0, the removed
  leg gets zero weight, and the optimiser beats a naive drop on tracking error;
  a test proves the neutrality *constraint* is what enforces the ≈0.
- **Market-impact math** — exact square-root scaling, fee bps, daily borrow
  accrual, and the hard-to-borrow penalty.
- **Broker & engine** — wildcard pub/sub, slow-subscriber drop-not-block, and the
  math engine computing on its own clock while re-hedging around an illiquid leg.

---

## Design notes & limitations

- **Honest data verdict.** The prescribed ETF basket is rank 0; results come from
  the selected cointegrated subset. Swap `universe.tickers` in `config.yaml` for a
  basket you believe cointegrates (e.g. an ADR/ordinary pair, dual-listed names,
  or a curated cross-asset set) and the same machinery applies.
- **Walk-forward, no look-ahead.** The VECM is fit on the training window; the
  z-score uses a trailing rolling window; the monitor only ever sees data up to
  the current bar.
- **Live trading is out of scope.** `live` mode demonstrates ingestion + Johansen
  on live Binance data; there is no order router. The backtester is the P&L
  engine.
- **Redis vs ZeroMQ.** Redis is the default for operational simplicity
  (persistence-free pub/sub, one `docker compose up`). ZeroMQ is provided as the
  lower-latency brokerless alternative behind the same interface.
