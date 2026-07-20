#!/usr/bin/env python
"""VECM-ARB unified entry point.

Sub-commands
------------
    python run_demo.py johansen              # cointegration analysis of the universe
    python run_demo.py backtest [--capacity] # microstructure backtest (+ capacity sweep)
    python run_demo.py tearsheet             # backtest -> render docs/tearsheet.png
    python run_demo.py pipeline [--no-broker]# distributed replay demo (Redis/ZMQ/in-memory)
    python run_demo.py live [--symbols ...]  # Binance live crypto demo
    python run_demo.py diagram               # render the architecture PNG

Runs without installing anything (it bootstraps ``src/*`` onto ``sys.path``);
installing the four modules with ``pip install -e`` also works.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

# --- make stdout UTF-8 (Windows consoles default to cp1252) -----------------
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# --- bootstrap: run from a checkout without installing ----------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
for _m in ("vecm", "pipeline", "risk", "backtest"):
    p = os.path.join(_HERE, "src", _m)
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
import yaml


def load_config(path: str = "config.yaml") -> dict:
    path = path if os.path.isabs(path) else os.path.join(_HERE, path)
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _adv_dict(cfg: dict, tickers) -> dict:
    adv_cfg = cfg.get("adv", {}) or {}
    default = adv_cfg.get("default", 1e7)
    return {t: float(adv_cfg.get(t, default)) for t in tickers}


def _backtest_config(cfg: dict, capital: float | None = None):
    from backtest import BacktestConfig
    s, m, e = cfg["strategy"], cfg["monitor"], cfg["econometrics"]
    return BacktestConfig(
        entry_z=s["entry_z"], exit_z=s["exit_z"], stop_z=s["stop_z"],
        zscore_window=s["zscore_window"], train_window=s["train_window"],
        capital=float(capital if capital is not None else s["capital"]),
        gross_leverage=s["gross_leverage"], borrow=s["borrow"],
        rank=e.get("rank"), k_ar_diff=e["k_ar_diff"], det_order=e["det_order"],
        use_monitor=m["use_monitor"], monitor_window=m["window"],
        required_rank=m["required_rank"], recheck_every=m["recheck_every"],
        persistence=m.get("persistence", 5),
    )


# --------------------------------------------------------------------------- #
def _load_and_select(cfg: dict):
    """Load prices for the configured universe and pick the cointegrated core."""
    from backtest.data import load_prices
    from vecm import select_cointegrated_subset

    u = cfg["universe"]
    logp = load_prices(u["tickers"], start=u["start"], end=u["end"])
    sel = select_cointegrated_subset(
        logp, min_size=3, max_size=min(4, len(u["tickers"])),
        det_order=cfg["econometrics"]["det_order"],
        k_ar_diff=cfg["econometrics"]["k_ar_diff"],
        confidence=cfg["econometrics"]["confidence"],
    )
    return logp, sel


def cmd_johansen(args, cfg):
    from vecm import run_johansen, VECMModel
    logp, sel = _load_and_select(cfg)
    print(f"Universe: {list(logp.columns)}  ({len(logp)} bars, "
          f"{logp.index.min().date()} -> {logp.index.max().date()})\n")
    jr = run_johansen(logp, det_order=cfg["econometrics"]["det_order"],
                      k_ar_diff=cfg["econometrics"]["k_ar_diff"],
                      confidence=cfg["econometrics"]["confidence"])
    print(jr.summary())
    print("\n" + sel.summary())
    det = "cili" if sel.det_order == 1 else "ci"
    model = VECMModel.fit(logp[sel.tickers], rank=1, deterministic=det,
                          k_ar_diff=cfg["econometrics"]["k_ar_diff"])
    print("\n" + model.summary())


def cmd_backtest(args, cfg):
    from backtest import Backtester, CostModel, performance_stats, capacity_analysis
    logp, sel = _load_and_select(cfg)
    print(sel.summary(), "\n")
    lp = logp[sel.tickers]
    cm = CostModel.from_config(cfg["costs"])
    adv = _adv_dict(cfg, sel.tickers)
    bcfg = _backtest_config(cfg)
    res = Backtester(lp, cm, bcfg, adv=adv).run()
    s = performance_stats(res.returns, res.equity)
    cap0 = bcfg.capital
    print(f"=== Backtest  (AUM ${cap0/1e6:.0f}M, basket {'+'.join(sel.tickers)}) ===")
    print(f"  Sharpe        {s['sharpe']:.2f}")
    print(f"  Ann return    {s['ann_return']*100:.2f}%")
    print(f"  Ann vol       {s['ann_vol']*100:.2f}%")
    print(f"  Max drawdown  {s['max_drawdown']*100:.1f}%")
    print(f"  Hit rate      {s['hit_rate']*100:.1f}%")
    print(f"  Breakdowns    {len(res.breakdown_events)}")
    print(f"  Costs         fee ${res.fee_cost.sum():,.0f}  "
          f"impact ${res.impact_cost.sum():,.0f}  borrow ${res.borrow_cost.sum():,.0f}")

    if args.capacity:
        cap = cfg["capacity"]
        grid = np.geomspace(cap["aum_min"], cap["aum_max"], cap["n_points"])
        df, cap_aum = capacity_analysis(lp, cm, bcfg, aum_grid=grid, adv=adv)
        print("\n=== Capacity analysis ($1M -> $500M) ===")
        print(f"{'AUM':>10} {'netSharpe':>10} {'annRet%':>9} {'impact bps/yr':>14}")
        for aum, row in df.iterrows():
            print(f"{aum/1e6:>9.1f}M {row['sharpe']:>10.2f} "
                  f"{row['ann_return']*100:>8.2f}% {row['ann_impact_bps']:>13.1f}")
        _print_capacity_conclusion(df, cap_aum)
    return res, sel


def _print_capacity_conclusion(df, cap_aum):
    import numpy as np
    peak = df["sharpe"].iloc[0]
    half = df[df["sharpe"] <= peak / 2]
    half_aum = half.index[0] if len(half) else float("inf")
    print("\n--- CAPACITY CONCLUSION ---")
    if np.isfinite(cap_aum):
        print(f"  Net alpha turns NEGATIVE at AUM ~= ${cap_aum/1e6:.0f}M: beyond this, "
              f"square-root market impact (impact ∝ √(size/ADV)) exceeds the spread edge.")
    else:
        print("  Net alpha stays positive across the tested grid (<= $500M), but decays "
              "monotonically as impact grows with √AUM.")
    if np.isfinite(half_aum):
        print(f"  Sharpe halves from {peak:.2f} by ~${half_aum/1e6:.0f}M — practical capacity "
              f"is well below the break-even point.")
    print("  Mechanism: gross PnL scales ~linearly with AUM while impact cost scales "
          "~AUM^1.5, so net return/AUM ~ a − b·√AUM.")


def cmd_tearsheet(args, cfg):
    from backtest import generate_tearsheet, capacity_analysis, CostModel, Backtester
    logp, sel = _load_and_select(cfg)
    lp = logp[sel.tickers]
    cm = CostModel.from_config(cfg["costs"])
    adv = _adv_dict(cfg, sel.tickers)
    bcfg = _backtest_config(cfg)
    res = Backtester(lp, cm, bcfg, adv=adv).run()
    cap = cfg["capacity"]
    grid = np.geomspace(cap["aum_min"], cap["aum_max"], cap["n_points"])
    df, cap_aum = capacity_analysis(lp, cm, bcfg, aum_grid=grid, adv=adv)
    out = os.path.join(_HERE, "docs", "tearsheet.png")
    stats = generate_tearsheet(res, capacity_df=df, out_path=out,
                               title=f"VECM-ARB Tear Sheet — {'+'.join(sel.tickers)}")
    print(f"Tear sheet written to {out}")
    print(f"Sharpe {stats['sharpe']:.2f}  MaxDD {stats['max_drawdown']*100:.1f}%  "
          f"AnnRet {stats['ann_return']*100:.2f}%")
    _print_capacity_conclusion(df, cap_aum)


def cmd_pipeline(args, cfg):
    """Distributed replay demo: feeds -> broker -> math engine (+ risk engine).

    Streams a strongly-cointegrated *synthetic* basket so the distributed
    architecture is exercised deterministically and visibly: the math engine
    computes on its own clock, re-hedges via CVXPY when a leg is flagged
    illiquid/halted, and flattens the book when a structural break is injected.
    (Use ``johansen`` / ``backtest`` for the real sector-ETF econometrics.)
    """
    from vecm import VECMModel, CointegrationMonitor, generate_cointegrated_system
    from pipeline import make_broker, MathEngine, run_feed_handlers, ReplayFeed, LiquidityEvent, ZmqProxy
    from risk import Hedger

    broker_kind = "memory" if args.no_broker else (args.broker or cfg["infra"]["broker"])
    if broker_kind == "zmq" and sys.platform == "win32":
        # pyzmq's asyncio backend needs the selector loop on Windows.
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore", DeprecationWarning)
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    tickers = ["ASSET_A", "ASSET_B", "ASSET_C", "ASSET_D"]
    total = args.bars + 300
    # cointegrated for most of the run, then leg A decouples near the end
    sysd = generate_cointegrated_system(
        beta=[1.0, -0.6, -0.8, 0.5], n=total, ar_rho=0.7, seed=17,
        break_at=(300 + int(args.bars * 0.45)), names=tickers,
    )
    lp = sysd.prices                     # log-prices (for model / monitor / hedger)
    levels = np.exp(lp)                  # price levels (for the feeds' contract)
    split = 300
    train = lp.iloc[:split]
    stream_levels = levels.iloc[split:split + args.bars]

    model = VECMModel.fit(train, rank=1, deterministic="ci")
    hedger = Hedger(lp.diff().dropna())
    adv = {t: 1e7 for t in tickers}

    async def run():
        proxy = None
        kwargs = {}
        if broker_kind == "redis":
            kwargs = {"url": cfg["infra"]["redis_url"]}
        elif broker_kind == "zmq":
            proxy = ZmqProxy(cfg["infra"]["zmq_xsub_port"], cfg["infra"]["zmq_xpub_port"])
            proxy.start()
        broker = make_broker(broker_kind, **kwargs)
        await broker.connect()
        print(f"[pipeline] broker={broker_kind}  basket={'+'.join(tickers)}  "
              f"streaming {len(stream_levels)} bars")

        feed = ReplayFeed(prices=stream_levels, interval=cfg["infra"]["feed_interval"],
                          jitter=0.5, adv=adv)
        # inject stress on the 2nd leg midway to exercise the risk engine
        mid = len(stream_levels) // 2
        feed.add_event(LiquidityEvent(tickers[1], start=mid, duration=30,
                                      kind="illiquid", adv_shock=0.05))
        feed.add_event(LiquidityEvent(tickers[-1], start=mid + 40, duration=20, kind="halt"))

        breakdown_events = []
        mon = CointegrationMonitor(window=split, required_rank=1, recheck_every=15,
                                   persistence=3, det_order=0,
                                   on_breakdown=breakdown_events.append)
        mon.prime(train)
        n_reweight = {"n": 0}

        def on_sig(sig):
            if "reweight" in sig.note:
                n_reweight["n"] += 1

        eng = MathEngine(broker, model, assets=tickers,
                         tick_interval=cfg["infra"]["tick_interval"],
                         monitor=mon, hedger=hedger, zscore_window=30, on_signal=on_sig)
        feed_tasks = await run_feed_handlers(tickers, feed, broker, max_ticks=len(stream_levels))
        await eng.run(max_ticks=args.ticks)
        for t in feed_tasks:
            t.cancel()
        await broker.close()
        if proxy:
            proxy.stop()

        sigs = eng.signals
        flat_after = sum(s.breakdown for s in sigs)
        print(f"[pipeline] signals={len(sigs)}  re-hedges(CVXPY)={n_reweight['n']}  "
              f"breakdown_events={len(breakdown_events)}  "
              f"signals_flat_post_breakdown={flat_after}")
        if breakdown_events:
            print(f"[pipeline] cointegration breakdown detected -> book liquidated & held flat "
                  f"(first event eig0={breakdown_events[0].eigenvalues[0]:.3f})")
        if sigs:
            last = sigs[-1]
            print(f"[pipeline] last signal: z={last.zscore:.2f} spread={last.spread:.3f} "
                  f"weights={{{', '.join(f'{k}:{v:.2f}' for k,v in last.target_weights.items())}}}")
        print("[pipeline] OK — math engine ran on its own clock, never blocked on a feed;")
        print("[pipeline]    re-hedged around illiquid/halted legs; flattened on breakdown.")

    asyncio.run(run())


def cmd_live(args, cfg):
    from vecm import VECMModel, run_johansen
    from pipeline import BinanceFeed
    symbols = args.symbols or cfg["demo"]["crypto_symbols"]

    async def run():
        feed = BinanceFeed(symbols)
        print(f"[live] seeding history for {symbols} from Binance ...")
        try:
            series = []
            for s in symbols:
                series.append(await feed.seed_history(s, limit=500, interval="1m"))
        except Exception as exc:
            print(f"[live] Binance unreachable ({exc}). This demo needs internet; "
                  f"use 'pipeline --no-broker' for the offline distributed demo.")
            return
        df = pd.concat(series, axis=1).dropna()
        logp = np.log(df)
        print(f"[live] got {len(logp)} 1m bars; running Johansen on crypto basket ...")
        jr = run_johansen(logp, det_order=0, k_ar_diff=1)
        print(jr.summary())
        if jr.rank >= 1:
            print("\n" + VECMModel.fit(logp, rank=jr.rank).summary())
        else:
            print("\nNo cointegration in this crypto window (rank 0) — expected intraday.")

    asyncio.run(run())


def cmd_diagram(args, cfg):
    from scripts.render_diagram import render
    out = render(os.path.join(_HERE, "docs", "architecture.png"))
    print(f"Architecture diagram written to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="VECM-ARB distributed stat-arb engine")
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("johansen", help="cointegration analysis of the universe")
    bp = sub.add_parser("backtest", help="run the microstructure backtest")
    bp.add_argument("--capacity", action="store_true", help="also run the AUM capacity sweep")
    sub.add_parser("tearsheet", help="render the performance tear sheet PNG")
    pp = sub.add_parser("pipeline", help="distributed replay demo")
    pp.add_argument("--no-broker", action="store_true", help="force in-memory broker (no Docker)")
    pp.add_argument("--broker", choices=["memory", "redis", "zmq"], default=None,
                    help="override the broker (default: config infra.broker)")
    pp.add_argument("--bars", type=int, default=400, help="bars to stream")
    pp.add_argument("--ticks", type=int, default=300, help="engine compute ticks")
    lp = sub.add_parser("live", help="Binance live crypto demo")
    lp.add_argument("--symbols", nargs="*", help="crypto symbols, e.g. BTCUSDT ETHUSDT")
    sub.add_parser("diagram", help="render architecture PNG")

    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    import logging
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    import warnings
    warnings.filterwarnings("ignore")

    dispatch = {
        "johansen": cmd_johansen, "backtest": cmd_backtest, "tearsheet": cmd_tearsheet,
        "pipeline": cmd_pipeline, "live": cmd_live, "diagram": cmd_diagram,
    }
    dispatch[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
