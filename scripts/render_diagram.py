"""Render the system architecture diagram to a PNG (no external mermaid CLI).

The canonical source of truth is the mermaid block in the README / docs; this
script draws an equivalent PNG with matplotlib so the diagram renders anywhere
without Node/mermaid installed.
"""

from __future__ import annotations

import os


def render(out_path: str = "docs/architecture.png") -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7.5)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                           linewidth=1.4, edgecolor="#222", facecolor=color, alpha=0.95)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9,
                wrap=True)

    def arrow(x1, y1, x2, y2, style="-|>", color="#333"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                     mutation_scale=14, lw=1.3, color=color, shrinkA=2, shrinkB=2))

    ax.text(6.5, 7.2, "VECM-ARB — Distributed Cross-Asset Statistical Arbitrage",
            ha="center", fontsize=13, fontweight="bold")

    # column 1: data sources / feeds
    feeds = ["yfinance\n(ETF daily)", "Binance\nREST+WS", "CSV replay\n(+events)"]
    for i, f in enumerate(feeds):
        box(0.3, 5.3 - i * 1.3, 2.0, 0.95, f, "#cfe8ff")
    box(0.3, 0.9, 2.0, 0.95, "Feed handlers\n(1 asyncio\ntask / asset)", "#a9d3ff")
    for i in range(3):
        arrow(2.3, 5.77 - i * 1.3, 3.0, 4.0)

    # column 2: broker
    box(3.1, 2.6, 2.2, 2.0, "BROKER\n(pub/sub)\n\nRedis  |  ZeroMQ\n|  in-memory",
        "#ffe6a7")
    arrow(2.3, 1.37, 3.1, 3.0)          # feed handlers -> broker
    ax.text(4.2, 4.75, "prices.<ASSET>", ha="center", fontsize=7.5, style="italic")

    # column 3: math engine
    box(5.6, 3.7, 2.7, 1.5,
        "MATH ENGINE\nlast-known-state cache\ncomputes on own clock\n(never blocks a feed)",
        "#c8f0c8")
    box(5.6, 1.9, 2.7, 1.4,
        "COINTEGRATION\nMONITOR\nrolling Johansen\n-> BreakdownEvent",
        "#f6c9c9")
    arrow(5.3, 3.9, 5.6, 4.3)           # broker -> engine
    arrow(6.95, 3.7, 6.95, 3.3, style="<|-|>")  # engine <-> monitor

    # column 4: risk + allocator
    box(8.7, 3.9, 2.4, 1.4,
        "RISK ENGINE\nCVXPY re-hedge\nmarket-neutral\nleg replacement", "#e6ccff")
    box(8.7, 1.9, 2.4, 1.4,
        "PORTFOLIO\nALLOCATOR /\nBACKTESTER\nz-score bands", "#ffd9b3")
    arrow(8.3, 4.5, 8.7, 4.6)           # engine -> risk
    arrow(8.3, 3.9, 8.7, 2.6)           # engine -> allocator
    arrow(9.9, 3.9, 9.9, 3.3, style="<|-|>")  # risk <-> allocator

    # outputs
    box(11.3, 2.6, 1.5, 2.0,
        "OUTPUTS\ntear sheet\nSharpe/DD\ncapacity\nanalysis", "#dddddd")
    arrow(11.1, 2.6, 11.3, 3.2)

    # breakdown protocol callout
    ax.text(6.95, 1.75, "on BreakdownEvent: liquidate all -> flat", ha="center",
            fontsize=7.5, color="#a00000")

    ax.text(6.5, 0.3,
            "Feeds publish asynchronously; the engine subscribes without blocking and "
            "computes on its own tick. Liquidity events trigger CVXPY re-hedging; "
            "cointegration breakdown flattens the book.",
            ha="center", fontsize=8, style="italic", color="#444")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    print(render())
