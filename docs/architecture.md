# System Architecture

```mermaid
flowchart LR
    subgraph Sources["Market-data sources"]
        Y["yfinance<br/>(ETF daily)"]
        B["Binance<br/>REST + WS"]
        R["CSV replay<br/>(+ liquidity events)"]
    end

    subgraph Feeds["Feed handlers (1 asyncio task / asset)"]
        F1["feed: XLF"]
        F2["feed: XLI"]
        F3["feed: XLV"]
    end

    Y --> Feeds
    B --> Feeds
    R --> Feeds

    subgraph Broker["BROKER — pub/sub (swappable)"]
        BK["Redis  |  ZeroMQ  |  in-memory"]
    end

    Feeds -- "publish prices.&lt;ASSET&gt;" --> BK

    subgraph Engine["Math engine"]
        ME["last-known-state cache<br/>computes on own clock<br/>(never blocks a feed)"]
        MON["Cointegration monitor<br/>rolling Johansen<br/>→ BreakdownEvent"]
        ME <--> MON
    end

    BK -- "subscribe prices.* (non-blocking)" --> ME

    subgraph Risk["Risk & allocation"]
        RK["Risk engine<br/>CVXPY market-neutral<br/>leg replacement"]
        AL["Portfolio allocator /<br/>backtester<br/>z-score bands"]
        RK <--> AL
    end

    ME -- "flagged leg → re-hedge" --> RK
    ME -- "z-score signal" --> AL
    MON -- "breakdown → liquidate all" --> AL

    AL --> OUT["Outputs:<br/>tear sheet, Sharpe/DD,<br/>capacity analysis"]
```

## Data-flow rationale

1. **Feeds are independent microservices.** One asyncio task per asset publishes
   `prices.<ASSET>` to the broker. A slow or dead feed cannot stall the others.

2. **The broker decouples producers from the consumer.** Redis pub/sub in
   production; ZeroMQ (XSUB/XPUB proxy) as the alternative; an in-memory queue for
   the `--no-broker` demo and tests. All three implement the same `Broker`
   interface, so nothing upstream/downstream changes when you swap transport.

3. **The math engine never blocks.** A background consumer folds ticks into a
   per-asset *last-known-state cache*; the signal loop runs on its own clock and
   reads the latest snapshot. Non-synchronous arrival is the normal case, not an
   error path.

4. **Cointegration is re-validated on synchronised bars.** The engine reconstructs
   sequence-aligned cross-asset bars for the rolling Johansen monitor (the async
   cache is right for *signals*, but Johansen needs coherent same-instant
   observations). A sustained rank drop raises a `BreakdownEvent`.

5. **Risk reacts to microstructure.** A leg flagged illiquid/halted/hard-to-borrow
   triggers a CVXPY re-optimisation of market-neutral weights over the survivors;
   a breakdown flattens the whole book.
