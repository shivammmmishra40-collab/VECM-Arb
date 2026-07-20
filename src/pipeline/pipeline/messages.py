"""Wire messages exchanged over the broker.

Kept deliberately small and JSON-serialisable so the same payloads work over
Redis pub/sub, ZeroMQ, or the in-memory queue without special-casing.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class PriceTick:
    """A single price/quote update for one asset, as published by a feed."""

    asset: str
    ts: float                       # epoch seconds (feed clock)
    price: float                    # mid / last trade price
    bid: float = float("nan")
    ask: float = float("nan")
    size: float = 0.0               # last trade size / top-of-book size
    adv: float = float("nan")       # average daily volume (for impact model)
    halted: bool = False            # trading-halt flag
    illiquid: bool = False          # illiquid / wide-spread flag
    hard_to_borrow: bool = False    # short availability flag
    seq: int = 0                    # per-feed monotonic sequence number

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str | bytes) -> "PriceTick":
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8")
        return cls(**json.loads(raw))

    @property
    def flags(self) -> dict:
        return {
            "halted": self.halted,
            "illiquid": self.illiquid,
            "hard_to_borrow": self.hard_to_borrow,
        }


@dataclass
class SignalMessage:
    """A signal emitted by the math engine after a compute tick."""

    ts: float
    spread: float
    zscore: float
    rank: "int | None" = None
    target_weights: dict = field(default_factory=dict)
    breakdown: bool = False
    note: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str | bytes) -> "SignalMessage":
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8")
        return cls(**json.loads(raw))
