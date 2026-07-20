"""Distributed data pipeline: brokers, feed handlers, and the math engine."""

from .broker import (
    Broker,
    InMemoryBroker,
    RedisBroker,
    ZmqBroker,
    ZmqProxy,
    make_broker,
)
from .messages import PriceTick, SignalMessage
from .feed_handler import FeedHandler, run_feed_handlers
from .math_engine import MathEngine
from .sources import SyntheticFeed, BinanceFeed
from .replay import ReplayFeed, LiquidityEvent

__all__ = [
    "Broker",
    "InMemoryBroker",
    "RedisBroker",
    "ZmqBroker",
    "ZmqProxy",
    "make_broker",
    "PriceTick",
    "SignalMessage",
    "FeedHandler",
    "run_feed_handlers",
    "MathEngine",
    "SyntheticFeed",
    "BinanceFeed",
    "ReplayFeed",
    "LiquidityEvent",
]

__version__ = "0.1.0"
