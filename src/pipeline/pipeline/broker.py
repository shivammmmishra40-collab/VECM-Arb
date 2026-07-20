"""Pluggable pub/sub broker.

The whole pipeline talks to a single small interface, :class:`Broker`, so the
transport is swappable:

* :class:`InMemoryBroker`  — asyncio queues, zero external deps.  Powers the
  ``--no-broker`` demo and the unit tests.
* :class:`RedisBroker`     — production default, ``redis.asyncio`` pub/sub.
* :class:`ZmqBroker`       — ZeroMQ alternative (PUB/SUB via an XSUB/XPUB proxy).

Contract
--------
``publish(channel, payload)`` is fire-and-forget.  ``subscribe(*channels)``
returns an async iterator yielding ``(channel, payload)`` where ``payload`` is
the raw JSON string.  Subscribers that fall behind must never block publishers —
each implementation drops or buffers on the subscriber side, so a slow feed can
never stall the math engine (the core "non-synchronous data" requirement).
"""

from __future__ import annotations

import asyncio
import fnmatch
from abc import ABC, abstractmethod
from typing import AsyncIterator, Optional


class Broker(ABC):
    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def publish(self, channel: str, payload: str) -> None: ...

    @abstractmethod
    def subscribe(self, *channels: str) -> "Subscription": ...

    @abstractmethod
    async def close(self) -> None: ...

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *exc):
        await self.close()


class Subscription(ABC):
    """Async iterator of ``(channel, payload)`` tuples."""

    def __aiter__(self):
        return self

    @abstractmethod
    async def __anext__(self): ...

    async def get(self, timeout: Optional[float] = None):
        """Convenience: next message or ``None`` on timeout."""
        try:
            return await asyncio.wait_for(self.__anext__(), timeout)
        except (asyncio.TimeoutError, StopAsyncIteration):
            return None

    async def aclose(self) -> None:  # pragma: no cover - overridden where needed
        pass


# --------------------------------------------------------------------------- #
# In-memory broker
# --------------------------------------------------------------------------- #
class InMemoryBroker(Broker):
    """Process-local pub/sub built on :class:`asyncio.Queue`.

    Supports ``fnmatch``-style channel wildcards (``prices.*``).  Each
    subscription has a bounded queue; when it overflows the *oldest* message is
    dropped so publishers stay non-blocking — exactly the semantics we want for
    a math engine that computes on its own clock.
    """

    def __init__(self, maxsize: int = 10_000):
        self._subs: list["_MemSub"] = []
        self._maxsize = maxsize
        self._connected = False

    async def connect(self) -> None:
        self._connected = True

    async def publish(self, channel: str, payload: str) -> None:
        for sub in list(self._subs):
            if sub.matches(channel):
                sub.offer(channel, payload)

    def subscribe(self, *channels: str) -> "_MemSub":
        sub = _MemSub(self, channels, self._maxsize)
        self._subs.append(sub)
        return sub

    def _remove(self, sub: "_MemSub") -> None:
        if sub in self._subs:
            self._subs.remove(sub)

    async def close(self) -> None:
        for sub in list(self._subs):
            await sub.aclose()
        self._connected = False


class _MemSub(Subscription):
    _SENTINEL = ("__closed__", "")

    def __init__(self, broker: InMemoryBroker, channels, maxsize: int):
        self._broker = broker
        self._patterns = list(channels)
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self._closed = False
        self.dropped = 0

    def matches(self, channel: str) -> bool:
        return any(fnmatch.fnmatchcase(channel, p) for p in self._patterns)

    def offer(self, channel: str, payload: str) -> None:
        if self._closed:
            return
        if self._queue.full():
            try:
                self._queue.get_nowait()   # drop oldest, stay non-blocking
                self.dropped += 1
            except asyncio.QueueEmpty:
                pass
        self._queue.put_nowait((channel, payload))

    async def __anext__(self):
        if self._closed and self._queue.empty():
            raise StopAsyncIteration
        item = await self._queue.get()
        if item == self._SENTINEL:
            raise StopAsyncIteration
        return item

    async def aclose(self) -> None:
        self._closed = True
        self._broker._remove(self)
        # wake any pending getter; if the queue is full there is already data to
        # drain, so a missed sentinel is harmless.
        try:
            self._queue.put_nowait(self._SENTINEL)
        except asyncio.QueueFull:
            pass


# --------------------------------------------------------------------------- #
# Redis broker
# --------------------------------------------------------------------------- #
class RedisBroker(Broker):
    """Redis pub/sub via ``redis.asyncio``.

    Uses pattern-subscribe (``psubscribe``) so ``prices.*`` fan-in works.  The
    receive loop lives on the Redis client's own connection; the math engine
    pulls from a bounded local queue, so a burst of ticks can never block it.
    """

    def __init__(self, url: str = "redis://localhost:6379/0"):
        self.url = url
        self._redis = None

    async def connect(self) -> None:
        import redis.asyncio as aioredis  # local import keeps redis optional
        self._redis = aioredis.from_url(self.url, decode_responses=True)
        await self._redis.ping()

    async def publish(self, channel: str, payload: str) -> None:
        await self._redis.publish(channel, payload)

    def subscribe(self, *channels: str) -> "_RedisSub":
        return _RedisSub(self._redis, channels)

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None


class _RedisSub(Subscription):
    def __init__(self, redis, channels):
        self._pubsub = redis.pubsub()
        self._channels = list(channels)
        self._ready = False

    async def _ensure(self):
        if not self._ready:
            await self._pubsub.psubscribe(*self._channels)
            self._ready = True

    async def __anext__(self):
        await self._ensure()
        while True:
            msg = await self._pubsub.get_message(
                ignore_subscribe_messages=True, timeout=1.0
            )
            if msg is None:
                continue
            return msg["channel"], msg["data"]

    async def aclose(self) -> None:
        try:
            await self._pubsub.aclose()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# ZeroMQ broker
# --------------------------------------------------------------------------- #
class ZmqBroker(Broker):
    """ZeroMQ PUB/SUB behind the same interface.

    Multiple publishers + multiple subscribers need a stable rendezvous, so we
    use the canonical XSUB/XPUB proxy: :class:`ZmqProxy` binds two ports,
    publishers ``PUB``->xsub_port, subscribers ``SUB``->xpub_port.  Start one
    proxy per deployment (see ``ZmqProxy``).
    """

    def __init__(self, xsub_port: int = 5557, xpub_port: int = 5558, host: str = "127.0.0.1"):
        self.pub_addr = f"tcp://{host}:{xsub_port}"   # publishers connect here
        self.sub_addr = f"tcp://{host}:{xpub_port}"   # subscribers connect here
        self._ctx = None
        self._pub = None

    async def connect(self) -> None:
        import zmq
        import zmq.asyncio
        self._ctx = zmq.asyncio.Context.instance()
        self._pub = self._ctx.socket(zmq.PUB)
        self._pub.connect(self.pub_addr)
        # allow the SUB side of the proxy to finish subscription bookkeeping
        await asyncio.sleep(0.1)

    async def publish(self, channel: str, payload: str) -> None:
        await self._pub.send_string(f"{channel} {payload}")

    def subscribe(self, *channels: str) -> "_ZmqSub":
        import zmq
        sub = self._ctx.socket(zmq.SUB)
        sub.connect(self.sub_addr)
        for ch in channels:
            # ZMQ SUB filters on a byte prefix; strip trailing wildcard.
            prefix = ch.split("*", 1)[0]
            sub.setsockopt_string(zmq.SUBSCRIBE, prefix)
        return _ZmqSub(sub)

    async def close(self) -> None:
        if self._pub is not None:
            self._pub.close(0)
            self._pub = None


class _ZmqSub(Subscription):
    def __init__(self, socket):
        self._sock = socket

    async def __anext__(self):
        raw = await self._sock.recv_string()
        channel, _, payload = raw.partition(" ")
        return channel, payload

    async def aclose(self) -> None:
        self._sock.close(0)


class ZmqProxy:
    """XSUB/XPUB forwarder that lets many PUBs reach many SUBs.

    Runs the blocking ``zmq.proxy`` on a background thread.  Call :meth:`start`
    once before publishers/subscribers connect and :meth:`stop` on shutdown.
    """

    def __init__(self, xsub_port: int = 5557, xpub_port: int = 5558, host: str = "127.0.0.1"):
        self.xsub_addr = f"tcp://{host}:{xsub_port}"
        self.xpub_addr = f"tcp://{host}:{xpub_port}"
        self._thread = None
        self._ctx = None

    def start(self) -> None:
        import threading
        import zmq

        def _run():
            self._ctx = zmq.Context()
            xsub = self._ctx.socket(zmq.XSUB)
            xsub.bind(self.xsub_addr)
            xpub = self._ctx.socket(zmq.XPUB)
            xpub.bind(self.xpub_addr)
            try:
                zmq.proxy(xsub, xpub)
            except zmq.ContextTerminated:
                pass
            finally:
                xsub.close(0)
                xpub.close(0)

        self._thread = threading.Thread(target=_run, daemon=True, name="zmq-proxy")
        self._thread.start()

    def stop(self) -> None:
        if self._ctx is not None:
            self._ctx.term()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def make_broker(kind: str = "memory", **kwargs) -> Broker:
    """Factory: ``kind`` in {"memory", "redis", "zmq"}."""
    kind = kind.lower()
    if kind in ("memory", "inmemory", "none", "nobroker"):
        return InMemoryBroker(**kwargs)
    if kind == "redis":
        return RedisBroker(**kwargs)
    if kind in ("zmq", "zeromq"):
        return ZmqBroker(**kwargs)
    raise ValueError(f"unknown broker kind: {kind!r}")
