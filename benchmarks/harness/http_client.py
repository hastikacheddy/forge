"""A minimal HTTP/1.1 client for load generation.

The first version of the harness used ``httpx``. At 64 concurrent streams it used a whole CPU core
and added up to 6.5 s (p99) of its own delay, so it was measuring itself. This client does only what
the experiments need and stays below a fifth of a core under the same load; see
docs/benchmarking.md. It talks to our own gateway only and is not a general HTTP client.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import AsyncIterator
from urllib.parse import urlsplit

IDLE_LIMIT_S = 2.0  # uvicorn closes idle connections after 5 s; stop reusing them well before that


class HttpError(Exception):
    """The connection failed or the response was not valid HTTP."""


@dataclass
class _Connection:
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    idle_since: float = 0.0

    def usable(self) -> bool:
        return (time.perf_counter() - self.idle_since < IDLE_LIMIT_S and not self.reader.at_eof()
                and not self.writer.is_closing())


@dataclass
class Response:
    status: int
    headers: dict[str, str]
    _conn: _Connection = field(repr=False)
    complete: bool = False

    async def chunks(self) -> AsyncIterator[bytes]:
        """Body parts as they arrive."""
        r = self._conn.reader
        if self.headers.get("transfer-encoding", "").lower() == "chunked":
            while True:
                size = int((await r.readuntil(b"\r\n")).split(b";")[0], 16)
                data = (await r.readexactly(size + 2))[:-2]
                if size == 0:
                    break
                yield data
        else:
            length = int(self.headers.get("content-length", "0"))
            if length:
                yield await r.readexactly(length)
        self.complete = True

    async def body(self) -> bytes:
        return b"".join([c async for c in self.chunks()])


class LoadClient:
    """Keep-alive connections, opened on demand and without a limit. Use as an async context manager."""

    def __init__(self, url: str, headers: dict[str, str]) -> None:
        u = urlsplit(url)
        assert u.hostname and u.port
        self.host, self.port = u.hostname, u.port
        self._head = "".join(f"{k}: {v}\r\n" for k, v in {"Host": u.netloc, **headers}.items())
        self._idle: list[_Connection] = []

    async def __aenter__(self) -> LoadClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        for c in self._idle:
            c.writer.close()
        self._idle.clear()

    async def _connect(self) -> _Connection:
        while self._idle:
            c = self._idle.pop()
            if c.usable():
                return c
            c.writer.close()
        return _Connection(*await asyncio.open_connection(self.host, self.port))

    async def post(self, path: str, body: bytes, headers: dict[str, str] | None = None) -> _Exchange:
        extra = "".join(f"{k}: {v}\r\n" for k, v in (headers or {}).items())
        head = (f"POST {path} HTTP/1.1\r\n{self._head}Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n{extra}\r\n")
        return _Exchange(self, head.encode("latin-1") + body)


class _Exchange:
    """``async with await client.post(...) as response``. Leaving the block before the body has been read
    closes the connection, which is how the experiments simulate a client that hangs up."""

    def __init__(self, client: LoadClient, data: bytes) -> None:
        self._client, self._data = client, data
        self._conn: _Connection | None = None
        self._response: Response | None = None

    async def __aenter__(self) -> Response:
        try:
            c = self._conn = await self._client._connect()
            c.writer.write(self._data)
            raw = (await c.reader.readuntil(b"\r\n\r\n")).decode("latin-1").split("\r\n")
            headers = {k.lower(): v.strip() for k, _, v in (x.partition(":") for x in raw[1:] if x)}
            self._response = Response(int(raw[0].split()[1]), headers, c)
            return self._response
        except (OSError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ValueError, IndexError) as e:
            self._close()
            raise HttpError(f"{type(e).__name__}: {e}") from e
        except BaseException:  # cancelled while waiting: hang up
            self._close()
            raise

    async def __aexit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, _: object) -> None:
        r, c = self._response, self._conn
        assert r is not None and c is not None
        if r.complete and r.headers.get("connection", "").lower() != "close":
            c.idle_since = time.perf_counter()
            self._client._idle.append(c)
        else:
            self._close()
        if isinstance(exc, (OSError, asyncio.IncompleteReadError, ValueError)):
            raise HttpError(f"{type(exc).__name__}: {exc}") from exc

    def _close(self) -> None:
        if self._conn is not None:
            self._conn.writer.close()
