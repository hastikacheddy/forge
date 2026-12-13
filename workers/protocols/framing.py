"""Control-plane <-> worker wire protocol.

Transport: one TCP connection per worker on 127.0.0.1. The *worker* connects
to the control plane (so a worker can never be reached by anything else),
then authenticates with a per-worker token received through its environment.

Framing: 4-byte big-endian unsigned length, then a UTF-8 JSON object with a
``"type"`` field. Frames above ``MAX_FRAME_BYTES`` are a protocol error.

Message types
-------------
control plane -> worker:
  load      {model_id, version, path, backend, backend_options, torch_threads, max_concurrency}
  unload    {}
  generate  {req_id, messages: [{role, content}], params: {...}}
  cancel    {req_id}
  shutdown  {grace_s}
worker -> control plane:
  hello      {worker_id, pid, token, protocol_version}
  loaded     {info: {...}, load_s, rss_mb}
  load_failed{code, message}
  heartbeat  {rss_mb, cpu_percent, active, loaded}
  started    {req_id, prompt_tokens}
  token      {req_id, text}
  done       {req_id, finish_reason, prompt_tokens, completion_tokens}
  error      {req_id, code, message}
  unloaded   {}
  bye        {}
"""

from __future__ import annotations

import asyncio
import json
import struct
from typing import Any

PROTOCOL_VERSION = 1
MAX_FRAME_BYTES = 1 << 20
_HEADER = struct.Struct(">I")


class ProtocolError(Exception):
    pass


def encode_frame(msg: dict[str, Any]) -> bytes:
    if "type" not in msg:
        raise ProtocolError("message has no type")
    body = json.dumps(msg, separators=(",", ":")).encode("utf-8")
    if len(body) > MAX_FRAME_BYTES:
        raise ProtocolError(f"frame of {len(body)} bytes exceeds {MAX_FRAME_BYTES}")
    return _HEADER.pack(len(body)) + body


async def read_frame(reader: asyncio.StreamReader) -> dict[str, Any]:
    """Read one frame. Raises ``asyncio.IncompleteReadError`` on EOF."""
    (n,) = _HEADER.unpack(await reader.readexactly(_HEADER.size))
    if n > MAX_FRAME_BYTES:
        raise ProtocolError(f"incoming frame of {n} bytes exceeds {MAX_FRAME_BYTES}")
    data = await reader.readexactly(n)
    try:
        msg = json.loads(data)
    except json.JSONDecodeError as e:
        raise ProtocolError(f"invalid JSON frame: {e}") from e
    if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
        raise ProtocolError("frame is not an object with a string 'type'")
    return msg


class FrameSender:
    """Ordered, non-blocking sends over a StreamWriter.

    ``send_nowait`` may be called from synchronous code (including ``finally``
    blocks of cancelled tasks); a single task performs the writes, so frames
    are never interleaved and ordering is preserved.
    """

    def __init__(self, writer: asyncio.StreamWriter) -> None:
        self._writer = writer
        self._q: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._task = asyncio.get_running_loop().create_task(self._run())
        self.closed = False

    def send_nowait(self, msg: dict[str, Any]) -> bool:
        if self.closed:
            return False
        self._q.put_nowait(encode_frame(msg))
        return True

    async def _run(self) -> None:
        try:
            while True:
                frame = await self._q.get()
                if frame is None:
                    break
                self._writer.write(frame)
                await self._writer.drain()
        except (ConnectionError, OSError):
            pass
        finally:
            self.closed = True

    async def close(self, flush_timeout: float = 2.0) -> None:
        if not self.closed:
            self._q.put_nowait(None)
            try:
                await asyncio.wait_for(asyncio.shield(self._task), flush_timeout)
            except (TimeoutError, asyncio.CancelledError):
                self._task.cancel()
        self.closed = True
        try:
            self._writer.close()
        except (ConnectionError, OSError, RuntimeError):
            pass
