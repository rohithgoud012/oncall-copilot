"""A websocket on its own asyncio loop, usable from plain threads.

The pipeline's decode threads are synchronous; the cloud speech engine needs a socket. The
loop runs in a daemon thread: ``send()`` queues an outbound message, inbound JSON messages
land in ``inbox``. A dropped socket sets ``alive`` False and keeps the reason in ``error``.
"""
from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading

_log = logging.getLogger(__name__)
CONNECT_TIMEOUT_S = 10.0


class WsLink:
    def __init__(self, url: str, headers: dict[str, str]) -> None:
        self.inbox: queue.Queue[dict] = queue.Queue()
        self.error: BaseException | None = None
        self._url, self._headers = url, headers
        self._loop = asyncio.new_event_loop()
        self._out: asyncio.Queue | None = None
        self._ready = threading.Event()
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._main, name="stt-socket", daemon=True)

    def start(self) -> None:
        """Connect; ConnectionError if the socket does not open in time."""
        self._thread.start()
        if not self._ready.wait(CONNECT_TIMEOUT_S) or self.error is not None:
            err = self.error
            self.close()
            raise ConnectionError(f"speech socket connect failed: {err!r}")

    @property
    def alive(self) -> bool:
        return not self._closed.is_set()

    def send(self, msg: dict) -> None:
        if not self.alive or self._out is None:
            raise ConnectionError(f"speech socket closed: {self.error!r}")
        self._loop.call_soon_threadsafe(self._out.put_nowait, json.dumps(msg))

    def close(self) -> None:
        self._closed.set()
        if not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(
                    lambda: [t.cancel() for t in asyncio.all_tasks(self._loop)])
            except RuntimeError:  # the loop closed between the check and the call
                pass

    def _main(self) -> None:
        try:
            self._loop.run_until_complete(self._run())
        except asyncio.CancelledError:
            pass
        finally:
            self._closed.set()
            self._ready.set()
            self._loop.close()

    async def _run(self) -> None:
        import websockets  # lazy: only the cloud backend needs it
        self._out = asyncio.Queue()
        try:
            async with websockets.connect(self._url, additional_headers=self._headers,
                                          max_size=None) as ws:
                self._ready.set()
                sender = asyncio.create_task(self._pump(ws))
                try:
                    async for raw in ws:
                        try:
                            self.inbox.put(json.loads(raw))
                        except ValueError:
                            _log.warning("speech socket: non-JSON message ignored")
                finally:
                    sender.cancel()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.error = e

    async def _pump(self, ws) -> None:
        while True:
            await ws.send(await self._out.get())
