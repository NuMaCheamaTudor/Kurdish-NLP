"""Live translation over one WebSocket.

Client to server
    text    {"type": "start", "source": "auto|en|ro", "targets": ["ckb", "kmr"],
             "resume": {"session": id, "seq": last event number}}      first message
            {"type": "configure", ...}, {"type": "pause"}, {"type": "stop"}
    binary  uint32 number of the first sample, then 16-bit mono samples at 16 kHz,
            all little-endian

Server to client
    loading, ready, the events of ``kurdish_nlp.speech.session``, ack, done, error
"""

from __future__ import annotations

import asyncio
import json
import logging
import struct

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from kurdish_nlp.speech.audio import from_pcm16
from kurdish_nlp.speech.segmenter import SAMPLE_RATE
from kurdish_nlp.speech.session import LANGUAGES, TARGETS, SessionError
from pydantic import ValidationError

from app.schemas.live import Configure, Control, LiveLanguage, LiveStatus, Start
from app.services.live import LiveRun, LiveService

logger = logging.getLogger("kurdish_nlp.api.live")
router = APIRouter(prefix="/api/v1", tags=["live"])

NAMES = {
    "en": ("English", "ltr"),
    "ro": ("Romanian", "ltr"),
    "ckb": ("Sorani", "rtl"),
    "kmr": ("Kurmanji", "ltr"),
}
MAX_CHUNK = 2 * SAMPLE_RATE
MAX_AHEAD = 30.0
START_SECONDS = 10.0
REFUSED, TAKEN_OVER = 4400, 4409


def languages(codes: dict[str, str]) -> list[LiveLanguage]:
    return [
        LiveLanguage(code=c, nllb_code=n, name=NAMES[c][0], direction=NAMES[c][1])
        for c, n in codes.items()
    ]


@router.get("/live", response_model=LiveStatus)
def live_status(request: Request) -> LiveStatus:
    """Whether this server can translate speech, with which models and licenses."""
    service: LiveService = request.app.state.live
    reason = service.unavailable_reason()
    return LiveStatus(
        available=reason is None,
        reason=reason,
        loaded=service.loaded,
        models=service.describe(),
        sources=languages(LANGUAGES),
        targets=languages(TARGETS),
        sample_rate=SAMPLE_RATE,
        max_chunk_samples=MAX_CHUNK,
        max_ahead_seconds=MAX_AHEAD,
        max_sessions=service.MAX_SESSIONS,
    )


@router.websocket("/live/ws")
async def live_socket(socket: WebSocket) -> None:
    # Browsers let any page open a WebSocket to localhost, CORS does not apply. They
    # always send the page's origin, so a foreign page is recognized here. Programs
    # outside a browser send none.
    origin = socket.headers.get("origin")
    if origin is not None and origin not in socket.app.state.settings.cors_origins:
        await socket.close(1008)
        return
    await socket.accept()
    service: LiveService = socket.app.state.live
    run: LiveRun | None = None
    connection = 0
    try:
        try:
            async with asyncio.timeout(START_SECONDS):
                start = parse(await socket.receive_text(), {"start": Start})
        except TimeoutError:
            raise SessionError("invalid_message", "The session was not started in time.") from None
        if reason := service.unavailable_reason():
            raise SessionError("unavailable", reason)
        if start.resume:
            run = service.resume(start.resume.session)
            missed = run.session.replay(start.resume.seq)
        else:
            if not service.loaded:
                await socket.send_json({"type": "loading"})
            run, missed = await service.open(source=start.source, targets=tuple(start.targets)), []
        connection = run.attach()
        await socket.send_json(
            {
                "type": "ready",
                "session": run.name,
                "received": run.session.received,
                "resumed": start.resume is not None,
            }
        )
        for event in missed:
            await socket.send_json(event)
        await serve(socket, run, connection)
    except WebSocketDisconnect:
        pass
    except SessionError as error:
        if run and connection == run.connection:
            run.end()
        await refuse(socket, error)
    except Exception as error:
        logger.error("live session failed: %s", type(error).__name__, exc_info=error)
        if run:
            run.end()
        await refuse(socket, SessionError("internal", "The live session failed on the server."))
    finally:
        if run:
            run.detach(connection)


async def refuse(socket: WebSocket, error: SessionError) -> None:
    try:
        await socket.send_json({"type": "error", "code": error.code, "message": str(error)})
        await socket.close(REFUSED)
    except (RuntimeError, WebSocketDisconnect):
        pass  # The client is already gone.


async def serve(socket: WebSocket, run: LiveRun, connection: int) -> None:
    """Receive here and send in a task. The sender ends the session by closing the
    socket, which ends the receiver too."""
    sender = asyncio.create_task(send(socket, run, connection))
    try:
        await receive(socket, run)
    finally:
        sender.cancel()


async def receive(socket: WebSocket, run: LiveRun) -> None:
    session = run.session
    while True:
        message = await socket.receive()
        if message["type"] == "websocket.disconnect":
            raise WebSocketDisconnect(message.get("code") or 1000)
        if (data := message.get("bytes")) is not None:
            if len(data) < 6 or len(data) % 2 or len(data) > 4 + 2 * MAX_CHUNK:
                raise SessionError("invalid_audio", "An audio message has a wrong size.")
            if not session.finished:
                session.feed(struct.unpack_from("<I", data)[0], from_pcm16(data[4:]))
        else:
            command = parse(
                message.get("text") or "",
                {"configure": Configure, "pause": Control, "stop": Control},
            )
            if command.type == "configure":
                targets = None if command.targets is None else tuple(command.targets)
                session.configure(source=command.source, targets=targets)
            elif command.type == "pause":
                if not session.finished:
                    session.pause()
            else:
                session.finish()
        run.advance()


async def send(socket: WebSocket, run: LiveRun, connection: int) -> None:
    try:
        while await send_news(socket, run, connection):
            pass
    except (WebSocketDisconnect, RuntimeError):
        pass  # The client has gone. The receiver notices that as well.


async def send_news(socket: WebSocket, run: LiveRun, connection: int) -> bool:
    """Wait for events and send them. False: nothing more will come."""
    await run.changed.wait()
    run.changed.clear()
    if connection != run.connection:
        run.changed.set()  # Meant for the connection that took over.
        await socket.close(TAKEN_OVER)
        return False
    for event in run.session.take():
        await socket.send_json(event)
    await socket.send_json(
        {"type": "ack", "received": run.session.received, "processed": run.session.processed}
    )
    if not run.complete:
        return True
    await socket.send_json({"type": "done"})
    run.end()
    await socket.close(1000)
    return False


def parse(text: str, kinds: dict[str, type]):
    try:
        if len(text) > 2000:
            raise ValueError
        value = json.loads(text)
        return kinds[value["type"]].model_validate(value)
    except (ValueError, KeyError, TypeError, ValidationError):
        raise SessionError("invalid_message", "The server did not understand a message.") from None
