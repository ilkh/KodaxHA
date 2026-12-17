"""Minimal async RTSP/RTP server for KodaxHA.

This module implements a self-contained asyncio RTSP server that bridges the
Kodak VLVL P2P UDP stream into a standard RTSP connection that Home Assistant's
stream integration (and other RTSP-capable clients) can consume.

Architecture:
  ┌──────────────┐  UDP VLVL  ┌──────────────────┐  TCP RTSP  ┌────────────┐
  │ Kodak camera │──────────►│  VLVLFrameReceiver│◄──────────►│  HA stream │
  └──────────────┘            └──────────────────┘            └────────────┘

The server listens on an OS-assigned TCP port (loopback only). One VLVL
session feeds every connected client, and it only runs while someone is
watching: it starts on the first PLAY and stops _IDLE_STOP_S after the last
client leaves (the camera is battery powered, and streaming costs power and
Wi-Fi airtime).

Protocol notes:
  • RTSP is implemented as a subset: OPTIONS / DESCRIBE / SETUP / PLAY / TEARDOWN
  • Video is delivered as RTP H264 RFC 6184 over TCP (interleaved, RFC 2326 §10.12)
  • NALUs larger than _RTP_MAX_PAYLOAD_BYTES are fragmented with FU-A (RFC 6184 §5.8)
  • RTP timestamps come from the camera's capture times, so players can smooth
    out the bursts the camera's Wi-Fi delivers frames in
  • Audio: the camera's G.722 track (Full mode) is fed to an ffmpeg subprocess
    that transcodes it to AAC and muxes it as RTP; the resulting packets are
    restamped onto the video clock and offered as a second RTSP track on
    interleaved channel 2.  If ffmpeg is unavailable the server degrades to
    video-only.
"""
from __future__ import annotations

import asyncio
import logging
import os
import random
import socket
import struct
import tempfile
import time
from typing import Any, Callable

from .vlvl import (
    CODEC_EXTRADATA,
    VLVLFrameReceiver,
    get_camera_mac,
    is_keyframe,
    get_local_ip_for,
)

_LOGGER = logging.getLogger(__name__)

_RTP_MAX_PAYLOAD_BYTES = 1400  # stay safely below typical MTU
_RTSP_SERVER_BIND_IP = "127.0.0.1"  # loopback only — HA accesses via localhost
_MAX_CLIENTS_QUEUED = 2
_IDLE_STOP_S = 30.0  # keep streaming this long after the last viewer leaves

# Reconnect backoff for the VLVL session.  A camera that refuses sessions
# (asleep, or its P2P stack stuck and offering only its cloud relay) must
# not be hammered: every request can leave a lingering session on the
# camera and make things worse.  The delay doubles on each failed attempt
# up to the cap and resets whenever a session actually delivered video.
_MIN_RECONNECT_DELAY_S = 2.0
_MAX_RECONNECT_DELAY_S = 60.0

# ── Audio pipeline constants ────────────────────────────────────────────────
_AUDIO_CHANNEL = 2          # RTSP interleaved channel for audio (video uses 0)
_AUDIO_FEED_MAX = 64        # G.722 packets buffered for ffmpeg (~4 s)
_AUDIO_CLIENT_MAX = 10      # RTP packets buffered per client (~2 s)
_AUDIO_PROBE_TIMEOUT_S = 15.0
_AUDIO_IDLE_TIMEOUT_S = 30.0  # parity with the video forwarding loop

# ── RTP helpers ────────────────────────────────────────────────────────────

def _build_rtp_packet(
    payload: bytes,
    ssrc: int,
    seq: int,
    timestamp: int,
    marker: bool = False,
) -> bytes:
    """Build a single RTP packet (RFC 3550 header + payload)."""
    flags = 0b10_0_0_0000  # version=2, no padding, no extension, CC=0
    marker_pt = (0x80 if marker else 0x00) | 96  # PT=96 (dynamic H264)
    header = struct.pack(
        "!BBHII",
        flags,
        marker_pt,
        seq & 0xFFFF,
        timestamp & 0xFFFFFFFF,
        ssrc & 0xFFFFFFFF,
    )
    return header + payload


def _rtp_interleave(channel: int, rtp: bytes) -> bytes:
    """Wrap an RTP packet in RTSP TCP interleaving framing (RFC 2326 §10.12)."""
    return struct.pack("!BBH", 0x24, channel, len(rtp)) + rtp


def _nalu_packets(nalu: bytes, ssrc: int, seq: int, ts: int) -> list[bytes]:
    """Convert one NALU into a list of RTP packets (single-NAL or FU-A).

    Returns a list of interleaved RTSP/RTP byte strings ready to write on
    the TCP socket.
    """
    result: list[bytes] = []

    # Strip any leading Annex B start code (3-byte or 4-byte)
    if nalu[:4] == b"\x00\x00\x00\x01":
        nalu = nalu[4:]
    elif nalu[:3] == b"\x00\x00\x01":
        nalu = nalu[3:]

    if not nalu:
        return result

    max_payload = _RTP_MAX_PAYLOAD_BYTES

    if len(nalu) <= max_payload:
        # Single NAL unit packet
        pkt = _build_rtp_packet(nalu, ssrc, seq, ts, marker=True)
        result.append(_rtp_interleave(0, pkt))
    else:
        # FU-A fragmentation
        nal_header = nalu[0]
        nal_body = nalu[1:]
        chunks = [
            nal_body[i : i + max_payload - 2]
            for i in range(0, len(nal_body), max_payload - 2)
        ]
        for i, chunk in enumerate(chunks):
            start = 0x80 if i == 0 else 0x00
            end = 0x40 if i == len(chunks) - 1 else 0x00
            fu_indicator = (nal_header & 0xE0) | 28  # FU-A indicator
            fu_header = start | end | (nal_header & 0x1F)
            payload = bytes([fu_indicator, fu_header]) + chunk
            marker = i == len(chunks) - 1
            pkt = _build_rtp_packet(payload, ssrc, seq + i, ts, marker=marker)
            result.append(_rtp_interleave(0, pkt))
        seq += len(chunks) - 1  # caller must handle seq advance

    return result


def _split_nalus(annex_b: bytes) -> list[bytes]:
    """Split Annex B H264 stream into individual NALUs (without start codes).

    Uses O(n) boundary detection and byte-slice extraction rather than
    byte-by-byte concatenation, so large IDR frames don't cause quadratic
    allocation overhead.
    """
    # Collect (position, start_code_length) for every start code
    positions: list[tuple[int, int]] = []
    i = 0
    n = len(annex_b)
    while i < n - 2:
        if annex_b[i : i + 4] == b"\x00\x00\x00\x01":
            positions.append((i, 4))
            i += 4
        elif annex_b[i : i + 3] == b"\x00\x00\x01":
            positions.append((i, 3))
            i += 3
        else:
            i += 1
    nalus: list[bytes] = []
    for j, (pos, sc_len) in enumerate(positions):
        start = pos + sc_len
        end = positions[j + 1][0] if j + 1 < len(positions) else n
        nalu = annex_b[start:end]
        if nalu:
            nalus.append(nalu)
    return nalus


# ── Audio pipeline (G.722 → AAC via ffmpeg) ─────────────────────────────────

class _AudioFanoutProtocol(asyncio.DatagramProtocol):
    """Receives ffmpeg's RTP datagrams and fans them out to client queues."""

    def __init__(self, pipeline: "_AudioPipeline") -> None:
        self._pipeline = pipeline

    def datagram_received(self, data: bytes, addr: Any) -> None:  # noqa: ANN001
        self._pipeline._on_rtp(data)

    def error_received(self, exc: Exception) -> None:
        _LOGGER.debug("KodaxHA audio: RTP endpoint error: %s", exc)


class _AudioPipeline:
    """Transcodes the camera's G.722 audio to AAC RTP through an ffmpeg child.

    Data flow::

        VLVL on_audio (G.722 bytes) ──► ffmpeg stdin (raw g722 demuxer)
                                          └─► native AAC encoder
                                              └─► RTP muxer ─► UDP 127.0.0.1:P
        UDP reader ─► per-client asyncio.Queue ─► client handler restamps the
        RTP timestamp onto the video clock and forwards it as RTSP-interleaved
        data on channel 2.

    SDP parameters (payload type, rtpmap, fmtp with the AudioSpecificConfig)
    are computed up-front by a short throwaway probe ffmpeg run in start():
    RTSP clients DESCRIBE before PLAY, i.e. before a single audio byte has
    flowed, while the runtime encoder only writes its SDP once it has
    decoded its first input packet.  Probe and runtime are the same binary
    with the same codec arguments and pick identical parameters; a mismatch
    at runtime is detected and logged by the fan-out.

    If ffmpeg is missing or fails, start() returns False and the server keeps
    serving video only.
    """

    def __init__(self) -> None:
        self._proc: asyncio.subprocess.Process | None = None
        self._transport: asyncio.DatagramTransport | None = None
        self._feed_q: asyncio.Queue[tuple[bytes, int]] = asyncio.Queue(
            _AUDIO_FEED_MAX
        )
        self._client_queues: list[asyncio.Queue] = []
        self._tasks: list[asyncio.Task] = []
        self._pt: int | None = None
        self._sdp_lines: list[str] = []
        self._warned_pt = False
        self._stopped = False

    # -- lifecycle ---------------------------------------------------------

    async def start(self) -> bool:
        """Probe the SDP parameters, then spawn the runtime encoder.

        Returns True when the pipeline is usable; False means video-only.
        """
        probed = await self._probe_sdp()
        if probed is None:
            return False
        self._pt, self._sdp_lines = probed

        loop = asyncio.get_running_loop()
        self._transport, _ = await loop.create_datagram_endpoint(
            lambda: _AudioFanoutProtocol(self),
            local_addr=(_RTSP_SERVER_BIND_IP, 0),
        )
        port = self._transport.get_extra_info("sockname")[1]

        try:
            self._proc = await asyncio.create_subprocess_exec(
                "ffmpeg",
                "-hide_banner",
                "-loglevel", "error",
                # Without these, avformat_find_stream_info() swallows ~25 KB
                # (≈3 s of audio at real-time pace) before returning, and the
                # transcode loop then replays it all as one burst — audio would
                # start seconds late and stay out of sync.  The raw g722
                # demuxer needs no probing: all parameters come from its
                # header, so the analysis budget can go to zero.
                "-probesize", "32",
                "-analyzeduration", "0",
                "-f", "g722", "-i", "pipe:0",
                "-c:a", "aac",
                "-f", "rtp", f"rtp://127.0.0.1:{port}",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
        except (FileNotFoundError, OSError) as err:
            _LOGGER.warning(
                "KodaxHA audio: could not start ffmpeg (%s); video only", err
            )
            self._transport.close()
            self._transport = None
            return False

        self._tasks = [
            asyncio.ensure_future(self._write_stdin()),
            asyncio.ensure_future(self._read_stderr()),
        ]
        _LOGGER.debug(
            "KodaxHA audio pipeline ready (AAC payload type %d, UDP %d)",
            self._pt, port,
        )
        return True

    async def stop(self) -> None:
        """Terminate ffmpeg, close the endpoint and wake up client forwarders."""
        self._stopped = True
        for task in self._tasks:
            task.cancel()
        self._tasks = []
        if self._transport is not None:
            self._transport.close()
            self._transport = None
        if self._proc is not None and self._proc.returncode is None:
            self._proc.kill()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=2)
            except (asyncio.TimeoutError, OSError):
                pass
        self._proc = None
        for q in list(self._client_queues):
            try:
                q.put_nowait(None)
            except asyncio.QueueFull:
                pass
        self._client_queues.clear()

    async def _probe_sdp(self) -> tuple[int, list[str]] | None:
        """Learn the RTP parameters in advance with a throwaway ffmpeg run."""
        fd, sdp_path = tempfile.mkstemp(prefix="kodaxha_audio_", suffix=".sdp")
        os.close(fd)
        # Keep the dummy UDP port bound while the probe sends, so no ICMP
        # port-unreachable bounces back at ffmpeg.
        sink = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sink.bind((_RTSP_SERVER_BIND_IP, 0))
        dummy_port = sink.getsockname()[1]
        pt: int | None = None
        media: list[str] = []
        try:
            try:
                proc = await asyncio.create_subprocess_exec(
                    "ffmpeg",
                    "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                    "-t", "0.2",
                    "-c:a", "aac",
                    "-f", "rtp", f"rtp://127.0.0.1:{dummy_port}",
                    "-sdp_file", sdp_path,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                )
            except (FileNotFoundError, OSError) as err:
                _LOGGER.warning(
                    "KodaxHA audio: ffmpeg unavailable (%s); video only", err
                )
                return None
            try:
                _, err = await asyncio.wait_for(
                    proc.communicate(), timeout=_AUDIO_PROBE_TIMEOUT_S
                )
            except asyncio.TimeoutError:
                proc.kill()
                _LOGGER.warning(
                    "KodaxHA audio: SDP probe timed out; video only"
                )
                return None
            if err:
                _LOGGER.debug("KodaxHA audio probe stderr: %r", err)

            def _read_sdp() -> list[str]:
                with open(sdp_path, encoding="utf-8", errors="replace") as f:
                    return f.read().splitlines()

            # Off the event loop: HA flags blocking file I/O in async code.
            lines = await asyncio.to_thread(_read_sdp)
            m_line = next((l for l in lines if l.startswith("m=audio")), "")
            if m_line:
                pt = int(m_line.split()[-1])
                rtpmap = next(
                    (l for l in lines if l.startswith(f"a=rtpmap:{pt} ")), None
                )
                fmtp = next(
                    (l for l in lines if l.startswith(f"a=fmtp:{pt} ")), None
                )
                media = [f"m=audio 0 RTP/AVP {pt}", "a=control:trackID=1"]
                if rtpmap:
                    media.append(rtpmap)
                if fmtp:
                    media.append(fmtp)
        except (OSError, ValueError) as err:
            _LOGGER.warning(
                "KodaxHA audio: probe SDP unreadable (%s); video only", err
            )
            pt = None
        finally:
            sink.close()
            try:
                os.unlink(sdp_path)
            except OSError:
                pass
        if pt is None or len(media) < 2:
            return None
        return pt, media

    # -- SDP for DESCRIBE ----------------------------------------------------

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    @property
    def sdp_lines(self) -> list[str]:
        """SDP media block for the audio track."""
        return list(self._sdp_lines)

    # -- data path -----------------------------------------------------------

    def feed(self, payload: bytes, capture_ms: int) -> None:
        """Queue one decrypted G.722 packet for ffmpeg.

        Called synchronously from the VLVL frame loop; never blocks — when
        ffmpeg falls behind, dropping an audio packet beats stalling video.
        """
        if self._stopped or self._proc is None:
            return
        try:
            self._feed_q.put_nowait((payload, capture_ms))
        except asyncio.QueueFull:
            pass

    def subscribe(self, q: asyncio.Queue) -> None:
        self._client_queues.append(q)

    def unsubscribe(self, q: asyncio.Queue) -> None:
        if q in self._client_queues:
            self._client_queues.remove(q)

    def _on_rtp(self, pkt: bytes) -> None:
        """Datagram hook: validate and fan one RTP packet out to clients."""
        if len(pkt) < 12 or (pkt[0] >> 6) != 2:
            return
        pt = pkt[1] & 0x7F
        if pt != self._pt:
            if not self._warned_pt:
                self._warned_pt = True
                _LOGGER.warning(
                    "KodaxHA audio: RTP payload type %d != probed %d; "
                    "check the ffmpeg build", pt, self._pt,
                )
            return
        for q in list(self._client_queues):
            try:
                q.put_nowait(pkt)
            except asyncio.QueueFull:
                pass  # slow client: drop audio rather than stall the reader

    async def _write_stdin(self) -> None:
        stdin = self._proc.stdin
        assert stdin is not None
        try:
            while True:
                payload, _capture_ms = await self._feed_q.get()
                stdin.write(payload)
                await stdin.drain()
        except OSError:
            pass  # ffmpeg died; _read_stderr reports and wakes the clients

    async def _read_stderr(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stderr is not None
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                text = line.decode(errors="replace").strip()
                if text:
                    _LOGGER.warning("KodaxHA audio (ffmpeg): %s", text)
        except asyncio.CancelledError:
            return
        except OSError:
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=2)
        except asyncio.TimeoutError:
            pass
        _LOGGER.warning(
            "KodaxHA audio: ffmpeg exited (rc=%s); audio unavailable "
            "until the integration reloads", proc.returncode,
        )
        for q in list(self._client_queues):
            try:
                q.put_nowait(None)
            except asyncio.QueueFull:
                pass


# ── RTSP session handler ────────────────────────────────────────────────────

class _RTSPClientHandler:
    """Handles a single RTSP TCP connection end-to-end."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        camera_ip: str,
        mac: str,
        local_ip: str,
        server_port: int = 0,
        subscribe: Callable[[asyncio.Queue], None] | None = None,
        unsubscribe: Callable[[asyncio.Queue], None] | None = None,
        audio_pipeline: "_AudioPipeline | None" = None,
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._camera_ip = camera_ip
        self._mac = mac
        self._local_ip = local_ip
        self._server_port = server_port
        self._subscribe = subscribe or (lambda q: None)
        self._unsubscribe = unsubscribe or (lambda q: None)
        self._audio = audio_pipeline
        self._session_id = f"{random.randint(0, 0xFFFFFFFF):08X}"
        self._ssrc = random.randint(0, 0xFFFFFFFF)
        self._rtp_seq: int = random.randint(0, 0xFFFF)
        self._rtp_ts: int = random.randint(0, 0xFFFFFFFF)
        # Audio state: set once the video clock is established, so the audio
        # forwarder can put both tracks on one timeline.
        self._audio_origin: int | None = None
        self._audio_advertised = False

    # -- RTSP request dispatcher ----------------------------------------

    async def run(self, http_session: Any) -> None:  # noqa: ANN001
        """Read and respond to RTSP requests until the connection closes."""
        try:
            while True:
                line = await asyncio.wait_for(
                    self._reader.readline(), timeout=30.0
                )
                if not line:
                    break
                line = line.decode(errors="replace").strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) < 2:
                    continue
                method = parts[0]
                url = parts[1] if len(parts) > 1 else ""
                # Read headers until blank line
                headers: dict[str, str] = {}
                while True:
                    hline = await asyncio.wait_for(
                        self._reader.readline(), timeout=5.0
                    )
                    hline = hline.decode(errors="replace").strip()
                    if not hline:
                        break
                    if ": " in hline:
                        k, _, v = hline.partition(": ")
                        headers[k.upper()] = v.strip()

                cseq = headers.get("CSEQ", "0")
                _LOGGER.debug("RTSP %s CSeq=%s", method, cseq)

                if method == "OPTIONS":
                    await self._send_response(
                        cseq,
                        "200 OK",
                        {"Public": "OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN"},
                    )
                elif method == "DESCRIBE":
                    await self._handle_describe(cseq)
                elif method == "SETUP":
                    await self._handle_setup(cseq, headers, url)
                elif method == "PLAY":
                    await self._handle_play(cseq, http_session)
                elif method == "TEARDOWN":
                    await self._send_response(cseq, "200 OK")
                    break
                else:
                    await self._send_response(cseq, "501 Not Implemented")

        except (asyncio.TimeoutError, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            self._writer.close()

    async def _handle_describe(self, cseq: str) -> None:
        base = f"rtsp://{_RTSP_SERVER_BIND_IP}:{self._server_port}/"
        sdp_parts = [
            "v=0",
            f"o=- 0 0 IN IP4 {_RTSP_SERVER_BIND_IP}",
            "s=KodaxHA Camera",
            f"c=IN IP4 {_RTSP_SERVER_BIND_IP}",
            "t=0 0",
            "m=video 0 RTP/AVP 96",
            "a=control:trackID=0",
            "a=rtpmap:96 H264/90000",
            "a=fmtp:96 packetization-mode=1",
        ]
        if self._audio is not None and self._audio.alive:
            sdp_parts.extend(self._audio.sdp_lines)
            self._audio_advertised = True
        sdp = "\r\n".join(sdp_parts) + "\r\n"
        body = sdp.encode()
        await self._send_response(
            cseq,
            "200 OK",
            {
                "Content-Type": "application/sdp",
                "Content-Base": base,
            },
            body,
        )

    async def _handle_setup(
        self, cseq: str, headers: dict[str, str], url: str
    ) -> None:
        # The server assigns interleaved channels: video on 0-1, audio on
        # 2-3 (RFC 2326 §10.12 — the response supersedes the request).
        track = url.rsplit("/", 1)[-1]
        is_audio = track.startswith("trackID=1")
        if is_audio and (self._audio is None or not self._audio.alive):
            await self._send_response(cseq, "454 Session Not Found")
            return
        channel = _AUDIO_CHANNEL if is_audio else 0
        await self._send_response(
            cseq,
            "200 OK",
            {
                "Transport": f"RTP/AVP/TCP;unicast;"
                             f"interleaved={channel}-{channel + 1}",
                "Session": self._session_id,
            },
        )

    async def _handle_play(self, cseq: str, http_session: Any) -> None:  # noqa: ANN001
        await self._send_response(
            cseq,
            "200 OK",
            {
                "Session": self._session_id,
                "Range": "npt=0.000-",
                "RTP-Info": f"url=rtsp://{_RTSP_SERVER_BIND_IP}:{self._server_port}/trackID=0;"
                            f"seq={self._rtp_seq};rtptime={self._rtp_ts}",
            },
        )
        # Subscribe to the server's continuous broadcaster.
        # Items are (frame, camera capture ms); None signals the stream ended.
        frame_q: asyncio.Queue[tuple[bytes, int] | None] = asyncio.Queue(maxsize=30)
        self._subscribe(frame_q)  # starts the camera stream if it isn't running

        # Audio: a second queue fed by the ffmpeg pipeline, forwarded on its
        # own interleaved channel by a parallel task.
        audio_q: asyncio.Queue | None = None
        audio_task: asyncio.Task | None = None
        audio_pipeline = self._audio
        if (
            self._audio_advertised
            and audio_pipeline is not None
            and audio_pipeline.alive
        ):
            audio_q = asyncio.Queue(maxsize=_AUDIO_CLIENT_MAX)
            audio_pipeline.subscribe(audio_q)
            audio_task = asyncio.ensure_future(self._forward_audio(audio_q))

        start_ts = self._rtp_ts
        base_ms: int | None = None
        last_ms = 0
        waiting_for_key = True
        try:
            while True:
                try:
                    item = await asyncio.wait_for(frame_q.get(), timeout=30.0)
                except asyncio.TimeoutError:
                    break
                if item is None:
                    break
                frame, capture_ms = item
                if waiting_for_key:
                    if not is_keyframe(frame):
                        continue  # P-frames are useless until the first keyframe
                    waiting_for_key = False
                # Stamp with the camera's capture time, not arrival time: the
                # camera's Wi-Fi delivers frames in bursts, and capture times
                # let the player show them evenly.
                if base_ms is None or not 0 <= capture_ms - last_ms < 5000:
                    # first frame, or the camera clock jumped (new session)
                    start_ts, base_ms = (self._rtp_ts + 6000) & 0xFFFFFFFF, capture_ms
                    # Expose the video timeline origin so the audio forwarder
                    # can map both tracks onto the same wall clock.
                    self._audio_origin = (start_ts * 16) // 90
                last_ms = capture_ms
                self._rtp_ts = (start_ts + (capture_ms - base_ms) * 90) & 0xFFFFFFFF
                nalus = _split_nalus(frame)
                for nalu in nalus:
                    pkts = _nalu_packets(nalu, self._ssrc, self._rtp_seq, self._rtp_ts)
                    self._rtp_seq = (self._rtp_seq + len(pkts)) & 0xFFFF
                    for pkt in pkts:
                        self._writer.write(pkt)
                await self._writer.drain()
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            pass
        finally:
            self._unsubscribe(frame_q)
            if audio_task is not None:
                audio_task.cancel()
            if audio_q is not None and audio_pipeline is not None:
                audio_pipeline.unsubscribe(audio_q)

    async def _forward_audio(self, queue: asyncio.Queue) -> None:
        """Restamp ffmpeg's RTP timestamps onto the video clock and forward.

        Both tracks must share one timeline: video carries
        ``video_start + capture_delta * 90`` on a 90 kHz clock, so an audio
        packet covering the same capture moment carries
        ``audio_start + capture_delta * 16`` on the 16 kHz clock, where
        ``audio_start = video_start * 16 / 90``.

        The mapping baseline is re-captured whenever the video timeline
        (re)starts (``_audio_origin`` changes): the first audio packet seen
        after that point covers the origin moment, so it becomes the new
        baseline and everything after it is placed relative to it.  The
        encoder process outlives individual viewing sessions and its RTP
        timestamps keep running, so a single global "first packet ever"
        baseline would place a later session's audio seconds (or minutes)
        ahead of its fresh video origin — the audio would play late and the
        player's A/V sync would break.

        Packets that arrive before the video clock is established (first
        keyframe of a session) are skipped — that is the first few hundred
        milliseconds of a viewing session at most.
        """
        seen_origin: int | None = None
        baseline: int | None = None
        try:
            while True:
                pkt = await asyncio.wait_for(
                    queue.get(), timeout=_AUDIO_IDLE_TIMEOUT_S
                )
                if pkt is None:
                    break
                origin = self._audio_origin
                if origin is None:
                    continue  # video clock not established yet
                ts = struct.unpack_from("!I", pkt, 4)[0]
                if origin != seen_origin:
                    # video timeline (re)started — this packet covers the
                    # origin moment; make it the new baseline
                    seen_origin = origin
                    baseline = ts
                new_ts = (ts - baseline + origin) & 0xFFFFFFFF
                pkt = pkt[:4] + struct.pack("!I", new_ts) + pkt[8:]
                self._writer.write(_rtp_interleave(_AUDIO_CHANNEL, pkt))
                await self._writer.drain()
        except (
            ConnectionResetError,
            BrokenPipeError,
            asyncio.CancelledError,
            asyncio.TimeoutError,
        ):
            pass

    # -- RTSP response builder ------------------------------------------

    async def _send_response(
        self,
        cseq: str,
        status: str,
        extra_headers: dict[str, str] | None = None,
        body: bytes | None = None,
    ) -> None:
        lines = [
            f"RTSP/1.0 {status}",
            f"CSeq: {cseq}",
            "Server: KodaxHA/1.0",
        ]
        if extra_headers:
            for k, v in extra_headers.items():
                lines.append(f"{k}: {v}")
        # Add Content-Length only if not already supplied in extra_headers
        if body and (
            not extra_headers or "Content-Length" not in {k.title() for k in extra_headers}
        ):
            lines.append(f"Content-Length: {len(body)}")
        lines.append("")  # blank line
        lines.append("")
        response = "\r\n".join(lines).encode()
        self._writer.write(response)
        if body:
            self._writer.write(body)
        await self._writer.drain()


# ── Public server class ────────────────────────────────────────────────────

class KodaxRTSPServer:
    """Async RTSP server bound to loopback; bridges VLVL → RTSP for one camera.

    Lifecycle:
        server = KodaxRTSPServer(camera_ip="192.168.1.100")
        await server.start(http_session)         # binds port, starts serving
        rtsp_url = server.rtsp_url               # e.g. "rtsp://127.0.0.1:PORT/"
        await server.stop()                      # shuts down cleanly
    """

    def __init__(self, camera_ip: str) -> None:
        self._camera_ip = camera_ip
        self._mac: str | None = None
        self._local_ip: str = get_local_ip_for(camera_ip)
        self._server: asyncio.AbstractServer | None = None
        self._port: int = 0
        self._http_session: Any = None
        # Fan-out broadcaster: one VLVL session feeds all connected RTSP
        # clients.  Each client owns one asyncio.Queue in _client_queues; the
        # _stream_loop task (running only while there are clients) broadcasts
        # every received frame to all of them.
        self._client_queues: list[asyncio.Queue] = []
        self._resync: set[asyncio.Queue] = set()  # slow clients waiting for a keyframe
        self._stream_task: asyncio.Task | None = None
        self._idle_timer: asyncio.TimerHandle | None = None
        # Most recent keyframe while streaming, for thumbnails without opening
        # a competing VLVL session.
        self._last_frame: bytes | None = None
        self._last_frame_at = 0.0
        # Current reconnect backoff delay (seconds); persists across _stream_loop
        # restarts so a stuck camera is not re-probed every time the HA stream
        # worker reconnects.
        self._reconnect_delay = _MIN_RECONNECT_DELAY_S
        # G.722 → AAC audio pipeline (None when ffmpeg is unavailable).
        self._audio: _AudioPipeline | None = None

    @property
    def rtsp_url(self) -> str | None:
        """Return the RTSP URL clients should use, or None if not started."""
        if self._port:
            return f"rtsp://{_RTSP_SERVER_BIND_IP}:{self._port}/"
        return None

    @property
    def is_streaming(self) -> bool:
        """True while the camera stream is running (someone is watching)."""
        return self._stream_task is not None and not self._stream_task.done()

    def get_last_frame(self) -> bytes | None:
        """Return the latest keyframe while streaming, or None.

        Used by async_camera_image to produce JPEG thumbnails without opening
        a competing VLVL session.  Frames older than a few seconds (stream
        stalled or stopped) are not returned.
        """
        if self.is_streaming and time.monotonic() - self._last_frame_at < 5:
            return self._last_frame
        return None

    # -- on-demand streaming -------------------------------------------

    def _add_client(self, queue: asyncio.Queue) -> None:
        self._client_queues.append(queue)
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None
        if not self.is_streaming:
            _LOGGER.debug("KodaxRTSPServer: viewer connected, starting camera stream")
            self._stream_task = asyncio.ensure_future(self._stream_loop())

    def _remove_client(self, queue: asyncio.Queue) -> None:
        if queue in self._client_queues:
            self._client_queues.remove(queue)
        self._resync.discard(queue)
        if not self._client_queues and self._idle_timer is None and self.is_streaming:
            # Linger briefly: HA's stream worker often reconnects straight away.
            self._idle_timer = asyncio.get_running_loop().call_later(
                _IDLE_STOP_S, self._stop_if_idle
            )

    def _stop_if_idle(self) -> None:
        self._idle_timer = None
        if not self._client_queues and self._stream_task is not None:
            _LOGGER.debug("KodaxRTSPServer: no viewers, stopping camera stream")
            self._stream_task.cancel()
            self._stream_task = None

    async def start(self, http_session: Any) -> bool:  # noqa: ANN001
        """Bind the RTSP port and start accepting clients.

        Returns True if the server started successfully.
        """
        self._http_session = http_session

        # Resolve MAC address
        self._mac = await get_camera_mac(self._camera_ip, http_session)
        if not self._mac:
            _LOGGER.error(
                "KodaxRTSPServer: could not resolve MAC address for %s",
                self._camera_ip,
            )
            return False

        try:
            self._server = await asyncio.start_server(
                self._handle_client,
                _RTSP_SERVER_BIND_IP,
                0,  # OS picks a free port
                limit=64 * 1024,
                backlog=_MAX_CLIENTS_QUEUED,
            )
        except OSError as err:
            _LOGGER.error("KodaxRTSPServer: failed to bind: %s", err)
            return False

        # Retrieve the assigned port
        sockets = self._server.sockets
        if sockets:
            self._port = sockets[0].getsockname()[1]

        # Audio pipeline: probe the SDP parameters and spawn the ffmpeg
        # transcoder.  Failures degrade to video-only, never fatal.
        self._audio = _AudioPipeline()
        try:
            if not await self._audio.start():
                _LOGGER.warning(
                    "KodaxHA audio disabled (pipeline probe failed); video only"
                )
                self._audio = None
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning(
                "KodaxHA audio pipeline failed to start (%s); video only", exc
            )
            self._audio = None

        _LOGGER.info(
            "KodaxRTSPServer started on %s:%d for camera %s (MAC %s)",
            _RTSP_SERVER_BIND_IP,
            self._port,
            self._camera_ip,
            self._mac,
        )
        # The camera stream itself starts when the first client sends PLAY.
        return True

    async def stop(self) -> None:
        """Cancel the broadcaster task, drain client queues, and close."""
        self._reconnect_delay = _MIN_RECONNECT_DELAY_S
        if self._audio is not None:
            await self._audio.stop()
            self._audio = None
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None
        if self._stream_task is not None:
            self._stream_task.cancel()
            try:
                await self._stream_task
            except asyncio.CancelledError:
                pass
            self._stream_task = None
        # Signal any waiting RTSP clients that the stream has ended.
        for q in list(self._client_queues):
            try:
                q.put_nowait(None)
            except asyncio.QueueFull:
                pass
        self._client_queues.clear()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
            self._port = 0
            _LOGGER.debug("KodaxRTSPServer stopped for %s", self._camera_ip)

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Dispatch each incoming RTSP connection to a handler coroutine."""
        peer = writer.get_extra_info("peername")
        _LOGGER.debug("RTSP client connected from %s", peer)
        handler = _RTSPClientHandler(
            reader,
            writer,
            self._camera_ip,
            self._mac,  # type: ignore[arg-type]
            self._local_ip,
            self._port,
            subscribe=self._add_client,
            unsubscribe=self._remove_client,
            audio_pipeline=self._audio,
        )
        await handler.run(self._http_session)
        _LOGGER.debug("RTSP client disconnected from %s", peer)

    async def _stream_loop(self) -> None:
        """Receive VLVL frames and broadcast them to all subscribers.

        Opens a single VLVL session and fans every frame out to all
        per-client asyncio.Queue instances in self._client_queues.  When the
        session ends (timeout or error) it waits then reopens.  Runs
        while there are viewers; cancelled by _stop_if_idle() or stop().

        Failed attempts back off exponentially (self._reconnect_delay):
        a camera that refuses sessions must not be probed every couple of
        seconds — each request can leave a lingering session on the camera
        and worsen the situation.  The delay resets as soon as a session
        actually delivers video.
        """
        while True:
            rx = VLVLFrameReceiver(
                self._camera_ip,
                self._local_ip,
                self._mac,  # type: ignore[arg-type]
            )
            try:
                opened = await rx.open(self._http_session)
            except asyncio.CancelledError:
                rx.close()
                return
            if not opened:
                # Camera refused the session (asleep, or its P2P stack is
                # stuck): wait it out with exponential backoff.
                try:
                    await asyncio.sleep(self._reconnect_delay)
                except asyncio.CancelledError:
                    return
                self._reconnect_delay = min(
                    self._reconnect_delay * 2, _MAX_RECONNECT_DELAY_S
                )
                continue

            frames_received = 0
            audio_feed = self._audio.feed if self._audio is not None else None
            try:
                async for frame, capture_ms in rx.frame_stream(
                    with_timestamps=True, on_audio=audio_feed
                ):
                    frames_received += 1
                    key = is_keyframe(frame)
                    if key:
                        self._last_frame = frame  # thumbnails need a keyframe
                        self._last_frame_at = time.monotonic()
                    for q in list(self._client_queues):
                        if q in self._resync:
                            if not key:
                                continue
                            self._resync.discard(q)
                        try:
                            q.put_nowait((frame, capture_ms))
                        except asyncio.QueueFull:
                            # A slow client can't skip a P-frame without
                            # smearing: drop its backlog and restart it at the
                            # next keyframe instead.
                            while not q.empty():
                                q.get_nowait()
                            if key:
                                q.put_nowait((frame, capture_ms))
                            else:
                                self._resync.add(q)
            except asyncio.CancelledError:
                rx.close()
                return  # server shutting down
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("VLVL broadcaster error: %s", exc)
            finally:
                rx.close()

            # A session that delivered video gets a brief cooldown; one that
            # never delivered anything backs off exponentially.
            if frames_received:
                self._reconnect_delay = _MIN_RECONNECT_DELAY_S
            try:
                await asyncio.sleep(self._reconnect_delay)
            except asyncio.CancelledError:
                return
            if not frames_received:
                self._reconnect_delay = min(
                    self._reconnect_delay * 2, _MAX_RECONNECT_DELAY_S
                )
