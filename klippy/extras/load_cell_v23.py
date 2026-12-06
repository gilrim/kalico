# Z homing with the Creality K1-MAX-L_V23 leveling board
#
# Copyright (C) 2026 gilrim
#
# This file may be distributed under the terms of the GNU GPLv3 license.
#
# The K1-MAX-L_V23 leveling board (CH32V203 + 4x CS1237) runs Creality's own
# Klipper build ("CTF_V1.0.0.16.20250320") with the prtouch_v3 command set. It
# has no Kalico MCU port in this tree, and a Klipper `reset` parks it in an IAP
# bootloader for ~60s, so it is not configured as an [mcu]. This module owns
# its serial port instead, from a worker thread so the reactor never blocks.
#
# Probing: tare the summed force of the four cells, step Z down (coarse, back
# off, fine) reading the settled force after each step, and fit a line through
# the fine steps past contact. The bed is compliant, so force rises linearly
# with depth; the zero-force intercept of that line is the contact height.
# K1 Max verification on 2026-11-16: five-tap ranges 6.3-21.6um. See the
# companion V23 verification record for conditions and historical results.
#
# Protocol reconstructed from Creality's prtouch_v3_wrapper (X2000E firmware
# V1.1.0.27) and the board's data dictionary.
import binascii
import json
import logging
import math
import queue
import statistics
import threading
import time
import zlib
from collections import deque

import serial

from klippy import msgproto

MSG_MIN, MSG_MAX, MSG_SYNC = 5, 64, 0x7E
IDENTIFY_CHUNK = 40
# Creality prtouch_v3 protocol defaults for CS1237 boards (pres_cfg_regs 0x3C = 1280Hz/PGA128):
# acq_tkms 0.78125ms when cfg_regs & 0x30 == 0x30, ded_tkms 128
DEFAULT_CFG_REGS = 60
ACQ_MS_FAST, ACQ_MS_SLOW = 0.78125, 1.5625
DEAD_MS = 128
DISCARD_SAMPLES = 20  # first samples after start can read doubled
CHANNELS_MAX = 4
# Sanity floor for a measurement window: the real per-channel sample rate is
# serial-link-limited, not the configured acq rate (observed ~650-680/s vs a
# naive ~1280/s from acq_tick on a K1 Max), so this only needs to catch a
# near-empty window (stall/backlog), not validate full throughput.
MIN_SAMPLES_PER_MEASUREMENT = 5
# Fraction of fit_min_force treated as "relieved" before re-taring after the
# coarse backoff. fit_min_force itself is deliberately well above the real
# noise floor (chosen so only confidently-loaded points enter the line fit,
# e.g. 2000 vs ~500 counts of measured noise on a K1 Max), so reusing it
# directly as the unloaded threshold let up to that much residual bias into
# the tare -- on a ~220 counts/um bed, enough to measurably shift contact.
BACKOFF_RELIEVED_FRACTION = 0.25
BASELINE_READINGS = 5
CLOCK_SYNC_INTERVAL = 5.0
# Conservative frequency uncertainty between clock queries (1000 ppm).
CLOCK_DRIFT = 0.001
# A gap this large between drain cycles means the worker fell behind, not
# just normal jitter around the short poll cadence while streaming; samples
# read right after it are dropped rather than trusted as fresh.
DRAIN_STALL_THRESHOLD = 0.2
# Publish decoded samples promptly: a 50ms collection batch consumed one
# third of the freshness window before the worker exposed any of its data.
DRAIN_INTERVAL = 0.01
SAMPLE_HISTORY_LIMIT = 20000
MEASUREMENT_RETRY_INTERVAL = 0.02


######################################################################
# Klipper wire protocol (minimal, host side)
######################################################################


# Klipper's reflected CRC-16 (initial value 0xffff) is equivalent to
# crc_hqx with the input bytes and final word reflected. Both translation
# and CRC run in C; the old per-byte Python loop dominated decoding on x2000.
CRC_REVERSE8 = bytes(int(format(i, "08b")[::-1], 2) for i in range(256))


def crc16(data):
    crc = binascii.crc_hqx(data.translate(CRC_REVERSE8), 0xFFFF)
    return (CRC_REVERSE8[crc & 0xFF] << 8) | CRC_REVERSE8[crc >> 8]


def encode_vlq(v):
    out = []
    msgproto.PT_int32().encode(out, v)
    return bytes(out)


def decode_vlq(buf, pos):
    return msgproto.PT_int32().parse(buf, pos)


def build_block(seq, payload):
    if len(payload) > MSG_MAX - MSG_MIN:
        raise ValueError("board command exceeds frame size")
    blk = bytes([len(payload) + MSG_MIN, 0x10 | (seq & 0x0F)]) + payload
    c = crc16(blk)
    return blk + bytes([c >> 8, c & 0xFF, MSG_SYNC])


def split_blocks(buf):
    """Return (payloads, sequence nibbles, leftover bytes)."""
    payloads, seqs = [], []
    while buf:
        n = buf[0]
        if not MSG_MIN <= n <= MSG_MAX:
            buf = buf[1:]
            continue
        if len(buf) < n:
            break
        blk = buf[:n]
        if (
            blk[1] & 0xF0 == 0x10
            and blk[-1] == MSG_SYNC
            and crc16(blk[:-3]) == (blk[-3] << 8 | blk[-2])
        ):
            payloads.append(blk[2:-3])
            seqs.append(blk[1] & 0x0F)
            buf = buf[n:]
        else:
            buf = buf[1:]
    return payloads, seqs, buf


class MessageParser:
    """Use Kalico's dictionary, enum, VLQ and message-format implementation.

    The small framing layer above retains the native CRC hot path needed on
    x2000 hosts; it does not change msgproto globally.
    """

    def __init__(self, dictionary):
        self.dictionary = dictionary
        self.parser = msgproto.MessageParser()
        self.parser.process_identify(
            json.dumps(dict({"commands": {}, "responses": {}}, **dictionary)),
            decompress=False,
        )
        self.commands = {
            fmt.split()[0] for fmt in dictionary.get("commands", {})
        }

    def pin(self, name):
        try:
            return self.parser.get_enumerations()["pin"][name]
        except KeyError:
            raise ValueError(f"unknown pin {name}")

    def encode(self, name, **args):
        if name not in self.commands:
            raise ValueError(f"board firmware has no '{name}' command")
        fmt = self.parser.messages_by_name[name]
        return bytes(fmt.encode_by_name(**args))

    def decode(self, payload):
        msgs, pos = [], 0
        while pos < len(payload):
            msgid, _ = decode_vlq(payload, pos)
            fmt = self.parser.messages_by_id.get(msgid)
            if fmt is None:
                raise ValueError("unknown board response %d" % msgid)
            vals, pos = fmt.parse(payload, pos)
            if pos > len(payload):
                raise ValueError("truncated board response")
            msgs.append((fmt.name, vals))
        return msgs


def unzip_data(data, signed):
    """prtouch sample packing: data[0] = count, 2-bit length codes (stored
    from the end of the header backwards), little endian delta coded values.
    """
    n = data[0]
    ptr = int(math.ceil(n / 4.0)) + 1
    idx, out = ptr, []
    for i in range(n):
        code = data[ptr - ((i >> 2) + 1)] >> ((i & 3) << 1)
        v_len = 1 + (code & 3)
        if idx + v_len > len(data):
            raise ValueError("truncated pressure sample packet")
        v = int.from_bytes(data[idx : idx + v_len], "little", signed=True)
        out.append(v + (out[-1] if out else 0))
        idx += v_len
    return out if signed else [v & 0xFFFFFFFF for v in out]


def board_config(parser, probe):
    commands = [parser.encode("allocate_oids", count=1)]
    for idx, (clk, sdo) in enumerate(probe.channel_pins):
        commands.append(
            parser.encode(
                "config_prtouch_pres",
                oid=0,
                idx=idx,
                swp_pin=probe.swap_pin,
                clk_pin=clk,
                sdo_pin=sdo,
            )
        )
    # Fingerprint the exact ordered wire configuration, with a schema tag.
    crc = (
        zlib.crc32(
            b"load_cell_v23:1\0"
            + b"".join(bytes([len(cmd)]) + cmd for cmd in commands)
        )
        & 0xFFFFFFFF
    )
    return commands, crc


class BoardClock:
    """Lower bounds on acquisition time from MCU clock queries.

    A queried clock is sampled after the request was sent. Using send time
    and allowing clock drift makes the estimate conservative even if the
    response or sample was buffered. Never anchor samples to their arrival.
    """

    def __init__(self, freq):
        self.freq = freq
        self.tick = self.sent = None

    def update(self, tick, sent):
        self.tick, self.sent = tick, sent

    def sample_time(self, tick, received):
        if (
            self.sent is None
            or received - self.sent > CLOCK_SYNC_INTERVAL + 1.0
        ):
            raise ValueError("board sample clock is stale")
        delta = ((tick - self.tick + 0x80000000) & 0xFFFFFFFF) - 0x80000000
        rate = self.freq * (
            1.0 + CLOCK_DRIFT if delta >= 0 else 1.0 - CLOCK_DRIFT
        )
        timestamp = self.sent + delta / rate
        if timestamp > received:
            raise ValueError("board sample clock moved unexpectedly")
        return timestamp


def fit_contact(points, fit_min):
    """Fit force = k * (z0 - z) through the points above fit_min and return
    (z0, k per mm, n, maximum residual in mm), or None for invalid data."""
    if any(not math.isfinite(v) for point in points for v in point):
        return None
    pts = [(z, f) for z, f in points if f > fit_min]
    n = len(pts)
    if n < 3:
        return None
    mz = sum(z for z, _ in pts) / n
    mf = sum(f for _, f in pts) / n
    sxx = sum((z - mz) ** 2 for z, _ in pts)
    if not sxx:
        return None
    slope = sum((z - mz) * (f - mf) for z, f in pts) / sxx
    if slope >= 0:
        return None
    error = max(abs(f - (mf + slope * (z - mz))) for z, f in pts)
    return mz - mf / slope, -slope, n, error / -slope


def resolve_backoff(
    measure_force, step, size, max_back, fit_min_force, clearance=None
):
    """Step back (via step(dz), dz > 0) in increments of `size` (the last one
    clipped to `max_back`) until force relieves to `fit_min_force` or
    `max_back` is used up; return the force actually reached.

    The bed is compliant, so a single fixed backoff isn't always enough to
    clear contact on a softer bed, and re-taring while still loaded biases
    the whole fit by the residual force. The caller decides whether the
    returned force means it's safe to re-tare.
    """
    moved = 0.0
    force = measure_force()
    while True:
        if abs(force) <= fit_min_force or moved >= max_back - 1.0e-9:
            # A single noisy reading must not decide whether contact relieved.
            force = statistics.median([force, measure_force(), measure_force()])
            if abs(force) <= fit_min_force:
                # Gain physical clearance before re-taring, rather than
                # absorbing the allowed noise band as residual contact load.
                if moved < max_back - 1.0e-9:
                    dz = min(
                        size if clearance is None else clearance,
                        max_back - moved,
                    )
                    step(dz)
                    moved += dz
                    force = statistics.median(
                        [measure_force() for _ in range(3)]
                    )
                if abs(force) <= fit_min_force:
                    return force
        if moved >= max_back - 1.0e-9:
            return force
        dz = min(size, max_back - moved)
        step(dz)
        moved += dz
        force = measure_force()


class BoardLink:
    """Stop-and-wait Klipper transport, owned only by the worker thread."""

    def __init__(self, port, baud, check_active):
        self.check_active = check_active
        self.ser = serial.Serial(
            port, baud, timeout=0.05, write_timeout=0.1, exclusive=True
        )
        self.seq = 0
        self.mcu_seq = None
        self.buf = b""
        self.pending = deque()
        self.uncertain = True
        self.last_query_sent = None
        self.parser = MessageParser(
            {
                "commands": {"identify offset=%u count=%c": 1},
                "responses": {"identify_response offset=%u data=%.*s": 0},
            }
        )

    def close(self):
        self.ser.close()

    def read_frames(self, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.check_active()
            while self.pending:
                payload, seq, received = self.pending.popleft()
                self.mcu_seq = seq
                yield payload, seq, received
            self.buf += self.ser.read(max(1, self.ser.in_waiting))
            received = time.monotonic()
            payloads, seqs, self.buf = split_blocks(self.buf)
            self.pending.extend(
                (p, seq, received) for p, seq in zip(payloads, seqs)
            )
            while self.pending:
                payload, seq, received = self.pending.popleft()
                self.mcu_seq = seq
                yield payload, seq, received

    def read_payloads(self, timeout):
        for payload, seq, received in self.read_frames(timeout):
            if payload:
                yield payload

    def synchronize(self):
        # An empty frame has no side effects even if our sequence is stale.
        # Only this explicit connection/recovery boundary adopts a MCU seq.
        self.check_active()
        self.pending.clear()
        self.buf = b""
        self.ser.reset_input_buffer()
        for _ in range(3):
            self.ser.write(bytes([MSG_SYNC]) * 3 + build_block(self.seq, b""))
            for payload, seq, received in self.read_frames(0.3):
                if not payload:
                    self.seq = seq
                    self.uncertain = False
                    return
        raise serial.SerialException("no board sequence acknowledgement")

    def _transaction(
        self,
        payload,
        want=None,
        match=None,
        tries=3,
        timeout=0.5,
        retry_read=False,
    ):
        if self.uncertain:
            raise serial.SerialException(
                "board sequence is uncertain; reconnect"
            )
        self.pending.clear()
        frame = build_block(self.seq, payload)
        expected = (self.seq + 1) & 15
        self.uncertain = True
        self.last_query_sent = time.monotonic()
        for attempt in range(tries):
            self.check_active()
            if attempt and retry_read and not self.uncertain:
                # Acknowledged read with a missing reply: a new read is safe.
                # Only get_clock opts in. Start/stop/configuration retries
                # retain their original frame and cannot run twice.
                frame = build_block(self.seq, payload)
                expected = (self.seq + 1) & 15
                self.uncertain = True
                self.last_query_sent = time.monotonic()
            # Retransmit identical bytes. An accepted command must NEVER
            # be retried under the next sequence after losing its response.
            self.ser.write(frame)
            for reply, seq, received in self.read_frames(timeout):
                if seq != expected:
                    continue
                self.seq = expected
                self.uncertain = False
                try:
                    messages = self.parser.decode(reply)
                except (IndexError, ValueError):
                    continue
                for name, vals in messages:
                    if name in ("shutdown", "is_shutdown"):
                        raise serial.SerialException(
                            "board is shut down: %s" % vals
                        )
                    if name == want and (match is None or match(vals)):
                        if name == "ack_prtouch" and vals["err"]:
                            raise serial.SerialException(
                                "board rejected command: %s" % vals
                            )
                        return vals
                if want is None:
                    return
        raise serial.SerialException(
            "no %s from board" % (want or "acknowledgement")
        )

    def send(self, payload):
        return self._transaction(payload)

    def query(self, name, want, tries=3, timeout=0.5, match=None, **args):
        if "oid" in args:
            predicate = match

            def match(vals):
                return vals.get("oid") == args["oid"] and (
                    predicate is None or predicate(vals)
                )

        return self._transaction(
            self.parser.encode(name, **args),
            want,
            match,
            tries,
            timeout,
            retry_read=name == "get_clock",
        )

    def identify(self):
        self.synchronize()
        data = bytearray()
        while True:
            offset = len(data)
            reply = self.query(
                "identify",
                "identify_response",
                match=lambda vals: vals["offset"] == offset,
                offset=offset,
                count=IDENTIFY_CHUNK,
            )
            chunk = reply["data"]
            if not chunk:
                self.parser = MessageParser(json.loads(zlib.decompress(data)))
                return self.parser
            data.extend(chunk)
            if len(data) > 65536:
                raise serial.SerialException(
                    "board dictionary exceeds size limit"
                )

    def stop_on_close(self):
        # Cancellation must not suppress cleanup, nor may cleanup wait
        # indefinitely on a dead link. A new empty-frame sync handles an
        # uncertain start/stop sequence without repeating either command.
        deadline = time.monotonic() + 1.5
        original_check = self.check_active

        def check_cleanup():
            if time.monotonic() >= deadline:
                raise serial.SerialException("board cleanup timed out")

        self.check_active = check_cleanup
        try:
            self.synchronize()
            self.query("stop_prtouch_pres", "ack_prtouch", oid=0, sta_swap=1)
            self.verify_idle()
        finally:
            self.check_active = original_check

    def verify_idle(self):
        deadline = time.monotonic() + 1.0
        quiet_since = time.monotonic()
        while time.monotonic() < deadline:
            for payload, seq, received in self.read_frames(0.05):
                for name, vals in self.parser.decode(payload):
                    if name == "resault_prtouch_pres":
                        quiet_since = received
            if time.monotonic() - quiet_since >= 0.2:
                return
        raise serial.SerialException("board still streaming after stop")


######################################################################
# Worker thread: owns the serial port
######################################################################


class _Request:
    def __init__(self, func, timeout):
        self.func = func
        self.deadline = time.monotonic() + timeout
        self.result = self.error = None
        self.done = threading.Event()
        self.cancelled = threading.Event()


class BoardConfigTimeout(serial.SerialException):
    """The board did not return a configuration response."""


class _RetryableProbeError(Exception):
    """A per-tap failure worth retrying from a clean state (bad fit, relief
    timeout, comms dropout, board open failure). Never escapes run_probe():
    it always becomes a gcmd.error, either on a later successful attempt's
    absence or once the retry budget is exhausted."""


class _NoContactRetryable(_RetryableProbeError):
    """Like _RetryableProbeError, but capped at one retry regardless of the
    shared probe_retries budget: a lost Z reference, not just board/sensor
    noise, is a plausible cause, and blindly repeating an identical descent
    from a reference that might be silently wrong is the riskiest failure
    in this set to retry at all."""


class BoardWorker(threading.Thread):
    def __init__(self, probe):
        super().__init__(daemon=True)
        self.probe = probe
        self.requests = queue.Queue()
        self.stopping = threading.Event()
        self.active = None
        self.link = None
        self.streaming = False  # drain loop should keep reading
        self.board_streaming = False  # the MCU may still be emitting samples
        self.lock = threading.Lock()
        self.samples = [
            deque(maxlen=SAMPLE_HISTORY_LIMIT) for _ in range(CHANNELS_MAX)
        ]
        self.seen = [0] * CHANNELS_MAX
        self.acq_period = None
        self.last_drain = None
        self.clock = None
        self.last_clock_sync = None

    def check_active(self):
        req = self.active
        if self.stopping.is_set() or (
            req is not None
            and (req.cancelled.is_set() or time.monotonic() >= req.deadline)
        ):
            raise serial.SerialException("board request cancelled or timed out")

    def shutdown(self):
        self.stopping.set()

    def run(self):
        try:
            while not self.stopping.is_set():
                # Never block while streaming: the board sends ~15KB/s and
                # any gap in reading backs up the tty, delaying (and then
                # losing) samples, so readings lag behind the motion.
                try:
                    req = self.requests.get(
                        block=not self.streaming, timeout=0.05
                    )
                except queue.Empty:
                    req = None
                if req is not None:
                    self.active = req
                    try:
                        self.check_active()
                        req.result = req.func()
                    except Exception as e:
                        req.error = e
                        # A failed request must not leave a reusable session.
                        self.close()
                    finally:
                        self.active = None
                        req.done.set()
                if self.link is not None and self.streaming:
                    self._drain()
        except Exception:
            # Thread exceptions don't reach the klippy log otherwise
            logging.exception("load_cell_v23: board worker died")
            raise
        finally:
            self.close()
            while True:
                try:
                    req = self.requests.get_nowait()
                except queue.Empty:
                    break
                req.error = serial.SerialException("board worker disconnected")
                req.done.set()

    def _drain(self):
        start = time.monotonic()
        # A gap before this call started means the worker itself fell behind
        # between drain cycles (a scheduling stall, a slow request, ...).
        # That's necessary but not sufficient: a read can also stall *inside*
        # this very call (e.g. the OS suspends serial.read() mid-read), in
        # which case this call still starts on time but returns a backlog
        # anyway. So decode everything first, without acting on it, and only
        # decide whether to trust it once this cycle's own total elapsed
        # time is known. Clock mapping is refreshed periodically; discarding
        # stalled reads also avoids interpreting a long backlog across wraps.
        gapped = (
            self.last_drain is not None
            and start - self.last_drain > DRAIN_STALL_THRESHOLD
        )
        self.last_drain = start
        collected = []
        try:
            if start - self.last_clock_sync >= CLOCK_SYNC_INTERVAL:
                try:
                    self._sync_clock()
                except serial.SerialException:
                    raise
                except (KeyError, ValueError, TypeError):
                    # A malformed response (not a transport failure, which
                    # the SerialException above already covers) must not
                    # kill the worker thread outright -- skip this sync and
                    # retry on the next interval.
                    logging.exception(
                        "load_cell_v23: malformed clock response, skipping sync"
                    )
            for p, seq, received in self.link.read_frames(DRAIN_INTERVAL):
                try:
                    collected.append((received, self.link.parser.decode(p)))
                except (IndexError, ValueError):
                    continue
        except serial.SerialException:
            logging.exception("load_cell_v23: board link lost while streaming")
            # Only the drain loop stops: losing the host-side read says
            # nothing about whether the MCU itself stopped, so close() must
            # still try to tell it to (see board_streaming).
            self.streaming = False
            return
        stalled = gapped or (time.monotonic() - start > DRAIN_STALL_THRESHOLD)
        for received, msgs in collected:
            for name, vals in msgs:
                if name == "#output":
                    logging.info("load_cell_v23: board says %s %s", name, vals)
                if name in ("shutdown", "is_shutdown"):
                    logging.error("load_cell_v23: board shutdown: %s", vals)
                    self.streaming = False
                    return
                if name != "resault_prtouch_pres" or stalled:
                    continue
                # One bad packet must not end the worker thread
                try:
                    self._add_samples(vals, received)
                except (IndexError, KeyError, ValueError):
                    logging.exception("load_cell_v23: bad sample packet")

    def _sync_clock(self):
        # Bound interruption of acquisition when one read response is lost.
        # Reissuing this side-effect-free query is safe after its transport
        # acknowledgement; the timestamp anchor uses the successful read.
        vals = self.link.query("get_clock", "clock", timeout=0.05)
        self.clock.update(vals["clock"], self.link.last_query_sent)
        self.last_clock_sync = time.monotonic()

    def _add_samples(self, vals, received):
        ch = vals["ch"]
        if not 0 <= ch < CHANNELS_MAX:
            return
        datas = unzip_data(vals["datas"], True)
        ticks = unzip_data(vals["ticks"], False)
        if len(ticks) != len(datas):
            raise ValueError("pressure timestamps and samples differ in length")
        skip = max(0, DISCARD_SAMPLES - self.seen[ch])
        self.seen[ch] += len(datas)
        kept = [
            (self.clock.sample_time(t, received), d)
            for t, d in zip(ticks[skip:], datas[skip:])
        ]
        with self.lock:
            # A conservative resync can move the lower time bound backwards.
            # Drop that overlap rather than admit out-of-order/stale samples.
            for t, value in kept:
                if not self.samples[ch] or t > self.samples[ch][-1][0]:
                    self.samples[ch].append((t, value))

    def channel_measurement(self, since, channels, min_samples, window=None):
        # A packet's sample count is one byte. Its backdated timestamps can
        # overlap earlier packets by at most 255 acquisition periods. Search
        # past that overlap before stopping, rather than scanning up to 80,000
        # retained samples under the lock on every retry. Receipt times of
        # successive packets are monotonic; timestamps *within* their overlap
        # need not be ordered.
        now = time.monotonic()
        cutoff = since if window is None else max(since, now - window)
        overlap = None if self.acq_period is None else 255 * self.acq_period
        with self.lock:
            snapshots = []
            newest = []
            for values in self.samples[:channels]:
                newest.append(None if not values else values[-1][0])
                if window is None or overlap is None:
                    snapshots.append(list(values))
                    continue
                recent = []
                for t, value in reversed(values):
                    if t < cutoff - overlap:
                        break
                    if cutoff <= t <= now:
                        recent.append((t, value))
                snapshots.append(recent)
        selected = [
            [(t, value) for t, value in values if cutoff <= t <= now]
            for values in snapshots
        ]
        # Account for time spent scanning: retries must not make old readings
        # eligible merely by extending the original measurement interval.
        now = time.monotonic()
        if window is not None:
            cutoff = max(since, now - window)
            selected = [
                [(t, value) for t, value in values if t >= cutoff]
                for values in selected
            ]
        coverage = [
            (len(values), None if latest is None else now - latest)
            for values, latest in zip(selected, newest)
        ]
        means = None
        if all(count >= min_samples for count, age in coverage):
            means = [
                sum(value for t, value in values) / len(values)
                for values in selected
            ]
        return means, coverage

    def channel_means(self, since, channels, min_samples):
        return self.channel_measurement(since, channels, min_samples)[0]

    # Requests (run on the worker thread)
    def open_and_start_with_retry(self):
        # Retry only a missing config response, before taking any measurements
        # or moving into contact. open_and_start closes a failed session first.
        for attempt in range(3):
            self.check_active()
            try:
                return self.open_and_start()
            except BoardConfigTimeout:
                if attempt == 2:
                    raise
                logging.warning(
                    "load_cell_v23: no config from board; reconnecting "
                    "(attempt %d of 3)", attempt + 2
                )
                time.sleep(0.5)

    @staticmethod
    def _get_config(link):
        try:
            return link.query("get_config", "config")
        except serial.SerialException as exc:
            if str(exc) == "no config from board":
                raise BoardConfigTimeout(str(exc)) from exc
            raise

    def open_and_start(self):
        p = self.probe
        reused = self.link is not None
        if not reused:
            self.link = BoardLink(p.serial_port, p.baud, self.check_active)
        link = self.link
        try:
            parser = link.parser if reused else link.identify()
            commands, config_crc = board_config(parser, p)
            cfg = self._get_config(link)
            if cfg["is_shutdown"]:
                raise serial.SerialException(
                    "board is shut down; power cycle it"
                )
            if reused and not cfg["is_config"]:
                raise serial.SerialException(
                    "board reset; reconnect to identify its firmware"
                )
            if cfg["is_config"] and cfg["crc"] != config_crc:
                raise serial.SerialException(
                    "board configuration differs (crc=%d, expected=%d); power"
                    " cycle it to apply these pins/channels"
                    % (cfg["crc"], config_crc)
                )
            if not cfg["is_config"]:
                for command in commands:
                    link.send(command)
                link.send(parser.encode("finalize_config", crc=config_crc))
                cfg = self._get_config(link)
                if (
                    not cfg["is_config"]
                    or cfg["crc"] != config_crc
                    or cfg["is_shutdown"]
                ):
                    raise serial.SerialException(
                        "board configuration verification failed"
                    )
            freq = parser.dictionary["config"]["CLOCK_FREQ"]
            self.clock = BoardClock(freq)
            self._sync_clock()
            acq_ms = ACQ_MS_FAST if p.cfg_regs & 0x30 == 0x30 else ACQ_MS_SLOW
            self.acq_period = acq_ms / 1000.0
            with self.lock:
                self.samples = [
                    deque(maxlen=SAMPLE_HISTORY_LIMIT)
                    for _ in range(CHANNELS_MAX)
                ]
            self.seen = [0] * CHANNELS_MAX
            self.last_drain = None
            # Set before sending: if the MCU gets this but its ack is lost,
            # or the request is cancelled waiting for it, the board may
            # still be streaming even though this call ends up raising.
            # close() must attempt its fallback stop in either case.
            self.board_streaming = True
            link.query(
                "start_prtouch_pres",
                "ack_prtouch",
                oid=0,
                cfg_regs=p.cfg_regs,
                acq_tick=round(freq * acq_ms / 1000.0),
                ned_tftr=0,
                ned_hftr=0,
                ned_lftr=0,
                min_hold=128,
                max_hold=128,
                add_hold=0,
                lmt_dead=DEAD_MS,
            )
            self.streaming = True
            return parser.dictionary.get("version")
        except Exception:
            self.close()
            raise

    def stop_and_close(self, keep_open=False):
        if self.link is None:
            return
        self.streaming = False
        try:
            self.link.query(
                "stop_prtouch_pres", "ack_prtouch", oid=0, sta_swap=1
            )
            self.link.verify_idle()
            self.board_streaming = False
        except Exception:
            self.close()
            raise
        if not keep_open:
            self.close()

    def close(self):
        # Loop control stops unconditionally; whether the MCU itself needs
        # telling to stop is tracked separately in board_streaming, which
        # only clears once we've actually attempted that (below).
        self.streaming = False
        link = self.link
        try:
            if (
                link is not None
                and self.board_streaming
                and link.parser is not None
            ):
                # Make a bounded, acknowledged stop attempt even when the
                # active request was cancelled or its sequence is uncertain.
                try:
                    link.stop_on_close()
                except Exception:
                    logging.exception("load_cell_v23: stopping stream on close")
                finally:
                    self.board_streaming = False
        finally:
            if self.link is not None:
                try:
                    self.link.close()
                except Exception:
                    logging.exception(
                        "load_cell_v23: closing serial port failed"
                    )
                finally:
                    self.link = None


######################################################################
# The [load_cell_v23] module
######################################################################


class V23LoadCell:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.reactor = self.printer.get_reactor()
        self.gcode = self.printer.lookup_object("gcode")
        self.serial_port = config.get("serial")
        self.baud = config.getint("baud", 230400, minval=2400)
        self.swap_pin = config.get("swap_pin")
        pairs = [p.strip() for p in config.get("channel_pins").split(",")]
        try:
            self.channel_pins = [
                tuple(pin.strip() for pin in p.split(":")) for p in pairs if p
            ]
        except ValueError:
            raise config.error("load_cell_v23: channel_pins are clk:sdo pairs")
        if not 1 <= len(self.channel_pins) <= CHANNELS_MAX or any(
            len(p) != 2 for p in self.channel_pins
        ):
            raise config.error(
                "load_cell_v23: channel_pins needs 1 to 4 clk:sdo pin pairs"
            )
        self.cfg_regs = config.getint(
            "cfg_regs", DEFAULT_CFG_REGS, minval=0, maxval=255
        )
        self.z_offset = config.getfloat("z_offset", 0.0)
        self.coarse_step = config.getfloat("coarse_step", 0.05, above=0.0)
        self.fine_step = config.getfloat("fine_step", 0.01, above=0.0)
        self.step_speed = config.getfloat("step_speed", 2.0, above=0.0)
        self.settle_time = config.getfloat("settle_time", 0.15, minval=0.0)
        self.sample_time = config.getfloat("sample_time", 0.15, above=0.0)
        self.sample_timeout = config.getfloat(
            "sample_timeout",
            max(0.5, self.sample_time + 0.35),
            above=self.sample_time,
        )
        self.trigger_force = config.getint("trigger_force", 10000, minval=1)
        self.fit_min_force = config.getint(
            "fit_min_force", 2000, minval=1, maxval=self.trigger_force - 1
        )
        self.force_safety_limit = config.getint(
            "force_safety_limit", 300000, minval=self.trigger_force + 1
        )
        self.max_travel = config.getfloat("max_travel", 3.0, above=0.0)
        # Stiffness is configured in counts/um, residuals in mm. These broad
        # bounds surround the measured ~300 counts/um; tune from clean taps.
        self.min_stiffness = config.getfloat("min_stiffness", 50.0, above=0.0)
        self.max_stiffness = config.getfloat(
            "max_stiffness", 1500.0, above=self.min_stiffness
        )
        self.max_fit_error = config.getfloat("max_fit_error", 0.005, above=0.0)
        self.max_extrapolation = config.getfloat(
            "max_extrapolation", 0.1, above=0.0
        )
        # Bounded automatic retry for transient per-tap failures (bad fit,
        # relief timeout, comms dropout, board open failure): up to this many
        # extra attempts before giving up, added 2026-12-06 after production
        # prints needed manual retries for exactly these failure modes.
        self.probe_retries = config.getint("probe_retries", 2, minval=0)
        self.last_z_result = None
        self.last_home_z_result = None
        self.last_stiffness = None
        self.last_accuracy = None
        self.worker = BoardWorker(self)
        self.printer.register_event_handler("klippy:ready", self.worker.start)
        self.printer.register_event_handler("klippy:shutdown", self._shutdown)
        self.printer.register_event_handler(
            "klippy:disconnect", self._disconnect
        )
        self.printer.register_event_handler(
            "homing:home_rails_begin", self._invalidate_home
        )
        self.printer.register_event_handler(
            "stepper_enable:motor_off", self._invalidate_home
        )
        self.gcode.register_command(
            "BED_LOAD_CELL_PROBE",
            self.cmd_BED_LOAD_CELL_PROBE,
            desc=self.cmd_BED_LOAD_CELL_PROBE_help,
        )
        self.gcode.register_command(
            "BED_LOAD_CELL_DIAGNOSTIC",
            self.cmd_BED_LOAD_CELL_DIAGNOSTIC,
            desc=self.cmd_BED_LOAD_CELL_DIAGNOSTIC_help,
        )
        self.gcode.register_command(
            "BED_LOAD_CELL_PROBE_ACCURACY",
            self.cmd_BED_LOAD_CELL_PROBE_ACCURACY,
            desc="Report nozzle contact repeatability",
        )
        self.gcode.register_command(
            "BED_LOAD_CELL_Z_OFFSET_APPLY_PROBE",
            self.cmd_Z_OFFSET_APPLY_PROBE,
            desc="Adjust the load cell z_offset",
        )

    def _invalidate_home(self, *args):
        self.last_home_z_result = None

    def _shutdown(self):
        self._invalidate_home()
        self.worker.shutdown()

    def _disconnect(self):
        self._shutdown()
        if self.worker.is_alive():
            self.worker.join(1.0)
            if self.worker.is_alive():
                logging.error("load_cell_v23: serial worker failed to exit")

    def get_status(self, eventtime):
        return {
            "last_z_result": self.last_z_result,
            "last_home_z_result": self.last_home_z_result,
            "last_stiffness": self.last_stiffness,
            "last_accuracy": self.last_accuracy,
        }

    # Worker access: post a request, keep the reactor running until done
    def _call(self, func, timeout=10.0):
        if not self.worker.is_alive() or self.worker.stopping.is_set():
            raise self.gcode.error(
                "load_cell_v23: board worker is disconnected"
            )
        req = _Request(func, timeout)
        self.worker.requests.put(req)
        end = self.reactor.monotonic() + timeout
        try:
            while not req.done.is_set():
                now = self.reactor.pause(self.reactor.monotonic() + 0.02)
                if now > end:
                    raise self.gcode.error(
                        "load_cell_v23: board request timed out"
                    )
        finally:
            if not req.done.is_set():
                req.cancelled.set()
        if req.error is not None:
            raise self.gcode.error(f"load_cell_v23: {req.error}")
        return req.result

    def _pause(self, seconds):
        self.reactor.pause(self.reactor.monotonic() + seconds)

    def _measure(self):
        self._pause(self.settle_time)
        settled = time.monotonic()
        deadline = settled + self.sample_timeout
        self._pause(self.sample_time)
        coverage = None
        while time.monotonic() < deadline:
            if self.worker.stopping.is_set() or not self.worker.streaming:
                raise self.gcode.error("load_cell_v23: board stream stopped")
            means, coverage = self.worker.channel_measurement(
                settled,
                len(self.channel_pins),
                MIN_SAMPLES_PER_MEASUREMENT,
                window=self.sample_time,
            )
            now = time.monotonic()
            if now > deadline:
                break
            if means is not None:
                return means
            # A channel can miss one window while the other three deliver.
            # Wait cooperatively, retaining the post-settle cutoff and a
            # rolling freshness window. Never move or silently reuse old data.
            self._pause(min(MEASUREMENT_RETRY_INTERVAL, deadline - now))
        detail = "no snapshot completed before deadline"
        if coverage is not None:
            detail = ", ".join(
                "ch%d=%d samples (age %s)"
                % (ch, count, "none" if age is None else "%.3fs" % age)
                for ch, (count, age) in enumerate(coverage)
            )
        raise _RetryableProbeError(
            "no fresh samples within %.3fs (window %.3fs): %s"
            % (self.sample_timeout, self.sample_time, detail)
        )

    @staticmethod
    def _force(means, tare):
        # Every cell reads more negative under load
        return -sum(m - t for m, t in zip(means, tare))

    def _start(self):
        # Macro moves are queued: get_position() already reports their final
        # destination while the printer may still be moving. Complete them
        # before acquisition/tare, including the initial accuracy-test descent
        # and a diagnostic issued immediately after the nozzle wipe.
        self.printer.lookup_object("toolhead").wait_moves()
        try:
            version = self._call(
                self.worker.open_and_start_with_retry, timeout=40.0
            )
        except self.gcode.error as e:
            # "board is shut down; power cycle it" needs a human; everything
            # else here (disconnected worker, request timeout, a config
            # handshake that exhausted its own internal retries) is worth
            # one more attempt from run_probe()'s retry wrapper.
            if "power cycle it" in str(e):
                raise
            raise _RetryableProbeError(str(e)) from e
        logging.info("load_cell_v23: streaming from %s", version)
        self._pause(0.3)

    def _stop(self):
        try:
            self._call(lambda: self.worker.stop_and_close(keep_open=True))
            return True
        except Exception:
            logging.exception("load_cell_v23: stop failed")
            # shutdown() only sets a stop flag -- the worker thread can only
            # run once, so a failure here must replace it, or every later
            # probe in this Klipper session would silently call into a dead
            # thread forever (the actual mechanism behind needing a full
            # Klipper restart to "reinitialize the board"). Any exception on
            # the worker already closes its own BoardLink before _call()
            # unblocks, so there's no old-thread-still-holds-the-port race;
            # BoardLink's exclusive=True also means a still-stuck old thread
            # just makes the new worker's open fail cleanly, not silently.
            self.worker.shutdown()
            try:
                self.worker.join(timeout=5.0)
            except RuntimeError:
                pass  # never started (e.g. before klippy:ready fired)
            if self.worker.is_alive():
                logging.error(
                    "load_cell_v23: worker thread did not exit; new worker"
                    " may fail to open the port"
                )
            self.worker = BoardWorker(self)
            self.worker.start()
            return False

    def run_probe(self, gcmd):
        """Thin retry wrapper around _attempt_probe(): a bounded number of
        transient per-tap failures (bad fit, relief timeout, comms dropout,
        board open failure) retry from a clean state instead of failing the
        whole probe/home/accuracy command outright. "No contact within Xmm"
        gets its own 1-retry cap even when more of the shared budget remains,
        since a lost Z reference -- not just board/sensor noise -- is a
        plausible cause, and repeating an identical blind descent from a
        reference that might be silently wrong is the riskiest failure here
        to retry at all."""
        attempt = 0
        no_contact_attempts = 0
        while True:
            try:
                return self._attempt_probe(gcmd)
            except _RetryableProbeError as e:
                if isinstance(e, _NoContactRetryable):
                    no_contact_attempts += 1
                    if no_contact_attempts > 1:
                        raise gcmd.error(str(e))
                if attempt >= self.probe_retries:
                    raise gcmd.error(str(e))
                attempt += 1
                gcmd.respond_info(
                    "load_cell_v23: retrying (%d of %d) after: %s"
                    % (attempt, self.probe_retries, e)
                )

    def _attempt_probe(self, gcmd):
        toolhead = self.printer.lookup_object("toolhead")
        curtime = self.reactor.monotonic()
        if "z" not in toolhead.get_status(curtime)["homed_axes"]:
            raise gcmd.error("load_cell_v23: must home z before probing")

        def step(dz):
            pos = toolhead.get_position()
            toolhead.manual_move([None, None, pos[2] + dz], self.step_speed)
            toolhead.wait_moves()
            return toolhead.get_position()[2]

        start_z = toolhead.get_position()[2]
        try:
            self._start()
            fine_points = self._approach(gcmd, step, start_z)
        finally:
            # Relieve contact before any serial cleanup. A failed retract
            # must always propagate -- even over a pending approach/start
            # error -- rather than being logged and swallowed: otherwise a
            # later retry would treat an unverified, possibly-wrong position
            # as its new safe start_z, compounding error across attempts
            # instead of each attempt starting from a known-safe state.
            try:
                step(start_z - toolhead.get_position()[2])
            except Exception:
                logging.exception("load_cell_v23: retract after failure failed")
                raise
            finally:
                stopped = self._stop()
        if not stopped:
            # _stop()'s failure path replaces the dead worker (see _stop()),
            # so the next attempt gets a fresh, working connection instead of
            # calling into a dead one -- worth retrying, not an immediate
            # "go restart Klipper" (hardware-observed: a transient "no
            # ack_prtouch from board" on an otherwise-successful tap).
            raise _RetryableProbeError(
                "board cleanup failed (worker replaced)"
            )
        fit = fit_contact(fine_points, self.fit_min_force)
        if fit is None:
            raise _RetryableProbeError(
                "invalid contact fit; check force readings and step settings"
            )
        z0, stiffness, count, residual = fit
        nearest = max(z for z, f in fine_points if f > self.fit_min_force)
        if (
            not self.min_stiffness <= stiffness / 1000.0 <= self.max_stiffness
            or residual > self.max_fit_error
            or not 0.0 <= z0 - nearest <= self.max_extrapolation
            or not start_z - self.max_travel <= z0 <= start_z
        ):
            raise _RetryableProbeError(
                "unreliable contact fit (stiffness %.1f counts/um,"
                " residual %.4fmm, extrapolation %.4fmm)"
                % (stiffness / 1000.0, residual, z0 - nearest)
            )
        return z0, stiffness, count

    def _approach(self, gcmd, step, start_z):
        """Coarse steps to contact, back off, fine steps; return the fine
        (z, force) points."""
        baseline = [self._measure() for _ in range(BASELINE_READINGS)]
        tare = [statistics.mean(values) for values in zip(*baseline)]
        baseline_forces = [self._force(means, tare) for means in baseline]
        noise = statistics.stdev(baseline_forces)
        relieved = max(
            self.fit_min_force * BACKOFF_RELIEVED_FRACTION, 3.0 * noise
        )
        # Always logged, not just on failure: a run of near-miss or
        # borderline noise values over time is the only way to tell a
        # genuinely elevated noise floor (thermal, vibration, electrical)
        # from an unlucky 5-sample estimate after the fact.
        logging.info(
            "load_cell_v23: baseline forces %s, noise %.0f counts"
            " (relieved %.0f, fit_min_force %d)",
            ["%.0f" % f for f in baseline_forces],
            noise,
            relieved,
            self.fit_min_force,
        )
        if relieved >= self.fit_min_force:
            raise _RetryableProbeError(
                "unloaded noise too high for fit_min_force"
                " (noise %.0f counts, baseline %s)"
                % (noise, ["%.0f" % f for f in baseline_forces])
            )
        fine_points = []
        fit_count = 0
        z = start_z
        for fine in (False, True):
            size = self.fine_step if fine else self.coarse_step
            while True:
                if start_z - z + size > self.max_travel + 1.0e-9:
                    raise _NoContactRetryable(
                        "no contact within %.2fmm" % (self.max_travel,)
                    )
                z = step(-size)
                force = self._force(self._measure(), tare)
                logging.info("load_cell_v23: z=%.4f force=%d", z, force)
                if force > self.force_safety_limit:
                    raise gcmd.error(
                        "load_cell_v23: force %d over force_safety_limit %d"
                        % (force, self.force_safety_limit)
                    )
                if fine:
                    fine_points.append((z, force))
                    fit_count += force > self.fit_min_force
                if force > self.trigger_force and (not fine or fit_count >= 3):
                    break
            if not fine:
                # Back off until contact force relieves, then re-tare for
                # the fine pass. Never move above start_z: that's where the
                # first tare was taken, so force there is known unloaded.
                def do_step(dz):
                    nonlocal z
                    z = step(dz)

                force = resolve_backoff(
                    lambda: self._force(self._measure(), tare),
                    do_step,
                    size,
                    max(0.0, start_z - z),
                    relieved,
                    clearance=size + relieved / (self.min_stiffness * 1000.0),
                )
                if abs(force) > relieved:
                    raise _RetryableProbeError(
                        "contact force did not relieve backing off to the"
                        " start height; bed may still be loaded"
                    )
                baseline = [self._measure() for _ in range(BASELINE_READINGS)]
                tare = [statistics.mean(values) for values in zip(*baseline)]
        return fine_points

    cmd_BED_LOAD_CELL_PROBE_help = (
        "Probe nozzle contact with the bed load cells"
    )

    def cmd_BED_LOAD_CELL_PROBE(self, gcmd):
        home = gcmd.get("HOME", "").lower()
        if home not in ("", "z"):
            raise gcmd.error("load_cell_v23: HOME must be Z")
        if home:
            self._invalidate_home()
        z0, stiffness, count = self.run_probe(gcmd)
        self.last_z_result = z0
        self.last_stiffness = stiffness / 1000.0
        gcmd.respond_info(
            "load_cell_v23: contact at z=%.4f (fit over %d steps, %.0f"
            " counts/um)" % (z0, count, self.last_stiffness)
        )
        if home:
            toolhead = self.printer.lookup_object("toolhead")
            toolhead.get_last_move_time()
            pos = toolhead.get_position()
            pos[2] = pos[2] - z0 + self.z_offset
            toolhead.set_position(pos, homing_axes="z")
            self.last_home_z_result = z0
            gcmd.respond_info("load_cell_v23: z homed to the contact point")

    def cmd_BED_LOAD_CELL_PROBE_ACCURACY(self, gcmd):
        count = gcmd.get_int("SAMPLES", 10, minval=2, maxval=100)
        self.last_accuracy = None
        # Each result is one physical tap, without changing homing status.
        zs = [self.run_probe(gcmd)[0] for _ in range(count)]
        mean = sum(zs) / count
        ordered = sorted(zs)
        median = (ordered[count // 2] + ordered[(count - 1) // 2]) / 2.0
        stddev = math.sqrt(sum((z - mean) ** 2 for z in zs) / count)
        self.last_accuracy = {
            "samples": count,
            "minimum": min(zs),
            "maximum": max(zs),
            "range": max(zs) - min(zs),
            "average": mean,
            "median": median,
            "standard_deviation": stddev,
        }
        gcmd.respond_info(
            "load_cell_v23: probe accuracy results: maximum %.6f, minimum %.6f,"
            " range %.6f, average %.6f, median %.6f, standard deviation %.6f"
            % (max(zs), min(zs), max(zs) - min(zs), mean, median, stddev)
        )

    def cmd_Z_OFFSET_APPLY_PROBE(self, gcmd):
        gcode_move = self.printer.lookup_object("gcode_move")
        offset = gcode_move.get_status()["homing_origin"].z
        if offset == 0:
            gcmd.respond_info("Nothing to do: Z Offset is 0")
            return
        value = self.z_offset - offset
        self.printer.lookup_object("configfile").set(
            "load_cell_v23", "z_offset", "%.3f" % value
        )
        gcmd.respond_info(
            "load_cell_v23: z_offset: %.3f\n"
            "The SAVE_CONFIG command will update the printer config file\n"
            "with the above and restart the printer." % value
        )

    cmd_BED_LOAD_CELL_DIAGNOSTIC_help = "Report load cell readings and noise"

    def cmd_BED_LOAD_CELL_DIAGNOSTIC(self, gcmd):
        duration = gcmd.get_float("TIME", 5.0, above=0.0, maxval=60.0)
        try:
            self._start()
            tare = self._measure()
            forces = []
            end = self.reactor.monotonic() + duration
            while self.reactor.monotonic() < end:
                forces.append(self._force(self._measure(), tare))
        finally:
            stopped = self._stop()
        if not stopped:
            raise gcmd.error(
                "load_cell_v23: board cleanup failed; restart Klipper"
            )
        msg = ["load_cell_v23: tare per channel:"]
        msg += ["  ch%d: %d" % (i, t) for i, t in enumerate(tare)]
        msg.append(
            "force over %.1fs: min %d max %d (counts, %d readings)"
            % (duration, min(forces), max(forces), len(forces))
        )
        gcmd.respond_info("\n".join(msg))


def load_config(config):
    return V23LoadCell(config)
