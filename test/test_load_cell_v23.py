import json
import random
import zlib
from types import SimpleNamespace

import pytest

from klippy.extras import load_cell_v23 as p


@pytest.mark.parametrize(
    "v", [0, 1, 31, 32, 95, 96, -1, -32, -33, 4095, 12288, -(2**31), 144000000]
)
def test_vlq_roundtrip(v):
    data = p.encode_vlq(v)
    assert p.decode_vlq(data, 0) == (v, len(data))


def test_block_roundtrip_and_resync():
    # a real idle frame from the K1-MAX-L_V23 board
    real = bytes.fromhex("06104a97257e")
    assert p.build_block(0, bytes.fromhex("4a")) == real
    payloads, seqs, rest = p.split_blocks(b"\x00\xff" + real + real[:3])
    assert payloads == [bytes.fromhex("4a")] and seqs == [0]
    assert rest == real[:3]


def test_unzip_data():
    # values 100, +5, -300 delta coded; byte lengths 1, 1, 2 -> codes 0, 0, 1
    packed = (
        bytes([3, 0b010000])
        + (100).to_bytes(1, "little", signed=True)
        + (5).to_bytes(1, "little", signed=True)
        + (-300).to_bytes(2, "little", signed=True)
    )
    assert p.unzip_data(packed, True) == [100, 105, -195]


def test_fit_contact_real_probe():
    # fine pass of the first real probe on a K1 Max (z, force counts)
    run = [
        (0.19, -233),
        (0.18, 350),
        (0.17, 3081),
        (0.16, 5630),
        (0.15, 8679),
        (0.14, 11687),
        (0.13, 14839),
        (0.12, 18493),
        (0.11, 21564),
    ]
    z0, stiffness, n, residual = p.fit_contact(run, 2000)
    assert n == 7
    assert abs(z0 - 0.180) < 0.003
    assert 2.8e5 < stiffness < 3.3e5
    assert residual < 0.005  # the max_fit_error default holds for a real tap
    assert p.fit_contact(run[:3], 2000) is None


def test_board_debug_output_decodes():
    # printed by the V23 after finalize_config on a cold boot; used to kill the worker
    fmt = "allocMax=%u usedMax=%u"
    parser = p.MessageParser({"output": {fmt: 92}})
    data = p.encode_vlq(92) + p.encode_vlq(3122) + p.encode_vlq(0)
    assert parser.decode(data) == [
        ("#output", {"#msg": "allocMax=3122 usedMax=0"})
    ]


def test_message_parser():
    parser = p.MessageParser(
        {
            "commands": {
                "get_uptime": 7,
                "stop_prtouch_pres oid=%c sta_swap=%c": 9,
            },
            "responses": {"ack_prtouch oid=%c err=%c expar0=%u expar1=%u": -24},
            "enumerations": {"pin": {"PA0": [0, 16], "PB0": [16, 16]}},
        }
    )
    assert parser.pin("PB10") == 26 and parser.pin("PA8") == 8
    assert parser.encode("stop_prtouch_pres", oid=0, sta_swap=1) == bytes(
        [9, 0, 1]
    )
    reply = p.encode_vlq(-24) + bytes([0, 0, 0, 84])
    assert parser.decode(reply) == [
        ("ack_prtouch", {"oid": 0, "err": 0, "expar0": 0, "expar1": 84})
    ]


def test_command_names_have_no_digits():
    # Digits split extended G-code names: V23_PROBE is parsed as V23.
    names = [
        n[len("cmd_") :]
        for n in vars(p.V23LoadCell)
        if n.startswith("cmd_") and not n.endswith("_help")
    ]
    assert names and not any(c.isdigit() for n in names for c in n)


def test_resolve_backoff_relieves_before_retare_on_compliant_bed():
    # Stiffness 60 counts/um: 10000-count trigger_force needs ~0.167mm past
    # contact, more than the old fixed 3*coarse_step=0.15mm backoff could
    # clear. resolve_backoff must keep stepping until force actually drops.
    stiffness = 60000.0  # counts/mm
    depth = [10000.0 / stiffness + 0.02]  # a bit past the trigger threshold
    step_calls = []

    def measure_force():
        return max(0.0, stiffness * depth[0])

    def step(dz):
        step_calls.append(dz)
        depth[0] = max(0.0, depth[0] - dz)

    force = p.resolve_backoff(
        measure_force, step, size=0.05, max_back=1.0, fit_min_force=2000
    )
    assert force <= 2000
    assert len(step_calls) > 3  # the old single 3x-step backoff undershot


def test_resolve_backoff_reports_unrelieved_force_within_bound():
    # A bed that never relieves (e.g. something still pressed) must not be
    # silently accepted as a tare baseline; the caller treats this as a
    # fault when the returned force is still over fit_min_force.
    def measure_force():
        return 999999

    def step(dz):
        pass

    force = p.resolve_backoff(
        measure_force, step, size=0.05, max_back=0.15, fit_min_force=2000
    )
    assert force > 2000


def pack(values):
    header = bytes([255] * ((len(values) + 3) // 4))
    deltas = [values[0]] + [b - a for a, b in zip(values, values[1:])]
    return (
        bytes([len(values)])
        + header
        + b"".join((v & 0xFFFFFFFF).to_bytes(4, "little") for v in deltas)
    )


def clocked_worker(now=1000.0):
    worker = p.BoardWorker(None)
    worker.acq_period = 0.001
    worker.clock = p.BoardClock(1000000)
    worker.clock.update(1000000, now)
    worker.last_clock_sync = now
    worker.seen = [p.DISCARD_SAMPLES] * p.CHANNELS_MAX
    return worker


def test_add_samples_uses_acquisition_ticks_despite_delayed_delivery():
    w = clocked_worker()
    vals = {"ch": 0, "datas": pack([10, 15]), "ticks": pack([1000000, 1000781])}
    w._add_samples(vals, 1000.1)
    timestamps = [t for t, _ in w.samples[0]]
    assert timestamps[0] == 1000.0
    assert timestamps[1] == pytest.approx(1000.000781 / 1.0, abs=1e-6)
    assert w.channel_means(1000.05, 1, 1) is None


def test_add_samples_clock_refresh_handles_long_stream_and_wraps():
    w = clocked_worker()
    for now in (1000.0, 1005.0, 5000.0):
        tick = int(now * 1000000) & 0xFFFFFFFF
        w.clock.update(tick, now)
        w._add_samples(
            {"ch": 0, "datas": pack([1]), "ticks": pack([tick])}, now + 0.1
        )
    assert [t for t, _ in w.samples[0]] == [1000.0, 1005.0, 5000.0]


def test_channel_means_requires_minimum_coverage():
    w = p.BoardWorker(None)
    w.samples[0] = [(10.0, 1.0), (10.001, 1.0)]
    assert w.channel_means(since=9.0, channels=1, min_samples=5) is None
    w.samples[0] += [(10.002, 1.0), (10.003, 1.0), (10.004, 1.0)]
    assert w.channel_means(since=9.0, channels=1, min_samples=5) == [1.0]


def test_drain_discards_samples_read_right_after_a_reader_stall(monkeypatch):
    # Backdating within a batch (_add_samples) only accounts for the batch's
    # own span, not time the whole batch spent queued before the host got
    # around to reading it. A gap between drain cycles means exactly that
    # may have happened, so those samples must be dropped, not merely
    # backdated by their own (now understated) span.
    class _StubParser:
        def decode(self, payload):
            data = bytes([1, 0]) + (1).to_bytes(1, "little", signed=True)
            return [
                (
                    "resault_prtouch_pres",
                    {
                        "ch": 0,
                        "datas": data,
                        "ticks": pack([1000000 + int((t[0] - 1000) * 1000000)]),
                    },
                )
            ]

    class _StubLink:
        parser = _StubParser()

        def read_frames(self, timeout):
            yield b"\x00", 0, t[0]

    w = clocked_worker()
    w.seen = [p.DISCARD_SAMPLES] * p.CHANNELS_MAX  # past the startup discard
    w.link = _StubLink()
    t = [1000.0]
    monkeypatch.setattr(p.time, "monotonic", lambda: t[0])

    w._drain()  # first call: no prior drain to compare against
    assert len(w.samples[0]) == 1

    t[0] += p.DRAIN_STALL_THRESHOLD + 0.1  # simulate a scheduling stall
    w._drain()
    assert len(w.samples[0]) == 1  # the post-stall batch was dropped

    t[0] += 0.01  # cadence back to normal
    w._drain()
    assert len(w.samples[0]) == 2  # normal reads resume being recorded


def test_drain_discards_samples_from_a_stall_inside_a_single_call(monkeypatch):
    # A stall can happen *during* read_payloads() itself (e.g. the OS
    # suspends serial.read() mid-call), not just in the gap before this call
    # started. Checking only the pre-call gap misses this: the call still
    # starts on time, decodes a small-looking batch, and by the time the
    # *next* call detects the elapsed gap, this one's samples are already
    # recorded.
    class _StubParser:
        def decode(self, payload):
            data = bytes([1, 0]) + (1).to_bytes(1, "little", signed=True)
            return [
                (
                    "resault_prtouch_pres",
                    {
                        "ch": 0,
                        "datas": data,
                        "ticks": pack([1000000 + int((t[0] - 1000) * 1000000)]),
                    },
                )
            ]

    t = [1000.0]

    class _StubLink:
        parser = _StubParser()

        def read_frames(self, timeout):
            yield b"\x00", 0, t[0]  # read before the stall
            t[0] += p.DRAIN_STALL_THRESHOLD + 0.1  # the stall happens here
            yield b"\x00", 0, t[0]  # decoded only once the read resumes

    w = clocked_worker()
    w.seen = [p.DISCARD_SAMPLES] * p.CHANNELS_MAX
    w.link = _StubLink()
    monkeypatch.setattr(p.time, "monotonic", lambda: t[0])

    w._drain()
    assert len(w.samples[0]) == 0  # both payloads from this call are dropped


class _FakeSerial:
    def __init__(self):
        self.written = []

    def write(self, data):
        self.written.append(data)

    def close(self):
        pass


class _FakeParser:
    dictionary = {"config": {"CLOCK_FREQ": 144000000}}

    def encode(self, name, **kwargs):
        return b"ENC:" + name.encode()

    def pin(self, name):
        return 0


class _FakeLink:
    def __init__(self, fail_query=False):
        self.parser = _FakeParser()
        self.seq = 0
        self.ser = _FakeSerial()
        self.fail_query = fail_query

    def query(self, *args, **kwargs):
        if self.fail_query:
            raise p.serial.SerialException("no reply")

    def close(self):
        pass

    def stop_on_close(self):
        self.ser.write(b"stop")

    def verify_idle(self):
        pass


def test_stop_and_close_still_attempts_stop_when_query_fails():
    w = p.BoardWorker(None)
    fake = _FakeLink(fail_query=True)
    w.link = fake
    w.streaming = True
    w.board_streaming = True
    with pytest.raises(p.serial.SerialException):
        w.stop_and_close()
    assert fake.ser.written  # close()'s fallback stop was still sent
    assert w.link is None
    assert w.board_streaming is False


class _ExplodingLink:
    def __init__(self):
        self.parser = _FakeParser()
        self.seq = 0
        self.ser = _FakeSerial()

    def read_frames(self, timeout):
        raise p.serial.SerialException("link lost")
        yield  # pragma: no cover - makes this a generator

    def close(self):
        pass

    def stop_on_close(self):
        self.ser.write(b"stop")

    def verify_idle(self):
        pass


def test_drain_link_loss_keeps_board_streaming_flag_for_close():
    w = p.BoardWorker(None)
    w.last_clock_sync = p.time.monotonic()
    fake = _ExplodingLink()
    w.link = fake
    w.streaming = True
    w.board_streaming = True
    w._drain()
    assert w.streaming is False  # the drain loop itself stops
    assert w.board_streaming is True  # but the MCU might still be emitting
    w.close()
    assert fake.ser.written  # close() still attempted the stop


class _FakeOpenStartLink:
    """identify/get_config succeed, but start_prtouch_pres's ack is lost."""

    def __init__(self, *args, **kwargs):
        self.parser = _FakeParser()
        self.seq = 0
        self.ser = _FakeSerial()

    def identify(self, tries=4):
        return self.parser

    def query(self, name, want, **kwargs):
        if name == "get_config":
            return {
                "is_config": True,
                "crc": p.board_config(self.parser, _FakeV23Config())[1],
                "is_shutdown": False,
            }
        if name == "get_clock":
            self.last_query_sent = p.time.monotonic()
            return {"clock": 0}
        raise p.serial.SerialException("ack lost for %s" % name)

    def send(self, payload):
        pass

    def close(self):
        pass

    def stop_on_close(self):
        self.ser.write(b"stop")

    def verify_idle(self):
        pass


class _FakeV23Config:
    serial_port = "/dev/fake"
    baud = 230400
    cfg_regs = 60
    swap_pin = "PA8"
    channel_pins = [("PB10", "PB2")]


def test_open_and_start_marks_board_streaming_before_the_ack(monkeypatch):
    # If the MCU receives start_prtouch_pres but its ack is lost (or the
    # request is cancelled waiting for one), the board may already be
    # streaming even though open_and_start() ends up raising. board_streaming
    # must reflect that *before* the query, not after it succeeds, or the
    # except-clause's close() below has nothing telling it to send a stop.
    created = {}

    def fake_link(*args, **kwargs):
        link = _FakeOpenStartLink()
        created["link"] = link
        return link

    monkeypatch.setattr(p, "BoardLink", fake_link)
    w = p.BoardWorker(_FakeV23Config())
    with pytest.raises(p.serial.SerialException):
        w.open_and_start()
    assert created["link"].ser.written  # close()'s fallback stop was sent
    assert w.board_streaming is False  # cleared after close() attempted it


def test_native_crc_matches_independent_reflected_polynomial():
    def reference(data):
        crc = 0xFFFF
        for value in data:
            crc ^= value
            for _ in range(8):
                crc = (crc >> 1) ^ (0x8408 if crc & 1 else 0)
        return crc

    assert p.crc16(b"123456789") == 0x6F91
    assert p.crc16(b"") == 0xFFFF
    rng = random.Random(0)
    cases = [bytes([value]) for value in range(256)]
    cases += [
        bytes(rng.randrange(256) for _ in range(length))
        for length in range(p.MSG_MAX + 1)
        for _ in range(4)
    ]
    for data in cases:
        assert p.crc16(data) == reference(data)


def test_crc_still_rejects_corrupt_frame_and_recovers():
    valid = p.build_block(3, b"abc")
    corrupt = bytearray(valid)
    corrupt[3] ^= 0x40
    # Supply enough subsequent traffic to resolve any plausible partial
    # frame length encountered while resynchronizing past the corrupt frame.
    payloads, sequences, remaining = p.split_blocks(bytes(corrupt) + valid * 10)
    assert payloads == [b"abc"] * 10
    assert sequences == [3] * 10
    assert remaining == b""


def measurement_probe(monkeypatch, feed=None):
    clock = SimpleNamespace(now=10.0, pauses=[])
    monkeypatch.setattr(p.time, "monotonic", lambda: clock.now)
    probe = object.__new__(p.V23LoadCell)
    probe.settle_time = probe.sample_time = 0.15
    probe.sample_timeout = 0.5
    probe.channel_pins = [None] * 4
    probe.gcode = SimpleNamespace(error=RuntimeError)
    probe.worker = p.BoardWorker(None)
    probe.worker.streaming = True
    probe.worker.acq_period = 0.00078125

    def pause(duration):
        assert duration >= 0
        clock.pauses.append(duration)
        clock.now += duration
        if feed is not None:
            feed(probe.worker, clock.now)

    probe._pause = pause
    return probe, clock


def fresh_samples(at, value, count=5):
    return [(at - index * 0.001, value) for index in range(count)]


def test_measure_waits_for_delayed_channel_after_settling(monkeypatch):
    def feed(worker, now):
        for ch in range(4):
            at = now if ch or now >= 10.35 else 10.05
            worker.samples[ch] = fresh_samples(at, ch + 1)

    probe, clock = measurement_probe(monkeypatch, feed)
    assert probe._measure() == [1, 2, 3, 4]
    assert clock.now == pytest.approx(10.36)
    assert max(clock.pauses[2:]) <= p.MEASUREMENT_RETRY_INTERVAL


def test_measure_never_reuses_pre_settle_data(monkeypatch):
    probe, clock = measurement_probe(monkeypatch)
    probe.worker.samples = [fresh_samples(10.1, 42) for _ in range(4)]
    with pytest.raises(p._RetryableProbeError, match="ch0=0 samples"):
        probe._measure()
    assert clock.now == pytest.approx(10.65)


def test_measure_rolling_window_excludes_channels_that_went_stale(monkeypatch):
    def feed(worker, now):
        worker.samples[0] = fresh_samples(now, 1) if now >= 10.55 else []
        for ch in (1, 2, 3):
            worker.samples[ch] = fresh_samples(min(now, 10.3), ch + 1)

    probe, clock = measurement_probe(monkeypatch, feed)
    with pytest.raises(p._RetryableProbeError, match="ch1=0 samples") as error:
        probe._measure()
    assert "ch0=5 samples" in str(error.value)
    assert "window 0.150s" in str(error.value)
    assert clock.now == pytest.approx(10.65)


def test_measure_timeout_reports_all_missing_channels(monkeypatch):
    probe, clock = measurement_probe(monkeypatch)
    with pytest.raises(p._RetryableProbeError, match="within 0.500s") as error:
        probe._measure()
    for ch in range(4):
        assert "ch%d=0 samples (age none)" % ch in str(error.value)
    assert clock.now == pytest.approx(10.65)


def test_measure_does_not_accept_data_after_slow_query_exceeds_deadline(
    monkeypatch,
):
    def feed(worker, now):
        worker.samples = [fresh_samples(now, ch + 1) for ch in range(4)]

    probe, clock = measurement_probe(monkeypatch, feed)
    query = probe.worker.channel_measurement

    def delayed_query(*args, **kwargs):
        result = query(*args, **kwargs)
        clock.now += 0.4
        return result

    probe.worker.channel_measurement = delayed_query
    with pytest.raises(p._RetryableProbeError, match="within 0.500s"):
        probe._measure()
    assert clock.now == pytest.approx(10.7)


def test_measure_rejects_reactor_oversleep_before_first_query(monkeypatch):
    probe, clock = measurement_probe(monkeypatch)
    pause = probe._pause

    def delayed_pause(duration):
        pause(duration)
        if len(clock.pauses) == 2:
            clock.now += 1.0

    probe._pause = delayed_pause
    with pytest.raises(p._RetryableProbeError, match="no snapshot completed"):
        probe._measure()


@pytest.mark.parametrize("shutdown", [False, True])
def test_measure_aborts_when_stream_stops_while_waiting(monkeypatch, shutdown):
    def feed(worker, now):
        if now > 10.31:
            if shutdown:
                worker.stopping.set()
            else:
                worker.streaming = False

    probe, clock = measurement_probe(monkeypatch, feed)
    with pytest.raises(RuntimeError, match="board stream stopped"):
        probe._measure()
    assert clock.now < 10.65


def test_channel_measurement_handles_overlapping_batch_timestamps(monkeypatch):
    monkeypatch.setattr(p.time, "monotonic", lambda: 10.3)
    worker = p.BoardWorker(None)
    worker.acq_period = 0.001
    worker.samples[0] = [
        (10.18, 1),
        (10.25, 2),
        (10.14, 1000),
        (10.26, 3),
        (10.27, 4),
        (10.28, 5),
        (10.5, 1000),
    ]
    means, coverage = worker.channel_measurement(10.16, 1, 5, window=0.15)
    assert means == [3]
    assert coverage[0][0] == 5


def test_channel_measurement_overlapping_packets_match_full_history_scan(
    monkeypatch,
):
    worker = p.BoardWorker(None)
    worker.acq_period = 0.001
    worker.seen = [p.DISCARD_SAMPLES] * p.CHANNELS_MAX
    now = [10.0]
    monkeypatch.setattr(p.time, "monotonic", lambda: now[0])
    # Build valid compressed batches whose timestamp ranges overlap. A
    # reverse scan must not stop at the first old sample within a later batch.
    data = bytes([20]) + bytes(5) + bytes([1]) * 20
    for i in range(500):
        now[0] = 10.0 + i * 0.01
        for ch in range(4):
            worker.samples[ch].extend(
                (now[0] - (19 - j) * 0.001, j) for j in range(20)
            )
    for age in (0.01, 0.015, 0.05, 0.15, 0.4):
        cutoff = now[0] - age
        expected = worker.channel_means(cutoff, 4, 5)
        actual, coverage = worker.channel_measurement(10.0, 4, 5, window=age)
        assert actual == expected
        assert all(count >= 5 for count, _ in coverage)


WIRE_DICT = {
    "commands": {
        "identify offset=%u count=%c": 1,
        "allocate_oids count=%c": 8,
        "config_prtouch_pres oid=%c idx=%c swp_pin=%u clk_pin=%u sdo_pin=%u": 72,
        "finalize_config crc=%u": 6,
        "get_config": 7,
        "get_clock": 5,
        "start_prtouch_pres oid=%c cfg_regs=%c acq_tick=%u ned_tftr=%c ned_hftr=%c ned_lftr=%u min_hold=%i max_hold=%i add_hold=%i lmt_dead=%u": 71,
        "stop_prtouch_pres oid=%c sta_swap=%c": 70,
    },
    "responses": {
        "identify_response offset=%u data=%.*s": 0,
        "config is_config=%c crc=%u is_shutdown=%c move_count=%hu": 81,
        "clock clock=%u": 80,
        "ack_prtouch oid=%c err=%c expar0=%u expar1=%u": -24,
        "resault_prtouch_pres oid=%c tri_chxs=%c buf_len=%c ch=%c idx=%c len=%c ticks=%.*s datas=%.*s": -23,
    },
    "enumerations": {"pin": {"PA0": [0, 16], "PB0": [16, 16], "PC0": [32, 16]}},
    "config": {"CLOCK_FREQ": 144000000},
    "version": "test-v23",
}


class WireBoard:
    """Byte-level MCU simulator: validates sequencing before dispatching.

    Faults drop commands or replies, independently of the host transport.
    An old-sequence retry receives a NAK and cannot re-execute a command.
    """

    def __init__(self, monkeypatch):
        self.now = 100.0
        self.expected = 9
        self.incoming = bytearray()
        self.parser = p.MessageParser(WIRE_DICT)
        self.dictionary = zlib.compress(json.dumps(WIRE_DICT).encode())
        self.executed = []
        self.writes = []
        self.drop_command = None
        self.drop_reply = None
        self.configured = False
        self.crc = 0
        self.channels = []
        self.streaming = False
        self.emit_stream = False
        self.stop_ignored = False
        self.ack_error = 0
        self.bad_config = False
        self.closed = False
        self.opens = 0
        monkeypatch.setattr(p.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(p.serial, "Serial", self.open)

    def open(self, *args, **kwargs):
        self.opens += 1
        self.closed = False
        return self

    @property
    def in_waiting(self):
        return len(self.incoming)

    def response(self, name, seq=None, **args):
        payload = bytes(
            self.parser.parser.messages_by_name[name].encode_by_name(**args)
        )
        self.incoming.extend(
            p.build_block(self.expected if seq is None else seq, payload)
        )

    def ack(self):
        self.incoming.extend(p.build_block(self.expected, b""))

    def write(self, data):
        self.writes.append(data)
        payloads, seqs, rest = p.split_blocks(data)
        for payload, seq in zip(payloads, seqs):
            if seq != self.expected:
                self.ack()
                continue
            messages = self.parser.decode(payload)
            if messages and messages[0][0] == self.drop_command:
                self.drop_command = None
                continue
            self.expected = (self.expected + 1) & 15
            for name, args in messages:
                self.executed.append((name, args))
                if name == "identify":
                    offset = args["offset"]
                    self.response(
                        "identify_response",
                        offset=offset,
                        data=self.dictionary[offset : offset + args["count"]],
                    )
                elif name == "get_config":
                    self.response(
                        "config",
                        is_config=int(self.configured),
                        crc=self.crc,
                        is_shutdown=int(self.bad_config),
                        move_count=100,
                    )
                elif name == "allocate_oids":
                    self.channels = []
                elif name == "config_prtouch_pres":
                    self.channels.append(args)
                elif name == "finalize_config":
                    self.configured, self.crc = True, args["crc"]
                elif name == "get_clock":
                    self.response(
                        "clock", clock=int(self.now * 144000000) & 0xFFFFFFFF
                    )
                elif name in ("start_prtouch_pres", "stop_prtouch_pres"):
                    if not self.ack_error:
                        if name == "start_prtouch_pres":
                            self.streaming = True
                        elif not self.stop_ignored:
                            self.streaming = False
                    if name != self.drop_reply:
                        self.response(
                            "ack_prtouch",
                            oid=0,
                            err=self.ack_error,
                            expar0=0,
                            expar1=0,
                        )
            self.ack()
        return len(data)

    def read(self, size):
        self.now += 0.01
        if self.emit_stream and self.streaming:
            tick = int(self.now * 144000000) & 0xFFFFFFFF
            self.response(
                "resault_prtouch_pres",
                oid=0,
                tri_chxs=0,
                buf_len=1,
                ch=0,
                idx=0,
                len=1,
                ticks=pack([tick]),
                datas=pack([1]),
            )
        result = bytes(self.incoming[:size])
        del self.incoming[:size]
        return result

    def reset_input_buffer(self):
        self.incoming.clear()

    def close(self):
        self.closed = True


def test_config_fingerprint_covers_pins_channel_order_and_count():
    parser = p.MessageParser(WIRE_DICT)
    cfg = _FakeV23Config()
    original = p.board_config(parser, cfg)[1]
    for swap, pins in [
        ("PA9", cfg.channel_pins),
        ("PA8", [("PB11", "PB2")]),
        ("PA8", [("PB10", "PB3")]),
        ("PA8", [("PB10", "PB2"), ("PA7", "PA6")]),
    ]:
        other = SimpleNamespace(swap_pin=swap, channel_pins=pins)
        assert p.board_config(parser, other)[1] != original
    pair = SimpleNamespace(
        swap_pin="PA8", channel_pins=[("PB10", "PB2"), ("PA7", "PA6")]
    )
    before = p.board_config(parser, pair)[1]
    pair.channel_pins.reverse()
    assert p.board_config(parser, pair)[1] != before


def test_native_enum_parser_supports_scalars_and_multidigit_ranges():
    parser = p.MessageParser(
        {
            "enumerations": {
                "pin": {"PC13": 45, "gpio18": [80, 5], "PB0": [16, 16]}
            }
        }
    )
    assert parser.pin("PC13") == 45
    assert parser.pin("gpio20") == 82
    assert parser.pin("PB10") == 26
    with pytest.raises(ValueError, match="unknown pin"):
        parser.pin("PC12")


@pytest.mark.parametrize(
    "lost", ["allocate_oids", "config_prtouch_pres", "finalize_config"]
)
def test_dropped_config_block_retries_identically_and_verifies(
    monkeypatch, lost
):
    board = WireBoard(monkeypatch)
    board.drop_command = lost
    worker = p.BoardWorker(_FakeV23Config())
    worker.open_and_start()
    assert board.configured and len(board.channels) == 1 and board.streaming
    assert sum(n == lost for n, _ in board.executed) == 1
    assert sum(n == "get_config" for n, _ in board.executed) == 2
    worker.stop_and_close()
    assert not board.streaming and board.closed


def test_config_change_is_rejected_before_start(monkeypatch):
    board = WireBoard(monkeypatch)
    board.configured, board.crc = True, 0x7623
    worker = p.BoardWorker(_FakeV23Config())
    with pytest.raises(p.serial.SerialException, match="power cycle"):
        worker.open_and_start()
    assert not board.streaming
    assert not any(n == "start_prtouch_pres" for n, _ in board.executed)


def test_configuration_is_checked_again_after_finalize(monkeypatch):
    board = WireBoard(monkeypatch)
    write = board.write

    def corrupt_crc(data):
        result = write(data)
        if board.configured:
            board.crc ^= 1
        return result

    board.write = corrupt_crc
    worker = p.BoardWorker(_FakeV23Config())
    with pytest.raises(p.serial.SerialException, match="verification failed"):
        worker.open_and_start()
    assert not board.streaming


def test_lost_start_response_does_not_execute_start_twice_and_cleanup_stops(
    monkeypatch,
):
    board = WireBoard(monkeypatch)
    board.drop_reply = "start_prtouch_pres"
    worker = p.BoardWorker(_FakeV23Config())
    with pytest.raises(p.serial.SerialException, match="ack_prtouch"):
        worker.open_and_start()
    assert sum(n == "start_prtouch_pres" for n, _ in board.executed) == 1
    assert sum(n == "stop_prtouch_pres" for n, _ in board.executed) == 1
    assert not board.streaming and board.closed


def test_lost_clock_response_reissues_only_acknowledged_read(monkeypatch):
    board = WireBoard(monkeypatch)
    worker = p.BoardWorker(_FakeV23Config())
    worker.open_and_start()
    response = board.response
    dropped = []

    def drop_one_clock(name, **args):
        if name == "clock" and not dropped:
            dropped.append(True)
            return
        return response(name, **args)

    board.response = drop_one_clock
    before = board.now
    first_write = len(board.writes)
    worker._sync_clock()
    assert dropped and board.now - before < p.DRAIN_STALL_THRESHOLD
    reads = board.writes[first_write:]
    assert len(reads) == 2 and reads[0] != reads[1]
    assert worker.clock.sent > before
    assert worker.clock.sent == worker.link.last_query_sent
    assert worker.clock.sample_time(worker.clock.tick, board.now) <= board.now
    worker.stop_and_close()


def test_drain_survives_malformed_clock_response(monkeypatch):
    # A bad/unexpected "clock" response (missing the field _sync_clock reads)
    # must fail only that one sync attempt, not propagate out of _drain() and
    # kill the worker thread -- the mechanism traced as a plausible cause of
    # the board silently going unresponsive until a full Klipper restart.
    class _StubLink:
        parser = SimpleNamespace(decode=lambda payload: [])

        def query(self, *args, **kwargs):
            return {}  # no "clock" key

        def read_frames(self, timeout):
            return iter(())

    w = clocked_worker(now=1000.0)
    w.link = _StubLink()
    w.streaming = True
    t = [1000.0 + p.CLOCK_SYNC_INTERVAL + 0.1]
    monkeypatch.setattr(p.time, "monotonic", lambda: t[0])

    w._drain()  # must not raise

    assert w.last_clock_sync == 1000.0  # unchanged: the sync was skipped
    assert w.streaming  # unlike a real link-loss, drain keeps going


def test_lost_clock_command_retries_same_frame(monkeypatch):
    board = WireBoard(monkeypatch)
    worker = p.BoardWorker(_FakeV23Config())
    worker.open_and_start()
    board.drop_command = "get_clock"
    first_write = len(board.writes)
    before = board.now
    worker._sync_clock()
    reads = board.writes[first_write:]
    assert len(reads) == 2 and reads[0] == reads[1]
    assert worker.clock.sent == before
    assert board.now - before < p.DRAIN_STALL_THRESHOLD
    worker.stop_and_close()


def test_persistently_missing_clock_reply_stops_acquisition(monkeypatch):
    board = WireBoard(monkeypatch)
    worker = p.BoardWorker(_FakeV23Config())
    worker.open_and_start()
    response = board.response

    def drop_clock(name, **args):
        if name != "clock":
            return response(name, **args)

    board.response = drop_clock
    board.now += p.CLOCK_SYNC_INTERVAL
    before = board.now
    worker._drain()
    assert not worker.streaming and worker.board_streaming
    assert board.now - before < p.DRAIN_STALL_THRESHOLD
    worker.stop_and_close()
    assert not board.streaming and board.closed


def test_stale_ack_cannot_satisfy_later_stop(monkeypatch):
    board = WireBoard(monkeypatch)
    worker = p.BoardWorker(_FakeV23Config())
    worker.open_and_start()
    board.drop_reply = "stop_prtouch_pres"
    board.response(
        "ack_prtouch", seq=worker.link.seq, oid=0, err=0, expar0=0, expar1=0
    )
    with pytest.raises(p.serial.SerialException, match="ack_prtouch"):
        worker.stop_and_close()
    assert board.closed and not board.streaming


def test_error_ack_does_not_claim_start_succeeded(monkeypatch):
    board = WireBoard(monkeypatch)
    board.ack_error = 7
    worker = p.BoardWorker(_FakeV23Config())
    with pytest.raises(p.serial.SerialException, match="rejected"):
        worker.open_and_start()
    assert not worker.streaming and board.closed


def test_stop_must_quiet_the_pressure_stream(monkeypatch):
    board = WireBoard(monkeypatch)
    worker = p.BoardWorker(_FakeV23Config())
    worker.open_and_start()
    board.emit_stream = board.stop_ignored = True
    with pytest.raises(p.serial.SerialException, match="still streaming"):
        worker.stop_and_close()
    assert board.closed


def test_healthy_session_reuses_dictionary_but_rechecks_config(monkeypatch):
    board = WireBoard(monkeypatch)
    worker = p.BoardWorker(_FakeV23Config())
    worker.open_and_start()
    identities = sum(n == "identify" for n, _ in board.executed)
    worker.stop_and_close(keep_open=True)
    assert not board.closed and not board.streaming
    worker.open_and_start()
    assert board.opens == 1
    assert sum(n == "identify" for n, _ in board.executed) == identities
    assert sum(n == "get_config" for n, _ in board.executed) == 3
    worker.stop_and_close()


def test_reset_invalidates_cached_session(monkeypatch):
    board = WireBoard(monkeypatch)
    worker = p.BoardWorker(_FakeV23Config())
    worker.open_and_start()
    worker.stop_and_close(keep_open=True)
    board.configured = False
    with pytest.raises(p.serial.SerialException, match="board reset"):
        worker.open_and_start()
    assert worker.link is None and board.closed
    identities = sum(n == "identify" for n, _ in board.executed)
    worker.open_and_start()
    assert sum(n == "identify" for n, _ in board.executed) > identities
    worker.stop_and_close()


@pytest.mark.parametrize("stiffness", [50, 300, 600, 800, 1000, 1500])
@pytest.mark.parametrize("phase", [0, 0.001, 0.005, 0.0099])
def test_fine_pass_has_enough_points_across_supported_stiffness(
    stiffness, phase
):
    probe = object.__new__(p.V23LoadCell)
    probe.coarse_step, probe.fine_step = 0.05, 0.01
    probe.min_stiffness = 50
    probe.max_travel, probe.force_safety_limit = 3.0, 300000
    probe.trigger_force, probe.fit_min_force = 10000, 2000
    z, contact = [1.0], 0.18 + phase
    probe._measure = lambda: [-max(0.0, (contact - z[0]) * stiffness * 1000)]

    def step(dz):
        z[0] += dz
        return z[0]

    points = probe._approach(SimpleNamespace(error=RuntimeError), step, 1.0)
    result = p.fit_contact(points, probe.fit_min_force)
    assert result is not None and result[2] >= 3
    assert result[0] == pytest.approx(contact, abs=1e-8)
    assert max(f for _, f in points) <= probe.force_safety_limit


def test_fine_pass_still_aborts_at_force_limit_before_three_points():
    probe = object.__new__(p.V23LoadCell)
    # Small coarse steps reach 15000 without crossing the 20000 safety
    # limit; the fine pass then needs another point and must abort at it.
    probe.coarse_step, probe.fine_step = 0.005, 0.01
    probe.min_stiffness = 50
    probe.max_travel, probe.force_safety_limit = 3.0, 20000
    probe.trigger_force, probe.fit_min_force = 10000, 2000
    z = [1.0]
    probe._measure = lambda: [-max(0.0, (0.15 - z[0]) * 1500000)]

    def step(dz):
        z[0] += dz
        return z[0]

    with pytest.raises(RuntimeError, match="force_safety_limit"):
        probe._approach(SimpleNamespace(error=RuntimeError), step, 1.0)


def test_relief_confirmation_rejects_spikes_without_accepting_persistent_load():
    readings = iter([700, 0, 0])
    assert (
        p.resolve_backoff(lambda: next(readings), lambda dz: None, 0.05, 0, 500)
        == 0
    )
    assert (
        p.resolve_backoff(lambda: 700, lambda dz: None, 0.05, 0.1, 500) == 700
    )


def test_board_clock_wrap_delay_drift_and_expiration():
    clock = p.BoardClock(1000000)
    clock.update(0xFFFFFFF0, 10.0)
    assert 10.0 < clock.sample_time(0x10, 10.1) < 10.000032
    assert clock.sample_time(0xFFFFFFE0, 10.1) < 10.0
    assert clock.sample_time(0x10, 10.1) == clock.sample_time(0x10, 10.5)
    with pytest.raises(ValueError, match="stale"):
        clock.sample_time(0x10, 20.0)


@pytest.mark.parametrize("earlier_error", [False, True])
def test_diagnostic_reports_cleanup_failure_and_preserves_measurement_error(
    earlier_error,
):
    probe = object.__new__(p.V23LoadCell)
    probe._start = lambda: None
    probe._stop = lambda: False

    def measure():
        if earlier_error:
            raise RuntimeError("measurement failed")
        return [0]

    probe._measure = measure
    times = iter([0, 0, 2])
    probe.reactor = SimpleNamespace(monotonic=lambda: next(times))
    messages = []
    cmd = SimpleNamespace(
        error=RuntimeError,
        get_float=lambda *a, **k: 1.0,
        respond_info=messages.append,
    )
    with pytest.raises(
        RuntimeError,
        match="measurement failed" if earlier_error else "cleanup failed",
    ):
        probe.cmd_BED_LOAD_CELL_DIAGNOSTIC(cmd)
    assert not messages


@pytest.mark.parametrize("motion_failed", [False, True])
def test_acquisition_waits_for_queued_motion_before_initial_tare(motion_failed):
    probe = object.__new__(p.V23LoadCell)
    motion_pending = [True]
    acquisitions = []

    def wait_moves():
        if motion_failed:
            raise RuntimeError("queued motion failed")
        motion_pending[0] = False

    def start_acquisition():
        assert not motion_pending[0], "tare would include queued motion"
        acquisitions.append(True)
        return "test-v23"

    probe.printer = SimpleNamespace(
        lookup_object=lambda name: SimpleNamespace(wait_moves=wait_moves)
    )
    probe.worker = SimpleNamespace(open_and_start_with_retry=start_acquisition)
    probe.gcode = SimpleNamespace(error=RuntimeError)
    probe._call = lambda callback, timeout=None: callback()
    probe._pause = lambda seconds: None
    if motion_failed:
        with pytest.raises(RuntimeError, match="queued motion failed"):
            probe._start()
        assert not acquisitions
    else:
        probe._start()
        assert acquisitions == [True] and not motion_pending[0]


def test_real_v23_packet_decodes_force_and_mcu_ticks():
    # First pressure frame of the 2026-11-16 five-second hardware capture.
    payload = bytes.fromhex(
        "6900003f02000019072aab490d5c630baf01d0a901c4ae0186a901a1ad019ead01"
        "12071556ccccfa92fbeffd0e011201b400bf00"
    )
    name, vals = p.MessageParser(WIRE_DICT).decode(payload)[0]
    assert name == "resault_prtouch_pres" and vals["ch"] == 2
    assert p.unzip_data(vals["ticks"], False) == [
        1666977097,
        1667087444,
        1667196452,
        1667306728,
        1667415662,
        1667525647,
        1667635629,
    ]
    assert p.unzip_data(vals["datas"], True) == [
        -340788,
        -341922,
        -342451,
        -342181,
        -341907,
        -341727,
        -341536,
    ]


def test_cancelled_request_still_performs_bounded_acknowledged_cleanup(
    monkeypatch,
):
    board = WireBoard(monkeypatch)
    worker = p.BoardWorker(_FakeV23Config())
    worker.open_and_start()
    worker.stopping.set()
    before = board.now
    worker.close()
    assert not board.streaming and board.closed
    assert board.now - before < 1.5


def test_cleanup_terminates_even_when_serial_never_replies(monkeypatch):
    board = WireBoard(monkeypatch)
    worker = p.BoardWorker(_FakeV23Config())
    worker.open_and_start()
    board.write = lambda data: len(data)
    before = board.now
    worker.close()
    assert board.closed and board.now - before < 1.6


def test_clock_resync_drops_old_samples_instead_of_retiming_them(monkeypatch):
    worker = clocked_worker(1000.0)
    worker._add_samples(
        {"ch": 0, "datas": pack([1]), "ticks": pack([1000000])}, 1000.1
    )
    worker.clock.update(2000000, 1000.9)
    worker._add_samples(
        {"ch": 0, "datas": pack([99]), "ticks": pack([1100000])}, 1001.0
    )
    assert list(worker.samples[0]) == [(1000.0, 1)]


def test_noisy_unloaded_baseline_aborts_before_motion():
    probe = object.__new__(p.V23LoadCell)
    probe.fit_min_force = 2000
    readings = iter([[0], [0], [5000], [-5000], [0]])
    probe._measure = lambda: next(readings)
    moves = []
    with pytest.raises(p._RetryableProbeError, match="unloaded noise") as error:
        probe._approach(SimpleNamespace(error=RuntimeError), moves.append, 1.0)
    assert not moves
    # The actual noise value and baseline readings must be in the message:
    # a bare "too high" with no numbers isn't diagnosable after the fact.
    assert "noise" in str(error.value) and "counts" in str(error.value)
    assert "5000" in str(error.value)


def test_drain_publishes_ticks_without_waiting_a_fifty_ms_batch(monkeypatch):
    worker = clocked_worker()
    now = [1000.0]
    monkeypatch.setattr(p.time, "monotonic", lambda: now[0])
    vals = {"ch": 0, "ticks": pack([1000000]), "datas": pack([123])}

    def frames(timeout):
        yield b"packet", 0, now[0]
        now[0] += timeout

    worker.link = SimpleNamespace(
        read_frames=frames,
        parser=SimpleNamespace(
            decode=lambda data: [("resault_prtouch_pres", vals)]
        ),
    )
    worker._drain()
    assert list(worker.samples[0]) == [(1000.0, 123)]
    assert now[0] - worker.samples[0][-1][0] <= 0.011


def test_full_history_keeps_recent_samples_and_measurement_coverage(
    monkeypatch,
):
    worker = clocked_worker(1000.0)
    for tick in range(999000, 1000000):
        # Exercise eviction, not just a history smaller than the limit.
        for _ in range(21):
            worker.samples[0].append((999.0 + tick / 1000000.0, 99))
    worker._add_samples(
        {
            "ch": 0,
            "ticks": pack([1000000, 1001000, 1002000, 1003000, 1004000]),
            "datas": pack([1, 2, 3, 4, 5]),
        },
        1000.01,
    )
    monkeypatch.setattr(p.time, "monotonic", lambda: 1000.01)
    assert len(worker.samples[0]) <= p.SAMPLE_HISTORY_LIMIT
    assert worker.channel_means(1000.0, 1, 5) == [3.0]
