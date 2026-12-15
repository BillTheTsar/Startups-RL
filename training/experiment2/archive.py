"""Import the expanded M3 archive exactly once, without changing its sampling population."""
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import torch

from training.history import runner
from training.history.calibration import require
from training.history.continuation import checksum, relabel
from .protocol import ARCHIVE_SHA

DEMO_SHA = "f9390b21e248848e54b1069fbb913616fcc572329c09b472166625357f71cc2b"
ORDINARY_SHA = "7ddf11be628b73c540317365af6ea77281d794006952ec234e93aec4bccdbdd2"
ZIP_SHA = "618e6ba134756f2d79130bbb4fb26e6db8e3daa1c7f73353593072bbd8abfa3a"


def logical(t, old):
    # The original receipt includes the 51-rival reward. Recompute that single field
    # for the identity check even after relabeling. Replay.unpack verifies the new one.
    reward = sum(old[k] * sign for k, sign in t.outcomes)
    h = sha256(repr((tuple(t.indices), tuple(t.actions), tuple(t.outcomes), reward)).encode())
    for value in (t.frames, t.masks):
        h.update(str((tuple(value.shape), value.dtype)).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def check_partition(replay, old, *, demo):
    tapes = list(dict.fromkeys(t for t, _ in replay.rows))
    require(len(tapes) == (3520 if demo else 473)
            and replay.capacity == (88854 if demo else 40000)
            and len(replay.rows) == (88854 if demo else 11138)
            and replay.cursor == len(replay.rows) % replay.capacity
            and sum(len(t.frames) for t in tapes) == (357382 if demo else 45023)
            and replay.rows == [(t, i) for t in tapes for i in range(len(t.actions))]
            and all(all(v == 1 for _, v in t.outcomes) == demo for t in tapes),
            "incomplete or reordered seed partition")
    require(runner.digest([logical(t, old) for t in tapes]) == (DEMO_SHA if demo else ORDINARY_SHA),
            "original M3 tape fingerprints differ")


def import_seed(path, old, weights, smoke):
    # A local smoke can read the existing private ZIP directly. A worker needs only archive.pt.
    if smoke and path.suffix.lower() == ".zip":
        require(checksum(path) == ZIP_SHA, "unexpected study ZIP")
        with ZipFile(path) as z:
            raw = z.read("archive.pt")
        require(sha256(raw).hexdigest() == ARCHIVE_SHA, "wrong seed member")
        data = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
        del raw
        require(all(data.get(k) == v for k, v in runner.header(runner.TRACE_FORMAT).items()),
                "wrong archive format")
    else:
        require(path.stat().st_size == 542623013 and checksum(path) == ARCHIVE_SHA, "wrong seed archive")
        data = runner.load(path, runner.TRACE_FORMAT)
    require(data["pool"] == list(old) == list(weights)[:51]
            and data["weights_sha256"] == runner.digest(old) and data["teacher"] == "ThresholdPlayer2",
            "unexpected source objective or teacher")
    parts = []
    for name in ("demo", "non_demo"):
        part = runner.Replay.unpack(data[name], old)
        check_partition(part, old, demo=name == "demo")
        relabel(part, weights)
        parts.append(part)
    return tuple(parts)
