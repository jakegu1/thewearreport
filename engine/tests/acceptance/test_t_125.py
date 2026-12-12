"""T-125 acceptance contract. All pixels, camera results and button presses are synthetic."""

from __future__ import annotations

import datetime
import json
import os
import socket
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import privacy_guard
from wearreport import detect, fetch, registry
from wearreport.tools import judge_hosted, pilot_heights
from wearreport.tools import spotcheck as sc

NOW = datetime.datetime(2026, 6, 21, 8, 30, tzinfo=datetime.UTC)
MODEL = "yolox_m.onnx"
SHA = detect.MODEL_SHA256[MODEL]
OPEN = detect.Detection("umbrella", 0.91, (20.0, 25.0, 60.0, 45.0))
DUPLICATE = detect.Detection("umbrella", 0.72, (32.0, 24.0, 72.0, 40.0))
LOW = detect.Detection("umbrella", 0.35001, (80.0, 10.0, 91.0, 15.0))
PERSON = detect.Detection("person", 0.94, (10.0, 40.0, 23.0, 64.0))


def _args(out: Path, seed: int = 31) -> list[str]:
    return ["--umbrella-check", "--view", "window", "--seed", str(seed), "--out-dir", str(out)]


def _unexpected(*args: object, **kwargs: object) -> Any:
    raise AssertionError("unexpected access to the network, file view, judge or live model")


class Sweep:
    """Synthetic listing, one-shot results and a detector keyed by a pixel."""

    def __init__(self) -> None:
        self.frames = [[OPEN, DUPLICATE], [LOW, PERSON], []]
        self.errors: list[fetch.ErrorKind] = []
        self.listings = 0
        self.fetched: list[str] = []
        self.detected: list[int] = []
        self.sha = SHA
        self.conf = detect.DEFAULT_CONF
        self.nms = detect.DEFAULT_NMS

    def cameras(self, key: str | None) -> list[registry.Camera]:
        self.listings += 1
        return [
            registry.Camera(f"hidden-{i}", "hidden", 0, 0, f"https://example.invalid/{i}")
            for i in range(len(self.frames) + len(self.errors))
        ]

    def fetch(self, cameras: Sequence[registry.Camera]) -> list[fetch.FrameResult]:
        batch: list[fetch.FrameResult] = []
        for camera in cameras:
            self.fetched.append(camera.id)
            i = int(camera.id.split("-")[1])
            if i < len(self.frames):
                pixels = np.full((80, 100, 3), i, dtype=np.uint8)
                batch.append(fetch.FrameResult(camera.id, pixels, 0, None))
            else:
                batch.append(
                    fetch.FrameResult(camera.id, None, 0, self.errors[i - len(self.frames)])
                )
        return batch

    def detect(self, frame: sc.Frame) -> list[detect.Detection]:
        index = int(frame[0, 0, 0])
        self.detected.append(index)
        return self.frames[index]

    def model(self, name: str) -> tuple[Sweep, sc.DetectorInfo]:
        assert name == MODEL
        return self, sc.DetectorInfo("yolox_m", self.sha, self.conf)


@pytest.fixture(autouse=True)
def sweep(monkeypatch: pytest.MonkeyPatch) -> Sweep:
    fake = Sweep()
    for name in (*sc.CI_VARIABLES, "TFL_APP_KEY", "DEEPINFRA_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(socket.socket, "connect", _unexpected)
    monkeypatch.setattr(registry, "list_cameras", fake.cameras)
    monkeypatch.setattr(fetch, "fetch_sweep", fake.fetch)
    monkeypatch.setattr(sc, "_open_detector", fake.model)
    monkeypatch.setattr(sc, "open_judge", _unexpected)
    monkeypatch.setattr(sc, "open_attribute_judge", _unexpected)
    monkeypatch.setattr(sc.ReviewDirectory, "create", _unexpected)
    return fake


class Script(sc.WindowReviewer):
    def __init__(self, answers: str) -> None:
        super().__init__()
        self.answers = answers
        self.seen: list[sc.UmbrellaTarget] = []

    def umbrellas(self, items: Sequence[sc.UmbrellaTarget], deadline: float) -> list[str]:
        assert 0 < deadline - time.monotonic() <= 1800
        self.seen.extend(items)
        return list(self.answers)


def _run(out: Path, reviewer: sc.WindowReviewer, *more: str, seed: int = 31) -> int:
    return sc.main([*_args(out, seed), *more], clock=lambda: NOW, reviewer=reviewer)


def _receipt(out: Path) -> dict[str, Any]:
    [path] = out.iterdir()
    assert path.suffix == ".json"
    data = json.loads(path.read_text("utf-8"))
    assert isinstance(data, dict)
    return data


def test_prediction_unit_and_receipt(
    sweep: Sweep, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Include a low score next to a short person and a whole frame without any person.
    sweep.frames += [[]] * 6
    sweep.errors = ["decode"]
    script = Script("ynu")
    assert _run(tmp_path, script, "--model", MODEL, "--source", "london") == 0
    assert sweep.listings == 1
    assert sweep.fetched == [f"hidden-{i}" for i in range(10)]
    assert sweep.detected == list(range(9))
    assert [item.target for item in script.seen] == [OPEN, DUPLICATE, LOW]
    assert [tuple(item.higher) for item in script.seen] == [(), (OPEN,), ()]
    data = _receipt(tmp_path)
    assert data == {
        "schema_version": 1,
        "started_at": "2026-06-21T08:30:00Z",
        "ended_at": "2026-06-21T08:30:00Z",
        "source": "london",
        "detector": "yolox_m",
        "sha256": SHA,
        "confidence": 0.35,
        "nms": 0.45,
        "cap": 60,
        "seed": 31,
        "cameras_listed": 10,
        "frames_decoded": 9,
        "errors": {"decode": 1, "http": 0, "network": 0, "timeout": 0},
        "frames_reviewed": 2,
        "candidates": 3,
        "shown": 3,
        "tp": 1,
        "fp": 1,
        "u": 1,
        "n": 2,
        "precision": 0.5,
    }
    for key in (
        "cameras_listed",
        "frames_decoded",
        "frames_reviewed",
        "candidates",
        "shown",
        "tp",
        "fp",
        "u",
        "n",
        "seed",
        "cap",
        "schema_version",
    ):
        assert type(data[key]) is int
    logs = capsys.readouterr()
    for marker in ("hidden-", "example.invalid", "base64", "data:image"):
        assert marker not in logs.err + logs.out


def test_unsampled_higher_box_is_still_visible_for_duplicate_scoring(
    sweep: Sweep, tmp_path: Path
) -> None:
    # With seed 31 the 61st prediction replaces slot zero of the 60-place reservoir.
    sweep.frames = [[OPEN, DUPLICATE]] + [[LOW]] * 59
    script = Script("n" + "y" * 59)
    assert _run(tmp_path, script) == 0
    data = _receipt(tmp_path)
    assert [item.target for item in script.seen] == [DUPLICATE, *([LOW] * 59)]
    assert tuple(script.seen[0].higher) == (OPEN,)
    image = sc.render_umbrella(script.seen[0])
    # The uniform source has neither the green target nor orange context.
    for color in ((0, 255, 0), (0, 165, 255)):
        assert np.any(np.all(image == color, axis=2))
    assert not script.seen[1].higher
    assert (data["candidates"], data["shown"], data["frames_reviewed"]) == (61, 60, 60)
    assert (data["tp"], data["fp"], data["n"]) == (59, 1, 60)
    assert data["precision"] == 59 / 60


def test_rank_by_confidence_then_original_order(sweep: Sweep, tmp_path: Path) -> None:
    tie = detect.Detection("umbrella", OPEN.score, LOW.box)
    sweep.frames = [[DUPLICATE, OPEN, tie]]
    script = Script("yyn")
    assert _run(tmp_path, script) == 0
    assert [item.target for item in script.seen] == [OPEN, tie, DUPLICATE]
    assert [tuple(item.higher) for item in script.seen] == [(), (OPEN,), (OPEN, tie)]


def test_reservoir_covers_whole_sweep_before_review(sweep: Sweep, tmp_path: Path) -> None:
    sweep.frames = [[LOW] for _ in range(127)]

    class Frozen(Script):
        def umbrellas(self, items: Sequence[sc.UmbrellaTarget], deadline: float) -> list[str]:
            assert sweep.detected == list(range(127))
            assert sweep.fetched == [f"hidden-{i}" for i in range(127)]
            return super().umbrellas(items, deadline)

    def selected(seed: int) -> list[int]:
        sweep.fetched.clear()
        sweep.detected.clear()
        script = Frozen("u" * 60)
        assert _run(tmp_path, script, seed=seed) == 0
        return [int(item.frame[0, 0, 0]) for item in script.seen]

    picked = selected(0)
    [original] = tmp_path.iterdir()
    before = original.read_bytes()
    assert selected(0) == picked == sorted(set(picked))
    assert len(picked) == 60 and min(picked) < 60 and max(picked) > 100
    assert selected(2) != picked
    assert sweep.listings == 3
    assert original.read_bytes() == before
    assert len(list(tmp_path.glob("*.json"))) == 3


@pytest.mark.parametrize("count", [0, 1, 60])
def test_no_confirmed_answers(sweep: Sweep, tmp_path: Path, count: int) -> None:
    sweep.frames = [[PERSON], *([[LOW]] * count)]
    script = Script("u" * count)
    assert _run(tmp_path, script) == 0
    record = _receipt(tmp_path)
    assert record["candidates"] == record["shown"] == record["u"] == count
    assert record["frames_reviewed"] == count
    assert record["n"] == 0 and record["precision"] is None


@pytest.mark.parametrize(
    ("tp", "fp", "u", "passed"),
    [
        (24, 6, 2, True),
        (23, 7, 0, False),
        (29, 0, 9, None),
        (0, 0, 5, None),
        (79999, 20001, 0, False),
    ],
)
def test_exact_pooled_comparison(tp: int, fp: int, u: int, passed: bool | None) -> None:
    assert sc.umbrella_passes(tp + fp + u, tp, fp, u) is passed


@pytest.mark.parametrize(
    "counts",
    [
        (1, 1, 1, 0),
        (1, -1, 2, 0),
        (1, 0, 2, -1),
        (1, 2, -1, 0),
        (True, 1, 0, 0),
        (1, True, 0, 0),
        (1, 0, True, 0),
        (1, 0, 0, True),
        (1, 1.0, 0, 0),
    ],
)
def test_invalid_counts_are_not_evidence(counts: tuple[Any, ...]) -> None:
    with pytest.raises(ValueError):
        sc.umbrella_passes(*counts)


@pytest.mark.parametrize(
    "case",
    [
        "short",
        "missing",
        "misordered",
        "empty",
        "fatal",
        "wrong-sha",
        "wrong-nms",
        "wrong-conf",
        "aborted",
        "replaced-directory",
        "extra",
        "invalid",
        "partial",
        "changed-directory",
    ],
)
def test_incomplete_or_unverifiable_sweep_has_no_receipt(
    tmp_path: Path, sweep: Sweep, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    if case == "short":
        sweep.frames += [[]] * 5
        sweep.errors = ["http"]  # 8 out of 9 decoded
    elif case == "empty":
        sweep.frames = []
    elif case in ("missing", "misordered"):

        def bad_batch(cameras: Sequence[registry.Camera]) -> list[fetch.FrameResult]:
            results = sweep.fetch(cameras)
            return results[:-1] if case == "missing" else results[::-1]

        monkeypatch.setattr(fetch, "fetch_sweep", bad_batch)
    elif case == "fatal":

        def broken(frame: sc.Frame) -> None:
            raise detect.DetectorError("failure")

        monkeypatch.setattr(sweep, "detect", broken)
    elif case == "wrong-sha":
        sweep.sha = detect.MODEL_SHA256["yolox_s.onnx"]
    elif case == "wrong-nms":
        sweep.nms = 0.4
    elif case == "wrong-conf":
        sweep.conf = 0.7

    class Interrupted(Script):
        def umbrellas(self, items: Sequence[sc.UmbrellaTarget], deadline: float) -> list[str]:
            if case == "aborted":
                raise sc.ReviewAborted("stopped")
            if case == "replaced-directory":
                out.rename(tmp_path / "old")
                out.mkdir()
            if case == "changed-directory":
                (out / ".git").touch()
            return list({"extra": "ynuu", "partial": "yn", "invalid": "ynx"}.get(case, "ynu"))

    assert _run(out, Interrupted("")) != 0
    assert not list(tmp_path.rglob("*.json"))
    if case.startswith("wrong-"):
        assert sweep.listings == 0


@pytest.mark.parametrize(
    "extra",
    [
        "--view files",
        "--mode frames",
        "--attributes",
        "--record-boxes",
        "--allow-dark",
        "--min-height 46",
        "--record-camera-yield",
        "--bbox 30,-98,31,-97",
        "--judgements answers.json",
        "--judge " + next(iter(judge_hosted.DEEPINFRA)),
        "--judge-max-requests 1",
        "--dry-run",
        "--source austin",
        "--source calgary",
        "--model yolox_s.onnx",
        "--n 1",
        "--min-persons 3",
        "--min-persons 0",
        "--seed -1",
        "--timeout 1800.001",
        "--timeout 0",
        "--timeout nan",
    ],
)
def test_invalid_cli_never_starts(extra: str, sweep: Sweep, tmp_path: Path) -> None:
    _refused([*_args(tmp_path), *extra.split()])
    assert sweep.listings == 0 and not list(tmp_path.iterdir())


def _refused(argv: list[str]) -> None:
    try:
        result = sc.main(argv, clock=lambda: NOW, reviewer=Script("ynu"))
    except SystemExit as exc:
        assert exc.code == 2
    else:
        assert result != 0


def test_required_arguments_and_legacy_modes(tmp_path: Path, sweep: Sweep) -> None:
    argv = _args(tmp_path)
    for name in ("--seed", "--view", "--out-dir"):
        k = argv.index(name)
        _refused(argv[:k] + argv[k + 2 :])
    _refused(["--attributes", "--view", "window"])
    _refused(["--n", "2", "--view", "window", "--mode", "frames"])
    assert sweep.listings == 0
    assert sc.parse_args(argv).timeout == 1800
    assert sc.parse_args(["--n", "1", "--dry-run"]).min_persons == 3


def test_protected_destinations(
    tmp_path: Path, sweep: Sweep, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    out = repo / "subdir"
    out.mkdir(parents=True)
    (repo / ".git").touch()  # linked worktree
    monkeypatch.chdir(tmp_path)
    bare = tmp_path / "bare"
    (bare / "objects").mkdir(parents=True)
    (bare / "refs").mkdir()
    (bare / "HEAD").touch()
    for dest in (sc.REPO_ROOT, out, tmp_path / "absent", repo / ".git", bare / "refs"):
        _refused(_args(dest))
    _refused([*_args(tmp_path)[:-1], ""])
    assert not (tmp_path / "absent").exists()
    assert sweep.listings == 0


def test_ci_and_local_window_before_fetch(
    tmp_path: Path, sweep: Sweep, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in sc.CI_VARIABLES:
        monkeypatch.setenv(name, "1")
        assert _run(tmp_path, Script("ynu")) == 2
        monkeypatch.delenv(name)
    for moment in (NOW - datetime.timedelta(seconds=1), NOW.replace(hour=14, minute=0)):

        def clock(value: datetime.datetime = moment) -> datetime.datetime:
            return value

        assert sc.main(_args(tmp_path), clock=clock, reviewer=Script("ynu")) != 0
    monkeypatch.setattr(pilot_heights, "solar_elevation", lambda *_: -30.0)
    assert _run(tmp_path, Script("ynu")) != 0
    assert sweep.listings == 0 and not list(tmp_path.iterdir())


def test_guard_still_rejects_media_writers() -> None:
    name = "engine/wearreport/tools/spotcheck.py"
    source = (sc.REPO_ROOT / name).read_text("utf-8")
    assert not privacy_guard.scan_source(source, name)
    assert privacy_guard.scan_source(source + "\ncv2.imwrite(path, image)\n", name)


@pytest.mark.parametrize(
    ("keys", "result"),
    [
        (["q", "y", "n", "BackSpace", "y", "n", "u"], 0),
        (["y", "q", "q"], 1),
        (["y", "close"], 1),
        ([], 3),
    ],
)
def test_native_window_with_synthetic_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keys: list[str], result: int
) -> None:
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        root.destroy()
    except Exception as exc:
        if sys.platform == "win32" or os.environ.get("WEARREPORT_REQUIRE_TK"):
            pytest.fail(f"Tk required: {exc}")
        pytest.skip("requires a Tk display, exercised by the native Windows job")

    # Use real Tk widgets, images, callbacks and event loop without stealing the desktop.
    monkeypatch.setattr(tk.Tk, "lift", tk.Tk.withdraw)
    monkeypatch.setattr(tk.Tk, "focus_force", tk.Tk.withdraw)
    shown: list[str] = []

    def drive(window: Any) -> None:
        events = iter(keys)

        def press() -> None:
            children = window.winfo_children()
            text = " ".join(str(child.cget("text")) for child in children)
            shown.append(text.lower())
            [photo] = [str(c.cget("image")) for c in children if str(c.cget("image"))]
            assert not window.tk.call(photo, "cget", "-file")
            assert window.tk.call("image", "width", photo) > 100
            assert not list(tmp_path.iterdir())
            key = next(events, None)
            if key == "close":
                window.tk.call(window.protocol("WM_DELETE_WINDOW"))
            elif key:
                # Route a virtual event through the real key binding on a withdrawn window.
                binding = window.bind(f"<KeyPress-{key}>")
                assert binding
                window.bind("<<Answer>>", binding)
                window.event_generate("<<Answer>>")
                window.after(5, press)

        window.after(5, press)

    timeout = "1" if not keys else "5"
    reviewer = sc.WindowReviewer(driver=drive)
    assert _run(tmp_path, reviewer, "--confirm-stop", "--timeout", timeout) == result
    assert shown and "umbrella" in shown[0] and "duplicate" in shown[0]
    if result:
        assert not list(tmp_path.iterdir())
    else:
        record = _receipt(tmp_path)
        assert (record["tp"], record["fp"], record["u"]) == (1, 1, 1)
        assert any("2 of 3" in text for text in shown)


def test_late_answers_cannot_become_a_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A delayed callback may return before Tk or the signal backstop gets its turn.
    class Late(Script):
        def umbrellas(self, items: Sequence[sc.UmbrellaTarget], deadline: float) -> list[str]:
            monkeypatch.setattr(time, "monotonic", lambda: deadline)
            return list("ynu")

    assert _run(tmp_path, Late("")) == 3
    assert not list(tmp_path.iterdir())
