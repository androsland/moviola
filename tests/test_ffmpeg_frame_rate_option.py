"""Frame extraction works whichever frame-rate option this ffmpeg accepts.

`-vsync` is gone in ffmpeg 9 and `-fps_mode` does not exist before 5.1, and the
machine running this suite has only one ffmpeg, so the rejection is simulated.

NON-GOAL: this does not establish that the real ffmpeg at either end still words
its rejection this way. The clip-based tests in `test_frames.py` cover whichever
version is installed.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

import frames

EXTRACTORS = [frames.extract_scene_candidates, frames.extract_keyframes]


def _fake_ffmpeg(
    monkeypatch, rejects: str | None, error: str = "", retry_error: str = ""
) -> list[list[str]]:
    """Stand in for an ffmpeg that does not know the option `rejects`."""
    calls: list[list[str]] = []

    def run(cmd, **_kwargs):
        calls.append(cmd)
        if error:
            return subprocess.CompletedProcess(cmd, 1, "", error)
        if rejects in cmd:
            message = (
                f"Unrecognized option '{rejects[1:]}'.\n"
                "Error splitting the argument list: Option not found\n"
            )
            return subprocess.CompletedProcess(cmd, 1, "", message)
        if retry_error:
            return subprocess.CompletedProcess(cmd, 1, "", retry_error)
        for n in range(1, 6):
            Path(cmd[-1] % n).write_bytes(b"jpg")
        shown = "".join(f"n:{n} pts_time:{n}.0\n" for n in range(5))
        return subprocess.CompletedProcess(cmd, 0, "", shown)

    monkeypatch.setattr(frames.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(frames.subprocess, "run", run)
    # Dedup shells out to ffmpeg too, without the option under test.
    monkeypatch.setattr(frames, "dedupe_perceptual", lambda found: (found, 0))
    return calls


@pytest.mark.parametrize("extract", EXTRACTORS)
@pytest.mark.parametrize(
    ("rejects", "accepted", "attempts"),
    [("-vsync", "-fps_mode", 1), ("-fps_mode", "-vsync", 2)],
    ids=["ffmpeg-9", "ffmpeg-4"],
)
def test_frames_are_extracted(
    monkeypatch, tmp_path: Path, extract, rejects, accepted, attempts
) -> None:
    calls = _fake_ffmpeg(monkeypatch, rejects)
    out, _ = extract("v.mp4", tmp_path / "f", max_frames=None)

    assert len(out) == 5
    assert len(calls) == attempts
    used = calls[-1]
    assert used[used.index(accepted) + 1] == "vfr"
    assert rejects not in used


@pytest.mark.parametrize("extract", EXTRACTORS)
@pytest.mark.parametrize(
    "error",
    [
        "v.mp4: Invalid data found\n",
        "  Metadata:\n    title   : Unrecognized option 'fps_mode'\nInvalid data found\n",
    ],
    ids=["plain", "rejection-text-in-metadata"],
)
def test_an_unrelated_failure_is_not_retried(
    monkeypatch, tmp_path: Path, extract, error
) -> None:
    calls = _fake_ffmpeg(monkeypatch, None, error=error)
    with pytest.raises(SystemExit, match="Invalid data found"):
        extract("v.mp4", tmp_path / "f", max_frames=None)
    assert len(calls) == 1


@pytest.mark.parametrize("extract", EXTRACTORS)
def test_a_failed_retry_reports_its_own_error(monkeypatch, tmp_path: Path, extract) -> None:
    calls = _fake_ffmpeg(monkeypatch, "-fps_mode", retry_error="v.mp4: Invalid data found\n")
    with pytest.raises(SystemExit, match="Invalid data found") as stopped:
        extract("v.mp4", tmp_path / "f", max_frames=None)
    assert len(calls) == 2
    assert "fps_mode" not in str(stopped.value)
