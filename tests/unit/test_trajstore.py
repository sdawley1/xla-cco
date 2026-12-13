#!/usr/bin/env python3

"""
Tests for xla_cco.io.trajstore (append-only writer, memmap reader).

Samuel J. Dawley
11/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import tempfile
from pathlib import Path
from typing import List

# ----- numerics -----
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

# ----- project -----
from xla_cco.io.trajstore import TrajectoryWriter, open_trajectory

# ============================================================
# TESTS
# ============================================================


@pytest.mark.high
@settings(deadline=None)
@given(
    st.sampled_from((1, 4)),
    st.sampled_from((1, 2, 3)),
    st.lists(st.integers(0, 4), min_size=0, max_size=4),
    st.data(),
)
def test_round_trip_chunks(
    n: int, d: int, sizes: List[int], data: st.DataObject
) -> None:
    chunks = [
        data.draw(hnp.arrays(np.float64, (k, n, d), elements=st.floats(0.0, 1.0)))
        for k in sizes
    ]
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "traj"
        w = TrajectoryWriter(prefix, n, d)
        for c in chunks:
            w.append(c)
        w.close({"energy": np.arange(3.0)}, {"chi": 0.1})
        frames, arrays, meta = open_trajectory(prefix)
        want = np.concatenate(chunks) if chunks else np.empty((0, n, d))
        np.testing.assert_array_equal(np.asarray(frames), want)
        np.testing.assert_array_equal(arrays["energy"], np.arange(3.0))
        assert meta["chi"] == 0.1 and meta["n_frames"] == sum(sizes)


@pytest.mark.medium
def test_reader_detects_truncation(tmp_path: Path) -> None:
    w = TrajectoryWriter(tmp_path / "t", 2, 2)
    w.append(np.zeros((3, 2, 2)))
    w.close({}, {})
    raw = tmp_path / "t.positions.f64"
    raw.write_bytes(raw.read_bytes()[:-8])
    with pytest.raises(ValueError, match="size"):
        open_trajectory(tmp_path / "t")


@pytest.mark.medium
def test_flush_puts_appended_frames_on_disk_before_close(tmp_path: Path) -> None:
    w = TrajectoryWriter(tmp_path / "t", 5, 2)
    first = np.random.default_rng(0).random((3, 5, 2))
    w.append(first)
    w.flush()
    raw = np.fromfile(tmp_path / "t.positions.f64", dtype="<f8")
    assert raw.size == 3 * 5 * 2, "all appended frames are on disk"
    np.testing.assert_array_equal(raw.reshape(3, 5, 2), first)
    w.append(first[:1])  # appending after a flush continues the same file
    w.close({}, {})
    frames, _, meta = open_trajectory(tmp_path / "t")
    assert meta["n_frames"] == 4
    np.testing.assert_array_equal(
        np.asarray(frames), np.concatenate([first, first[:1]])
    )


@pytest.mark.medium
def test_writer_rejects_bad_input(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        TrajectoryWriter(tmp_path / "missing" / "t", 2, 2)
    w = TrajectoryWriter(tmp_path / "t", 2, 2)
    with pytest.raises(TypeError):
        w.append(np.zeros((1, 2, 2), np.float32))
    with pytest.raises(ValueError):
        w.append(np.zeros((1, 3, 2)))
    with pytest.raises(ValueError):
        w.close({}, {"n_frames": 1})


@pytest.mark.medium
def test_reader_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        open_trajectory(tmp_path / "nope")


# ============================================================
# REOPENING (keep_frames), FLUSH AFTER CLOSE, D-126
# ============================================================


def _written(prefix: Path, frames: np.ndarray) -> None:
    """Write ``frames`` as a closed trajectory at ``prefix``."""
    w = TrajectoryWriter(prefix, frames.shape[1], frames.shape[2])
    w.append(frames)
    w.close({}, {})


@pytest.mark.high
@pytest.mark.parametrize("keep", [5, 3, 0])
def test_keep_frames_continues_after_frame_k(tmp_path: Path, keep: int) -> None:
    rng = np.random.default_rng(1)
    old, new = rng.random((5, 4, 2)), rng.random((2, 4, 2))
    _written(tmp_path / "t", old)
    w = TrajectoryWriter(tmp_path / "t", 4, 2, keep_frames=keep)
    assert w.n_frames == keep
    # cut to exactly k frames at once, nothing rewritten
    assert (tmp_path / "t.positions.f64").stat().st_size == keep * 4 * 2 * 8
    w.append(new)
    w.close({"e": np.arange(2.0)}, {"leg": 2})
    frames, arrays, meta = open_trajectory(tmp_path / "t")
    np.testing.assert_array_equal(np.asarray(frames), np.concatenate([old[:keep], new]))
    assert meta["n_frames"] == keep + 2 and meta["leg"] == 2
    np.testing.assert_array_equal(arrays["e"], np.arange(2.0))


@pytest.mark.high
def test_keep_frames_cuts_a_partial_trailing_frame(tmp_path: Path) -> None:
    old = np.random.default_rng(2).random((3, 4, 2))
    _written(tmp_path / "t", old)
    raw = tmp_path / "t.positions.f64"
    raw.write_bytes(raw.read_bytes() + b"\x01" * 20)  # half a frame from a kill
    w = TrajectoryWriter(tmp_path / "t", 4, 2, keep_frames=3)
    w.close({}, {})
    frames, _, meta = open_trajectory(tmp_path / "t")
    assert meta["n_frames"] == 3
    np.testing.assert_array_equal(np.asarray(frames), old)


@pytest.mark.medium
def test_keep_frames_rejects_missing_or_short_files(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing"):
        TrajectoryWriter(tmp_path / "none", 4, 2, keep_frames=0)
    _written(tmp_path / "t", np.zeros((3, 4, 2)))
    with pytest.raises(ValueError, match="fewer"):
        TrajectoryWriter(tmp_path / "t", 4, 2, keep_frames=4)
    with pytest.raises(ValueError, match="keep_frames"):
        TrajectoryWriter(tmp_path / "t", 4, 2, keep_frames=-1)
    # a refused reopening leaves the file as it was
    assert (tmp_path / "t.positions.f64").stat().st_size == 3 * 4 * 2 * 8


@pytest.mark.high
@settings(deadline=None, max_examples=40)
@given(
    st.integers(1, 3),
    st.integers(1, 3),
    st.integers(0, 4),
    st.integers(0, 4),
    st.integers(0, 3),
    st.data(),
)
def test_keep_frames_equals_one_session(
    n: int, d: int, total: int, cut: int, extra: int, data: st.DataObject
) -> None:
    keep = min(cut, total)
    elements = st.floats(0.0, 1.0)
    first = data.draw(hnp.arrays(np.float64, (total, n, d), elements=elements))
    more = data.draw(hnp.arrays(np.float64, (extra, n, d), elements=elements))
    with tempfile.TemporaryDirectory() as tmp:
        _written(Path(tmp) / "a", first)
        w = TrajectoryWriter(Path(tmp) / "a", n, d, keep_frames=keep)
        w.append(more)
        w.close({"x": np.ones(2)}, {"k": 1})
        _written(Path(tmp) / "b", np.concatenate([first[:keep], more]))
        got, got_arrays, got_meta = open_trajectory(Path(tmp) / "a")
        want, _, want_meta = open_trajectory(Path(tmp) / "b")
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
        assert got_meta["n_frames"] == want_meta["n_frames"] == keep + extra
        assert got_meta["frame_shape"] == want_meta["frame_shape"]
        np.testing.assert_array_equal(got_arrays["x"], np.ones(2))


@pytest.mark.medium
def test_flush_after_close_raises(tmp_path: Path) -> None:
    w = TrajectoryWriter(tmp_path / "t", 2, 2)
    w.close({}, {})
    with pytest.raises(ValueError):
        w.flush()


@pytest.mark.high
def test_regression_D126_close_releases_the_frame_file_when_it_raises(
    tmp_path: Path,
) -> None:
    """D-126: a rejected ``close`` used to keep the frame file open (leak)."""
    w = TrajectoryWriter(tmp_path / "t", 2, 2)
    w.append(np.ones((3, 2, 2)))
    with pytest.raises(ValueError):
        w.close({}, {"n_frames": 1})
    # released: closing the handle wrote the buffered frames to the file
    assert (tmp_path / "t.positions.f64").stat().st_size == 3 * 2 * 2 * 8
    w.close({"e": np.zeros(1)}, {"ok": True})  # a second, valid close still works
    frames, arrays, meta = open_trajectory(tmp_path / "t")
    assert meta["n_frames"] == 3 and meta["ok"] is True
    np.testing.assert_array_equal(np.asarray(frames), np.ones((3, 2, 2)))
