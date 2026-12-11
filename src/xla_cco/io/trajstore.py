#!/usr/bin/env python3

"""
Append-only on-disk trajectory store with memory-mapped reads.

A trajectory with prefix P is three files:

- ``P.positions.f64``: raw little-endian float64 frames, shape (F, N, d),
  appended chunk by chunk (wrapped fractional coordinates);
- ``P.npz``: per-iteration arrays (written on close);
- ``P.json``: metadata including the frame shape (written on close).

``open_trajectory`` returns the frames as a read-only ``np.memmap`` so
analyses never load a whole trajectory into memory.

Samuel J. Dawley
11/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import json
import os
from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional, Tuple

# ----- numerics -----
import numpy as np

# ============================================================
# CONSTANTS
# ============================================================

FRAME_DTYPE = np.dtype("<f8")

# ============================================================
# WRITER
# ============================================================


class TrajectoryWriter:
    """Append frames for one trajectory, then finalize with ``close``."""

    def __init__(
        self,
        prefix: Path,
        n_particles: int,
        dim: int,
        *,
        keep_frames: Optional[int] = None,
    ) -> None:
        """Open the frame file at ``prefix``.

        ``keep_frames=None`` creates (truncates) it. An integer k >= 0 reopens
        an existing frame file without rewriting it: the file is cut to exactly
        k frames (dropping later frames and a partial trailing frame) and
        appends continue after frame k, so ``append`` and ``close`` behave as
        if those k frames had been appended by this writer (``n_frames`` = k).
        Raises ValueError if k < 0, the file is missing or it holds fewer than
        k whole frames (the file is then left unchanged).
        """
        if n_particles < 1 or dim < 1:
            raise ValueError("n_particles and dim must be >= 1")
        if not prefix.parent.is_dir():
            raise FileNotFoundError(f"directory {prefix.parent} does not exist")
        self.prefix = prefix
        self.frame_shape: Tuple[int, int] = (n_particles, dim)
        self.n_frames = 0
        path = Path(f"{prefix}.positions.f64")
        self._fh: BinaryIO
        if keep_frames is None:
            self._fh = open(path, "wb")  # noqa: SIM115
            return
        if keep_frames < 0:
            raise ValueError(f"keep_frames must be >= 0, got {keep_frames}")
        if not path.is_file():
            raise ValueError(f"keep_frames={keep_frames}: {path} is missing")
        size = keep_frames * n_particles * dim * FRAME_DTYPE.itemsize
        if path.stat().st_size < size:
            raise ValueError(f"{path} holds fewer than keep_frames={keep_frames}")
        self._fh = open(path, "r+b")  # noqa: SIM115
        self._fh.truncate(size)
        self._fh.seek(size)
        self.n_frames = keep_frames

    def append(self, frames: np.ndarray) -> None:
        """Append (k, N, d) float64 frames (k may be 0)."""
        if frames.dtype != np.float64:
            raise TypeError(f"frames must be float64, got {frames.dtype}")
        if frames.ndim != 3 or frames.shape[1:] != self.frame_shape:
            raise ValueError(f"frames shape {frames.shape} != (k, *{self.frame_shape})")
        self._fh.write(np.ascontiguousarray(frames, dtype=FRAME_DTYPE).tobytes())
        self.n_frames += int(frames.shape[0])

    def flush(self) -> None:
        """Flush the appended frames to the frame file and ``os.fsync`` it.

        Afterwards ``P.positions.f64`` holds every frame appended so far on
        disk, before ``close`` (e.g. for a restart after the process is
        killed); appending may continue. Must not be called after ``close``
        (the frame file is closed: raises ValueError).
        """
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self, arrays: Dict[str, np.ndarray], meta: Dict[str, Any]) -> None:
        """Close the frame file, then write per-iteration arrays and metadata.

        The frame file is closed first, also when ``meta`` is rejected
        (ValueError), so no handle leaks (D-126); a later ``close`` with valid
        arguments still writes the arrays and metadata.
        """
        self._fh.close()  # closing twice is a no-op
        if "frame_shape" in meta or "n_frames" in meta:
            raise ValueError("meta must not set frame_shape or n_frames")
        with open(f"{self.prefix}.npz", "wb") as fh:
            np.savez(fh, **arrays)  # type: ignore[arg-type]
        full = dict(meta, frame_shape=list(self.frame_shape), n_frames=self.n_frames)
        Path(f"{self.prefix}.json").write_text(json.dumps(full, indent=1))


# ============================================================
# READER
# ============================================================


def open_trajectory(
    prefix: Path,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, Any]]:
    """Return (frames memmap (F, N, d), per-iteration arrays, metadata).

    Raises
    ------
    FileNotFoundError
        If any of the three files is missing.
    ValueError
        If the frame file size disagrees with the metadata.
    """
    paths = [Path(f"{prefix}{ext}") for ext in (".positions.f64", ".npz", ".json")]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing trajectory files: {missing}")
    meta: Dict[str, Any] = json.loads(paths[2].read_text())
    n, d = meta["frame_shape"]
    count = int(meta["n_frames"])
    if paths[0].stat().st_size != count * n * d * FRAME_DTYPE.itemsize:
        raise ValueError(f"{paths[0]} size does not match {count} frames of {(n, d)}")
    if count == 0:  # np.memmap cannot map an empty file
        frames = np.empty((0, n, d), dtype=FRAME_DTYPE)
    else:
        frames = np.memmap(paths[0], dtype=FRAME_DTYPE, mode="r", shape=(count, n, d))
    with np.load(paths[1]) as npz:
        arrays = {k: npz[k] for k in npz.files}
    return frames, arrays, meta
