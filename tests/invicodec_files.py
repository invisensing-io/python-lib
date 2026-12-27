"""Recordings compressed with inviCodec, written by h5py through the plugin
that invisensing registers, stored as the Audace FileWriter stores them:
chunks of a whole number of lines by a part of the line, the filter alone in
the pipeline.

Not a test module: ``test_invicodec.py`` imports it. Run as a script, it
writes the fixtures of ``assets/invicodec`` again::

    python tests/invicodec_files.py

They are there to stay readable: files recorded today must open with every
later version. Do not write them again because a test fails. The two
``recorder_*.h5`` were written by the recorder's own library (Audace-Lib
f8a3259, ``open_stream_writer_with``) from the same samples, 300 lines of 40
positions; this script leaves them alone.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

import invisensing  # noqa: F401  (registers the filter)

FILTER = 48213
#: The options a writer gives: version of the options, codec.
RAW = (1, 1)
PHASE = (1, 2)

ASSETS = Path(__file__).parent / "assets" / "invicodec"


def raw_samples(lines: int, positions: int) -> np.ndarray:
    """Fringes that move along the fibre, with noise, int16."""
    rng = np.random.default_rng(11)
    t, d = np.arange(lines)[:, None], np.arange(positions)[None, :]
    fringe = 3000 * np.cos(0.9 * d + 2 * np.sin(2 * np.pi * t / 160 + d / 50))
    return (fringe + rng.normal(0, 40, fringe.shape)).astype("<i2")


def phase_samples(lines: int, positions: int) -> np.ndarray:
    """An unwrapped phase in radians, float32, with samples that are not
    finite, a negative zero and a column far from zero."""
    rng = np.random.default_rng(12)
    t, d = np.arange(lines)[:, None], np.arange(positions)[None, :]
    phase = np.cumsum(rng.normal(0, 0.02, (lines, positions)), axis=0)
    phase = (phase + 5 * np.sin(2 * np.pi * t / 300 + d / 90)).astype("<f4")
    phase[:, positions // 2] += 40_000
    phase[lines // 3, 1:4] = (np.nan, np.inf, -0.0)
    return phase


def rounded(phase: np.ndarray) -> np.ndarray:
    """What inviCodec Phase stores: the nearest multiple of 2⁻¹³ rad, ties to
    even. From 1024 rad on, every float32 is one already."""
    exact = ~(np.abs(phase) < 1024)  # NaN too
    near = np.rint(np.where(exact, 0, phase) * np.float32(8192)) / np.float32(8192)
    # A sample that rounds to zero keeps its sign.
    return np.where(exact, phase, np.copysign(near, phase)).astype("<f4")


def write(path: Path, samples: np.ndarray, chunks, options=None, *, attrs=None) -> Path:
    """An Audace HDF5 of these samples: inviCodec Phase for float32, inviCodec
    Raw for int16. ``options=False``: not compressed."""
    phase = samples.dtype.kind == "f"
    how = {}
    if options is not False:
        how = dict(compression=FILTER, compression_opts=options or (PHASE if phase else RAW))
    header = {
        "line_size": samples.shape[1],
        "trig_frequency": 2_000,
        "sample_size": samples.dtype.itemsize,
        "sample_rate": 250_000_000,
        # DEMODULATED | FLOAT | PHASE, or the ADC's samples.
        "flags": int(invisensing.FLAG_DEMODULATED | invisensing.FLAG_FLOAT | invisensing.FLAG_PHASE)
        if phase else 0,
    }
    with h5py.File(str(path), "w") as f:
        f.create_dataset("acoustic_data", data=samples, chunks=chunks, **how)
        for name, value in header.items():
            f.attrs[name] = np.uint32(value)
        for name, value in (attrs or {}).items():
            f.attrs[name] = value
    return path


def digest(samples: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(samples).tobytes()).hexdigest()


def write_fixtures() -> None:
    ASSETS.mkdir(exist_ok=True)
    table = ASSETS / "expected.json"
    expected = json.loads(table.read_text()) if table.exists() else {}
    # Two bands of 64 lines and one of 22; the last chunk of a line is partial.
    for name, samples, stored in [
        ("raw", raw_samples(150, 120), lambda x: x),
        ("phase", phase_samples(150, 120), rounded),
    ]:
        write(ASSETS / f"{name}.h5", samples, (64, 50))
        expected[f"{name}.h5"] = {
            "compression": f"INVICODEC_{name.upper()}",
            "shape": list(samples.shape),
            "sha256": digest(stored(samples)),
        }
    table.write_text(json.dumps(expected, indent=2) + "\n")


if __name__ == "__main__":
    write_fixtures()
