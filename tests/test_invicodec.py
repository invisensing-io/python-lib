"""
HDF5 recordings compressed with inviCodec Raw (int16, lossless) and inviCodec
Phase (float32 radians, rounded to a multiple of 2⁻¹³): they open like any
other file, with ``invisensing.File`` or with h5py alone, nothing to configure.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

import invicodec_files as ic
import invisensing
from invisensing import File, Mode, _formats, _invicodec


def _bits(samples: np.ndarray) -> np.ndarray:
    return samples.view(np.uint32) if samples.dtype.kind == "f" else samples


def _same(got: np.ndarray, want: np.ndarray) -> bool:
    return got.dtype == want.dtype and np.array_equal(_bits(got), _bits(want))


# ── What is read back ─────────────────────────────────────────────────────


@pytest.mark.parametrize("chunks", [(64, 300), (64, 128), (300, 100), (1, 300)])
def test_raw_is_lossless(tmp_path, chunks):
    samples = ic.raw_samples(300, 300)
    with File(ic.write(tmp_path / "raw.h5", samples, chunks)) as f:
        assert f.mode is Mode.RAW
        assert f.compression == "INVICODEC_RAW"
        assert f.quantization_step_rad is None and f.quantization_max_error_rad is None
        assert _same(f.read_all(), samples)


@pytest.mark.parametrize("chunks", [(64, 300), (64, 128), (300, 100), (1, 300)])
def test_phase_is_the_rounded_phase_bit_for_bit(tmp_path, chunks):
    samples = ic.phase_samples(300, 300)
    with File(ic.write(tmp_path / "phase.h5", samples, chunks)) as f:
        assert f.mode is Mode.PHASE
        assert f.compression == "INVICODEC_PHASE"
        # The codec rounds, whether or not the file says so.
        assert (f.quantization_step_rad, f.quantization_max_error_rad) == (2.0**-13, 2.0**-14)
        got = f.get_phase(n=300)
    assert _same(got, ic.rounded(samples))
    finite = np.isfinite(samples) & (np.abs(samples) < 1000)
    assert np.abs(got[finite].astype(float) - samples[finite]).max() <= 2.0**-14


@pytest.mark.parametrize("name", ["raw.h5", "phase.h5", "recorder_raw.h5", "recorder_phase.h5"])
def test_the_files_of_the_first_release_still_open(name):
    expected = json.loads((ic.ASSETS / "expected.json").read_text())[name]
    with File(ic.ASSETS / name) as f:
        assert f.compression == expected["compression"]
        assert list(f.shape) == expected["shape"]
        assert ic.digest(f.read_all()) == expected["sha256"]
        f.rewind()
        assert ic.digest(np.stack(list(f))) == expected["sha256"]


def test_a_recorded_file_holds_the_samples_and_its_metadata():
    with File(ic.ASSETS / "recorder_raw.h5") as f:
        assert (f.mode, f.format_version, f.card) == (Mode.RAW, 1, "p21")
        assert _same(f.read_all(), ic.raw_samples(300, 40))
    with File(ic.ASSETS / "recorder_phase.h5") as f:
        assert (f.mode, f.content_type_name) == (Mode.PHASE, "dui_coherent_phase")
        assert _same(f.read_all(), ic.rounded(ic.phase_samples(300, 40)))


# ── The name of the compression ───────────────────────────────────────────


def test_the_name_comes_from_the_filter_not_from_the_attribute(tmp_path):
    raw, phase = ic.raw_samples(8, 40), ic.phase_samples(8, 40)
    # INVICODEC_PHASE codes a raw channel as INVICODEC_RAW does, and writes
    # the streams it does not cover uncompressed.
    said = {"compression": "INVICODEC_PHASE"}
    for name, samples, options, compression in [
        ("raw", raw, None, "INVICODEC_RAW"),
        ("phase", phase, None, "INVICODEC_PHASE"),
        ("other", raw, False, "NONE"),
    ]:
        chunks = None if options is False else (8, 40)
        with File(ic.write(tmp_path / f"{name}.h5", samples, chunks, options, attrs=said)) as f:
            assert f.compression == compression


def test_a_codec_newer_than_this_package_keeps_its_name():
    options = {str(ic.FILTER): (1, 9, 2, 0, 64, 64)}
    assert _invicodec.name_of(options, "INVICODEC_NEXT") == "INVICODEC_NEXT"
    assert _invicodec.name_of(options, None) == "INVICODEC"
    assert _invicodec.name_of({"gzip": 4}, "INVICODEC_RAW") is None


# ── Line by line ──────────────────────────────────────────────────────────


@pytest.fixture(params=["raw", "phase"])
def bands(request, tmp_path):
    """A file of 6 bands of 32 lines and one of 8, and its samples."""
    if request.param == "raw":
        samples = stored = ic.raw_samples(200, 90)
    else:
        samples = ic.phase_samples(200, 90)
        stored = ic.rounded(samples)
    return ic.write(tmp_path / "bands.h5", samples, (32, 40)), stored


@pytest.mark.parametrize("n", [1, 7, 32, 33, 64, 100, 199, 200, 1000])
def test_blocks_of_any_size_are_the_file(bands, n):
    path, want = bands
    with File(path) as f:
        blocks = []
        while f.lines_left:
            blocks.append(f.read_lines(n))
        assert [len(b) for b in blocks[:-1]] == [n] * (len(blocks) - 1)
        assert _same(np.concatenate(blocks), want)


def test_seeks_and_rewinds_in_any_order(bands):
    path, want = bands
    rng = np.random.default_rng(3)
    with File(path) as f:
        for start, n in zip(rng.integers(0, 200, 300), rng.integers(1, 90, 300)):
            f.seek_lines(int(start))
            assert _same(f.read_lines(int(n)), want[start : start + n])
        f.rewind()
        assert _same(f.read_lines(3), want[:3])


def test_a_line_belongs_to_the_caller(bands):
    path, want = bands
    with File(path) as f:
        first = f.read_lines(1)
        first[:] = 0
        f.rewind()
        again = f.read_lines(2)
        assert _same(again, want[:2])
    assert _same(again, want[:2])  # after the close as well


def test_each_band_is_decoded_once(tmp_path, monkeypatch):
    path = ic.write(tmp_path / "raw.h5", ic.raw_samples(200, 90), (32, 40))
    read = []
    dataset = h5py.Dataset
    get, direct = dataset.__getitem__, dataset.read_direct

    def getitem(self, rows, *a, **k):
        read.append((rows.start, rows.stop))
        return get(self, rows, *a, **k)

    def read_direct(self, out, source_sel, dest_sel):
        read.append((source_sel.start, source_sel.stop))
        return direct(self, out, source_sel, dest_sel)

    monkeypatch.setattr(dataset, "__getitem__", getitem)
    monkeypatch.setattr(dataset, "read_direct", read_direct)
    whole = [(i, min(i + 32, 200)) for i in range(0, 200, 32)]
    with File(path) as f:
        for _ in f:
            pass
        assert read == whole
        read.clear()
        f.rewind()
        while f.lines_left:
            f.read_lines(50)
        lines = [line for a, b in read for line in range(a, b)]
        assert lines == list(range(200))
        read.clear()
        f.rewind()
        f.read_all()
        assert read == [(0, 200)]


def test_a_band_too_large_to_keep_is_read_from_the_file(bands, monkeypatch):
    path, want = bands
    monkeypatch.setattr(_formats, "_BAND_LIMIT_BYTES", 32 * 90 * want.itemsize - 1)
    with File(path) as f:
        assert f._backend._band_lines == 0
        assert _same(np.stack(list(f)), want)


def test_only_one_band_is_kept_and_none_after_the_close(bands):
    path, want = bands
    with File(path) as f:
        f.seek_lines(40)
        f.read_lines(1)
        backend = f._backend
        assert backend._band.shape == (32, 90)
        f.seek_lines(199)
        f.read_lines(1)
        assert backend._band.shape == (8, 90)
    assert backend._band is None


def test_reading_line_by_line_costs_about_one_decode(tmp_path):
    """Without the band, 256 lines a chunk mean 256 decodes: the iterator was
    up to 90 times slower than on a zstd file."""
    path = ic.write(tmp_path / "raw.h5", ic.raw_samples(1024, 8000), (256, 2000))

    def seconds(read):
        best = float("inf")
        for _ in range(3):
            with File(path) as f:
                start = time.perf_counter()
                read(f)
                best = min(best, time.perf_counter() - start)
        return best

    whole = seconds(lambda f: f.read_all())
    lines = seconds(lambda f: sum(1 for _ in f))
    print(f"\n  read_all {1e3 * whole:.1f} ms, line by line {1e3 * lines:.1f} ms")
    assert lines < 8 * whole + 0.05


# ── A damaged file ────────────────────────────────────────────────────────


def test_a_damaged_chunk_is_an_error(tmp_path):
    path = ic.write(tmp_path / "raw.h5", ic.raw_samples(96, 64), (32, 64))
    with h5py.File(str(path), "r+") as f:
        dataset = f["acoustic_data"]
        mask, chunk = dataset.id.read_direct_chunk((32, 0))
        damaged = bytearray(chunk)
        damaged[len(damaged) // 2] ^= 1
        dataset.id.write_direct_chunk((32, 0), bytes(damaged), mask)
    with File(path) as f:
        assert _same(f.read_lines(32), ic.raw_samples(96, 64)[:32])
        with pytest.raises(OSError, match="raw.h5: lines 32 to 32 cannot be decoded"):
            f.read_lines(1)
        with pytest.raises(OSError, match="lines 32 to 95 cannot be decoded"):
            f.read_all()
        # The error does not poison the rest of the file.
        f.seek_lines(64)
        assert _same(f.read_lines(32), ic.raw_samples(96, 64)[64:])


# ── The filter: h5py alone, another process, a missing library ────────────


def test_the_library_is_in_the_package():
    assert invisensing.HDF5_PLUGIN_PATH == str(_invicodec._FOLDER)
    assert len(_invicodec._libraries()) == len(_invicodec.FILTER_IDS)
    assert _invicodec._problem is None
    assert (_invicodec._FOLDER / "README.txt").read_text().startswith("HDF5 plugin of inviCodec")


_BARE = """
import sys
{imports}
import h5py, numpy
with h5py.File(sys.argv[1], "r") as f:
    print(int(f["acoustic_data"][...].astype("i8").sum()))
"""


def _bare_h5py(path, imports, **environment):
    env = {k: v for k, v in os.environ.items() if k != "HDF5_PLUGIN_PATH"}
    return subprocess.run(
        [sys.executable, "-c", _BARE.format(imports=imports), str(path)],
        env={**env, **environment}, capture_output=True, text=True,
    )


@pytest.mark.parametrize("imports, with_path", [
    ("import invisensing", False),
    ("import h5py; import invisensing", False),
    ("", True),
])
def test_h5py_alone_reads_it(tmp_path, imports, with_path):
    samples = ic.raw_samples(100, 80)
    path = ic.write(tmp_path / "raw.h5", samples, (32, 40))
    environment = {"HDF5_PLUGIN_PATH": invisensing.HDF5_PLUGIN_PATH} if with_path else {}
    done = _bare_h5py(path, imports, **environment)
    assert done.returncode == 0, done.stderr
    assert int(done.stdout) == int(samples.astype("i8").sum())


def test_h5py_alone_without_the_filter_does_not_read_it(tmp_path):
    path = ic.write(tmp_path / "raw.h5", ic.raw_samples(100, 80), (32, 40))
    done = _bare_h5py(path, "")
    assert done.returncode != 0
    assert "OSError" in done.stderr


@pytest.fixture
def unregistered(monkeypatch, tmp_path):
    """The package as if its library were another folder's."""
    folder = tmp_path / "hdf5_plugin"
    folder.mkdir()
    h5py.h5z.unregister_filter(ic.FILTER)
    monkeypatch.setattr(_invicodec, "_FOLDER", folder)
    yield folder
    monkeypatch.undo()
    _invicodec.register()
    assert _invicodec._problem is None


def test_a_missing_library_is_said_when_such_a_file_is_opened(tmp_path, unregistered):
    _invicodec.register()  # what the import does: no error
    with pytest.raises(ImportError) as error:
        File(ic.ASSETS / "raw.h5")
    text = str(error.value)
    assert "INVICODEC_RAW" in text and "built from source without it" in text
    assert "--only-binary invisensing" in text and "HDF5_PLUGIN_PATH" in text
    # Any other file still opens.
    path = ic.write(tmp_path / "plain.h5", ic.raw_samples(4, 8), None, False)
    with File(path) as f:
        assert f.compression == "NONE" and f.read_all().shape == (4, 8)


def test_a_library_the_system_refuses_is_said_when_such_a_file_is_opened(unregistered):
    (unregistered / "libinvicodecs_hdf5.so").write_bytes(b"not a library")
    _invicodec.register()
    with pytest.raises(ImportError, match="the library could not be loaded"):
        File(ic.ASSETS / "phase.h5")


def test_without_h5py_the_package_still_imports(monkeypatch):
    monkeypatch.setitem(sys.modules, "h5py", None)
    problem = _invicodec._problem
    try:
        _invicodec.register()
        assert "h5py could not be imported" in _invicodec._problem
    finally:
        _invicodec._problem = problem
