# API reference

Generated directly from the docstrings of the `invisensing` package
(version always matches the wheel you're reading these docs from).

The stable public symbols (those listed in `invisensing.__all__`) are
documented below. Anything not listed there is internal and may
change without notice.

---

## File

The unified reader. Auto-detects the on-disk format from the path
suffix and exposes the channels each file actually contains.

::: invisensing.File

---

## Mode

What a file holds, from its content type (from its header flags on a
file written before the content type existed, and on the few older files
whose content type does not describe them, see `Mode.from_header`). Use
this enum to dispatch on what the file contains (`if` / `elif`: Python 3.9
has no `match`):

```python
from invisensing import File, Mode

with File("acquisition.h5") as f:
    mode = f.mode
    if mode is Mode.RAW: ...
    elif mode is Mode.PHASE: ...
    elif mode is Mode.AMPLITUDE: ...
    elif mode is Mode.ARCTAN: ...
    elif mode in (Mode.I, Mode.Q): ...
    elif mode is Mode.IQ: ...                  # pairs, files written before data format v1
    elif mode is Mode.ARCTAN_MAGNITUDE: ...
    elif mode is Mode.PHASE_AMPLITUDE: ...
    elif mode in (Mode.CUSTOM, Mode.VARIANCE, Mode.LOG_VARIANCE): ...
```

::: invisensing.Mode

---

## Header

Parsed 128-byte Audace `DataHeader`. The format-specific backends
(HDF5 / TDMS / SEG-Y) reconstruct one of these from their native
metadata so the channel extractors take a uniform path regardless of
the source file.

You rarely need to instantiate one directly — `File.header` returns
it for you. The constructor is exposed for advanced users (e.g.
synthesising files in tests).

::: invisensing.Header

---

## HostClockSync and StartTimeGuard

The node's clock and the console's time guard when the run's START was sent
(Audace-Lib `docs/DATA_FORMAT.md` §8.7), as `File.host_clock_synchronized`
and `File.start_time_guard` return them. Both are `str` enums: a member
compares equal to the tag the file stores.

```python
from invisensing import File, StartTimeGuard

with File("recording.h5") as f:
    if f.start_time_guard is not None and f.start_time_guard.forced:
        print("started past a lifted time guard: the times come from an unproven clock")
```

::: invisensing.HostClockSync

::: invisensing.StartTimeGuard

---

## DatReader

Low-level streaming reader for `.dat` files. The `File` class wraps
this for the common path; use it directly if you need access to the
raw cursor (rare).

::: invisensing.DatReader

---

## Functions

### `parse_header`

::: invisensing.parse_header

### `export_dat`

::: invisensing.export_dat

### `light_speed_of_group_index`

::: invisensing.light_speed_of_group_index

### `group_index_of_light_speed`

::: invisensing.group_index_of_light_speed

---

## content

The `content_type` registry of the Audace data format v1 and its helpers.

::: invisensing.content

---

## Header-flag constants

The raw flag bits used by the Audace wire-format header. You typically
don't need these — `File.is_*` properties and `File.mode` cover the
common cases, from the content type. They're exposed for callers who need
to inspect or build a `Header` by hand. A file of data format v1 writes
every flag but `AC` and `HIZ` as 0 (the content type says the rest);
the others describe the files written before it.

| Constant | Hex | Meaning |
|---|---|---|
| `FLAG_DEMODULATED` | `0x001` | Samples are the output of on-board DSP |
| `FLAG_FLOAT` | `0x002` | Samples are IEEE-754 floats |
| `FLAG_AC` | `0x004` | ADC was AC-coupled |
| `FLAG_HIZ` | `0x008` | ADC ran in high-impedance mode |
| `FLAG_SCHUBERT` | `0x010` | Deprecated: nothing is read from it (the content type is the reference) |
| `FLAG_RESERVED` | `0x020` | Reserved: never set by any producer |
| `FLAG_MOZART` | `0x040` | Software-Mozart pipeline marker (read on legacy files only; `content_type` `sw_mozart` otherwise) |
| `FLAG_PHASE` | `0x080` | Carries unwrapped DAS phase (rad) |
| `FLAG_INTERLEAVED` | `0x100` | Wire carries 2 samples per spatial position |
| `FLAG_UNSIGNED` | `0x200` | Odd lane of an INTERLEAVED pair is `u16`; on a single column, every sample is (read as `uint16`) |
| `HEADER_SIZE` | `128` | Size of the wire header in bytes |
| `FORMAT_VERSION` | `1` | The data format version this SDK reads in full (`File.format_version`) |

## Strain constant

`File(path, phase_unit="nanostrain")` reads a phase as strain, in nm/m:
`phase_rad / gauge_length_m * NANOSTRAIN_PER_RAD_METRE` (see the
[Guide](guide.md#phase-as-strain-in-nmm-since-160)).
`File(path, phase_unit="strain_rate")` reads it as strain rate, in nm/m/s:
`(phase[n] - phase[n-1]) * NANOSTRAIN_PER_RAD_METRE / gauge_length_m *
trig_frequency_real_hz`, NaN on line 0 and after a gap of the time axis
(see the [Guide](guide.md#phase-as-strain-rate-in-nmms-since-160)).

| Constant | Value | Meaning |
|---|---|---|
| `NANOSTRAIN_PER_RAD_METRE` | `110.37` | nm/m of strain per rad/m of phase over the gauge, from `ΔΦ = 2β(n + Cε)·ε·L` at λ = 1550.12 nm and n = 1.46 (the core's phase index: it does not follow the fibre group index below) |

The native core underneath (`invisensing._core`, not part of the stable
API): `nanostrain_factor(gauge_length_m)` (the float32 factor),
`phase_to_nanostrain(array, gauge_length_m, *, interleaved=False,
simd=None)` (in place on a C-contiguous float32 / float64 array; returns
the kernel used), `simd_level()` (the kernel in use: `"avx512"`, `"avx2"`
or `"scalar"`, capped by `INVISENSING_SIMD`) and `simd_levels()` (every
kernel this CPU runs); for the strain rate, `strain_rate_factor(
gauge_length_m, trig_frequency_hz)` (the float32 factor) and
`phase_to_strain_rate(array, previous, gauge_length_m, trig_frequency_hz,
*, interleaved=False, simd=None)` (in place on whole lines; `previous` holds
the line before the block on entry — NaN for none — and the block's last
line as stored on return).

## Fibre group index constants

Every metre of a file is labelled at the speed of light in the fibre it
was acquired at, `round(c / n)` of the fibre group index `n`
(`File.light_speed_in_fiber_m_s`, `File.fiber_group_index`;
`File(path, fiber_group_index=n)` relabels; see the
[Guide](guide.md#the-fibre-group-index-since-170)).

| Constant | Value | Meaning |
|---|---|---|
| `SPEED_OF_LIGHT_M_S` | `299792458` | Speed of light in vacuum, m/s (exact) |
| `DEFAULT_FIBER_GROUP_INDEX` | `1.4682` | The acquisition's default index: Corning SMF-28e+ at 1550 nm (204 190 477 m/s) |
| `LEGACY_FIBER_GROUP_INDEX` | `1.49896229` | `c / 2·10⁸`: the index of every recording made before the field |
| `LEGACY_LIGHT_SPEED_IN_FIBER_M_S` | `200000000` | The speed a file without one was acquired at, m/s |
| `FIBER_GROUP_INDEX_MIN` | `1.0` | Lowest accepted index (inclusive) |
| `FIBER_GROUP_INDEX_MAX` | `100.0` | Highest accepted index (inclusive) |

## Time-flag constants

Bits of the header's `time_flags` (bytes 100..104, `Header.time_flags`).

| Constant | Value | Meaning |
|---|---|---|
| `TIME_FLAG_MAP_V1` | `1` | Wire streams: the acquisition published a time map for the run |
| `TIME_FLAG_CORRECTED` | `2` | Files: the header's start time is the corrected time of the first line (`Header.time_corrected`) |

## HDF5 filter

`HDF5_PLUGIN_PATH` (`str`) is the folder of the HDF5 filter of inviCodec, for
the environment variable of the same name of the programs that read HDF5 files
without this package (MATLAB, HDFView, h5dump). `None` when the package was
built from source without the filter. In Python nothing has to be set:
`import invisensing` gives the filter to `h5py` (see the
[Guide](guide.md#invicodec-outside-file-since-190)).
