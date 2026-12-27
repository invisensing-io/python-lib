"""
The HDF5 filter of inviCodec Raw and inviCodec Phase, the compression of the
Audace FileWriter for raw samples (``INVICODEC_RAW``, lossless) and for phase
(``INVICODEC_PHASE``, rounded to a multiple of 2⁻¹³ rad).

The filter is a library shipped in this package (``hdf5_plugin/``, built from
https://github.com/invisensing-io/inviCodecs). :func:`register` gives it to
the HDF5 of h5py when ``invisensing`` is imported: from then on h5py reads such
a file like any other, through :class:`invisensing.File` or alone.

A library that is missing (a build from source without network) or that the
system refuses to load does not stop the import: every other file still opens.
:func:`require` says it when a file that needs the filter is opened.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Mapping, Optional, Tuple

#: Every identifier the filter was ever written with: files keep theirs for
#: ever. 48213 is an interim number of the private range; an official one will
#: be added here, with a second library in the folder.
FILTER_IDS: Tuple[int, ...] = (48213,)

#: The codec, second option of the filter in a dataset, and the ``compression``
#: the recorder calls it by.
_NAMES = {1: "INVICODEC_RAW", 2: "INVICODEC_PHASE"}

#: What inviCodec Phase does to a sample: rounds it to a multiple of the step,
#: at most half a step away.
PHASE_STEP_RAD = 2.0 ** -13
PHASE_MAX_ERROR_RAD = 2.0 ** -14

_FOLDER = Path(__file__).resolve().parent / "hdf5_plugin"


def _libraries() -> list:
    try:
        return sorted(p for p in _FOLDER.iterdir() if p.suffix in (".so", ".dylib", ".dll"))
    except OSError:
        return []


#: Folder of the filter library, for the environment variable
#: ``HDF5_PLUGIN_PATH`` of any other program that uses HDF5 (MATLAB, HDFView,
#: h5dump, a Python that does not import invisensing). ``None`` when this copy
#: of the package has no library.
HDF5_PLUGIN_PATH: Optional[str] = str(_FOLDER) if _libraries() else None

#: Why the filter is not registered; ``None`` when it is.
_problem: Optional[str] = "invisensing did not register it"


def register() -> None:
    """Give the filter to the HDF5 library of h5py. Never raises."""
    global _problem
    try:
        import h5py  # type: ignore
    except Exception as exc:  # not installed (`--no-deps`), or broken
        _problem = f"h5py could not be imported ({exc})"
        return
    libraries = _libraries()
    if not libraries:
        _problem = (
            "this copy of invisensing was built from source without it "
            f"(the reason is in {_FOLDER / 'README.txt'})"
        )
        return
    try:
        for path in libraries:
            info = ctypes.CDLL(str(path)).H5PLget_plugin_info
            info.argtypes = ()
            info.restype = ctypes.c_void_p
            # The class is a constant of the library, which stays loaded.
            if not h5py.h5z.register_filter(info()):
                raise RuntimeError("HDF5 refused the filter")
    except Exception as exc:
        _problem = f"the library could not be loaded ({exc})"
        return
    _problem = None


def filter_of(filters: Mapping[str, object]) -> Optional[int]:
    """The identifier of the inviCodec filter in a pipeline, or ``None``."""
    return next((i for i in FILTER_IDS if str(i) in filters), None)


def name_of(filters: Mapping[str, object], attribute: Optional[str]) -> Optional[str]:
    """``"INVICODEC_RAW"`` or ``"INVICODEC_PHASE"`` for a dataset written with
    the filter, whatever the file's ``compression`` attribute says; ``None``
    for any other. The attribute names a codec newer than this package."""
    used = filter_of(filters)
    if used is None:
        return None
    options = filters[str(used)]
    codec = options[1] if isinstance(options, tuple) and len(options) > 1 else None
    if codec in _NAMES:
        return _NAMES[codec]
    if attribute is not None and attribute.startswith("INVICODEC"):
        return attribute
    return "INVICODEC"


def require(path, filters: Mapping[str, object]) -> None:
    """Raise :class:`ImportError`, with what to do, when the file at ``path``
    needs the filter and the HDF5 library of h5py does not have it."""
    used = filter_of(filters)
    if used is None:
        return
    import h5py  # type: ignore

    # True as well for a plugin that HDF5 finds by itself (HDF5_PLUGIN_PATH).
    if h5py.h5z.filter_avail(used):
        return
    raise ImportError(
        f"{path} is compressed with inviCodec (HDF5 filter {used}, Audace FileWriter "
        "compression = INVICODEC_RAW or INVICODEC_PHASE) and its filter is not "
        f"available: {_problem or 'HDF5 lost it'}. Install invisensing from a wheel "
        "(`pip install --force-reinstall --only-binary invisensing invisensing`), or "
        "build the plugin of https://github.com/invisensing-io/inviCodecs and put its "
        "folder in the environment variable HDF5_PLUGIN_PATH."
    )
