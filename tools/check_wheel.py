"""Refuse a wheel that does not hold the HDF5 plugin of inviCodec, or holds one
its platform cannot load.

    python tools/check_wheel.py dist/*.whl

build.rs builds a wheel without the plugin when it cannot fetch or compile it,
so that an installation from source always succeeds; a release must not. maturin
checks `_core` against the platform of the wheel's name, not the files added to
it: the plugin's own format, processor and glibc are checked here.
"""

import re
import struct
import sys
import zipfile

FOLDER = "invisensing/hdf5_plugin/"

#: Platform in the wheel's name: file, first bytes, offset and value of the
#: processor (ELF e_machine, Mach-O cputype, PE Machine after the PE offset).
PLATFORMS = {
    r"linux.*_x86_64": ("libinvicodecs_hdf5.so", b"\x7fELF", 18, "<H", 62),
    r"linux.*_aarch64": ("libinvicodecs_hdf5.so", b"\x7fELF", 18, "<H", 183),
    r"macosx.*_arm64": ("libinvicodecs_hdf5.dylib", b"\xcf\xfa\xed\xfe", 4, "<I", 0x0100000C),
    r"macosx.*_x86_64": ("libinvicodecs_hdf5.dylib", b"\xcf\xfa\xed\xfe", 4, "<I", 0x01000007),
    r"win_amd64": ("invicodecs_hdf5.dll", b"MZ", None, "<H", 0x8664),
}


def check(path):
    """Raise ValueError when the wheel at `path` must not be published."""
    platform = path[: -len(".whl")].rsplit("-", 1)[1]
    known = [p for tag, p in PLATFORMS.items() if re.search(tag, platform)]
    if not known:
        raise ValueError(f"unknown platform {platform}")
    library, magic, offset, layout, processor = known[0]
    with zipfile.ZipFile(path) as wheel:
        names = [n for n in wheel.namelist() if n.startswith(FOLDER)]
        if FOLDER + library not in names:
            note = wheel.read(FOLDER + "README.txt").decode() if FOLDER + "README.txt" in names else ""
            raise ValueError(f"{FOLDER}{library} is missing. {note}")
        data = wheel.read(FOLDER + library)
    if not data.startswith(magic):
        raise ValueError(f"{library} is not a library of {platform}")
    if offset is None:
        offset = struct.unpack_from("<I", data, 0x3C)[0] + 4
    if struct.unpack_from(layout, data, offset)[0] != processor:
        raise ValueError(f"{library} is built for another processor than {platform}")
    # manylinux_2_17 (or manylinux2014, its other name): glibc 2.17 or older.
    allowed = [int(m) for m in re.findall(r"manylinux_2_(\d+)", platform)]
    allowed += [17] * ("manylinux2014" in platform)
    needed = max((int(m) for m in re.findall(rb"GLIBC_2\.(\d+)", data)), default=0)
    if allowed and needed > min(allowed):
        raise ValueError(f"{library} needs glibc 2.{needed}, the wheel says 2.{min(allowed)}")
    return library, len(data)


def main(paths):
    if not paths:
        sys.exit("no wheel to check")
    for path in paths:
        try:
            library, size = check(path)
        except ValueError as problem:
            sys.exit(f"{path}: {problem}")
        print(f"{path}: {library}, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1:])
