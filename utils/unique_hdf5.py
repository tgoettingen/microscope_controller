from __future__ import annotations

from pathlib import Path
from typing import TextIO

import h5py


def create_unique_hdf5(
    base_path: str | Path,
    *,
    companion_suffixes: tuple[str, ...] = (),
) -> tuple[Path, h5py.File, dict[str, TextIO]]:
    """Create a new HDF5 file without replacing existing measurement files.

    If the requested path is already used, numbered suffixes are tried. Any
    companion files are opened exclusively too, so paired outputs such as a
    stream's HDF5 and text files always share an unused basename.
    """
    base = Path(base_path)
    if base.suffix.lower() in {".h5", ".hdf5"}:
        base = base.with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)

    suffix = 1
    while True:
        candidate = (
            base
            if suffix == 1
            else base.with_name(f"{base.name}__{suffix}")
        )
        h5_path = candidate.parent / f"{candidate.name}.h5"
        companion_paths = {
            extension: candidate.parent / f"{candidate.name}{extension}"
            for extension in companion_suffixes
        }
        if h5_path.exists() or any(path.exists() for path in companion_paths.values()):
            suffix += 1
            continue

        try:
            h5_file = h5py.File(h5_path, "x")
        except FileExistsError:
            suffix += 1
            continue

        companion_files: dict[str, TextIO] = {}
        try:
            for extension, path in companion_paths.items():
                companion_files[extension] = open(path, "x", buffering=1)
            return h5_path, h5_file, companion_files
        except Exception as exc:
            for file in companion_files.values():
                file.close()
            h5_file.close()
            h5_path.unlink()
            if isinstance(exc, FileExistsError):
                suffix += 1
                continue
            raise
