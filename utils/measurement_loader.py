"""Load detector channels from supported measurement file formats."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

try:
    from utils import multichannel_h5
except ImportError:
    multichannel_h5 = None  # type: ignore


def infer_detector_id(file_path: str | Path, h5_detector: str | None = None) -> str:
    """Infer detector id from file metadata or the StreamSaver filename pattern."""
    try:
        if h5_detector is not None and str(h5_detector).strip():
            return str(h5_detector).strip()
    except Exception:
        pass

    try:
        stem = Path(file_path).stem
        parts = stem.split("__")
        if len(parts) >= 3 and parts[1].strip():
            return parts[1].strip()
    except Exception:
        pass
    return "detector"


def load_data_file(
    path: str | Path,
) -> tuple[str | None, dict[str, np.ndarray], dict | None]:
    """Load detector channels and optional display layout from one file.

    Detector arrays have six columns: timestamp, value, X, Y, Z, temperature.
    Camera-only HDF5 files are valid and return an empty channel mapping.
    """
    file_path = Path(path)
    channels: dict[str, np.ndarray] = {}
    measurement_id: str | None = None
    layout: dict | None = None
    camera_images_available = False

    if file_path.suffix.lower() in (".h5", ".hdf5"):
        with h5py.File(file_path, "r") as h5_file:
            raw_mid = h5_file.attrs.get("measurement_id")
            measurement_id = str(raw_mid) if raw_mid is not None else None

            raw_layout = h5_file.attrs.get("display_layout")
            if raw_layout is not None:
                try:
                    layout = json.loads(str(raw_layout))
                except (TypeError, ValueError):
                    layout = None

            camera_images_available = "images" in h5_file or "image" in h5_file
            if str(h5_file.attrs.get("format", "")) == "multichannel_stream":
                if multichannel_h5 is not None:
                    channels = multichannel_h5.load_phased(file_path)
                else:
                    detectors = h5_file.get("detectors")
                    if detectors:
                        for detector_id in detectors:
                            dataset = detectors[detector_id].get("data")
                            if dataset is not None:
                                channels[detector_id] = np.asarray(
                                    dataset[:], dtype=float
                                )
            elif "data" in h5_file:
                dataset = h5_file["data"]
                array = np.asarray(dataset[:], dtype=float)
                if array.ndim == 1:
                    array = array.reshape(1, -1)
                raw_detector = dataset.attrs.get("detector")
                detector_id = (
                    str(raw_detector)
                    if raw_detector is not None
                    else infer_detector_id(file_path)
                )
                channels[detector_id] = array
            elif not camera_images_available:
                raise KeyError("No 'data' dataset or 'detectors' group found")

    elif file_path.suffix.lower() in (".txt", ".csv"):
        def parse_float(value: str) -> float:
            value = (value or "").strip()
            if not value:
                return float("nan")
            try:
                return float(value)
            except ValueError:
                return float("nan")

        columns: list[list[float]] = [[] for _ in range(6)]
        with file_path.open("r", encoding="utf-8", errors="replace") as source:
            header = source.readline()
            if header and "timestamp" not in header.lower():
                source.seek(0)
            for line in source:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(",", 6)
                if len(parts) < 2:
                    continue
                for index in range(6):
                    columns[index].append(
                        parse_float(parts[index]) if index < len(parts)
                        else float("nan")
                    )
        if not columns[0]:
            raise ValueError("No numeric rows found")
        array = np.column_stack([np.asarray(column, dtype=float) for column in columns])
        name_parts = file_path.stem.split("__")
        detector_id = name_parts[1] if len(name_parts) >= 2 else file_path.stem
        channels[detector_id] = array

    elif file_path.suffix.lower() == ".npy":
        array = np.load(file_path)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        channels[file_path.stem] = array
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix!r}")

    for detector_id, array in list(channels.items()):
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.shape[1] < 6:
            padding = np.full((array.shape[0], 6 - array.shape[1]), float("nan"))
            array = np.hstack([array, padding])
        channels[detector_id] = array

    if not channels and not camera_images_available:
        raise ValueError("No channel data could be extracted from the file")
    return measurement_id, channels, layout
