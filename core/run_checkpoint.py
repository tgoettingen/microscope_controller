from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class RunCheckpoint:
    """Atomic manifest for resuming a finite multi-axis scan."""

    SCHEMA_VERSION = 1
    STATUSES = {"running", "interrupted", "completed"}

    def __init__(self, path: str | Path, manifest: dict[str, Any]):
        self.path = Path(path)
        self._manifest = manifest
        self._lock = threading.Lock()

    @classmethod
    def create(
        cls,
        path: str | Path,
        *,
        scan_data: dict[str, Any],
        phase: str,
        sequence: bool = False,
    ) -> RunCheckpoint:
        manifest = {
            "schema_version": cls.SCHEMA_VERSION,
            "phase": str(phase),
            "scan_data": cls._json_copy(scan_data),
            "status": "running",
            "completed_points": 0,
            "in_progress_point": None,
            "output_segments": [],
            "sequence": bool(sequence),
            "updated_at": cls._now(),
        }
        cls._validate(manifest)
        checkpoint = cls(path, manifest)
        checkpoint._write()
        return checkpoint

    @classmethod
    def load(cls, path: str | Path) -> RunCheckpoint:
        checkpoint_path = Path(path)
        with checkpoint_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        cls._validate(manifest)
        return cls(checkpoint_path, manifest)

    @property
    def completed_points(self) -> int:
        return self._manifest["completed_points"]

    @property
    def in_progress_point(self) -> dict[str, Any] | None:
        point = self._manifest["in_progress_point"]
        return dict(point) if point is not None else None

    @property
    def status(self) -> str:
        return self._manifest["status"]

    @property
    def phase(self) -> str:
        return self._manifest["phase"]

    @property
    def scan_data(self) -> dict[str, Any]:
        return self._manifest["scan_data"]

    @property
    def sequence(self) -> bool:
        return self._manifest["sequence"]

    @property
    def output_segments(self) -> list[str]:
        return list(self._manifest["output_segments"])

    def begin_point(self, state: dict[str, Any]) -> None:
        with self._lock:
            self._manifest["status"] = "running"
            self._manifest["in_progress_point"] = self._json_copy(state)
            self._write()

    def complete_point(self) -> None:
        with self._lock:
            self._manifest["completed_points"] += 1
            self._manifest["in_progress_point"] = None
            self._write()

    def add_output_segment(self, path: str | Path) -> None:
        segment = str(Path(path).resolve())
        with self._lock:
            if segment not in self._manifest["output_segments"]:
                self._manifest["output_segments"].append(segment)
                self._write()

    def mark_interrupted(self) -> None:
        self._set_status("interrupted")

    def mark_completed(self) -> None:
        with self._lock:
            self._manifest["status"] = "completed"
            self._manifest["in_progress_point"] = None
            self._write()

    def mark_running(self) -> None:
        self._set_status("running")

    def _set_status(self, status: str) -> None:
        if status not in self.STATUSES:
            raise ValueError(f"Unsupported checkpoint status: {status}")
        with self._lock:
            self._manifest["status"] = status
            self._write()

    def _write(self) -> None:
        self._manifest["updated_at"] = self._now()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temp_path = Path(file.name)
                json.dump(self._manifest, file, indent=2, allow_nan=False)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_path, self.path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _json_copy(value: Any) -> Any:
        def encode(item: Any) -> Any:
            if is_dataclass(item):
                return asdict(item)
            if isinstance(item, Path):
                return str(item)
            scalar = getattr(item, "item", None)
            if callable(scalar):
                return scalar()
            raise TypeError(f"Unsupported checkpoint value: {type(item).__name__}")

        return json.loads(json.dumps(value, allow_nan=False, default=encode))

    @classmethod
    def _validate(cls, manifest: Any) -> None:
        if not isinstance(manifest, dict):
            raise ValueError("Checkpoint must contain a JSON object")
        if manifest.get("schema_version") != cls.SCHEMA_VERSION:
            raise ValueError("Unsupported checkpoint schema version")
        if manifest.get("status") not in cls.STATUSES:
            raise ValueError("Checkpoint has an invalid status")
        if not isinstance(manifest.get("scan_data"), dict):
            raise ValueError("Checkpoint is missing scan configuration")
        if not isinstance(manifest.get("phase"), str):
            raise ValueError("Checkpoint is missing scan phase")
        completed_points = manifest.get("completed_points")
        if isinstance(completed_points, bool) or not isinstance(completed_points, int) or completed_points < 0:
            raise ValueError("Checkpoint has an invalid completed-point count")
        current = manifest.get("in_progress_point")
        if current is not None and not isinstance(current, dict):
            raise ValueError("Checkpoint has an invalid in-progress point")
        if not isinstance(manifest.get("output_segments"), list) or not all(
            isinstance(path, str) for path in manifest["output_segments"]
        ):
            raise ValueError("Checkpoint has invalid output segments")
        if not isinstance(manifest.get("sequence"), bool):
            raise ValueError("Checkpoint has invalid sequence metadata")
