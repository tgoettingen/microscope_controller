from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable


logger = logging.getLogger(__name__)


@dataclass
class DeviceBundle:
    camera: Any
    stage: Any
    focus: Any
    light: Any
    filter_wheel: Any
    detectors: Any
    excitation: Any
    cameras: Any = None

    @classmethod
    def from_factory_result(cls, devices: tuple) -> DeviceBundle:
        if len(devices) != 7:
            raise ValueError(f"Device factory returned {len(devices)} entries; expected 7")
        camera_result = devices[0]
        cameras = list(camera_result) if isinstance(camera_result, (list, tuple)) else [camera_result]
        camera = cameras[0] if cameras else None
        return cls(camera, *devices[1:], cameras=cameras)

    def as_factory_result(self) -> tuple:
        return (
            self.camera,
            self.stage,
            self.focus,
            self.light,
            self.filter_wheel,
            self.detectors,
            self.excitation,
        )

    def iter_devices(self):
        seen = set()
        for item in (
            self.cameras if self.cameras is not None else self.camera,
            self.stage,
            self.focus,
            self.light,
            self.filter_wheel,
            self.excitation,
            self.detectors,
        ):
            candidates = item if isinstance(item, (list, tuple)) else (item,)
            for device in candidates:
                if device is None or id(device) in seen:
                    continue
                seen.add(id(device))
                yield device

    def disconnect(self) -> list[str]:
        errors = []
        for device in reversed(list(self.iter_devices())):
            try:
                name = getattr(device, "name", type(device).__name__)
            except Exception:
                name = type(device).__name__
                logger.exception("Could not read the name of a device during release")
            try:
                disconnect = getattr(device, "disconnect", None)
                if not callable(disconnect):
                    errors.append(f"{name}: no disconnect command is available")
                    logger.error("Could not disconnect device %s: no command is available", name)
                    continue
                disconnect()
            except Exception as exc:
                errors.append(f"{name}: {exc}")
                logger.exception("Could not disconnect device %s", name)
                continue

            try:
                reader = getattr(device, "_thread", None)
                if reader is not None and reader.is_alive():
                    errors.append(f"{name}: serial reader did not stop")
                if getattr(device, "ser", None) is not None:
                    errors.append(f"{name}: serial port is still open")
            except Exception as exc:
                errors.append(f"{name}: could not verify release ({exc})")
                logger.exception("Could not verify release of device %s", name)
        return errors


class DeviceSession:
    """Owns the configured device bundle through build and release cycles."""

    def __init__(self):
        self._bundle: DeviceBundle | None = None

    @property
    def bundle(self) -> DeviceBundle | None:
        return self._bundle

    @property
    def has_devices(self) -> bool:
        return self._bundle is not None

    def build(
        self,
        config_path: str,
        builder: Callable[[str], tuple[Any, ...]] | None = None,
    ) -> DeviceBundle:
        if self._bundle is not None:
            raise RuntimeError("Cannot build devices while a device session is active")
        if builder is None:
            from core.factory import build_devices

            builder = build_devices
        bundle = DeviceBundle.from_factory_result(builder(config_path))
        self._bundle = bundle
        return bundle

    def release(self) -> list[str]:
        if self._bundle is None:
            return []
        errors = self._bundle.disconnect()
        if not errors:
            self._bundle = None
        return errors
