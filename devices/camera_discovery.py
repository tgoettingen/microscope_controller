from __future__ import annotations

from dataclasses import dataclass
import re

from PyQt6.QtMultimedia import QMediaDevices


@dataclass(frozen=True)
class CameraInfo:
    index: int
    description: str
    device_id: str
    label: str


def enumerate_cameras() -> tuple[CameraInfo, ...]:
    """List Qt's available video inputs with distinct, useful labels."""
    cameras = []
    for index, device in enumerate(QMediaDevices.videoInputs()):
        description = device.description().strip() or "Camera"
        device_id = bytes(device.id()).decode("utf-8", errors="replace")
        details = []

        usb_id = re.search(r"vid_([0-9a-f]{4})&pid_([0-9a-f]{4})", device_id, re.I)
        if usb_id:
            details.append(
                f"USB {usb_id.group(1).upper()}:{usb_id.group(2).upper()}"
            )
            device_path = device_id.split("#")
            if len(device_path) > 2 and device_path[2]:
                details.append(f"ID {device_path[2]}")
        elif device_id:
            details.append(f"ID {device_id}")

        resolutions = [
            fmt.resolution()
            for fmt in device.videoFormats()
            if fmt.resolution().width() > 0 and fmt.resolution().height() > 0
        ]
        if resolutions:
            largest = max(resolutions, key=lambda size: size.width() * size.height())
            details.append(f"up to {largest.width()}x{largest.height()}")

        label = f"{description} — {' · '.join(details)}" if details else description
        cameras.append(CameraInfo(index, description, device_id, label))
    return tuple(cameras)
