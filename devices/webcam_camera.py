from __future__ import annotations

import threading
import time
import math
import logging
from typing import Any, Dict

import numpy as np


logger = logging.getLogger(__name__)


class WebcamCamera:
    """Simple OpenCV-backed system webcam camera.

    This is intentionally minimal and designed for GUI preview (snapshot + live).
    """

    def __init__(
        self,
        index: int = 0,
        device_id: str | None = None,
    ):
        self.index = int(index)
        self.device_id = device_id
        self.connected = False
        self._cap = None
        self._lock = threading.Lock()
        self._exposure_ms: float | None = None

    def connect(self) -> None:
        if self.connected:
            return
        if self.device_id:
            from devices.camera_discovery import enumerate_cameras

            camera = next(
                (
                    camera for camera in enumerate_cameras()
                    if camera.device_id == self.device_id
                ),
                None,
            )
            if camera is None:
                raise RuntimeError(
                    "The selected camera is no longer detected. Refresh the camera "
                    "list and select a connected camera."
                )
            self.index = camera.index

        import cv2  # lazy import so the rest of the app can import without cv2

        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            # retry without backend hint
            cap.release()
            cap = cv2.VideoCapture(self.index)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open webcam at index {self.index}")

        self._cap = cap
        self.connected = True

        # Apply cached exposure if set
        try:
            if self._exposure_ms is not None:
                self.set_exposure(self._exposure_ms)
        except Exception:
            pass

    def disconnect(self) -> None:
        with self._lock:
            cap = self._cap
            self._cap = None
            self.connected = False
        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass

    def reset(self) -> None:
        # no-op for webcam
        pass

    def get_capabilities(self) -> Dict[str, Any]:
        capabilities = {"kind": "webcam", "index": self.index}
        if self.device_id:
            capabilities["device_id"] = self.device_id
        return capabilities

    def set_exposure(self, ms: float) -> tuple[bool, str]:
        """Set manual exposure when the active OpenCV backend supports it."""
        exposure_ms = float(ms)
        if not math.isfinite(exposure_ms) or exposure_ms <= 0:
            raise ValueError("Camera exposure must be a positive finite number of milliseconds.")
        self._exposure_ms = exposure_ms
        if not self.connected or self._cap is None:
            return False, "Exposure is saved and will be applied when the camera connects."

        import cv2

        with self._lock:
            try:
                cap = self._cap
                backend = cap.getBackendName().upper()
            except Exception:
                logger.exception("Could not identify the webcam capture backend")
                return False, "Could not identify the camera backend; exposure was not changed."

            if backend not in {"DSHOW", "MSMF"}:
                return (
                    False,
                    f"Exposure control is not configured for the {backend} backend; "
                    "the camera may be using automatic exposure.",
                )

            # DirectShow and Media Foundation expose exposure as log2(seconds).
            backend_exposure = math.log2(1000.0 / exposure_ms)
            try:
                manual_mode = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            except Exception:
                logger.exception("Could not switch webcam to manual exposure mode")
                manual_mode = False

            try:
                accepted = cap.set(cv2.CAP_PROP_EXPOSURE, backend_exposure)
            except Exception:
                logger.exception("Could not set webcam exposure")
                accepted = False

            if not accepted:
                return (
                    False,
                    f"The {backend} camera driver rejected the exposure setting; "
                    "it may not support manual exposure.",
                )

            try:
                actual = float(cap.get(cv2.CAP_PROP_EXPOSURE))
            except Exception:
                logger.exception("Could not read back webcam exposure")
                return False, "The camera accepted an exposure request, but its setting could not be verified."

            if not math.isfinite(actual) or actual < -100:
                return False, "The camera accepted an exposure request but does not report its actual setting."

            actual_ms = 1000.0 * (2.0 ** -actual)
            message = (
                f"Camera reports {actual_ms:.1f} ms exposure"
                if math.isclose(actual, backend_exposure, rel_tol=0.0, abs_tol=0.5)
                else f"Camera adjusted exposure to {actual_ms:.1f} ms"
            )
            if not manual_mode:
                message += "; automatic exposure may still be enabled"
                return False, message
            return True, message

    def snap(self) -> np.ndarray:
        """Return an RGB image as HxWx3 uint8."""
        if not self.connected:
            self.connect()

        import cv2

        with self._lock:
            if self._cap is None:
                raise RuntimeError("Webcam is not connected")

            ok, frame = self._cap.read()

        if not ok or frame is None:
            raise RuntimeError("Failed to read frame from webcam")

        # frame is BGR
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return np.asarray(rgb, dtype=np.uint8)

    def warmup(self, seconds: float = 0.2) -> None:
        """Best-effort warmup: read frames for a short duration."""
        t_end = time.time() + float(seconds)
        while time.time() < t_end:
            try:
                _ = self.snap()
            except Exception:
                break
