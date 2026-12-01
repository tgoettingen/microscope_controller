from __future__ import annotations

import uuid

from PyQt6 import QtWidgets

from core.multiaxis import AxisConfig


class CameraAxisDialog(QtWidgets.QDialog):
    def __init__(
        self,
        camera_name: str,
        parent=None,
        config: AxisConfig | None = None,
        axis_number: int = 1,
    ):
        super().__init__(parent)
        self.setWindowTitle("Camera Axis Settings")
        self.camera_name = (
            str(config.params.get("camera", camera_name))
            if config is not None
            else camera_name
        )
        self.axis_id = (
            str(config.params.get("axis_id") or uuid.uuid4().hex)
            if config is not None
            else uuid.uuid4().hex
        )
        self.axis_number = (
            int(config.params.get("axis_number", axis_number))
            if config is not None
            else axis_number
        )

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(
            QtWidgets.QLabel(
                f"Camera axis #{self.axis_number}: {self.camera_name}"
            )
        )

        self.exposure_spin = QtWidgets.QDoubleSpinBox()
        self.exposure_spin.setRange(0.1, 10000.0)
        self.exposure_spin.setDecimals(1)
        self.exposure_spin.setSuffix(" ms")
        self.exposure_spin.setValue(
            float(config.params.get("exposure_ms", 20.0))
            if config is not None else 20.0
        )
        layout.addWidget(QtWidgets.QLabel("Exposure"))
        layout.addWidget(self.exposure_spin)

        self.wait_spin = QtWidgets.QDoubleSpinBox()
        self.wait_spin.setRange(0.0, 3600.0)
        self.wait_spin.setSuffix(" s")
        self.wait_spin.setValue(
            float(config.params.get("wait", 0.0)) if config is not None else 0.0
        )
        layout.addWidget(QtWidgets.QLabel("Wait before capture"))
        layout.addWidget(self.wait_spin)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_config(self) -> AxisConfig:
        return AxisConfig(
            axis_type="Camera",
            params={
                "camera": self.camera_name,
                "axis_id": self.axis_id,
                "axis_number": self.axis_number,
                "exposure_ms": self.exposure_spin.value(),
                "wait": self.wait_spin.value(),
            },
        )
