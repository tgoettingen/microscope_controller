from __future__ import annotations

from PyQt6 import QtWidgets, QtCore, QtGui


class CameraControlTab(QtWidgets.QWidget):
    """Simple camera control panel: exposure, snapshot, live/stop."""

    exposure_changed = QtCore.pyqtSignal(float)
    frame_rate_changed = QtCore.pyqtSignal(float)
    camera_index_changed = QtCore.pyqtSignal(int)
    snapshot_requested = QtCore.pyqtSignal()
    live_toggled = QtCore.pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)

        form = QtWidgets.QFormLayout()

        self.exposure_spin = QtWidgets.QDoubleSpinBox()
        self.exposure_spin.setRange(0.1, 10000.0)
        self.exposure_spin.setDecimals(1)
        self.exposure_spin.setSuffix(" ms")
        self.exposure_spin.setValue(20.0)

        self.fps_spin = QtWidgets.QDoubleSpinBox()
        self.fps_spin.setRange(0.5, 120.0)
        self.fps_spin.setDecimals(1)
        self.fps_spin.setSuffix(" fps")
        self.fps_spin.setValue(10.0)

        self.camera_combo = QtWidgets.QComboBox()
        self.camera_combo.setToolTip("Select a camera added to the active hardware profile.")
        self.camera_combo.setEnabled(False)

        form.addRow("Camera", self.camera_combo)
        form.addRow("Exposure", self.exposure_spin)
        form.addRow("Frame rate", self.fps_spin)
        self.exposure_status_label = QtWidgets.QLabel(
            "Exposure support depends on the selected camera."
        )
        self.exposure_status_label.setWordWrap(True)
        self.exposure_status_label.setStyleSheet("color: #666;")
        form.addRow("Exposure status", self.exposure_status_label)
        layout.addLayout(form)

        btns = QtWidgets.QHBoxLayout()
        self.snapshot_btn = QtWidgets.QPushButton("Snapshot")
        self.live_btn = QtWidgets.QPushButton("Live")
        self.live_btn.setCheckable(True)
        btns.addWidget(self.snapshot_btn)
        btns.addWidget(self.live_btn)
        layout.addLayout(btns)
        layout.addStretch(1)

        self.exposure_spin.valueChanged.connect(lambda v: self.exposure_changed.emit(float(v)))
        self.fps_spin.valueChanged.connect(lambda v: self.frame_rate_changed.emit(float(v)))
        self.camera_combo.currentIndexChanged.connect(self._on_camera_changed)
        self.snapshot_btn.clicked.connect(self.snapshot_requested.emit)
        self.live_btn.toggled.connect(self._on_live_toggled)

    def _on_camera_changed(self, combo_index: int) -> None:
        camera_index = self.camera_combo.itemData(combo_index)
        if camera_index is not None:
            self.camera_index_changed.emit(int(camera_index))

    def set_camera_index(self, camera_index: int) -> None:
        combo_index = self.camera_combo.findData(int(camera_index))
        if combo_index >= 0:
            self.camera_combo.setCurrentIndex(combo_index)

    def set_available_cameras(self, cameras: list[tuple[str, int]]) -> None:
        selected_camera = self.camera_combo.currentData()
        self.camera_combo.blockSignals(True)
        try:
            self.camera_combo.clear()
            for name, camera_index in cameras:
                self.camera_combo.addItem(str(name), int(camera_index))
            if selected_camera is not None:
                selected_index = self.camera_combo.findData(int(selected_camera))
                if selected_index >= 0:
                    self.camera_combo.setCurrentIndex(selected_index)
            self.camera_combo.setEnabled(bool(cameras))
            if cameras:
                self.camera_combo.setToolTip(
                    "Select a camera added to the active hardware profile."
                )
            else:
                self.camera_combo.setToolTip(
                    "No cameras are configured in the active hardware profile."
                )
        finally:
            self.camera_combo.blockSignals(False)

    def set_exposure_status(self, success: bool | None, message: str) -> None:
        self.exposure_status_label.setText(message)
        color = "#18753c" if success is True else "#b00020" if success is False else "#666"
        self.exposure_status_label.setStyleSheet(f"color: {color};")

    def _on_live_toggled(self, checked: bool) -> None:
        self.live_btn.setText("Stop" if checked else "Live")
        self.live_toggled.emit(bool(checked))

    def set_live_checked(self, live: bool) -> None:
        try:
            self.live_btn.blockSignals(True)
            self.live_btn.setChecked(bool(live))
            self.live_btn.setText("Stop" if live else "Live")
        finally:
            try:
                self.live_btn.blockSignals(False)
            except Exception:
                pass
    
    def keyPressEvent(self, event):
        """Handle keyboard events - Ctrl+H hides panel, Ctrl+R reloads panel (hide and show)."""
        if event.key() == QtCore.Qt.Key.Key_H and event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier:
            # Hide panel when Ctrl+H is pressed
            parent_dock = self.parent()
            while parent_dock and not isinstance(parent_dock, QtWidgets.QDockWidget):
                parent_dock = parent_dock.parent()
            
            if parent_dock and isinstance(parent_dock, QtWidgets.QDockWidget):
                parent_dock.setVisible(False)
        elif event.key() == QtCore.Qt.Key.Key_R and event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier:
            # Reload panel (hide and show) when Ctrl+R is pressed
            parent_dock = self.parent()
            while parent_dock and not isinstance(parent_dock, QtWidgets.QDockWidget):
                parent_dock = parent_dock.parent()
            
            if parent_dock and isinstance(parent_dock, QtWidgets.QDockWidget):
                parent_dock.setVisible(False)
                parent_dock.setVisible(True)
                parent_dock.raise_()
        else:
            # Pass other key events to parent
            super().keyPressEvent(event)
