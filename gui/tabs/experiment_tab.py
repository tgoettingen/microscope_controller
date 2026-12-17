from pathlib import Path

from PyQt6 import QtWidgets, QtCore, QtGui
from devices.voltage_meter_comport import SUPPORTED_SAMPLE_RATES_SPS


class ExperimentTab(QtWidgets.QWidget):
    start_requested = QtCore.pyqtSignal(dict)
    stop_requested = QtCore.pyqtSignal()
    sample_rate_requested = QtCore.pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(4)

        # Legacy fields kept for compatibility with existing experiment
        # save/load code paths, but they are no longer shown in the strip-chart UI.
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItems(["sim", "real"])

        self.n_timepoints_spin = QtWidgets.QSpinBox()
        self.n_timepoints_spin.setRange(1, 10000)
        self.n_timepoints_spin.setValue(3)

        self.interval_spin = QtWidgets.QDoubleSpinBox()
        # Use dot-decimal parsing consistently so values like 0.01 are not
        # interpreted as 1.0 under locales that use ',' as decimal separator.
        c_locale = QtCore.QLocale(QtCore.QLocale.Language.C)
        c_locale.setNumberOptions(QtCore.QLocale.NumberOption.RejectGroupSeparator)
        self.interval_spin.setLocale(c_locale)
        self.interval_spin.setDecimals(8)
        self.interval_spin.setRange(0.001, 3600.0)
        self.interval_spin.setSingleStep(0.001)
        self.interval_spin.setKeyboardTracking(False)
        self.interval_spin.setToolTip(
            "Time between strip-chart polling updates, in seconds. "
            "Streaming meters use their hardware sample rate instead."
        )
        self.interval_spin.setValue(0.05)

        self.window_time_spin = QtWidgets.QDoubleSpinBox()
        self.window_time_spin.setRange(0.1, 36000.0)
        self.window_time_spin.setDecimals(2)
        self.window_time_spin.setSingleStep(1.0)
        self.window_time_spin.setValue(30.0)
        self.window_time_spin.setSuffix(" s")

        self.z_start_spin = QtWidgets.QDoubleSpinBox()
        self.z_start_spin.setRange(-10000, 10000)
        self.z_start_spin.setValue(90.0)

        self.z_end_spin = QtWidgets.QDoubleSpinBox()
        self.z_end_spin.setRange(-10000, 10000)
        self.z_end_spin.setValue(110.0)

        self.z_step_spin = QtWidgets.QDoubleSpinBox()
        self.z_step_spin.setRange(0.1, 1000)
        self.z_step_spin.setValue(10.0)

        self.output_dir_edit = QtWidgets.QLineEdit(str(self._default_output_dir()))
        self.browse_btn = QtWidgets.QPushButton("…")
        self.browse_btn.setFixedWidth(28)

        # Constrain spinbox widths for compactness; hide stepper arrows
        self.interval_spin.setFixedWidth(100)
        self.window_time_spin.setFixedWidth(80)
        for spin in (self.interval_spin, self.window_time_spin):
            spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)

        # Strip-chart timing controls – both spinboxes in one compact row
        timing_row = QtWidgets.QWidget()
        timing_layout = QtWidgets.QHBoxLayout(timing_row)
        timing_layout.setContentsMargins(0, 0, 0, 0)
        timing_layout.setSpacing(4)
        timing_layout.addWidget(QtWidgets.QLabel("Interval:"), 0)
        timing_layout.addWidget(self.interval_spin, 0)
        timing_layout.addSpacing(6)
        timing_layout.addWidget(QtWidgets.QLabel("Window:"), 0)
        timing_layout.addWidget(self.window_time_spin, 0)
        timing_layout.addStretch(1)
        form.addRow("Timing:", timing_row)

        self.sample_rate_combo = QtWidgets.QComboBox()
        for rate in SUPPORTED_SAMPLE_RATES_SPS:
            self.sample_rate_combo.addItem(f"{rate} SPS", rate)
        self.sample_rate_combo.setCurrentIndex(
            self.sample_rate_combo.findData(1000)
        )
        self.sample_rate_combo.setToolTip(
            "Hardware sample rate for supported ComPort voltage meters."
        )
        self.sample_rate_apply_btn = QtWidgets.QPushButton("Apply & restart")
        self.sample_rate_apply_btn.setToolTip(
            "Saves the selected rate to the meter and restarts it. "
            "The meter is unavailable briefly while restarting."
        )
        self.sample_rate_status_label = QtWidgets.QLabel(
            "Changes are applied only when you click the button."
        )
        self.sample_rate_status_label.setWordWrap(True)
        sample_rate_row = QtWidgets.QWidget()
        sample_rate_layout = QtWidgets.QVBoxLayout(sample_rate_row)
        sample_rate_layout.setContentsMargins(0, 0, 0, 0)
        sample_rate_layout.setSpacing(3)
        sample_rate_controls = QtWidgets.QHBoxLayout()
        sample_rate_controls.setContentsMargins(0, 0, 0, 0)
        sample_rate_controls.setSpacing(4)
        sample_rate_controls.addWidget(self.sample_rate_combo)
        sample_rate_controls.addWidget(self.sample_rate_apply_btn)
        sample_rate_controls.addStretch(1)
        sample_rate_layout.addLayout(sample_rate_controls)
        sample_rate_layout.addWidget(self.sample_rate_status_label)
        form.addRow("Meter rate:", sample_rate_row)

        out_row = QtWidgets.QWidget()
        out_row_layout = QtWidgets.QHBoxLayout(out_row)
        out_row_layout.setContentsMargins(0, 0, 0, 0)
        out_row_layout.setSpacing(4)
        out_row_layout.addWidget(self.output_dir_edit, 1)
        out_row_layout.addWidget(self.browse_btn, 0)
        form.addRow("Output:", out_row)

        # multichannel_cb is kept as a hidden attribute so the menu action in
        # mainwindow can still read/write its state without touching the UI.
        self.multichannel_cb = QtWidgets.QCheckBox()
        self.multichannel_cb.setChecked(True)

        layout.addLayout(form)

        btn_layout = QtWidgets.QHBoxLayout()
        btn_layout.setContentsMargins(0, 0, 0, 0)
        btn_layout.setSpacing(4)
        self.start_btn = QtWidgets.QPushButton("Start")
        self.stop_btn = QtWidgets.QPushButton("Stop")
        btn_layout.addWidget(self.start_btn)
        btn_layout.addWidget(self.stop_btn)
        layout.addLayout(btn_layout)
        layout.addStretch(1)

        self.browse_btn.clicked.connect(self._choose_output_dir)
        self.start_btn.clicked.connect(self._emit_start)
        self.stop_btn.clicked.connect(self.stop_requested.emit)
        self.sample_rate_apply_btn.clicked.connect(
            lambda: self.sample_rate_requested.emit(
                int(self.sample_rate_combo.currentData())
            )
        )

    def _choose_output_dir(self):
        current = self.output_dir_edit.text().strip() or str(self._default_output_dir())
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select output directory", current
        )
        if d:
            self.output_dir_edit.setText(d)

    def _default_output_dir(self) -> Path:
        """Return the strip-chart default output directory under the workspace."""
        # Prefer the repository root's data/ directory. If resolution fails, fall
        # back to ./data in the current working directory.
        p = None
        try:
            repo_root = Path(__file__).resolve().parents[2]
            p = repo_root / "data"
        except Exception:
            p = None

        if p is None:
            p = Path.cwd() / "data"

        try:
            p.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        return p

    def _emit_start(self):
        cfg = {
            # keep legacy keys for compatibility with save/load paths
            "mode": self.mode_combo.currentText(),
            "n_timepoints": self.n_timepoints_spin.value(),
            "interval_s": self.interval_spin.value(),
            "window_time_s": self.window_time_spin.value(),
            "z_start": self.z_start_spin.value(),
            "z_end": self.z_end_spin.value(),
            "z_step": self.z_step_spin.value(),
            "output_dir": self.output_dir_edit.text(),
            # Scaling is defined in config/default_devices.json; do not expose
            # it in the strip-chart UI.
            "det_scale": 1.0,
            "det_offset": 0.0,
            "multichannel": self.multichannel_cb.isChecked(),
        }
        self.start_requested.emit(cfg)
    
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