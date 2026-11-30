from PyQt6 import QtWidgets
from PyQt6.QtWidgets import QComboBox, QLineEdit

from core.multiaxis import AxisConfig


class ExcitationAxisDialog(QtWidgets.QDialog):
    """Dialog for configuring excitation axis settings in multi-axis scans."""
    
    def __init__(
        self,
        parent=None,
        excitation_name: str | None = None,
        excitation_devices=None,
        config: AxisConfig | None = None,
    ):
        super().__init__(parent)
        if config is not None:
            excitation_name = config.params.get("excitation", excitation_name)
        self.excitation_name = excitation_name
        self.excitation_devices = excitation_devices if excitation_devices else []
        
        if excitation_name:
            self.setWindowTitle(f"Excitation Axis Settings — {excitation_name}")
        else:
            self.setWindowTitle("Excitation Axis Settings")

        layout = QtWidgets.QFormLayout(self)

        # Excitation device selector (if multiple devices available)
        if len(self.excitation_devices) > 1:
            self.device_combo = QtWidgets.QComboBox()
            for i, device in enumerate(self.excitation_devices):
                device_name = getattr(device, 'name', f"Device {i}")
                device_type = type(device).__name__
                self.device_combo.addItem(f"{device_name} ({device_type})", device_name)
            if excitation_name is not None:
                device_index = self.device_combo.findData(excitation_name)
                if device_index >= 0:
                    self.device_combo.setCurrentIndex(device_index)
            layout.addRow("Excitation Source", self.device_combo)
        elif excitation_name:
            layout.addRow("Excitation Source", QtWidgets.QLabel(str(excitation_name)))

        # Excitation states configuration
        self.on_off_combo = QtWidgets.QComboBox()
        self.on_off_combo.addItem("ON/OFF (alternating)", "alternating")
        self.on_off_combo.addItem("ON only", "on_only")
        self.on_off_combo.addItem("OFF only", "off_only")
        self.on_off_combo.addItem("Custom sequence", "custom")
        self.on_off_combo.addItem("PWM duty sequence", "pwm")
        layout.addRow("Excitation Pattern", self.on_off_combo)

        # Custom sequence text field (hidden by default)
        self.custom_sequence_edit = QtWidgets.QLineEdit()
        self.custom_sequence_edit.setPlaceholderText("e.g., True,False,True,False")
        self.custom_sequence_edit.setVisible(False)
        layout.addRow("Custom Sequence", self.custom_sequence_edit)

        pwm_widget = QtWidgets.QWidget()
        pwm_layout = QtWidgets.QHBoxLayout(pwm_widget)
        pwm_layout.setContentsMargins(0, 0, 0, 0)
        self.pwm_frequency_spin = QtWidgets.QSpinBox()
        self.pwm_frequency_spin.setRange(1, 5000)
        self.pwm_frequency_spin.setValue(1000)
        self.pwm_frequency_spin.setSuffix(" Hz")
        self.pwm_duties_edit = QtWidgets.QLineEdit()
        self.pwm_duties_edit.setPlaceholderText("e.g. 10, 25, 50")
        pwm_layout.addWidget(QtWidgets.QLabel("Frequency:"))
        pwm_layout.addWidget(self.pwm_frequency_spin)
        pwm_layout.addWidget(QtWidgets.QLabel("Duty sequence (%):"))
        pwm_layout.addWidget(self.pwm_duties_edit, 1)
        pwm_widget.setVisible(False)
        layout.addRow("PWM Settings", pwm_widget)
        self.pwm_widget = pwm_widget

        # Wait time after state change
        self.wait_spin = QtWidgets.QDoubleSpinBox()
        self.wait_spin.setRange(0.0, 10.0)
        self.wait_spin.setValue(0.0)
        self.wait_spin.setSingleStep(0.01)
        layout.addRow("Wait after state change [s]", self.wait_spin)

        # Channel selection (optional)
        self.channel_spin = QtWidgets.QSpinBox()
        self.channel_spin.setRange(0, 7)
        self.channel_spin.setValue(0)
        layout.addRow("Channel (0-7)", self.channel_spin)

        if config is not None:
            params = config.params
            pwm_duties = [int(duty) for duty in params.get("pwm_duties", [])]
            states = [bool(state) for state in params.get("states", [True, False])]
            patterns = {
                (True, False): "alternating",
                (True,): "on_only",
                (False,): "off_only",
            }
            pattern = "pwm" if pwm_duties else patterns.get(tuple(states), "custom")
            pattern_index = self.on_off_combo.findData(pattern)
            if pattern_index >= 0:
                self.on_off_combo.setCurrentIndex(pattern_index)
            if pattern == "custom":
                self.custom_sequence_edit.setText(
                    ",".join("True" if state else "False" for state in states)
                )
            if pattern == "pwm":
                self.pwm_duties_edit.setText(", ".join(str(duty) for duty in pwm_duties))
                self.pwm_frequency_spin.setValue(
                    int(params.get("pwm_frequency_hz", self.pwm_frequency_spin.value()))
                )
            self.wait_spin.setValue(float(params.get("wait", self.wait_spin.value())))
            self.channel_spin.setValue(int(params.get("channel", self.channel_spin.value())))

        # Connect combo box to show/hide custom sequence
        self.on_off_combo.currentIndexChanged.connect(self._on_pattern_changed)
        self._on_pattern_changed(self.on_off_combo.currentIndex())

        btns = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(self._accept_config)
        btns.rejected.connect(self.reject)
        layout.addRow(btns)

    def _on_pattern_changed(self, index):
        """Show/hide custom sequence field based on pattern selection."""
        pattern = self.on_off_combo.currentData()
        self.custom_sequence_edit.setVisible(pattern == "custom")
        self.pwm_widget.setVisible(pattern == "pwm")

    def _accept_config(self):
        try:
            self.get_config()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid excitation axis", str(exc))
            return
        self.accept()

    def get_config(self) -> AxisConfig:
        """Get the axis configuration from dialog values."""
        pattern = self.on_off_combo.currentData()
        pwm_duties = None
        
        # Determine states based on pattern
        if pattern == "alternating":
            states = [True, False]
        elif pattern == "on_only":
            states = [True]
        elif pattern == "off_only":
            states = [False]
        elif pattern == "custom":
            state_str = self.custom_sequence_edit.text().strip()
            tokens = [s.strip().lower() for s in state_str.split(",") if s.strip()]
            if not tokens or any(token not in {"true", "false", "1", "0", "on", "off"} for token in tokens):
                raise ValueError("Enter a custom sequence using True/False, 1/0, or ON/OFF.")
            states = [token in {"true", "1", "on"} for token in tokens]
        elif pattern == "pwm":
            duty_text = self.pwm_duties_edit.text().strip()
            try:
                pwm_duties = [int(token.strip()) for token in duty_text.split(",") if token.strip()]
            except ValueError as exc:
                raise ValueError("PWM duty sequence must contain whole numbers.") from exc
            if not pwm_duties or any(not 0 <= duty <= 100 for duty in pwm_duties):
                raise ValueError("Enter one or more PWM duties between 0 and 100.")
            states = []
        else:
            states = [True, False]

        params = {
            "wait": self.wait_spin.value(),
            "channel": self.channel_spin.value(),
        }
        if pwm_duties is not None:
            params["pwm_duties"] = pwm_duties
            params["pwm_frequency_hz"] = self.pwm_frequency_spin.value()
        else:
            params["states"] = states
        
        # Get excitation device name from combo or from constructor
        if hasattr(self, 'device_combo'):
            params["excitation"] = self.device_combo.currentData()
        elif self.excitation_name:
            params["excitation"] = self.excitation_name
            
        return AxisConfig(
            axis_type="Excitation",
            params=params,
        )