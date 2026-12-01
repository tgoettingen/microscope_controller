from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from PyQt6 import QtCore, QtWidgets
from PyQt6.QtCore import QRunnable, QThreadPool, pyqtSignal, QObject

from core.config_validation import validate_device_config
from core.device_registry import DeviceField, get_device_type, registered_device_types
from core.hardware_probe import test_device_connection
from devices.camera_discovery import CameraInfo, enumerate_cameras


CAMERA_INDEX_ROLE = int(QtCore.Qt.ItemDataRole.UserRole) + 1
CAMERA_DEVICE_ID_ROLE = int(QtCore.Qt.ItemDataRole.UserRole) + 2
CAMERA_NAME_ROLE = int(QtCore.Qt.ItemDataRole.UserRole) + 3


class _ProbeSignals(QObject):
    completed = pyqtSignal(bool, str)


class _ProbeTask(QRunnable):
    def __init__(self, role: str, config: dict[str, Any], signals: _ProbeSignals):
        super().__init__()
        self.role = role
        self.config = config
        self.signals = signals

    def run(self) -> None:
        try:
            message = test_device_connection(self.role, self.config)
        except Exception as exc:
            self.signals.completed.emit(False, str(exc))
        else:
            self.signals.completed.emit(True, message)


def _serial_ports() -> list[str]:
    try:
        from serial.tools import list_ports

        return sorted(port.device for port in list_ports.comports())
    except ImportError:
        return []


class HardwareConfigDialog(QtWidgets.QDialog):
    """Guided editor for device types supported by the device factory."""

    def __init__(
        self,
        config: dict[str, Any],
        config_path: str | Path,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Configure Hardware")
        self.setMinimumSize(680, 560)
        self.setSizeGripEnabled(True)
        self._original = deepcopy(config)
        self.fields: dict[str, dict[str, Any]] = {}
        self._camera_rows: list[dict[str, Any]] = []
        self._detector_rows: list[dict[str, Any]] = []
        self._excitation_rows: list[dict[str, Any]] = []
        self._profiled_roles = set(config)
        self._dirty_roles: set[str] = set()
        self._profiled_device_types = {
            role: (
                {str(device.get("type")) for device in value if isinstance(device, dict)}
                if isinstance(value, list)
                else {str(value.get("type"))} if isinstance(value, dict) else set()
            )
            for role, value in config.items()
        }
        self._probe_status: dict[str, tuple[bool | None, str]] = {}
        self._probe_status_names: dict[str, str] = {}
        self._probe_signals: list[_ProbeSignals] = []
        self._probe_generations: dict[int, int] = {}

        root = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "Choose the devices connected to this microscope. Test connections "
            "before saving; probes run in the background and do not move stages. "
            "Changes are checked before devices are disconnected and reconnected."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)
        self.hardware_summary = QtWidgets.QLabel()
        self.hardware_summary.setWordWrap(True)
        self.hardware_summary.setStyleSheet(
            "QLabel { background: palette(alternate-base); padding: 8px; border-radius: 4px; }"
        )
        root.addWidget(self.hardware_summary)

        self.tabs = QtWidgets.QTabWidget()
        root.addWidget(self.tabs, 1)

        self._build_stage_tab()
        self._build_focus_tab()
        self._build_camera_tab()
        self._build_light_tab()
        self._build_filter_tab()
        self._build_detectors_tab()
        self._build_excitation_tab()

        path_row = QtWidgets.QHBoxLayout()
        path_row.addWidget(QtWidgets.QLabel("Profile file:"))
        self.path_edit = QtWidgets.QLineEdit(str(config_path))
        self.path_edit.setToolTip("Where this hardware profile will be saved.")
        path_row.addWidget(self.path_edit, 1)
        browse = QtWidgets.QPushButton("Browse…")
        browse.clicked.connect(self._browse_profile)
        path_row.addWidget(browse)
        root.addLayout(path_row)

        self.validation_label = QtWidgets.QLabel()
        self.validation_label.setStyleSheet("color: #b00020;")
        self.validation_label.setWordWrap(True)
        root.addWidget(self.validation_label)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Save
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        self.save_button = buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Save)
        self.save_button.setText("Save && Connect")
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self._populate(config)
        self._update_driver_notes()
        self._add_fixed_probe_controls()
        self._refresh_hardware_summary()

    @staticmethod
    def _number(
        value: Any = 0.0,
        *,
        minimum: float = -1_000_000_000_000.0,
        maximum: float = 1_000_000_000_000.0,
        decimals: int = 6,
    ) -> QtWidgets.QDoubleSpinBox:
        widget = QtWidgets.QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setDecimals(decimals)
        widget.setValue(float(value if value is not None else 0.0))
        return widget

    @staticmethod
    def _integer(value: Any = 0, minimum: int = 0, maximum: int = 2_147_483_647):
        widget = QtWidgets.QSpinBox()
        widget.setRange(minimum, maximum)
        widget.setValue(int(value if value is not None else 0))
        return widget

    @staticmethod
    def _text(value: Any = "") -> QtWidgets.QLineEdit:
        return QtWidgets.QLineEdit("" if value is None else str(value))

    @staticmethod
    def _combo(options: list[str], value: Any) -> QtWidgets.QComboBox:
        widget = QtWidgets.QComboBox()
        widget.addItems(options)
        text = str(value or options[0])
        if widget.findText(text) < 0:
            widget.addItem(text)
        widget.setCurrentText(text)
        return widget

    @classmethod
    def _registered_fields(
        cls,
        role: str,
        device_type: str,
        source: dict[str, Any],
        form: QtWidgets.QFormLayout,
    ) -> dict[str, tuple[DeviceField, QtWidgets.QWidget]]:
        registration = get_device_type(role, device_type)
        if registration is None:
            return {}
        widgets = {}
        for field in registration.fields:
            value = source.get(field.key, field.default)
            if field.kind == "serial":
                widget = cls._port(value)
            elif field.kind == "number":
                if value in (None, ""):
                    value = 0.0
                widget = cls._number(
                    value, minimum=field.minimum, maximum=field.maximum,
                    decimals=field.decimals,
                )
            elif field.kind == "integer":
                if value in (None, ""):
                    value = 0
                widget = cls._integer(
                    value,
                    max(-2_147_483_648, int(field.minimum)),
                    min(2_147_483_647, int(field.maximum)),
                )
            elif field.kind == "boolean":
                widget = QtWidgets.QCheckBox()
                widget.setChecked(bool(value))
            elif field.kind == "choice":
                widget = cls._combo(list(field.choices), value)
            else:
                widget = cls._text(value)
            form.addRow(field.label + (":" if not field.label.endswith(":") else ""), widget)
            widgets[field.key] = (field, widget)
        return widgets

    @staticmethod
    def _read_registered_fields(
        fields: dict[str, tuple[DeviceField, QtWidgets.QWidget]],
        *,
        validate_required: bool = True,
    ) -> dict[str, Any]:
        values = {}
        for key, (field, widget) in fields.items():
            if field.kind == "serial":
                value = widget.currentText().strip()
            elif field.kind == "number":
                value = widget.value()
            elif field.kind == "integer":
                value = widget.value()
            elif field.kind == "boolean":
                value = widget.isChecked()
            elif field.kind == "choice":
                value = widget.currentText()
            else:
                value = widget.text().strip()
            if validate_required and field.required and (value == "" or value is None):
                raise ValueError(f"{field.label.rstrip(':')} is required.")
            values[key] = value
        return values

    @staticmethod
    def _show_registered_fields(
        fields: dict[str, tuple[DeviceField, QtWidgets.QWidget]],
        form: QtWidgets.QFormLayout,
        visible: bool,
    ) -> None:
        for _, widget in fields.values():
            HardwareConfigDialog._set_form_row_visible(form, widget, visible)

    @staticmethod
    def _registered_choices(role: str, builtins: list[str]) -> list[str]:
        return builtins + [
            registration.device_type
            for registration in registered_device_types(role)
        ]

    @classmethod
    def _device_type_combo(
        cls, role: str, builtins: list[str], current: Any
    ) -> QtWidgets.QComboBox:
        combo = cls._combo(cls._registered_choices(role, builtins), current)
        for registration in registered_device_types(role):
            index = combo.findText(registration.device_type)
            combo.setItemText(index, registration.label)
            combo.setItemData(index, registration.device_type)
            if registration.description:
                combo.setItemData(
                    index, registration.description, QtCore.Qt.ItemDataRole.ToolTipRole
                )
        return combo

    @staticmethod
    def _selected_device_type(combo: QtWidgets.QComboBox) -> str:
        return str(combo.currentData() or combo.currentText())

    @staticmethod
    def _port(value: Any = None) -> QtWidgets.QComboBox:
        widget = QtWidgets.QComboBox()
        widget.setEditable(True)
        ports = _serial_ports()
        widget.addItems(ports)
        selected = value if value is not None else (ports[0] if ports else "")
        widget.setCurrentText(str(selected))
        widget.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
        return widget

    @staticmethod
    def _optional_number(value: Any, label: str = "Set") -> QtWidgets.QWidget:
        container = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        check = QtWidgets.QCheckBox(label)
        check.setChecked(value is not None)
        spin = HardwareConfigDialog._number(value)
        spin.setEnabled(value is not None)
        check.toggled.connect(spin.setEnabled)
        row.addWidget(check)
        row.addWidget(spin, 1)
        container._check = check
        container._spin = spin
        return container

    @staticmethod
    def _optional_value(widget: QtWidgets.QWidget) -> float | None:
        return float(widget._spin.value()) if widget._check.isChecked() else None

    @staticmethod
    def _page(title: str, description: str) -> tuple[QtWidgets.QWidget, QtWidgets.QFormLayout]:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        note = QtWidgets.QLabel(description)
        note.setWordWrap(True)
        note.setStyleSheet("color: #555;")
        layout.addWidget(note)
        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        layout.addLayout(form)
        layout.addStretch(1)
        page.setProperty("page_title", title)
        return page, form

    def _add_page(self, page: QtWidgets.QWidget) -> None:
        title = page.property("page_title")
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setWidget(page)
        self.tabs.addTab(scroll, title)

    def _build_stage_tab(self) -> None:
        page, form = self._page(
            "XY Stage",
            "The Standa stage driver uses separate serial ports for X and Y. "
            "Keep travel limits unset until you know the calibrated safe range.",
        )
        fields: dict[str, Any] = {}
        fields["_form"] = form
        stage_config = self._original.get("stage", {})
        fields["type"] = self._device_type_combo(
            "stage", ["simulated", "StandaStageXY"],
            stage_config.get("type", "simulated"),
        )
        form.addRow("Stage type:", fields["type"])
        fields["com_x"] = self._port("")
        fields["com_y"] = self._port("")
        form.addRow("X motor port:", fields["com_x"])
        form.addRow("Y motor port:", fields["com_y"])

        scaling = QtWidgets.QGroupBox("Calibration")
        scaling_form = QtWidgets.QFormLayout(scaling)
        for key, label, default in (
            ("x_scale", "X scale", 1.0), ("x_offset", "X offset", 0.0),
            ("y_scale", "Y scale", 1.0), ("y_offset", "Y offset", 0.0),
        ):
            fields[key] = self._number(default)
            scaling_form.addRow(f"{label}:", fields[key])
        form.addRow(scaling)

        ranges = QtWidgets.QGroupBox("Optional travel limits")
        range_form = QtWidgets.QFormLayout(ranges)
        for key in ("x_min", "x_max", "y_min", "y_max"):
            fields[key] = self._optional_number(None)
            range_form.addRow(f"{key.replace('_', ' ').upper()}:", fields[key])
        form.addRow(ranges)

        motors = QtWidgets.QGroupBox("Optional motor tuning (Standa)")
        motor_form = QtWidgets.QFormLayout(motors)
        for axis in ("x", "y"):
            for setting in ("max_velocity", "max_acceleration", "max_deceleration"):
                key = f"{axis}_{setting}"
                fields[key] = self._optional_number(None)
                motor_form.addRow(f"{axis.upper()} {setting.replace('_', ' ')}:", fields[key])
        fields["_motor_group"] = motors
        form.addRow(motors)
        custom_fields = {}
        for registration in registered_device_types("stage"):
            custom_fields[registration.device_type] = self._registered_fields(
                "stage", registration.device_type, stage_config, form
            )
        fields["_custom_fields"] = custom_fields
        self.fields["stage"] = fields
        self._add_page(page)

    def _build_focus_tab(self) -> None:
        description = (
            "Choose and configure the focus device."
            if registered_device_types("focus")
            else "Only the simulated focus device is currently available in the device factory. "
            "A real focus controller needs a driver before it can be selected here."
        )
        page, form = self._page(
            "Focus",
            description,
        )
        focus_config = self._original.get("focus", {})
        fields: dict[str, Any] = {
            "type": self._device_type_combo(
                "focus", ["simulated"],
                focus_config.get("type", "simulated"),
            ),
            "scale": self._number(1.0),
            "offset": self._number(0.0),
            "z_min": self._optional_number(None),
            "z_max": self._optional_number(None),
        }
        form.addRow("Focus type:", fields["type"])
        form.addRow("Scale:", fields["scale"])
        form.addRow("Offset:", fields["offset"])
        form.addRow("Z minimum:", fields["z_min"])
        form.addRow("Z maximum:", fields["z_max"])
        fields["_form"] = form
        fields["_custom_fields"] = {
            registration.device_type: self._registered_fields(
                "focus", registration.device_type, focus_config, form
            )
            for registration in registered_device_types("focus")
        }
        self.fields["focus"] = fields
        focus_type = self._selected_device_type(fields["type"])
        self._show_registered_fields(
            fields["_custom_fields"].get(focus_type, {}),
            form, focus_type != "simulated",
        )
        fields["type"].currentIndexChanged.connect(
            lambda _index: self._update_custom_form_fields(
                fields, self._selected_device_type(fields["type"])
            )
        )
        self._add_page(page)

    def _build_simulated_page(self, key: str, title: str, description: str) -> None:
        page, form = self._page(title, description)
        block = self._original.get(key, {})
        device_type = block.get("type", "simulated")
        fields: dict[str, Any] = {
            "type": (
                self._camera_type_combo(block)
                if key == "camera"
                else self._device_type_combo(key, ["simulated"], device_type)
            )
        }
        form.addRow(f"{title} type:", fields["type"])
        if key == "camera":
            refresh_row = QtWidgets.QWidget()
            refresh_layout = QtWidgets.QHBoxLayout(refresh_row)
            refresh_layout.setContentsMargins(0, 0, 0, 0)
            fields["_refresh_button"] = QtWidgets.QPushButton("Refresh cameras")
            fields["_camera_list_status"] = QtWidgets.QLabel()
            refresh_layout.addWidget(fields["_refresh_button"])
            refresh_layout.addWidget(fields["_camera_list_status"], 1)
            form.addRow("Available cameras:", refresh_row)
            fields["_camera_list_status"].setText(
                f"Could not list cameras: {self._camera_discovery_error}"
                if self._camera_discovery_error
                else (
                    f"{self._camera_discovery_count} camera"
                    f"{'s' if self._camera_discovery_count != 1 else ''} detected"
                )
            )
            fields["_refresh_button"].clicked.connect(
                lambda _checked=False, controls=fields:
                self._refresh_camera_choices(controls)
            )
        if key == "light":
            fields["scale"] = self._number(1.0)
            fields["offset"] = self._number(0.0)
            form.addRow("Scale:", fields["scale"])
            form.addRow("Offset:", fields["offset"])
        fields["_form"] = form
        fields["_custom_fields"] = {
            registration.device_type: self._registered_fields(
                key, registration.device_type, block, form
            )
            for registration in registered_device_types(key)
        }
        self.fields[key] = fields
        selected_type = self._selected_device_type(fields["type"])
        self._update_custom_form_fields(fields, selected_type)
        fields["type"].currentIndexChanged.connect(
            lambda _index, controls=fields: self._update_custom_form_fields(
                controls, self._selected_device_type(controls["type"])
            )
        )
        self._add_page(page)

    def _update_custom_form_fields(self, fields: dict[str, Any], device_type: str) -> None:
        self._show_registered_fields(
            fields["_custom_fields"].get(device_type, {}),
            fields["_form"],
            device_type != "simulated",
        )

    def _camera_type_combo(self, config: dict[str, Any]) -> QtWidgets.QComboBox:
        combo = QtWidgets.QComboBox()
        combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        combo.setMinimumContentsLength(32)
        combo.addItem("Simulated camera", "simulated")
        try:
            cameras = enumerate_cameras()
            self._camera_discovery_error = None
            self._camera_discovery_count = len(cameras)
        except Exception as exc:
            cameras = ()
            self._camera_discovery_error = str(exc)
            self._camera_discovery_count = 0
        for camera in cameras:
            combo.addItem(camera.label, "WebcamCamera")
            item_index = combo.count() - 1
            combo.setItemData(
                item_index, camera.label, QtCore.Qt.ItemDataRole.ToolTipRole
            )
            combo.setItemData(item_index, camera.index, CAMERA_INDEX_ROLE)
            combo.setItemData(item_index, camera.device_id, CAMERA_DEVICE_ID_ROLE)
            combo.setItemData(item_index, camera.description, CAMERA_NAME_ROLE)
        for registration in registered_device_types("camera"):
            combo.addItem(registration.label, registration.device_type)
            if registration.description:
                combo.setItemData(
                    combo.count() - 1,
                    registration.description,
                    QtCore.Qt.ItemDataRole.ToolTipRole,
                )

        selected_index = -1
        if config.get("type") == "WebcamCamera":
            saved_device_id = config.get("device_id")
            if saved_device_id:
                for index in range(combo.count()):
                    if combo.itemData(index, CAMERA_DEVICE_ID_ROLE) == saved_device_id:
                        selected_index = index
                        break
            if selected_index < 0 and not saved_device_id:
                saved_index = config.get("index")
                if isinstance(saved_index, int):
                    for index in range(combo.count()):
                        if (
                            combo.itemData(index) == "WebcamCamera"
                            and combo.itemData(index, CAMERA_INDEX_ROLE) == saved_index
                        ):
                            selected_index = index
                            break
            if selected_index < 0:
                name = config.get("camera_name") or "Previously selected camera"
                combo.addItem(f"{name} (not currently detected)", "WebcamCamera")
                selected_index = combo.count() - 1
                combo.setItemData(selected_index, int(config.get("index", 0)), CAMERA_INDEX_ROLE)
                combo.setItemData(selected_index, saved_device_id or "", CAMERA_DEVICE_ID_ROLE)
                combo.setItemData(selected_index, name, CAMERA_NAME_ROLE)
                item = combo.model().item(selected_index)
                if item is not None:
                    item.setEnabled(False)
        elif config.get("type") not in (None, "simulated"):
            selected_index = combo.findData(config.get("type"))
            if selected_index < 0:
                combo.addItem(str(config["type"]), str(config["type"]))
                selected_index = combo.count() - 1

        combo.setCurrentIndex(selected_index if selected_index >= 0 else 0)
        return combo

    def _refresh_camera_choices(self, fields: dict[str, Any]) -> None:
        combo = fields["type"]
        combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        combo.setMinimumContentsLength(32)
        current_type = self._selected_device_type(combo)
        current_config = {
            "type": current_type,
            "index": combo.currentData(CAMERA_INDEX_ROLE),
            "device_id": combo.currentData(CAMERA_DEVICE_ID_ROLE),
            "camera_name": combo.currentData(CAMERA_NAME_ROLE),
        }
        if current_type != "WebcamCamera":
            current_config = {"type": current_type}
        try:
            cameras = enumerate_cameras()
        except Exception as exc:
            fields["_camera_list_status"].setText(f"Could not list cameras: {exc}")
            return

        self._replace_camera_options(combo, cameras, current_config)
        self._camera_discovery_count = len(cameras)
        fields["_camera_list_status"].setText(
            f"{len(cameras)} camera{'s' if len(cameras) != 1 else ''} detected"
        )
        self._refresh_hardware_summary()

    def _replace_camera_options(
        self,
        combo: QtWidgets.QComboBox,
        cameras: tuple[CameraInfo, ...],
        config: dict[str, Any],
    ) -> None:
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItem("Simulated camera", "simulated")
            for camera in cameras:
                combo.addItem(camera.label, "WebcamCamera")
                item_index = combo.count() - 1
                combo.setItemData(
                    item_index, camera.label, QtCore.Qt.ItemDataRole.ToolTipRole
                )
                combo.setItemData(item_index, camera.index, CAMERA_INDEX_ROLE)
                combo.setItemData(item_index, camera.device_id, CAMERA_DEVICE_ID_ROLE)
                combo.setItemData(item_index, camera.description, CAMERA_NAME_ROLE)
            for registration in registered_device_types("camera"):
                combo.addItem(registration.label, registration.device_type)
            target_index = -1
            if config.get("type") == "WebcamCamera":
                for index in range(combo.count()):
                    if (
                        combo.itemData(index, CAMERA_DEVICE_ID_ROLE)
                        and combo.itemData(index, CAMERA_DEVICE_ID_ROLE)
                        == config.get("device_id")
                    ) or (
                        not config.get("device_id")
                        and combo.itemData(index) == "WebcamCamera"
                        and combo.itemData(index, CAMERA_INDEX_ROLE) == config.get("index")
                    ):
                        target_index = index
                        break
                if target_index < 0:
                    name = config.get("camera_name") or "Previously selected camera"
                    combo.addItem(f"{name} (not currently detected)", "WebcamCamera")
                    target_index = combo.count() - 1
                    combo.setItemData(target_index, config.get("index", 0), CAMERA_INDEX_ROLE)
                    combo.setItemData(target_index, config.get("device_id") or "", CAMERA_DEVICE_ID_ROLE)
                    combo.setItemData(target_index, name, CAMERA_NAME_ROLE)
                    item = combo.model().item(target_index)
                    if item is not None:
                        item.setEnabled(False)
            elif config.get("type") not in (None, "simulated"):
                target_index = combo.findData(config.get("type"))
                if target_index < 0:
                    combo.addItem(str(config["type"]), str(config["type"]))
                    target_index = combo.count() - 1
            combo.setCurrentIndex(target_index if target_index >= 0 else 0)
        finally:
            combo.blockSignals(False)

    def _build_camera_tab(self) -> None:
        page, form = self._page(
            "Camera",
            "Add every camera connected to this microscope. Multi View captures "
            "an image from each configured camera at every scan position.",
        )
        self.camera_container = QtWidgets.QWidget()
        self.camera_layout = QtWidgets.QVBoxLayout(self.camera_container)
        self.camera_layout.setContentsMargins(0, 0, 0, 0)
        form.addRow(self.camera_container)
        self.add_camera_button = QtWidgets.QPushButton("Add camera")
        form.addRow(self.add_camera_button)
        self.add_camera_button.clicked.connect(
            lambda: self._add_camera_row({"type": "simulated"})
        )

        camera_config = self._original.get("camera", {"type": "simulated"})
        camera_configs = (
            camera_config if isinstance(camera_config, list) else [camera_config]
        )
        camera_configs = [
            item for item in camera_configs if isinstance(item, dict)
        ] or [{"type": "simulated"}]
        for config in camera_configs:
            self._add_camera_row(config)
        self._add_page(page)

    def _add_camera_row(self, config: dict[str, Any]) -> dict[str, Any]:
        row_widget = QtWidgets.QGroupBox(f"Camera {len(self._camera_rows) + 1}")
        row_layout = QtWidgets.QVBoxLayout(row_widget)
        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        row_layout.addLayout(form)

        camera_type_combo = self._camera_type_combo(config)
        default_name = (
            config.get("display_name")
            or config.get("camera_name")
            or f"Camera {len(self._camera_rows) + 1}"
        )
        fields: dict[str, Any] = {
            "type": camera_type_combo,
            "display_name": self._text(default_name),
            "_display_name_customized": "display_name" in config,
            "_form": form,
            "_original": deepcopy(config),
            "_row_widget": row_widget,
        }
        form.addRow("Display name:", fields["display_name"])
        form.addRow("Camera type:", fields["type"])

        refresh_row = QtWidgets.QWidget()
        refresh_layout = QtWidgets.QHBoxLayout(refresh_row)
        refresh_layout.setContentsMargins(0, 0, 0, 0)
        fields["_refresh_button"] = QtWidgets.QPushButton("Refresh cameras")
        fields["_camera_list_status"] = QtWidgets.QLabel()
        fields["_camera_list_status"].setWordWrap(True)
        refresh_layout.addWidget(fields["_refresh_button"])
        refresh_layout.addWidget(fields["_camera_list_status"], 1)
        form.addRow("Available cameras:", refresh_row)
        fields["_camera_list_status"].setText(
            f"Could not list cameras: {self._camera_discovery_error}"
            if self._camera_discovery_error
            else (
                f"{self._camera_discovery_count} camera"
                f"{'s' if self._camera_discovery_count != 1 else ''} detected"
            )
        )
        fields["_refresh_button"].clicked.connect(
            lambda _checked=False, controls=fields:
            self._refresh_camera_choices(controls)
        )
        fields["_custom_fields"] = {
            registration.device_type: self._registered_fields(
                "camera", registration.device_type, config, form
            )
            for registration in registered_device_types("camera")
        }

        self._camera_rows.append(fields)
        self.camera_layout.addWidget(row_widget)
        controls = QtWidgets.QHBoxLayout()
        controls.addStretch(1)
        remove_button = QtWidgets.QPushButton("Remove camera")
        remove_button.setEnabled(len(self._camera_rows) > 1)
        controls.addWidget(remove_button)
        row_layout.addLayout(controls)
        fields["_remove_button"] = remove_button
        remove_button.clicked.connect(
            lambda _checked=False, camera_fields=fields:
            self._remove_camera_row(camera_fields)
        )
        for camera_row in self._camera_rows:
            camera_row["_remove_button"].setEnabled(len(self._camera_rows) > 1)

        self._add_probe_controls("camera", form, fields)
        self._watch_configuration_fields("camera", fields)
        fields["display_name"].textEdited.connect(
            lambda _text, camera_fields=fields:
            camera_fields.__setitem__("_display_name_customized", True)
        )
        self._update_custom_form_fields(fields, self._selected_device_type(fields["type"]))
        fields["type"].currentIndexChanged.connect(
            lambda _index, camera_fields=fields:
            self._set_default_camera_display_name(camera_fields)
        )
        fields["type"].currentIndexChanged.connect(
            lambda _index, camera_fields=fields:
            self._update_custom_form_fields(
                camera_fields, self._selected_device_type(camera_fields["type"])
            )
        )
        fields["type"].currentIndexChanged.connect(
            lambda _index, camera_fields=fields:
            self._update_camera_row_added_status(camera_fields)
        )
        if len(self._camera_rows) == 1:
            self.fields["camera"] = fields
        self._update_camera_row_added_status(fields)
        if all(role in self.fields for role in ("stage", "focus", "light", "filter_wheel")):
            self._refresh_hardware_summary()
        return fields

    def _set_default_camera_display_name(self, fields: dict[str, Any]) -> None:
        if fields["_display_name_customized"]:
            return
        device_type = self._selected_device_type(fields["type"])
        if device_type == "WebcamCamera":
            name = fields["type"].currentData(CAMERA_NAME_ROLE)
            if not name:
                name = fields["type"].currentText()
        else:
            registration = get_device_type("camera", device_type)
            name = registration.label if registration is not None else None
        if not name:
            index = next(
                index for index, row in enumerate(self._camera_rows)
                if row is fields
            )
            name = f"Camera {index + 1}"
        fields["display_name"].setText(str(name))

    def _remove_camera_row(self, fields: dict[str, Any]) -> None:
        if len(self._camera_rows) <= 1:
            return
        self._camera_rows.remove(fields)
        fields["_row_widget"].deleteLater()
        for index, row in enumerate(self._camera_rows, start=1):
            row["_row_widget"].setTitle(f"Camera {index}")
            row["_remove_button"].setEnabled(len(self._camera_rows) > 1)
        self.fields["camera"] = self._camera_rows[0]
        self._update_fixed_added_status("camera")
        self._refresh_hardware_summary()

    def _update_camera_row_added_status(self, fields: dict[str, Any]) -> None:
        config = self._section_from_widgets("camera", fields)
        device_type = str(config.get("type", "simulated"))
        profiled = self._camera_is_profiled(config)
        state = "in current profile" if profiled else "pending save"
        fields["_status_label"].setText(
            f"{state} · {self._device_label('camera', device_type)}"
        )

    def _camera_is_profiled(self, config: dict[str, Any]) -> bool:
        for profiled in self._profiled_camera_configs():
            if profiled.get("type") != config.get("type"):
                continue
            if config.get("type") == "WebcamCamera":
                saved_name = profiled.get("display_name", profiled.get("camera_name"))
                if config.get("device_id") or profiled.get("device_id"):
                    if config.get("device_id") == profiled.get("device_id"):
                        return saved_name is None or saved_name == config.get("display_name")
                elif config.get("index", 0) == profiled.get("index", 0):
                    return saved_name is None or saved_name == config.get("display_name")
            elif all(
                profiled.get(key) == value
                for key, value in config.items()
                if key != "type" and key in profiled
            ):
                return True
        return False

    def _profiled_camera_configs(self) -> list[dict[str, Any]]:
        configs = self._original.get("camera", {})
        if isinstance(configs, dict):
            return [configs]
        if isinstance(configs, list):
            return [config for config in configs if isinstance(config, dict)]
        return []

    def _build_light_tab(self) -> None:
        self._build_simulated_page(
            "light", "Light Source",
            "Choose and configure the light source."
            if registered_device_types("light")
            else "Only the simulated light source is currently available in the device factory.",
        )

    def _build_filter_tab(self) -> None:
        self._build_simulated_page(
            "filter_wheel", "Filter Wheel",
            "Choose and configure the filter wheel."
            if registered_device_types("filter_wheel")
            else "Only the simulated filter wheel is currently available in the device factory.",
        )

    def _add_fixed_probe_controls(self) -> None:
        for role in ("stage", "focus", "light", "filter_wheel"):
            self._add_probe_controls(role, self.fields[role]["_form"], self.fields[role])
            self._update_fixed_added_status(role)
            fields = self.fields[role]
            self._watch_configuration_fields(role, fields)
            fields["type"].currentIndexChanged.connect(
                lambda _index, device_role=role: self._update_fixed_added_status(device_role)
            )
            fields["type"].currentIndexChanged.connect(
                lambda _index: self._refresh_hardware_summary()
            )

    def _update_fixed_added_status(self, role: str) -> None:
        fields = self.fields[role]
        if role == "camera":
            self._update_camera_row_added_status(fields)
            return
        device_type = self._selected_device_type(fields["type"])
        if device_type in self._profiled_device_types.get(role, set()):
            state = "changes pending save" if role in self._dirty_roles else "in current profile"
            status = f"{state} · {self._device_label(role, device_type)}"
        elif device_type == "simulated":
            status = "Not added · simulation default"
        else:
            status = f"Pending save · {self._device_label(role, device_type)}"
        fields["_status_label"].setText(status)
        fields["_status_label"].setStyleSheet(
            "color: #18753c;" if (
                device_type in self._profiled_device_types.get(role, set())
                and role not in self._dirty_roles
            )
            else "color: #805500;" if device_type != "simulated" else "color: #666;"
        )

    def _update_row_added_status(self, row: dict[str, Any]) -> None:
        role = "detector" if row in self._detector_rows or "baudrate" in row else "excitation"
        device_type = self._selected_device_type(row["type"])
        if row.get("_profiled") and device_type == row.get("_original_type"):
            state = "Changes pending save" if row.get("_dirty") else "In current profile"
            status = f"{state} · {self._device_label(role, device_type)}"
            color = "#18753c"
        elif device_type == "simulated":
            status = "New simulated device · pending save"
            color = "#666"
        else:
            status = f"New device · pending save · {self._device_label(role, device_type)}"
            color = "#805500"
        row["_status_label"].setText(status)
        row["_status_label"].setStyleSheet(f"color: {color};")

    def _add_probe_controls(
        self, role: str, form: QtWidgets.QFormLayout, fields: dict[str, Any]
    ) -> None:
        row = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        button = QtWidgets.QPushButton("Test connection")
        status = QtWidgets.QLabel(
            "Added to this profile" if role in self._profiled_roles
            else "Not in profile yet"
        )
        status.setWordWrap(True)
        layout.addWidget(button)
        layout.addWidget(status, 1)
        form.addRow("Device status:", row)
        button.clicked.connect(
            lambda _checked=False, device_role=role, controls=fields, btn=button, label=status:
            self._start_probe(device_role, controls, btn, label)
        )
        fields["_probe_button"] = button
        fields["_status_label"] = status
        fields["_test_row"] = row
        status.setProperty("probe_key", f"{role}:{id(status)}")
        status.setProperty("probe_label", role.title())

    def _refresh_hardware_summary(self) -> None:
        entries = []
        role_labels = {
            "stage": "XY stage", "focus": "Focus",
            "light": "Light", "filter_wheel": "Filter wheel",
        }
        for role, label in role_labels.items():
            config = self._section_from_widgets(role)
            device_type = str(config.get("type", "simulated"))
            if device_type != "simulated":
                added = (
                    "in profile" if device_type in self._profiled_device_types.get(role, set())
                    else "pending save"
                )
                if role in self._dirty_roles:
                    added = "changes pending save"
                entries.append(
                    f"{label}: {self._device_label(role, device_type)} ({added})"
                )
        for index, config in enumerate(self._camera_configs_from_rows(), start=1):
            device_type = str(config.get("type", "simulated"))
            if device_type != "simulated":
                name = config.get("display_name") or config.get("camera_name") or (
                    "Camera" if len(self._camera_rows) == 1 else f"Camera {index}"
                )
                added = "in profile" if self._camera_is_profiled(config) else "pending save"
                entries.append(
                    f"{name}: {self._device_label('camera', device_type)} ({added})"
                )
        for index, config in enumerate(self._sections_from_rows("detector")):
            device_type = str(config.get("type", "simulated"))
            if device_type != "simulated":
                entries.append(
                    f"Detector {config.get('name') or index + 1}: "
                    f"{self._device_label('detector', device_type)} "
                    f"({'changes pending save' if self._detector_rows[index].get('_profiled') and self._detector_rows[index].get('_dirty') else 'in profile' if self._detector_rows[index].get('_profiled') and device_type == self._detector_rows[index].get('_original_type') else 'pending save'})"
                )
        for index, config in enumerate(self._sections_from_rows("excitation")):
            device_type = str(config.get("type", "simulated"))
            if device_type != "simulated":
                entries.append(
                    f"Excitation {config.get('name') or index + 1}: "
                    f"{self._device_label('excitation', device_type)} "
                    f"({'changes pending save' if self._excitation_rows[index].get('_profiled') and self._excitation_rows[index].get('_dirty') else 'in profile' if self._excitation_rows[index].get('_profiled') and device_type == self._excitation_rows[index].get('_original_type') else 'pending save'})"
                )
        if not entries:
            entries.append("No physical hardware selected (simulation profile).")

        tested = []
        for name, (success, _message) in self._probe_status.items():
            result = "responsive" if success is True else "not responsive" if success is False else "skipped"
            status_name = self._probe_status_names.get(name, name)
            tested.append(f"{status_name}: {result}")
        text = "Selected hardware: " + "; ".join(entries)
        if tested:
            text += "\nConnection checks: " + "; ".join(tested)
        self.hardware_summary.setText(text)

    def _probe_name(self, role: str, config: dict[str, Any], index: int | None = None) -> str:
        if role == "detector":
            return f"Detector {config.get('name') or (index or 0) + 1}"
        if role == "excitation":
            return f"Excitation {config.get('name') or (index or 0) + 1}"
        return {
            "stage": "XY stage",
            "focus": "Focus",
            "camera": "Camera",
            "light": "Light",
            "filter_wheel": "Filter wheel",
        }.get(role, role)

    def _watch_configuration_fields(self, role: str, fields: dict[str, Any]) -> None:
        form = fields.get("_form")
        if form is None:
            return
        for widget in form.parentWidget().findChildren(QtWidgets.QWidget):
            if isinstance(widget, QtWidgets.QComboBox):
                widget.currentTextChanged.connect(
                    lambda _value, device_role=role, controls=fields:
                    self._on_configuration_changed(device_role, controls)
                )
            elif isinstance(widget, QtWidgets.QLineEdit):
                widget.textChanged.connect(
                    lambda _value, device_role=role, controls=fields:
                    self._on_configuration_changed(device_role, controls)
                )
            elif isinstance(widget, (QtWidgets.QDoubleSpinBox, QtWidgets.QSpinBox)):
                widget.valueChanged.connect(
                    lambda _value, device_role=role, controls=fields:
                    self._on_configuration_changed(device_role, controls)
                )
            elif isinstance(widget, QtWidgets.QCheckBox):
                widget.toggled.connect(
                    lambda _value, device_role=role, controls=fields:
                    self._on_configuration_changed(device_role, controls)
                )

    def _on_configuration_changed(self, role: str, fields: dict[str, Any]) -> None:
        status = fields.get("_status_label")
        if status is not None:
            generation_key = id(status)
            self._probe_generations[generation_key] = (
                self._probe_generations.get(generation_key, 0) + 1
            )
            probe_key = status.property("probe_key")
            if probe_key:
                self._probe_status.pop(probe_key, None)
                self._probe_status_names.pop(probe_key, None)
            status.setProperty("profile_label", None)
            if role in {"detector", "excitation"}:
                fields["_dirty"] = True
                self._update_row_added_status(fields)
            elif role == "camera":
                self._dirty_roles.add(role)
                self._update_camera_row_added_status(fields)
            else:
                self._dirty_roles.add(role)
                self._update_fixed_added_status(role)
        self._refresh_hardware_summary()

    @staticmethod
    def _device_label(role: str, device_type: str) -> str:
        registration = get_device_type(role, device_type)
        return registration.label if registration is not None else device_type

    def _section_from_widgets(
        self, role: str, fields: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        fields = fields or self.fields[role]
        device_type = self._selected_device_type(fields["type"])
        if role == "stage":
            result = {"type": device_type}
            if device_type in fields["_custom_fields"]:
                result.update(self._read_registered_fields(
                    fields["_custom_fields"][device_type], validate_required=False
                ))
            elif device_type == "StandaStageXY":
                result.update(
                    com_x=fields["com_x"].currentText().strip(),
                    com_y=fields["com_y"].currentText().strip(),
                )
                motors = {}
                for axis in ("x", "y"):
                    motors[axis] = {}
                    for setting in ("max_velocity", "max_acceleration", "max_deceleration"):
                        value = self._optional_value(fields[f"{axis}_{setting}"])
                        if value is not None:
                            motors[axis][setting] = value
                result["motors"] = motors
            return result
        if role == "focus":
            result = {"type": device_type}
        elif role == "light":
            result = {"type": device_type}
            if device_type == "simulated":
                result["scaling"] = {
                    "scale": fields["scale"].value(),
                    "offset": fields["offset"].value(),
                }
        else:
            result = {"type": device_type}
        if role == "camera":
            result.update({
                key: value for key, value in fields.get("_original", {}).items()
                if key not in {"type", "index", "device_id", "camera_name"}
            })
        if role == "camera" and device_type == "WebcamCamera":
            combo = fields["type"]
            camera_index = combo.currentData(CAMERA_INDEX_ROLE)
            device_id = combo.currentData(CAMERA_DEVICE_ID_ROLE) or None
            result["device_id"] = device_id
            result["camera_name"] = combo.currentData(CAMERA_NAME_ROLE) or combo.currentText()
            if not device_id:
                result["index"] = int(camera_index if camera_index is not None else 0)
        if role == "camera":
            result["display_name"] = fields["display_name"].text().strip()
        if device_type in fields.get("_custom_fields", {}):
            result.update(self._read_registered_fields(
                fields["_custom_fields"][device_type], validate_required=False
            ))
        return result

    def _sections_from_rows(self, role: str) -> list[dict[str, Any]]:
        rows = self._detector_rows if role == "detector" else self._excitation_rows
        result = []
        for row in rows:
            device_type = self._selected_device_type(row["type"])
            config: dict[str, Any] = {
                "type": device_type,
                "name": row["name"].text().strip(),
            }
            if device_type in {"ComPort", "comport", "voltage_comport", "serial_voltage"}:
                config["port"] = row["port"].currentText().strip()
            elif device_type == "Multimeter":
                config["gpib"] = row["gpib"].text().strip()
            elif device_type == "ExcitationDevice":
                config["port"] = row["port"].currentText().strip()
                config["channel"] = row["channel"].value()
            elif device_type in row["_custom_fields"]:
                config.update(self._read_registered_fields(
                    row["_custom_fields"][device_type], validate_required=False
                ))
            result.append(config)
        return result

    def _start_probe(
        self,
        role: str,
        fields: dict[str, Any],
        button: QtWidgets.QPushButton,
        status: QtWidgets.QLabel,
    ) -> None:
        try:
            if role in {"detector", "excitation"}:
                configs = self._sections_from_rows(role)
                device_config = configs[fields["_row_index"]]
            else:
                device_config = self._section_from_widgets(
                    role, fields if role == "camera" else None
                )
            probe_index = fields["_row_index"] if role in {"detector", "excitation"} else None
            status.setObjectName(self._probe_name(role, device_config, probe_index))
            status.setProperty("probe_label", status.objectName())
            if role in {"detector", "excitation"}:
                configured_row = (
                    self._detector_rows[probe_index]
                    if role == "detector"
                    else self._excitation_rows[probe_index]
                )
                is_profiled = (
                    configured_row.get("_profiled")
                    and device_config.get("type") == configured_row.get("_original_type")
                )
                is_dirty = configured_row.get("_dirty", False)
            else:
                is_profiled = device_config.get("type") in self._profiled_device_types.get(role, set())
                is_dirty = role in self._dirty_roles
            status.setProperty(
                "profile_label",
                (
                    "In current profile · changes pending save"
                    if is_profiled and is_dirty
                    else "Added to current profile"
                    if is_profiled
                    else "Pending save to profile"
                ),
            )
            generation_key = id(status)
            generation = self._probe_generations.get(generation_key, 0)
            if device_config.get("type") == "simulated":
                message = "Simulation selected; physical connection test skipped."
                self._show_probe_result(role, button, status, None, message)
                return
            if device_config.get("type") == "StandaStageXY":
                for key in ("com_x", "com_y"):
                    if not device_config.get(key):
                        raise ValueError(f"Select the {key[-1].upper()} stage motor port first.")
            if device_config.get("type") in {
                "ComPort", "comport", "voltage_comport", "serial_voltage",
                "ExcitationDevice",
            } and not device_config.get("port"):
                raise ValueError("Select or enter a serial port first.")
            if device_config.get("type") == "Multimeter" and not device_config.get("gpib"):
                raise ValueError("Enter a GPIB resource first.")
        except (ValueError, IndexError, KeyError) as exc:
            self._show_probe_result(role, button, status, False, str(exc))
            return

        button.setEnabled(False)
        status.setText("Testing connection…")
        status.setStyleSheet("color: #805500;")
        signals = _ProbeSignals(self)
        self._probe_signals.append(signals)

        def finish(success: bool, message: str) -> None:
            button.setEnabled(True)
            if self._probe_generations.get(generation_key, 0) != generation:
                status.setText("Settings changed during test; run the test again.")
                status.setStyleSheet("color: #805500;")
                return
            self._show_probe_result(role, button, status, success, message)
            try:
                self._probe_signals.remove(signals)
            except ValueError:
                pass

        signals.completed.connect(finish, QtCore.Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(_ProbeTask(role, device_config, signals))

    def _show_probe_result(
        self,
        role: str,
        button: QtWidgets.QPushButton,
        status: QtWidgets.QLabel,
        success: bool | None,
        message: str,
    ) -> None:
        profile_label = status.property("profile_label")
        if success is None:
            status.setText(f"{message} · {profile_label}")
            status.setStyleSheet("color: #666;")
        else:
            status.setText(
                ("✓ Responsive · " if success else "✗ Not responsive · ")
                + message + f" · {profile_label}"
            )
            status.setStyleSheet("color: #18753c;" if success else "color: #b00020;")
        button.setEnabled(True)
        self._probe_status[status.property("probe_key") or status.objectName() or role] = (
            success, message
        )
        self._probe_status_names[
            status.property("probe_key") or status.objectName() or role
        ] = status.property("probe_label") or role
        self._refresh_hardware_summary()

    def _build_detectors_tab(self) -> None:
        page, _ = self._page(
            "Detectors",
            "Add one or more detectors. Serial ports can be selected from detected ports "
            "or typed manually.",
        )
        layout = page.layout()
        self.detector_container = QtWidgets.QWidget()
        self.detector_container.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self.detector_layout = QtWidgets.QVBoxLayout(self.detector_container)
        self.detector_layout.setContentsMargins(0, 0, 0, 0)
        layout.insertWidget(1, self.detector_container, 1)
        self.add_detector_button = QtWidgets.QPushButton("Add detector")
        self.add_detector_button.clicked.connect(lambda: self._add_detector({}))
        layout.insertWidget(2, self.add_detector_button)
        self._add_page(page)

    def _build_excitation_tab(self) -> None:
        page, _ = self._page(
            "Excitation",
            "Add simulated channels or serial ExcitationDevice controllers. "
            "Each controller needs a unique name and serial port.",
        )
        layout = page.layout()
        self.excitation_container = QtWidgets.QWidget()
        self.excitation_layout = QtWidgets.QVBoxLayout(self.excitation_container)
        self.excitation_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.excitation_container)
        layout.insertWidget(1, scroll, 1)
        self.add_excitation_button = QtWidgets.QPushButton("Add excitation device")
        self.add_excitation_button.clicked.connect(lambda: self._add_excitation({}))
        layout.insertWidget(2, self.add_excitation_button)
        self._add_page(page)

    def _add_detector(self, config: dict[str, Any]) -> None:
        index = len(self._detector_rows) + 1
        group = QtWidgets.QGroupBox(f"Detector {index}")
        form = QtWidgets.QFormLayout(group)
        row: dict[str, Any] = {}
        row["_original"] = deepcopy(config)
        row["type"] = self._device_type_combo(
            "detector", ["simulated", "ComPort", "Multimeter"],
            config.get("type"),
        )
        row["name"] = self._text(config.get("name", f"detector{index}"))
        form.addRow("Type:", row["type"])
        form.addRow("Display name:", row["name"])

        row["port"] = self._port(config.get("port"))
        row["baudrate"] = self._integer(config.get("baudrate", 460800), 1)
        row["format"] = self._combo(
            ["int24"],
            config.get("format", config.get("sample_format", "int24")),
        )
        row["read_timeout"] = self._number(config.get("read_timeout", 0.1), minimum=0.001)
        row["mode"] = self._combo(
            ["", "volt_dc", "resistance"],
            config.get("mode", ""),
        )
        row["gpib"] = self._text(config.get("gpib", ""))
        row["nplc"] = self._number(config.get("nplc", 1.1), minimum=0.001)
        row["scale"] = self._number(config.get("scale", 1000.0))
        row["offset"] = self._number(config.get("offset", 0.0))
        row["reader_hz"] = self._number(config.get("reader_hz", 40.0), minimum=0.1)
        row["ring_buffer_size"] = self._integer(config.get("ring_buffer_size", 8192), 1)
        row["frame_length"] = self._integer(config.get("frame_length", 10), 1)
        row["frame_header"] = self._text(config.get("frame_header", "0A01"))
        row["frame_trailer"] = self._text(config.get("frame_trailer", "010A"))
        row["overflow_policy"] = self._combo(
            ["overwrite", "reject"], config.get("overflow_policy", "overwrite")
        )
        row["channel_count"] = self._integer(config.get("channel_count", 1), 1)

        for key, label in (
            ("port", "Serial port:"), ("baudrate", "Baud rate:"),
            ("format", "Sample format:"), ("read_timeout", "Read timeout (s):"),
            ("mode", "Measurement mode:"), ("gpib", "GPIB resource:"),
            ("nplc", "Integration (NPLC):"), ("scale", "Scale:"),
            ("offset", "Offset:"), ("reader_hz", "Reader rate (Hz):"),
            ("ring_buffer_size", "Buffer size:"), ("frame_length", "Frame length:"),
            ("frame_header", "Frame header (hex):"), ("frame_trailer", "Frame trailer (hex):"),
            ("overflow_policy", "Buffer overflow:"), ("channel_count", "Channel count:"),
        ):
            form.addRow(label, row[key])
        row["_form"] = form
        row["_custom_fields"] = {
            registration.device_type: self._registered_fields(
                "detector", registration.device_type, config, form
            )
            for registration in registered_device_types("detector")
        }

        remove = QtWidgets.QPushButton("Remove detector")
        remove.clicked.connect(lambda: self._remove_row(row, group, self._detector_rows))
        form.addRow(remove)
        row["group"] = group
        row["_row_index"] = index - 1
        row["_profiled"] = bool(config)
        row["_original_type"] = config.get("type")
        row["_status_label"] = QtWidgets.QLabel()
        row["_status_label"].setWordWrap(True)
        row["_status_label"].setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        row["_status_label"].setProperty(
            "probe_key", f"detector:{id(row['_status_label'])}"
        )
        row["_test_button"] = QtWidgets.QPushButton("Test connection")
        controls = QtWidgets.QWidget()
        controls_layout = QtWidgets.QHBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.addWidget(row["_test_button"])
        controls_layout.addWidget(row["_status_label"], 1)
        form.addRow("Device status:", controls)
        row["_test_button"].clicked.connect(
            lambda _checked=False, controls=row:
            self._start_probe("detector", controls, controls["_test_button"], controls["_status_label"])
        )
        self._update_row_added_status(row)
        self._detector_rows.append(row)
        self.detector_layout.addWidget(group)
        row["type"].currentIndexChanged.connect(
            lambda _value, controls=row: self._update_detector_fields(controls)
        )
        self._update_detector_fields(row)
        row["type"].currentIndexChanged.connect(lambda _index: self._refresh_hardware_summary())
        row["type"].currentIndexChanged.connect(
            lambda _index, controls=row: self._update_row_added_status(controls)
        )
        row["name"].textChanged.connect(lambda _value: self._refresh_hardware_summary())
        self._watch_configuration_fields("detector", row)
        self._refresh_hardware_summary()

    def _update_detector_fields(self, row: dict[str, Any]) -> None:
        device_type = self._selected_device_type(row["type"])
        for key in ("port", "baudrate", "format", "read_timeout", "reader_hz",
                    "ring_buffer_size", "frame_length", "frame_header", "frame_trailer",
                    "overflow_policy", "channel_count"):
            self._set_form_row_visible(
                row["_form"], row[key],
                device_type in {"ComPort", "comport", "voltage_comport", "serial_voltage"},
            )
        for key in ("mode", "gpib", "nplc"):
            self._set_form_row_visible(row["_form"], row[key], device_type == "Multimeter")
        for key in ("scale", "offset"):
            self._set_form_row_visible(row["_form"], row[key], device_type != "Multimeter")
        for registered_type, custom_fields in row["_custom_fields"].items():
            self._show_registered_fields(
                custom_fields, row["_form"], device_type == registered_type
            )

    def _add_excitation(self, config: dict[str, Any]) -> None:
        index = len(self._excitation_rows) + 1
        group = QtWidgets.QGroupBox(f"Excitation device {index}")
        form = QtWidgets.QFormLayout(group)
        row: dict[str, Any] = {
            "type": self._device_type_combo(
                "excitation", ["simulated", "ExcitationDevice"],
                config.get("type", "simulated"),
            ),
            "name": self._text(config.get("name", f"excitation_{index}")),
            "port": self._port(config.get("port")),
            "channel": self._integer(config.get("channel", 0), 0, 255),
            "_original": deepcopy(config),
        }
        form.addRow("Type:", row["type"])
        form.addRow("Name:", row["name"])
        form.addRow("Serial port:", row["port"])
        form.addRow("Channel:", row["channel"])
        row["_form"] = form
        row["_custom_fields"] = {
            registration.device_type: self._registered_fields(
                "excitation", registration.device_type, config, form
            )
            for registration in registered_device_types("excitation")
        }
        remove = QtWidgets.QPushButton("Remove device")
        remove.clicked.connect(lambda: self._remove_row(row, group, self._excitation_rows))
        form.addRow(remove)
        row["group"] = group
        row["_row_index"] = index - 1
        row["_profiled"] = bool(config)
        row["_original_type"] = config.get("type")
        row["_status_label"] = QtWidgets.QLabel()
        row["_status_label"].setWordWrap(True)
        row["_status_label"].setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        row["_status_label"].setProperty(
            "probe_key", f"excitation:{id(row['_status_label'])}"
        )
        row["_test_button"] = QtWidgets.QPushButton("Test connection")
        controls = QtWidgets.QWidget()
        controls_layout = QtWidgets.QHBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.addWidget(row["_test_button"])
        controls_layout.addWidget(row["_status_label"], 1)
        form.addRow("Device status:", controls)
        row["_test_button"].clicked.connect(
            lambda _checked=False, controls=row:
            self._start_probe("excitation", controls, controls["_test_button"], controls["_status_label"])
        )
        self._update_row_added_status(row)
        self._excitation_rows.append(row)
        self.excitation_layout.addWidget(group)
        row["type"].currentIndexChanged.connect(
            lambda _index, controls=row: self._update_excitation_fields(
                controls, self._selected_device_type(controls["type"])
            )
        )
        self._update_excitation_fields(row, self._selected_device_type(row["type"]))
        row["type"].currentIndexChanged.connect(lambda _index: self._refresh_hardware_summary())
        row["type"].currentIndexChanged.connect(
            lambda _index, controls=row: self._update_row_added_status(controls)
        )
        row["name"].textChanged.connect(lambda _value: self._refresh_hardware_summary())
        self._watch_configuration_fields("excitation", row)
        self._refresh_hardware_summary()

    def _update_excitation_fields(self, row: dict[str, Any], device_type: str) -> None:
        is_hardware = device_type == "ExcitationDevice"
        self._set_form_row_visible(row["_form"], row["port"], is_hardware)
        self._set_form_row_visible(row["_form"], row["channel"], is_hardware)
        for registered_type, custom_fields in row["_custom_fields"].items():
            self._show_registered_fields(
                custom_fields, row["_form"], device_type == registered_type
            )

    @staticmethod
    def _set_form_row_visible(
        form: QtWidgets.QFormLayout, widget: QtWidgets.QWidget, visible: bool
    ) -> bool:
        widget.setVisible(visible)
        label = form.labelForField(widget)
        if label is not None:
            label.setVisible(visible)
        return True

    def _remove_row(
        self,
        row: dict[str, Any],
        group: QtWidgets.QGroupBox,
        rows: list[dict[str, Any]],
    ) -> None:
        rows.remove(row)
        group.deleteLater()
        for index, remaining in enumerate(rows):
            remaining["_row_index"] = index
        self._refresh_hardware_summary()

    def _populate(self, config: dict[str, Any]) -> None:
        stage = config.get("stage", {})
        for key in ("com_x", "com_y"):
            self.fields["stage"][key].setCurrentText(str(stage.get(key, "")))
        scaling = stage.get("scaling", {})
        for key in ("x_scale", "x_offset", "y_scale", "y_offset"):
            self.fields["stage"][key].setValue(float(scaling.get(key, 1.0 if key.endswith("scale") else 0.0)))
        ranges = stage.get("range", {})
        for key in ("x_min", "x_max", "y_min", "y_max"):
            self._set_optional(self.fields["stage"][key], ranges.get(key))
        motors = stage.get("motors", {})
        for axis in ("x", "y"):
            settings = motors.get(axis, {}) if isinstance(motors, dict) else {}
            for setting in ("max_velocity", "max_acceleration", "max_deceleration"):
                self._set_optional(
                    self.fields["stage"][f"{axis}_{setting}"],
                    settings.get(setting) if isinstance(settings, dict) else None,
                )

        focus = config.get("focus", {})
        focus_scaling = focus.get("scaling", {})
        for key, default in (("scale", 1.0), ("offset", 0.0)):
            self.fields["focus"][key].setValue(float(focus_scaling.get(key, default)))
        focus_range = focus.get("range", {})
        for key in ("z_min", "z_max"):
            self._set_optional(self.fields["focus"][key], focus_range.get(key))

        for key in ("camera", "light", "filter_wheel"):
            block = config.get(key, {})
            if key == "light":
                scaling = block.get("scaling", {})
                self.fields[key]["scale"].setValue(float(scaling.get("scale", 1.0)))
                self.fields[key]["offset"].setValue(float(scaling.get("offset", 0.0)))

        detector_config = config.get("detector", [])
        if isinstance(detector_config, dict):
            detector_configs = [detector_config]
        elif isinstance(detector_config, list):
            detector_configs = detector_config
        else:
            detector_configs = []
        for detector in detector_configs:
            if isinstance(detector, dict):
                self._add_detector(detector)

        excitation_config = config.get("excitation")
        if isinstance(excitation_config, dict):
            excitation_configs = [excitation_config]
        elif isinstance(excitation_config, list):
            excitation_configs = excitation_config
        else:
            excitation_configs = []
        for excitation in excitation_configs:
            if isinstance(excitation, dict):
                self._add_excitation(excitation)
        if not self._excitation_rows:
            self._add_excitation({"type": "simulated", "name": "excitation"})

    def _camera_configs_from_rows(
        self, *, validate_required: bool = False
    ) -> list[dict[str, Any]]:
        configs = []
        for fields in self._camera_rows:
            config = self._section_from_widgets("camera", fields)
            device_type = config["type"]
            if device_type in fields["_custom_fields"]:
                config.update(self._read_registered_fields(
                    fields["_custom_fields"][device_type],
                    validate_required=validate_required,
                ))
            configs.append(config)
        return configs

    @staticmethod
    def _set_optional(widget: QtWidgets.QWidget, value: Any) -> None:
        check = widget._check
        spin = widget._spin
        check.setChecked(value is not None)
        if value is not None:
            spin.setValue(float(value))

    def _update_driver_notes(self) -> None:
        stage_fields = self.fields["stage"]
        self._update_stage_fields(stage_fields, self._selected_device_type(stage_fields["type"]))
        stage_fields["type"].currentIndexChanged.connect(
            lambda _index: self._update_stage_fields(
                stage_fields, self._selected_device_type(stage_fields["type"])
            )
        )

    def _update_stage_fields(self, fields: dict[str, Any], device_type: str) -> None:
        is_standa = device_type == "StandaStageXY"
        self._set_form_row_visible(fields["_form"], fields["_motor_group"], is_standa)
        for key in ("com_x", "com_y", "x_max_velocity", "x_max_acceleration",
                    "x_max_deceleration", "y_max_velocity", "y_max_acceleration",
                    "y_max_deceleration"):
            self._set_form_row_visible(fields["_form"], fields[key], is_standa)
        for registered_type, custom_fields in fields["_custom_fields"].items():
            self._show_registered_fields(
                custom_fields, fields["_form"], device_type == registered_type
            )

    def device_config(self) -> dict[str, Any]:
        config = deepcopy(self._original)
        stage_fields = self.fields["stage"]
        stage: dict[str, Any] = deepcopy(self._original.get("stage", {}))
        stage.update({
            "type": self._selected_device_type(stage_fields["type"]),
            "scaling": {
                key: stage_fields[key].value()
                for key in ("x_scale", "x_offset", "y_scale", "y_offset")
            },
            "range": {
                key: self._optional_value(stage_fields[key])
                for key in ("x_min", "x_max", "y_min", "y_max")
            },
        })
        if stage["type"] == "StandaStageXY":
            stage["com_x"] = stage_fields["com_x"].currentText().strip()
            stage["com_y"] = stage_fields["com_y"].currentText().strip()
            existing_motors = self._original.get("stage", {}).get("motors", {})
            motors = deepcopy(existing_motors) if isinstance(existing_motors, dict) else {}
            for axis in ("x", "y"):
                settings = motors.get(axis, {})
                if not isinstance(settings, dict):
                    settings = {}
                for setting in ("max_velocity", "max_acceleration", "max_deceleration"):
                    value = self._optional_value(stage_fields[f"{axis}_{setting}"])
                    if value is not None:
                        settings[setting] = value
                    else:
                        settings.pop(setting, None)
                motors[axis] = settings
            stage["motors"] = motors
        elif stage["type"] in stage_fields["_custom_fields"]:
            stage.update(self._read_registered_fields(
                stage_fields["_custom_fields"][stage["type"]]
            ))
        config["stage"] = stage

        focus_fields = self.fields["focus"]
        focus_config = deepcopy(self._original.get("focus", {}))
        focus_config.update({
            "type": self._selected_device_type(focus_fields["type"]),
            "scaling": {
                "scale": focus_fields["scale"].value(),
                "offset": focus_fields["offset"].value(),
            },
            "range": {
                key: self._optional_value(focus_fields[key])
                for key in ("z_min", "z_max")
            },
        })
        if focus_config["type"] in focus_fields["_custom_fields"]:
            focus_config.update(self._read_registered_fields(
                focus_fields["_custom_fields"][focus_config["type"]]
            ))
        config["focus"] = focus_config
        camera_configs = self._camera_configs_from_rows(validate_required=True)
        original_camera = self._original.get("camera")
        config["camera"] = (
            camera_configs[0]
            if len(camera_configs) == 1 and not isinstance(original_camera, list)
            else camera_configs
        )

        for key in ("filter_wheel",):
            block = deepcopy(self._original.get(key, {}))
            block["type"] = self._selected_device_type(self.fields[key]["type"])
            if block["type"] in self.fields[key]["_custom_fields"]:
                block.update(self._read_registered_fields(
                    self.fields[key]["_custom_fields"][block["type"]]
                ))
            config[key] = block
        light_fields = self.fields["light"]
        light_config = deepcopy(self._original.get("light", {}))
        light_config["type"] = self._selected_device_type(light_fields["type"])
        if light_config["type"] == "simulated":
            light_config["scaling"] = {
                "scale": light_fields["scale"].value(),
                "offset": light_fields["offset"].value(),
            }
        elif light_config["type"] in light_fields["_custom_fields"]:
            light_config.update(self._read_registered_fields(
                light_fields["_custom_fields"][light_config["type"]]
            ))
        config["light"] = light_config

        detectors = []
        for row in self._detector_rows:
            device_type = self._selected_device_type(row["type"])
            detector: dict[str, Any] = deepcopy(row["_original"])
            detector.update(type=device_type, name=row["name"].text().strip())
            if device_type == "simulated":
                detector.update(scale=row["scale"].value(), offset=row["offset"].value())
            elif device_type in {"ComPort", "comport", "voltage_comport", "serial_voltage"}:
                detector.update({
                    "port": row["port"].currentText().strip(),
                    "baudrate": row["baudrate"].value(),
                    "format": row["format"].currentText(),
                    "read_timeout": row["read_timeout"].value(),
                    "mode": row["mode"].currentText() or None,
                    "scale": row["scale"].value(),
                    "offset": row["offset"].value(),
                    "reader_hz": row["reader_hz"].value(),
                    "ring_buffer_size": row["ring_buffer_size"].value(),
                    "frame_length": row["frame_length"].value(),
                    "frame_header": row["frame_header"].text().strip(),
                    "frame_trailer": row["frame_trailer"].text().strip(),
                    "overflow_policy": row["overflow_policy"].currentText(),
                    "channel_count": row["channel_count"].value(),
                })
            elif device_type == "Multimeter":
                detector.update({
                    "gpib": row["gpib"].text().strip(),
                    "nplc": row["nplc"].value(),
                    "mode": row["mode"].currentText() or "volt_dc",
                })
            elif device_type in row["_custom_fields"]:
                detector.update(self._read_registered_fields(row["_custom_fields"][device_type]))
            detectors.append(detector)
        old_detector = self._original.get("detector")
        config["detector"] = (
            detectors[0] if isinstance(old_detector, dict) and len(detectors) == 1
            else detectors
        )

        excitations = []
        for row in self._excitation_rows:
            device_type = self._selected_device_type(row["type"])
            excitation: dict[str, Any] = deepcopy(row["_original"])
            excitation.update(type=device_type, name=row["name"].text().strip())
            if device_type == "ExcitationDevice":
                excitation.update(
                    port=row["port"].currentText().strip(),
                    channel=row["channel"].value(),
                    simulate=False,
                )
            elif device_type in row["_custom_fields"]:
                excitation.update(
                    self._read_registered_fields(row["_custom_fields"][device_type])
                )
            excitations.append(excitation)
        old_excitation = self._original.get("excitation")
        if isinstance(old_excitation, list) or len(excitations) != 1:
            config["excitation"] = excitations
        elif excitations:
            config["excitation"] = excitations[0]
        else:
            config["excitation"] = []
        return config

    def _browse_profile(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Hardware Profile", self.path_edit.text(), "Hardware Config (*.json)"
        )
        if path:
            if not path.lower().endswith(".json"):
                path += ".json"
            self.path_edit.setText(path)

    def _accept_if_valid(self) -> None:
        try:
            config = self.device_config()
            validate_device_config(config)
            if config.get("stage", {}).get("type") == "StandaStageXY":
                for key in ("com_x", "com_y"):
                    if not config["stage"].get(key):
                        raise ValueError(f"Select or enter a serial port for the stage {key[-1].upper()} motor.")
            for index, detector in enumerate(
                config.get("detector", []) if isinstance(config.get("detector"), list)
                else [config.get("detector")]
            ):
                if not isinstance(detector, dict):
                    continue
                if detector.get("type") == "ComPort" and not detector.get("port"):
                    raise ValueError(f"Select or enter a serial port for detector {index + 1}.")
                if detector.get("type") == "Multimeter" and not detector.get("gpib"):
                    raise ValueError(f"Enter a GPIB resource for detector {index + 1}.")
            excitation = config.get("excitation", [])
            excitation = excitation if isinstance(excitation, list) else [excitation]
            for index, device in enumerate(excitation):
                if isinstance(device, dict) and device.get("type") == "ExcitationDevice":
                    if not device.get("port"):
                        raise ValueError(f"Select or enter a serial port for excitation device {index + 1}.")
                    if not device.get("name"):
                        raise ValueError(f"Enter a name for excitation device {index + 1}.")
            camera_configs = config.get("camera", [])
            camera_configs = camera_configs if isinstance(camera_configs, list) else [camera_configs]
            camera_names = [
                camera.get("display_name", "").strip()
                for camera in camera_configs
                if isinstance(camera, dict)
            ]
            if any(not name for name in camera_names):
                raise ValueError("Enter a display name for every camera.")
            if len({name.casefold() for name in camera_names}) != len(camera_names):
                raise ValueError("Camera display names must be unique.")
            for role, type_key, selected in (
                ("stage", "type", config.get("stage")),
                ("focus", "type", config.get("focus")),
                ("light", "type", config.get("light")),
                ("filter_wheel", "type", config.get("filter_wheel")),
            ):
                if isinstance(selected, dict):
                    registration = get_device_type(role, selected.get(type_key, ""))
                    if registration:
                        self._read_registered_fields({
                            field.key: (field, self.fields[role]["_custom_fields"][registration.device_type][field.key][1])
                            for field in registration.fields
                        })
            for index, selected in enumerate(camera_configs):
                if isinstance(selected, dict):
                    registration = get_device_type("camera", selected.get("type", ""))
                    if registration:
                        fields = self._camera_rows[index]["_custom_fields"][
                            registration.device_type
                        ]
                        self._read_registered_fields(fields)
            if not self.path_edit.text().strip():
                raise ValueError("Choose a profile file path.")
        except (ValueError, TypeError) as exc:
            self.validation_label.setText(str(exc))
            return
        self.validation_label.clear()
        self.accept()

    def hardware_config(self) -> dict[str, Any]:
        return self.device_config()

    def profile_path(self) -> str:
        return self.path_edit.text().strip()
