from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Literal


DeviceRole = Literal[
    "stage", "focus", "camera", "light", "filter_wheel", "detector", "excitation"
]
FieldKind = Literal["text", "number", "integer", "boolean", "choice", "serial"]

_DEVICE_ROLES = {
    "stage", "focus", "camera", "light", "filter_wheel", "detector", "excitation"
}
_BUILTIN_TYPES = {
    "stage": {"simulated", "StandaStageXY"},
    "focus": {"simulated"},
    "camera": {"simulated", "WebcamCamera"},
    "light": {"simulated"},
    "filter_wheel": {"simulated"},
    "detector": {
        "simulated", "ComPort", "voltage_comport", "serial_voltage",
        "comport", "Multimeter",
    },
    "excitation": {"simulated", "ExcitationDevice"},
}


@dataclass(frozen=True)
class DeviceField:
    """A configuration field that can be rendered by the hardware editor."""

    key: str
    label: str
    kind: FieldKind = "text"
    default: Any = ""
    required: bool = False
    choices: tuple[str, ...] = ()
    minimum: float = -1_000_000_000_000.0
    maximum: float = 1_000_000_000_000.0
    decimals: int = 6

    def __post_init__(self) -> None:
        if not self.key.strip():
            raise ValueError("Device field key must not be empty")
        if not self.label.strip():
            raise ValueError(f"Device field {self.key!r} must have a label")
        if self.kind not in {"text", "number", "integer", "boolean", "choice", "serial"}:
            raise ValueError(f"Unsupported field kind {self.kind!r}")
        if self.kind == "choice" and not self.choices:
            raise ValueError(f"Choice field {self.key!r} must define choices")
        if self.minimum >= self.maximum:
            raise ValueError(f"Field {self.key!r} minimum must be less than maximum")


@dataclass(frozen=True)
class DeviceType:
    """A device driver registration shared by the GUI editor and device factory."""

    role: DeviceRole
    device_type: str
    label: str
    builder: Callable[[dict[str, Any]], Any]
    fields: tuple[DeviceField, ...] = ()
    description: str = ""
    test_connection: Callable[[dict[str, Any]], str | None] | None = None

    def __post_init__(self) -> None:
        if self.role not in _DEVICE_ROLES:
            raise ValueError(f"Unsupported device role {self.role!r}")
        if not self.device_type.strip():
            raise ValueError("Device type must not be empty")
        if not self.label.strip():
            raise ValueError("Device type label must not be empty")
        if not callable(self.builder):
            raise TypeError("Device type builder must be callable")
        if self.test_connection is not None and not callable(self.test_connection):
            raise TypeError("Device type test_connection must be callable")
        field_keys = [field.key for field in self.fields]
        if len(set(field_keys)) != len(field_keys):
            raise ValueError(f"Device type {self.device_type!r} has duplicate fields")
        if "type" in field_keys:
            raise ValueError("'type' is reserved and cannot be a device field")


_DEVICE_TYPES: dict[tuple[str, str], DeviceType] = {}


def register_device_type(device: DeviceType, *, replace: bool = False) -> None:
    """Register a device builder and its editor fields.

    Applications may register drivers during startup. The same registration
    adds the type to the hardware configuration UI and teaches the factory how
    to build it.
    """
    key = (device.role, device.device_type)
    if device.device_type in _BUILTIN_TYPES[device.role]:
        raise ValueError(
            f"{device.role} device type {device.device_type!r} is reserved for a built-in driver"
        )
    if key in _DEVICE_TYPES and not replace:
        raise ValueError(
            f"{device.role} device type {device.device_type!r} is already registered"
        )
    _DEVICE_TYPES[key] = device


def unregister_device_type(role: DeviceRole, device_type: str) -> None:
    """Remove a registration, primarily for application shutdown and tests."""
    _DEVICE_TYPES.pop((role, device_type), None)


def get_device_type(role: str, device_type: str) -> DeviceType | None:
    return _DEVICE_TYPES.get((role, device_type))


def registered_device_types(role: str) -> tuple[DeviceType, ...]:
    return tuple(
        registration
        for (registered_role, _), registration in _DEVICE_TYPES.items()
        if registered_role == role
    )


def build_registered_device(role: str, config: dict[str, Any]) -> tuple[bool, Any]:
    """Build a registered device, returning whether a driver matched."""
    device_type = config.get("type")
    if not isinstance(device_type, str):
        return False, None
    registration = get_device_type(role, device_type)
    if registration is None:
        return False, None
    validate_registered_config(registration, config)
    device = registration.builder(config)
    if device is None:
        raise RuntimeError(
            f"Builder for {role} device type {device_type!r} returned None"
        )
    return True, device


def validate_registered_config(
    registration: DeviceType, config: dict[str, Any]
) -> None:
    for field in registration.fields:
        value = config.get(field.key, field.default)
        path = f"{registration.role}.{field.key}"
        if field.required and (value is None or value == ""):
            raise ValueError(f"{path} is required")
        if value is None or value == "":
            continue
        if field.kind in {"number", "integer"}:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{path} must be a number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{path} must be finite")
            if not field.minimum <= float(value) <= field.maximum:
                raise ValueError(
                    f"{path} must be between {field.minimum} and {field.maximum}"
                )
            if field.kind == "integer" and int(value) != value:
                raise ValueError(f"{path} must be an integer")
        elif field.kind == "boolean" and not isinstance(value, bool):
            raise ValueError(f"{path} must be true or false")
        elif field.kind == "choice" and value not in field.choices:
            raise ValueError(
                f"{path} must be one of {', '.join(field.choices)}"
            )
        elif field.kind in {"text", "serial"} and not isinstance(value, str):
            raise ValueError(f"{path} must be text")
