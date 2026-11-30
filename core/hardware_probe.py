from __future__ import annotations

from typing import Any

from core.device_registry import get_device_type, validate_registered_config


def test_device_connection(role: str, config: dict[str, Any]) -> str:
    """Probe one configured device without moving stages or enabling outputs."""
    device_type = str(config.get("type", "simulated"))
    if device_type == "simulated":
        return "Simulation selected; no physical connection is required."

    registration = get_device_type(role, device_type)
    if registration is not None:
        validate_registered_config(registration, config)
        if registration.test_connection is not None:
            result = registration.test_connection(config)
            return result or "Device responded to its connection test."
        return _probe_registered_device(registration.builder(config))

    if role == "stage" and device_type == "StandaStageXY":
        return _probe_standa_stage(config)
    if role == "camera" and device_type == "WebcamCamera":
        return _probe_webcam(config)
    if role == "detector" and device_type in {
        "ComPort", "comport", "voltage_comport", "serial_voltage",
    }:
        return _probe_comport_detector(config)
    if role == "detector" and device_type == "Multimeter":
        return _probe_multimeter(config)
    if role == "excitation" and device_type == "ExcitationDevice":
        return _probe_excitation(config)
    raise ValueError(f"No connection test is available for {role} device {device_type!r}.")


def _probe_webcam(config: dict[str, Any]) -> str:
    from devices.webcam_camera import WebcamCamera

    camera = WebcamCamera(
        index=int(config.get("index", 0)),
        device_id=config.get("device_id"),
    )
    try:
        image = camera.snap()
        height, width = image.shape[:2]
        return f"{config.get('camera_name') or 'Camera'} responded with a {width}x{height} frame."
    finally:
        camera.disconnect()


def _probe_registered_device(device: Any) -> str:
    try:
        connect = getattr(device, "connect", None)
        if not callable(connect):
            raise RuntimeError("Driver does not provide a connection test.")
        connect()
        if hasattr(device, "connected") and not device.connected:
            detail = getattr(device, "last_error", None)
            raise RuntimeError(detail or "Driver did not report a connected state.")
        return "Device responded to its connection test."
    finally:
        disconnect = getattr(device, "disconnect", None)
        if callable(disconnect):
            disconnect()


def _probe_standa_stage(config: dict[str, Any]) -> str:
    from devices.standa_stage import StandaStageXY

    motors = config.get("motors", {})
    x_settings = motors.get("x", {}) if isinstance(motors, dict) else {}
    y_settings = motors.get("y", {}) if isinstance(motors, dict) else {}
    stage = StandaStageXY(
        com_x=config.get("com_x", ""),
        com_y=config.get("com_y", ""),
        x_max_velocity=x_settings.get("max_velocity"),
        x_max_acceleration=x_settings.get("max_acceleration"),
        x_max_deceleration=x_settings.get("max_deceleration"),
        y_max_velocity=y_settings.get("max_velocity"),
        y_max_acceleration=y_settings.get("max_acceleration"),
        y_max_deceleration=y_settings.get("max_deceleration"),
    )
    try:
        x, y = stage.get_position()
        return f"Both stage axes responded (X={x}, Y={y}); no movement was commanded."
    finally:
        stage.disconnect()


def _probe_comport_detector(config: dict[str, Any]) -> str:
    from devices.voltage_meter_comport import ComPort

    detector = ComPort(
        port=config.get("port"),
        baudrate=int(config.get("baudrate", 460800)),
        read_timeout=float(config.get("read_timeout", 0.1)),
        sample_format=config.get("format", config.get("sample_format", "int24")),
        mode=config.get("mode"),
        name=config.get("name"),
        reader_hz=float(config.get("reader_hz", 40.0)),
        ring_buffer_size=int(config.get("ring_buffer_size", 8192)),
        frame_length=int(config.get("frame_length", 10)),
        frame_header=config.get("frame_header", "0A01"),
        frame_trailer=config.get("frame_trailer", "010A"),
        overflow_policy=config.get("overflow_policy", "overwrite"),
        channel_count=config.get("channel_count"),
    )
    try:
        detector.connect()
        if not detector.connected or detector.ser is None:
            raise RuntimeError(detector.last_error or "Serial detector did not connect.")
        if not detector.firmware_version:
            raise RuntimeError(
                detector.last_error or "Serial port opened, but the detector did not respond to its firmware query."
            )
        return f"Detector responded; firmware {detector.firmware_version}."
    finally:
        detector.disconnect()


def _probe_multimeter(config: dict[str, Any]) -> str:
    from devices.multimeter import pyvisa

    if pyvisa is None:
        raise RuntimeError("pyvisa is not available; install pyvisa and a VISA backend.")
    gpib = str(config.get("gpib") or "11")
    manager = pyvisa.ResourceManager()
    meter = None
    try:
        meter = manager.open_resource(f"GPIB0::{gpib}::INSTR")
        meter.timeout = 3000
        meter.write_termination = "\n"
        meter.read_termination = "\n"
        identity = meter.query("*IDN?").strip()
        if not identity:
            raise RuntimeError("Multimeter returned an empty identity response.")
        return f"Multimeter responded: {identity}."
    finally:
        if meter is not None:
            meter.close()
        manager.close()


def _probe_excitation(config: dict[str, Any]) -> str:
    from devices.excitation_device import ExcitationDevice

    device = ExcitationDevice(
        name=config.get("name", "excitation"),
        port=config.get("port"),
        channel=int(config.get("channel", 0)),
        simulate=False,
    )
    try:
        device.connect()
        if not device.connected:
            raise RuntimeError("Excitation controller did not connect.")
        return f"Excitation controller responded on {config.get('port')}."
    finally:
        device.disconnect()
