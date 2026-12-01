from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


class ConfigurationValidationError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("Configuration is invalid:\n- " + "\n- ".join(errors))


def validate_device_config(config: Any) -> None:
    errors: list[str] = []
    if not isinstance(config, Mapping):
        raise ConfigurationValidationError(["root must be a JSON object"])

    for key in ("stage", "focus", "light", "filter_wheel", "excitation"):
        if key in config:
            _validate_device_block(key, config[key], errors)

    cameras = config.get("camera")
    if isinstance(cameras, list):
        if not cameras:
            errors.append("camera must contain at least one configured camera")
        for index, camera in enumerate(cameras):
            _validate_device_block(f"camera[{index}]", camera, errors)
    elif cameras is not None:
        _validate_device_block("camera", cameras, errors)

    detectors = config.get("detector")
    if isinstance(detectors, list):
        for index, detector in enumerate(detectors):
            _validate_device_block(f"detector[{index}]", detector, errors)
    elif detectors is not None:
        _validate_device_block("detector", detectors, errors)

    if "load_plugins" in config and not isinstance(config["load_plugins"], bool):
        errors.append("load_plugins must be true or false")

    if errors:
        raise ConfigurationValidationError(errors)


def _validate_device_block(name: str, block: Any, errors: list[str]) -> None:
    if not isinstance(block, Mapping):
        errors.append(f"{name} must be an object")
        return

    device_type = block.get("type")
    if not isinstance(device_type, str) or not device_type.strip():
        errors.append(f"{name}.type must be a non-empty string")
    elif name.startswith("camera") and device_type == "WebcamCamera":
        index = block.get("index", 0)
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            errors.append(f"{name}.index must be a non-negative integer")
        for key in ("device_id", "camera_name"):
            value = block.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                errors.append(f"{name}.{key} must be non-empty text or null")
    if name.startswith("camera"):
        display_name = block.get("display_name")
        if display_name is not None and (
            not isinstance(display_name, str) or not display_name.strip()
        ):
            errors.append(f"{name}.display_name must be non-empty text or null")

    for key, value in block.items():
        if key in {"scaling", "range"}:
            if not isinstance(value, Mapping):
                errors.append(f"{name}.{key} must be an object")
            elif key == "scaling":
                for field, number in value.items():
                    _finite_number(number, f"{name}.scaling.{field}", errors)
                    if field.endswith("_scale") or field == "scale":
                        if _is_finite_number(number) and float(number) == 0:
                            errors.append(f"{name}.scaling.{field} must not be zero")
            else:
                _validate_ranges(f"{name}.range", value, errors)
        elif key == "motors":
            _validate_motor_settings(name, value, errors)
        elif key in {"scale", "offset"}:
            _finite_number(value, f"{name}.{key}", errors)
            if key == "scale" and _is_finite_number(value) and float(value) == 0:
                errors.append(f"{name}.scale must not be zero")


def _validate_ranges(name: str, ranges: Mapping[str, Any], errors: list[str]) -> None:
    pairs = (("x_min", "x_max"), ("y_min", "y_max"), ("z_min", "z_max"))
    for low_key, high_key in pairs:
        low = ranges.get(low_key)
        high = ranges.get(high_key)
        if low is not None:
            _finite_number(low, f"{name}.{low_key}", errors)
        if high is not None:
            _finite_number(high, f"{name}.{high_key}", errors)
        if (
            _is_finite_number(low)
            and _is_finite_number(high)
            and float(low) >= float(high)
        ):
            errors.append(f"{name}.{low_key} must be less than {high_key}")


def _validate_motor_settings(name: str, motors: Any, errors: list[str]) -> None:
    if not isinstance(motors, Mapping):
        errors.append(f"{name}.motors must be an object")
        return
    for axis, settings in motors.items():
        path = f"{name}.motors.{axis}"
        if not isinstance(settings, Mapping):
            errors.append(f"{path} must be an object")
            continue
        spec_id = settings.get("motor_spec_id")
        if spec_id is not None and (not isinstance(spec_id, str) or not spec_id.strip()):
            errors.append(f"{path}.motor_spec_id must be a non-empty string or null")
        limits = settings.get("operating_limits")
        if limits is None:
            continue
        if not isinstance(limits, Mapping):
            errors.append(f"{path}.operating_limits must be an object or null")
            continue
        for limit_name, pair in limits.items():
            limit_path = f"{path}.operating_limits.{limit_name}"
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                errors.append(f"{limit_path} must contain [minimum, maximum]")
                continue
            low, high = pair
            if low is not None:
                _finite_number(low, f"{limit_path}[0]", errors)
            if high is not None:
                _finite_number(high, f"{limit_path}[1]", errors)
            if (
                _is_finite_number(low)
                and _is_finite_number(high)
                and float(low) >= float(high)
            ):
                errors.append(f"{limit_path} minimum must be less than maximum")


def validate_multiaxis_scan_data(scan_data: Any) -> None:
    errors: list[str] = []
    if not isinstance(scan_data, Mapping):
        raise ConfigurationValidationError(["scan must be an object"])
    multiaxis = scan_data.get("multiaxis")
    if not isinstance(multiaxis, Mapping):
        raise ConfigurationValidationError(["multiaxis must be an object"])
    demo = scan_data.get("demo")
    if demo is not None:
        if not isinstance(demo, Mapping):
            errors.append("demo must be an object")
        else:
            output_dir = demo.get("output_dir")
            if output_dir is not None and (
                not isinstance(output_dir, str) or not output_dir.strip()
            ):
                errors.append("demo.output_dir must be a non-empty path or null")
            multichannel = demo.get("multichannel")
            if multichannel is not None and not isinstance(multichannel, bool):
                errors.append("demo.multichannel must be true or false")
    detectors = multiaxis.get("detectors")
    if detectors is not None and (
        not isinstance(detectors, list)
        or any(not isinstance(detector, str) or not detector.strip() for detector in detectors)
    ):
        errors.append("multiaxis.detectors must be a list of non-empty names")
    axes = multiaxis.get("axes")
    if not isinstance(axes, list) or not axes:
        raise ConfigurationValidationError(["multiaxis.axes must contain at least one axis"])

    for index, axis in enumerate(axes):
        prefix = f"multiaxis.axes[{index}]"
        if not isinstance(axis, Mapping):
            errors.append(f"{prefix} must be an object")
            continue
        axis_type = axis.get("axis_type")
        params = axis.get("params")
        if not isinstance(axis_type, str) or not axis_type:
            errors.append(f"{prefix}.axis_type must be a non-empty string")
            continue
        if not isinstance(params, Mapping):
            errors.append(f"{prefix}.params must be an object")
            continue
        _validate_axis(axis_type, params, prefix, errors)

    camera_axes = [
        axis for axis in axes
        if isinstance(axis, Mapping) and axis.get("axis_type") == "Camera"
    ]
    camera_axis_ids = []
    camera_axis_numbers = []
    for axis in camera_axes:
        params = axis.get("params")
        if not isinstance(params, Mapping):
            continue
        axis_id = params.get("axis_id")
        if isinstance(axis_id, str):
            camera_axis_ids.append(axis_id)
        camera = params.get("camera")
        axis_number = params.get("axis_number")
        if isinstance(camera, str) and isinstance(axis_number, int) and not isinstance(axis_number, bool):
            camera_axis_numbers.append((camera, axis_number))
    if len(camera_axis_ids) != len(set(camera_axis_ids)):
        errors.append("multiaxis.axes Camera axis IDs must be unique")
    if len(camera_axis_numbers) != len(set(camera_axis_numbers)):
        errors.append("multiaxis.axes Camera axis numbers must be unique per camera")

    if errors:
        raise ConfigurationValidationError(errors)


def _validate_axis(
    axis_type: str,
    params: Mapping[str, Any],
    path: str,
    errors: list[str],
) -> None:
    if axis_type in {"X", "Y", "Z"}:
        for field in ("start", "end"):
            if field not in params:
                errors.append(f"{path}.params.{field} is required")
            else:
                _finite_number(params[field], f"{path}.params.{field}", errors)
        step = params.get("step")
        if "step" not in params:
            errors.append(f"{path}.params.step is required")
        else:
            _finite_number(step, f"{path}.params.step", errors)
            if _is_finite_number(step) and float(step) <= 0:
                errors.append(f"{path}.params.step must be greater than zero")
        mode = params.get("motor_mode", "sequential")
        if not isinstance(mode, str) or mode not in {"sequential", "synchronized"}:
            errors.append(f"{path}.params.motor_mode must be sequential or synchronized")
        motors = params.get("motors")
        if motors is not None and (
            not isinstance(motors, list)
            or any(not isinstance(motor, str) or not motor.strip() for motor in motors)
        ):
            errors.append(f"{path}.params.motors must be a list of non-empty names")
        for field in ("sync_timeout", "sync_poll", "sync_tol"):
            if field in params:
                _positive_number(params[field], f"{path}.params.{field}", errors)
        if "pre_pos" in params and params["pre_pos"] is not None:
            _finite_number(params["pre_pos"], f"{path}.params.pre_pos", errors)
    elif axis_type == "Channel":
        channels = params.get("channels")
        if not isinstance(channels, list) or not channels:
            errors.append(f"{path}.params.channels must contain at least one channel")
        else:
            for index, channel in enumerate(channels):
                channel_path = f"{path}.params.channels[{index}]"
                if not isinstance(channel, Mapping) and not all(
                    hasattr(channel, field)
                    for field in ("name", "filter_position", "light_intensity", "exposure_ms")
                ):
                    errors.append(f"{channel_path} must define name, filter, intensity, and exposure")
                    continue
                get = (
                    channel.get
                    if isinstance(channel, Mapping)
                    else lambda key, default=None: getattr(channel, key, default)
                )
                if not isinstance(get("name"), str) or not get("name").strip():
                    errors.append(f"{channel_path}.name must be a non-empty string")
                filter_position = get("filter_position", get("filter"))
                _integer(filter_position, f"{channel_path}.filter_position", errors)
                if isinstance(filter_position, int) and not isinstance(filter_position, bool) and filter_position < 0:
                    errors.append(f"{channel_path}.filter_position must be zero or greater")
                _finite_number(
                    get("light_intensity", get("intensity")),
                    f"{channel_path}.light_intensity",
                    errors,
                )
                _positive_number(
                    get("exposure_ms", get("exposure")),
                    f"{channel_path}.exposure_ms",
                    errors,
                )
        _nonnegative_number(params.get("wait", 0), f"{path}.params.wait", errors)
    elif axis_type == "Camera":
        camera = params.get("camera")
        if not isinstance(camera, str) or not camera.strip():
            errors.append(f"{path}.params.camera must be a non-empty camera name")
        if "exposure_ms" in params:
            _positive_number(params["exposure_ms"], f"{path}.params.exposure_ms", errors)
        axis_id = params.get("axis_id")
        if axis_id is not None and (
            not isinstance(axis_id, str) or not axis_id.strip()
        ):
            errors.append(f"{path}.params.axis_id must be a non-empty string")
        axis_number = params.get("axis_number")
        if axis_number is not None:
            _integer(axis_number, f"{path}.params.axis_number", errors)
            if isinstance(axis_number, int) and not isinstance(axis_number, bool) and axis_number < 1:
                errors.append(f"{path}.params.axis_number must be at least one")
        _nonnegative_number(params.get("wait", 0), f"{path}.params.wait", errors)
    elif axis_type == "Detector":
        detector = params.get("detector")
        if detector is not None and (not isinstance(detector, str) or not detector.strip()):
            errors.append(f"{path}.params.detector must be a non-empty name or null")
        _nonnegative_number(params.get("wait", 0), f"{path}.params.wait", errors)
    elif axis_type == "Round":
        if "n_rounds" not in params:
            errors.append(f"{path}.params.n_rounds is required")
        rounds = params.get("n_rounds")
        if rounds is not None:
            _integer(rounds, f"{path}.params.n_rounds", errors)
            if isinstance(rounds, int) and not isinstance(rounds, bool) and rounds < 1:
                errors.append(f"{path}.params.n_rounds must be at least one or null")
    elif axis_type == "Excitation":
        states = params.get("states")
        if states is not None and (
            not isinstance(states, list)
            or not states
            or any(not isinstance(state, bool) for state in states)
        ):
            errors.append(f"{path}.params.states must be a non-empty list of booleans")
        duties = params.get("pwm_duties")
        if duties is not None:
            if not isinstance(duties, list):
                errors.append(f"{path}.params.pwm_duties must be a list")
            else:
                for index, duty in enumerate(duties):
                    _integer(duty, f"{path}.params.pwm_duties[{index}]", errors)
                    if isinstance(duty, int) and not isinstance(duty, bool) and not 0 <= duty <= 100:
                        errors.append(f"{path}.params.pwm_duties[{index}] must be between 0 and 100")
        frequency = params.get("pwm_frequency_hz", 1000)
        _integer(frequency, f"{path}.params.pwm_frequency_hz", errors)
        if isinstance(frequency, int) and not isinstance(frequency, bool) and not 1 <= frequency <= 5000:
            errors.append(f"{path}.params.pwm_frequency_hz must be between 1 and 5000")
        channel = params.get("channel")
        if channel is not None:
            _integer(channel, f"{path}.params.channel", errors)
            if isinstance(channel, int) and not isinstance(channel, bool) and not 0 <= channel <= 7:
                errors.append(f"{path}.params.channel must be between 0 and 7")
        _nonnegative_number(params.get("wait", 0), f"{path}.params.wait", errors)
    else:
        errors.append(f"{path}.axis_type {axis_type!r} is not supported")

    if params.get("group_with_prev"):
        group_mode = params.get("group_mode", "sync")
        if not isinstance(group_mode, str) or group_mode not in {"sync", "sequential"}:
            errors.append(f"{path}.params.group_mode must be sync or sequential")
        group_length = params.get("group_length", "longer")
        if not isinstance(group_length, str) or group_length not in {"longer", "shorter"}:
            errors.append(f"{path}.params.group_length must be longer or shorter")
    for flag in ("group_with_prev", "collapse_one_step"):
        if flag in params and not isinstance(params[flag], bool):
            errors.append(f"{path}.params.{flag} must be true or false")
    if "wait" in params:
        _nonnegative_number(params["wait"], f"{path}.params.wait", errors)


def _is_finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _finite_number(value: Any, path: str, errors: list[str]) -> None:
    if not _is_finite_number(value):
        errors.append(f"{path} must be a finite number")


def _positive_number(value: Any, path: str, errors: list[str]) -> None:
    _finite_number(value, path, errors)
    if _is_finite_number(value) and float(value) <= 0:
        errors.append(f"{path} must be greater than zero")


def _nonnegative_number(value: Any, path: str, errors: list[str]) -> None:
    _finite_number(value, path, errors)
    if _is_finite_number(value) and float(value) < 0:
        errors.append(f"{path} must be zero or greater")


def _integer(value: Any, path: str, errors: list[str]) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        errors.append(f"{path} must be an integer")
