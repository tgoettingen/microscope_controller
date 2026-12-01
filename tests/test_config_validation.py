import json
import os
import tempfile
import unittest
from pathlib import Path

from core.config_validation import (
    ConfigurationValidationError,
    validate_device_config,
    validate_multiaxis_scan_data,
)
from core.experiment import ChannelConfig
from core.factory import load_config, save_config


class DeviceConfigValidationTests(unittest.TestCase):
    def test_saves_profile_to_filename_without_parent_directory(self):
        original_dir = os.getcwd()
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                os.chdir(temp_dir)
                save_config({"camera": {"type": "simulated"}}, "devices.json")
                self.assertEqual(
                    json.loads(Path("devices.json").read_text(encoding="utf-8")),
                    {"camera": {"type": "simulated"}},
                )
            finally:
                os.chdir(original_dir)

    def test_accepts_valid_scaled_device_configuration(self):
        validate_device_config(
            {
                "stage": {
                    "type": "simulated",
                    "scaling": {
                        "x_scale": 100.0,
                        "x_offset": 0.0,
                        "y_scale": 100.0,
                        "y_offset": 0.0,
                    },
                    "range": {
                        "x_min": 0.0,
                        "x_max": 10000.0,
                        "y_min": None,
                        "y_max": None,
                    },
                    "motors": {
                        "x": {"motor_spec_id": None, "operating_limits": None},
                        "y": {"motor_spec_id": None, "operating_limits": None},
                    },
                },
                "camera": {"type": "simulated"},
                "detector": [
                    {"type": "simulated", "scale": 1.0, "offset": 0.0},
                ],
                "load_plugins": False,
            }
        )

    def test_accepts_camera_identity_and_rejects_invalid_legacy_index(self):
        validate_device_config({
            "camera": {"type": "WebcamCamera", "device_id": "usb-camera-id"}
        })
        validate_device_config({"camera": {"type": "WebcamCamera", "index": 2}})

        with self.assertRaises(ConfigurationValidationError) as raised:
            validate_device_config({"camera": {"type": "WebcamCamera", "index": -1}})
        self.assertIn("camera.index must be a non-negative integer", str(raised.exception))

    def test_validates_each_camera_in_a_multi_camera_profile(self):
        validate_device_config({
            "camera": [
                {"type": "simulated"},
                {"type": "WebcamCamera", "device_id": "camera-b"},
            ]
        })

        with self.assertRaises(ConfigurationValidationError) as raised:
            validate_device_config({
                "camera": [
                    {"type": "simulated"},
                    {"type": "WebcamCamera", "index": -1},
                ]
            })
        self.assertIn("camera[1].index must be a non-negative integer", str(raised.exception))

        with self.assertRaises(ConfigurationValidationError) as raised:
            validate_device_config({
                "camera": {"type": "simulated", "display_name": "  "}
            })
        self.assertIn(
            "camera.display_name must be non-empty text or null",
            str(raised.exception),
        )

    def test_reports_invalid_scaling_and_reversed_ranges(self):
        with self.assertRaises(ConfigurationValidationError) as raised:
            validate_device_config(
                {
                    "stage": {
                        "type": "simulated",
                        "scaling": {"x_scale": 0.0, "x_offset": float("nan")},
                        "range": {"x_min": 5, "x_max": 5},
                    }
                }
            )

        message = str(raised.exception)
        self.assertIn("stage.scaling.x_scale must not be zero", message)
        self.assertIn("stage.scaling.x_offset must be a finite number", message)
        self.assertIn("stage.range.x_min must be less than x_max", message)

    def test_rejects_malformed_detector_entries(self):
        with self.assertRaises(ConfigurationValidationError) as raised:
            validate_device_config({"detector": [{"scale": 1.0}]})
        self.assertIn("detector[0].type must be a non-empty string", str(raised.exception))

    def test_loader_backfills_legacy_config_and_rejects_invalid_config(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "devices.json"
            legacy = {"stage": {"type": "simulated"}}
            path.write_text(json.dumps(legacy), encoding="utf-8")
            loaded = load_config(path)
            self.assertEqual(loaded["stage"]["scaling"]["x_scale"], 1.0)

            path.write_text(
                json.dumps({"stage": {"type": "simulated", "scaling": {"x_scale": 0}}}),
                encoding="utf-8",
            )
            with self.assertRaises(ConfigurationValidationError):
                load_config(path)


class MultiAxisValidationTests(unittest.TestCase):
    def test_accepts_motor_channel_and_round_axes(self):
        validate_multiaxis_scan_data(
            {
                "multiaxis": {
                    "axes": [
                        {
                            "axis_type": "X",
                            "params": {
                                "start": -10.0,
                                "end": 10.0,
                                "step": 0.5,
                                "motor_mode": "sequential",
                                "motors": ["stage"],
                            },
                        },
                        {
                            "axis_type": "Channel",
                            "params": {
                                "channels": [ChannelConfig("BF", 0, 20.0, 10.0)],
                                "wait": 0.0,
                            },
                        },
                        {
                            "axis_type": "Camera",
                            "params": {
                                "camera": "Camera A",
                                "axis_id": "camera-a-1",
                                "axis_number": 1,
                                "exposure_ms": 10.0,
                                "wait": 0.0,
                            },
                        },
                        {
                            "axis_type": "Camera",
                            "params": {
                                "camera": "Camera A",
                                "axis_id": "camera-a-2",
                                "axis_number": 2,
                                "exposure_ms": 20.0,
                                "wait": 0.0,
                            },
                        },
                        {"axis_type": "Round", "params": {"n_rounds": 2}},
                    ]
                }
            }
        )

    def test_reports_invalid_axis_fields_before_scan_starts(self):
        with self.assertRaises(ConfigurationValidationError) as raised:
            validate_multiaxis_scan_data(
                {
                    "multiaxis": {
                        "axes": [
                            {
                                "axis_type": "Z",
                                "params": {
                                    "start": float("inf"),
                                    "end": 5,
                                    "step": 0,
                                    "wait": -1,
                                },
                            },
                            {"axis_type": "Mystery", "params": {}},
                        ]
                    }
                }
            )

        message = str(raised.exception)
        self.assertIn("multiaxis.axes[0].params.start must be a finite number", message)
        self.assertIn("multiaxis.axes[0].params.step must be greater than zero", message)
        self.assertIn("multiaxis.axes[0].params.wait must be zero or greater", message)
        self.assertIn("multiaxis.axes[1].axis_type 'Mystery' is not supported", message)

    def test_rejects_missing_axes(self):
        with self.assertRaises(ConfigurationValidationError):
            validate_multiaxis_scan_data({"multiaxis": {"axes": []}})

    def test_rejects_missing_or_duplicate_camera_axes(self):
        for camera in ("", None):
            with self.subTest(camera=camera):
                with self.assertRaises(ConfigurationValidationError):
                    validate_multiaxis_scan_data({
                        "multiaxis": {
                            "axes": [{
                                "axis_type": "Camera",
                                "params": {"camera": camera},
                            }]
                        }
                    })

        with self.assertRaises(ConfigurationValidationError) as raised:
            validate_multiaxis_scan_data({
                "multiaxis": {
                    "axes": [
                        {
                            "axis_type": "Camera",
                            "params": {
                                "camera": "Camera A",
                                "axis_id": "same-axis",
                            },
                        },
                        {
                            "axis_type": "Camera",
                            "params": {
                                "camera": "Camera A",
                                "axis_id": "same-axis",
                            },
                        },
                    ]
                }
            })
        self.assertIn("Camera axis IDs must be unique", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
