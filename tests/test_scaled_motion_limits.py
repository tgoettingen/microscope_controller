from __future__ import annotations

import unittest

from devices.scaled import (
    ScaledFocusZ,
    ScaledStageXY,
    raw_position_range_to_logical,
)


class _Axis:
    def __init__(self):
        self.position = None

    def move_to(self, *position):
        self.position = position

    def get_position(self):
        return self.position or (0.0, 0.0)


class ScaledMotionLimitTests(unittest.TestCase):
    def test_raw_position_limits_are_converted_to_logical_units(self):
        self.assertEqual(
            raw_position_range_to_logical((100, 300), scale=10, offset=50),
            (5.0, 25.0),
        )
        self.assertEqual(
            raw_position_range_to_logical((0, 100), scale=-10, offset=50),
            (-5.0, 5.0),
        )

    def test_stage_user_range_cannot_widen_motor_travel_limit(self):
        axis = _Axis()
        stage = ScaledStageXY(
            axis,
            motor_limits_x={"position": (0, 10)},
            x_range=(-5, 15),
        )

        self.assertEqual(stage.get_capabilities()["range"]["x"], (0.0, 10.0))
        with self.assertRaisesRegex(ValueError, "above maximum"):
            stage.move_to(11, 0)
        stage.move_to(10, 0)
        self.assertEqual(axis.position, (10.0, 0.0))

    def test_focus_user_range_cannot_widen_motor_travel_limit(self):
        axis = _Axis()
        focus = ScaledFocusZ(
            axis,
            motor_limits={"position": (2, 8)},
            z_range=(0, 10),
        )

        self.assertEqual(focus.get_capabilities()["range"]["z"], (2.0, 8.0))
        with self.assertRaisesRegex(ValueError, "above maximum"):
            focus.move_to(9)
        focus.move_to(8)
        self.assertEqual(axis.position, (8.0,))

    def test_non_finite_targets_and_zero_scaling_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite and non-zero"):
            ScaledStageXY(_Axis(), x_scale=0)

        stage = ScaledStageXY(_Axis())
        with self.assertRaisesRegex(ValueError, "must be finite"):
            stage.move_to(float("nan"), 0)


if __name__ == "__main__":
    unittest.main()
