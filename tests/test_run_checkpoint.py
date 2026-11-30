import json
import tempfile
import unittest
from pathlib import Path

from core.multiaxis import Axis, MultiAxisExperiment, MultiAxisRunner
from core.experiment import ChannelConfig
from core.run_checkpoint import RunCheckpoint


class _IntegerAxis(Axis):
    def __init__(self, values):
        self.values = values
        self.applied = []

    def name(self):
        return "index"

    def prepare(self):
        pass

    def positions(self):
        return iter(self.values)

    def apply(self, position):
        self.applied.append(position)


class RunCheckpointTests(unittest.TestCase):
    def test_checkpoint_round_trip_records_point_state_and_output_segments(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "scan.run.json"
            checkpoint = RunCheckpoint.create(
                path,
                scan_data={"multiaxis": {"axes": []}},
                phase="Main scan",
            )
            checkpoint.begin_point({"X": 1.5, "Channel": {"name": "BF"}})
            checkpoint.complete_point()
            checkpoint.add_output_segment(Path(temp_dir) / "first.h5")
            checkpoint.mark_interrupted()

            restored = RunCheckpoint.load(path)
            self.assertEqual(restored.status, "interrupted")
            self.assertEqual(restored.completed_points, 1)
            self.assertIsNone(restored.in_progress_point)
            self.assertEqual(restored.phase, "Main scan")
            self.assertEqual(restored.output_segments, [str(Path(temp_dir, "first.h5").resolve())])

    def test_resume_skips_completed_points_and_repeats_incomplete_point(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "scan.run.json"
            checkpoint = RunCheckpoint.create(path, scan_data={}, phase="Main scan")
            axis = _IntegerAxis(range(4))
            measured = []

            def measure(state):
                measured.append(state["index"])
                if state["index"] == 2:
                    raise RuntimeError("interrupted during point")

            first_run = MultiAxisRunner(
                MultiAxisExperiment([axis], measure),
                on_point_start=checkpoint.begin_point,
                on_point_complete=lambda _state: checkpoint.complete_point(),
            )
            with self.assertRaises(RuntimeError):
                first_run.run()
            checkpoint.mark_interrupted()

            interrupted = RunCheckpoint.load(path)
            self.assertEqual(interrupted.completed_points, 2)
            self.assertEqual(interrupted.in_progress_point, {"index": 2})

            resumed_axis = _IntegerAxis(range(4))
            resumed_measurements = []
            resumed = MultiAxisRunner(
                MultiAxisExperiment(
                    [resumed_axis],
                    lambda state: resumed_measurements.append(state["index"]),
                ),
                skip_points=interrupted.completed_points,
                on_point_start=interrupted.begin_point,
                on_point_complete=lambda _state: interrupted.complete_point(),
            )
            resumed.run()

            self.assertEqual(resumed_measurements, [2, 3])
            self.assertEqual(resumed_axis.applied, [0, 1, 2, 3])
            self.assertTrue(resumed.completed_normally)
            self.assertEqual(interrupted.completed_points, 4)

    def test_invalid_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "invalid.run.json"
            path.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
            with self.assertRaises(ValueError):
                RunCheckpoint.load(path)

    def test_scan_configuration_dataclasses_round_trip_as_json(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "scan.run.json"
            checkpoint = RunCheckpoint.create(
                path,
                scan_data={"channels": [ChannelConfig("BF", 0, 10.0, 20.0)]},
                phase="Main scan",
            )
            restored = RunCheckpoint.load(path)
            self.assertEqual(
                restored.scan_data["channels"],
                [{"name": "BF", "filter_position": 0, "light_intensity": 10.0, "exposure_ms": 20.0}],
            )


if __name__ == "__main__":
    unittest.main()
