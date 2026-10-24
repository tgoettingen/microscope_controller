from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui.mainwindow import MainWindow
from utils.multichannel_saver import MultiChannelSaver


class SignalRecorder:
    def __init__(self):
        self.emissions = 0

    def emit(self):
        self.emissions += 1


class MultiAxisSequenceLifecycleTests(unittest.TestCase):
    def _window_state(self, *, sequence, saver):
        state = SimpleNamespace(
            _multi_sequence_remaining=list(sequence),
            _multi_sequence_active=True,
            _multi_sequence_output_dir=Path("/tmp/sequence"),
            _multi_sequence_base_path=Path("/tmp/sequence/run"),
            _multi_sequence_measurement_id="measurement-id",
            _multi_sequence_saver=saver,
            _multi_owns_stream_savers=True,
            multi_runner=object(),
            multi_thread=object(),
            live_tab=SimpleNamespace(set_strip_owns_plot=lambda _owns: None),
            multiaxis_sequence_advance=SignalRecorder(),
            _last_measurement_paths=[],
            _last_measurement_label=None,
            closed_stream_savers=0,
            measurement_state=None,
        )
        state._close_all_stream_savers = lambda: setattr(
            state, "closed_stream_savers", state.closed_stream_savers + 1
        )
        state._set_measurement_state = lambda status, kind: setattr(
            state, "measurement_state", (status, kind)
        )
        state._close_multiaxis_sequence_saver = (
            MainWindow._close_multiaxis_sequence_saver.__get__(state, MainWindow)
        )
        return state

    def test_saver_stays_open_between_phases_and_closes_after_final_phase(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            saver = MultiChannelSaver(temp_dir, flush_every=1)
            path = saver.h5_path
            saver.append_sample(
                "detector_a",
                1.0,
                10.0,
                {"experiment_phase": "Pre experiment"},
            )
            state = self._window_state(
                sequence=[("Main scan", {"multiaxis": {}})],
                saver=saver,
            )

            MainWindow._finish_multiaxis_phase(state, worker_failed=False)

            self.assertFalse(saver._closed)
            self.assertIs(state._multi_sequence_saver, saver)
            self.assertEqual(state.multiaxis_sequence_advance.emissions, 1)
            self.assertEqual(state.closed_stream_savers, 0)

            state._multi_sequence_remaining.clear()
            state._multi_owns_stream_savers = True
            saver.append_sample(
                "detector_a",
                2.0,
                20.0,
                {"experiment_phase": "Main scan"},
            )
            MainWindow._finish_multiaxis_phase(state, worker_failed=False)

            self.assertTrue(saver._closed)
            self.assertIsNone(state._multi_sequence_saver)
            self.assertFalse(state._multi_sequence_active)
            self.assertEqual(state.multiaxis_sequence_advance.emissions, 1)
            self.assertEqual(state.closed_stream_savers, 1)
            with h5py.File(path, "r") as h5_file:
                phases = h5_file["detectors/detector_a/experiment_phase"].asstr()[:]
                values = h5_file["detectors/detector_a/data"][:, 1]
            self.assertEqual(phases.tolist(), ["Pre experiment", "Main scan"])
            self.assertEqual(values.tolist(), [10.0, 20.0])

    def test_failed_phase_cancels_remaining_phases_and_closes_saver(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            saver = MultiChannelSaver(temp_dir)
            state = self._window_state(
                sequence=[
                    ("Main scan", {"multiaxis": {}}),
                    ("Post experiment", {"multiaxis": {}}),
                ],
                saver=saver,
            )

            MainWindow._finish_multiaxis_phase(state, worker_failed=True)

            self.assertTrue(saver._closed)
            self.assertEqual(state._multi_sequence_remaining, [])
            self.assertFalse(state._multi_sequence_active)
            self.assertEqual(state.multiaxis_sequence_advance.emissions, 0)
            self.assertEqual(state.closed_stream_savers, 1)

    def test_stopped_sequence_closes_shared_saver_without_advancing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            saver = MultiChannelSaver(temp_dir)
            state = self._window_state(
                sequence=[("Post experiment", {"multiaxis": {}})],
                saver=saver,
            )

            # _stop_multiaxis clears pending phases before the worker completes.
            state._multi_sequence_remaining.clear()
            MainWindow._finish_multiaxis_phase(state, worker_failed=False)

            self.assertTrue(saver._closed)
            self.assertFalse(state._multi_sequence_active)
            self.assertEqual(state.multiaxis_sequence_advance.emissions, 0)

    def test_start_next_phase_consumes_queue_and_stops_after_start_failure(self):
        saver = SimpleNamespace(closed=False)
        state = SimpleNamespace(
            multi_thread=None,
            _multi_sequence_remaining=[
                ("Pre experiment", {"id": "pre"}),
                ("Main scan", {"id": "main"}),
            ],
            _multi_sequence_active=True,
            _multi_sequence_output_dir=Path("/tmp/sequence"),
            _multi_sequence_base_path=Path("/tmp/sequence/run"),
            _multi_sequence_measurement_id="measurement-id",
            _multi_sequence_saver=saver,
            started=[],
        )
        state._start_multiaxis_scan = lambda data, phase: (
            state.started.append((phase, data)) or False
        )
        state._close_multiaxis_sequence_saver = lambda: setattr(saver, "closed", True)

        MainWindow._start_next_multiaxis_sequence(state)

        self.assertEqual(state.started, [("Pre experiment", {"id": "pre"})])
        self.assertEqual(state._multi_sequence_remaining, [])
        self.assertFalse(state._multi_sequence_active)
        self.assertIsNone(state._multi_sequence_output_dir)
        self.assertIsNone(state._multi_sequence_base_path)
        self.assertIsNone(state._multi_sequence_measurement_id)
        self.assertTrue(saver.closed)

    def test_start_next_phase_advances_in_order(self):
        state = SimpleNamespace(
            multi_thread=None,
            _multi_sequence_remaining=[
                ("Pre experiment", {"id": "pre"}),
                ("Main scan", {"id": "main"}),
            ],
            started=[],
        )
        state._start_multiaxis_scan = lambda data, phase: (
            state.started.append((phase, data)) or True
        )

        MainWindow._start_next_multiaxis_sequence(state)

        self.assertEqual(state.started, [("Pre experiment", {"id": "pre"})])
        self.assertEqual(
            state._multi_sequence_remaining,
            [("Main scan", {"id": "main"})],
        )


if __name__ == "__main__":
    unittest.main()
