from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from utils.measurement_loader import infer_detector_id, load_data_file
from utils.multichannel_saver import MultiChannelSaver


class MeasurementLoaderTests(unittest.TestCase):
    def test_loads_stream_hdf5_with_metadata_and_layout(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "stream.h5"
            with h5py.File(path, "w") as h5_file:
                h5_file.attrs["measurement_id"] = "measurement-1"
                h5_file.attrs["display_layout"] = '{"view_mode": "detector"}'
                dataset = h5_file.create_dataset("data", data=[[1.0, 2.0]])
                dataset.attrs["detector"] = "detector_a"

            measurement_id, channels, layout = load_data_file(path)

            self.assertEqual(measurement_id, "measurement-1")
            self.assertEqual(layout, {"view_mode": "detector"})
            self.assertEqual(channels["detector_a"].shape, (1, 6))
            np.testing.assert_array_equal(channels["detector_a"][0, :2], [1.0, 2.0])
            self.assertTrue(np.isnan(channels["detector_a"][0, 2:]).all())

    def test_loads_csv_with_optional_metadata_field(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "20261024__detector_a__stream.csv"
            path.write_text(
                "timestamp,value,x,y,z,temperature,meta\n"
                "1,2,3,4,5,6,{\"note\":\"contains, comma\"}\n",
                encoding="utf-8",
            )

            _measurement_id, channels, _layout = load_data_file(path)

            self.assertEqual(channels["detector_a"].shape, (1, 6))
            np.testing.assert_array_equal(channels["detector_a"][0], [1, 2, 3, 4, 5, 6])

    def test_loads_one_dimensional_npy_data(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "detector_a.npy"
            np.save(path, np.array([1.0, 2.0]))

            _measurement_id, channels, _layout = load_data_file(path)

            self.assertEqual(channels["detector_a"].shape, (1, 6))
            np.testing.assert_array_equal(channels["detector_a"][0, :2], [1.0, 2.0])

    def test_loads_phased_composite_channels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            saver = MultiChannelSaver(temp_dir, flush_every=1)
            saver.append_sample(
                "detector_a", 1.0, 10.0, {"experiment_phase": "Pre experiment"}
            )
            saver.append_sample(
                "detector_a", 2.0, 20.0, {"experiment_phase": "Main scan"}
            )
            saver.close()

            _measurement_id, channels, _layout = load_data_file(saver.h5_path)

            self.assertEqual(
                set(channels),
                {"detector_a [Pre experiment]", "detector_a [Main scan]"},
            )

    def test_detector_id_inference_uses_metadata_then_filename(self):
        self.assertEqual(infer_detector_id("run__detector_b__stream.h5"), "detector_b")
        self.assertEqual(
            infer_detector_id("run__detector_b__stream.h5", " detector_c "),
            "detector_c",
        )
        self.assertEqual(infer_detector_id("unrecognized.h5"), "detector")


if __name__ == "__main__":
    unittest.main()
