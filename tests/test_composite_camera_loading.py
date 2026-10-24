from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtWidgets

from gui.tabs.live_tab import LiveTab
from utils.image_h5_saver import ImageH5Saver
from utils.multichannel_h5 import load_images
from utils.multichannel_saver import MultiChannelSaver


class CompositeCameraLoadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_loads_composite_frames_and_timestamps(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            saver = MultiChannelSaver(temp_dir, flush_every=1)
            saver.append_sample("detector_a", 1.0, 2.0)
            saver.append_image(
                np.array([[1, 2], [3, 4]], dtype=np.uint8),
                {"timestamp": 1.5},
            )
            saver.append_image(
                np.array([[5, 6], [7, 8]], dtype=np.uint8),
                {"timestamp": 2.5},
            )
            saver.close()

            loaded = load_images(saver.h5_path)

            self.assertIsNotNone(loaded)
            frames, timestamps = loaded
            self.assertEqual(frames.shape, (2, 2, 2))
            np.testing.assert_array_equal(frames[1], [[5, 6], [7, 8]])
            np.testing.assert_array_equal(timestamps, [1.5, 2.5])

    def test_loads_legacy_camera_file_timestamps(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            saver = ImageH5Saver(temp_dir, flush_every=1)
            saver.append_image(np.ones((2, 3), dtype=np.uint8), {"timestamp": 4.0})
            saver.close()

            loaded = load_images(saver.h5_path)

            self.assertIsNotNone(loaded)
            frames, timestamps = loaded
            self.assertEqual(frames.shape, (1, 2, 3))
            np.testing.assert_array_equal(timestamps, [4.0])

    def test_loads_legacy_single_image_dataset(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "single_image.h5"
            with h5py.File(path, "w") as h5_file:
                h5_file.create_dataset("image", data=np.ones((2, 3), dtype=np.uint8))

            loaded = load_images(path)

            self.assertIsNotNone(loaded)
            frames, timestamps = loaded
            self.assertEqual(frames.shape, (1, 2, 3))
            self.assertIsNone(timestamps)

    def test_image_only_composite_can_be_parsed_and_browsed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            saver = MultiChannelSaver(temp_dir, flush_every=1)
            saver.append_image(np.zeros((3, 4), dtype=np.uint8), {"timestamp": 1.0})
            saver.append_image(np.ones((3, 4), dtype=np.uint8), {"timestamp": 2.0})
            saver.close()

            tab = LiveTab()
            try:
                _measurement_id, channels, _layout = tab._parse_data_file(
                    str(saver.h5_path)
                )
                frames, timestamps = load_images(saver.h5_path)
                tab._show_loaded_camera_frames(frames, timestamps)

                self.assertEqual(channels, {})
                self.assertEqual(tab.image_view.currentIndex, 1)
                self.assertEqual(tab.image_view.getImageItem().image.shape, (4, 3))
                np.testing.assert_array_equal(tab.image_view.tVals, [1.0, 2.0])
            finally:
                tab.close()

    def test_rejects_image_timestamp_count_mismatch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "invalid.h5"
            with h5py.File(path, "w") as h5_file:
                h5_file.create_dataset("images", data=np.zeros((2, 3, 4)))
                h5_file.create_dataset("image_timestamps", data=[1.0])

            with self.assertRaisesRegex(ValueError, "timestamps have length 1"):
                load_images(path)

    def test_rejects_image_metadata_count_mismatch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "invalid_metadata.h5"
            with h5py.File(path, "w") as h5_file:
                h5_file.create_dataset("images", data=np.zeros((2, 3, 4)))
                h5_file.create_dataset(
                    "image_meta_json",
                    data=np.asarray(["{}"], dtype=h5py.string_dtype()),
                )

            with self.assertRaisesRegex(ValueError, "image metadata has length 1"):
                load_images(path)


if __name__ == "__main__":
    unittest.main()
