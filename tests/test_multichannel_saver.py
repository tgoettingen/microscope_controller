import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from utils.multichannel_saver import MultiChannelSaver
from utils.multichannel_h5 import load_phased
from utils.image_h5_saver import ImageH5Saver
from utils.stream_saver import StreamSaver
from version import APP_VERSION


class MultiChannelSaverTests(unittest.TestCase):
    def test_savers_record_software_and_firmware_versions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            firmware_versions = {
                "detector_a": {"firmware": "2026.1"},
                "stage:simulated": "simulated",
            }
            savers = [
                MultiChannelSaver(
                    temp_dir,
                    firmware_versions=firmware_versions,
                ),
                StreamSaver(
                    temp_dir,
                    "detector_a",
                    firmware_versions=firmware_versions,
                ),
                ImageH5Saver(
                    temp_dir,
                    firmware_versions=firmware_versions,
                ),
            ]
            paths = [saver.h5_path for saver in savers]
            for saver in savers:
                saver.close()

            for path in paths:
                with h5py.File(path, "r") as h5_file:
                    self.assertEqual(h5_file.attrs["software_version"], APP_VERSION)
                    self.assertEqual(
                        h5_file.attrs["firmware_versions"],
                        '{"detector_a": {"firmware": "2026.1"}, '
                        '"stage:simulated": "simulated"}',
                    )

    def test_appends_sequence_phases_to_one_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            base_path = Path(temp_dir) / "20261024_184900__multichannel_my_experiment"
            saver = MultiChannelSaver(temp_dir, base_path=base_path, flush_every=1)
            path = saver.h5_path

            saver.append_sample(
                "detector_a",
                1.0,
                2.0,
                {"state": {"X": 0.5}, "experiment_phase": "Pre experiment"},
            )
            saver.append_sample(
                "detector_a",
                2.0,
                3.0,
                {"state": {"X": 1.0}, "experiment_phase": "Main scan"},
            )
            saver.append_image(
                np.array([[1, 2], [3, 4]], dtype=np.uint8),
                {"timestamp": 2.0, "experiment_phase": "Main scan"},
            )
            saver.close()

            self.assertEqual(path.name, "20261024_184900__multichannel_my_experiment.h5")
            with h5py.File(path, "r") as h5_file:
                samples = h5_file["detectors/detector_a/data"][:]
                phases = h5_file["detectors/detector_a/experiment_phase"].asstr()[:]
                images = h5_file["images"][:]
                image_meta = h5_file["image_meta_json"].asstr()[:]

            self.assertEqual(samples[:, 1].tolist(), [2.0, 3.0])
            self.assertEqual(phases.tolist(), ["Pre experiment", "Main scan"])
            self.assertEqual(images[0].tolist(), [[1, 2], [3, 4]])
            self.assertIn("Main scan", image_meta[0])
            channels = load_phased(path)

            self.assertEqual(
                set(channels),
                {"detector_a [Pre experiment]", "detector_a [Main scan]"},
            )
            self.assertEqual(channels["detector_a [Pre experiment]"][:, 1].tolist(), [2.0])
            self.assertEqual(channels["detector_a [Main scan]"][:, 1].tolist(), [3.0])

    def test_load_phased_keeps_legacy_channel_name(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            saver = MultiChannelSaver(temp_dir, flush_every=1)
            path = saver.h5_path
            saver.append_sample("detector_a", 1.0, 2.0)
            saver.close()

            channels = load_phased(path)

            self.assertEqual(set(channels), {"detector_a"})
            self.assertEqual(channels["detector_a"][:, 1].tolist(), [2.0])

    def test_savers_choose_new_names_instead_of_overwriting(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            base_path = Path(temp_dir) / "measurement"

            first = MultiChannelSaver(temp_dir, base_path=base_path, flush_every=1)
            first_path = first.h5_path
            first.append_sample("detector_a", 1.0, 11.0)
            first.close()
            second = MultiChannelSaver(temp_dir, base_path=base_path, flush_every=1)
            second.append_sample("detector_a", 2.0, 22.0)
            second.close()

            self.assertEqual(second.h5_path.name, "measurement__2.h5")
            with h5py.File(first_path, "r") as h5_file:
                self.assertEqual(h5_file["detectors/detector_a/data"][:, 1].tolist(), [11.0])

            stream_base = Path(temp_dir) / "stream"
            first_stream = StreamSaver(temp_dir, "detector_a", base_path=stream_base)
            stream_path = first_stream.h5_path
            first_stream.append_sample(1.0, 11.0)
            first_stream.close()
            second_stream = StreamSaver(temp_dir, "detector_a", base_path=stream_base)
            second_stream.append_sample(2.0, 22.0)
            second_stream.close()

            self.assertEqual(second_stream.h5_path.name, "stream__2.h5")
            self.assertEqual(second_stream.ascii_path.name, "stream__2.txt")
            with h5py.File(stream_path, "r") as h5_file:
                self.assertEqual(h5_file["data"][:, 1].tolist(), [11.0])

            image_base = Path(temp_dir) / "camera"
            first_image = ImageH5Saver(temp_dir, base_path=image_base)
            image_path = first_image.h5_path
            first_image.append_image(np.array([[11]], dtype=np.uint8))
            first_image.close()
            second_image = ImageH5Saver(temp_dir, base_path=image_base)
            second_image.append_image(np.array([[22]], dtype=np.uint8))
            second_image.close()

            self.assertEqual(second_image.h5_path.name, "camera__2.h5")
            with h5py.File(image_path, "r") as h5_file:
                self.assertEqual(h5_file["images"][0].tolist(), [[11]])

    def test_custom_name_with_period_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            saver = MultiChannelSaver(
                temp_dir,
                base_path=Path(temp_dir) / "measurement.my_experiment",
            )
            path = saver.h5_path
            saver.close()

            self.assertEqual(path.name, "measurement.my_experiment.h5")


if __name__ == "__main__":
    unittest.main()
