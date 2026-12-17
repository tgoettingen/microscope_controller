from __future__ import annotations

import unittest
from unittest.mock import Mock, call, patch

from devices.voltage_meter_comport import ComPort


class ComPortProtocolTests(unittest.TestCase):
    def test_dual_channel_frame_uses_configured_gain(self):
        frame1 = bytes.fromhex("0A01 001234 46 010A")
        frame2 = bytes.fromhex("0A02 001234 46 010A")

        channel1 = ComPort.parse_frame(frame1, gain=601)
        channel2 = ComPort.parse_frame(frame2, gain=601)

        self.assertIsNotNone(channel1)
        self.assertIsNotNone(channel2)
        self.assertEqual(channel1["channel"], 1)
        self.assertEqual(channel2["channel"], 2)

    def test_channel_values_can_be_read_independently(self):
        detector = ComPort(port="COM_TEST", mode=1)
        detector._channel_scaled_values = {1: 1.25, 2: 2.5}

        self.assertEqual(detector.read_channel_value(1), 1.25)
        self.assertEqual(detector.read_channel_value(2), 2.5)
        self.assertEqual(detector.read_value(), 1.25)

    def test_dual_meter_exposes_two_gui_detector_ids(self):
        detector = ComPort(port="COM_TEST", mode=0)
        detector.product_id = 2
        self.assertEqual(detector.get_detector_ids(), ["COM_TEST CH1", "COM_TEST CH2"])

    def test_configured_channel_count_exposes_dual_ids_before_firmware_detection(self):
        detector = ComPort(port="COM_TEST", name="vm11", channel_count=2)
        self.assertEqual(detector.get_detector_ids(), ["vm11 CH1", "vm11 CH2"])

        detector.product_id = 1
        self.assertEqual(detector.get_detector_ids(), ["vm11"])

    def test_configured_dual_channel_samples_use_registered_ids_before_firmware_detection(self):
        detector = ComPort(port="COM_TEST", name="vm11", channel_count=2)
        received_ids = []
        detector.sample_received.connect(
            lambda detector_id, _timestamp, _value: received_ids.append(detector_id)
        )

        for channel in (1, 2):
            detector._record_sample({
                "channel": channel,
                "voltage": 1.0,
                "timestamp": float(channel),
                "raw_bytes": b"",
                "temperature_raw": b"",
                "adc_raw": channel,
            })

        self.assertEqual(received_ids, ["vm11 CH1", "vm11 CH2"])

    def test_channel_count_must_be_supported(self):
        with self.assertRaises(ValueError):
            ComPort(port="COM_TEST", channel_count=3)

    def test_read_sample_rate_decodes_current_and_next_start_values(self):
        detector = ComPort(port="COM_TEST")
        with patch.object(
            detector,
            "send_command",
            return_value={
                "command": 4,
                "success": True,
                "status": 0,
                "data": b"\x00\x06",
            },
        ) as send_command:
            self.assertEqual(
                detector.read_sample_rate(),
                {"current_sps": 20, "next_start_sps": 1000},
            )

        send_command.assert_called_once_with(ComPort.SAMPLE_RATE_READ_COMMAND)

    def test_set_sample_rate_writes_code_and_confirms_pending_rate(self):
        detector = ComPort(port="COM_TEST")
        with patch.object(
            detector,
            "send_command",
            side_effect=[
                {
                    "command": 5,
                    "success": True,
                    "status": 0,
                    "data": b"",
                },
                {
                    "command": 4,
                    "success": True,
                    "status": 0,
                    "data": b"\x00\x06",
                },
            ],
        ) as send_command:
            result = detector.set_sample_rate(1000)

        self.assertEqual(result, {"current_sps": 20, "next_start_sps": 1000})
        self.assertEqual(
            send_command.call_args_list,
            [
                call(ComPort.SAMPLE_RATE_SET_COMMAND, b"\x06"),
                call(ComPort.SAMPLE_RATE_READ_COMMAND),
            ],
        )

    def test_set_sample_rate_rejects_unsupported_rate_before_sending(self):
        detector = ComPort(port="COM_TEST")
        with patch.object(detector, "send_command") as send_command:
            with self.assertRaises(ValueError):
                detector.set_sample_rate(900)

        send_command.assert_not_called()

    def test_apply_sample_rate_restarts_meter_and_verifies_active_rate(self):
        detector = ComPort(port="COM_TEST")
        with (
            patch.object(detector, "connect") as connect,
            patch.object(detector, "disconnect") as disconnect,
            patch.object(
                detector,
                "read_sample_rate",
                side_effect=[
                    {"current_sps": 20, "next_start_sps": 20},
                    {"current_sps": 1000, "next_start_sps": 1000},
                ],
            ),
            patch.object(
                detector,
                "set_sample_rate",
                return_value={"current_sps": 20, "next_start_sps": 1000},
            ) as set_sample_rate,
            patch.object(
                detector,
                "send_command",
                return_value={
                    "command": 1,
                    "success": True,
                    "status": 0,
                    "data": b"",
                },
            ) as send_command,
            patch("devices.voltage_meter_comport.time.sleep") as sleep,
        ):
            result = detector.apply_sample_rate(1000)

        self.assertEqual(result, {"current_sps": 1000, "next_start_sps": 1000})
        self.assertEqual(detector.reader_hz, 1000.0)
        set_sample_rate.assert_called_once_with(1000)
        send_command.assert_called_once_with(ComPort.SOFTWARE_RESET_COMMAND)
        self.assertEqual(
            connect.call_args_list,
            [call(query_firmware=False), call(query_firmware=False)],
        )
        self.assertEqual(disconnect.call_count, 2)
        sleep.assert_called_once_with(ComPort.RESET_DELAY_S)


class ComPortDisconnectTests(unittest.TestCase):
    def test_disconnect_flushes_and_closes_port_then_clears_parser_state(self):
        detector = ComPort(port="COM_TEST")
        serial_port = Mock()
        detector.ser = serial_port
        detector.connected = True
        detector._rx_buffer.extend(b"stale frame bytes")
        detector._ring_buffer.append({"voltage": 1.0})
        detector._last_value = 1.0
        detector._last_scaled_value = 1.0
        detector._last_temperature = b"temp"
        detector._last_timestamp = 123.0

        detector.disconnect()

        serial_port.cancel_read.assert_called_once()
        serial_port.reset_input_buffer.assert_called_once()
        serial_port.reset_output_buffer.assert_called_once()
        serial_port.close.assert_called_once()
        self.assertIsNone(detector.ser)
        self.assertFalse(detector.connected)
        self.assertEqual(detector._rx_buffer, bytearray())
        self.assertEqual(len(detector._ring_buffer), 0)
        self.assertIsNone(detector._last_value)
        self.assertIsNone(detector._last_scaled_value)
        self.assertIsNone(detector._last_temperature)
        self.assertIsNone(detector._last_timestamp)

    def test_stop_retains_reference_if_reader_has_not_exited(self):
        detector = ComPort(port="COM_TEST")

        class StillRunningThread:
            def is_alive(self):
                return True

            def join(self, timeout=None):
                self.timeout = timeout

        reader = StillRunningThread()
        detector._thread = reader
        detector.running = True

        detector.stop()

        self.assertIs(detector._thread, reader)
        self.assertFalse(detector.running)
        self.assertTrue(detector._stop_event.is_set())
        self.assertGreaterEqual(reader.timeout, 1.0)


if __name__ == "__main__":
    unittest.main()
