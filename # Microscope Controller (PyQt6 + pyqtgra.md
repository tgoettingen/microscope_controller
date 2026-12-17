# Microscope Controller (PyQt6 + pyqtgraph)

This is a minimal but structured microscope control framework with:

- Layered architecture (devices, core, GUI)
- Simulation mode (mock hardware)
- Experiment setup (time-lapse + z-stack)
- Live camera image display
- Live detector time-series plot
- PyQt6 + pyqtgraph GUI with tabs and menus

It is intended as a starting point for building a real microscope automation system.

## Hardware profiles

Use **File → Configure Hardware…** to edit the active device profile without
editing JSON. The form covers the Standa XY stage, simulated devices, serial
voltage detectors, multimeters, and excitation controllers. Serial-port fields
offer detected ports and still allow manual entry. The editor validates the
profile, saves it, then safely releases and reconnects the devices.

Each device page has a **Test connection** button. It probes the selected device
in the background and reports whether it responded; stage tests read positions
without commanding motion, and the multimeter probe only queries its identity.
The profile summary lists selected physical devices and whether each is already
in the profile or pending save. Connection tests are temporary and do not leave
the probe session connected.

The camera tab supports the simulated camera and OpenCV webcam capture. Choose
directly from the detected cameras; entries include the device name, USB
vendor/product ID, device/instance ID, and maximum resolution when available.
This helps distinguish identical cameras. The selected device ID is saved and
resolved when the profile is connected; use **Refresh cameras** after attaching
a camera and **Test connection** to verify it.

For supported ComPort voltage meters, use **Meter rate** in the Strip Chart
panel to select 20, 45, 90, 175, 330, 600, or 1000 SPS. **Apply & restart**
writes the meter's persistent rate setting, restarts the meter, and verifies
the active rate. Stop all measurements before applying a change. The selected
rate also updates the current session's host polling rate; `reader_hz` in the
hardware profile remains the setting used when that profile is loaded again.
Focus, light source, and filter wheel currently have simulated drivers only;
selecting a real device for those components requires adding a hardware driver
to the application first. Existing profiles can still be loaded with
**File → Load Hardware Config…**.

### Adding a device driver

New drivers can register their role, config fields, and factory builder
together. Import the registration module during application startup, before
opening the hardware editor or building devices:

```python
from core.device_registry import DeviceField, DeviceType, register_device_type

register_device_type(DeviceType(
    role="camera",
    device_type="my_camera",
    label="My Camera",
    description="Connects to a camera by its device address.",
    fields=(
        DeviceField("address", "Device address", required=True),
        DeviceField("exposure_ms", "Exposure (ms)", kind="number", default=20.0,
                    minimum=0.01, maximum=60000.0),
    ),
    builder=lambda config: MyCamera(
        address=config["address"],
        exposure_ms=config["exposure_ms"],
    ),
    test_connection=lambda config: my_camera_health_check(config["address"]),
))
```

The same registration adds the device type and fields to **Configure
Hardware…** and dispatches matching profiles to its builder. Supported field
kinds are `text`, `serial`, `number`, `integer`, `boolean`, and `choice`.
Roles are `stage`, `focus`, `camera`, `light`, `filter_wheel`, `detector`,
and `excitation`. A detector or excitation driver may be configured as a
single object or as an entry in its list. Hardware objects must implement the
same device interface and `disconnect()` lifecycle expected by that role.
Provide `test_connection` when your driver requires a protocol-specific health
check; it should return a short success description and close any temporary
connection before returning. Without one, the editor tries `connect()` and
`disconnect()` on a temporary device instance.

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

## log file in mac
/Users/haisenta/.microscope_controller/logs

## log file in windows
C:\Users\YourUsername\AppData\Local\microscope_controller\logs
