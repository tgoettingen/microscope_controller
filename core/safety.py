from __future__ import annotations

import logging
import threading


logger = logging.getLogger(__name__)


def send_emergency_commands(motion_devices, illumination_devices) -> list[threading.Thread]:
    """Issue supported stop/off commands without blocking the GUI thread."""
    threads = []

    def issue(device, method_name: str, action: str) -> None:
        name = getattr(device, "name", type(device).__name__)
        try:
            command = getattr(device, method_name, None)
        except Exception:
            logger.exception("Could not access %s command for %s", method_name, name)
            return
        if not callable(command):
            logger.error(
                "Emergency Stop could not %s %s: no %s command is available",
                action,
                name,
                method_name,
            )
            return

        def run_command() -> None:
            try:
                command()
                logger.info("Emergency Stop: %s %s", action, name)
            except Exception:
                logger.exception("Emergency Stop failed to %s %s", action, name)

        thread = threading.Thread(
            target=run_command,
            name=f"emergency-{action}-{name}",
            daemon=True,
        )
        thread.start()
        threads.append(thread)

    for device in motion_devices:
        issue(device, "stop", "stop")
    for device in illumination_devices:
        issue(device, "off", "switch off")
    return threads
