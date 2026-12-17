import sys
import time
import threading
import json
import math
import os
import tempfile
from copy import deepcopy
import base64
from pathlib import Path
import logging
import uuid
import re

import importlib.util
import numpy as np

try:
   from version import APP_VERSION, APP_NAME
except Exception:
   APP_VERSION = "unknown"
   APP_NAME = "Microscope Controller"

# Prefer importing PyQt6. If it's importable, proceed. If not, give a helpful
# message guiding the user to install PyQt6 in the venv. Avoid failing based on
# distribution metadata (which can be present even after partial uninstalls).
try:
   from PyQt6 import QtWidgets, QtCore
   from PyQt6.QtGui import QAction, QActionGroup
   from PyQt6.QtCore import Qt
except Exception:
   # PyQt6 not importable — check whether PyQt5 is present to give targeted advice
   if importlib.util.find_spec("PyQt5") is not None:
      sys.stderr.write(
         "PyQt6 is not importable but PyQt5 is present in the environment.\n"
         "This code is written for PyQt6. Install PyQt6 in the active venv: `pip install PyQt6`.\n"
      )
   else:
      sys.stderr.write(
         "PyQt6 is not installed in the active Python environment.\n"
         "Install it in the project's venv: `pip install PyQt6`.\n"
      )
   sys.exit(1)

# Make this module runnable both ways:
# - as a script: `python gui/mainwindow.py` (needs repo root on sys.path for `core`)
# - as a module: `python -m gui.mainwindow` (needs `gui/` on sys.path for `tabs`)
try:
   _repo_root = Path(__file__).resolve().parents[1]
   _gui_dir = Path(__file__).resolve().parent
   for _p in (str(_repo_root), str(_gui_dir)):
      if _p not in sys.path:
         sys.path.insert(0, _p)
except Exception:
   pass

from core.factory import load_config, save_config
from gui.dialogs.hardware_config_dialog import HardwareConfigDialog
from core.device_session import DeviceSession
from core.orchestrator import Orchestrator
from core.safety import send_emergency_commands
from core.run_checkpoint import RunCheckpoint
from core.config_validation import (
   ConfigurationValidationError,
   validate_multiaxis_scan_data,
)
from core.experiment import (
   ExperimentDefinition, Position, ChannelConfig,
   TimeLapseConfig, ZStackConfig,
)
from core.multiaxis import (
   AxisConfig,
   MultiAxisExperiment, MultiAxisRunner,
   XAxis, YAxis, ZAxis,
   ChannelAxis, CameraAxis, DetectorAxis, RoundAxis, ExcitationAxis,
)

# Plugin system imports
try:
   from plugins.plugin_manager import get_plugin_manager
   from plugins.base_plugin import PluginData
   PLUGINS_AVAILABLE = True
except Exception:
   PLUGINS_AVAILABLE = False
   logger.warning("Plugin system not available")

try:
   from tabs.experiment_tab import ExperimentTab
   from tabs.live_tab import LiveTab
   from tabs.multiaxis_tab import MultiAxisTab
   from tabs.camera_control_tab import CameraControlTab
   from tabs.multiview_camera_tab import MultiViewCameraTab
   from tabs.multiview_control_tab import MultiViewControlTab
   from tabs.plugin_panel import PluginPanel
except Exception:
   from gui.tabs.experiment_tab import ExperimentTab
   from gui.tabs.live_tab import LiveTab
   from gui.tabs.multiaxis_tab import MultiAxisTab
   from gui.tabs.camera_control_tab import CameraControlTab
   from gui.tabs.multiview_camera_tab import MultiViewCameraTab
   from gui.tabs.multiview_control_tab import MultiViewControlTab
   from gui.tabs.plugin_panel import PluginPanel

# ── Saving toggle ────────────────────────────────────────────────────────────
# Set to False to completely disable HDF5/CSV saving (useful for debugging UI).
_SAVING_ENABLED = True
# ─────────────────────────────────────────────────────────────────────────────

logger = logging.getLogger(__name__)

StreamSaver = None
MultiChannelSaver = None
ImageH5Saver = None
_hdf5_plugin_directory: tempfile.TemporaryDirectory | None = None


def _configure_hdf5_plugin_path() -> None:
   """Avoid slow default HDF5 plugin discovery unless explicitly configured."""
   global _hdf5_plugin_directory
   if os.environ.get("HDF5_PLUGIN_PATH", "").strip():
      return
   if _hdf5_plugin_directory is None:
      _hdf5_plugin_directory = tempfile.TemporaryDirectory(
         prefix="microscope_controller_hdf5_plugins_"
      )
      os.environ["HDF5_PLUGIN_PATH"] = _hdf5_plugin_directory.name
      logger.info(
         "HDF5_PLUGIN_PATH is unset; limiting filter discovery to the bundled filters"
      )


def _load_saver_classes() -> None:
   """Load HDF5 savers only when acquisition starts, not during GUI startup."""
   global StreamSaver, MultiChannelSaver, ImageH5Saver
   if StreamSaver is not None and ImageH5Saver is not None:
      return

   _configure_hdf5_plugin_path()
   try:
      from utils.stream_saver import StreamSaver as stream_saver
      from utils.image_h5_saver import ImageH5Saver as image_h5_saver
   except Exception as exc:
      logger.exception("Could not load HDF5 acquisition savers")
      raise RuntimeError(f"Could not load acquisition saving support: {exc}") from exc

   try:
      from utils.multichannel_saver import MultiChannelSaver as multichannel_saver
   except Exception:
      logger.exception("Multi-channel HDF5 saver is unavailable")
      multichannel_saver = None

   StreamSaver = stream_saver
   ImageH5Saver = image_h5_saver
   MultiChannelSaver = multichannel_saver


def _resolve_motors(device_map: dict, params: dict):
    """Resolve an axis's motor names into parallel device + mode lists.

    Returns ``(motor_devices, motor_modes)`` where ``motor_modes[i]`` is the
    per-device run mode ("synchronized"/"sequential") for ``motor_devices[i]``.
    Names that do not resolve to a device are skipped so both lists stay
    aligned.
    """
    names = params.get("motors", []) or []
    modes_map = params.get("motor_modes", {}) or {}
    default_mode = params.get("motor_mode", "sequential")
    if default_mode not in ("synchronized", "sequential"):
        default_mode = "sequential"
    motor_devices = []
    motor_modes = []
    for n in names:
        dev = device_map.get(n)
        if dev is not None:
            motor_devices.append(dev)
            motor_modes.append(modes_map.get(n, default_mode))
    return motor_devices, motor_modes


class MainWindow(QtWidgets.QMainWindow):
   # Thread-safe delivery of multi-axis detector samples into the GUI thread
   multiaxis_sample = QtCore.pyqtSignal(str, object, float)
   multiaxis_progress_changed = QtCore.pyqtSignal(str)
   multiaxis_sequence_advance = QtCore.pyqtSignal()
   stage_position_read_completed = QtCore.pyqtSignal(object)
   measurement_state_changed = QtCore.pyqtSignal(object)
   run_checkpoint_state_changed = QtCore.pyqtSignal(object)
   hardware_config_build_completed = QtCore.pyqtSignal(str, object, object)
   acquisition_savers_loaded = QtCore.pyqtSignal(object)
   comport_sample_rate_completed = QtCore.pyqtSignal(int, object)

   def __init__(self, config_path: str = "config/default_devices.json"):
      super().__init__()
      self.setWindowTitle("Microscope Control System")

      try:
         logger.info("MainWindow init (config=%s)", config_path)
      except Exception:
         pass

      # Paths supplied on the command line (or defaults)
      self._config_path = config_path
      self._startup_hardware_build = False
      try:
         self._config_filename = Path(config_path).name  # Store config filename for title
      except Exception:
         self._config_filename = "config"  # Fallback if path processing fails
      self._experiment_filename: str | None = None  # Store experiment filename for title

      # Current detector selection coming from MultiAxisTab.
      # None => no filtering (show all); set[str] => show only these ids.
      self._selected_detectors_for_display: set[str] | None = None
      self._emergency_stop_latched = False
      self._hardware_build_thread: threading.Thread | None = None
      self._sample_rate_thread: threading.Thread | None = None
      self._sample_rate_setting_active = False
      self._sample_rate_progress_dialog: QtWidgets.QProgressDialog | None = None
      self._saver_load_thread: threading.Thread | None = None
      self._saver_classes_loading = False
      self._saver_load_error: Exception | None = None
      self._pending_saver_start: tuple[str, tuple] | None = None

      self.orch_thread: threading.Thread | None = None
      self.orch: Orchestrator | None = None

      self.multi_runner: MultiAxisRunner | None = None
      self.multi_thread: threading.Thread | None = None
      self._multi_point_count = 0
      self._multi_run_checkpoint: RunCheckpoint | None = None
      self._multi_resume_output_id: str | None = None
      self._multi_sequence_remaining: list[tuple[str, dict]] = []
      self._multi_sequence_active = False
      self._multi_sequence_output_dir: Path | None = None
      self._multi_sequence_base_path: Path | None = None
      self._multi_sequence_measurement_id: str | None = None
      self._multi_sequence_saver = None

      # Hardware currently reserved by an active run. Each entry is a tuple of
      # (detector-id set, motor-name set). None => that run is not active.
      # Used to let strip-chart and multi-axis run concurrently only when their
      # hardware does not overlap.
      self._strip_reserved: tuple[set[str], set[str]] | None = None
      self._multi_reserved: tuple[set[str], set[str]] | None = None
      # True while the active multi-axis run owns the stream/multichannel savers
      # (i.e. it actually records detector data). A detector-less multi-axis scan
      # that coexists with a running strip chart must not tear down the strip
      # chart's savers.
      self._multi_owns_stream_savers: bool = False

      # Multi-view (camera) scan runner
      self.multiview_runner: MultiAxisRunner | None = None
      self.multiview_thread: threading.Thread | None = None

      # Device tracking for multi-axis
      self.devices_built = False
      self.devices_released = True
      self.device_session = DeviceSession()
      self.cam = None
      self.cameras = []
      self.stage = None
      self.focus = None
      self.light = None
      self.fw = None
      self.det = None

      self._t0 = time.time()
      self.stream_savers: dict[str, StreamSaver] = {}
      self._mc_saver = None  # MultiChannelSaver instance when active
      self._measurement_id: str | None = None  # Universal ID for current measurement
      self._last_measurement_paths: list[str] = []
      self._last_measurement_label: str | None = None
      self._playback_speed: float = 1.0
      self._measurement_state: str = "Finished"
      self._measurement_kind: str = "Idle"
      self._measurement_status_label: QtWidgets.QLabel | None = None
      self.image_saver: ImageH5Saver | None = None
      self._image_saver_out_dir: Path | None = None
      self._image_save_error_reported = False

      # Webcam preview (UI-only camera control)
      self._webcam = None
      self._webcam_live = False
      self._webcam_index = 0
      self._webcam_timer: QtCore.QTimer | None = None

      # Stage position update timer for status bar (500ms when multiaxis not running)
      self._stage_position_timer: QtCore.QTimer | None = None
      self._stage_position_label: QtWidgets.QLabel | None = None
      self._stage_position_poll_in_flight = False

      # Thread-safe camera settings snapshot (used by worker threads)
      self._camera_exposure_ms: float = 20.0

      # Multi-view camera capture toggle (do not read Qt widgets from worker threads)
      self._multiview_capture_enabled: bool = True
      self._multiview_save_enabled: bool = False

      # Plugin system
      self._plugin_manager = None
      if PLUGINS_AVAILABLE:
         try:
            self._plugin_manager = get_plugin_manager()
            # Load default plugin directories
            from pathlib import Path
            plugin_dir = Path(__file__).parent.parent / "plugins"
            if plugin_dir.exists():
               self._plugin_manager.add_plugin_directory(plugin_dir)
            # Load custom plugin directory
            custom_plugin_dir = Path(__file__).parent.parent / "plugin"
            if custom_plugin_dir.exists():
               self._plugin_manager.add_plugin_directory(custom_plugin_dir)
               logger.info(f"Added custom plugin directory: {custom_plugin_dir}")
            else:
               logger.warning(f"Custom plugin directory not found: {custom_plugin_dir}")
            
            # Check if load plugins is enabled in config
            load_plugins = False  # Default to False
            try:
               if isinstance(self.config, dict):
                  load_plugins = self.config.get("load_plugins", False)
            except Exception:
               pass
            
            if load_plugins:
               # Discover plugins
               discovered = self._plugin_manager.discover_plugins()
               logger.info(f"Discovered {len(discovered)} plugins")
               
               # Auto-load all custom plugins
               loaded_count = self._plugin_manager.auto_load_custom_plugins()
               logger.info(f"Auto-loaded {loaded_count} custom plugins")
               
               # Also load built-in plugins (from plugins/builtin directory)
               builtin_count = self._plugin_manager.load_builtin_plugins()
               logger.info(f"Loaded {builtin_count} built-in plugins")
               
               # Log all loaded plugins
               for plugin_name, plugin in self._plugin_manager.get_all_plugins().items():
                  logger.info(f"Available plugin: {plugin_name} (enabled={plugin.enabled})")
            else:
               logger.info("Plugin loading is disabled in hardware config")
               
               # Still discover plugins to make them available for manual loading
               discovered = self._plugin_manager.discover_plugins()
               logger.info(f"Discovered {len(discovered)} plugins (plugin loading disabled)")
               
               # Load built-in plugins only (user can manually enable them)
               builtin_count = self._plugin_manager.load_builtin_plugins()
               logger.info(f"Loaded {builtin_count} built-in plugins (plugin loading disabled)")
               
               for plugin_name, plugin in self._plugin_manager.get_all_plugins().items():
                  logger.info(f"Available plugin: {plugin_name} (enabled={plugin.enabled})")
         except Exception as e:
            logger.warning(f"Failed to initialize plugin manager: {e}")

      # Layout persistence
      # - "original" layout: a deterministic "full" dock arrangement shipped in code
      # - "default" layout: auto-saved on every exit (and can be explicitly saved)
      self._original_layout_state: object | None = None
      self._original_layout_geometry: object | None = None
      self._build_ui()
      self.comport_sample_rate_completed.connect(
         self._on_comport_sample_rate_completed
      )
      self.acquisition_savers_loaded.connect(self._on_acquisition_savers_loaded)
      self.hardware_config_build_completed.connect(
         self._on_hardware_config_build_completed
      )
      self.stage_position_read_completed.connect(
         self._apply_stage_position_read
      )
      self.measurement_state_changed.connect(self._apply_measurement_state)
      self.run_checkpoint_state_changed.connect(self._apply_run_checkpoint_state)
      self._last_run_checkpoint_path: str | None = None
      self._recovery_available = False
      self._set_measurement_state("Finished", kind="Idle")
      self._apply_full_layout()
      self._capture_original_layout()
      self._load_layout(kind="default")
      
      # Sync View menu checks after layout restoration
      self._sync_view_menu_checks()
      
      # Final sync after everything is initialized (using QTimer to ensure it runs after all events)
      QtCore.QTimer.singleShot(100, self._sync_view_menu_checks)
      
      # Update window title with loaded filenames
      self._update_window_title()
      
      # Open devices in the background so the window and its menus stay responsive.
      self._startup_hardware_build = True
      try:
         self._build_devices_in_background(self._config_path)
      except Exception as e:
         self._startup_hardware_build = False
         logger.warning("Failed to start device initialization on startup: %s", e)
      
   def _reload_visible_panels_after_init(self):
      """Reload visible panels after initialization with existing devices (if already built)."""
      try:
         # Only reload if devices are already built
         if not self.devices_built or self.devices_released:
            logger.info("Devices not built yet, skipping panel reload after init")
            return
         
         # Reload Stage Control panel if visible
         if (
            (hasattr(self, 'stage_control_dock') and self.stage_control_dock.isVisible())
            or (hasattr(self, 'z_position_dock') and self.z_position_dock.isVisible())
         ):
            if hasattr(self, 'stage_control_tab') and self.stage_control_tab:
               logger.info("Reloading Stage Control panel after initialization")
               self.stage_control_tab.set_stage(self.stage)
               self.stage_control_tab.set_focus(self.focus)
               self.stage_control_tab.set_config_path(self._config_path)
         
         # Reload Stage Calibration panel if visible
         if hasattr(self, 'stage_calibration_dock') and self.stage_calibration_dock.isVisible():
            if hasattr(self, 'stage_calibration_tab') and self.stage_calibration_tab:
               logger.info("Reloading Stage Calibration panel after initialization")
               self.stage_calibration_tab.set_stage(self.stage)
               self.stage_calibration_tab.set_config_path(self._config_path)
         
         # Reload Excitation Control panel if visible
         if hasattr(self, 'excitation_control_dock') and self.excitation_control_dock.isVisible():
            if hasattr(self, 'excitation_control_tab') and self.excitation_control_tab:
               logger.info("Reloading Excitation Control panel after initialization")
               self.excitation_control_tab.set_excitation_devices(self.excitation)
               
      except Exception as e:
         logger.exception("Failed to reload visible panels after initialization: %s", e)

   def _update_window_title(self):
      """Update window title to show config and experiment filenames."""
      try:
         title_parts = ["Microscope Control System"]
         
         # Add config filename if available
         if hasattr(self, '_config_filename') and self._config_filename:
            title_parts.append(f": {self._config_filename}")
         
         # Add experiment filename if available
         if hasattr(self, '_experiment_filename') and self._experiment_filename:
            title_parts.append(f": {self._experiment_filename}")
         
         self.setWindowTitle("".join(title_parts))
         logger.info("Window title updated: %s", "".join(title_parts))
      except Exception as e:
         logger.warning("Failed to update window title: %s", e)


   def _set_measurement_state(self, state: str, kind: str | None = None) -> None:
      """Request a thread-safe update of the measurement state indicator."""
      try:
         self.measurement_state_changed.emit({"state": str(state), "kind": kind})
      except Exception:
         pass

   @QtCore.pyqtSlot(str)
   def _set_multiaxis_progress_text(self, text: str) -> None:
      label = getattr(self, "_multiaxis_progress_label", None)
      if label is not None:
         label.setText(text)


   @QtCore.pyqtSlot(object)
   def _apply_measurement_state(self, payload: object) -> None:
      """Apply measurement state text on the GUI thread."""
      try:
         if isinstance(payload, dict):
            state = payload.get("state", "Finished")
            kind = payload.get("kind", None)
         else:
            state = payload
            kind = None
         normalized = str(state).strip().title() if state is not None else "Finished"
      except Exception:
         normalized = "Finished"
         kind = None
      if normalized not in {"Running", "Finished"}:
         normalized = "Finished"

      if kind is None:
         kind_text = str(getattr(self, "_measurement_kind", "Idle") or "Idle")
      else:
         try:
            kind_text = str(kind).strip() or "Idle"
         except Exception:
            kind_text = "Idle"

      self._measurement_state = normalized
      self._measurement_kind = kind_text

      if kind_text == "Multi-Axis":
         try:
            self.multi_tab.set_scan_running(normalized == "Running")
         except Exception:
            pass

      # Release hardware reservations when a run finishes so the other mode's
      # start button can be re-enabled. Done before any early return below.
      if normalized == "Finished":
         if kind_text == "Strip Chart":
            self._strip_reserved = None
         elif kind_text == "Multi-Axis":
            self._multi_reserved = None
      self._refresh_run_button_states()
      self._set_checkpoint_resume_enabled(
         normalized == "Finished"
         and not getattr(self, "_emergency_stop_latched", False)
      )

      lbl = getattr(self, "_measurement_status_label", None)
      if lbl is None:
         return
      try:
         if normalized == "Running":
            lbl.setText(f"Measurement: {normalized} ({kind_text})")
         else:
            if kind_text and kind_text != "Idle":
               lbl.setText(f"Measurement: {normalized} ({kind_text})")
            else:
               lbl.setText(f"Measurement: {normalized}")
      except Exception:
         pass

      # Control stage position polling while multi-axis scans own the position display.
      try:
         is_multiaxis_running = (
            normalized == "Running"
            and kind_text in {"Multi-Axis", "Multi View"}
         )
         if is_multiaxis_running:
            self._stop_stage_position_timer()
         else:
            self._start_stage_position_timer()
      except Exception:
         logger.exception("Could not update stage position polling state")

   @QtCore.pyqtSlot(object)
   def _apply_run_checkpoint_state(self, payload: object) -> None:
      if not isinstance(payload, dict):
         logger.error("Ignoring invalid run checkpoint status payload")
         return
      status = payload.get("status")
      label = getattr(self, "_run_recovery_status_label", None)
      if status == "interrupted":
         path = payload.get("path")
         if not isinstance(path, str) or not path:
            logger.error("Interrupted run checkpoint status is missing its path")
            return
         self._last_run_checkpoint_path = path
         self._recovery_available = True
         completed = payload.get("completed_points", 0)
         phase = payload.get("phase", "Multi-Axis")
         if label is not None:
            label.setText(f"Recovery available: {completed} points ({phase})")
            label.setToolTip(
               f"Checkpoint: {path}\nResume skips completed points and repeats "
               "any point that was underway when the run stopped."
            )
         button = getattr(self, "_run_checkpoint_resume_button", None)
         if button is not None:
            button.setText("Resume latest")
            button.setToolTip("Resume the most recently interrupted multi-axis scan.")
         self._set_checkpoint_resume_enabled(
            self._measurement_state == "Finished"
            and not self._emergency_stop_latched
         )
      elif status == "completed":
         self._last_run_checkpoint_path = None
         self._recovery_available = False
         if label is not None:
            label.setText("Recovery: choose a checkpoint to resume")
            label.setToolTip("Use this action to find an interrupted scan from an earlier session.")
         button = getattr(self, "_run_checkpoint_resume_button", None)
         if button is not None:
            button.setText("Find checkpoint…")
            button.setToolTip("Find a multi-axis checkpoint to resume.")
         self._set_checkpoint_resume_enabled(
            self._measurement_state == "Finished"
            and not self._emergency_stop_latched
         )
      elif status == "running":
         self._last_run_checkpoint_path = payload.get("path")
         self._recovery_available = False
         if label is not None:
            label.setText("Recovery: scan running")
            label.setToolTip("A checkpoint is being updated as scan points complete.")
         self._set_checkpoint_resume_enabled(False)
      elif status == "error":
         self._recovery_available = False
         self._last_run_checkpoint_path = None
         if label is not None:
            label.setText("Recovery status error — inspect run log")
            label.setToolTip(
               f"Checkpoint update failed. Inspect this file before attempting recovery: "
               f"{payload.get('path', 'path unavailable')}"
            )
         self._set_checkpoint_resume_enabled(False)
      else:
         logger.error("Ignoring unsupported run checkpoint status: %r", status)

   def _set_checkpoint_resume_enabled(self, enabled: bool) -> None:
      button = getattr(self, "_run_checkpoint_resume_button", None)
      if button is not None:
         button.setEnabled(bool(enabled))


   # ----------------- hardware reservation / run gating -----------------

   def _all_detector_ids(self) -> list[str]:
      """Return every detector id known to the application.

      Strip-chart acquisition reads *all* detectors, so this is the set of
      detectors the strip chart will use.
      """
      ids: list[str] = []
      try:
         det = getattr(self, "det", None)
         if isinstance(det, list):
            detectors = det
         elif det is not None:
            detectors = [det]
         else:
            detectors = []
         for d in detectors:
            try:
               if hasattr(d, "get_detector_ids"):
                  ids.extend(str(detector_id) for detector_id in d.get_detector_ids())
               else:
                  ids.append(str(getattr(d, "name", getattr(d, "port", "detector"))))
            except Exception:
               ids.append(str(getattr(d, "name", getattr(d, "port", "detector"))))
      except Exception:
         ids = []
      if ids:
         return ids
      # Devices not built yet: fall back to the tab's available-detector list.
      try:
         if hasattr(self.multi_tab, "get_available_detectors"):
            return list(self.multi_tab.get_available_detectors())
      except Exception:
         pass
      return []

   @staticmethod
   def _detector_ids_for_device(detector) -> list[str]:
      if detector is None:
         return []
      get_detector_ids = getattr(detector, "get_detector_ids", None)
      if callable(get_detector_ids):
         return [str(detector_id) for detector_id in get_detector_ids()]
      return [str(getattr(detector, "name", getattr(detector, "port", "detector")))]

   def _detector_ids_for_devices(self, detector_obj=None) -> list[str]:
      if detector_obj is None:
         detector_obj = getattr(self, "det", None)
      detectors = detector_obj if isinstance(detector_obj, list) else [detector_obj]
      return [
         detector_id
         for detector in detectors
         for detector_id in self._detector_ids_for_device(detector)
      ]

   @staticmethod
   def _is_simulated_hardware(device) -> bool:
      candidate = device
      seen = set()
      while candidate is not None and id(candidate) not in seen:
         seen.add(id(candidate))
         if type(candidate).__name__.lower().startswith(("simulated", "mock")):
            return True
         if any(
            getattr(candidate, flag, False) is True
            for flag in ("is_simulated", "simulate", "_simulate")
         ):
            return True
         candidate = next(
            (
               getattr(candidate, attribute, None)
               for attribute in ("_stage", "_focus", "_light", "_source")
               if getattr(candidate, attribute, None) is not None
            ),
            None,
         )
      return False

   @staticmethod
   def _reported_hardware_version(device, include_generic_version=True):
      candidate = device
      seen = set()
      while candidate is not None and id(candidate) not in seen:
         seen.add(id(candidate))
         attributes = ("firmware_version", "firmware")
         if include_generic_version:
            attributes += ("version",)
         for attribute in attributes:
            version = getattr(candidate, attribute, None)
            if version is not None and not callable(version):
               return version
         candidate = next(
            (
               getattr(candidate, attribute, None)
               for attribute in ("_stage", "_focus", "_light", "_source")
               if getattr(candidate, attribute, None) is not None
            ),
            None,
         )
      return None

   def _configured_hardware_groups(self):
      return (
         ("camera", "Cameras", getattr(self, "cameras", None) or getattr(self, "cam", None)),
         ("stage", "Stage", getattr(self, "stage", None)),
         ("focus", "Focus", getattr(self, "focus", None)),
         ("light", "Light", getattr(self, "light", None)),
         ("filter_wheel", "Filter wheel", getattr(self, "fw", None)),
         ("detector", "Detectors", getattr(self, "det", None)),
         ("excitation", "Excitation", getattr(self, "excitation", None)),
      )

   def _firmware_versions_for_hardware(self) -> dict[str, object]:
      versions = {}
      for role, _group_name, devices in self._configured_hardware_groups():
         if not isinstance(devices, (list, tuple)):
            devices = [devices]
         for device in devices:
            if device is None:
               continue
            name = str(
               getattr(device, "name", None)
               or getattr(device, "port", None)
               or type(device).__name__
            )
            if self._is_simulated_hardware(device):
               version = "simulated"
            else:
               version = self._reported_hardware_version(
                  device,
                  include_generic_version=False,
               )
            versions[f"{role}:{name}"] = version if version is not None else "unknown"
      return versions

   @staticmethod
   def _detector_ids_from_config(config: dict) -> list[str]:
      detector_cfg = config.get("detector", [])
      entries = detector_cfg if isinstance(detector_cfg, list) else [detector_cfg]
      detector_ids = []
      for index, entry in enumerate(entries):
         if not isinstance(entry, dict):
            continue
         name = str(entry.get("name") or entry.get("port") or f"detector{index + 1}")
         if entry.get("channel_count") == 2:
            detector_ids.extend([f"{name} CH1", f"{name} CH2"])
         else:
            detector_ids.append(name)
      return detector_ids

   @staticmethod
   def _expand_detector_selections(selected: list[str], available: list[str]) -> list[str]:
      expanded = []
      for detector_id in selected:
         if detector_id in available:
            expanded.append(detector_id)
            continue
         channel_ids = [
            available_id
            for available_id in available
            if available_id.startswith(f"{detector_id} CH")
         ]
         expanded.extend(channel_ids or [detector_id])
      return list(dict.fromkeys(expanded))

   def _strip_chart_hardware(self) -> tuple[set[str], set[str]]:
      """(detectors, motors) the strip chart will use.

      The strip chart polls every detector and never moves motors.
      """
      return set(self._all_detector_ids()), set()

   def _multiaxis_hardware(
      self,
      cfgs: list[AxisConfig] | None = None,
      detector_selection: list[str] | None = None,
   ) -> tuple[set[str], set[str]]:
      """(detectors, motors) used by a multi-axis run.

      A multi-axis scan only reads detectors when it defines a ``Detector``
      axis; a pure motor/camera scan uses no detectors and can therefore run
      alongside the strip chart. Motors are the motor names referenced by
      X/Y/Z axes (Z maps to the focus device).
      """
      dets: set[str] = set()
      motors: set[str] = set()
      if cfgs is None:
         try:
            cfgs = self.multi_tab.get_axis_configs()
         except Exception:
            cfgs = []
      has_detector_axis = any(getattr(c, "axis_type", None) == "Detector" for c in cfgs)
      if has_detector_axis:
         try:
            if detector_selection is not None:
               selection = detector_selection or self._all_detector_ids()
            else:
               selection = self.multi_tab.get_selected_detectors()
            dets = set(selection or [])
         except Exception:
            dets = set()
      try:
         for cfg in cfgs:
            t = getattr(cfg, "axis_type", None)
            params = getattr(cfg, "params", None) or {}
            if t in ("X", "Y", "Z"):
               for m in params.get("motors", []) or []:
                  motors.add(str(m))
               if t == "Z":
                  motors.add("focus")
      except Exception:
         pass
      return dets, motors

   @staticmethod
   def _hardware_conflict(
      usage: tuple[set[str], set[str]],
      reserved: tuple[set[str], set[str]] | None,
   ) -> str:
      """Return a human-readable description of overlapping hardware, or "".

      ``usage`` is the (detectors, motors) a run wants; ``reserved`` is what an
      already-running run holds. Empty result means there is no conflict.
      """
      if not reserved:
         return ""
      use_dets, use_motors = usage
      res_dets, res_motors = reserved
      det_overlap = sorted(set(use_dets) & set(res_dets))
      motor_overlap = sorted(set(use_motors) & set(res_motors))
      parts: list[str] = []
      if det_overlap:
         parts.append("detector(s): " + ", ".join(det_overlap))
      if motor_overlap:
         parts.append("motor(s): " + ", ".join(motor_overlap))
      return "; ".join(parts)

   def _refresh_run_button_states(self) -> None:
      """Enable/disable the Strip Chart and Multi-Axis start buttons.

      A start button is disabled while its own run is active, and also greyed
      out when starting it would conflict with the hardware reserved by the
      other running mode.
      """
      strip_running = getattr(self, "orch_thread", None) is not None
      multi_running = getattr(self, "multi_thread", None) is not None
      emergency_stopped = bool(getattr(self, "_emergency_stop_latched", False))
      sample_rate_setting = bool(
         getattr(self, "_sample_rate_setting_active", False)
      )

      strip_btn = getattr(getattr(self, "demo_tab", None), "start_btn", None)
      if strip_btn is not None:
         try:
            if sample_rate_setting:
               strip_btn.setEnabled(False)
               strip_btn.setToolTip("Wait for the ComPort sample-rate change to finish.")
            elif emergency_stopped:
               strip_btn.setEnabled(False)
               strip_btn.setToolTip("Reset the Emergency Stop before starting a run.")
            elif strip_running:
               strip_btn.setEnabled(False)
               strip_btn.setToolTip("Strip Chart is already running.")
            else:
               conflict = self._hardware_conflict(
                  self._strip_chart_hardware(), self._multi_reserved)
               strip_btn.setEnabled(not conflict)
               strip_btn.setToolTip(
                  "In use by the running Multi‑Axis scan — " + conflict
                  if conflict else "")
         except Exception:
            pass

      multi_btn = getattr(getattr(self, "multi_tab", None), "start_btn", None)
      if multi_btn is not None:
         try:
            if sample_rate_setting:
               multi_btn.setEnabled(False)
               multi_btn.setToolTip("Wait for the ComPort sample-rate change to finish.")
            elif emergency_stopped:
               multi_btn.setEnabled(False)
               multi_btn.setToolTip("Reset the Emergency Stop before starting a run.")
            elif multi_running:
               multi_btn.setEnabled(False)
               multi_btn.setToolTip("Multi‑Axis is already running.")
            else:
               conflict = self._hardware_conflict(
                  self._multiaxis_hardware(), self._strip_reserved)
               multi_btn.setEnabled(not conflict)
               multi_btn.setToolTip(
                  "In use by the running Strip Chart — " + conflict
                  if conflict else "")
         except Exception:
            pass

   def _apply_emergency_stop_state(self) -> None:
      stopped = self._emergency_stop_latched
      if hasattr(self, "_reset_emergency_stop_action"):
         self._reset_emergency_stop_action.setEnabled(stopped)
      if hasattr(self, "_emergency_stop_button"):
         self._emergency_stop_button.setText(
            "STOP LATCHED" if stopped else "EMERGENCY STOP"
         )
         self._emergency_stop_button.setEnabled(not stopped)
      stage_tab = getattr(self, "stage_control_tab", None)
      if stage_tab is not None:
         stage_tab.set_emergency_stopped(stopped)
      excitation_tab = getattr(self, "excitation_control_tab", None)
      if excitation_tab is not None:
         excitation_tab.setEnabled(not stopped)
      multiview_tab = getattr(self, "multiviewctl_tab", None)
      if multiview_tab is not None:
         multiview_tab.setEnabled(not stopped)
      calibration_tab = getattr(self, "stage_calibration_tab", None)
      if calibration_tab is not None:
         calibration_tab.setEnabled(not stopped)
      self._refresh_run_button_states()
      safety_label = getattr(self, "_emergency_stop_status_label", None)
      if safety_label is not None:
         safety_label.setVisible(stopped)
         safety_label.setText("EMERGENCY STOP LATCHED — software stop only")
      self._set_checkpoint_resume_enabled(
         not stopped
         and getattr(self, "_measurement_state", "Finished") == "Finished"
      )

   def _emergency_stop(self) -> None:
      if self._emergency_stop_latched:
         return

      self._emergency_stop_latched = True
      self._apply_emergency_stop_state()
      self._multi_sequence_remaining.clear()
      self._multi_sequence_active = False

      motion_devices = []
      for device in (getattr(self, "stage", None), getattr(self, "focus", None)):
         if device is not None and all(device is not existing for existing in motion_devices):
            motion_devices.append(device)

      illumination_devices = []
      for device in (getattr(self, "light", None), getattr(self, "excitation", None)):
         if isinstance(device, (list, tuple)):
            candidates = device
         else:
            candidates = (device,)
         for candidate in candidates:
            if candidate is not None and all(
               candidate is not existing for existing in illumination_devices
            ):
               illumination_devices.append(candidate)

      self.statusBar().showMessage(
         "Emergency Stop latched: stop commands sent; reset explicitly to resume.", 10000
      )
      logger.critical("Software Emergency Stop activated")
      send_emergency_commands(motion_devices, illumination_devices)

      for runner in (
         getattr(self, "orch", None),
         getattr(self, "multi_runner", None),
         getattr(self, "multiview_runner", None),
      ):
         stop = getattr(runner, "stop", None)
         if callable(stop):
            try:
               stop()
            except Exception:
               logger.exception("Could not stop active acquisition runner")

      for stop_run in (
         self._stop_experiment,
         self._stop_multiaxis,
         self._stop_multiview_scan,
      ):
         try:
            stop_run()
         except Exception:
            logger.exception("Could not request an active run to stop")

   def _reset_emergency_stop(self) -> None:
      if not self._emergency_stop_latched:
         return
      answer = QtWidgets.QMessageBox.question(
         self,
         "Reset Emergency Stop",
         "Reset the software stop latch and re-enable motion and run controls?\n\n"
         "Confirm that the hardware is safe to operate before continuing.",
         QtWidgets.QMessageBox.StandardButton.Yes
         | QtWidgets.QMessageBox.StandardButton.No,
         QtWidgets.QMessageBox.StandardButton.No,
      )
      if answer != QtWidgets.QMessageBox.StandardButton.Yes:
         return

      self._emergency_stop_latched = False
      self._apply_emergency_stop_state()
      self.statusBar().showMessage("Emergency Stop reset.", 5000)
      logger.warning("Software Emergency Stop reset by operator")


   def _close_all_stream_savers(self):

      """Close and remove all active StreamSaver instances and any MultiChannelSaver."""
      # Keep last completed measurement output path(s) for replay.
      try:
         last_paths: list[str] = []
         mc = getattr(self, "_mc_saver", None)
         if mc is not None:
            p = getattr(mc, "h5_path", None)
            if p is not None:
               last_paths.append(str(p))
         for saver in list(self.stream_savers.values()):
            p = getattr(saver, "h5_path", None)
            if p is not None:
               last_paths.append(str(p))
         if last_paths:
            self._last_measurement_paths = last_paths
            try:
               if len(last_paths) == 1:
                  self._last_measurement_label = Path(last_paths[0]).name
               else:
                  self._last_measurement_label = f"{len(last_paths)} measurement files ({Path(last_paths[0]).name})"
            except Exception:
               self._last_measurement_label = "Last measurement"
      except Exception:
         pass
      try:
         for saver in list(self.stream_savers.values()):
            try:
               saver.close()
            except Exception:
               pass
      finally:
         try:
            self.stream_savers.clear()
         except Exception:
            pass
      self._close_mc_saver()
      self._measurement_id = None

   def _set_playback_speed(self, speed: float) -> None:
      try:
         s = float(speed)
         if s <= 0:
            s = 1.0
      except Exception:
         s = 1.0
      self._playback_speed = s
      try:
         if hasattr(self, "live_tab") and hasattr(self.live_tab, "set_playback_speed"):
            self.live_tab.set_playback_speed(s)
      except Exception:
         pass

   def _build_replay_channels_from_paths(self, paths: list[str]) -> dict[str, np.ndarray]:
      """Parse and merge channels from saved file paths for replay."""
      merged: dict[str, np.ndarray] = {}
      if not paths:
         return merged
      for p in paths:
         try:
            _mid, channels, _layout = self.live_tab._parse_data_file(str(p))
         except Exception:
            continue
         for det_id, arr in channels.items():
            if det_id not in merged:
               merged[det_id] = arr
            else:
               suffix = 2
               new_id = f"{det_id}_{suffix}"
               while new_id in merged:
                  suffix += 1
                  new_id = f"{det_id}_{suffix}"
               merged[new_id] = arr
      return merged

   def _on_play_action(self) -> None:
      """Play loaded source first; fall back to last completed measurement."""
      try:
         loaded = self.live_tab.get_loaded_replay_source() if hasattr(self.live_tab, "get_loaded_replay_source") else None
      except Exception:
         loaded = None

      channels = None
      label = None
      if loaded is not None:
         try:
            channels, label, _paths = loaded
         except Exception:
            channels = None
            label = None
      elif self._last_measurement_paths:
         channels = self._build_replay_channels_from_paths(list(self._last_measurement_paths))
         label = self._last_measurement_label or "Last measurement"

      if not channels:
         try:
            self.statusBar().showMessage("No source to play.", 6000)
         except Exception:
            pass
         return

      try:
         ok = self.live_tab.start_playback(channels, str(label or "source"), speed=self._playback_speed)
      except Exception:
         ok = False

      if not ok:
         try:
            self.statusBar().showMessage("Failed to start playback.", 6000)
         except Exception:
            pass

   def _on_stop_play_action(self) -> None:
      """Stop/pause current playback."""
      try:
         if hasattr(self.live_tab, "stop_playback"):
            self.live_tab.stop_playback()
      except Exception:
         pass

   def _close_mc_saver(self):
      """Close and remove the active MultiChannelSaver (if any)."""
      saver = getattr(self, "_mc_saver", None)
      self._mc_saver = None
      if saver is not None:
         try:
            saver.close()
         except Exception:
            pass

   def _close_multiaxis_sequence_saver(self):
      """Close the detector file owned by the current pre/main/post sequence."""
      saver = self._multi_sequence_saver
      self._multi_sequence_saver = None
      if saver is not None:
         try:
            path = getattr(saver, "h5_path", None)
            if path is not None:
               self._last_measurement_paths = [str(path)]
               self._last_measurement_label = Path(path).name
         except Exception:
            logger.exception("Failed to record multi-axis sequence output path")
         try:
            saver.close()
         except Exception:
            logger.exception("Failed to close multi-axis sequence saver")

   def _close_image_saver(self) -> None:
      """Close and remove the active ImageH5Saver (if any)."""
      saver = getattr(self, "image_saver", None)
      self.image_saver = None
      self._image_saver_out_dir = None
      if saver is None:
         return
      try:
         saver.close()
      except Exception:
         pass

   def _project_root_dir(self) -> Path:
      """Return the repository root directory for this application."""
      try:
         return Path(__file__).resolve().parents[1]
      except Exception:
         return Path.cwd()

   def _set_comport_mode_for_all(self, detector_obj, mode: int | None = None) -> None:
      """Apply ComPort mode to one detector or a detector list.

      If mode is None, each detector keeps its current `mode` attribute.
      """
      try:
         dets = detector_obj if isinstance(detector_obj, list) else [detector_obj]
      except Exception:
         dets = [detector_obj]

      for d in dets:
         if d is None or not hasattr(d, "set_mode"):
            continue
         try:
            target_mode = mode if mode is not None else getattr(d, "mode", None)
            if target_mode is None:
               continue
            d.set_mode(int(target_mode))
         except Exception as e:
            try:
               logger.warning(
                  "Failed to set detector mode for %s: %s",
                  getattr(d, "name", getattr(d, "port", "detector")),
                  e,
               )
            except Exception:
               pass

   def _request_comport_sample_rate(self, samples_per_second: int) -> None:
      if self._sample_rate_setting_active:
         return
      if any(
         thread is not None
         for thread in (
            self.orch_thread,
            self.multi_thread,
            self.multiview_thread,
         )
      ):
         QtWidgets.QMessageBox.warning(
            self,
            "Meter Sample Rate",
            "Stop all active measurements before changing the meter sample rate.",
         )
         return

      if not self.devices_built or self.devices_released:
         if not self._build_devices_now():
            QtWidgets.QMessageBox.warning(
               self,
               "Meter Sample Rate",
               "Configured hardware is not available. Wait for device initialization "
               "to finish, then try again.",
            )
            return

      detectors = self.det if isinstance(self.det, (list, tuple)) else [self.det]
      meters = [
         detector
         for detector in detectors
         if detector is not None
         and callable(getattr(detector, "apply_sample_rate", None))
      ]
      if not meters:
         self.demo_tab.sample_rate_status_label.setText(
            "No ComPort voltage meter is configured."
         )
         self.statusBar().showMessage(
            "No ComPort voltage meter is configured.", 5000
         )
         return

      confirmation = QtWidgets.QMessageBox.question(
         self,
         "Change Meter Sample Rate",
         f"Set the ComPort meter sample rate to {samples_per_second} SPS? "
         "This writes the meter setting and restarts it.",
         QtWidgets.QMessageBox.StandardButton.Yes
         | QtWidgets.QMessageBox.StandardButton.No,
         QtWidgets.QMessageBox.StandardButton.No,
      )
      if confirmation != QtWidgets.QMessageBox.StandardButton.Yes:
         return

      self._sample_rate_setting_active = True
      self.demo_tab.sample_rate_apply_btn.setEnabled(False)
      self.demo_tab.sample_rate_status_label.setText(
         f"Applying {samples_per_second} SPS and restarting the meter…"
      )
      self._refresh_run_button_states()
      progress = QtWidgets.QProgressDialog(
         "Applying the meter sample rate and waiting for restart…",
         "",
         0,
         0,
         self,
      )
      progress.setWindowTitle("Meter Sample Rate")
      progress.setCancelButton(None)
      progress.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
      progress.setMinimumDuration(0)
      progress.show()
      self._sample_rate_progress_dialog = progress

      def apply_rate() -> None:
         results = []
         for detector in meters:
            name = str(
               getattr(detector, "name", getattr(detector, "port", "ComPort meter"))
            )
            try:
               state = detector.apply_sample_rate(samples_per_second)
               results.append({"name": name, "state": state, "error": None})
            except Exception as exc:
               logger.exception("Could not set sample rate for %s", name)
               results.append({"name": name, "state": None, "error": str(exc)})
         self.comport_sample_rate_completed.emit(samples_per_second, results)

      self._sample_rate_thread = threading.Thread(
         target=apply_rate,
         name="ComPortSampleRate",
         daemon=True,
      )
      self._sample_rate_thread.start()

   @QtCore.pyqtSlot(int, object)
   def _on_comport_sample_rate_completed(
      self, samples_per_second: int, results: object
   ) -> None:
      self._sample_rate_setting_active = False
      self._sample_rate_thread = None
      if self._sample_rate_progress_dialog is not None:
         self._sample_rate_progress_dialog.close()
         self._sample_rate_progress_dialog.deleteLater()
         self._sample_rate_progress_dialog = None
      self.demo_tab.sample_rate_apply_btn.setEnabled(True)
      self._refresh_run_button_states()

      failures = []
      successes = []
      for result in results if isinstance(results, list) else []:
         name = result.get("name", "ComPort meter")
         if result.get("error"):
            failures.append(f"{name}: {result['error']}")
         else:
            state = result.get("state") or {}
            successes.append(
               f"{name}: {state.get('current_sps', samples_per_second)} SPS active"
            )

      if failures:
         message = "\n".join(failures)
         self.demo_tab.sample_rate_status_label.setText(
            f"Sample-rate change failed: {message}"
         )
         self.statusBar().showMessage("Meter sample-rate change failed.", 5000)
         QtWidgets.QMessageBox.warning(
            self, "Meter Sample Rate", message
         )
      else:
         message = "\n".join(successes)
         self.demo_tab.sample_rate_status_label.setText(message)
         self.statusBar().showMessage(message, 5000)

   def _connect_detector_errors(self, detector_obj) -> None:
      """Show detector errors in the status bar when the detector exposes an error signal."""
      try:
         dets = detector_obj if isinstance(detector_obj, list) else [detector_obj]
      except Exception:
         dets = [detector_obj]

      for d in dets:
         if d is None or not hasattr(d, "error"):
            continue
         try:
            d.error.connect(lambda msg, det=d: self.statusBar().showMessage(
               f"Detector error ({getattr(det, 'name', getattr(det, 'port', 'detector'))}): {msg}",
               8000,
            ))
         except Exception:
            try:
               logger.warning(
                  "Failed to connect detector error signal for %s",
                  getattr(d, "name", getattr(d, "port", "detector")),
               )
            except Exception:
               pass

   def _project_data_dir(self) -> Path:
      """Return the default data directory under the repository root."""
      p = self._project_root_dir() / "data"
      try:
         p.mkdir(parents=True, exist_ok=True)
      except Exception:
         pass
      return p

   def _project_experiments_dir(self) -> Path:
      """Return the default experiments directory under the repository root."""
      p = self._project_root_dir() / "experiments"
      try:
         p.mkdir(parents=True, exist_ok=True)
      except Exception:
         pass
      return p

   def _resolve_output_dir(self, raw_path: object | None = None, *, coerce_legacy_data_path: bool = False) -> Path:
      """Resolve an output directory, defaulting to the project data folder."""
      text = ""
      try:
         text = str(raw_path).strip() if raw_path is not None else ""
      except Exception:
         text = ""

      if text:
         try:
            p = Path(text).expanduser()
            if coerce_legacy_data_path and p.is_absolute() and p.name.lower() == "data":
               try:
                  p.relative_to(self._project_root_dir())
               except Exception:
                  p = self._project_data_dir()
            if not p.is_absolute():
               p = self._project_root_dir() / p
         except Exception:
            p = self._project_data_dir()
      else:
         p = self._project_data_dir()

      try:
         p.mkdir(parents=True, exist_ok=True)
      except Exception:
         pass
      return p


   def _wire_view_menu_dock_sync(self):
      """Keep View menu checkmarks in sync with dock visibility.

      Users can hide/close docks via the dock 'X' button or programmatically.
      This ensures the corresponding View menu actions reflect the actual
      visibility state.
      """
      try:
         actions = getattr(self, "_view_dock_actions", None)
         if not isinstance(actions, dict):
            return

         dock_map = {
            "demo": getattr(self, "demo_dock", None),
            "multiaxis": getattr(self, "multi_dock", None),
            "multiviewctl": getattr(self, "multiviewctl_dock", None),
            "camera": getattr(self, "cam_dock", None),
            "camctl": getattr(self, "camctl_dock", None),
            "multiview": getattr(self, "multiview_dock", None),
            "detimg": getattr(self, "detimg_dock", None),
            "plot": getattr(self, "plot_dock", None),
            "detctl": getattr(self, "detctl_dock", None),
            "stage_control": getattr(self, "stage_control_dock", None),
            "z_position": getattr(self, "z_position_dock", None),
            "excitation_control": getattr(self, "excitation_control_dock", None),
            "stage_calibration": getattr(self, "stage_calibration_dock", None),
         }

         for key, dock in dock_map.items():
            act = actions.get(key)
            if dock is None or act is None:
               continue
            try:
               dock.visibilityChanged.connect(act.setChecked)
            except Exception:
               pass
            try:
               act.setChecked(bool(dock.isVisible()))
            except Exception:
               pass
      except Exception:
         pass


   def _persist_detector_scaling_to_device_config(self, scale: float, offset: float) -> None:
      """Persist detector scaling into the device config JSON.

      This treats the detector scale/offset as a hardware calibration setting
      so it is stored in `config/default_devices.json` (or the user-supplied
      `--config` file) and re-applied on next startup.
      """
      try:
         cfg = load_config(self._config_path)
      except Exception:
         return

      try:
         det_cfg = cfg.get("detector")
         if isinstance(det_cfg, list):
            for dc in det_cfg:
               if isinstance(dc, dict):
                  dc["scale"] = float(scale)
                  dc["offset"] = float(offset)
         elif isinstance(det_cfg, dict):
            det_cfg["scale"] = float(scale)
            det_cfg["offset"] = float(offset)

         # write back
         import json as _json
         from pathlib import Path as _Path
         p = _Path(self._config_path)
         p.parent.mkdir(parents=True, exist_ok=True)
         with open(p, "w") as f:
            _json.dump(cfg, f, indent=2)
      except Exception:
         return


   def _install_dock_context_menu(self, dock: QtWidgets.QDockWidget, dock_id: str) -> None:
      """Install a context menu on a dock widget with space-filling options."""
      try:
         dock.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
         dock.customContextMenuRequested.connect(
            lambda pos: self._show_dock_context_menu(dock, dock_id, pos)
         )
         
         # Install double-click handler for title bar
         title_bar = dock.titleBarWidget()
         if title_bar is not None:
            title_bar.mouseDoubleClickEvent = lambda event: self._toggle_dock_maximize(dock, dock_id)
      except Exception:
         pass

   def _show_dock_context_menu(self, dock: QtWidgets.QDockWidget, dock_id: str, pos) -> None:
      """Show context menu for dock widget with space-filling options."""
      try:
         menu = QtWidgets.QMenu(self)
         
         fill_action = menu.addAction("Fill Available Space")
         fill_action.triggered.connect(lambda: self._fill_dock_space(dock, dock_id))
         
         maximize_action = menu.addAction("Maximize Panel")
         maximize_action.triggered.connect(lambda: self._toggle_dock_maximize(dock, dock_id))
         
         restore_action = menu.addAction("Restore Normal Size")
         restore_action.triggered.connect(lambda: self._restore_dock_size(dock, dock_id))
         
         menu.addSeparator()
         
         auto_arrange_action = menu.addAction("Auto-Arrange All Panels")
         auto_arrange_action.triggered.connect(self._auto_arrange_visible_panels)
         
         menu.exec(dock.mapToGlobal(pos))
      except Exception:
         pass

   def _fill_dock_space(self, dock: QtWidgets.QDockWidget, dock_id: str) -> None:
      """Make the dock expand to fill available space in its area."""
      try:
         # Get the dock's current geometry
         current_geo = dock.geometry()
         
         # Find sibling docks in the same area
         area = self.dockWidgetArea(dock)
         sibling_docks = self.findChildren(QtWidgets.QDockWidget)
         area_siblings = [d for d in sibling_docks if d != dock and self.dockWidgetArea(d) == area and d.isVisible()]
         
         if not area_siblings:
            # No siblings, already filling space
            return
         
         # Calculate total available space and distribute
         main_window_size = self.size()
         
         # Resize to fill significant portion of available space
         if area in (QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, QtCore.Qt.DockWidgetArea.RightDockWidgetArea):
            # Vertical dock - expand horizontally
             target_width = int(main_window_size.width() * 0.4)  # 40% of window width
             self.resizeDocks([dock] + area_siblings, [target_width] + [200] * len(area_siblings), QtCore.Qt.Orientation.Horizontal)
         else:
            # Horizontal dock - expand vertically
            target_height = int(main_window_size.height() * 0.4)  # 40% of window height
            self.resizeDocks([dock] + area_siblings, [target_height] + [200] * len(area_siblings), QtCore.Qt.Orientation.Vertical)
            
      except Exception:
         pass

   def _toggle_dock_maximize(self, dock: QtWidgets.QDockWidget, dock_id: str) -> None:
      """Toggle dock between normal and maximized size."""
      try:
         # Check if currently maximized (heuristic: if it's very large)
         current_size = dock.size()
         window_size = self.size()
         
         is_maximized = (current_size.width() > window_size.width() * 0.7 or 
                        current_size.height() > window_size.height() * 0.7)
         
         if is_maximized:
            self._restore_dock_size(dock, dock_id)
         else:
            self._maximize_dock(dock, dock_id)
      except Exception:
         pass

   def _maximize_dock(self, dock: QtWidgets.QDockWidget, dock_id: str) -> None:
      """Maximize the dock to fill most of the window."""
      try:
         # Hide other docks temporarily
         all_docks = self.findChildren(QtWidgets.QDockWidget)
         other_docks = [d for d in all_docks if d != dock and d.isVisible()]
         
         # Store visibility state
         if not hasattr(self, '_maximize_state'):
            self._maximize_state = {}
         self._maximize_state[dock_id] = [d.isVisible() for d in other_docks]
         
         for d in other_docks:
            d.setVisible(False)
         
         # Make dock floating and maximize
         dock.setFloating(True)
         dock.showMaximized()
         
      except Exception:
         pass

   def _restore_dock_size(self, dock: QtWidgets.QDockWidget, dock_id: str) -> None:
      """Restore dock to normal size and show other docks."""
      try:
         # Restore from floating state
         if dock.isFloating():
            dock.setFloating(False)
            dock.showNormal()
         
         # Restore other docks visibility
         if hasattr(self, '_maximize_state') and dock_id in self._maximize_state:
            all_docks = self.findChildren(QtWidgets.QDockWidget)
            other_docks = [d for d in all_docks if d != dock]
            visibility_states = self._maximize_state[dock_id]
            
            for i, d in enumerate(other_docks):
               if i < len(visibility_states):
                  d.setVisible(visibility_states[i])
            
            del self._maximize_state[dock_id]
         
         # Auto-arrange to restore sensible layout
         self._auto_arrange_visible_panels()
         
      except Exception:
         pass

   def _sync_view_menu_checks(self):
      """One-shot sync of View menu checkmarks from current dock state."""
      try:
         actions = getattr(self, "_view_dock_actions", None)
         if not isinstance(actions, dict):
            return
         pairs = [
            ("demo", getattr(self, "demo_dock", None)),
            ("multiaxis", getattr(self, "multi_dock", None)),
            ("multiviewctl", getattr(self, "multiviewctl_dock", None)),
            ("camera", getattr(self, "cam_dock", None)),
            ("camctl", getattr(self, "camctl_dock", None)),
            ("multiview", getattr(self, "multiview_dock", None)),
            ("detimg", getattr(self, "detimg_dock", None)),
            ("plot", getattr(self, "plot_dock", None)),
            ("detctl", getattr(self, "detctl_dock", None)),
            ("stage_control", getattr(self, "stage_control_dock", None)),
            ("z_position", getattr(self, "z_position_dock", None)),
            ("excitation_control", getattr(self, "excitation_control_dock", None)),
            ("stage_calibration", getattr(self, "stage_calibration_dock", None)),
            ("plugin", getattr(self, "plugin_dock", None)),
         ]
         for key, dock in pairs:
            act = actions.get(key)
            if dock is None or act is None:
               continue
            try:
               is_visible = bool(dock.isVisible())
               act.setChecked(is_visible)
               print(f"[MainWindow] Syncing {key}: dock_visible={is_visible}, checkbox={act.isChecked()}")
            except Exception as e:
               print(f"[MainWindow] Error syncing {key}: {e}")
      except Exception as e:
         print(f"[MainWindow] Error in _sync_view_menu_checks: {e}")

   def closeEvent(self, event):
      """Persist the current layout before closing."""
      # The "default" layout is updated on every clean exit.
      self._save_layout(kind="default")
      # Stop any running experiments
      if self.orch_thread is not None:
         self._stop_experiment()
      if self.multi_thread is not None:
         self._stop_multiaxis()
      event.accept()

   # def _build_ui(self):
   #    self._create_menus()

   #    # --- Create tabs as dock widgets instead of a central tab widget ---
   #    self.demo_tab = ExperimentTab()
   #    self.multi_tab = MultiAxisTab()

   #    # Demo tab dock
   #    self.demo_dock = QtWidgets.QDockWidget("Demo", self)
   #    self.demo_dock.setObjectName("dock_demo")
   #    self.demo_dock.setWidget(self.demo_tab)
   #    self.demo_dock.setAllowedAreas(
   #       QtCore.Qt.DockWidgetArea.LeftDockWidgetArea |
   #       QtCore.Qt.DockWidgetArea.RightDockWidgetArea
   #    )
   #    self.demo_dock.setFeatures(
   #       QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
   #       QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
   #       QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
   #    )
   #    self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self.demo_dock)

   #    # Multi-axis tab dock
   #    self.multi_dock = QtWidgets.QDockWidget("Multi‑Axis", self)
   #    self.multi_dock.setObjectName("dock_multiaxis")
   #    self.multi_dock.setWidget(self.multi_tab)
   #    self.multi_dock.setAllowedAreas(
   #       QtCore.Qt.DockWidgetArea.LeftDockWidgetArea |
   #       QtCore.Qt.DockWidgetArea.RightDockWidgetArea
   #    )
   #    self.multi_dock.setFeatures(
   #       QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
   #       QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
   #       QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
   #    )
   #    self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self.multi_dock)

   #    # --- LiveTab instance (we will dock its subwidgets) ---
   #    self.live_tab = LiveTab()
   #    # connect hover info to status bar
   #    self.live_tab.hover_info.connect(lambda s: self.statusBar().showMessage(s))
   #    # connect stream toggle signals from live tab
   #    self.live_tab.stream_toggled.connect(self._on_stream_toggled)

   #    # Create a central placeholder widget (required for QMainWindow)
   #    central = QtWidgets.QWidget()
   #    self.setCentralWidget(central)

   #    # Create docks for live sub-panels so they are resizable, dockable and hideable
   #    try:
   #       # Camera image dock
   #       self.cam_dock = QtWidgets.QDockWidget("Camera", self)
   #       self.cam_dock.setObjectName("dock_camera")
   #       self.cam_dock.setWidget(self.live_tab.camera_panel)
   #       self.cam_dock.setAllowedAreas(QtCore.Qt.DockWidgetArea.RightDockWidgetArea | QtCore.Qt.DockWidgetArea.LeftDockWidgetArea)
   #       self.cam_dock.setFeatures(
   #          QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
   #          QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
   #          QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
   #       )
   #       self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.cam_dock)

   #       # Detector images dock (heatmaps)
   #       self.detimg_dock = QtWidgets.QDockWidget("Detector Images", self)
   #       self.detimg_dock.setObjectName("dock_detector_images")
   #       self.detimg_dock.setWidget(self.live_tab.detector_image_panel)
   #       self.detimg_dock.setAllowedAreas(QtCore.Qt.DockWidgetArea.RightDockWidgetArea | QtCore.Qt.DockWidgetArea.LeftDockWidgetArea)
   #       self.detimg_dock.setFeatures(
   #          QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
   #          QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
   #          QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
   #       )
   #       self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.detimg_dock)

   #       # Plot dock
   #       self.plot_dock = QtWidgets.QDockWidget("Plot", self)
   #       self.plot_dock.setObjectName("dock_plot")
   #       self.plot_dock.setWidget(self.live_tab.plot_panel)
   #       self.plot_dock.setAllowedAreas(QtCore.Qt.DockWidgetArea.RightDockWidgetArea | QtCore.Qt.DockWidgetArea.LeftDockWidgetArea)
   #       self.plot_dock.setFeatures(
   #          QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
   #          QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
   #          QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
   #       )
   #       self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.plot_dock)

   #       # Detector controls dock
   #       self.detctl_dock = QtWidgets.QDockWidget("Detectors", self)
   #       self.detctl_dock.setObjectName("dock_det_controls")
   #       self.detctl_dock.setWidget(self.live_tab.detector_control_panel)
   #       self.detctl_dock.setAllowedAreas(QtCore.Qt.DockWidgetArea.RightDockWidgetArea | QtCore.Qt.DockWidgetArea.LeftDockWidgetArea)
   #       self.detctl_dock.setFeatures(
   #          QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
   #          QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
   #          QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
   #       )
   #       self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.detctl_dock)

   #       # connect view change signals so docks can be shown/hidden as view changes
   #       try:
   #          self.live_tab.view_changed.connect(self._on_live_view_changed)
   #       except Exception:
   #          pass

   #    except Exception:
   #       pass

   #    # --- Connect signals ---
   #    self.demo_tab.start_requested.connect(self._start_experiment)
   #    self.demo_tab.stop_requested.connect(self._stop_experiment)

   #    self.multi_tab.start_requested.connect(self._start_multiaxis)
   #    self.multi_tab.stop_requested.connect(self._stop_multiaxis)
   def _build_ui(self):
      self._create_menus()

      # --- Create tabs as dock widgets instead of a central tab widget ---
      self.demo_tab = ExperimentTab()
      try:
         self.demo_tab.output_dir_edit.setText(str(self._project_data_dir()))
      except Exception:
         pass
      self.multi_tab = MultiAxisTab(config_path=self._config_path)
      self.multiviewctl_tab = MultiViewControlTab(config_path=self._config_path)

      # Strip chart dock (historically called "Demo")
      self.demo_dock = QtWidgets.QDockWidget("Strip Chart", self)
      self.demo_dock.setObjectName("dock_demo")
      self.demo_dock.setWidget(self.demo_tab)
      self.demo_dock.setAllowedAreas(
         QtCore.Qt.DockWidgetArea.LeftDockWidgetArea |
         QtCore.Qt.DockWidgetArea.RightDockWidgetArea |
         QtCore.Qt.DockWidgetArea.TopDockWidgetArea |
         QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
      )
      self.demo_dock.setFeatures(
         QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
         QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
         QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
      )
      self._install_dock_context_menu(self.demo_dock, "demo")
      self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self.demo_dock)

      # Multi-axis tab dock
      self.multi_dock = QtWidgets.QDockWidget("Multi‑Axis", self)
      self.multi_dock.setObjectName("dock_multiaxis")
      self.multi_dock.setWidget(self.multi_tab)
      self.multi_dock.setAllowedAreas(
         QtCore.Qt.DockWidgetArea.LeftDockWidgetArea |
         QtCore.Qt.DockWidgetArea.RightDockWidgetArea |
         QtCore.Qt.DockWidgetArea.TopDockWidgetArea |
         QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
      )
      self.multi_dock.setFeatures(
         QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
         QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
         QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
      )
      self._install_dock_context_menu(self.multi_dock, "multiaxis")
      self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self.multi_dock)

      # Multi-view camera control dock (scan definition for camera capture)
      self.multiviewctl_dock = QtWidgets.QDockWidget("Multi View Control", self)
      self.multiviewctl_dock.setObjectName("dock_multiview_control")
      self.multiviewctl_dock.setWidget(self.multiviewctl_tab)
      self.multiviewctl_dock.setAllowedAreas(
         QtCore.Qt.DockWidgetArea.LeftDockWidgetArea |
         QtCore.Qt.DockWidgetArea.RightDockWidgetArea |
         QtCore.Qt.DockWidgetArea.TopDockWidgetArea |
         QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
      )
      self.multiviewctl_dock.setFeatures(
         QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
         QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
         QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
      )
      self._install_dock_context_menu(self.multiviewctl_dock, "multiviewctl")
      self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self.multiviewctl_dock)

      # Enable tabbed docking and splitting for all docks
      self.setDockNestingEnabled(True)

      # --- LiveTab instance (we will dock its subwidgets) ---
      self.live_tab = LiveTab()
      # connect hover info to status bar
      self.live_tab.hover_info.connect(lambda s: self.statusBar().showMessage(s))
      # connect load/save status messages to status bar
      self.live_tab.status_message.connect(lambda msg, ms: self.statusBar().showMessage(msg, ms))
      self.multiaxis_progress_changed.connect(self._set_multiaxis_progress_text)
      try:
         self.live_tab.plugin_movement_commands.connect(self._execute_plugin_movement_commands)
      except Exception:
         pass
      try:
         self._measurement_status_label = QtWidgets.QLabel(self)
         self._measurement_status_label.setMinimumWidth(180)
         self.statusBar().addPermanentWidget(self._measurement_status_label)
      except Exception:
         self._measurement_status_label = None
      self._emergency_stop_status_label = QtWidgets.QLabel(self)
      self._emergency_stop_status_label.setStyleSheet(
         "QLabel { color: white; background-color: #b00020; font-weight: bold; "
         "padding: 3px 6px; }"
      )
      self._emergency_stop_status_label.setToolTip(
         "Software Emergency Stop is latched. This is not a safety-rated hardware interlock."
      )
      self._emergency_stop_status_label.setVisible(False)
      self.statusBar().addPermanentWidget(self._emergency_stop_status_label)
      try:
         self._run_recovery_status_label = QtWidgets.QLabel("Recovery: no interrupted scan", self)
         self._run_recovery_status_label.setToolTip(
            "Choose Find checkpoint to locate an interrupted run, including one from a previous session."
         )
         self.statusBar().addPermanentWidget(self._run_recovery_status_label)
         self._run_checkpoint_resume_button = QtWidgets.QPushButton("Resume…", self)
         self._run_checkpoint_resume_button.setToolTip(
            "Find a multi-axis checkpoint to resume."
         )
         self._run_checkpoint_resume_button.setEnabled(True)
         self._run_checkpoint_resume_button.clicked.connect(
            lambda: self._resume_multiaxis_checkpoint(self._last_run_checkpoint_path)
         )
         self.statusBar().addPermanentWidget(self._run_checkpoint_resume_button)
         self._run_recovery_status_label.setText(
            "Recovery: choose a checkpoint to resume"
         )
      except Exception:
         self._run_recovery_status_label = None
         self._run_checkpoint_resume_button = None
      try:
         self._multiaxis_progress_label = QtWidgets.QLabel(self)
         self._multiaxis_progress_label.setMinimumWidth(240)
         self._multiaxis_progress_label.setText("Multi-axis: idle")
         self.statusBar().addPermanentWidget(self._multiaxis_progress_label)
      except Exception:
         self._multiaxis_progress_label = None
      
      # Add stage position label to status bar
      try:
         self._stage_position_label = QtWidgets.QLabel(self)
         self._stage_position_label.setMinimumWidth(150)
         self._stage_position_label.setText("Stage: --")
         self.statusBar().addPermanentWidget(self._stage_position_label)
      except Exception:
         self._stage_position_label = None

      self._emergency_stop_button = QtWidgets.QPushButton("EMERGENCY STOP", self)
      self._emergency_stop_button.setStyleSheet(
         "QPushButton { background-color: #b71c1c; color: white; font-weight: bold; "
         "padding: 4px 10px; }"
      )
      self._emergency_stop_button.setToolTip(
         "Software stop: halt supported motion and runs, and switch off illumination."
      )
      self._emergency_stop_button.clicked.connect(self._emergency_stop)
      self.statusBar().addPermanentWidget(self._emergency_stop_button)
      
      # connect stream toggle signals from live tab
      self.live_tab.stream_toggled.connect(self._on_stream_toggled)
      # NOTE: multi-axis samples are delivered via live_tab.queue_multiaxis_sample()
      # (a thread-safe deque) rather than a Qt signal, to prevent queue overflow.

      # Create a central placeholder widget (required for QMainWindow)
      central = QtWidgets.QWidget()
      self.setCentralWidget(central)

      # Create docks for live sub-panels so they are resizable, dockable and hideable
      try:
         # Camera image dock
         self.cam_dock = QtWidgets.QDockWidget("Camera", self)
         self.cam_dock.setObjectName("dock_camera")
         self.cam_dock.setWidget(self.live_tab.camera_panel)
         self.cam_dock.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea |
            QtCore.Qt.DockWidgetArea.RightDockWidgetArea |
            QtCore.Qt.DockWidgetArea.TopDockWidgetArea |
            QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
         )
         self.cam_dock.setFeatures(
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
         )
         self._install_dock_context_menu(self.cam_dock, "camera")
         self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.cam_dock)

         # Camera control dock (webcam preview controls)
         self.camctl_tab = CameraControlTab()
         self.camctl_dock = QtWidgets.QDockWidget("Camera Control", self)
         self.camctl_dock.setObjectName("dock_camera_control")
         self.camctl_dock.setWidget(self.camctl_tab)
         self.camctl_dock.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea |
            QtCore.Qt.DockWidgetArea.RightDockWidgetArea |
            QtCore.Qt.DockWidgetArea.TopDockWidgetArea |
            QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
         )
         self.camctl_dock.setFeatures(
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
         )
         self._install_dock_context_menu(self.camctl_dock, "camctl")
         self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.camctl_dock)

         # Wire camera control signals
         try:
            self.camctl_tab.exposure_changed.connect(self._on_camera_exposure_changed)
            self.camctl_tab.frame_rate_changed.connect(self._on_camera_fps_changed)
            self.camctl_tab.snapshot_requested.connect(self._on_camera_snapshot)
            self.camctl_tab.live_toggled.connect(self._on_camera_live_toggled)
            self.camctl_tab.camera_index_changed.connect(self._on_camera_index_changed)
         except Exception:
            pass

         # Multi-view camera dock (shows last captured frames)
         self.multiview_tab = MultiViewCameraTab(n_views=4)
         self.multiview_dock = QtWidgets.QDockWidget("Multi View Camera", self)
         self.multiview_dock.setObjectName("dock_multi_view_camera")
         self.multiview_dock.setWidget(self.multiview_tab)
         self.multiview_dock.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea |
            QtCore.Qt.DockWidgetArea.RightDockWidgetArea |
            QtCore.Qt.DockWidgetArea.TopDockWidgetArea |
            QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
         )
         self.multiview_dock.setFeatures(
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
         )
         self._install_dock_context_menu(self.multiview_dock, "multiview")
         self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.multiview_dock)

         # Keep a thread-safe copy of the toggle state (worker threads must not read Qt widgets)
         try:
            self.multiview_tab.enabled_changed.connect(self._on_multiview_enabled_changed)
            self.multiview_tab.save_enabled_changed.connect(
               self._on_multiview_save_enabled_changed
            )
            self._multiview_capture_enabled = bool(self.multiview_tab.is_enabled())
            self._multiview_save_enabled = bool(
               self.multiview_tab.is_save_enabled()
            )
         except Exception:
            pass

         # Detector images dock (heatmaps)
         self.detimg_dock = QtWidgets.QDockWidget("Detector Images", self)
         self.detimg_dock.setObjectName("dock_detector_images")
         self.detimg_dock.setWidget(self.live_tab.detector_image_panel)
         self.detimg_dock.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea |
            QtCore.Qt.DockWidgetArea.RightDockWidgetArea |
            QtCore.Qt.DockWidgetArea.TopDockWidgetArea |
            QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
         )
         self.detimg_dock.setFeatures(
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
         )
         self._install_dock_context_menu(self.detimg_dock, "detimg")
         self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.detimg_dock)

         # Plot dock
         self.plot_dock = QtWidgets.QDockWidget("Plot", self)
         self.plot_dock.setObjectName("dock_plot")
         self.plot_dock.setWidget(self.live_tab.plot_panel)
         self.plot_dock.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea |
            QtCore.Qt.DockWidgetArea.RightDockWidgetArea |
            QtCore.Qt.DockWidgetArea.TopDockWidgetArea |
            QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
         )
         self.plot_dock.setFeatures(
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
         )
         self._install_dock_context_menu(self.plot_dock, "plot")
         self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.plot_dock)

         # Detector controls dock
         self.detctl_dock = QtWidgets.QDockWidget("Detectors", self)
         self.detctl_dock.setObjectName("dock_det_controls")
         self.detctl_dock.setWidget(self.live_tab.detector_control_panel)
         try:
            self.detctl_dock.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Maximum)
            self.detctl_dock.setMaximumHeight(360)
         except Exception:
            pass
         self.detctl_dock.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea |
            QtCore.Qt.DockWidgetArea.RightDockWidgetArea |
            QtCore.Qt.DockWidgetArea.TopDockWidgetArea |
            QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
         )
         self.detctl_dock.setFeatures(
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
         )
         self._install_dock_context_menu(self.detctl_dock, "detctl")
         self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.detctl_dock)

         # Separate XY and Z position docks backed by one shared controller.
         try:
            from gui.tabs.move_motors_tab import StageControlTab
         except ImportError:
            try:
               from tabs.move_motors_tab import StageControlTab
            except Exception:
               logger.warning("Could not import StageControlTab")
               StageControlTab = None
         
         if StageControlTab is not None:
            self.stage_control_tab = StageControlTab(config_path=self._config_path, parent=self)
            self.stage_control_tab.xy_group.setTitle("")
            self.stage_control_tab.z_group.setTitle("")
            for title, attribute, object_name, panel, dock_id in (
               (
                  "XY Position",
                  "stage_control_dock",
                  "dock_stage_control",
                  self.stage_control_tab.xy_group,
                  "stage_control",
               ),
               (
                  "Z Position",
                  "z_position_dock",
                  "dock_z_position",
                  self.stage_control_tab.z_group,
                  "z_position",
               ),
            ):
               dock = QtWidgets.QDockWidget(title, self)
               dock.setObjectName(object_name)
               dock.setWidget(panel)
               dock.setAllowedAreas(
                  QtCore.Qt.DockWidgetArea.LeftDockWidgetArea |
                  QtCore.Qt.DockWidgetArea.RightDockWidgetArea |
                  QtCore.Qt.DockWidgetArea.TopDockWidgetArea |
                  QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
               )
               dock.setFeatures(
                  QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
                  QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
                  QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
               )
               self._install_dock_context_menu(dock, dock_id)
               self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
               dock.setVisible(False)
               setattr(self, attribute, dock)
            logger.info("XY and Z position docks created successfully")
         else:
            self.stage_control_tab = None
            self.stage_control_dock = None
            self.z_position_dock = None
            logger.warning("Stage Control dock could not be created - StageControlTab import failed")

         # Excitation Control dock
         try:
            from gui.tabs.excitation_control_tab import ExcitationControlTab
         except ImportError:
            try:
               from tabs.excitation_control_tab import ExcitationControlTab
            except Exception:
               logger.warning("Could not import ExcitationControlTab")
               ExcitationControlTab = None
         
         if ExcitationControlTab is not None:
            # Create with empty device list initially
            self.excitation_control_tab = ExcitationControlTab([])
            self.excitation_control_dock = QtWidgets.QDockWidget("Excitation Control", self)
            self.excitation_control_dock.setObjectName("dock_excitation_control")
            self.excitation_control_dock.setWidget(self.excitation_control_tab)
            try:
               self.excitation_control_dock.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Maximum)
               self.excitation_control_dock.setMaximumHeight(200)  # Keep it compact
            except Exception:
               pass
            self.excitation_control_dock.setAllowedAreas(
               QtCore.Qt.DockWidgetArea.LeftDockWidgetArea |
               QtCore.Qt.DockWidgetArea.RightDockWidgetArea |
               QtCore.Qt.DockWidgetArea.TopDockWidgetArea |
               QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
            )
            self.excitation_control_dock.setFeatures(
               QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
               QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
               QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
            )
            self._install_dock_context_menu(self.excitation_control_dock, "excitation_control")
            self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.excitation_control_dock)
            # Initially hide it
            self.excitation_control_dock.setVisible(False)
            logger.info("Excitation Control dock created successfully")
         else:
            self.excitation_control_tab = None
            self.excitation_control_dock = None
            logger.warning("Excitation Control dock could not be created - ExcitationControlTab import failed")

         # Stage Calibration dock
         try:
            from gui.tabs.stage_calibration_tab import StageCalibrationTab
         except ImportError:
            try:
               from tabs.stage_calibration_tab import StageCalibrationTab
            except Exception:
               logger.warning("Could not import StageCalibrationTab")
               StageCalibrationTab = None
         
         if StageCalibrationTab is not None:
            self.stage_calibration_tab = StageCalibrationTab(config_path=self._config_path)
            self.stage_calibration_dock = QtWidgets.QDockWidget("Stage Calibration", self)
            self.stage_calibration_dock.setObjectName("dock_stage_calibration")
            self.stage_calibration_dock.setWidget(self.stage_calibration_tab)
            self.stage_calibration_dock.setAllowedAreas(
               QtCore.Qt.DockWidgetArea.LeftDockWidgetArea |
               QtCore.Qt.DockWidgetArea.RightDockWidgetArea |
               QtCore.Qt.DockWidgetArea.TopDockWidgetArea |
               QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
            )
            self.stage_calibration_dock.setFeatures(
               QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable |
               QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable |
               QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
            )
            self._install_dock_context_menu(self.stage_calibration_dock, "stage_calibration")
            self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.stage_calibration_dock)
            # Initially hide it
            self.stage_calibration_dock.setVisible(False)
            
            # Connect calibration saved signal
            self.stage_calibration_tab.calibration_saved.connect(self._on_calibration_saved)
            logger.info("Stage Calibration dock created successfully")
         else:
            self.stage_calibration_tab = None
            self.stage_calibration_dock = None
            logger.warning("Stage Calibration dock could not be created - StageCalibrationTab import failed")
      
         # Create Plugin Panel dock
         try:
            self.plugin_tab = PluginPanel(self)
            self.plugin_tab.set_parent_window(self)
            self.plugin_dock = QtWidgets.QDockWidget("Plugins", self)
            self.plugin_dock.setObjectName("PluginDock")  # Set objectName for saveState/restoreState
            self.plugin_dock.setWidget(self.plugin_tab)
            self.plugin_dock.setAllowedAreas(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea | QtCore.Qt.DockWidgetArea.RightDockWidgetArea)
            self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self.plugin_dock)
            # Don't set visibility here - let layout restoration handle it
            # Connect dock close event to update View menu
            self.plugin_dock.closeEvent = lambda e: self._cleanup_plugin_dock(e)
            logger.info("Plugin dock created successfully")
         except Exception as e:
            self.plugin_tab = None
            self.plugin_dock = None
            logger.warning("Plugin dock could not be created: %s", e)
      
      # connect view change signals so docks can be shown/hidden as view changes
         try:
            self.live_tab.view_changed.connect(self._on_live_view_changed)
         except Exception:
            pass

         # Add new control docks to View menu (must be after dock creation)
         self._add_new_docks_to_view_menu()
         
         # Sync View menu checks after all docks are created
         self._sync_view_menu_checks()

      except Exception as e:
         logger.exception("Critical error during dock creation: %s", e)
         QtWidgets.QMessageBox.critical(self, "Initialization Error", 
            f"Failed to create dock panels: {e}")

      # --- Connect signals ---
      self.demo_tab.start_requested.connect(self._start_experiment)
      self.demo_tab.stop_requested.connect(self._stop_experiment)
      self.demo_tab.sample_rate_requested.connect(
         self._request_comport_sample_rate
      )

      self.multi_tab.start_requested.connect(self._start_multiaxis)
      self.multi_tab.stop_requested.connect(self._stop_multiaxis)
      self.multiaxis_sequence_advance.connect(self._start_next_multiaxis_sequence)

      # Multi-view camera scan control
      self.multiviewctl_tab.start_requested.connect(self._start_multiview_scan)
      self.multiviewctl_tab.stop_requested.connect(self._stop_multiview_scan)

      # Detector selection from MultiAxisTab should drive what LiveTab shows.
      try:
         if hasattr(self.multi_tab, 'detectors_changed'):
            self.multi_tab.detectors_changed.connect(self._on_detector_selection_changed)
      except Exception:
         pass

      try:
         if hasattr(self.multi_tab, 'detector_offset_toggled'):
            self.multi_tab.detector_offset_toggled.connect(self._on_detector_offset_toggled)
         if hasattr(self.multi_tab, 'detector_offset_value_changed'):
            self.multi_tab.detector_offset_value_changed.connect(self._on_detector_offset_value_changed)
      except Exception:
         pass

      # Live-update the plot X axis when the Default X Axis combo changes.
      try:
         if hasattr(self.multi_tab, 'xaxis_changed'):
            def _on_xaxis_changed(name: str):
               try:
                  # Always store as the run-scoped preference so every future
                  # combo rebuild during a run will consistently re-apply it.
                  if hasattr(self.live_tab, 'set_preferred_plot_xaxis'):
                     self.live_tab.set_preferred_plot_xaxis(name)
                  # If multi_coords already has data (e.g. post-run browsing),
                  # immediately apply the axis and force a re-render.
                  if hasattr(self.live_tab, 'multi_coords') and self.live_tab.multi_coords:
                     if hasattr(self.live_tab, 'set_xaxis'):
                        self.live_tab.set_xaxis(name)
                     self.live_tab._multi_dirty = True
                     self.live_tab._last_multi_render = 0.0
               except Exception:
                  pass
            self.multi_tab.xaxis_changed.connect(_on_xaxis_changed)
      except Exception:
         pass

      # Apply current selection once at startup.
      try:
         self._on_detector_selection_changed(self.multi_tab.get_selected_detectors() if hasattr(self.multi_tab, 'get_selected_detectors') else [])
      except Exception:
         pass

      # Keep View menu in sync with dock visibility changes
      self._wire_view_menu_dock_sync()

   # ----------------- webcam preview (Camera Control) -----------------

   def _update_camera_control_choices(self) -> None:
      tab = getattr(self, "camctl_tab", None)
      cameras = [
         (str(getattr(camera, "name", None) or f"Camera {index + 1}"), index)
         for index, camera in enumerate(getattr(self, "cameras", []))
      ]
      multiview_control = getattr(self, "multiviewctl_tab", None)
      if multiview_control is not None and hasattr(multiview_control, "set_available_cameras"):
         multiview_control.set_available_cameras([name for name, _index in cameras])
      if tab is None or not hasattr(tab, "set_available_cameras"):
         return
      tab.set_available_cameras(cameras)
      selected_index = tab.camera_combo.currentData()
      self._webcam_index = int(selected_index) if selected_index is not None else -1

   def _ensure_webcam(self):
      if self._webcam is not None:
         return self._webcam
      cameras = getattr(self, "cameras", [])
      camera_index = int(getattr(self, "_webcam_index", -1))
      if camera_index < 0 or camera_index >= len(cameras):
         try:
            self.camctl_tab.set_exposure_status(
               False, "No cameras are configured in the active hardware profile."
            )
         except Exception:
            pass
         return None
      cam = cameras[camera_index]
      try:
         connect = getattr(cam, "connect", None)
         if callable(connect) and not getattr(cam, "connected", False):
            connect()
      except Exception as exc:
         QtWidgets.QMessageBox.warning(
            self, "Camera", f"Could not start {getattr(cam, 'name', 'camera')}.\n\nError: {exc}"
         )
         return None

      self._webcam = cam
      return self._webcam

   def _show_camera_view(self) -> None:
      try:
         if hasattr(self, 'live_tab'):
            self.live_tab._set_camera_view()
      except Exception:
         pass
      try:
         if hasattr(self, 'cam_dock'):
            self.cam_dock.show()
      except Exception:
         pass

   def _push_camera_frame_to_ui(self, rgb: np.ndarray) -> None:
      # rgb is HxWx3 uint8; LiveTab expects an image-like object.
      meta = {"timestamp": time.time(), "source": "webcam"}
      try:
         QtCore.QMetaObject.invokeMethod(
            self.live_tab,
            "update_image",
            QtCore.Qt.ConnectionType.QueuedConnection,
            QtCore.Q_ARG(object, rgb),
            QtCore.Q_ARG(dict, meta),
         )
      except Exception:
         # fallback: best-effort direct call (should still work in GUI thread)
         try:
            self.live_tab.update_image(rgb, meta)
         except Exception:
            pass

   def _on_camera_exposure_changed(self, ms: float) -> None:
      # Keep a thread-safe copy for worker threads (never read Qt widgets there)
      try:
         self._camera_exposure_ms = float(ms)
      except Exception:
         pass
      cam = self._ensure_webcam()
      if cam is None:
         self.camctl_tab.set_exposure_status(
            False, "Could not open the selected camera; exposure was not changed."
         )
         return
      try:
         success, message = cam.set_exposure(float(ms))
      except Exception as exc:
         logger.exception("Could not set camera exposure")
         self.camctl_tab.set_exposure_status(False, f"Could not set exposure: {exc}")
         return
      self.camctl_tab.set_exposure_status(success, message)

   def _on_multiview_enabled_changed(self, enabled: bool) -> None:
      try:
         self._multiview_capture_enabled = bool(enabled)
      except Exception:
         self._multiview_capture_enabled = True

   def _on_multiview_save_enabled_changed(self, enabled: bool) -> None:
      self._multiview_save_enabled = bool(enabled)

   def _post_multiview_image(self, img: object, meta: dict) -> None:
      """Thread-safe UI update for the multi-view camera dock."""
      try:
         tab = getattr(self, "multiview_tab", None)
         if tab is None:
            return
         QtCore.QMetaObject.invokeMethod(
            tab,
            "add_image",
            QtCore.Qt.ConnectionType.QueuedConnection,
            QtCore.Q_ARG(object, img),
            QtCore.Q_ARG(dict, meta),
         )
      except Exception:
         pass

   def _post_multiview_images(self, images: list[tuple[str, object]], meta: dict) -> None:
      """Post frames from all cameras together so each scan position stays grouped."""
      try:
         tab = getattr(self, "multiview_tab", None)
         if tab is None:
            return
         QtCore.QMetaObject.invokeMethod(
            tab,
            "add_images",
            QtCore.Qt.ConnectionType.QueuedConnection,
            QtCore.Q_ARG(object, images),
            QtCore.Q_ARG(dict, meta),
         )
      except Exception:
         logger.exception("Could not post multi-camera frames to the Multi View panel")

   def _post_and_save_multiview_image(self, img: object, meta: dict) -> None:
      """Send a multi-view capture to the preview and normal camera saver."""
      self._post_multiview_image(img, meta)
      if bool(getattr(self, "_multiview_save_enabled", False)):
         self._save_image(img, meta)

   def _post_and_save_multiview_images(
      self, images: list[tuple[str, object]], meta: dict
   ) -> None:
      self._post_multiview_images(images, meta)
      if bool(getattr(self, "_multiview_save_enabled", False)):
         for camera_name, image in images:
            if image is None:
               continue
            image_meta = dict(meta)
            image_meta["camera_name"] = camera_name
            self._save_image(image, image_meta)

   def _capture_multiview_frames(
      self, cameras: list, state: dict
   ) -> list[tuple[str, object]]:
      camera_positions = [
         value
         for key, value in state.items()
         if isinstance(key, str)
         and key.startswith("Camera axis:")
         and isinstance(value, dict)
      ]
      if camera_positions:
         images = []
         for position in camera_positions:
            camera_name = position["camera"]
            camera = next(
               (
                  configured
                  for configured in cameras
                  if str(getattr(configured, "name", "")) == camera_name
               ),
               None,
            )
            if camera is None:
               logger.error("Camera axis selected unavailable camera %r", camera_name)
               continue
            exposure = float(position["exposure_ms"])
            try:
               if hasattr(camera, "set_exposure"):
                  result = camera.set_exposure(exposure)
                  if isinstance(result, tuple) and result and not result[0]:
                     logger.warning(
                        "Could not set exposure %.1f ms for camera %s: %s",
                        exposure,
                        camera_name,
                        result[1] if len(result) > 1 else "unsupported",
                     )
            except Exception:
               logger.exception("Could not set exposure for camera %s", camera_name)
            wait_s = float(position.get("wait", 0.0))
            if wait_s > 0:
               time.sleep(wait_s)
            try:
               image = camera.snap()
            except Exception:
               logger.exception("Could not capture image from camera %s", camera_name)
               image = None
            axis_number = position.get("axis_number")
            label = f"{camera_name} ({exposure:g} ms)"
            if axis_number is not None:
               label += f" #{axis_number}"
            images.append((label, image))
         return images

      images = []
      for index, camera in enumerate(cameras, start=1):
         try:
            if "Channel" not in state:
               exposure = float(getattr(self, "_camera_exposure_ms", 20.0))
               if hasattr(camera, "set_exposure"):
                  camera.set_exposure(exposure)
         except Exception:
            logger.warning("Could not set exposure for camera %s", index, exc_info=True)
         try:
            image = camera.snap()
         except Exception:
            logger.exception("Could not capture image from camera %s", index)
            image = None
         camera_name = getattr(camera, "name", None) or f"Camera {index}"
         images.append((str(camera_name), image))
      return images

   def _capture_and_post_multiview(
      self, state: dict, fallback_cam, output_dir: str | None = None
   ) -> None:
      """Capture an image (blocking) and post it to the multi-view panel.

      Runs on the multi-axis worker thread. Never reads Qt widget state.
      """
      try:
         if not bool(getattr(self, "_multiview_capture_enabled", True)):
            return
      except Exception:
         return

      # Prefer webcam if it is already active; never create it from a worker thread.
      cam = getattr(self, "_webcam", None) or fallback_cam
      if cam is None or not hasattr(cam, "snap"):
         return

      # Apply exposure (best-effort)
      try:
         exp = float(getattr(self, "_camera_exposure_ms", 20.0))
      except Exception:
         exp = 20.0
      try:
         if hasattr(cam, "set_exposure"):
            cam.set_exposure(exp)
      except Exception:
         pass

      try:
         img = cam.snap()
      except Exception:
         return

      meta = {
         "experiment": "multiview",
         "state": dict(state),
         "timestamp": time.time(),
         "source": "multiview",
      }
      if output_dir is not None:
         meta["output_dir"] = output_dir
      self._post_and_save_multiview_image(img, meta)

   def _on_camera_fps_changed(self, fps: float) -> None:
      # If live is running, adjust the timer interval.
      try:
         if self._webcam_live:
            self._start_webcam_timer(float(fps))
      except Exception:
         pass

   def _on_camera_index_changed(self, camera_index: int) -> None:
      """Switch the preview camera and restart live capture if it was active."""
      camera_index = int(camera_index)
      if camera_index == self._webcam_index:
         return

      was_live = self._webcam_live
      self._webcam_live = False
      self._stop_webcam_timer()
      old_camera = self._webcam
      self._webcam = None
      managed_cameras = getattr(self, "cameras", [])
      if old_camera is not None and not any(
         old_camera is camera for camera in managed_cameras
      ):
         try:
            old_camera.disconnect()
         except Exception:
            logger.exception("Failed to release webcam index %s", self._webcam_index)

      self._webcam_index = camera_index
      if not was_live:
         return

      camera = self._ensure_webcam()
      if camera is None:
         try:
            self.camctl_tab.set_live_checked(False)
         except Exception:
            pass
         return
      self._webcam_live = True
      self._show_camera_view()
      self._start_webcam_timer()

   def _on_camera_snapshot(self) -> None:
      cam = self._ensure_webcam()
      if cam is None:
         return
      self._show_camera_view()
      try:
         rgb = cam.snap()
      except Exception as exc:
         QtWidgets.QMessageBox.warning(self, "Snapshot", f"Failed to capture frame.\n\nError: {exc}")
         return
      self._push_camera_frame_to_ui(rgb)

   def _start_webcam_timer(self, fps: float | None = None) -> None:
      if self._webcam_timer is None:
         self._webcam_timer = QtCore.QTimer(self)
         self._webcam_timer.timeout.connect(self._on_webcam_timer)
      if fps is None:
         try:
            fps = float(self.camctl_tab.fps_spin.value())
         except (AttributeError, TypeError, ValueError):
            fps = 10.0
      target_fps = float(fps)
      if target_fps <= 0:
         raise ValueError("Camera preview frame rate must be greater than zero.")
      self._webcam_timer.setInterval(max(1, round(1000.0 / target_fps)))
      self._webcam_timer.start()

   def _start_stage_position_timer(self) -> None:
      """Start the stage position update timer (500ms interval).
      
      Only updates when multiaxis is not running to avoid resource waste.
      """
      if self._stage_position_timer is None:
         self._stage_position_timer = QtCore.QTimer(self)
         self._stage_position_timer.setInterval(500)  # 500ms as required
         self._stage_position_timer.timeout.connect(self._update_stage_position_display)
         self._stage_position_timer.start()
         try:
            logger.info("Stage position timer started (500ms interval)")
         except Exception:
            pass
      else:
         # Timer already exists, just start it if not running
         if not self._stage_position_timer.isActive():
            self._stage_position_timer.start()
            try:
               logger.info("Stage position timer restarted (500ms interval)")
            except Exception:
               pass

   def _stop_stage_position_timer(self) -> None:
      """Stop the stage position update timer."""
      if self._stage_position_timer is not None:
         try:
            self._stage_position_timer.stop()
            logger.info("Stage position timer stopped")
         except Exception:
            pass

   def _update_stage_position_display(self) -> None:
      """Schedule the stage status read away from the GUI thread."""
      if self._stage_position_poll_in_flight:
         return
      if getattr(getattr(self, "stage_control_tab", None), "_is_moving", False):
         return

      stage = getattr(self, "stage", None)
      if stage is None or not hasattr(stage, "get_position"):
         self._set_stage_position_text("Stage: --")
         return

      self._stage_position_poll_in_flight = True

      def read_position():
         try:
            position = stage.get_position()
            if isinstance(position, (tuple, list)) and len(position) >= 2:
               result = ("position", float(position[0]), float(position[1]))
            else:
               result = ("invalid", position)
         except Exception as exc:
            result = ("error", str(exc))
         self.stage_position_read_completed.emit(result)

      try:
         threading.Thread(target=read_position, daemon=True).start()
      except RuntimeError:
         self._stage_position_poll_in_flight = False
         logger.exception("Could not start background stage status read")

   @QtCore.pyqtSlot(object)
   def _apply_stage_position_read(self, result: object) -> None:
      self._stage_position_poll_in_flight = False
      if not isinstance(result, tuple) or not result:
         logger.error("Stage status read returned an invalid result: %r", result)
         self._set_stage_position_text("Stage: error")
         return

      if result[0] == "position" and len(result) == 3:
         self._set_stage_position_text(
            f"Stage: X={result[1]:.2f}, Y={result[2]:.2f}"
         )
      elif result[0] == "invalid" and len(result) == 2:
         logger.warning("Unexpected stage position format: %r", result[1])
         self._set_stage_position_text("Stage: --")
      elif result[0] == "error" and len(result) == 2:
         logger.warning("Failed to get stage position: %s", result[1])
         self._set_stage_position_text("Stage: error")
      else:
         logger.error("Stage status read returned an unknown result: %r", result)
         self._set_stage_position_text("Stage: error")

   def _set_stage_position_text(self, text: str) -> None:
      """Set the stage position label text with thread-safe UI update."""
      try:
         label = getattr(self, '_stage_position_label', None)
         if label is not None:
            label.setText(text)
      except Exception:
         pass

   def _stop_webcam_timer(self) -> None:
      try:
         if self._webcam_timer is not None:
            self._webcam_timer.stop()
      except Exception:
         pass

   def _on_camera_live_toggled(self, enabled: bool) -> None:
      if enabled:
         cam = self._ensure_webcam()
         if cam is None:
            try:
               self.camctl_tab.set_live_checked(False)
            except Exception:
               pass
            return
         self._webcam_live = True
         self._show_camera_view()
         self._start_webcam_timer(float(self.camctl_tab.fps_spin.value()))
      else:
         self._webcam_live = False
         self._stop_webcam_timer()

   def _on_webcam_timer(self) -> None:
      cam = self._ensure_webcam()
      if cam is None:
         self._stop_webcam_timer()
         return
      try:
         rgb = cam.snap()
      except Exception:
         return
      self._push_camera_frame_to_ui(rgb)
      
   # def _create_menus(self):
   #    menubar = self.menuBar()

   #    file_menu = menubar.addMenu("&File")

   #    save_exp = QAction("Save Experiment", self)
   #    load_exp = QAction("Load Experiment", self)

   #    save_exp.triggered.connect(self.save_full_experiment)
   #    load_exp.triggered.connect(self.load_full_experiment)

   #    file_menu.addAction(save_exp)
   #    file_menu.addAction(load_exp)
   #    file_menu.addSeparator()
      
   #    save_layout_action = QAction("Save Layout as Default", self)
   #    save_layout_action.triggered.connect(self._save_layout)
   #    file_menu.addAction(save_layout_action)

   #    reset_layout_action = QAction("Reset Layout to Default", self)
   #    reset_layout_action.triggered.connect(self._reset_layout)
   #    file_menu.addAction(reset_layout_action)

   #    file_menu.addSeparator()
   #    quit_action = QAction("Quit", self)
   #    quit_action.triggered.connect(self.close)
   #    file_menu.addAction(quit_action)

   #    # --- Action menu ---
   #    action_menu = menubar.addMenu("&Action")

   #    run_multiaxis_action = QAction("Run Multi‑Axis", self)
   #    run_multiaxis_action.setShortcut("Ctrl+R")
   #    run_multiaxis_action.triggered.connect(self._start_multiaxis)
   #    action_menu.addAction(run_multiaxis_action)

   #    stop_measurement_action = QAction("Stop Measurement", self)
   #    stop_measurement_action.setShortcut("Ctrl+S")
   #    stop_measurement_action.triggered.connect(self._stop_multiaxis)
   #    action_menu.addAction(stop_measurement_action)

   #    action_menu.addSeparator()

   #    run_demo_action = QAction("Run Demo Experiment", self)
   #    run_demo_action.setShortcut("Ctrl+D")
   #    run_demo_action.triggered.connect(lambda: self._start_experiment(self.demo_tab.get_config() if hasattr(self.demo_tab, 'get_config') else {}))
   #    action_menu.addAction(run_demo_action)

   #    stop_demo_action = QAction("Stop Demo Experiment", self)
   #    stop_demo_action.setShortcut("Ctrl+E")
   #    stop_demo_action.triggered.connect(self._stop_experiment)
   #    action_menu.addAction(stop_demo_action)

   #    help_menu = menubar.addMenu("&Help")
   #    about_action = QAction("About", self)
   #    about_action.triggered.connect(self._show_about)
   #    help_menu.addAction(about_action)

   #    # View menu for toggling docks
   #    view_menu = menubar.addMenu("&View")
   #    try:
   #       demo_act = QAction("Demo", self, checkable=True)
   #       demo_act.setChecked(True)
   #       demo_act.triggered.connect(lambda checked: self.demo_dock.setVisible(bool(checked)))
   #       view_menu.addAction(demo_act)

   #       multi_act = QAction("Multi‑Axis", self, checkable=True)
   #       multi_act.setChecked(True)
   #       multi_act.triggered.connect(lambda checked: self.multi_dock.setVisible(bool(checked)))
   #       view_menu.addAction(multi_act)

   #       view_menu.addSeparator()

   #       cam_act = QAction("Camera", self, checkable=True)
   #       cam_act.setChecked(True)
   #       cam_act.triggered.connect(lambda checked: self.cam_dock.setVisible(bool(checked)))
   #       view_menu.addAction(cam_act)

   #       detimg_act = QAction("Detector Images", self, checkable=True)
   #       detimg_act.setChecked(True)
   #       detimg_act.triggered.connect(lambda checked: self.detimg_dock.setVisible(bool(checked)))
   #       view_menu.addAction(detimg_act)

   #       plot_act = QAction("Plot", self, checkable=True)
   #       plot_act.setChecked(True)
   #       plot_act.triggered.connect(lambda checked: self.plot_dock.setVisible(bool(checked)))
   #       view_menu.addAction(plot_act)

   #       detctl_act = QAction("Detector Controls", self, checkable=True)
   #       detctl_act.setChecked(True)
   #       detctl_act.triggered.connect(lambda checked: self.detctl_dock.setVisible(bool(checked)))
   #       view_menu.addAction(detctl_act)
   #    except Exception:
   #       pass
   def _create_menus(self):
      menubar = self.menuBar()
      if sys.platform == "darwin":
         use_window_menu = os.environ.get("MICROSCOPE_IN_WINDOW_MENU", "").strip().lower() in {
            "1", "true", "yes",
         }
         menubar.setNativeMenuBar(not use_window_menu)
         if use_window_menu:
            menubar.setStyleSheet("QMenuBar { padding-left: 72px; }")

      file_menu = menubar.addMenu("&File")

      load_hw_cfg = QAction("Load Hardware Config…", self)
      load_hw_cfg.triggered.connect(self.load_hardware_config)
      file_menu.addAction(load_hw_cfg)
      configure_hw = QAction("Configure Hardware…", self)
      configure_hw.setMenuRole(QAction.MenuRole.NoRole)
      configure_hw.triggered.connect(self.configure_hardware)
      file_menu.addAction(configure_hw)
      file_menu.addSeparator()

      save_exp = QAction("Save Experiment", self)
      load_exp = QAction("Load Experiment", self)

      save_exp.triggered.connect(self.save_full_experiment)
      load_exp.triggered.connect(self.load_full_experiment)

      file_menu.addAction(save_exp)
      file_menu.addAction(load_exp)
      file_menu.addSeparator()

      load_data_action = QAction("Load Data…", self)
      load_data_action.setShortcut("Ctrl+O")
      load_data_action.triggered.connect(lambda: self.live_tab._on_load_data())
      file_menu.addAction(load_data_action)
      resume_multiaxis_action = QAction("Resume Multi-Axis Run…", self)
      resume_multiaxis_action.triggered.connect(
         lambda: self._resume_multiaxis_checkpoint()
      )
      file_menu.addAction(resume_multiaxis_action)

      keep_layout_action = QAction("Keep Current Layout When Loading", self)
      keep_layout_action.setCheckable(True)
      keep_layout_action.setChecked(True)
      keep_layout_action.setToolTip(
          "When checked, the current view mode, X axis, Z slice, draw-lines and\n"
          "window size are preserved after loading data.\n"
          "When unchecked, the layout is inferred from the loaded data."
      )
      # Keep in sync with the toolbar button's menu action on live_tab
      def _sync_keep_layout(checked: bool):
          try:
              self.live_tab.keep_layout_action.setChecked(checked)
          except Exception:
              pass
      keep_layout_action.toggled.connect(_sync_keep_layout)
      # Also sync back when live_tab's own action is toggled
      try:
          self.live_tab.keep_layout_action.toggled.connect(keep_layout_action.setChecked)
      except Exception:
          pass
      file_menu.addAction(keep_layout_action)

      save_multichannel_action = QAction("Save as Multi-Channel File", self)
      save_multichannel_action.setCheckable(True)
      save_multichannel_action.setChecked(True)   # mirrors demo_tab default
      save_multichannel_action.setToolTip(
          "When checked, all detector streams are saved into a single\n"
          "multi-channel HDF5 file that can be loaded in one go.\n"
          "When unchecked, each detector gets its own .h5/.txt pair."
      )
      # Bidirectional sync with demo_tab.multichannel_cb
      def _sync_mc_to_cb(checked: bool):
          try:
              self.demo_tab.multichannel_cb.setChecked(checked)
          except Exception:
              pass
      save_multichannel_action.toggled.connect(_sync_mc_to_cb)
      try:
          self.demo_tab.multichannel_cb.toggled.connect(save_multichannel_action.setChecked)
      except Exception:
          pass
      file_menu.addAction(save_multichannel_action)
      file_menu.addSeparator()

      export_channels_action = QAction("Export All Channels…", self)
      export_channels_action.setShortcut("Ctrl+Shift+E")
      export_channels_action.triggered.connect(lambda: self.live_tab.export_all_channels())
      file_menu.addAction(export_channels_action)
      file_menu.addSeparator()

      save_layout_action = QAction("Save Layout as Default", self)
      save_layout_action.triggered.connect(lambda: self._save_layout(kind="default", notify=True))
      file_menu.addAction(save_layout_action)

      save_layout_file_action = QAction("Save Layout to File…", self)
      save_layout_file_action.triggered.connect(self._save_layout_to_file)
      file_menu.addAction(save_layout_file_action)

      reset_layout_default_action = QAction("Reset Layout to Default", self)
      reset_layout_default_action.triggered.connect(self._reset_layout_to_default)
      file_menu.addAction(reset_layout_default_action)

      reset_layout_original_action = QAction("Reset Layout to Original", self)
      reset_layout_original_action.triggered.connect(self._reset_layout_to_original)
      file_menu.addAction(reset_layout_original_action)

      auto_arrange_action = QAction("Auto‑arrange Visible Panels", self)
      auto_arrange_action.triggered.connect(self._auto_arrange_visible_panels)
      file_menu.addAction(auto_arrange_action)

      file_menu.addSeparator()
      quit_action = QAction("Quit", self)
      quit_action.triggered.connect(self.close)
      file_menu.addAction(quit_action)

      # --- Play menu ---
      play_menu = menubar.addMenu("&Play")

      play_action = QAction("Play", self)
      play_action.setShortcut("Ctrl+D")
      play_action.triggered.connect(self._on_play_action)
      play_menu.addAction(play_action)

      stop_play_action = QAction("Stop", self)
      stop_play_action.setShortcut("Ctrl+E")
      stop_play_action.triggered.connect(self._on_stop_play_action)
      play_menu.addAction(stop_play_action)

      speed_menu = play_menu.addMenu("Speed")
      speed_group = QActionGroup(self)
      speed_group.setExclusive(True)
      for txt, val in (("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0), ("5x", 5.0)):
         act = QAction(txt, self)
         act.setCheckable(True)
         if abs(val - 1.0) < 1e-9:
            act.setChecked(True)
         act.triggered.connect(lambda checked, s=val: self._set_playback_speed(s) if checked else None)
         speed_group.addAction(act)
         speed_menu.addAction(act)

      # --- Action menu ---
      safety_menu = menubar.addMenu("&Safety")
      self._emergency_stop_action = QAction("Emergency Stop", self)
      self._emergency_stop_action.setShortcut("Ctrl+Shift+Escape")
      self._emergency_stop_action.setToolTip(
         "Stop supported motion, active runs, and illumination. Software stop only."
      )
      self._emergency_stop_action.triggered.connect(self._emergency_stop)
      safety_menu.addAction(self._emergency_stop_action)

      self._reset_emergency_stop_action = QAction("Reset Emergency Stop…", self)
      self._reset_emergency_stop_action.setEnabled(False)
      self._reset_emergency_stop_action.triggered.connect(self._reset_emergency_stop)
      safety_menu.addAction(self._reset_emergency_stop_action)

      action_menu = menubar.addMenu("&Action")

      run_multiaxis_action = QAction("Run Multi‑Axis", self)
      run_multiaxis_action.setShortcut("Ctrl+R")
      run_multiaxis_action.triggered.connect(self._start_multiaxis)
      action_menu.addAction(run_multiaxis_action)

      stop_measurement_action = QAction("Stop Measurement", self)
      stop_measurement_action.setShortcut("Ctrl+S")
      stop_measurement_action.triggered.connect(self._stop_multiaxis)
      action_menu.addAction(stop_measurement_action)

      # View menu for toggling docks
      view_menu = menubar.addMenu("&View")
      try:
         self._view_dock_actions = {}

         camctl_act = QAction("Camera Control", self, checkable=True)
         camctl_act.setChecked(True)
         camctl_act.triggered.connect(lambda checked: self.camctl_dock.setVisible(bool(checked)))
         view_menu.addAction(camctl_act)
         self._view_dock_actions["camctl"] = camctl_act

         cam_act = QAction("Camera", self, checkable=True)
         cam_act.setChecked(True)
         cam_act.triggered.connect(lambda checked: self.cam_dock.setVisible(bool(checked)))
         view_menu.addAction(cam_act)
         self._view_dock_actions["camera"] = cam_act

         view_menu.addSeparator()
         multiviewctl_act = QAction("Multi View Control", self, checkable=True)
         multiviewctl_act.setChecked(True)
         multiviewctl_act.triggered.connect(lambda checked: self.multiviewctl_dock.setVisible(bool(checked)))
         view_menu.addAction(multiviewctl_act)
         self._view_dock_actions["multiviewctl"] = multiviewctl_act

         multiview_act = QAction("Multi View Camera", self, checkable=True)
         multiview_act.setChecked(True)
         multiview_act.triggered.connect(lambda checked: self.multiview_dock.setVisible(bool(checked)))
         view_menu.addAction(multiview_act)
         self._view_dock_actions["multiview"] = multiview_act

         view_menu.addSeparator()

         detctl_act = QAction("Detector Controls", self, checkable=True)
         detctl_act.setChecked(True)
         detctl_act.triggered.connect(lambda checked: self.detctl_dock.setVisible(bool(checked)))
         view_menu.addAction(detctl_act)
         self._view_dock_actions["detctl"] = detctl_act
         
         demo_act = QAction("Strip Chart", self, checkable=True)
         demo_act.setChecked(True)
         demo_act.triggered.connect(lambda checked: self.demo_dock.setVisible(bool(checked)))
         view_menu.addAction(demo_act)
         self._view_dock_actions["demo"] = demo_act

         multi_act = QAction("Multi‑Axis", self, checkable=True)
         multi_act.setChecked(True)
         multi_act.triggered.connect(lambda checked: self.multi_dock.setVisible(bool(checked)))
         view_menu.addAction(multi_act)
         self._view_dock_actions["multiaxis"] = multi_act

         detimg_act = QAction("Detector Images", self, checkable=True)
         detimg_act.setChecked(True)
         detimg_act.triggered.connect(lambda checked: self.detimg_dock.setVisible(bool(checked)))
         view_menu.addAction(detimg_act)
         self._view_dock_actions["detimg"] = detimg_act

         plot_act = QAction("Plot", self, checkable=True)
         plot_act.setChecked(True)
         plot_act.triggered.connect(lambda checked: self.plot_dock.setVisible(bool(checked)))
         view_menu.addAction(plot_act)
         self._view_dock_actions["plot"] = plot_act

      except Exception as e:
         logger.exception("Error creating View menu: %s", e)
         pass

      # --- Tools menu ---
      tools_menu = menubar.addMenu("&Tools")
      
      add_plugins_action = QAction("Add Plugins…", self)
      add_plugins_action.triggered.connect(self._add_plugins)
      tools_menu.addAction(add_plugins_action)
      
      manage_plugins_action = QAction("Manage Plugins…", self)
      manage_plugins_action.triggered.connect(self._manage_plugins)
      tools_menu.addAction(manage_plugins_action)
      
      tools_menu.addSeparator()
      
      plugin_info_action = QAction("Plugin Info…", self)
      plugin_info_action.triggered.connect(self._show_plugin_info)
      tools_menu.addAction(plugin_info_action)

      # Help should be the last menu on the menubar.
      help_menu = menubar.addMenu("&Help")
      about_action = QAction("About", self)
      about_action.triggered.connect(self._show_about)
      help_menu.addAction(about_action)
   
   def _add_plugins(self):
      """Add plugins dialog."""
      if not PLUGINS_AVAILABLE or self._plugin_manager is None:
         QtWidgets.QMessageBox.warning(self, "Plugins Not Available", 
            "Plugin system is not available.")
         return
      
      file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
         self,
         "Load Plugin",
         str(Path.home()),
         "Python Files (*.py);;All Files (*)"
      )
      
      if not file_path:
         return
      
      plugin_name = Path(file_path).stem
      success = self._plugin_manager.load_plugin(plugin_name, Path(file_path))
      
      if success:
         QtWidgets.QMessageBox.information(self, "Plugin Loaded", 
            f"Successfully loaded plugin: {plugin_name}")
      else:
         QtWidgets.QMessageBox.warning(self, "Plugin Load Failed", 
            f"Failed to load plugin: {plugin_name}")
   
   def _manage_plugins(self):
      """Manage loaded plugins dialog."""
      if not PLUGINS_AVAILABLE or self._plugin_manager is None:
         QtWidgets.QMessageBox.warning(self, "Plugins Not Available", 
            "Plugin system is not available.")
         return
      
      # Create plugin management dialog
      dialog = QtWidgets.QDialog(self)
      dialog.setWindowTitle("Manage Plugins")
      dialog.setMinimumSize(500, 400)
      
      layout = QtWidgets.QVBoxLayout(dialog)
      
      # Plugin list
      plugin_list = QtWidgets.QListWidget()
      plugins = self._plugin_manager.get_all_plugin_info()
      
      for plugin_name, info in plugins.items():
         item = QtWidgets.QListWidgetItem(f"{plugin_name} ({info.get('version', 'N/A')})")
         item.setData(QtCore.Qt.ItemDataRole.UserRole, plugin_name)
         
         # Add enabled/disabled indicator
         status = "✓" if info.get('enabled', False) else "✗"
         item.setText(f"{status} {item.text()}")
         
         plugin_list.addItem(item)
      
      layout.addWidget(plugin_list)
      
      # Buttons
      button_layout = QtWidgets.QHBoxLayout()
      
      enable_btn = QtWidgets.QPushButton("Enable Selected")
      disable_btn = QtWidgets.QPushButton("Disable Selected")
      configure_btn = QtWidgets.QPushButton("Configure Selected")
      run_btn = QtWidgets.QPushButton("Run Selected")
      remove_btn = QtWidgets.QPushButton("Remove Selected")
      close_btn = QtWidgets.QPushButton("Close")
      
      button_layout.addWidget(enable_btn)
      button_layout.addWidget(disable_btn)
      button_layout.addWidget(configure_btn)
      button_layout.addWidget(run_btn)
      button_layout.addWidget(remove_btn)
      button_layout.addStretch()
      button_layout.addWidget(close_btn)
      
      layout.addLayout(button_layout)
      
      # Define refresh function first
      def _refresh_plugin_list(list_widget):
         list_widget.clear()
         plugins = self._plugin_manager.get_all_plugin_info()
         for plugin_name, info in plugins.items():
            item = QtWidgets.QListWidgetItem(f"{plugin_name} ({info.get('version', 'N/A')})")
            item.setData(QtCore.Qt.ItemDataRole.UserRole, plugin_name)
            status = "✓" if info.get('enabled', False) else "✗"
            item.setText(f"{status} {item.text()}")
            list_widget.addItem(item)
      
      # Button connections
      def enable_selected():
         current_item = plugin_list.currentItem()
         if current_item:
            plugin_name = current_item.data(QtCore.Qt.ItemDataRole.UserRole)
            self._plugin_manager.enable_plugin(plugin_name)
            _refresh_plugin_list(plugin_list)
      
      def disable_selected():
         current_item = plugin_list.currentItem()
         if current_item:
            plugin_name = current_item.data(QtCore.Qt.ItemDataRole.UserRole)
            self._plugin_manager.disable_plugin(plugin_name)
            _refresh_plugin_list(plugin_list)
      
      def configure_selected():
         current_item = plugin_list.currentItem()
         if current_item:
            plugin_name = current_item.data(QtCore.Qt.ItemDataRole.UserRole)
            # Show configuration dialog (simplified)
            QtWidgets.QMessageBox.information(self, "Configure Plugin", 
               f"Configuration dialog for {plugin_name} would appear here.")
      
      def remove_selected():
         current_item = plugin_list.currentItem()
         if current_item:
            plugin_name = current_item.data(QtCore.Qt.ItemDataRole.UserRole)
            reply = QtWidgets.QMessageBox.question(self, "Remove Plugin", 
               f"Are you sure you want to remove plugin: {plugin_name}?",
               QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No)
            
            if reply == QtWidgets.QMessageBox.StandardButton.Yes:
               self._plugin_manager.unload_plugin(plugin_name)
               _refresh_plugin_list(plugin_list)
      
      def run_selected():
         current_item = plugin_list.currentItem()
         if current_item:
            plugin_name = current_item.data(QtCore.Qt.ItemDataRole.UserRole)
            self._run_plugin_on_last_scan_data(plugin_name)
      
      enable_btn.clicked.connect(enable_selected)
      disable_btn.clicked.connect(disable_selected)
      configure_btn.clicked.connect(configure_selected)
      run_btn.clicked.connect(run_selected)
      remove_btn.clicked.connect(remove_selected)
      close_btn.clicked.connect(dialog.accept)
      
      dialog.exec()
   
   def _run_plugin_on_last_scan_data(self, plugin_name: str):
      """Run a plugin on the last multi-axis scan data."""
      if not PLUGINS_AVAILABLE or self._plugin_manager is None:
         QtWidgets.QMessageBox.warning(self, "Plugins Not Available", 
            "Plugin system is not available.")
         return
      
      # Get the plugin
      plugin = self._plugin_manager.get_plugin(plugin_name)
      if not plugin:
         QtWidgets.QMessageBox.warning(self, "Plugin Not Found", 
            f"Plugin '{plugin_name}' is not loaded.")
         return
      
      # Get multi-axis scan data from live tab
      try:
         if not hasattr(self, 'live_tab') or self.live_tab is None:
            QtWidgets.QMessageBox.warning(self, "Live Tab Not Available", 
               "Live tab is not available to get scan data.")
            return
         
         scan_data = self.live_tab.get_multiaxis_scan_data()
         
         # Debug: Show what scan data was retrieved
         print(f"[MainWindow] Retrieved scan data: {scan_data is not None}")
         if scan_data:
            print(f"[MainWindow] Scan data keys: {list(scan_data.keys())}")
            print(f"[MainWindow] Detector IDs: {scan_data.get('detector_ids', [])}")
            print(f"[MainWindow] Detector data keys: {list(scan_data.get('detector_data', {}).keys())}")
            print(f"[MainWindow] Number of positions: {len(scan_data.get('positions', []))}")
            print(f"[MainWindow] Scan dimensions: {scan_data.get('scan_dimensions')}")
         
         if not scan_data or not scan_data.get('detector_data'):
            QtWidgets.QMessageBox.information(self, "No Scan Data", 
               "No multi-axis scan data available. Run a multi-axis scan first.")
            return
         
         # Create PluginData object
         from plugins.base_plugin import PluginData
         import numpy as np
         
         plugin_data = PluginData(
            detector_data={k: np.array(v) for k, v in scan_data['detector_data'].items()},
            positions={},
            timestamps=np.array(scan_data['timestamps']),
            detector_ids=scan_data['detector_ids']
         )
         
         # Check if this is the multi-axis scan decoder and use its manual execution method
         if plugin_name == 'multiaxis_scan_decoder' and hasattr(plugin, 'manual_execute_with_data'):
            # Load plugin config from file if it exists
            from pathlib import Path
            config_file = Path.cwd() / 'plugin' / 'multiaxis_scan_decoder_config.json'
            if config_file.exists():
               try:
                  import json
                  with open(config_file) as f:
                     config = json.load(f)
                  # Re-initialize plugin with the config
                  plugin.initialize(config)
                  print(f"[MainWindow] Loaded plugin config from {config_file}")
               except Exception as e:
                  print(f"[MainWindow] Failed to load plugin config: {e}")
            
            success = plugin.manual_execute_with_data(
               scan_data['detector_data'],
               scan_data['positions'],
               scan_data.get('scan_dimensions')
            )
            
            if success:
               # Register plugin with detector image panel for tooltips
               if hasattr(self, 'live_tab') and hasattr(self.live_tab, 'detector_image_panel'):
                  self.live_tab.detector_image_panel.register_decoder_plugin(plugin_name, plugin)
               
               QtWidgets.QMessageBox.information(self, "Plugin Execution Result", 
                  f"Plugin '{plugin_name}' executed successfully.\n\n"
                  f"Decoded data generated with shape: {plugin._decoded_data.shape if plugin._decoded_data is not None else 'N/A'}")
            else:
               QtWidgets.QMessageBox.warning(self, "Plugin Execution Failed", 
                  f"Plugin '{plugin_name}' execution failed.")
            return
         
         # Check if this is the clickable decoder and use its manual execution method
         if plugin_name == 'clickable_decoder' and hasattr(plugin, 'manual_execute_with_data'):
            # Load plugin config from file if it exists
            from pathlib import Path
            config_file = Path.cwd() / 'plugin' / 'clickable_decoder_config.json'
            if config_file.exists():
               try:
                  import json
                  with open(config_file) as f:
                     config = json.load(f)
                  # Re-initialize plugin with the config
                  plugin.initialize(config)
                  print(f"[MainWindow] Loaded plugin config from {config_file}")
               except Exception as e:
                  print(f"[MainWindow] Failed to load plugin config: {e}")
            
            success = plugin.manual_execute_with_data(
               scan_data['detector_data'],
               scan_data['positions'],
               scan_data.get('scan_dimensions')
            )
            
            if success:
               # Register plugin with detector image panel for tooltips
               if hasattr(self, 'live_tab') and hasattr(self.live_tab, 'detector_image_panel'):
                  self.live_tab.detector_image_panel.register_decoder_plugin(plugin_name, plugin)
               
               QtWidgets.QMessageBox.information(self, "Plugin Execution Result", 
                  f"Plugin '{plugin_name}' executed successfully.\n\n"
                  f"Decoded data generated with shape: {plugin._decoded_data.shape if plugin._decoded_data is not None else 'N/A'}")
            else:
               QtWidgets.QMessageBox.warning(self, "Plugin Execution Failed", 
                  f"Plugin '{plugin_name}' execution failed.")
            return
            
            if success:
               QtWidgets.QMessageBox.information(self, "Plugin Execution Result", 
                  f"Plugin '{plugin_name}' executed successfully.\n\n"
                  f"Decoded data generated with shape: {plugin._decoded_data.shape if plugin._decoded_data is not None else 'N/A'}")
            else:
               QtWidgets.QMessageBox.warning(self, "Plugin Execution Failed", 
                  f"Plugin '{plugin_name}' execution failed.")
            return
         
         # For other plugins, use the standard experiment lifecycle
         # Add position history for multi-axis scan decoder
         if hasattr(plugin, '_position_history'):
            plugin._position_history = scan_data['positions']
         
         # Add scan dimensions info
         if hasattr(plugin, '_scan_dimensions'):
            plugin._scan_dimensions = scan_data.get('scan_dimensions')
         
         # Manually trigger experiment start for plugins that need it
         if hasattr(plugin, 'on_experiment_start'):
            plugin.on_experiment_start({})
         
         # Process the data with the plugin
         result = plugin.process_data(plugin_data)
         
         # Manually trigger experiment end for plugins that need it
         if hasattr(plugin, 'on_experiment_end'):
            plugin.on_experiment_end({}, result)
         
         # Show result
         if result.success:
            message = f"Plugin '{plugin_name}' executed successfully.\n\n"
            message += f"Message: {result.message}\n"
            
            if result.extracted_features:
               message += f"\nExtracted Features:\n"
               for key, value in result.extracted_features.items():
                  message += f"  {key}: {value}\n"
            
            QtWidgets.QMessageBox.information(self, "Plugin Execution Result", message)
         else:
            QtWidgets.QMessageBox.warning(self, "Plugin Execution Failed", 
               f"Plugin '{plugin_name}' execution failed:\n{result.message}")
         
      except Exception as e:
         QtWidgets.QMessageBox.critical(self, "Plugin Execution Error", 
            f"Error running plugin '{plugin_name}':\n{str(e)}")
         logger.exception(f"Error running plugin {plugin_name} on scan data")
   
   def _show_plugin_info(self):
      """Show information about loaded plugins."""
      if not PLUGINS_AVAILABLE or self._plugin_manager is None:
         QtWidgets.QMessageBox.warning(self, "Plugins Not Available", 
            "Plugin system is not available.")
         return
      
      plugins = self._plugin_manager.get_all_plugin_info()
      
      if not plugins:
         QtWidgets.QMessageBox.information(self, "Plugin Info", "No plugins loaded.")
         return
      
      info_text = "Loaded Plugins:\n\n"
      for plugin_name, info in plugins.items():
         info_text += f"Name: {info.get('name', plugin_name)}\n"
         info_text += f"Version: {info.get('version', 'N/A')}\n"
         info_text += f"Description: {info.get('description', 'No description')}\n"
         info_text += f"Author: {info.get('author', 'Unknown')}\n"
         info_text += f"Enabled: {info.get('enabled', False)}\n"
         info_text += f"Required Detectors: {', '.join(info.get('required_detectors', []))}\n"
         info_text += f"Required Axes: {', '.join(info.get('required_axes', []))}\n"
         info_text += "-" * 40 + "\n"
      
      QtWidgets.QMessageBox.information(self, "Plugin Information", info_text)
   
   def _execute_plugin_movement_commands(self, commands: list) -> bool:
      """Execute movement commands from plugins.
      
      Args:
          commands: List of movement command dictionaries
          
      Returns:
          True if execution successful, False otherwise
      """
      if self._emergency_stop_latched:
         logger.warning("Ignoring plugin movement request while Emergency Stop is latched")
         return False
      if not commands:
         return False
      
      logger.info(f"Executing {len(commands)} plugin movement commands")
      
      try:
         # Collect target positions for all axes
         target_x = None
         target_y = None
         target_z = None
         
         # Get current positions first
         current_x = 0.0
         current_y = 0.0
         current_z = 0.0
         
         try:
            if self.stage and hasattr(self.stage, 'get_position'):
               pos = self.stage.get_position()
               current_x = pos[0] if len(pos) > 0 else 0.0
               current_y = pos[1] if len(pos) > 1 else 0.0
               logger.info(f"Current stage position: X={current_x:.3f}, Y={current_y:.3f}")
         except Exception as e:
            logger.warning(f"Failed to get current stage position: {e}")
         
         try:
            if self.focus and hasattr(self.focus, 'get_position'):
               current_z = self.focus.get_position()
               logger.info(f"Current focus position: Z={current_z:.3f}")
         except Exception as e:
            logger.warning(f"Failed to get current focus position: {e}")
         
         # Process commands to determine target positions
         for cmd in commands:
            axis = cmd.get("axis", "").lower()
            position = cmd.get("position", 0.0)
            relative = cmd.get("relative", False)
            
            logger.info(f"Processing command: axis={axis}, position={position:.3f}, relative={relative}")
            
            if axis == "x":
               if relative:
                  target_x = current_x + position
                  logger.info(f"  Target X (relative): {target_x:.3f}")
               else:
                  target_x = position
                  logger.info(f"  Target X (absolute): {target_x:.3f}")
            
            elif axis == "y":
               if relative:
                  target_y = current_y + position
                  logger.info(f"  Target Y (relative): {target_y:.3f}")
               else:
                  target_y = position
                  logger.info(f"  Target Y (absolute): {target_y:.3f}")
            
            elif axis == "z":
               if relative:
                  target_z = current_z + position
                  logger.info(f"  Target Z (relative): {target_z:.3f}")
               else:
                  target_z = position
                  logger.info(f"  Target Z (absolute): {target_z:.3f}")
         
         # Execute movements
         # For X and Y, move together if both are specified
         if target_x is not None or target_y is not None:
            if self.stage and hasattr(self.stage, 'move_to'):
               # Use current position if not specified
               final_x = target_x if target_x is not None else current_x
               final_y = target_y if target_y is not None else current_y
               
               logger.info(f"Calling stage.move_to(X={final_x:.3f}, Y={final_y:.3f})")
               
               # Convert to steps if needed
               try:
                  from gui.tabs.move_motors_tab import StageControlTab
                  # This conversion logic should match what's in move_motors_tab
                  # For now, just call move_to directly
                  self.stage.move_to(final_x, final_y)
                  logger.info(f"Plugin moved stage to X={final_x:.3f}, Y={final_y:.3f}")
               except Exception as e:
                  logger.warning(f"Failed to move stage: {e}")
                  import traceback
                  traceback.print_exc()
            else:
               logger.warning("Stage not available or does not have move_to method")
         
         # For Z, move separately
         if target_z is not None:
            if self.focus and hasattr(self.focus, 'move_to'):
               try:
                  logger.info(f"Calling focus.move_to(Z={target_z:.3f})")
                  self.focus.move_to(target_z)
                  logger.info(f"Plugin moved Z axis to {target_z:.3f}")
               except Exception as e:
                  logger.warning(f"Failed to move Z axis: {e}")
                  import traceback
                  traceback.print_exc()
            else:
               logger.warning("Focus not available or does not have move_to method")
         
         return True
      except Exception as e:
         logger.exception(f"Error executing plugin movement commands: {e}")
         return False
   
   def _reset_layout_to_default(self):
      """Reset the current layout to the last-saved default layout (if any)."""
      restored = self._load_layout(kind="default")
      if not restored:
         # If no saved default exists, fall back to the shipped full/original layout.
         self._apply_full_layout()
         self._sync_view_menu_checks()

      QtWidgets.QMessageBox.information(
         self,
         "Layout Reset",
         "Layout reset to default.",
      )

   def _reset_layout_to_original(self):
      """Reset the current layout to the shipped (full) original layout."""
      restored = False
      try:
         if self._original_layout_geometry is not None:
            self.restoreGeometry(self._original_layout_geometry)
            restored = True
      except Exception:
         pass
      try:
         if self._original_layout_state is not None:
            self.restoreState(self._original_layout_state)
            restored = True
      except Exception:
         pass

      if not restored:
         self._apply_full_layout()
      self._sync_view_menu_checks()
      QtWidgets.QMessageBox.information(
         self,
         "Layout Reset",
         "Layout reset to original.",
      )

   def _settings(self) -> QtCore.QSettings:
      return QtCore.QSettings("MicroscopeController", "MainWindow")

   def _layout_keys(self, kind: str) -> tuple[str, str]:
      # kind is either "default" or "legacy" (migrated from older versions)
      if kind == "default":
         return ("default/geometry", "default/windowState")
      if kind == "legacy":
         return ("geometry", "windowState")
      raise ValueError(f"Unknown layout kind: {kind}")

   def _apply_full_layout(self) -> None:
      """Apply a deterministic 'full' layout with all panels docked and visible.
      
      Supports 2-4 column layouts based on the number of available panels.
      """
      try:
         docks = [
            getattr(self, "multi_dock", None),
            getattr(self, "demo_dock", None),
            getattr(self, "multiviewctl_dock", None),
            getattr(self, "cam_dock", None),
            getattr(self, "camctl_dock", None),
            getattr(self, "multiview_dock", None),
            getattr(self, "detimg_dock", None),
            getattr(self, "plot_dock", None),
            getattr(self, "detctl_dock", None),
            getattr(self, "stage_control_dock", None),
            getattr(self, "z_position_dock", None),
            getattr(self, "excitation_control_dock", None),
            getattr(self, "stage_calibration_dock", None),
         ]
         docks = [d for d in docks if d is not None]
         for d in docks:
            try:
               d.setFloating(False)
            except Exception:
               pass
            try:
               d.setVisible(True)
            except Exception:
               pass

         # Determine number of columns based on available panel count
         num_docks = len(docks)
         if num_docks <= 6:
            num_columns = 2
         elif num_docks <= 9:
            num_columns = 3
         else:
            num_columns = 4

         if num_columns == 2:
            # Traditional 2-column layout
            # Left column: Multi‑Axis / Strip Chart / Multi View Control
            if getattr(self, "multi_dock", None) is not None:
               self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self.multi_dock)
            if getattr(self, "demo_dock", None) is not None and getattr(self, "multi_dock", None) is not None:
               self.splitDockWidget(self.multi_dock, self.demo_dock, QtCore.Qt.Orientation.Vertical)
            if getattr(self, "multiviewctl_dock", None) is not None and getattr(self, "demo_dock", None) is not None:
               self.splitDockWidget(self.demo_dock, self.multiviewctl_dock, QtCore.Qt.Orientation.Vertical)

            # Right column: camera-related + live plots/controls (stacked)
            if getattr(self, "cam_dock", None) is not None:
               self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.cam_dock)
            if getattr(self, "camctl_dock", None) is not None and getattr(self, "cam_dock", None) is not None:
               self.splitDockWidget(self.cam_dock, self.camctl_dock, QtCore.Qt.Orientation.Vertical)
            if getattr(self, "multiview_dock", None) is not None and getattr(self, "camctl_dock", None) is not None:
               self.splitDockWidget(self.camctl_dock, self.multiview_dock, QtCore.Qt.Orientation.Vertical)
            if getattr(self, "detimg_dock", None) is not None and getattr(self, "multiview_dock", None) is not None:
               self.splitDockWidget(self.multiview_dock, self.detimg_dock, QtCore.Qt.Orientation.Vertical)
            if getattr(self, "plot_dock", None) is not None and getattr(self, "detimg_dock", None) is not None:
               self.splitDockWidget(self.detimg_dock, self.plot_dock, QtCore.Qt.Orientation.Vertical)
            if getattr(self, "detctl_dock", None) is not None and getattr(self, "plot_dock", None) is not None:
               self.splitDockWidget(self.plot_dock, self.detctl_dock, QtCore.Qt.Orientation.Vertical)

         elif num_columns == 3:
            # 3-column layout: controls | primary images | secondary images
            # Column 1: Multi-Axis / Strip Chart
            if getattr(self, "multi_dock", None) is not None:
               self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self.multi_dock)
            if getattr(self, "demo_dock", None) is not None and getattr(self, "multi_dock", None) is not None:
               self.splitDockWidget(self.multi_dock, self.demo_dock, QtCore.Qt.Orientation.Vertical)

            # Column 2: Camera / Detector Images
            if getattr(self, "cam_dock", None) is not None:
               self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.cam_dock)
            if getattr(self, "detimg_dock", None) is not None and getattr(self, "cam_dock", None) is not None:
               self.splitDockWidget(self.cam_dock, self.detimg_dock, QtCore.Qt.Orientation.Vertical)

            # Column 3: Multi View / Controls / Plot
            if getattr(self, "multiview_dock", None) is not None and getattr(self, "cam_dock", None) is not None:
               self.splitDockWidget(self.cam_dock, self.multiview_dock, QtCore.Qt.Orientation.Horizontal)
            if getattr(self, "camctl_dock", None) is not None and getattr(self, "multiview_dock", None) is not None:
               self.splitDockWidget(self.multiview_dock, self.camctl_dock, QtCore.Qt.Orientation.Vertical)
            if getattr(self, "plot_dock", None) is not None and getattr(self, "camctl_dock", None) is not None:
               self.splitDockWidget(self.camctl_dock, self.plot_dock, QtCore.Qt.Orientation.Vertical)
            if getattr(self, "detctl_dock", None) is not None and getattr(self, "plot_dock", None) is not None:
               self.splitDockWidget(self.plot_dock, self.detctl_dock, QtCore.Qt.Orientation.Vertical)
            if getattr(self, "multiviewctl_dock", None) is not None and getattr(self, "detctl_dock", None) is not None:
               self.splitDockWidget(self.detctl_dock, self.multiviewctl_dock, QtCore.Qt.Orientation.Vertical)

         else:  # num_columns == 4
            # 4-column layout: primary controls | secondary controls | primary images | secondary images
            # Column 1: Multi-Axis / Strip Chart
            if getattr(self, "multi_dock", None) is not None:
               self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self.multi_dock)
            if getattr(self, "demo_dock", None) is not None and getattr(self, "multi_dock", None) is not None:
               self.splitDockWidget(self.multi_dock, self.demo_dock, QtCore.Qt.Orientation.Vertical)

            # Column 2: Multi View Control / Camera Control / Detector Control
            if getattr(self, "multiviewctl_dock", None) is not None and getattr(self, "multi_dock", None) is not None:
               self.splitDockWidget(self.multi_dock, self.multiviewctl_dock, QtCore.Qt.Orientation.Horizontal)
            if getattr(self, "camctl_dock", None) is not None and getattr(self, "multiviewctl_dock", None) is not None:
               self.splitDockWidget(self.multiviewctl_dock, self.camctl_dock, QtCore.Qt.Orientation.Vertical)
            if getattr(self, "detctl_dock", None) is not None and getattr(self, "camctl_dock", None) is not None:
               self.splitDockWidget(self.camctl_dock, self.detctl_dock, QtCore.Qt.Orientation.Vertical)

            # Column 3: Camera / Detector Images
            if getattr(self, "cam_dock", None) is not None and getattr(self, "multiviewctl_dock", None) is not None:
               self.splitDockWidget(self.multiviewctl_dock, self.cam_dock, QtCore.Qt.Orientation.Horizontal)
            if getattr(self, "detimg_dock", None) is not None and getattr(self, "cam_dock", None) is not None:
               self.splitDockWidget(self.cam_dock, self.detimg_dock, QtCore.Qt.Orientation.Vertical)

            # Column 4: Multi View / Plot
            if getattr(self, "multiview_dock", None) is not None and getattr(self, "cam_dock", None) is not None:
               self.splitDockWidget(self.cam_dock, self.multiview_dock, QtCore.Qt.Orientation.Horizontal)
            if getattr(self, "plot_dock", None) is not None and getattr(self, "multiview_dock", None) is not None:
               self.splitDockWidget(self.multiview_dock, self.plot_dock, QtCore.Qt.Orientation.Vertical)

      except Exception:
         pass

   def _auto_arrange_visible_panels(self) -> None:
      """Arrange the currently visible docks into a sane layout.

      Heuristics:
      - Plot prefers a full-width horizontal dock at the top.
      - Control panels are stacked so they stay compact.
      - Image/preview panels go to the right.
      - Supports 2-4 column layouts based on visible panel count.
      """
      try:
         dock_order = [
            ("plot", getattr(self, "plot_dock", None)),
            ("camera", getattr(self, "cam_dock", None)),
            ("detimg", getattr(self, "detimg_dock", None)),
            ("multiview", getattr(self, "multiview_dock", None)),
            ("multiaxis", getattr(self, "multi_dock", None)),
            ("demo", getattr(self, "demo_dock", None)),
            ("multiviewctl", getattr(self, "multiviewctl_dock", None)),
            ("camctl", getattr(self, "camctl_dock", None)),
            ("detctl", getattr(self, "detctl_dock", None)),
            ("stage_control", getattr(self, "stage_control_dock", None)),
            ("z_position", getattr(self, "z_position_dock", None)),
            ("excitation_control", getattr(self, "excitation_control_dock", None)),
            ("stage_calibration", getattr(self, "stage_calibration_dock", None)),
         ]
         visible_keys: set[str] = set()
         visible_docks: dict[str, QtWidgets.QDockWidget] = {}
         for key, dock in dock_order:
            if dock is None:
               continue
            try:
               if bool(dock.isVisible()):
                  visible_keys.add(key)
                  visible_docks[key] = dock
            except Exception:
               pass

         if not visible_docks:
            return

         # Start from a known clean base (everything docked) then re-hide the ones
         # that were not visible. This avoids accumulating weird split trees.
         self._apply_full_layout()
         for key, dock in dock_order:
            if dock is None:
               continue
            try:
               dock.setVisible(key in visible_keys)
            except Exception:
               pass
            # Ensure visible docks are docked (not floating)
            if key in visible_keys:
               try:
                  dock.setFloating(False)
               except Exception:
                  pass

         # Determine number of columns based on visible panel count
         num_visible = len(visible_docks)
         if num_visible <= 4:
            num_columns = 2
         elif num_visible <= 7:
            num_columns = 3
         else:
            num_columns = 4

         # Prefer Plot full-width at the top.
         plot = visible_docks.get("plot")
         if plot is not None:
            try:
               self.addDockWidget(QtCore.Qt.DockWidgetArea.TopDockWidgetArea, plot)
            except Exception:
               pass

         # Define column assignments based on column count
         if num_columns == 2:
            # Traditional 2-column layout
            # Right side: image/preview docks stacked.
            right_stack = [
               visible_docks.get("camera"),
               visible_docks.get("detimg"),
               visible_docks.get("multiview"),
            ]
            right_stack = [d for d in right_stack if d is not None]
            if right_stack:
               try:
                  self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, right_stack[0])
               except Exception:
                  pass
               for d in right_stack[1:]:
                  try:
                     self.splitDockWidget(right_stack[0], d, QtCore.Qt.Orientation.Vertical)
                     right_stack[0] = d
                  except Exception:
                     pass

            # Left side: stack controls & configuration docks to stay compact.
            left_stack = [
               visible_docks.get("multiaxis"),
               visible_docks.get("demo"),
               visible_docks.get("multiviewctl"),
               visible_docks.get("camctl"),
               visible_docks.get("detctl"),
            ]
            left_stack = [d for d in left_stack if d is not None]
            if left_stack:
               try:
                  self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, left_stack[0])
               except Exception:
                  pass
               for d in left_stack[1:]:
                  try:
                     self.splitDockWidget(left_stack[0], d, QtCore.Qt.Orientation.Vertical)
                     left_stack[0] = d
                  except Exception:
                     pass

            # Size heuristics for 2-column layout
            try:
               if plot is not None:
                  self.resizeDocks([plot], [260], QtCore.Qt.Orientation.Vertical)
            except Exception:
               pass

            try:
               left_anchor = None
               for k in ("multiaxis", "demo", "multiviewctl", "camctl", "detctl"):
                  if k in visible_docks:
                     left_anchor = visible_docks[k]
                     break

               right_anchor = None
               for k in ("detimg", "camera", "multiview"):
                  if k in visible_docks:
                     right_anchor = visible_docks[k]
                     break

               if left_anchor is not None and right_anchor is not None:
                  self.resizeDocks([left_anchor, right_anchor], [320, 1000], QtCore.Qt.Orientation.Horizontal)
            except Exception:
               pass

         elif num_columns == 3:
            # 3-column layout: controls | primary images | secondary images
            col1_stack = [
               visible_docks.get("multiaxis"),
               visible_docks.get("demo"),
            ]
            col1_stack = [d for d in col1_stack if d is not None]
            
            col2_stack = [
               visible_docks.get("camera"),
               visible_docks.get("detimg"),
            ]
            col2_stack = [d for d in col2_stack if d is not None]
            
            col3_stack = [
               visible_docks.get("multiview"),
               visible_docks.get("multiviewctl"),
               visible_docks.get("camctl"),
               visible_docks.get("detctl"),
            ]
            col3_stack = [d for d in col3_stack if d is not None]

            # Create column 1 (left)
            if col1_stack:
               try:
                  self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, col1_stack[0])
               except Exception:
                  pass
               for d in col1_stack[1:]:
                  try:
                     self.splitDockWidget(col1_stack[0], d, QtCore.Qt.Orientation.Vertical)
                     col1_stack[0] = d
                  except Exception:
                     pass

            # Create column 2 (center)
            if col2_stack:
               try:
                  self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, col2_stack[0])
               except Exception:
                  pass
               for d in col2_stack[1:]:
                  try:
                     self.splitDockWidget(col2_stack[0], d, QtCore.Qt.Orientation.Vertical)
                     col2_stack[0] = d
                  except Exception:
                     pass

            # Create column 3 (right) by splitting from column 2
            if col3_stack and col2_stack:
               try:
                  self.splitDockWidget(col2_stack[0], col3_stack[0], QtCore.Qt.Orientation.Horizontal)
               except Exception:
                  pass
               for d in col3_stack[1:]:
                  try:
                     self.splitDockWidget(col3_stack[0], d, QtCore.Qt.Orientation.Vertical)
                     col3_stack[0] = d
                  except Exception:
                     pass

            # Size heuristics for 3-column layout
            try:
               if plot is not None:
                  self.resizeDocks([plot], [260], QtCore.Qt.Orientation.Vertical)
            except Exception:
               pass

            try:
               anchors = []
               for k in ("multiaxis", "demo"):
                  if k in visible_docks:
                     anchors.append(visible_docks[k])
                     break
               for k in ("camera", "detimg"):
                  if k in visible_docks:
                     anchors.append(visible_docks[k])
                     break
               for k in ("multiview", "multiviewctl"):
                  if k in visible_docks:
                     anchors.append(visible_docks[k])
                     break
               
               if len(anchors) == 3:
                  self.resizeDocks(anchors, [280, 400, 400], QtCore.Qt.Orientation.Horizontal)
            except Exception:
               pass

         else:  # num_columns == 4
            # 4-column layout: primary controls | secondary controls | primary images | secondary images
            col1_stack = [
               visible_docks.get("multiaxis"),
               visible_docks.get("demo"),
            ]
            col1_stack = [d for d in col1_stack if d is not None]
            
            col2_stack = [
               visible_docks.get("multiviewctl"),
               visible_docks.get("camctl"),
               visible_docks.get("detctl"),
            ]
            col2_stack = [d for d in col2_stack if d is not None]
            
            col3_stack = [
               visible_docks.get("camera"),
               visible_docks.get("detimg"),
            ]
            col3_stack = [d for d in col3_stack if d is not None]
            
            col4_stack = [
               visible_docks.get("multiview"),
            ]
            col4_stack = [d for d in col4_stack if d is not None]

            # Create column 1 (leftmost)
            if col1_stack:
               try:
                  self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, col1_stack[0])
               except Exception:
                  pass
               for d in col1_stack[1:]:
                  try:
                     self.splitDockWidget(col1_stack[0], d, QtCore.Qt.Orientation.Vertical)
                     col1_stack[0] = d
                  except Exception:
                     pass

            # Create column 2
            if col2_stack and col1_stack:
               try:
                  self.splitDockWidget(col1_stack[0], col2_stack[0], QtCore.Qt.Orientation.Horizontal)
               except Exception:
                  pass
               for d in col2_stack[1:]:
                  try:
                     self.splitDockWidget(col2_stack[0], d, QtCore.Qt.Orientation.Vertical)
                     col2_stack[0] = d
                  except Exception:
                     pass

            # Create column 3
            if col3_stack and col2_stack:
               try:
                  self.splitDockWidget(col2_stack[0], col3_stack[0], QtCore.Qt.Orientation.Horizontal)
               except Exception:
                  pass
               for d in col3_stack[1:]:
                  try:
                     self.splitDockWidget(col3_stack[0], d, QtCore.Qt.Orientation.Vertical)
                     col3_stack[0] = d
                  except Exception:
                     pass

            # Create column 4 (rightmost)
            if col4_stack and col3_stack:
               try:
                  self.splitDockWidget(col3_stack[0], col4_stack[0], QtCore.Qt.Orientation.Horizontal)
               except Exception:
                  pass
               for d in col4_stack[1:]:
                  try:
                     self.splitDockWidget(col4_stack[0], d, QtCore.Qt.Orientation.Vertical)
                     col4_stack[0] = d
                  except Exception:
                     pass

            # Size heuristics for 4-column layout
            try:
               if plot is not None:
                  self.resizeDocks([plot], [260], QtCore.Qt.Orientation.Vertical)
            except Exception:
               pass

            try:
               anchors = []
               for k in ("multiaxis", "demo"):
                  if k in visible_docks:
                     anchors.append(visible_docks[k])
                     break
               for k in ("multiviewctl", "camctl"):
                  if k in visible_docks:
                     anchors.append(visible_docks[k])
                     break
               for k in ("camera", "detimg"):
                  if k in visible_docks:
                     anchors.append(visible_docks[k])
                     break
               for k in ("multiview",):
                  if k in visible_docks:
                     anchors.append(visible_docks[k])
                     break
               
               if len(anchors) == 4:
                  self.resizeDocks(anchors, [250, 250, 350, 350], QtCore.Qt.Orientation.Horizontal)
            except Exception:
               pass

         # Vertical sizing for control panels (common to all layouts)
         try:
            left_vertical_docks = []
            left_vertical_sizes = []
            for key, size in (
               ("multiaxis", 220),
               ("demo", 200),
               ("multiviewctl", 200),
               ("camctl", 180),
               ("detctl", 180),
            ):
               d = visible_docks.get(key)
               if d is not None:
                  left_vertical_docks.append(d)
                  left_vertical_sizes.append(size)
            if left_vertical_docks:
               self.resizeDocks(left_vertical_docks, left_vertical_sizes, QtCore.Qt.Orientation.Vertical)
         except Exception:
            pass

         self._sync_view_menu_checks()
      except Exception:
         pass

   def _capture_original_layout(self) -> None:
      """Capture the shipped original layout state for in-session resets."""
      try:
         self._original_layout_geometry = self.saveGeometry()
      except Exception:
         self._original_layout_geometry = None
      try:
         self._original_layout_state = self.saveState()
      except Exception:
         self._original_layout_state = None

   def _save_layout_to_file(self) -> None:
      """Save current layout to a user-selected JSON file."""
      try:
         default_dir = str(Path.cwd())
      except Exception:
         default_dir = ""

      path, _ = QtWidgets.QFileDialog.getSaveFileName(
         self,
         "Save Layout",
         default_dir,
         "Layout JSON (*.json)",
      )
      if not path:
         return

      try:
         geom = self.saveGeometry()
         state = self.saveState()

         # QByteArray -> bytes -> base64 for JSON serialization
         geom_b64 = base64.b64encode(bytes(geom)).decode("ascii")
         state_b64 = base64.b64encode(bytes(state)).decode("ascii")

         payload = {
            "format": "microscope_controller.layout.v1",
            "saved_at": time.time(),
            "geometry_b64": geom_b64,
            "window_state_b64": state_b64,
         }

         p = Path(path)
         p.parent.mkdir(parents=True, exist_ok=True)
         with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

         QtWidgets.QMessageBox.information(self, "Layout", f"Layout saved to:\n{p}")
      except Exception as exc:
         QtWidgets.QMessageBox.warning(self, "Layout", f"Could not save layout.\n\nError: {exc}")

   def _about_hardware_version(self, device) -> str:
      name = getattr(device, "name", None) or getattr(device, "port", None)
      device_type = type(device).__name__
      label = str(name or device_type)
      if label != device_type:
         label = f"{label} ({device_type})"

      if self._is_simulated_hardware(device):
         return f"{label}: firmware simulated"

      version = self._reported_hardware_version(device)
      if version is not None:
         if isinstance(version, dict):
            version = version.get("firmware") or json.dumps(
               version, sort_keys=True, default=str
            )
         version_label = (
            "firmware"
            if (
               getattr(device, "firmware_version", None) is not None
               or getattr(device, "firmware", None) is not None
            )
            else "version"
         )
         return f"{label}: {version_label} {version}"
      return f"{label}: firmware not reported"

   def _about_hardware_summary(self) -> str:
      lines = []
      for _role, group_name, devices in self._configured_hardware_groups():
         if not isinstance(devices, (list, tuple)):
            devices = [devices]
         configured = [device for device in devices if device is not None]
         descriptions = (
            [self._about_hardware_version(device) for device in configured]
            if configured
            else ["not configured"]
         )
         lines.append(f"{group_name}: {'; '.join(descriptions)}")
      return "\n".join(lines)

   def _show_about(self):
      QtWidgets.QMessageBox.information(
         self,
         "About",
         f"{APP_NAME} {APP_VERSION}\n"
         "PyQt6 + pyqtgraph, multi-axis + detector visualization.\n\n"
         f"Hardware versions:\n{self._about_hardware_summary()}",
      )

   def _add_new_docks_to_view_menu(self):
      """Add the new control docks to the View menu after they are created."""
      try:
         menubar = self.menuBar()
         view_menu = None
         
         # Find the View menu
         for action in menubar.actions():
            if action.text() == "&View":
               view_menu = action.menu()
               break
         
         if view_menu is None:
            logger.warning("View menu not found")
            return
         
         # Add separator and new dock items
         view_menu.addSeparator()
         
         # XY and Z position docks
         if hasattr(self, 'stage_control_dock') and self.stage_control_dock is not None:
            try:
               stage_control_act = QAction("XY Position", self, checkable=True)
               stage_control_act.setChecked(False)
               stage_control_act.triggered.connect(lambda checked: self._toggle_stage_control_dock(checked))
               view_menu.addAction(stage_control_act)
               if not hasattr(self, '_view_dock_actions'):
                  self._view_dock_actions = {}
               self._view_dock_actions["stage_control"] = stage_control_act
               logger.info("Added XY Position to View menu")
            except Exception as e:
               logger.error("Failed to add XY Position to View menu: %s", e)
         else:
            logger.warning("XY Position dock not available for View menu")

         if hasattr(self, 'z_position_dock') and self.z_position_dock is not None:
            try:
               z_position_act = QAction("Z Position", self, checkable=True)
               z_position_act.setChecked(False)
               z_position_act.triggered.connect(
                  lambda checked: self._toggle_z_position_dock(checked)
               )
               view_menu.addAction(z_position_act)
               if not hasattr(self, '_view_dock_actions'):
                  self._view_dock_actions = {}
               self._view_dock_actions["z_position"] = z_position_act
            except Exception as e:
               logger.error("Failed to add Z Position to View menu: %s", e)
         
         # Excitation Control
         if hasattr(self, 'excitation_control_dock') and self.excitation_control_dock is not None:
            try:
               excitation_control_act = QAction("Excitation Control", self, checkable=True)
               excitation_control_act.setChecked(False)
               excitation_control_act.triggered.connect(lambda checked: self._toggle_excitation_control_dock(checked))
               view_menu.addAction(excitation_control_act)
               if not hasattr(self, '_view_dock_actions'):
                  self._view_dock_actions = {}
               self._view_dock_actions["excitation_control"] = excitation_control_act
               logger.info("Added Excitation Control to View menu")
            except Exception as e:
               logger.error("Failed to add Excitation Control to View menu: %s", e)
         
         # Plugins
         if hasattr(self, 'plugin_dock') and self.plugin_dock is not None:
            try:
               plugin_act = QAction("Plugins", self, checkable=True)
               plugin_act.triggered.connect(lambda checked: self.plugin_dock.setVisible(bool(checked)))
               view_menu.addAction(plugin_act)
               if not hasattr(self, '_view_dock_actions'):
                  self._view_dock_actions = {}
               self._view_dock_actions["plugin"] = plugin_act
               logger.info("Added Plugins to View menu")
            except Exception as e:
               logger.error("Failed to add Plugins to View menu: %s", e)
         else:
            logger.warning("Excitation Control dock not available for View menu")
         
         # Stage Calibration
         if hasattr(self, 'stage_calibration_dock') and self.stage_calibration_dock is not None:
            try:
               stage_calibration_act = QAction("Stage Calibration", self, checkable=True)
               stage_calibration_act.setChecked(False)
               stage_calibration_act.triggered.connect(lambda checked: self._toggle_stage_calibration_dock(checked))
               view_menu.addAction(stage_calibration_act)
               if not hasattr(self, '_view_dock_actions'):
                  self._view_dock_actions = {}
               self._view_dock_actions["stage_calibration"] = stage_calibration_act
               logger.info("Added Stage Calibration to View menu")
            except Exception as e:
               logger.error("Failed to add Stage Calibration to View menu: %s", e)
         else:
            logger.warning("Stage Calibration dock not available for View menu")
         
         view_menu.addSeparator()
         
      except Exception as e:
         logger.exception("Error adding new docks to View menu: %s", e)

   def _toggle_stage_control_dock(self, checked: bool):
      """Toggle Stage Control dock visibility and ensure devices are ready."""
      if checked:
         # Ensure devices are built before showing
         if not self.devices_built or self.devices_released:
            logger.info("Building devices for stage control panel")
            if not self._build_devices_now():
               QtWidgets.QMessageBox.critical(
                  self, "Device Error", "Could not build devices. Review the application log."
               )
               return False
         
         # Update the tab with devices
         if hasattr(self, 'stage_control_tab') and self.stage_control_tab:
            logger.info(f"Setting stage on stage_control_tab: {self.stage}")
            logger.info(f"Stage type: {type(self.stage)}")
            logger.info(f"Stage has move_to: {hasattr(self.stage, 'move_to')}")
            self.stage_control_tab.set_stage(self.stage)
            self.stage_control_tab.set_focus(self.focus)
            self.stage_control_tab.set_config_path(self._config_path)
         
         self.stage_control_dock.setVisible(True)
         self.stage_control_dock.raise_()
      else:
         self.stage_control_dock.setVisible(False)
      return True

   def _toggle_z_position_dock(self, checked: bool):
      """Toggle Z Position dock visibility and ensure devices are ready."""
      if checked:
         if not self.devices_built or self.devices_released:
            logger.info("Building devices for Z Position panel")
            if not self._build_devices_now():
               QtWidgets.QMessageBox.critical(
                  self, "Device Error", "Could not build devices. Review the application log."
               )
               return False

         if self.stage_control_tab is not None:
            self.stage_control_tab.set_stage(self.stage)
            self.stage_control_tab.set_focus(self.focus)
            self.stage_control_tab.set_config_path(self._config_path)

         self.z_position_dock.setVisible(True)
         self.z_position_dock.raise_()
      else:
         self.z_position_dock.setVisible(False)
      return True

   def _cleanup_stage_control(self, event):
      """Clean up stage control resources when dock is closed."""
      try:
         if hasattr(self, 'stage_control_tab') and self.stage_control_tab:
            self.stage_control_tab.cleanup()
         event.accept()
      except Exception:
         event.accept()
   
   def _cleanup_plugin_dock(self, event):
      """Clean up plugin dock when closed."""
      try:
         # Update View menu checkbox
         if hasattr(self, '_view_dock_actions') and 'plugin' in self._view_dock_actions:
            self._view_dock_actions['plugin'].setChecked(False)
         event.accept()
      except Exception:
         event.accept()

   def _toggle_excitation_control_dock(self, checked: bool):
      """Toggle Excitation Control dock visibility and ensure devices are ready."""
      if checked:
         # Ensure devices are built before showing
         if not self.devices_built or self.devices_released:
            logger.info("Building devices for excitation control panel")
            if not self._build_devices_now():
               QtWidgets.QMessageBox.critical(
                  self, "Device Error", "Could not build devices. Review the application log."
               )
               return False
         
         if self.excitation is None:
            logger.warning("No excitation devices available for excitation control panel")
            QtWidgets.QMessageBox.warning(self, "No Excitation Devices", "No excitation device available.")
         
         # Update the tab with devices
         if hasattr(self, 'excitation_control_tab') and self.excitation_control_tab:
            self.excitation_control_tab.set_excitation_devices(self.excitation)
         
         self.excitation_control_dock.setVisible(True)
         self.excitation_control_dock.raise_()
      else:
         self.excitation_control_dock.setVisible(False)
      return True
   
   def _toggle_plugin_dock(self, checked: bool):
      """Toggle Plugin dock visibility."""
      if self.plugin_dock is not None:
         self.plugin_dock.setVisible(checked)
         if checked:
            # Refresh plugins when showing
            if self.plugin_tab is not None:
               self.plugin_tab._refresh_plugins()
      
      # Update view menu action
      if hasattr(self, '_view_dock_actions') and 'plugin' in self._view_dock_actions:
         self._view_dock_actions['plugin'].setChecked(checked)
      
      return True

   def _toggle_stage_calibration_dock(self, checked: bool):
      """Toggle Stage Calibration dock visibility and ensure devices are ready."""
      if checked:
         # Ensure devices are built before showing
         if not self.devices_built or self.devices_released:
            logger.info("Building devices for stage calibration panel")
            if not self._build_devices_now():
               QtWidgets.QMessageBox.critical(
                  self, "Device Error", "Could not build devices. Review the application log."
               )
               return False
         
         if self.stage is None:
            logger.warning("No stage available for stage calibration panel")
            QtWidgets.QMessageBox.warning(self, "No Stage", "No stage device available.")
            return False
         
         # Update the tab with devices
         if hasattr(self, 'stage_calibration_tab') and self.stage_calibration_tab:
            self.stage_calibration_tab.set_stage(self.stage)
            # Set config path directly as attribute
            self.stage_calibration_tab.config_path = self._config_path
         
         self.stage_calibration_dock.setVisible(True)
         self.stage_calibration_dock.raise_()
      else:
         self.stage_calibration_dock.setVisible(False)
      return True

   def _open_move_motors_dialog(self):
      """Toggle Stage Control dock visibility."""
      if hasattr(self, 'stage_control_dock') and self.stage_control_dock is not None:
         # Toggle the dock visibility
         current_visible = self.stage_control_dock.isVisible()
         self._toggle_stage_control_dock(not current_visible)
         if self.z_position_dock is not None:
            self._toggle_z_position_dock(not current_visible)
         # Update menu item state
         if hasattr(self, '_view_dock_actions') and 'stage_control' in self._view_dock_actions:
            act = self._view_dock_actions['stage_control']
            act.blockSignals(True)
            act.setChecked(not current_visible)
            act.blockSignals(False)
         if hasattr(self, '_view_dock_actions') and 'z_position' in self._view_dock_actions:
            act = self._view_dock_actions['z_position']
            act.blockSignals(True)
            act.setChecked(not current_visible)
            act.blockSignals(False)

   def _open_excitation_control_dialog(self):
      """Toggle Excitation Control dock visibility."""
      if hasattr(self, 'excitation_control_dock') and self.excitation_control_dock is not None:
         # Toggle the dock visibility
         current_visible = self.excitation_control_dock.isVisible()
         self._toggle_excitation_control_dock(not current_visible)
         # Update menu item state
         if hasattr(self, '_view_dock_actions') and 'excitation_control' in self._view_dock_actions:
            act = self._view_dock_actions['excitation_control']
            act.blockSignals(True)
            act.setChecked(not current_visible)
            act.blockSignals(False)

   def _on_calibration_saved(self, x_scale: float, y_scale: float):
      """Called when the calibration wizard has written new scale values."""
      try:
         logger.info("Stage calibration saved: x_scale=%s y_scale=%s", x_scale, y_scale)
      except Exception:
         pass
      try:
         self.statusBar().showMessage(
            f"Stage calibrated: X={x_scale:.4f} steps/mm  Y={y_scale:.4f} steps/mm  "
            "(takes effect on next run)",
            10_000,
         )
      except Exception:
         pass

   # ----------------- classic experiment -----------------

   def _build_experiment(self, cfg: dict) -> ExperimentDefinition:
      positions = [
            Position(x=0.0, y=0.0, z=100.0, label="center"),
            Position(x=1000.0, y=0.0, z=100.0, label="right"),
      ]
      channels = [
            ChannelConfig("BF", 0, 10.0, 20.0),
            ChannelConfig("GFP", 1, 30.0, 50.0),
      ]
      timelapse = TimeLapseConfig(
            n_timepoints=cfg["n_timepoints"],
            interval_s=cfg["interval_s"],
      )
      zstack = ZStackConfig(
            start_z=cfg["z_start"],
            end_z=cfg["z_end"],
            step_z=cfg["z_step"],
      )
      return ExperimentDefinition(
            name="gui_experiment",
            positions=positions,
            channels=channels,
            timelapse=timelapse,
            zstack=zstack,
            metadata={"output_dir": cfg["output_dir"]},
      )

   def _ensure_acquisition_savers(self, start_kind: str, *args) -> bool:
      if not _SAVING_ENABLED or (
         StreamSaver is not None and ImageH5Saver is not None
      ):
         return True
      if self._saver_load_error is not None:
         QtWidgets.QMessageBox.critical(
            self,
            "Acquisition Saving Unavailable",
            f"The acquisition was not started because saving support could not load.\n\n"
            f"{self._saver_load_error}",
         )
         return False

      if self._pending_saver_start is None:
         self._pending_saver_start = (start_kind, args)
      if not self._saver_classes_loading:
         self._saver_classes_loading = True
         self._saver_load_thread = threading.Thread(
            target=self._load_acquisition_savers,
            name="acquisition-saver-loader",
            daemon=True,
         )
         self._saver_load_thread.start()
      self.statusBar().showMessage(
         "Preparing acquisition saving support; the run will start when ready.",
         0,
      )
      return False

   def _load_acquisition_savers(self) -> None:
      try:
         _load_saver_classes()
      except Exception as exc:
         self.acquisition_savers_loaded.emit(exc)
      else:
         self.acquisition_savers_loaded.emit(None)

   @QtCore.pyqtSlot(object)
   def _on_acquisition_savers_loaded(self, error: object) -> None:
      self._saver_classes_loading = False
      self._saver_load_thread = None
      pending = self._pending_saver_start
      self._pending_saver_start = None

      if error is not None:
         self._saver_load_error = error if isinstance(error, Exception) else RuntimeError(str(error))
         if isinstance(error, Exception):
            logger.error(
               "Could not load acquisition saving support",
               exc_info=(type(error), error, error.__traceback__),
            )
         if pending is not None and pending[0] == "multiaxis":
            args = pending[1]
            resume_checkpoint = args[2] if len(args) > 2 else None
            if resume_checkpoint is not None:
               try:
                  resume_checkpoint.mark_interrupted()
                  self.run_checkpoint_state_changed.emit(
                     {
                        "status": "interrupted",
                        "path": str(resume_checkpoint.path),
                        "completed_points": resume_checkpoint.completed_points,
                        "phase": resume_checkpoint.phase,
                     }
                  )
               except Exception:
                  logger.exception("Could not mark the failed resume as interrupted")
               self._multi_run_checkpoint = None
            elif self._multi_sequence_active:
               self._multi_sequence_remaining.clear()
               self._multi_sequence_active = False
               self._multi_sequence_output_dir = None
               self._multi_sequence_base_path = None
               self._multi_sequence_measurement_id = None
               self._close_multiaxis_sequence_saver()
         self.statusBar().showMessage(
            f"Acquisition saving support could not load: {self._saver_load_error}",
            10000,
         )
         QtWidgets.QMessageBox.critical(
            self,
            "Acquisition Saving Unavailable",
            f"The acquisition was not started because saving support could not load.\n\n"
            f"{self._saver_load_error}",
         )
         return

      self._saver_load_error = None
      if pending is None:
         self.statusBar().showMessage("Acquisition saving support is ready.", 5000)
         return

      self.statusBar().showMessage("Saving support is ready; starting the run.", 5000)
      start_kind, args = pending
      if start_kind == "strip_chart":
         QtCore.QTimer.singleShot(0, lambda: self._start_experiment(*args))
      elif start_kind == "multiaxis":
         QtCore.QTimer.singleShot(0, lambda: self._start_multiaxis_scan(*args))
      elif start_kind == "multiaxis_ui":
         QtCore.QTimer.singleShot(0, self._start_multiaxis)

   def _start_experiment(self, cfg: dict):
      if self._sample_rate_setting_active:
            self.statusBar().showMessage(
               "Wait for the ComPort sample-rate change to finish.", 5000
            )
            return
      if self._emergency_stop_latched:
            self.statusBar().showMessage("Reset the Emergency Stop before starting a run.", 5000)
            return
      if self.orch_thread is not None:
            return
      if _SAVING_ENABLED and not self._ensure_acquisition_savers("strip_chart", cfg):
         return

      # Refuse to start if a running multi-axis scan is already using any of
      # the detectors the strip chart would poll.
      conflict = self._hardware_conflict(self._strip_chart_hardware(), self._multi_reserved)
      if conflict:
         QtWidgets.QMessageBox.warning(
            self,
            "Strip Chart",
            "Cannot start the Strip Chart while the Multi‑Axis scan is using "
            f"the same hardware ({conflict}).\n\n"
            "Stop the Multi‑Axis run, or de-select those detectors from the "
            "Multi‑Axis scan, then try again.",
         )
         return

      try:
         logger.info("Starting strip-chart experiment (config=%s)", cfg)
      except Exception:
         pass

      # Reuse existing devices if they are already built and still connected.
      if not self.devices_built or self.devices_released:
         if not self._build_devices_now():
            QtWidgets.QMessageBox.warning(
               self,
               "Strip Chart",
               "Could not build the configured devices. Review the application log "
               "and hardware configuration before retrying.",
            )
            return
      cam, stage, focus, light, fw, det, excitation = (
         self.cam,
         self.stage,
         self.focus,
         self.light,
         self.fw,
         self.det,
         self.excitation,
      )
      # populate available detectors in multi-axis tab
      try:
         det_ids = self._detector_ids_for_devices(det)
         self.multi_tab.set_available_detectors(det_ids)
      except Exception:
         pass
      # IMPORTANT: detector scaling comes from the device config JSON.
      # Do not override it from the demo/experiment UI.

      # Notify plugins that experiment is starting
      if PLUGINS_AVAILABLE and self._plugin_manager:
         try:
            # Get stage range from stage control tab if available
            stage_range = {}
            try:
               if hasattr(self, 'stage_control_tab') and self.stage_control_tab:
                  stage_config = getattr(self.stage_control_tab, 'stage_config', {})
                  # Get logical coordinate range (before scaling/offset)
                  # This is what the configuration file specifies
                  stage_range = {
                     'stage_x_min': stage_config.get('x_min'),
                     'stage_x_max': stage_config.get('x_max'),
                     'stage_y_min': stage_config.get('y_min'),
                     'stage_y_max': stage_config.get('y_max'),
                  }
                  logger.info(f"Stage logical range: X[{stage_range['stage_x_min']}, {stage_range['stage_x_max']}], Y[{stage_range['stage_y_min']}, {stage_range['stage_y_max']}]")
                  logger.info(f"Stage scaling: x_scale={stage_config.get('x_scale')}, x_offset={stage_config.get('x_offset')}, y_scale={stage_config.get('y_scale')}, y_offset={stage_config.get('y_offset')}")
            except Exception as e:
               logger.warning(f"Failed to get stage range: {e}")
            
            for plugin_name, plugin in self._plugin_manager.get_all_plugins().items():
               if plugin.enabled:
                  # Update plugin config with stage range
                  if stage_range:
                     plugin.config.update(stage_range)
                  plugin.on_experiment_start(cfg)
         except Exception as e:
            logger.warning(f"Failed to notify plugins of experiment start: {e}")

      self.orch = Orchestrator(
            camera=cam,
            stage=stage,
            focus=focus,
            light=light,
            filter_wheel=fw,
            detector=det,
            on_image=self._on_image,
            on_detector_sample=self._on_detector_sample,
         on_axis_event=self._on_axis_event,
      )
      try:
         self.orch.initialize()
      except Exception as exc:
         logger.exception("Could not initialize devices for the Strip Chart")
         self.orch = None
         release_errors = self.device_session.release()
         if release_errors:
            logger.error("Device cleanup after initialization failure was incomplete: %s", release_errors)
         self.devices_built = False
         self.devices_released = not self.device_session.has_devices
         self.statusBar().showMessage(f"Device initialization failed: {exc}", 10000)
         QtWidgets.QMessageBox.warning(
            self,
            "Device Initialization Failed",
            f"Could not initialize all configured devices:\n{exc}\n\n"
            "Check the hardware connections and log, then retry.",
         )
         return

      try:
         logger.info("Orchestrator initialized")
      except Exception:
         pass

      # start stream saver(s) for detector(s) selected in UI (if any); otherwise default to all
      selected = self.multi_tab.get_selected_detectors() if hasattr(self.multi_tab, "get_selected_detectors") else []
      det_list = []
      if selected:
         det_list = selected
      else:
         det_list = self._detector_ids_for_devices(det)

      try:
         out_dir = self._resolve_output_dir(cfg.get("output_dir"))
         # Generate a unique measurement ID for this run
         self._measurement_id = str(uuid.uuid4())
         layout_json = self.live_tab.get_display_layout_json()
         use_multichannel = bool(cfg.get("multichannel", False) and MultiChannelSaver is not None)

         if use_multichannel and _SAVING_ENABLED:
            # One shared file for all detectors
            self._close_mc_saver()
            self._mc_saver = MultiChannelSaver(
               out_dir,
               measurement_id=self._measurement_id,
               layout_json=layout_json,
               software_version=APP_VERSION,
               firmware_versions=self._firmware_versions_for_hardware(),
               experiment_type="strip_chart",
            )
            try:
               self.statusBar().showMessage(
                  f"Saving multi-channel → {self._mc_saver.h5_path.name}", 8000)
            except Exception:
               pass
         else:
            # create savers for chosen ids
            for det_id in det_list:
               if _SAVING_ENABLED:
                  self.stream_savers[det_id] = StreamSaver(
                     out_dir, det_id,
                     measurement_id=self._measurement_id,
                     layout_json=layout_json,
                     software_version=APP_VERSION,
                     firmware_versions=self._firmware_versions_for_hardware(),
                     experiment_type="strip_chart",
                  )
            try:
               if _SAVING_ENABLED:
                  self.statusBar().showMessage(f"Saving detector streams to: {out_dir}", 8000)
               else:
                  self.statusBar().showMessage("Saving disabled (debug mode)", 4000)
            except Exception:
               pass

         try:
            logger.info(
               "Stream saving %s (out_dir=%s detectors=%s multichannel=%s)",
               "enabled" if _SAVING_ENABLED else "disabled",
               out_dir,
               det_list,
               use_multichannel,
            )
         except Exception:
            pass
      except Exception:
         pass

      # Strip chart is a continuous acquisition loop (until Stop).
      # Keep the old ExperimentDefinition builder for compatibility, but do not
      # use it here.
      self._t0 = time.time()
      # Ensure the plot is in strip-chart mode (multi-axis runs repurpose/clear it).
      try:
         self.live_tab.prepare_strip_chart_plot()
      except Exception:
         try:
            self.live_tab.reset_multiaxis()
         except Exception:
            pass
      try:
         self.live_tab.reset_1d_detector()
      except Exception:
         pass
      # Create strip-chart curves before the worker and queued detector
      # samples start arriving. This keeps streamed ComPort channels visible
      # even when the first sample is emitted from a background thread.
      for det_id in det_list:
         try:
            self.live_tab.register_detector(str(det_id))
         except Exception:
            pass

      # Size the display buffer for the actual stream rate, not just the
      # strip-chart polling interval. Streaming meters can emit far faster
      # than the UI polling cadence.
      interval_s = float(cfg.get("interval_s", 0.05))
      window_s = float(cfg.get("window_time_s", 30.0))
      if not math.isfinite(interval_s) or interval_s <= 0:
         interval_s = 0.05
      sample_rates_hz = [1.0 / interval_s]
      detectors = det if isinstance(det, (list, tuple)) else [det]
      for detector in detectors:
         if detector is None or getattr(detector, "sample_received", None) is None:
            continue
         try:
            reader_hz = float(getattr(detector, "reader_hz", 0.0))
            if math.isfinite(reader_hz) and reader_hz > 0:
               sample_rates_hz.append(reader_hz)
         except (TypeError, ValueError):
            continue
      self.live_tab.set_strip_window_seconds(
         window_s, sample_rate_hz=max(sample_rates_hz)
      )

      # Plot is the primary output for strip chart; keep it visible.
      try:
         if hasattr(self, "plot_dock"):
            self.plot_dock.show()
      except Exception:
         pass

      def worker():
            try:
               # Start/own the run flag so Stop works.
               try:
                  self.orch._running = True
               except Exception:
                  pass

               try:
                  interval_s = float(cfg.get("interval_s", 0.05))
               except Exception:
                  interval_s = 0.05
               if interval_s <= 0:
                  interval_s = 0.05

               # Continuous loop: read detector(s) at fixed interval.
               while True:
                  try:
                     if self.orch is None:
                        break
                     if not getattr(self.orch, "_running", True):
                        break
                  except Exception:
                     # If we can't read the flag, keep running.
                     pass

                  t_start = time.time()

                  # Read detectors (if any) and forward via the existing callback.
                  try:
                     dets = getattr(self.orch, "detectors", []) or []
                  except Exception:
                     dets = []

                  if dets:
                     for d in dets:
                        try:
                           # Streaming detectors are forwarded by the
                           # Orchestrator's sample_received connection. Polling
                           # them here duplicates each frame in the strip buffer.
                           if hasattr(d, "sample_received"):
                              continue
                           sample = d.read_value() if hasattr(d, "read_value") else None
                           if sample is None:
                              continue
                           temp = None
                           if isinstance(sample, tuple):
                              val = float(sample[0])
                              try:
                                 temp = float(sample[1])
                              except Exception:
                                 temp = None
                           else:
                              val = float(sample)
                           det_id = getattr(d, "name", getattr(d, "port", "detector"))
                           meta = {
                              "experiment": "strip_chart",
                              "timestamp": time.time(),
                              "output_dir": str(out_dir),
                           }
                           try:
                              mode = str(getattr(d, "mode", "")).strip().lower()
                              meta["measurement_kind"] = "resistance" if mode == "res" else "voltage"
                           except Exception:
                              pass
                           if temp is not None:
                              meta["temperature"] = temp
                           self._on_detector_sample(str(det_id), float(val), meta)
                        except Exception:
                           continue
                  else:
                     # No detectors configured; just idle.
                     pass

                  elapsed = time.time() - t_start
                  remaining = interval_s - elapsed
                  if remaining > 0:
                     time.sleep(remaining)
            finally:
               QtCore.QMetaObject.invokeMethod(
                  self.live_tab,
                  "set_strip_chart_running",
                  QtCore.Qt.ConnectionType.QueuedConnection,
                  QtCore.Q_ARG(bool, False),
               )
               try:
                  self.orch.shutdown(disconnect_devices=False)
               except Exception:
                  pass
               # When the measurement finishes, stop stream saving. The strip
               # chart owns the stream savers whenever it runs, so always close
               # them here. The image saver, however, may belong to a multi-axis
               # scan running concurrently; only close it when no multi-axis run
               # is active.
               self._close_all_stream_savers()
               if self.multi_thread is None:
                  self._close_image_saver()
               self.orch = None
               self.orch_thread = None
               self._set_measurement_state("Finished", kind="Strip Chart")

      self.live_tab.set_strip_chart_running(True)
      self.orch_thread = threading.Thread(target=worker, daemon=True)
      self.orch_thread.start()
      self._strip_reserved = self._strip_chart_hardware()
      self._set_measurement_state("Running", kind="Strip Chart")
      self._refresh_run_button_states()

   def _on_stream_toggled(self, det_id: str, enabled: bool):
      """Create or close stream saver when user toggles streaming from the LiveTab."""
      try:
         try:
            logger.info("Stream toggle (detector=%s enabled=%s)", det_id, enabled)
         except Exception:
            pass
         if enabled:
            if _SAVING_ENABLED and det_id not in self.stream_savers:
               out_dir = self._resolve_output_dir(self.demo_tab.output_dir_edit.text())
               self.stream_savers[det_id] = StreamSaver(
                  out_dir, det_id,
                  measurement_id=self._measurement_id,
                  layout_json=self.live_tab.get_display_layout_json(),
                  software_version=APP_VERSION,
                  firmware_versions=self._firmware_versions_for_hardware(),
                  experiment_type="strip_chart",
               )
         else:
            saver = self.stream_savers.pop(det_id, None)
            if saver:
               # Closing/merging can be slow; never block the UI thread.
               def _close():
                  try:
                     saver.close()
                  except Exception:
                     pass

               threading.Thread(target=_close, daemon=True).start()
      except Exception:
         pass

   def _stop_experiment(self):
      """Stop the demo experiment and wait for shutdown/stream close.

      We avoid blocking the UI thread by polling for worker completion.
      """
      if self.orch is None:
         return

      try:
         logger.info("Stopping strip-chart experiment")
      except Exception:
         pass

      try:
         self.statusBar().showMessage("Stopping experiment… closing files…")
      except Exception:
         pass

      self.live_tab.set_strip_chart_running(False)

      try:
         self.orch.stop()
      except Exception:
         pass

      # Poll for the worker thread to finish. The worker's finally-block
      # shuts down the orchestrator and closes stream savers.
      try:
         timer = QtCore.QTimer(self)
         timer.setInterval(200)

         def _check_done():
            try:
               t = self.orch_thread
               done = (t is None) or (not t.is_alive())
               if not done:
                  return
               timer.stop()
               # Ensure stream savers are closed/cleared even if the worker
               # exited abnormally. Leave a concurrently running multi-axis
               # scan's image saver untouched.
               self._close_all_stream_savers()
               if self.multi_thread is None:
                  self._close_image_saver()
               try:
                  self.statusBar().showMessage("Experiment finished. Stream saved closed.", 5000)
               except Exception:
                  pass
               self._set_measurement_state("Finished", kind="Strip Chart")
               
               # Notify plugins that experiment has ended
               if PLUGINS_AVAILABLE and self._plugin_manager:
                  try:
                     for plugin_name, plugin in self._plugin_manager.get_all_plugins().items():
                        if plugin.enabled:
                           plugin.on_experiment_end({})
                  except Exception as e:
                     logger.warning(f"Failed to notify plugins of experiment end: {e}")
            except Exception:
               try:
                  timer.stop()
               except Exception:
                  pass

         timer.timeout.connect(_check_done)
         timer.start()
      except Exception:
         # Fallback: do nothing; worker thread will still close savers.
         pass

   # ----------------- multi‑axis experiment -----------------

   def _start_multiaxis(self):
      if self._sample_rate_setting_active:
         self.statusBar().showMessage(
            "Wait for the ComPort sample-rate change to finish.", 5000
         )
         return
      if self._emergency_stop_latched:
         self.statusBar().showMessage("Reset the Emergency Stop before starting a run.", 5000)
         return
      if self.multi_thread is not None:
         return
      if _SAVING_ENABLED and not self._ensure_acquisition_savers("multiaxis_ui"):
         return

      main_scan = {
         "demo": {
            "output_dir": self.demo_tab.output_dir_edit.text(),
            "multichannel": self.demo_tab.multichannel_cb.isChecked(),
         },
         "multiaxis": {
            "axes": [
               {"axis_type": cfg.axis_type, "params": deepcopy(cfg.params)}
               for cfg in self.multi_tab.get_axis_configs()
            ],
            "detectors": self.multi_tab.get_selected_detectors(),
         },
      }
      if not main_scan["multiaxis"]["axes"]:
         QtWidgets.QMessageBox.warning(self, "Multi‑Axis", "No axes defined.")
         return

      sequence: list[tuple[str, dict]] = []
      pre_experiment = self.multi_tab.get_sequence_experiment("pre")
      if pre_experiment is not None:
         sequence.append(("Pre experiment", pre_experiment))
      sequence.append(("Main scan", main_scan))
      post_experiment = self.multi_tab.get_sequence_experiment("post")
      if post_experiment is not None:
         sequence.append(("Post experiment", post_experiment))

      self._multi_sequence_remaining = sequence
      self._multi_sequence_active = len(sequence) > 1
      self._multi_sequence_output_dir = None
      self._multi_sequence_base_path = None
      self._multi_sequence_measurement_id = None
      self._multi_sequence_saver = None
      self._image_save_error_reported = False
      if self._multi_sequence_active:
         if _SAVING_ENABLED and MultiChannelSaver is None:
            QtWidgets.QMessageBox.warning(
               self,
               "Multi-Axis",
               "Pre/main/post measurements need the multi-channel HDF5 saver "
               "to write all phases to one file, but it is unavailable.",
            )
            self._multi_sequence_remaining.clear()
            self._multi_sequence_active = False
            return
         main_demo = main_scan.get("demo") or {}
         sequence_output_dir = self._resolve_output_dir(main_demo.get("output_dir"))
         self._multi_sequence_output_dir = sequence_output_dir
         self._multi_sequence_measurement_id = str(uuid.uuid4())
         timestamp = time.strftime("%Y%m%d_%H%M%S")
         base_name = f"{timestamp}__multichannel"
         if self._experiment_filename:
            experiment_name = re.sub(
               r"[^A-Za-z0-9_.-]+",
               "_",
               Path(self._experiment_filename).stem.strip(),
            )
            if experiment_name:
               base_name += f"_{experiment_name}"
         self._multi_sequence_base_path = sequence_output_dir / base_name
      self._start_next_multiaxis_sequence()

   def _start_next_multiaxis_sequence(self):
      if self._emergency_stop_latched:
         return
      if self.multi_thread is not None or not self._multi_sequence_remaining:
         return
      phase, scan_data = self._multi_sequence_remaining.pop(0)
      if not self._start_multiaxis_scan(scan_data, phase):
         self._multi_sequence_remaining.clear()
         self._multi_sequence_active = False
         self._multi_sequence_output_dir = None
         self._multi_sequence_base_path = None
         self._multi_sequence_measurement_id = None
         self._close_multiaxis_sequence_saver()

   def _resume_multiaxis_checkpoint(self, checkpoint_path: str | None = None):
      path = checkpoint_path
      if path is None:
         path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Resume Multi-Axis Run",
            str(self._project_data_dir()),
            "Run checkpoints (*.run.json)",
         )
         if not path:
            return
      try:
         checkpoint = RunCheckpoint.load(path)
      except Exception as exc:
         QtWidgets.QMessageBox.warning(
            self, "Resume Multi-Axis Run", f"Could not read the checkpoint:\n{exc}"
         )
         return
      if checkpoint.status == "completed":
         QtWidgets.QMessageBox.information(
            self, "Resume Multi-Axis Run", "This run is already marked completed."
         )
         return
      if checkpoint.sequence:
         QtWidgets.QMessageBox.warning(
            self,
            "Resume Multi-Axis Run",
            "Recovery of pre/main/post sequences is not supported yet. "
            "This checkpoint was preserved without changing its output files.",
         )
         return
      if self.orch_thread is not None:
         QtWidgets.QMessageBox.warning(
            self,
            "Resume Multi-Axis Run",
            "Stop the Strip Chart before resuming so its output files and hardware "
            "cannot be shared with the resumed scan.",
         )
         return
      if self.stream_savers or self._mc_saver is not None or self._multi_sequence_saver is not None:
         QtWidgets.QMessageBox.warning(
            self,
            "Resume Multi-Axis Run",
            "Close active detector streams before resuming so the scan can write "
            "to separate output files.",
         )
         return
      if self.image_saver is not None:
         try:
            self.image_saver.close()
         except Exception as exc:
            QtWidgets.QMessageBox.warning(
               self,
               "Resume Multi-Axis Run",
               f"Could not safely close the existing camera output file:\n{exc}",
            )
            return
         self.image_saver = None
         self._image_saver_out_dir = None
      if self.multi_thread is not None:
         QtWidgets.QMessageBox.warning(
            self, "Resume Multi-Axis Run", "Stop the active scan before resuming another run."
         )
         return

      underway = checkpoint.in_progress_point
      point_text = (
         f"\n\nThe interrupted point was {underway} and will be repeated."
         if underway is not None
         else "\n\nNo point was in progress; the next point will run."
      )
      answer = QtWidgets.QMessageBox.question(
         self,
         "Confirm Multi-Axis Resume",
         f"Resume the {checkpoint.phase} scan?\n"
         f"{checkpoint.completed_points} fully completed points will be skipped."
         f"{point_text}\n\nNew data will be written to new output files; "
         "existing partial files will not be reopened or truncated.",
         QtWidgets.QMessageBox.StandardButton.Yes
         | QtWidgets.QMessageBox.StandardButton.No,
         QtWidgets.QMessageBox.StandardButton.No,
      )
      if answer != QtWidgets.QMessageBox.StandardButton.Yes:
         return

      self._multi_sequence_remaining.clear()
      self._multi_sequence_active = False
      self._multi_resume_output_id = uuid.uuid4().hex[:8]
      scan_data = deepcopy(checkpoint.scan_data)
      for axis in (scan_data.get("multiaxis") or {}).get("axes", []):
         if axis.get("axis_type") == "Channel":
            channels = axis.get("params", {}).get("channels", [])
            axis["params"]["channels"] = [
               ChannelConfig(**channel) if isinstance(channel, dict) else channel
               for channel in channels
            ]
      if not self._start_multiaxis_scan(
         scan_data,
         checkpoint.phase,
         resume_checkpoint=checkpoint,
      ):
         try:
            checkpoint.mark_interrupted()
            self.run_checkpoint_state_changed.emit(
               {
                  "status": "interrupted",
                  "path": str(checkpoint.path),
                  "completed_points": checkpoint.completed_points,
                  "phase": checkpoint.phase,
               }
            )
         except Exception:
            logger.exception("Could not mark the failed resume as interrupted")
         self._multi_run_checkpoint = None

   def _start_multiaxis_scan(
      self,
      scan_data: dict,
      phase: str,
      resume_checkpoint: RunCheckpoint | None = None,
   ) -> bool:
      if self._emergency_stop_latched:
         return False
      if self.multi_thread is not None:
            return False
      if resume_checkpoint is None:
         self._multi_resume_output_id = None

      try:
         validate_multiaxis_scan_data(scan_data)
      except ConfigurationValidationError as exc:
         QtWidgets.QMessageBox.warning(
            self,
            "Invalid Multi-Axis Configuration",
            str(exc),
         )
         return False
      if _SAVING_ENABLED:
         if not self._ensure_acquisition_savers(
            "multiaxis", scan_data, phase, resume_checkpoint
         ):
            return self._saver_classes_loading

      # Stop stage position timer when multiaxis starts - multiaxis will update position itself
      try:
         logger.info("Stopping stage position timer - multiaxis will handle position updates")
      except Exception:
         pass
      self._stop_stage_position_timer()

      try:
         logger.info(
            "Starting multi-axis run (devices_built=%s devices_released=%s config=%s)",
            getattr(self, "devices_built", None),
            getattr(self, "devices_released", None),
            getattr(self, "_config_path", None),
         )
      except Exception:
         pass

      cfgs: list[AxisConfig] = [
         AxisConfig(item["axis_type"], deepcopy(item["params"]))
         for item in (scan_data.get("multiaxis") or {}).get("axes", [])
         if isinstance(item, dict)
         and isinstance(item.get("axis_type"), str)
         and isinstance(item.get("params"), dict)
      ]
      if not cfgs:
            QtWidgets.QMessageBox.warning(self, "Multi‑Axis", "No axes defined.")
            return False

      # Refuse to start if a running strip chart is already using any of the
      # detectors (or motors) this multi-axis scan needs.
      selected_for_scan = (scan_data.get("multiaxis") or {}).get("detectors") or []
      conflict = self._hardware_conflict(
         self._multiaxis_hardware(cfgs, selected_for_scan),
         self._strip_reserved,
      )
      if conflict:
         QtWidgets.QMessageBox.warning(
            self,
            "Multi‑Axis",
            "Cannot start the Multi‑Axis scan while the Strip Chart is using "
            f"the same hardware ({conflict}).\n\n"
            "Stop the Strip Chart, or de-select those detectors from this scan, "
            "then try again.",
         )
         return False

      try:
         axis_types = [getattr(c, "axis_type", "?") for c in cfgs]
         logger.info("Multi-axis axes: n=%s types=%s", len(cfgs), axis_types)
      except Exception:
         pass

      # Build devices only if not already built or if previously released
      if not self.devices_built or self.devices_released:
         if not self._build_devices_now():
            QtWidgets.QMessageBox.warning(
               self,
               "Multi‑Axis",
               "Could not build the configured devices. Review the application log "
               "and hardware configuration before retrying.",
            )
            return False

         try:
            det_count = len(self.det) if isinstance(self.det, list) else (1 if self.det is not None else 0)
            logger.info(
               "Devices built for multi-axis (camera=%s stage=%s focus=%s light=%s fw=%s detectors=%s)",
               type(self.cam).__name__ if self.cam is not None else None,
               type(self.stage).__name__ if self.stage is not None else None,
               type(self.focus).__name__ if self.focus is not None else None,
               type(self.light).__name__ if self.light is not None else None,
               type(self.fw).__name__ if self.fw is not None else None,
               det_count,
            )
         except Exception:
            pass

         # populate available detectors in multi-axis tab
         try:
            det_ids = self._detector_ids_for_devices(self.det)
            self.multi_tab.set_available_detectors(det_ids)
         except Exception:
            pass

      # Use the stored devices
      cam, stage, focus, light, fw, det, excitation = self.cam, self.stage, self.focus, self.light, self.fw, self.det, self.excitation
      # Build a device map for pre/post moves and axis dialogs
      device_map = {
         "stage": stage,
         "focus": focus,
         "camera": cam,
         "light": light,
         "fw": fw,
         "excitation": excitation,
      }
      # Add individual excitation devices to the map if there are multiple
      if isinstance(excitation, list):
         for exc in excitation:
            if hasattr(exc, 'name'):
               device_map[exc.name] = exc
      if isinstance(det, list):
         for d in det:
            device_map[getattr(d, 'name', getattr(d, 'port', 'detector'))] = d
      else:
         device_map[getattr(det, 'name', getattr(det, 'port', 'detector'))] = det

      # Only stream/measure detector signal when a Detector axis is defined.
      # Without a Detector axis the run is a pure motor/camera scan.
      has_detector_axis = any(getattr(c, "axis_type", None) == "Detector" for c in cfgs)

      # Determine which detectors the Detector axes actually target. When every
      # Detector axis names a specific detector (e.g. "vm2"), the run should use
      # only those detectors. A Detector axis without a specific name means
      # "all detectors" (legacy behaviour).
      axis_detector_names: set[str] | None = set()
      for c in cfgs:
         if getattr(c, "axis_type", None) == "Detector":
            nm = (getattr(c, "params", None) or {}).get("detector")
            if nm:
               axis_detector_names.add(str(nm))
            else:
               # Generic Detector axis → use all detectors.
               axis_detector_names = None
               break
      if axis_detector_names is not None and not axis_detector_names:
         # No specific names collected (and no generic axis) → fall back to all.
         axis_detector_names = None

      multi_axis_started_detectors = []
      if has_detector_axis:
         detector_devices = det if isinstance(det, list) else ([det] if det is not None else [])
         for detector_device in detector_devices:
            if not callable(getattr(detector_device, "read_all_channels", None)):
               continue
            detector_name = str(
               getattr(detector_device, "name", getattr(detector_device, "port", "detector"))
            )
            detector_ids = self._detector_ids_for_device(detector_device)
            if axis_detector_names is not None and detector_name not in axis_detector_names and not any(
               detector_id in axis_detector_names for detector_id in detector_ids
            ):
               continue
            if getattr(detector_device, "running", False):
               continue
            try:
               detector_device.start()
               multi_axis_started_detectors.append(detector_device)
            except Exception:
               logger.exception("Could not start multi-channel detector %s", detector_name)
               self.statusBar().showMessage(
                  f"Could not start detector {detector_name}; check its serial connection.",
                  8000,
               )
               for started_detector in multi_axis_started_detectors:
                  try:
                     started_detector.stop()
                  except Exception:
                     logger.exception("Could not stop detector after startup failure")
               return False

      axes = []
      for cfg in cfgs:
            t = cfg.axis_type
            p = cfg.params
            # device name -> object map for motor lookup
            device_map = {
               "stage": stage,
               "focus": focus,
               "camera": cam,
               "light": light,
               "fw": fw,
            }
            # include detectors by id if available
            if isinstance(det, list):
               for d in det:
                  device_map[getattr(d, "name", getattr(d, "port", "detector"))] = d
            else:
               device_map[getattr(det, "name", getattr(det, "port", "detector"))] = det

            if t == "X":
               motor_devices, motor_modes = _resolve_motors(device_map, p)
               axes.append(
                  XAxis(
                     stage,
                     p["start"],
                     p["end"],
                     p["step"],
                     motor_devices=motor_devices or None,
                     motor_mode=p.get("motor_mode", "sequential"),
                     motor_modes=motor_modes or None,
                     wait_s=p.get("wait", 0.0),
                     sync_timeout=p.get("sync_timeout", 5.0),
                     sync_poll=p.get("sync_poll", 0.01),
                     sync_tol=p.get("sync_tol", 1e-3),
                  )
               )
            elif t == "Y":
               motor_devices, motor_modes = _resolve_motors(device_map, p)
               axes.append(
                  YAxis(
                     stage,
                     p["start"],
                     p["end"],
                     p["step"],
                     motor_devices=motor_devices or None,
                     motor_mode=p.get("motor_mode", "sequential"),
                     motor_modes=motor_modes or None,
                     wait_s=p.get("wait", 0.0),
                     sync_timeout=p.get("sync_timeout", 5.0),
                     sync_poll=p.get("sync_poll", 0.01),
                     sync_tol=p.get("sync_tol", 1e-3),
                  )
               )
            elif t == "Z":
               motor_devices, motor_modes = _resolve_motors(device_map, p)
               axes.append(
                  ZAxis(
                     focus,
                     p["start"],
                     p["end"],
                     p["step"],
                     motor_devices=motor_devices or None,
                     motor_mode=p.get("motor_mode", "sequential"),
                     motor_modes=motor_modes or None,
                     wait_s=p.get("wait", 0.0),
                     sync_timeout=p.get("sync_timeout", 5.0),
                     sync_poll=p.get("sync_poll", 0.01),
                     sync_tol=p.get("sync_tol", 1e-3),
                  )
               )
            elif t == "Channel":
               axes.append(ChannelAxis(cam, light, fw, p["channels"], p.get("wait", 0.0)))
            elif t == "Detector":
               # Detector scaling is read from device config; do not override it via an axis.
               # When a specific detector is named (e.g. "vm2"), use only that one;
               # otherwise fall back to all configured detector(s).
               det_name = p.get("detector")
               det_target = device_map.get(det_name) if det_name else det
               if det_target is None:
                  det_target = det
               axes.append(DetectorAxis(det_target, scales=None, wait_s=p.get("wait", 0.0)))
            elif t == "Excitation":
               # Get the specific excitation device by name if specified
               exc_name = p.get("excitation")
               if exc_name:
                  excitation_device = device_map.get(exc_name)
                  if excitation_device is None:
                     # Try to find it in the list
                     if isinstance(excitation, list):
                        for exc in excitation:
                           if hasattr(exc, 'name') and exc.name == exc_name:
                              excitation_device = exc
                              break
                     else:
                        excitation_device = excitation
               else:
                  # Use the first available excitation device
                  if isinstance(excitation, list):
                     excitation_device = excitation[0] if excitation else None
                  else:
                     excitation_device = excitation
               
               if excitation_device is None:
                  logger.warning("No excitation device available for Excitation axis")
                  continue
               
               axes.append(
                  ExcitationAxis(
                     excitation_device,
                     p.get("states", [True, False]),
                     p.get("wait", 0.0),
                     pwm_duties=p.get("pwm_duties"),
                     pwm_frequency_hz=p.get("pwm_frequency_hz", 1000),
                     channel=p.get("channel"),
                  )
               )
            elif t == "Round":
               axes.append(RoundAxis(p["n_rounds"]))

      # Merge consecutive axes the user grouped together into composite
      # GroupedAxis dimensions (sync/sequential scan with shorter/longer steps).
      try:
         axes = self._apply_axis_grouping(axes, cfgs)
      except Exception:
         logger.exception("Failed to apply axis grouping; running ungrouped")

      # Log the final scan dimensions in execution order (axis 0 = outermost
      # loop, last axis = innermost loop) so the run structure is traceable.
      try:
         logger.info("Multi-axis run: %d scan dimension(s) (outer→inner):", len(axes))
         for i, ax in enumerate(axes):
            scope = "outermost" if i == 0 else ("innermost" if i == len(axes) - 1 else "inner")
            logger.info("  dim %d [%s]: %s = %s", i, scope, type(ax).__name__, ax.name())
      except Exception:
         logger.exception("Failed to log multi-axis scan dimensions")

      # Apply the Multi-Axis tab's default x-axis preference to the Live plot.
      # The Live plot will apply this as soon as the first multi-axis samples
      # arrive and x-axis options are refreshed.
      #
      # Skip this while the Strip Chart is running: the two modes share the Live
      # plot, and changing the x-axis to a scan axis (X/Z/…) would disrupt the
      # running strip chart's time-based x label.
      strip_running = False
      try:
         strip_thread = getattr(self, "orch_thread", None)
         strip_running = strip_thread is not None and strip_thread.is_alive()
         # Tell the Live plot whether the Strip Chart owns it; while it does, the
         # multi-axis scan must not switch plot mode or change the x-axis label.
         try:
            if hasattr(self.live_tab, "set_strip_owns_plot"):
               self.live_tab.set_strip_owns_plot(strip_running)
         except Exception:
            pass
         if strip_running:
            logger.info(
               "Strip Chart is running; not overriding the Live plot x-axis "
               "for the multi-axis scan."
            )
         elif hasattr(self.multi_tab, "get_default_xaxis") and hasattr(self.live_tab, "set_preferred_plot_xaxis"):
            self.live_tab.set_preferred_plot_xaxis(self.multi_tab.get_default_xaxis())
      except Exception:
         pass

      if has_detector_axis and not strip_running:
         try:
            if hasattr(self, "plot_dock"):
               self.plot_dock.show()
               self.plot_dock.raise_()
         except Exception:
            pass

      # Execute pre-scan positions defined in axis configs
      try:
         for cfg in cfgs:
            p = cfg.params
            # only motor-like axes support pre_pos/post_pos
            if p and 'pre_pos' in p and p['pre_pos'] is not None:
               # determine device to move for this axis
               if cfg.axis_type == 'X' or cfg.axis_type == 'Y':
                  dev = device_map.get('stage')
                  if dev and hasattr(dev, 'move_to'):
                     # get current complementary coord
                     try:
                        cur = dev.get_position()
                        if isinstance(cur, tuple):
                           if cfg.axis_type == 'X':
                              try:
                                 logger.info("Pre-position stage X -> %s (keeping Y=%s)", p['pre_pos'], cur[1])
                              except Exception:
                                 pass
                              dev.move_to(p['pre_pos'], cur[1])
                           else:
                              try:
                                 logger.info("Pre-position stage Y -> %s (keeping X=%s)", p['pre_pos'], cur[0])
                              except Exception:
                                 pass
                              dev.move_to(cur[0], p['pre_pos'])
                        else:
                           try:
                              logger.info("Pre-position stage %s -> %s", cfg.axis_type, p['pre_pos'])
                           except Exception:
                              pass
                           dev.move_to(p['pre_pos'])
                     except Exception:
                        pass
               elif cfg.axis_type == 'Z':
                  dev = device_map.get('focus')
                  if dev and hasattr(dev, 'move_to'):
                     try:
                        try:
                           logger.info("Pre-position focus Z -> %s", p['pre_pos'])
                        except Exception:
                           pass
                        dev.move_to(p['pre_pos'])
                     except Exception:
                        pass
      except Exception:
         pass

      # register detector views in LiveTab and start stream saver(s) for detector(s) selected in UI
      # (if any); otherwise default to all
      # Whether this run records detector data (and therefore owns the stream /
      # multichannel savers). A detector-less scan owns nothing, so it must not
      # tear down a concurrently running strip chart's savers.
      self._multi_owns_stream_savers = False
      selected = self.multi_tab.get_selected_detectors() if hasattr(self.multi_tab, "get_selected_detectors") else []
      det_list = []
      detector_devices = det if isinstance(det, list) else ([det] if det is not None else [])
      for detector_device in detector_devices:
         base_id = str(getattr(detector_device, "name", getattr(detector_device, "port", "detector")))
         channel_ids = self._detector_ids_for_device(detector_device)
         if axis_detector_names is not None and not (
            base_id in axis_detector_names
            or any(channel_id in axis_detector_names for channel_id in channel_ids)
         ):
            continue
         for channel_id in channel_ids:
            if selected and channel_id not in selected and base_id not in selected:
               continue
            det_list.append(channel_id)

      if not has_detector_axis:
         det_list = []
         self.statusBar().showMessage(
            "No Detector axis defined → detector signal not streamed", 6000
         )

      if has_detector_axis:
         self._selected_detectors_for_display = set(det_list) if det_list else None
         if not strip_running:
            try:
               self.live_tab.set_selected_detectors(list(det_list))
            except Exception:
               pass
      try:
         self.live_tab.prepare_multiaxis_plot(
            det_list,
            preserve_strip_plot=strip_running,
         )
      except Exception:
         logger.exception("Failed to prepare Live plot for multi-axis scan")

      try:
         resume_output_id = uuid.uuid4().hex[:8] if resume_checkpoint is not None else None
         demo_settings = scan_data.get("demo") or {}
         output_dir = demo_settings.get(
            "output_dir",
            str(self._project_data_dir()),
         )
         out_dir = (
            self._multi_sequence_output_dir
            if self._multi_sequence_active and self._multi_sequence_output_dir is not None
            else self._resolve_output_dir(output_dir)
         )
         # Keep one measurement ID across the pre/main/post sequence.
         if self._multi_sequence_active:
            self._measurement_id = self._multi_sequence_measurement_id
         else:
            self._measurement_id = str(uuid.uuid4())
         multichannel_enabled = demo_settings.get(
            "multichannel",
            True,
         )
         use_multichannel = bool(
            (self._multi_sequence_active or multichannel_enabled)
            and MultiChannelSaver is not None
         )
         if (has_detector_axis or self._multi_sequence_active) and use_multichannel and _SAVING_ENABLED:
            # Share one file across every phase of a pre/main/post sequence.
            active_saver = (
               self._multi_sequence_saver
               if self._multi_sequence_active
               else self._mc_saver
            )
            if active_saver is None:
               base_path = self._multi_sequence_base_path
               if resume_output_id is not None:
                  base_path = out_dir / (
                     f"{time.strftime('%Y%m%d_%H%M%S')}__resume_{resume_output_id}"
                     "__multichannel"
                  )
               elif not self._multi_sequence_active and self._experiment_filename:
                  experiment_name = re.sub(
                     r"[^A-Za-z0-9_.-]+",
                     "_",
                     Path(self._experiment_filename).stem.strip(),
                  )
                  if experiment_name:
                     timestamp = time.strftime("%Y%m%d_%H%M%S")
                     base_path = out_dir / f"{timestamp}__multichannel_{experiment_name}"
               active_saver = MultiChannelSaver(
                  out_dir,
                  base_path=base_path,
                  measurement_id=self._measurement_id,
                  layout_json=self.live_tab.get_display_layout_json(),
                  software_version=APP_VERSION,
                  firmware_versions=self._firmware_versions_for_hardware(),
                  experiment_type="multiaxis",
               )
               if self._multi_sequence_active:
                  self._multi_sequence_saver = active_saver
               else:
                  self._mc_saver = active_saver
            for det_id in det_list:
               try:
                  self.live_tab.register_detector(det_id)
               except Exception:
                  pass
            try:
               self.statusBar().showMessage(
                  f"Saving multi-channel → {active_saver.h5_path.name}", 8000)
            except Exception:
               pass
         else:
            # create savers for chosen ids (do not overwrite existing savers)
            for det_id in det_list:
               # ensure live tab knows about this detector (create image view and controls)
               try:
                  self.live_tab.register_detector(det_id)
               except Exception:
                  pass
               if _SAVING_ENABLED and det_id not in self.stream_savers:
                  base_path = None
                  if resume_output_id is not None:
                     safe_detector_id = re.sub(
                        r"[^A-Za-z0-9_.-]+",
                        "_",
                        str(det_id).strip().replace(" ", "_"),
                     )
                     base_path = out_dir / (
                        f"{time.strftime('%Y%m%d_%H%M%S')}__resume_{resume_output_id}"
                        f"__{safe_detector_id}"
                     )
                  elif not self._multi_sequence_active and self._experiment_filename:
                     experiment_name = re.sub(
                        r"[^A-Za-z0-9_.-]+",
                        "_",
                        Path(self._experiment_filename).stem.strip(),
                     )
                     safe_detector_id = re.sub(
                        r"[^A-Za-z0-9_.-]+",
                        "_",
                        str(det_id).strip().replace(" ", "_"),
                     )
                     if experiment_name:
                        timestamp = time.strftime("%Y%m%d_%H%M%S")
                        base_path = out_dir / (
                           f"{timestamp}__{safe_detector_id}__stream_{experiment_name}"
                        )
                  self.stream_savers[det_id] = StreamSaver(
                     out_dir, det_id,
                     base_path=base_path,
                     measurement_id=self._measurement_id,
                     layout_json=self.live_tab.get_display_layout_json(),
                     software_version=APP_VERSION,
                     firmware_versions=self._firmware_versions_for_hardware(),
                     experiment_type="multiaxis",
                  )

         # brief status so users know where data is written
         try:
            if not _SAVING_ENABLED:
               self.statusBar().showMessage("Saving disabled (debug mode)", 4000)
            elif use_multichannel:
               active_saver = (
                  self._multi_sequence_saver
                  if self._multi_sequence_active
                  else self._mc_saver
               )
               if active_saver is not None:
                  self.statusBar().showMessage(
                     f"Saving multi-channel → {active_saver.h5_path.name}", 8000
                  )
            else:
               self.statusBar().showMessage(f"Saving detector streams to: {out_dir}", 8000)
         except Exception:
            pass
         # Record whether this run owns savers, so a concurrent strip chart's
         # savers are never torn down by this run.
         self._multi_owns_stream_savers = bool(det_list)
         # apply default X-axis selection from MultiAxisTab via the preference
         # mechanism (handled by set_preferred_plot_xaxis called earlier above).
      except Exception:
         logger.exception("Failed to prepare multi-axis stream saving")
         if self._multi_sequence_active or resume_checkpoint is not None:
            for detector_device in multi_axis_started_detectors:
               try:
                  detector_device.stop()
               except Exception:
                  logger.exception(
                     "Could not stop multi-channel detector after setup failure: %s",
                     getattr(detector_device, "name", getattr(detector_device, "port", "detector")),
                  )
            return False

      try:
         if resume_checkpoint is None:
            demo_settings = scan_data.get("demo") or {}
            checkpoint_dir = self._resolve_output_dir(
                  demo_settings.get("output_dir", str(self._project_data_dir()))
            )
            checkpoint_name = (
                  f"{time.strftime('%Y%m%d_%H%M%S')}__{uuid.uuid4().hex[:8]}"
                  f"__{phase.lower().replace(' ', '_')}.run.json"
            )
            run_checkpoint = RunCheckpoint.create(
                  checkpoint_dir / checkpoint_name,
                  scan_data=scan_data,
                  phase=phase,
                  sequence=self._multi_sequence_active,
            )
         else:
            run_checkpoint = resume_checkpoint
            run_checkpoint.mark_running()

         active_saver = (
            self._multi_sequence_saver
            if self._multi_sequence_active
            else self._mc_saver
         )
         if active_saver is not None and getattr(active_saver, "h5_path", None):
            run_checkpoint.add_output_segment(active_saver.h5_path)
         for detector_id in det_list:
            stream_saver = self.stream_savers.get(detector_id)
            if stream_saver is not None and getattr(stream_saver, "h5_path", None):
                  run_checkpoint.add_output_segment(stream_saver.h5_path)
         self._multi_run_checkpoint = run_checkpoint
         self._last_run_checkpoint_path = str(run_checkpoint.path)
         self.run_checkpoint_state_changed.emit(
            {"status": "running", "path": self._last_run_checkpoint_path}
         )
      except Exception as exc:
         logger.exception("Could not create or update the multi-axis run checkpoint")
         QtWidgets.QMessageBox.warning(
            self,
            "Multi-Axis Checkpoint",
            f"Could not prepare a recovery checkpoint; the scan was not started.\n\n{exc}",
         )
         for detector_device in multi_axis_started_detectors:
            try:
                  detector_device.stop()
            except Exception:
                  logger.exception("Could not stop detector after checkpoint setup failure")
         return False

      def measure(state: dict):
            self._multi_point_count += 1
            state_summary = ", ".join(
               f"{key}={state[key]}" for key in ("X", "Y", "Z", "Round") if key in state
            )
            message = f"Multi-axis: point {self._multi_point_count}"
            if state_summary:
               message += f" | {state_summary}"
            self.multiaxis_progress_changed.emit(message)

            # camera image if Channel present
            if "Channel" in state:
               img = cam.snap()
               meta = {
                  "experiment": "multi",
                  "experiment_phase": phase,
                  "state": state,
                  "timestamp": time.time(),
                  "output_dir": str(out_dir),
               }
               self._on_image(img, meta)

               # Also feed the multi-view panel (no additional capture)
               try:
                  self._post_multiview_image(img, dict(meta))
               except Exception:
                  pass
            else:
               # No Channel axis: optionally capture a frame per motor state for the
               # multi-view panel. This blocks the worker thread on snap(), keeping
               # motor stepping and camera exposure in lockstep.
               try:
                  self._capture_and_post_multiview(
                     state, cam, output_dir=str(out_dir)
                  )
               except Exception:
                  pass

            # detector value(s)
            if has_detector_axis and det is not None:
               dets = det if isinstance(det, list) else [det]
               # Only read the detectors named by the Detector axes (e.g. just
               # "vm2" when a single vm2 detector axis is defined).
               if axis_detector_names is not None:
                  dets = [
                     d for d in dets
                     if (
                        str(getattr(d, "name", getattr(d, "port", "detector"))) in axis_detector_names
                        or any(
                           channel_id in axis_detector_names
                           for channel_id in self._detector_ids_for_device(d)
                        )
                     )
                  ]
               for d in dets:
                  try:
                     read_all_channels = getattr(d, "read_all_channels", None)
                     if callable(read_all_channels) and len(self._detector_ids_for_device(d)) > 1:
                        channel_values = read_all_channels()
                        if any(value is None for value in channel_values.values()):
                           deadline = time.monotonic() + 1.0
                           while time.monotonic() < deadline and any(
                              value is None for value in channel_values.values()
                           ):
                              time.sleep(0.01)
                              channel_values = read_all_channels()
                        if not any(value is not None for value in channel_values.values()):
                           logger.warning(
                              "No channel samples received from %s during multi-axis scan",
                              getattr(d, "name", getattr(d, "port", "detector")),
                           )
                        samples = [
                           (f"{getattr(d, 'name', getattr(d, 'port', 'detector'))} CH{channel}", value)
                           for channel, value in channel_values.items()
                           if value is not None
                        ]
                     else:
                        sample = d.read_value()
                        value = float(sample[0]) if isinstance(sample, tuple) else float(sample)
                        det_id = str(getattr(d, "name", getattr(d, "port", "detector")))
                        samples = [(det_id, value)]

                     for det_id, sample_value in samples:
                        if axis_detector_names is not None and det_id not in axis_detector_names:
                           base_id = det_id.rsplit(" CH", 1)[0] if det_id.endswith((" CH1", " CH2")) else det_id
                           if base_id not in axis_detector_names:
                              continue
                        try:
                           allowed = getattr(self, "_selected_detectors_for_display", None)
                           base_id = det_id.rsplit(" CH", 1)[0] if det_id.endswith((" CH1", " CH2")) else det_id
                           if allowed is not None and det_id not in allowed and base_id not in allowed:
                              continue
                        except Exception:
                           pass

                        sample_meta = dict(state)
                        sample_meta["experiment_phase"] = phase
                        try:
                           mode = str(getattr(d, "mode", "")).strip().lower()
                           sample_meta["measurement_kind"] = "resistance" if mode == "res" else "voltage"
                        except Exception:
                           pass
                        try:
                           if hasattr(d, "read_temperature"):
                              t = d.read_temperature()
                              if t is not None:
                                 sample_meta["temperature"] = float(t)
                        except Exception:
                           pass
                     
                        # Thread-safe GUI update: push directly to live_tab's deque.
                        try:
                           self.live_tab.queue_multiaxis_sample(str(det_id), sample_meta, float(sample_value))
                        except Exception:
                           pass
                        try:
                           mc = (
                              self._multi_sequence_saver
                              if self._multi_sequence_active
                              else getattr(self, '_mc_saver', None)
                           )
                           if mc is not None:
                              mc.append_sample(str(det_id), time.time(), float(sample_value), meta=sample_meta)
                           else:
                              saver = self.stream_savers.get(det_id)
                              if saver:
                                 saver.append_sample(time.time(), float(sample_value), meta=sample_meta)
                        except Exception:
                           logger.exception(
                              "Could not save detector sample for %s",
                              det_id,
                           )
                           raise
                  except Exception:
                     logger.exception(
                        "Could not acquire or persist detector data for %s",
                        getattr(d, "name", getattr(d, "port", "detector")),
                     )
                     raise

      exp = MultiAxisExperiment(axes=axes, measure=measure)
      self.multi_runner = MultiAxisRunner(
         exp,
         on_move=self._on_axis_move,
         skip_points=run_checkpoint.completed_points,
         on_point_start=run_checkpoint.begin_point,
         on_point_complete=lambda _state: run_checkpoint.complete_point(),
      )

      def worker():
            worker_failed = False
            runner = self.multi_runner
            try:
               try:
                  logger.info("Multi-axis worker started")
               except Exception:
                  pass
               runner.run()
               try:
                  logger.info("Multi-axis worker finished")
               except Exception:
                  pass
            except Exception:
               worker_failed = True
               try:
                  logger.exception("Multi-axis worker crashed")
               except Exception:
                  pass
            finally:
               try:
                  if worker_failed or not runner.completed_normally:
                     run_checkpoint.mark_interrupted()
                     checkpoint_status = "interrupted"
                  else:
                     run_checkpoint.mark_completed()
                     checkpoint_status = "completed"
               except Exception:
                  logger.exception("Could not finalize the multi-axis run checkpoint")
                  checkpoint_status = "error"
               self.run_checkpoint_state_changed.emit(
                  {
                     "status": checkpoint_status,
                     "path": str(run_checkpoint.path),
                     "completed_points": run_checkpoint.completed_points,
                     "phase": run_checkpoint.phase,
                  }
               )
               self._multi_run_checkpoint = None
               progress_status = (
                  "complete"
                  if checkpoint_status == "completed"
                  else "interrupted"
                  if checkpoint_status == "interrupted"
                  else "checkpoint error"
               )
               self.multiaxis_progress_changed.emit(
                  f"Multi-axis: {progress_status} ({self._multi_point_count} completed points)"
               )
               for detector_device in multi_axis_started_detectors:
                  try:
                     detector_device.stop()
                  except Exception:
                     logger.exception(
                        "Could not stop multi-channel detector %s",
                        getattr(detector_device, "name", getattr(detector_device, "port", "detector")),
                     )
               # When the measurement finishes, stop stream saving — but only
               # if this run actually owns the savers. A detector-less scan that
               # ran alongside the strip chart must leave the strip chart's
               # savers intact.
               if worker_failed:
                  self._multi_sequence_remaining.clear()
               sequence_active = self._multi_sequence_active
               sequence_continues = self._multi_sequence_active and bool(
                  self._multi_sequence_remaining
               )
               if self._multi_owns_stream_savers and not sequence_continues:
                  self._close_all_stream_savers()
               self._multi_owns_stream_savers = False
               # Release the strip-chart-owns-plot guard set at start (safe to
               # toggle this plain bool from the worker thread).
               try:
                  if hasattr(self.live_tab, "set_strip_owns_plot"):
                     self.live_tab.set_strip_owns_plot(False)
               except Exception:
                  pass
               self.multi_runner = None
               self.multi_thread = None
               self._set_measurement_state("Finished", kind="Multi-Axis")
               # Timer will be restarted by _apply_measurement_state
               if sequence_continues:
                  self.multiaxis_sequence_advance.emit()
               else:
                  self._multi_sequence_active = False
                  self._multi_sequence_output_dir = None
                  self._multi_sequence_base_path = None
                  self._multi_sequence_measurement_id = None
                  self._multi_resume_output_id = None
                  if sequence_active:
                     self._close_multiaxis_sequence_saver()

      self.multi_thread = threading.Thread(target=worker, daemon=True)
      self._multi_point_count = run_checkpoint.completed_points
      self.multiaxis_progress_changed.emit(f"Multi-axis: starting {phase.lower()}")
      self._multi_reserved = self._multiaxis_hardware(cfgs, selected_for_scan)
      self._set_measurement_state("Running", kind="Multi-Axis")
      self._refresh_run_button_states()
      self.multi_thread.start()
      return True

   def _stop_multiaxis(self):
      self._multi_sequence_remaining.clear()
      try:
         logger.info("Stopping multi-axis run")
      except Exception:
         pass

      if self.multi_runner is not None:
            self.multi_runner.stop()

      # NOTE: Timer restart is handled by _apply_measurement_state when state changes to "Finished"
      # This is the correct place because it ensures timer is restarted whether multiaxis
      # stops normally (via _set_measurement_state) or is stopped manually (via this method)

      # NOTE: do not automatically disconnect devices when the user presses
      # Stop. Disconnecting here caused the stage (and other devices) to become
      # inactive and prevented subsequent runs from rebuilding cleanly. Keep
      # devices connected so the user can immediately restart a run. If a
      # full release of devices is desired, use the application's shutdown
      # path or an explicit "Release devices" action.

      try:
         logger.info("Multi-axis stopped (devices_released=%s)", getattr(self, "devices_released", None))
      except Exception:
         pass
      # close any stream savers this run owns. If it ran detector-less alongside
      # the strip chart, leave the strip chart's savers and image saver alone.
      if self._multi_owns_stream_savers:
         self._close_all_stream_savers()
         self._multi_owns_stream_savers = False
      if self.orch_thread is None:
         self._close_image_saver()

   # ----------------- multi-view camera scan -----------------

   def _start_multiview_scan(self) -> None:
      if self._sample_rate_setting_active:
         self.statusBar().showMessage(
            "Wait for the ComPort sample-rate change to finish.", 5000
         )
         return
      if self._emergency_stop_latched:
         self.statusBar().showMessage("Reset the Emergency Stop before starting a scan.", 5000)
         return
      if self.multiview_thread is not None:
         return
      output_dir = str(
         self._resolve_output_dir(self.demo_tab.output_dir_edit.text())
      )
      if bool(getattr(self, "_multiview_save_enabled", False)):
         self._close_image_saver()

      # Stop stage position timer when multiview scan starts - multiview will update position itself
      try:
         logger.info("Stopping stage position timer - multiview will handle position updates")
      except Exception:
         pass
      self._stop_stage_position_timer()

      try:
         logger.info(
            "Starting multiview scan (devices_built=%s devices_released=%s config=%s)",
            getattr(self, "devices_built", None),
            getattr(self, "devices_released", None),
            getattr(self, "_config_path", None),
         )
      except Exception:
         pass

      try:
         cfgs: list[AxisConfig] = self.multiviewctl_tab.get_axis_configs()
      except Exception:
         cfgs = []

      if not cfgs:
         QtWidgets.QMessageBox.warning(self, "Multi View", "No axes defined.")
         return

      try:
         axis_types = [getattr(c, "axis_type", "?") for c in cfgs]
         logger.info("Multiview axes: n=%s types=%s", len(cfgs), axis_types)
      except Exception:
         pass

      # Build devices only if not already built or if previously released.
      if not self.devices_built or self.devices_released:
         if not self._build_devices_now():
            QtWidgets.QMessageBox.warning(
               self,
               "Multi View",
               "Could not build the configured devices. Review the application log "
               "and hardware configuration before retrying.",
            )
            return

         try:
            logger.info(
               "Devices built for multiview (camera=%s stage=%s focus=%s light=%s fw=%s)",
               type(self.cam).__name__ if self.cam is not None else None,
               type(self.stage).__name__ if self.stage is not None else None,
               type(self.focus).__name__ if self.focus is not None else None,
               type(self.light).__name__ if self.light is not None else None,
               type(self.fw).__name__ if self.fw is not None else None,
            )
         except Exception:
            pass

      cam, stage, focus, light, fw, excitation = self.cam, self.stage, self.focus, self.light, self.fw, self.excitation

      camera_axes = [cfg for cfg in cfgs if cfg.axis_type == "Camera"]
      camera_axis_ids = [
         cfg.params.get("axis_id") for cfg in camera_axes
         if cfg.params.get("axis_id")
      ]
      if len(camera_axis_ids) != len(set(camera_axis_ids)):
         QtWidgets.QMessageBox.warning(
            self, "Multi View", "Each Camera axis needs a unique identifier."
         )
         return
      if camera_axes:
         configured_cameras = list(getattr(self, "cameras", []) or [])
         if not configured_cameras and cam is not None:
            configured_cameras = [cam]
         available_names = {
            str(getattr(camera, "name", None) or f"Camera {index + 1}")
            for index, camera in enumerate(configured_cameras)
         }
         camera_axis_names = [
            cfg.params.get("camera") for cfg in camera_axes
         ]
         missing_names = [
            name for name in camera_axis_names
            if name not in available_names
         ]
         if missing_names:
            QtWidgets.QMessageBox.warning(
               self,
               "Multi View",
               "The Camera axis contains cameras that are no longer configured: "
               + ", ".join(missing_names),
            )
            return

      axes = []
      for axis_index, cfg in enumerate(cfgs):
         t = cfg.axis_type
         p = cfg.params

         # device name -> object map for motor lookup
         device_map = {
            "stage": stage,
            "focus": focus,
            "camera": cam,
            "light": light,
            "fw": fw,
            "excitation": excitation,
         }
         # Add individual excitation devices to the map if there are multiple
         if isinstance(excitation, list):
            for exc in excitation:
               if hasattr(exc, 'name'):
                  device_map[exc.name] = exc

         if t == "X":
            motor_devices = [device_map.get(n) for n in p.get("motors", []) if device_map.get(n) is not None]
            axes.append(
               XAxis(
                  stage,
                  p["start"],
                  p["end"],
                  p["step"],
                  motor_devices=motor_devices or None,
                  motor_mode=p.get("motor_mode", "sequential"),
                  wait_s=p.get("wait", 0.0),
                  sync_timeout=p.get("sync_timeout", 5.0),
                  sync_poll=p.get("sync_poll", 0.01),
                  sync_tol=p.get("sync_tol", 1e-3),
               )
            )
         elif t == "Y":
            motor_devices = [device_map.get(n) for n in p.get("motors", []) if device_map.get(n) is not None]
            axes.append(
               YAxis(
                  stage,
                  p["start"],
                  p["end"],
                  p["step"],
                  motor_devices=motor_devices or None,
                  motor_mode=p.get("motor_mode", "sequential"),
                  wait_s=p.get("wait", 0.0),
                  sync_timeout=p.get("sync_timeout", 5.0),
                  sync_poll=p.get("sync_poll", 0.01),
                  sync_tol=p.get("sync_tol", 1e-3),
               )
            )
         elif t == "Z":
            motor_devices = [device_map.get(n) for n in p.get("motors", []) if device_map.get(n) is not None]
            axes.append(
               ZAxis(
                  focus,
                  p["start"],
                  p["end"],
                  p["step"],
                  motor_devices=motor_devices or None,
                  motor_mode=p.get("motor_mode", "sequential"),
                  wait_s=p.get("wait", 0.0),
                  sync_timeout=p.get("sync_timeout", 5.0),
                  sync_poll=p.get("sync_poll", 0.01),
                  sync_tol=p.get("sync_tol", 1e-3),
               )
            )
         elif t == "Channel":
            axes.append(ChannelAxis(cam, light, fw, p["channels"], p.get("wait", 0.0)))
         elif t == "Camera":
            camera_name = p["camera"]
            configured_cameras = list(getattr(self, "cameras", []) or [])
            if not configured_cameras and cam is not None:
               configured_cameras = [cam]
            camera = next(
               (
                  configured
                  for index, configured in enumerate(configured_cameras)
                  if str(getattr(configured, "name", None) or f"Camera {index + 1}")
                  == camera_name
               ),
               None,
            )
            if camera is None:
               logger.error("Camera axis references unavailable camera %r", camera_name)
               continue
            axes.append(
               CameraAxis(
                  camera=camera,
                  camera_name=camera_name,
                  exposure_ms=p.get(
                     "exposure_ms",
                     getattr(self, "_camera_exposure_ms", 20.0),
                  ),
                  axis_id=p.get("axis_id") or f"legacy-camera-axis-{axis_index}",
                  axis_number=p.get("axis_number", 1),
                  wait_s=p.get("wait", 0.0),
               )
            )
         elif t == "Excitation":
            # Get the specific excitation device by name if specified
            exc_name = p.get("excitation")
            if exc_name:
               excitation_device = device_map.get(exc_name)
               if excitation_device is None:
                  # Try to find it in the list
                  if isinstance(excitation, list):
                     for exc in excitation:
                        if hasattr(exc, 'name') and exc.name == exc_name:
                           excitation_device = exc
                           break
                  else:
                     excitation_device = excitation
            else:
               # Use the first available excitation device
               if isinstance(excitation, list):
                  excitation_device = excitation[0] if excitation else None
               else:
                  excitation_device = excitation
            
            if excitation_device is None:
               logger.warning("No excitation device available for Excitation axis")
               continue
            
            axes.append(
               ExcitationAxis(
                  excitation_device,
                  p.get("states", [True, False]),
                  p.get("wait", 0.0),
                  pwm_duties=p.get("pwm_duties"),
                  pwm_frequency_hz=p.get("pwm_frequency_hz", 1000),
                  channel=p.get("channel"),
               )
            )
         elif t == "Round":
            axes.append(RoundAxis(p["n_rounds"]))

      # Clear the multiview grid when starting.
      try:
         self.multiview_tab.clear()
      except Exception:
         pass

      def measure(state: dict):
         # Respect the viewer toggle.
         try:
            if not bool(getattr(self, "_multiview_capture_enabled", True)):
               return
         except Exception:
            return

         # Best-effort illumination gating (only if methods exist)
         try:
            if hasattr(light, "on"):
               light.on()
         except Exception:
            pass

         cameras = getattr(self, "cameras", None) or [cam]
         images = self._capture_multiview_frames(cameras, state)
         try:
            if hasattr(light, "off"):
               light.off()
         except Exception:
            logger.exception("Could not switch off the light after Multi View capture")

         if not images:
            return
         meta = {
            "experiment": "multiview",
            "state": dict(state),
            "timestamp": time.time(),
            "source": "multiview",
            "output_dir": output_dir,
         }
         self._post_and_save_multiview_images(images, meta)

      exp = MultiAxisExperiment(axes=axes, measure=measure)
      self.multiview_runner = MultiAxisRunner(exp, on_move=None)

      def worker():
         try:
            try:
               logger.info("Multiview worker started")
            except Exception:
               pass
            self.multiview_runner.run()
            try:
               logger.info("Multiview worker finished")
            except Exception:
               pass
         except Exception:
            try:
               logger.exception("Multiview worker crashed")
            except Exception:
               pass
         finally:
            self.multiview_runner = None
            self.multiview_thread = None
            self._set_measurement_state("Finished", kind="Multi View")
            # Timer will be restarted by _apply_measurement_state

      self.multiview_thread = threading.Thread(target=worker, daemon=True)
      self.multiview_thread.start()
      self._set_measurement_state("Running", kind="Multi View")

   def _stop_multiview_scan(self) -> None:
      try:
         logger.info("Stopping multiview scan")
      except Exception:
         pass

      if self.multiview_runner is not None:
         try:
            self.multiview_runner.stop()
         except Exception:
            pass

      # NOTE: Timer restart is handled by _apply_measurement_state when state changes to "Finished"

      try:
         logger.info("Multiview stop requested")
      except Exception:
         pass

   def _on_live_view_changed(self, mode: str):
      try:
         if mode == 'camera':
            if hasattr(self, 'cam_dock'):
               self.cam_dock.show()
               # Ensure the content widget is visible inside the dock
               try:
                  self.live_tab.camera_panel.show()
               except Exception:
                  pass
            if hasattr(self, 'detimg_dock'):
               self.detimg_dock.hide()
            if hasattr(self, 'plot_dock'):
               self.plot_dock.hide()
         elif mode == 'detector':
            if hasattr(self, 'cam_dock'):
               self.cam_dock.hide()
            if hasattr(self, 'detimg_dock'):
               self.detimg_dock.show()
               # Ensure the content widget is visible inside the dock — calling
               # .hide() on a dock's content widget collapses it permanently
               # until it is explicitly re-shown here.
               try:
                  self.live_tab.detector_image_panel.show()
               except Exception:
                  pass
            if hasattr(self, 'plot_dock'):
               self.plot_dock.show()
      except Exception:
         pass

   def _append_event_to_stream_savers(self, event: str, payload: dict):
      """Append an axis/motor event record to all active stream savers.

      Events are recorded in two ways:
      - As a NaN-valued sample in the numeric stream (timeline alignment)
      - As a JSON record in the HDF5 'events' dataset (full fidelity)
      """
      try:
         ts = float(payload.get("timestamp", time.time())) if isinstance(payload, dict) else time.time()
      except Exception:
         ts = time.time()

      meta = {"event": event, "timestamp": ts, "payload": payload}
      for saver in list(self.stream_savers.values()):
         try:
            try:
               if hasattr(saver, "append_event"):
                  saver.append_event(meta)
            except Exception:
               pass
            saver.append_sample(ts, float('nan'), meta=meta)
         except Exception:
            continue

   def _on_axis_event(self, event: str, payload: dict):
      """Receive axis events from the classic Orchestrator."""
      try:
         if not isinstance(payload, dict):
            payload = {"value": payload}

         # Log axis/motion events for traceability.
         try:
            s = repr(payload)
            if len(s) > 2000:
               s = s[:2000] + "…"
            logger.info("Axis event: %s payload=%s", event, s)
         except Exception:
            pass

         self._append_event_to_stream_savers(event, payload)
      except Exception:
         pass

   def _apply_axis_grouping(self, axes, cfgs):
      """Apply per-axis grouping / collapse flags to the built axis list.

      ``axes[i]`` corresponds 1:1 to ``cfgs[i]``.
      - An axis flagged ``collapse_one_step`` is wrapped in a ``OneStepAxis`` so
        its whole sweep counts as a single scan step.
      - An axis flagged ``group_with_prev`` joins the group started by the axis
        immediately above it; the group's scan mode / step policy comes from the
        most recent joining axis. Multi-member groups become a ``GroupedAxis``.
      """
      from core.multiaxis import GroupedAxis, OneStepAxis

      if not axes or len(axes) != len(cfgs):
         return axes

      # First, collapse any axis flagged "one step" into a single scan step.
      prepped = []
      for ax, cfg in zip(axes, cfgs):
         params = getattr(cfg, "params", None) or {}
         if params.get("collapse_one_step"):
            prepped.append(OneStepAxis(ax))
         else:
            prepped.append(ax)

      groups: list[list] = []
      group_meta: list[tuple[str, str]] = []
      for ax, cfg in zip(prepped, cfgs):
         params = getattr(cfg, "params", None) or {}
         join = bool(params.get("group_with_prev")) and bool(groups)
         if join:
            groups[-1].append(ax)
            group_meta[-1] = (
               params.get("group_mode", "sync"),
               params.get("group_length", "longer"),
            )
         else:
            groups.append([ax])
            group_meta.append((
               params.get("group_mode", "sync"),
               params.get("group_length", "longer"),
            ))

      result = []
      for members, (mode, length) in zip(groups, group_meta):
         if len(members) == 1:
            result.append(members[0])
         else:
            result.append(GroupedAxis(members, mode=mode, length=length))
      return result

   def _on_axis_move(self, axis_name: str, pos: object, state: dict):
      """Called when an axis apply completes during a multi-axis run.

      NOTE: This runs on the worker thread — never touch Qt widgets directly here.
      """
      try:
         compact_pos = repr(pos)
         if len(compact_pos) > 48:
            compact_pos = compact_pos[:45] + "..."
         self.multiaxis_progress_changed.emit(
            f"Multi-axis: point {self._multi_point_count} | {axis_name}={compact_pos}"
         )
         ts = time.time()
         payload = {
            "timestamp": ts,
            "axis": axis_name,
            "pos": pos,
            "state": state,
         }

         # Log every move so hardware actions are traceable from the log file.
         try:
            st = state if isinstance(state, dict) else {"state": state}
            st_s = repr(st)
            if len(st_s) > 2000:
               st_s = st_s[:2000] + "…"
            logger.info("Axis move: axis=%s pos=%r state=%s", axis_name, pos, st_s)
         except Exception:
            pass

         self._append_event_to_stream_savers("axis_move", payload)

         # Post a status bar update to the GUI thread (never call Qt from worker thread).
         try:
            if isinstance(state, dict) and axis_name in ("X", "Y", "Z"):
               x = state.get('X') or state.get('x')
               y = state.get('Y') or state.get('y')
               z = state.get('Z') or state.get('z')
               parts = []
               if x is not None:
                  parts.append(f"x={float(x):.3f}")
               if y is not None:
                  parts.append(f"y={float(y):.3f}")
               if z is not None:
                  parts.append(f"z={float(z):.3f}")
               if parts:
                  msg = "Stage: " + " ".join(parts)
                  QtCore.QMetaObject.invokeMethod(
                     self.statusBar(), "showMessage",
                     QtCore.Qt.ConnectionType.QueuedConnection,
                     QtCore.Q_ARG(str, msg),
                  )
         except Exception:
            pass
      except Exception:
         pass

   # ----------------- callbacks + saving -----------------

   def _on_image(self, img, meta: dict):
      QtCore.QMetaObject.invokeMethod(
            self.live_tab,
            "update_image",
            QtCore.Qt.ConnectionType.QueuedConnection,
            QtCore.Q_ARG(object, img),
            QtCore.Q_ARG(dict, meta),
      )
      self._save_image(img, meta)

   def _report_image_save_error(self, context: str, error: Exception) -> None:
      """Log camera-save failures and notify the user once per measurement."""
      if self._image_save_error_reported:
         return
      self._image_save_error_reported = True
      logger.error(
         "%s: %s",
         context,
         error,
         exc_info=(type(error), error, error.__traceback__),
      )
      try:
         self.live_tab.status_message.emit(
            f"Camera saving failed: {error}", 10000
         )
      except Exception:
         logger.exception("Failed to show camera-saving error in status bar")

   def _save_image(self, img, meta: dict):
      checkpoint = getattr(self, "_multi_run_checkpoint", None)
      checkpointed_multi = (
         checkpoint is not None
         and isinstance(meta, dict)
         and meta.get("experiment") == "multi"
      )

      # Convert non-JSON objects (e.g., ChannelConfig) to dicts
      def convert(obj):
         if hasattr(obj, "__dict__"):
               return obj.__dict__
         return obj

      safe_meta = {}
      for k, v in meta.items():
         if isinstance(v, dict):
               safe_meta[k] = {kk: convert(vv) for kk, vv in v.items()}
         else:
               safe_meta[k] = convert(v)

      sequence_saver = (
         self._multi_sequence_saver if self._multi_sequence_active else None
      )
      if sequence_saver is not None:
         try:
            if checkpointed_multi:
               checkpoint.add_output_segment(sequence_saver.h5_path)
            sequence_saver.append_image(img, safe_meta)
         except Exception:
            logger.exception("Failed to save camera frame in multi-axis sequence file")
            if checkpointed_multi:
               raise
         return

      out_dir = None
      # prefer explicit output_dir in meta, otherwise fall back to Demo tab setting
      if isinstance(meta, dict) and meta.get("output_dir"):
         out_dir = self._resolve_output_dir(meta.get("output_dir"))
      else:
         try:
            out_dir = self._resolve_output_dir(self.demo_tab.output_dir_edit.text())
         except Exception:
            out_dir = self._project_data_dir()

      if not _SAVING_ENABLED:
         return

      # Lazily create one HDF5 file per run/output_dir.
      try:
         need_new = (self.image_saver is None) or (self._image_saver_out_dir != out_dir)
      except Exception:
         need_new = True

      if need_new:
         try:
            self._close_image_saver()
         except Exception:
            pass
         try:
            exp = None
            if isinstance(meta, dict):
               exp = meta.get("experiment")
            exp = str(exp or "camera")
            ts = time.strftime("%Y%m%d_%H%M%S")
            base_name = f"{ts}__camera__{exp}"
            resume_output_id = getattr(self, "_multi_resume_output_id", None)
            if resume_output_id is not None:
               base_name += f"__resume_{resume_output_id}"
            self.image_saver = ImageH5Saver(
               out_dir,
               base_name=base_name,
               flush_every=1,
               software_version=APP_VERSION,
               firmware_versions=self._firmware_versions_for_hardware(),
            )
            self._image_saver_out_dir = out_dir
            if checkpointed_multi:
               checkpoint.add_output_segment(self.image_saver.h5_path)
         except Exception as exc:
            if checkpointed_multi:
               logger.exception("Could not create camera output file for the active scan")
               raise
            # If the HDF5 writer cannot be created, silently fall back to no-op.
            self.image_saver = None
            self._image_saver_out_dir = None
            self._report_image_save_error(
               f"Failed to create camera output in {out_dir}",
               exc,
            )

      saver = getattr(self, "image_saver", None)
      if saver is None:
         if checkpointed_multi:
            raise RuntimeError("Camera output file is unavailable for the active scan")
         return
      try:
         saver.append_image(img, safe_meta)
         if checkpointed_multi:
            checkpoint.add_output_segment(saver.h5_path)
      except Exception as e:
         # Avoid taking down acquisition for saving problems.
         # If frame shape changes mid-run, roll over to a new file and retry once.
         try:
            if isinstance(e, ValueError) and "Image shape changed" in str(e):
               try:
                  self._close_image_saver()
               except Exception:
                  pass
               try:
                  exp = None
                  if isinstance(meta, dict):
                     exp = meta.get("experiment")
                  exp = str(exp or "camera")
                  ts = time.strftime("%Y%m%d_%H%M%S")
                  base_name = f"{ts}__camera__{exp}"
                  base_name += f"__rollover_{uuid.uuid4().hex[:8]}"
                  self.image_saver = ImageH5Saver(
                     out_dir,
                     base_name=base_name,
                     flush_every=1,
                     software_version=APP_VERSION,
                     firmware_versions=self._firmware_versions_for_hardware(),
                  )
                  self._image_saver_out_dir = out_dir
                  if checkpointed_multi:
                     checkpoint.add_output_segment(self.image_saver.h5_path)
                  self.image_saver.append_image(img, safe_meta)
                  return
               except Exception:
                  if checkpointed_multi:
                     logger.exception("Could not roll over camera output after a frame error")
                     raise
         except Exception:
            if checkpointed_multi:
               raise
         if checkpointed_multi:
            logger.exception("Could not save camera frame for the active scan")
            raise

   def _on_detector_sample(self, *args):
      """Accept either (value, meta) or (detector_id, value, meta)."""
      try:
         if len(args) == 2:
            value, meta = args
            # Some sources do not provide a detector id. If exactly one detector
            # is available in the UI, use that id so selection/filtering works.
            det_id = None
            try:
               if hasattr(self, 'multi_tab') and hasattr(self.multi_tab, 'detector_list'):
                  if self.multi_tab.detector_list.count() == 1:
                     it = self.multi_tab.detector_list.item(0)
                     det_id = it.data(QtCore.Qt.ItemDataRole.UserRole)
            except Exception:
               det_id = None
            if not det_id:
               det_id = "detector"
         elif len(args) == 3:
            det_id, value, meta = args
         else:
            return

         temp_value = None
         if isinstance(meta, dict):
            try:
               t = meta.get("temperature", None)
               if t is not None:
                  temp_value = float(t)
            except Exception:
               temp_value = None

         # If upstream did not pass temperature in metadata, read latest cached
         # detector temperature (ComPort mode 1) from the detector instance.
         if temp_value is None:
            try:
               dets = self.det if isinstance(self.det, list) else ([self.det] if self.det is not None else [])
               for d in dets:
                  did = getattr(d, "name", getattr(d, "port", "detector"))
                  detector_ids = d.get_detector_ids() if hasattr(d, "get_detector_ids") else [str(did)]
                  if str(det_id) not in {str(did), *(str(item) for item in detector_ids)}:
                     continue
                  if hasattr(d, "read_temperature"):
                     t = d.read_temperature()
                     if t is not None:
                        temp_value = float(t)
                  break
            except Exception:
               temp_value = None

         # Apply detector selection filtering for display.
         allowed = getattr(self, '_selected_detectors_for_display', None)
         channel_base = det_id.rsplit(' CH', 1)[0] if det_id.endswith((' CH1', ' CH2')) else det_id
         if allowed is not None and det_id not in allowed and channel_base not in allowed:
            # If upstream didn't provide an id and only one detector is selected,
            # map the generic id to that detector.
            if det_id == 'detector' and len(allowed) == 1:
               try:
                  det_id = next(iter(allowed))
               except Exception:
                  return
            else:
               return

         timestamp = meta.get("timestamp", time.time()) if isinstance(meta, dict) else time.time()

         if isinstance(meta, dict) and temp_value is not None:
            try:
               meta = dict(meta)
               meta["temperature"] = float(temp_value)
            except Exception:
               pass

         if isinstance(meta, dict):
            try:
               dets = self.det if isinstance(self.det, list) else ([self.det] if self.det is not None else [])
               for d in dets:
                  did = getattr(d, "name", getattr(d, "port", "detector"))
                  detector_ids = d.get_detector_ids() if hasattr(d, "get_detector_ids") else [str(did)]
                  if str(det_id) not in {str(did), *(str(item) for item in detector_ids)}:
                     continue
                  mode = str(getattr(d, "mode", "")).strip().lower()
                  meta = dict(meta)
                  meta["measurement_kind"] = "resistance" if mode == "res" else "voltage"
                  break
            except Exception:
               pass

         # forward to live tab (queued) with metadata so temperature survives
         try:
            gui_meta = dict(meta) if isinstance(meta, dict) else {}
         except Exception:
            gui_meta = {}
         
         # Process with plugins before forwarding to live tab
         if PLUGINS_AVAILABLE and self._plugin_manager:
            try:
               from plugins.base_plugin import PluginData
               
               # Create plugin data container
               detector_data = {det_id: np.array([float(value)])}
               plugin_data = PluginData(
                  detector_data=detector_data,
                  positions=meta if isinstance(meta, dict) else {},
                  timestamps=np.array([timestamp]),
                  detector_ids=[det_id]
               )
               
               # Process with enabled plugins
               results = self._plugin_manager.process_data_with_plugins(plugin_data)
               
               # Check for movement commands from plugin results
               all_movement_commands = []
               for plugin_name, result in results.items():
                  if result.move_commands:
                     all_movement_commands.extend(result.move_commands)
                     logger.info(f"Plugin {plugin_name} generated {len(result.move_commands)} movement commands from result")
                     for cmd in result.move_commands:
                        logger.info(f"  Command: axis={cmd.get('axis')}, position={cmd.get('position')}, relative={cmd.get('relative')}")
               
               # Special handling: if a plugin is in decoding phase, process it again to ensure we capture movement commands
               # This is needed because plugins transition phases immediately after generating commands
               for plugin_name, plugin in self._plugin_manager._plugins.items():
                  if hasattr(plugin, '_current_phase') and plugin._current_phase == "decoding":
                     logger.info(f"Plugin {plugin_name} is in decoding phase, processing again to capture movement commands")
                     plugin_result = plugin.process_data(plugin_data)
                     if plugin_result.move_commands:
                        all_movement_commands.extend(plugin_result.move_commands)
                        logger.info(f"Plugin {plugin_name} generated {len(plugin_result.move_commands)} movement commands from second call")
                        for cmd in plugin_result.move_commands:
                           logger.info(f"  Command: axis={cmd.get('axis')}, position={cmd.get('position')}, relative={cmd.get('relative')}")
               
               # Also check get_movement_commands for backward compatibility
               movement_commands = self._plugin_manager.get_movement_commands(plugin_data)
               
               if movement_commands:
                  logger.info(f"Plugin generated {len(movement_commands)} movement commands from get_movement_commands")
                  all_movement_commands.extend(movement_commands)
               
               if all_movement_commands:
                  logger.info(f"Executing {len(all_movement_commands)} total movement commands")
                  try:
                     success = self._execute_plugin_movement_commands(all_movement_commands)
                     logger.info(f"Movement commands execution result: {success}")
                  except Exception as e:
                     logger.warning(f"Failed to execute plugin movement commands: {e}")
                     import traceback
                     traceback.print_exc()
               else:
                  pass  # No movement commands to execute
            except Exception as e:
               logger.warning(f"Failed to process data with plugins: {e}")
         
         QtCore.QMetaObject.invokeMethod(
               self.live_tab,
               "add_detector_sample_qt_meta",
               QtCore.Qt.ConnectionType.QueuedConnection,
               QtCore.Q_ARG(str, det_id),
               QtCore.Q_ARG(float, float(value)),
               QtCore.Q_ARG(float, float(timestamp)),
               QtCore.Q_ARG(object, gui_meta),
         )
         # stream-save if enabled
         try:
            mc = getattr(self, '_mc_saver', None)
            if mc is not None:
               mc.append_sample(str(det_id), timestamp, float(value), meta=meta)
            else:
               saver = self.stream_savers.get(det_id)
               if saver:
                  saver.append_sample(timestamp, float(value), meta=meta)
         except Exception:
            pass
      except Exception:
         return

   def _on_detector_selection_changed(self, detector_ids: list[str]):
      """Update which detectors are shown in LiveTab based on MultiAxisTab."""
      try:
         wanted = set(detector_ids or [])
         self._selected_detectors_for_display = wanted if wanted else None
      except Exception:
         self._selected_detectors_for_display = None

      try:
         if hasattr(self, 'live_tab') and hasattr(self.live_tab, 'set_selected_detectors'):
            self.live_tab.set_selected_detectors(detector_ids)
      except Exception:
         pass

      # Detector selection affects which hardware the multi-axis scan claims,
      # so re-evaluate the start-button gating (e.g. while a strip chart runs).
      try:
         self._refresh_run_button_states()
      except Exception:
         pass

   def _on_detector_offset_toggled(self, detector_id: str, enabled: bool):
      """Apply per-detector display-offset toggle from MultiAxisTab UI."""
      try:
         applied = 0.0
         if hasattr(self, 'live_tab') and hasattr(self.live_tab, 'set_detector_display_offset_state'):
            applied = float(self.live_tab.set_detector_display_offset_state(detector_id, enabled=bool(enabled), value=None))
         if hasattr(self, 'multi_tab') and hasattr(self.multi_tab, 'set_detector_offset_state'):
            self.multi_tab.set_detector_offset_state(detector_id, enabled=bool(enabled), value=applied)
      except Exception:
         pass

   def _on_detector_offset_value_changed(self, detector_id: str, value: float):
      """Apply manual per-detector display-offset value from MultiAxisTab UI."""
      try:
         applied = float(value)
         if hasattr(self, 'live_tab') and hasattr(self.live_tab, 'set_detector_display_offset_state'):
            applied = float(self.live_tab.set_detector_display_offset_state(detector_id, enabled=None, value=float(value)))
         if hasattr(self, 'multi_tab') and hasattr(self.multi_tab, 'set_detector_offset_state'):
            self.multi_tab.set_detector_offset_state(detector_id, enabled=None, value=applied)
      except Exception:
         pass

   def save_full_experiment(self):
      try:
         default_path = self._project_experiments_dir() / "experiment.json"
      except Exception:
         default_path = Path("experiment.json")
      path, _ = QtWidgets.QFileDialog.getSaveFileName(
         self, "Save Experiment", str(default_path), "Experiment (*.json)"
      )
      if not path:
         return

      # --- Demo experiment ---
      demo_cfg = {
         "mode": self.demo_tab.mode_combo.currentText(),
         "n_timepoints": self.demo_tab.n_timepoints_spin.value(),
         "interval_s": self.demo_tab.interval_spin.value(),
         "z_start": self.demo_tab.z_start_spin.value(),
         "z_end": self.demo_tab.z_end_spin.value(),
         "z_step": self.demo_tab.z_step_spin.value(),
         "output_dir": str(self._resolve_output_dir(self.demo_tab.output_dir_edit.text())),
         "multichannel": self.demo_tab.multichannel_cb.isChecked(),
         # Legacy keys: scaling is defined in config/default_devices.json.
         "det_scale": 1.0,
         "det_offset": 0.0,
      }

      # --- Multi-axis ---
      axes = []
      for cfg in self.multi_tab.get_axis_configs():
         axes.append({
               "axis_type": cfg.axis_type,
               "params": cfg.params
         })

      # Persist selected detectors; semantics: empty list means "all detectors"
      try:
         selected_detectors = self.multi_tab.get_selected_detectors()
      except Exception:
         selected_detectors = []

      data = {
         "demo": demo_cfg,
         "multiaxis": {
            "axes": axes,
            "detectors": selected_detectors,
            "pre_experiment": self.multi_tab.get_sequence_experiment("pre"),
            "post_experiment": self.multi_tab.get_sequence_experiment("post"),
         },
         "output_dir": demo_cfg["output_dir"],
         "devices": {
               "detector_scale": demo_cfg["det_scale"],
               "detector_offset": demo_cfg["det_offset"]
         }
      }
      
      # Add plugin information if available
      if PLUGINS_AVAILABLE and self._plugin_manager:
         try:
            plugin_configs = self._plugin_manager._plugin_configs
            enabled_plugins = [name for name, plugin in self._plugin_manager.get_all_plugins().items() if plugin.enabled]
            
            data["plugins"] = {
               "configs": plugin_configs,
               "enabled": enabled_plugins
            }
         except Exception as e:
            logger.warning(f"Failed to save plugin information: {e}")

      with open(path, "w") as f:
         json.dump(data, f, indent=2)
      self._experiment_filename = Path(path).name
      self._update_window_title()

   def _release_current_devices(self) -> bool:
      """Stop active workers and fully release the current hardware devices."""
      worker_threads = [
         thread for thread in (
            self.orch_thread,
            self.multi_thread,
            self.multiview_thread,
         )
         if thread is not None
      ]

      # Stop running experiments / scans so devices are no longer in use.
      try:
         if self.orch_thread is not None:
            self._stop_experiment()
      except Exception:
         pass
      try:
         if self.multi_thread is not None:
            self._stop_multiaxis()
      except Exception:
         pass
      try:
         if self.multiview_thread is not None:
            self._stop_multiview_scan()
      except Exception:
         pass

      deadline = time.monotonic() + 5.0
      for thread in worker_threads:
         if thread.is_alive():
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
      active_threads = [thread.name for thread in worker_threads if thread.is_alive()]
      if active_threads:
         logger.warning("Hardware reload cancelled; workers still active: %s", active_threads)
         try:
            self.statusBar().showMessage(
               "Hardware reload cancelled: acquisition is still stopping.", 8000
            )
         except Exception:
            pass
         return False

      webcam = self._webcam
      managed_cameras = getattr(self, "cameras", [])
      if webcam is not None and not any(
         webcam is camera for camera in managed_cameras
      ):
         try:
            disconnect = getattr(webcam, "disconnect", None)
            if callable(disconnect):
               disconnect()
         except Exception:
            logger.exception("Could not release the active webcam preview")
            return False
      self._webcam = None

      if not self.device_session.has_devices:
         self.cam = None
         self.cameras = []
         self._update_camera_control_choices()
         self.stage = None
         self.focus = None
         self.light = None
         self.fw = None
         self.det = None
         self.excitation = None
         self.devices_built = False
         self.devices_released = True
         return True

      disconnect_errors = self.device_session.release()

      if disconnect_errors:
         message = "; ".join(disconnect_errors)
         logger.error("Hardware release incomplete: %s", message)
         try:
            self.statusBar().showMessage(f"Hardware reload cancelled: {message}", 10000)
         except Exception:
            pass
         return False

      self.cam = None
      self.cameras = []
      self._update_camera_control_choices()
      self.stage = None
      self.focus = None
      self.light = None
      self.fw = None
      self.det = None
      self.excitation = None
      self.devices_built = False
      self.devices_released = True
      return True

   def _build_devices_now(self) -> bool:
      """Open/initialize all hardware from the active config up front.

      Building devices eagerly (e.g. right after loading a hardware config)
      means a subsequent measurement can start immediately instead of paying
      the connection/initialization cost at run time. Safe to call when devices
      are already built (it is a no-op in that case).

      Returns True if devices are built and ready, False on failure.
      """
      if (
         self.devices_built
         and not self.devices_released
         and self.device_session.has_devices
      ):
         return True
      try:
         if self.device_session.has_devices:
            release_errors = self.device_session.release()
            if release_errors:
               raise RuntimeError(
                  "Could not release the previous device session: "
                  + "; ".join(release_errors)
               )
         bundle = self.device_session.build(self._config_path)
         built_devices = bundle.as_factory_result()
         # Ensure ComPort detectors are in their intended stream mode and
         # surface connection errors to the user.
         try:
            self._set_comport_mode_for_all(built_devices[5])
            self._connect_detector_errors(built_devices[5])
         except Exception:
            cleanup_errors = self.device_session.release()
            if cleanup_errors:
               logger.error("Device cleanup after startup setup failure was incomplete: %s", cleanup_errors)
            raise
         (
            self.cam,
            self.stage,
            self.focus,
            self.light,
            self.fw,
            self.det,
            self.excitation,
         ) = built_devices
         self.cameras = list(bundle.cameras or [self.cam])
         self._update_camera_control_choices()
         self.devices_built = True
         self.devices_released = False
         # Populate available detectors in multi-axis tab immediately so UI
         # dialogs (e.g. Add Axis) can list detectors before any run starts.
         try:
            det_ids = self._detector_ids_for_devices(self.det)
            if det_ids and hasattr(self, 'multi_tab'):
               try:
                  self.multi_tab.set_available_detectors(det_ids)
                  if hasattr(self.multi_tab, 'set_selected_detectors'):
                     self.multi_tab.set_selected_detectors(list(det_ids))
               except Exception:
                  pass
            # Also ensure live tab registers these detectors for display controls.
            try:
               if hasattr(self, 'live_tab') and det_ids:
                  for det_id in det_ids:
                     try:
                        self.live_tab.register_detector(det_id)
                     except Exception:
                        pass
            except Exception:
               pass
         except Exception:
            pass
         return True
      except Exception:
         logger.exception("Failed to build devices from config %s", self._config_path)
         self.devices_built = False
         self.devices_released = not self.device_session.has_devices
         return False

   def load_hardware_config(self):
      """Load a hardware/device config JSON and make it the active config."""
      try:
         default_dir = str(self._project_root_dir() / "config")
      except Exception:
         default_dir = ""

      path, _ = QtWidgets.QFileDialog.getOpenFileName(
         self, "Load Hardware Config", default_dir, "Hardware Config (*.json);;JSON (*.json)"
      )
      if not path:
         return

      try:
         self._activate_hardware_config(path)
      except Exception as exc:
         logger.exception("Could not activate hardware config %s", path)
         QtWidgets.QMessageBox.warning(self, "Load Hardware Config", f"Could not activate {path}:\n{exc}")

   def configure_hardware(self):
      """Edit the active hardware profile with a guided form and reconnect."""
      try:
         config = load_config(self._config_path)
      except Exception as exc:
         QtWidgets.QMessageBox.warning(
            self, "Configure Hardware",
            f"Could not read the active hardware profile:\n{exc}",
         )
         return

      dialog = HardwareConfigDialog(config, self._config_path, self)
      if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
         return

      path = dialog.profile_path()
      try:
         config = dialog.hardware_config()
         from core.config_validation import validate_device_config

         validate_device_config(config)
         if not self._release_current_devices():
            return
         save_config(config, path)
      except Exception as exc:
         restore_message = ""
         if not self.device_session.has_devices:
            if not self._build_devices_now():
               logger.error("Could not restore devices after hardware profile save failed")
               restore_message = "\nThe previous hardware profile could not be reconnected."
         QtWidgets.QMessageBox.warning(
            self, "Configure Hardware",
            f"Could not save the hardware profile:\n{exc}{restore_message}",
         )
         return

      try:
         self._activate_hardware_config(path, devices_released=True)
      except Exception as exc:
         logger.exception("Could not activate configured hardware profile %s", path)
         QtWidgets.QMessageBox.warning(
            self, "Configure Hardware",
            f"The profile was saved, but could not be activated:\n{exc}",
         )

   def _activate_hardware_config(self, path: str, devices_released: bool = False) -> None:
      """Release current hardware, select a profile, and open its devices."""
      if self._sample_rate_setting_active:
         QtWidgets.QMessageBox.warning(
            self,
            "Hardware Configuration",
            "Wait for the ComPort sample-rate change to finish before changing hardware.",
         )
         return
      load_config(path)

      # Close/disconnect any currently-open hardware before switching configs.
      if not devices_released and not self._release_current_devices():
         QtWidgets.QMessageBox.warning(
            self,
            "Hardware Configuration",
            "The current hardware could not be fully released. Stop active runs "
            "and close any other program using its COM ports, then try again.",
         )
         return

      self._config_path = path
      try:
         self._config_filename = Path(path).name  # Update config filename
      except Exception:
         self._config_filename = "config"  # Fallback if path processing fails
      
      # Keep child tabs in sync so new axis dialogs use the selected config.
      try:
         self.multi_tab._config_path = path
      except Exception:
         pass
      try:
         self.multiviewctl_tab._config_path = path
      except Exception:
         pass

      # Update window title with new config filename
      self._update_window_title()

      # Reset the plot legend / registered detectors so stale curves from the
      # previous hardware config do not linger before re-registering below.
      try:
         self.live_tab.clear_detectors()
      except Exception:
         pass

      self._build_devices_in_background(path)

   def _build_devices_in_background(self, path: str) -> None:
      """Construct hardware away from the GUI thread to keep the window responsive."""
      if self._hardware_build_thread is not None and self._hardware_build_thread.is_alive():
         self.statusBar().showMessage("A hardware connection is already in progress.", 5000)
         return

      self.statusBar().showMessage(f"Connecting hardware from {path}…")

      def build() -> None:
         try:
            bundle = self.device_session.build(path)
            self._set_comport_mode_for_all(bundle.detectors)
            self.hardware_config_build_completed.emit(path, bundle, None)
         except Exception as exc:
            cleanup_errors = self.device_session.release()
            if cleanup_errors:
               logger.error(
                  "Device cleanup after configuration build failure was incomplete: %s",
                  cleanup_errors,
               )
            self.hardware_config_build_completed.emit(path, None, exc)

      self._hardware_build_thread = threading.Thread(
         target=build,
         name="hardware-config-build",
         daemon=True,
      )
      self._hardware_build_thread.start()

   @QtCore.pyqtSlot(str, object, object)
   def _on_hardware_config_build_completed(self, path: str, bundle, error) -> None:
      self._hardware_build_thread = None
      startup_build = self._startup_hardware_build
      self._startup_hardware_build = False
      if error is not None:
         self.devices_built = False
         self.devices_released = not self.device_session.has_devices
         logger.error(
            "Could not build devices from hardware config %s: %s", path, error,
            exc_info=(type(error), error, error.__traceback__),
         )
         if startup_build:
            self.statusBar().showMessage(
               "Hardware devices could not be opened; review the application log.", 10000
            )
         else:
            QtWidgets.QMessageBox.warning(
               self, "Hardware Configuration",
               f"Profile saved, but some devices could not be opened:\n{error}\n\n{path}",
            )
            self.statusBar().showMessage(
               f"Hardware config loaded (devices NOT opened): {path}", 10000
            )
         return

      (
         self.cam,
         self.stage,
         self.focus,
         self.light,
         self.fw,
         self.det,
         self.excitation,
      ) = bundle.as_factory_result()
      self.cameras = list(bundle.cameras or [self.cam])
      self._update_camera_control_choices()
      self._connect_detector_errors(self.det)
      self.devices_built = True
      self.devices_released = False

      detector_ids = self._detector_ids_for_devices(self.det)
      if detector_ids and hasattr(self, "multi_tab"):
         try:
            self.multi_tab.set_available_detectors(detector_ids)
            if hasattr(self.multi_tab, "set_selected_detectors"):
               self.multi_tab.set_selected_detectors(list(detector_ids))
         except Exception:
            logger.exception("Could not refresh detector choices after hardware activation")
      if hasattr(self, "live_tab") and detector_ids:
         for detector_id in detector_ids:
            try:
               self.live_tab.register_detector(detector_id)
            except Exception:
               logger.exception(
                  "Could not register detector %s after hardware activation",
                  detector_id,
               )

      if startup_build:
         self.statusBar().showMessage(f"Hardware devices opened: {path}", 5000)
         QtCore.QTimer.singleShot(100, self._reload_visible_panels_after_init)
      else:
         self.statusBar().showMessage(
            f"Hardware config loaded and devices opened: {path}", 5000
         )
         self._reload_hardware_panels()

   def _reload_hardware_panels(self) -> None:
      """Refresh visible hardware panels after a successful profile switch."""
      if (
         (hasattr(self, "stage_control_dock") and self.stage_control_dock.isVisible())
         or (hasattr(self, "z_position_dock") and self.z_position_dock.isVisible())
      ) and hasattr(self, "stage_control_tab") and self.stage_control_tab:
         try:
            self.stage_control_tab.set_stage(self.stage)
            self.stage_control_tab.set_focus(self.focus)
            self.stage_control_tab.set_config_path(self._config_path)
         except Exception:
            logger.exception("Could not reload Stage Control panel")

      if (
         hasattr(self, "stage_calibration_dock")
         and self.stage_calibration_dock.isVisible()
         and hasattr(self, "stage_calibration_tab")
         and self.stage_calibration_tab
      ):
         try:
            self.stage_calibration_tab.set_stage(self.stage)
            self.stage_calibration_tab.set_config_path(self._config_path)
         except Exception:
            logger.exception("Could not reload Stage Calibration panel")

      if (
         hasattr(self, "excitation_control_dock")
         and self.excitation_control_dock.isVisible()
         and hasattr(self, "excitation_control_tab")
         and self.excitation_control_tab
      ):
         try:
            self.excitation_control_tab.set_excitation_devices(self.excitation)
         except Exception:
            logger.exception("Could not reload Excitation Control panel")

   def load_full_experiment(self):
      try:
         default_dir = str(self._project_experiments_dir())
      except Exception:
         default_dir = ""
      path, _ = QtWidgets.QFileDialog.getOpenFileName(
         self, "Load Experiment", default_dir, "Experiment (*.json)"
      )
      if not path:
         return

      # Update experiment filename and window title
      try:
         self._experiment_filename = Path(path).name
      except Exception:
         self._experiment_filename = "experiment"  # Fallback if path processing fails
      self._update_window_title()

      with open(path) as f:
         data = json.load(f)

      # --- Restore Demo tab ---
      demo = data["demo"]
      self.demo_tab.mode_combo.setCurrentText(demo["mode"])
      self.demo_tab.n_timepoints_spin.setValue(demo["n_timepoints"])
      self.demo_tab.interval_spin.setValue(demo["interval_s"])
      self.demo_tab.z_start_spin.setValue(demo["z_start"])
      self.demo_tab.z_end_spin.setValue(demo["z_end"])
      self.demo_tab.z_step_spin.setValue(demo["z_step"])
      self.demo_tab.output_dir_edit.setText(
         str(self._resolve_output_dir(demo.get("output_dir"), coerce_legacy_data_path=True))
      )
      if "multichannel" in demo:
         self.demo_tab.multichannel_cb.setChecked(bool(demo["multichannel"]))
      # det_scale/det_offset are ignored (scaling comes from device config)

      # --- Restore Multi-axis tab ---
      self.multi_tab.axis_list.clear()
      for cfg in data["multiaxis"]["axes"]:
         axis_cfg = AxisConfig(cfg["axis_type"], cfg["params"])
         item = QtWidgets.QListWidgetItem(axis_cfg.label())
         item.setData(QtCore.Qt.ItemDataRole.UserRole, axis_cfg)
         self.multi_tab.axis_list.addItem(item)
      self.multi_tab.set_sequence_experiment(
         "pre",
         (data.get("multiaxis") or {}).get("pre_experiment"),
      )
      self.multi_tab.set_sequence_experiment(
         "post",
         (data.get("multiaxis") or {}).get("post_experiment"),
      )

      # Refresh default x-axis selector based on loaded axes
      try:
         self.multi_tab.refresh_default_xaxis_options()
      except Exception:
         pass

      # Restore detector list + selection from config and experiment
      try:
         cfg = load_config(self._config_path)
         available = self._detector_ids_for_devices() or self._detector_ids_from_config(cfg)

         if available:
            self.multi_tab.set_available_detectors(available)

         selected = []
         try:
            selected = (data.get("multiaxis") or {}).get("detectors") or []
         except Exception:
            selected = []

         # Empty list means "all detectors" (matches run behavior)
         if (not selected) and available:
            selected = list(available)
         else:
            selected = self._expand_detector_selections(selected, available)

         try:
            if hasattr(self.multi_tab, "set_selected_detectors"):
               self.multi_tab.set_selected_detectors(selected)
         except Exception:
            pass

         # Ensure Live display controls exist for selected detectors
         try:
            for det_id in selected:
               self.live_tab.register_detector(det_id)
         except Exception:
            pass
         
         # --- Restore Plugins ---
         if "plugins" in data and PLUGINS_AVAILABLE and self._plugin_manager:
            try:
               plugin_data = data["plugins"]
               plugin_configs = plugin_data.get("configs", {})
               enabled_plugins = plugin_data.get("enabled", [])
               
               # Load plugin configurations
               for plugin_name, config in plugin_configs.items():
                  self._plugin_manager.configure_plugin(plugin_name, config)
               
               # Set enabled state
               for plugin_name in self._plugin_manager.get_all_plugins().keys():
                  if plugin_name in enabled_plugins:
                     self._plugin_manager.enable_plugin(plugin_name)
                  else:
                     self._plugin_manager.disable_plugin(plugin_name)
               
               logger.info(f"Restored {len(enabled_plugins)} plugins from experiment")
            except Exception as e:
               logger.warning(f"Failed to restore plugin information: {e}")
      except Exception:
         pass
   def _save_layout(self, kind: str = "default", notify: bool = False) -> None:
      """Save window geometry and dock layout to settings."""
      try:
         settings = self._settings()
         g_key, s_key = self._layout_keys(kind)
         settings.setValue(g_key, self.saveGeometry())
         settings.setValue(s_key, self.saveState())

         # Back-compat: keep writing legacy keys too so older versions can read it.
         if kind == "default":
            try:
               lg_key, ls_key = self._layout_keys("legacy")
               settings.setValue(lg_key, settings.value(g_key))
               settings.setValue(ls_key, settings.value(s_key))
            except Exception:
               pass
      except Exception:
         return

      if notify:
         try:
            QtWidgets.QMessageBox.information(self, "Layout", "Default layout saved.")
         except Exception:
            pass

   def load_full_experiment_from_file(self, path: str):
      """Load experiment settings from a JSON file without showing a dialog.

      Used when the path is supplied on the command line.
      """
      try:
         with open(path) as f:
            data = json.load(f)
      except Exception as exc:
         QtWidgets.QMessageBox.warning(self, "Load Experiment", f"Could not read {path}:\n{exc}")
         return

      # Update experiment filename and window title
      try:
         self._experiment_filename = Path(path).name
      except Exception:
         self._experiment_filename = "experiment"  # Fallback if path processing fails
      self._update_window_title()

      # Reuse the same restore logic as the interactive dialog.
      # Patch a minimal file-dialog-free path by borrowing the body of
      # load_full_experiment after the file-open step.
      try:
         demo = data["demo"]
         self.demo_tab.mode_combo.setCurrentText(demo["mode"])
         self.demo_tab.n_timepoints_spin.setValue(demo["n_timepoints"])
         self.demo_tab.interval_spin.setValue(demo["interval_s"])
         self.demo_tab.z_start_spin.setValue(demo["z_start"])
         self.demo_tab.z_end_spin.setValue(demo["z_end"])
         self.demo_tab.z_step_spin.setValue(demo["z_step"])
         self.demo_tab.output_dir_edit.setText(
            str(self._resolve_output_dir(demo.get("output_dir"), coerce_legacy_data_path=True))
         )
         if "multichannel" in demo:
            self.demo_tab.multichannel_cb.setChecked(bool(demo["multichannel"]))
         # det_scale/det_offset are ignored (scaling comes from device config)
      except Exception:
         pass

      try:
         self.multi_tab.axis_list.clear()
         for cfg in data["multiaxis"]["axes"]:
            axis_cfg = AxisConfig(cfg["axis_type"], cfg["params"])
            item = QtWidgets.QListWidgetItem(axis_cfg.label())
            item.setData(QtCore.Qt.ItemDataRole.UserRole, axis_cfg)
            self.multi_tab.axis_list.addItem(item)
         self.multi_tab.set_sequence_experiment(
            "pre",
            (data.get("multiaxis") or {}).get("pre_experiment"),
         )
         self.multi_tab.set_sequence_experiment(
            "post",
            (data.get("multiaxis") or {}).get("post_experiment"),
         )
         try:
            self.multi_tab.refresh_default_xaxis_options()
         except Exception:
            pass
      except Exception:
         pass

      try:
         cfg = load_config(self._config_path)
         available = self._detector_ids_for_devices() or self._detector_ids_from_config(cfg)
         if available:
            self.multi_tab.set_available_detectors(available)
         selected = (data.get("multiaxis") or {}).get("detectors") or []
         if (not selected) and available:
            selected = list(available)
         else:
            selected = self._expand_detector_selections(selected, available)
         if hasattr(self.multi_tab, "set_selected_detectors"):
            self.multi_tab.set_selected_detectors(selected)
         for det_id in selected:
            self.live_tab.register_detector(det_id)
      except Exception:
         pass

   def _load_layout(self, kind: str = "default") -> bool:
      """Restore window geometry and dock layout from settings.

      Returns True if a saved layout was found and applied.
      """
      settings = self._settings()

      # Migration: if this is a newer build looking for "default" and only legacy keys exist,
      # promote legacy to default exactly once.
      if kind == "default":
         try:
            dg_key, ds_key = self._layout_keys("default")
            lg_key, ls_key = self._layout_keys("legacy")
            if (settings.value(dg_key) is None and settings.value(ds_key) is None) and (
               settings.value(lg_key) is not None or settings.value(ls_key) is not None
            ):
               if settings.value(lg_key) is not None:
                  settings.setValue(dg_key, settings.value(lg_key))
               if settings.value(ls_key) is not None:
                  settings.setValue(ds_key, settings.value(ls_key))
         except Exception:
            pass

      g_key, s_key = self._layout_keys(kind)
      geometry = settings.value(g_key)
      window_state = settings.value(s_key)

      applied = False
      try:
         if geometry is not None:
            self.restoreGeometry(geometry)
            applied = True
      except Exception:
         pass
      try:
         if window_state is not None:
            self.restoreState(window_state)
            applied = True
      except Exception:
         pass

      # After restoring state, update View menu checkmarks to match.
      self._sync_view_menu_checks()
      return applied

def main():
   import argparse
   # Initialize logging as early as possible (before Qt starts).
   try:
      try:
         from utils.logging_setup import setup_app_logging
      except Exception:
         pkg_root = Path(__file__).resolve().parents[1]
         if str(pkg_root) not in sys.path:
            sys.path.insert(0, str(pkg_root))
         from utils.logging_setup import setup_app_logging

      _, log_file = setup_app_logging(app_name="microscope_controller")
      try:
         logger.info("GUI starting (log=%s)", log_file)
      except Exception:
         pass
   except Exception:
      # Logging must never prevent the GUI from launching.
      pass

   parser = argparse.ArgumentParser(description="Microscope Controller GUI")
   parser.add_argument(
      "--config", "-c",
      default="config/default_devices.json",
      metavar="CONFIG_JSON",
      help="Path to the device config JSON file (default: config/default_devices.json)",
   )
   parser.add_argument(
      "--experiment", "-e",
      default=None,
      metavar="EXPERIMENT_JSON",
      help="Path to an experiment JSON file to load on startup (optional)",
   )
   # parse_known_args so Qt's own argv flags don't cause errors
   args, _ = parser.parse_known_args()

   app = QtWidgets.QApplication(sys.argv)
   win = MainWindow(config_path=args.config)
   win.resize(1400, 900)
   win.show()

   # Load experiment after window is shown so all widgets are ready
   if args.experiment:
      from pathlib import Path as _Path
      exp_path = str(_Path(args.experiment).resolve())
      QtCore.QTimer.singleShot(200, lambda: win.load_full_experiment_from_file(exp_path))

   sys.exit(app.exec())


if __name__ == "__main__":
   main()