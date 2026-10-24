import time
from datetime import datetime
from pathlib import Path
import numpy as np
from collections import deque
from PyQt6 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg

from .camera_panel import CameraPanel
from .plot_panel import PlotPanel
from .detector_image_panel import DetectorImagePanel
from .detector_control_panel import DetectorControlPanel

<<<<<<< HEAD
multichannel_h5 = None
_multichannel_h5_loaded = False


def _load_multichannel_h5():
    global multichannel_h5, _multichannel_h5_loaded
    if not _multichannel_h5_loaded:
        _multichannel_h5_loaded = True
        try:
            from utils import multichannel_h5 as h5_helpers
        except ImportError:
            multichannel_h5 = None
        else:
            multichannel_h5 = h5_helpers
    return multichannel_h5
=======
try:
    from utils import multichannel_h5
except ImportError:
    multichannel_h5 = None  # type: ignore
try:
    from utils import measurement_loader
except ImportError:
    measurement_loader = None  # type: ignore
>>>>>>> 5831a8b (multiput improvement of uis)


class LiveTab(QtWidgets.QWidget):
    hover_info = QtCore.pyqtSignal(str)
    view_changed = QtCore.pyqtSignal(str)
    # emitted when user toggles streaming for a detector: (detector_id, enabled)
    stream_toggled = QtCore.pyqtSignal(str, bool)
    # emitted to post a message to the main window status bar: (message, timeout_ms)
    status_message = QtCore.pyqtSignal(str, int)
    # emitted when plugins generate movement commands: (list of command dicts)
    plugin_movement_commands = QtCore.pyqtSignal(list)

    def __init__(self, parent=None):
        super().__init__(parent)

        # per-detector moving window buffers
        self._window_size = 200
        self._strip_window_seconds = 30.0
        # Strip-chart should normally follow the newest samples as a moving window.
        self._follow_strip_x_window = True
        self._strip_chart_running = False
        self._strip_chart_frozen_end: float | None = None
        # Multi-axis scans always auto-fit the x-axis to show the full scan span.
        self._follow_multiaxis_x_window = True
        self._detector_buffers: dict[str, deque] = {}
        self._detector_times: dict[str, deque] = {}
        self._detector_curves: dict[str, pg.PlotDataItem] = {}
        self._temperature_buffers: dict[str, deque] = {}
        self._temperature_times: dict[str, deque] = {}
        self._temperature_curves: dict[str, pg.PlotDataItem] = {}
        self._syncing_temp_range = False
        self._resistance_buffers: dict[str, deque] = {}
        self._resistance_times: dict[str, deque] = {}
        self._resistance_curves: dict[str, pg.PlotDataItem] = {}
        self._syncing_res_range = False

        # Tracks whether the shared plot is currently being used for strip-chart
        # or for multi-axis numeric plotting.
        self._plot_mode: str = "strip"  # "strip" | "multiaxis"
        self._t0 = time.time()
        
        # Selection filter (None => show all)
        self._selected_detectors_filter: set[str] | None = None
        
        # Keep references to per-detector controls so other UI parts can drive them.
        self._detector_show_cbs: dict[str, QtWidgets.QCheckBox] = {}
        self._detector_visibility_state: dict[str, bool] = {}
        self._detector_stream_cbs: dict[str, QtWidgets.QCheckBox] = {}
        self._detector_offset_cbs: dict[str, QtWidgets.QCheckBox] = {}
        self._detector_offset_spins: dict[str, QtWidgets.QDoubleSpinBox] = {}
        self._detector_offset_value_labels: dict[str, QtWidgets.QLabel] = {}
        self._detector_display_offsets: dict[str, float] = {}
        self._detector_display_recent: dict[str, deque] = {}
        self._detector_control_rows: dict[str, QtWidgets.QWidget] = {}
        self._detector_labels: dict[str, QtWidgets.QLabel] = {}
        self._temp_legend: pg.LegendItem | None = None
        self._res_axis = None
        self._temp_axis_visible = True
        self._res_axis_visible = True

        # per-detector image views for heatmaps (created in _build_ui)
        self._detector_image_views: dict[str, pg.ImageView] = {}
        # cached last-rendered 2D heatmap per detector (for overlay)
        self._detector_last_images: dict[str, np.ndarray] = {}
        self.detector_images_container = None
        self.detector_images_layout = None

        # per-detector multi-axis data: det_id -> list[(state, value)]
        self.multi_coords: dict[str, list[tuple[dict, float]]] = {}

        # Thread-safe queue: worker thread appends here, GUI timer drains it.
        # deque.append / popleft are GIL-atomic — no lock needed.
        self._multiaxis_queue: deque = deque()

        # tracked Z values for z-slider (avoids O(n²) re-scan on every sample)
        self._z_values_set: set = set()
        self._z_values: list = []

        # multi-axis rendering throttle
        self._multi_dirty = False
        self._last_multi_render = 0.0

        # image display level state
        self._levels = (None, None)  # (min, max) or (None,None) for auto

        # view mode: "camera" or "detector"
        self.view_mode = "camera"

        # Remember last-used layout-preference for the Load dialog
        # True  → keep current layout, False → use data layout
        self._load_keep_layout: bool = True

        # Loaded-source replay context (highest priority replay source).
        self._loaded_replay_channels: dict[str, np.ndarray] | None = None
        self._loaded_replay_label: str | None = None
        self._loaded_replay_paths: list[str] = []

        # Playback state for animated replay.
        self._replay_timer: QtCore.QTimer | None = None
        self._replay_channels: dict[str, np.ndarray] | None = None
        self._replay_source_label: str | None = None
        self._replay_speed: float = 1.0
        self._replay_running: bool = False
        self._replay_paused_elapsed: float = 0.0
        self._replay_start_wall: float = 0.0
        self._replay_min_ts: float = 0.0
        self._replay_max_ts: float = 0.0
        self._replay_last_percent: int = -1

        self._build_ui()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        # Toggle between camera and detector view
        toggle_layout = QtWidgets.QHBoxLayout()
        self.camera_btn = QtWidgets.QPushButton("Show Camera")
        self.detector_btn = QtWidgets.QPushButton("Show Detector")
        self.camera_btn.setCheckable(True)
        self.detector_btn.setCheckable(True)
        self.camera_btn.setChecked(True)
        toggle_layout.addWidget(self.camera_btn)
        toggle_layout.addWidget(self.detector_btn)

        # "Load Data" tool-button with a drop-down for the layout preference.
        # Using QToolButton lets us attach a small menu arrow without a second widget.
        self.load_btn = QtWidgets.QToolButton()
        self.load_btn.setText("Load Data")
        self.load_btn.setToolButtonStyle(
            QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly
        )
        self.load_btn.setPopupMode(
            QtWidgets.QToolButton.ToolButtonPopupMode.MenuButtonPopup
        )
        load_menu = QtWidgets.QMenu(self.load_btn)
        self._load_data_action = load_menu.addAction("Load Data…")
        self._load_data_action.setShortcut("Ctrl+O")
        load_menu.addSeparator()
        self.keep_layout_action = load_menu.addAction("Keep Current Layout When Loading")
        self.keep_layout_action.setCheckable(True)
        self.keep_layout_action.setChecked(self._load_keep_layout)
        self.keep_layout_action.setToolTip(
            "When checked, the current view mode, X axis, Z slice, draw-lines\n"
            "and window size are preserved after loading data.\n"
            "When unchecked, the layout is inferred from the loaded data."
        )
        self.load_btn.setMenu(load_menu)
        toggle_layout.addWidget(self.load_btn)

        # Export heatmap button
        self.export_heatmap_btn = QtWidgets.QPushButton("Export Heatmap")
        toggle_layout.addWidget(self.export_heatmap_btn)

        # Export plot data button
        self.export_plot_btn = QtWidgets.QPushButton("Export Plot Data")
        toggle_layout.addWidget(self.export_plot_btn)
        layout.addLayout(toggle_layout)

        self.camera_btn.clicked.connect(self._set_camera_view)
        self.detector_btn.clicked.connect(self._set_detector_view)
        self.load_btn.clicked.connect(self._on_load_data)
        self._load_data_action.triggered.connect(self._on_load_data)
        self.keep_layout_action.toggled.connect(self._on_keep_layout_toggled)
        self.export_heatmap_btn.clicked.connect(self._on_export_heatmap)
        self.export_plot_btn.clicked.connect(self._on_export_plot_data)

        # Camera panel (ImageView)
        self.camera_panel = CameraPanel()
        self.image_view = self.camera_panel.image_view
        self._camera_has_frame = False
        # connect hover events
        try:
            self.image_view.scene.sigMouseMoved.connect(self._on_image_mouse_move)
        except Exception:
            try:
                self.image_view.getView().scene.sigMouseMoved.connect(self._on_image_mouse_move)
            except Exception:
                pass
        layout.addWidget(self.camera_panel, 3)

        # Detector images panel (per-detector heatmaps)
        self.detector_image_panel = DetectorImagePanel()
        # expose inner container and layout for backward compatibility
        self.detector_images_container = self.detector_image_panel.container
        self.detector_images_layout = self.detector_image_panel.layout
        layout.addWidget(self.detector_image_panel, 3)
        self.detector_image_panel.hide()

        # when user toggles overlay, refresh composite from cached images
        try:
            self.detector_image_panel.overlay_toggled.connect(self._update_false_color_overlay)
        except Exception:
            pass

        # when user changes overlay mapping/settings, refresh composite
        try:
            self.detector_image_panel.overlay_settings_changed.connect(self._update_false_color_overlay)
        except Exception:
            pass

        # when user changes overlay mapping (R/G/B selectors), refresh overlay
        try:
            self.detector_image_panel.overlay_settings_changed.connect(self._update_false_color_overlay)
        except Exception:
            pass

        # Z slider for 3D detector volumes
        z_layout = QtWidgets.QHBoxLayout()
        z_layout.addWidget(QtWidgets.QLabel("Z slice:"))
        self.z_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.z_slider.setMinimum(0)
        self.z_slider.setMaximum(0)
        self.z_slider.setValue(0)
        self.z_slider.valueChanged.connect(self._update_multiaxis_visualization)
        z_layout.addWidget(self.z_slider)
        layout.addLayout(z_layout)

        # Plot panel (1D detector plot)
        self.plot_panel = PlotPanel()
        self.plot_widget = self.plot_panel.plot_widget
        self.plot_curve = self.plot_widget.plot([], [])
        self.plot_widget.setLabel("left", "Detector", units="a.u.")
        self.plot_widget.setLabel("bottom", "Time / Coord", units="a.u.")
        self.plot_widget.setLabel("right", "Temperature", units="raw")
        self.plot_widget.addLegend(offset=(10, 10))
        # Hide the legend initially; it is visually noisy when no curves exist.
        # We'll show it lazily once a named curve is added.
        try:
            self._set_legend_visible(False)
        except Exception:
            pass
        # Disable pyqtgraph's built-in export dialog/menu so all exports go
        # through our Save dialog flow with explicit folder+filename choice.
        try:
            self.plot_widget.setMenuEnabled(False)
        except Exception:
            pass
        # Right-click menu on plot area for quick data export.
        try:
            self.plot_widget.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
            self.plot_widget.customContextMenuRequested.connect(self._show_plot_context_menu)
        except Exception:
            pass
        try:
            self.plot_widget.viewport().installEventFilter(self)
        except Exception:
            pass

        # Right-side Y axis for temperature traces.
        self._temp_viewbox = pg.ViewBox(enableMouse=False)
        self._res_viewbox = pg.ViewBox(enableMouse=False)
        try:
            self.plot_widget.scene().addItem(self._temp_viewbox)
            self.plot_widget.scene().addItem(self._res_viewbox)
            plot_item = self.plot_widget.getPlotItem()
            plot_item.showAxis("right")
            plot_item.getAxis("right").setLabel("Temperature", units="raw")
            plot_item.getAxis("right").linkToView(self._temp_viewbox)
            self._temp_viewbox.setXLink(plot_item.vb)
            self._temp_viewbox.enableAutoRange(axis=pg.ViewBox.YAxis, enable=False)

            self._res_axis = pg.AxisItem("right")
            self._res_axis.setLabel("Resistance", units="Ohm")
            try:
                plot_item.layout.addItem(self._res_axis, 2, 3)
            except Exception:
                pass
            self._res_axis.linkToView(self._res_viewbox)
            self._res_viewbox.setXLink(plot_item.vb)
            self._res_viewbox.enableAutoRange(axis=pg.ViewBox.YAxis, enable=False)

            plot_item.vb.sigResized.connect(self._sync_temperature_viewbox)
            self._sync_temperature_viewbox()
            self._ensure_temperature_legend()
            # Only show temperature in multiaxis mode, not in strip-chart mode
            if getattr(self, "_plot_mode", "strip") == "multiaxis":
                self._set_temperature_axis_visible(True)
            else:
                self._set_temperature_axis_visible(False)
            self._set_resistance_axis_visible(True)
        except Exception:
            pass
        # Color palette for detector curves (cycles for >8 detectors)
        self._det_colors = [
            (86, 180, 233),   # sky blue
            (230, 159, 0),    # orange
            (0, 158, 115),    # green
            (240, 228, 66),   # yellow
            (213, 94, 0),     # vermillion
            (204, 121, 167),  # pink/purple
            (0, 114, 178),    # blue
            (255, 255, 255),  # white
        ]
        self._det_color_idx = 0
        # X-axis selector for multi-axis plots + line toggle
        xsel_layout = QtWidgets.QHBoxLayout()
        xsel_layout.addWidget(QtWidgets.QLabel("X Axis:"))
        self.xaxis_combo = QtWidgets.QComboBox()
        self.xaxis_combo.addItem("Index")
        self.xaxis_combo.currentTextChanged.connect(self._update_plot)
        xsel_layout.addWidget(self.xaxis_combo)
        xsel_layout.addSpacing(12)
        self.draw_lines_cb = QtWidgets.QCheckBox("Lines")
        self.draw_lines_cb.setChecked(True)
        self.draw_lines_cb.toggled.connect(self._on_draw_lines_toggled)
        xsel_layout.addWidget(self.draw_lines_cb)
        xsel_layout.addStretch(1)
        layout.addLayout(xsel_layout)
        self._draw_lines: bool = True

        # Preferred x-axis to select after the next refresh of available axes.
        # This is used to apply the Multi-Axis tab's "Default X Axis" to the
        # Live plot when a run starts.
        self._preferred_plot_xaxis: str | None = None

        # When True, the Strip Chart owns the Live plot (it is actively running)
        # and a concurrently-started multi-axis scan must NOT take over the plot
        # mode / x-axis label. The heatmap + detector images still update.
        self._strip_owns_plot: bool = False

        layout.addWidget(self.plot_panel, 1)

        # Per-detector controls (visibility + streaming)
        self.detector_control_panel = DetectorControlPanel()
        # expose group and layout for backward compatibility
        self.detector_group = self.detector_control_panel.group
        self.detector_controls_layout = self.detector_control_panel.vlayout
        layout.addWidget(self.detector_control_panel, 0)

        # Controls: moving-window size
        ctl_layout = QtWidgets.QHBoxLayout()
        ctl_layout.addWidget(QtWidgets.QLabel("Window size:"))
        self.window_spin = QtWidgets.QSpinBox()
        self.window_spin.setMinimum(10)
        self.window_spin.setMaximum(10000)
        self.window_spin.setValue(self._window_size)
        self.window_spin.valueChanged.connect(self.set_window_size)
        ctl_layout.addWidget(self.window_spin)
        
        # Intensity limit controls
        ctl_layout.addWidget(QtWidgets.QLabel("Min:"))
        self.level_min_spin = QtWidgets.QDoubleSpinBox()
        self.level_min_spin.setRange(-1e12, 1e12)
        self.level_min_spin.setDecimals(2)
        self.level_min_spin.setSingleStep(0.1)
        self.level_min_spin.setValue(0.0)
        self.level_min_spin.setSpecialValueText("Auto")
        self.level_min_spin.valueChanged.connect(self._on_level_min_changed)
        ctl_layout.addWidget(self.level_min_spin)
        
        ctl_layout.addWidget(QtWidgets.QLabel("Max:"))
        self.level_max_spin = QtWidgets.QDoubleSpinBox()
        self.level_max_spin.setRange(-1e12, 1e12)
        self.level_max_spin.setDecimals(2)
        self.level_max_spin.setSingleStep(0.1)
        self.level_max_spin.setValue(0.0)
        self.level_max_spin.setSpecialValueText("Auto")
        self.level_max_spin.valueChanged.connect(self._on_level_max_changed)
        ctl_layout.addWidget(self.level_max_spin)
        
        layout.addLayout(ctl_layout)

        # keyboard shortcuts for levels
        QtGui.QShortcut(QtGui.QKeySequence("Ctrl++"), self, activated=self.increase_upper)
        QtGui.QShortcut(QtGui.QKeySequence("Ctrl+-"), self, activated=self.decrease_upper)
        QtGui.QShortcut(QtGui.QKeySequence("Ctrl+_"), self, activated=self.decrease_lower)
        QtGui.QShortcut(QtGui.QKeySequence("Ctrl+0"), self, activated=self.reset_levels)

        self.plot_timer = QtCore.QTimer(self)
        self.plot_timer.timeout.connect(self._update_plot)
        self.plot_timer.start(100)

    def _set_legend_visible(self, visible: bool) -> None:
        """Show/hide the plot legend.

        The legend is created up-front, but we keep it hidden until at least
        one named curve exists.
        """
        plot_item = None
        try:
            plot_item = self.plot_widget.getPlotItem()
        except Exception:
            try:
                plot_item = getattr(self.plot_widget, "plotItem", None)
            except Exception:
                plot_item = None

        if plot_item is None:
            return

        leg = None
        try:
            leg = getattr(plot_item, "legend", None)
        except Exception:
            leg = None

        if visible:
            if leg is None:
                try:
                    plot_item.addLegend(offset=(10, 10))
                except Exception:
                    try:
                        self.plot_widget.addLegend(offset=(10, 10))
                    except Exception:
                        pass
                try:
                    leg = getattr(plot_item, "legend", None)
                except Exception:
                    leg = None
            try:
                if leg is not None:
                    leg.show()
            except Exception:
                pass
        else:
            try:
                if leg is not None:
                    leg.hide()
            except Exception:
                pass

    def _clear_plot_and_legend(self) -> None:
        """Clear plot items and reset legend entries without duplicating legends."""
        # Prefer operating on the PlotItem directly; PlotWidget forwards attributes
        # but legend handling differs across pyqtgraph versions.
        plot_item = None
        try:
            plot_item = self.plot_widget.getPlotItem()
        except Exception:
            try:
                plot_item = getattr(self.plot_widget, "plotItem", None)
            except Exception:
                plot_item = None

        # Clear plot items
        try:
            self.plot_widget.clear()
        except Exception:
            try:
                if plot_item is not None:
                    plot_item.clear()
            except Exception:
                pass

        # Right-axis temperature items are not owned by PlotWidget.clear().
        try:
            self._temp_viewbox.clear()
        except Exception:
            pass
        try:
            self._res_viewbox.clear()
        except Exception:
            pass

        # Robust legend reset: pyqtgraph legends can accumulate if a previous one
        # isn't fully removed (they are GraphicsItems attached to the ViewBox).
        # Remove *all* LegendItem instances we can find, then recreate exactly one.
        try:
            if plot_item is not None:
                vb = getattr(plot_item, "vb", None)

                legends: list[object] = []
                try:
                    if vb is not None:
                        # addedItems is where ViewBox tracks items explicitly added
                        for it in list(getattr(vb, "addedItems", []) or []):
                            try:
                                if isinstance(it, pg.LegendItem):
                                    legends.append(it)
                            except Exception:
                                pass
                        # childItems can include anchored widgets/items
                        for it in list(getattr(vb, "childItems", lambda: [])() or []):
                            try:
                                if isinstance(it, pg.LegendItem):
                                    legends.append(it)
                            except Exception:
                                pass
                except Exception:
                    pass

                # Include the PlotItem.legend reference (if any)
                try:
                    leg0 = getattr(plot_item, "legend", None)
                    if leg0 is not None:
                        legends.append(leg0)
                except Exception:
                    pass

                # De-duplicate by object id
                uniq: dict[int, object] = {}
                for legend_item in legends:
                    try:
                        uniq[id(legend_item)] = legend_item
                    except Exception:
                        pass

                for leg in uniq.values():
                    try:
                        if vb is not None and hasattr(vb, "removeItem"):
                            vb.removeItem(leg)
                    except Exception:
                        pass
                    try:
                        sc = leg.scene()
                        if sc is not None:
                            sc.removeItem(leg)
                    except Exception:
                        pass
                    try:
                        # fully detach in case it's still parented somewhere
                        if hasattr(leg, "setParentItem"):
                            leg.setParentItem(None)
                    except Exception:
                        pass

                try:
                    plot_item.legend = None
                except Exception:
                    pass

                try:
                    plot_item.addLegend(offset=(10, 10))
                except Exception:
                    self.plot_widget.addLegend(offset=(10, 10))
            else:
                self.plot_widget.addLegend(offset=(10, 10))
        except Exception:
            pass

        # After a clear/reset there are no curves; keep legend hidden.
        try:
            self._set_legend_visible(False)
        except Exception:
            pass

    # -----------------------------
    # Export heatmap
    # -----------------------------
    def _suggest_heatmap_export_path(self) -> Path:
        """Return default export path: data/heatmap_<timestamp>.tif."""
        # Prefer repository root (two levels above this file: gui/tabs/ -> repo)
        try:
            repo_root = Path(__file__).resolve().parents[2]
        except Exception:
            repo_root = Path.cwd()
        out_dir = repo_root / "data"
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return out_dir / f"heatmap_{ts}.tif"

    def _get_current_heatmap_array(self) -> np.ndarray | None:
        """Choose a heatmap array to export.

        Priority:
        - If overlay view is enabled and has an image: export overlay RGB.
        - Else export the first visible detector's last 2D heatmap.
        - Else fall back to the main image_view image (if any).
        """
        # 1) overlay RGB
        try:
            if getattr(self, 'detector_image_panel', None) and self.detector_image_panel.overlay_enabled():
                item = self.detector_image_panel.overlay_view.getImageItem()
                arr = getattr(item, "image", None)
                if arr is not None:
                    a = np.asarray(arr)
                    if a.ndim == 3 and a.shape[2] in (3, 4):
                        return a[:, :, :3]
        except Exception:
            pass

        # 2) cached last 2D heatmaps
        try:
            for det_id in sorted(self._detector_last_images.keys()):
                if not self._is_detector_visible(det_id):
                    continue
                a = np.asarray(self._detector_last_images.get(det_id))
                if a.ndim == 2:
                    return a
        except Exception:
            pass

        # 3) fall back to main image view
        try:
            item = self.image_view.getImageItem()
            arr = getattr(item, "image", None)
            if arr is None:
                return None
            a = np.asarray(arr)
            if a.ndim in (2, 3):
                return a
        except Exception:
            return None

        return None

    def _on_export_heatmap(self):
        data = self._get_current_heatmap_array()
        if data is None:
            QtWidgets.QMessageBox.information(self, "Export Heatmap", "No heatmap image is available to export yet.")
            return

        default_path = self._suggest_heatmap_export_path()
        path, selected_filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Heatmap",
            str(default_path),
            "TIFF (*.tif *.tiff);;CSV (*.csv);;HDF5 (*.h5 *.hdf5);;Image (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
        )
        if not path:
            return

        out_path = Path(path)

        # Infer extension from selected filter when user did not type one.
        suffix = out_path.suffix.lower()
        if not suffix:
            sf = (selected_filter or "").lower()
            if "csv" in sf:
                out_path = out_path.with_suffix(".csv")
            elif "hdf5" in sf:
                out_path = out_path.with_suffix(".h5")
            elif "image" in sf:
                out_path = out_path.with_suffix(".png")
            else:
                out_path = out_path.with_suffix(".tif")
        suffix = out_path.suffix.lower()

        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

        arr = np.asarray(data)

        # CSV export: preserve numeric data in tabular form.
        if suffix == ".csv":
            try:
                if arr.ndim == 2:
                    np.savetxt(str(out_path), arr, delimiter=",")
                elif arr.ndim == 3:
                    h, w, c = arr.shape
                    flat = arr.reshape(h * w, c)
                    header = ",".join([f"ch{i}" for i in range(c)])
                    np.savetxt(str(out_path), flat, delimiter=",", header=header, comments="")
                else:
                    np.savetxt(str(out_path), arr.reshape(-1), delimiter=",")
                return
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Export Heatmap", f"Failed to write CSV.\n\nError: {e}")
                return

        # HDF5 export: keep full array fidelity.
        if suffix in (".h5", ".hdf5"):
            try:
                import h5py

                with h5py.File(str(out_path), "w") as f:
                    f.create_dataset("heatmap", data=arr)
                    try:
                        f.attrs["shape"] = list(arr.shape)
                        f.attrs["dtype"] = str(arr.dtype)
                    except Exception:
                        pass
                return
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Export Heatmap", f"Failed to write HDF5.\n\nError: {e}")
                return

        # TIFF export: prefer tifffile (supports float arrays + RGB).
        if suffix in (".tif", ".tiff"):
            try:
                import tifffile  # type: ignore

                if arr.dtype == np.float64:
                    arr = arr.astype(np.float32, copy=False)
                tifffile.imwrite(str(out_path), arr)
                return
            except Exception as e:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Export Heatmap",
                    "Failed to write TIFF.\n\n"
                    "Tip: install 'tifffile' (pip install tifffile) for robust TIFF export.\n\n"
                    f"Error: {e}",
                )
                return

        # Other image exports (png/jpg/bmp) via QImage.
        try:
            if arr.ndim == 2:
                # Normalize scalar heatmap to 8-bit grayscale.
                arrf = np.asarray(arr, dtype=np.float32)
                finite = np.isfinite(arrf)
                if np.any(finite):
                    vmin = float(np.nanmin(arrf[finite]))
                    vmax = float(np.nanmax(arrf[finite]))
                    if np.isfinite(vmin) and np.isfinite(vmax) and vmax > vmin:
                        arr8 = ((arrf - vmin) / (vmax - vmin) * 255.0).clip(0, 255).astype(np.uint8)
                    else:
                        arr8 = np.zeros(arrf.shape, dtype=np.uint8)
                else:
                    arr8 = np.zeros(arrf.shape, dtype=np.uint8)
                h, w = arr8.shape
                qimg = QtGui.QImage(arr8.data, w, h, w, QtGui.QImage.Format.Format_Grayscale8).copy()
            elif arr.ndim == 3 and arr.shape[2] >= 3:
                rgb = arr[:, :, :3]
                if rgb.dtype != np.uint8:
                    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
                h, w, _ = rgb.shape
                qimg = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888).copy()
            else:
                raise ValueError("Unsupported array shape for image export")

            if not qimg.save(str(out_path)):
                raise RuntimeError("QImage save returned false")
        except Exception as e:
            QtWidgets.QMessageBox.warning(
                self,
                "Export Heatmap",
                "Failed to write image file.\n\n"
                f"Error: {e}",
            )

    def _suggest_plot_export_path(self) -> Path:
        """Return default plot-data export path: data/plotdata_<timestamp>.csv."""
        try:
            repo_root = Path(__file__).resolve().parents[2]
        except Exception:
            repo_root = Path.cwd()
        out_dir = repo_root / "data"
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return out_dir / f"plotdata_{ts}.csv"

    def _collect_plot_series(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """Collect visible plot curves as (name, x, y)."""
        out: list[tuple[str, np.ndarray, np.ndarray]] = []
        try:
            items = self.plot_widget.listDataItems()
        except Exception:
            items = []

        for i, item in enumerate(items):
            try:
                if hasattr(item, "isVisible") and (not item.isVisible()):
                    continue
            except Exception:
                pass

            x_data = getattr(item, "xData", None)
            y_data = getattr(item, "yData", None)
            if x_data is None or y_data is None:
                try:
                    x_data, y_data = item.getData()
                except Exception:
                    continue
            if x_data is None or y_data is None:
                continue

            x = np.asarray(x_data)
            y = np.asarray(y_data)
            if x.size == 0 or y.size == 0:
                continue

            n = min(int(x.size), int(y.size))
            x = np.asarray(x[:n], dtype=float)
            y = np.asarray(y[:n], dtype=float)
            mask = np.isfinite(x) & np.isfinite(y)
            x = x[mask]
            y = y[mask]
            if x.size == 0:
                continue

            name = "curve"
            try:
                nm = item.name()
                if nm:
                    name = str(nm)
            except Exception:
                pass
            if not name:
                name = f"curve_{i + 1}"
            out.append((name, x, y))

        return out

    def _on_export_plot_data(self):
        series = self._collect_plot_series()
        if not series:
            QtWidgets.QMessageBox.information(self, "Export Plot Data", "No plot data is available to export.")
            return

        default_path = self._suggest_plot_export_path()
        path, selected_filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Plot Data",
            str(default_path),
            "CSV (*.csv);;HDF5 (*.h5 *.hdf5)",
        )
        if not path:
            return

        out_path = Path(path)
        if not out_path.suffix:
            sf = (selected_filter or "").lower()
            if "hdf5" in sf:
                out_path = out_path.with_suffix(".h5")
            else:
                out_path = out_path.with_suffix(".csv")

        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

        suffix = out_path.suffix.lower()
        if suffix == ".csv":
            try:
                with open(out_path, "w", encoding="utf-8") as f:
                    f.write("curve,x,y\n")
                    for name, x, y in series:
                        for xv, yv in zip(x, y):
                            f.write(f"{name},{float(xv):.12g},{float(yv):.12g}\n")
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Export Plot Data", f"Failed to write CSV.\n\nError: {e}")
                return
        elif suffix in (".h5", ".hdf5"):
            try:
                import h5py

                with h5py.File(str(out_path), "w") as f:
                    grp = f.create_group("curves")
                    for idx, (name, x, y) in enumerate(series, start=1):
                        key = f"curve_{idx}"
                        cgrp = grp.create_group(key)
                        cgrp.attrs["name"] = str(name)
                        cgrp.create_dataset("x", data=np.asarray(x, dtype=float))
                        cgrp.create_dataset("y", data=np.asarray(y, dtype=float))
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Export Plot Data", f"Failed to write HDF5.\n\nError: {e}")
                return
        else:
            QtWidgets.QMessageBox.warning(
                self,
                "Export Plot Data",
                "Unsupported file extension. Use .csv, .h5, or .hdf5.",
            )

    def _plot_view_box(self):
        """Return the PlotWidget's ViewBox when available."""
        try:
            plot_item = self.plot_widget.getPlotItem()
        except Exception:
            plot_item = getattr(self.plot_widget, "plotItem", None)
        if plot_item is None:
            return None
        try:
            return plot_item.getViewBox()
        except Exception:
            return getattr(plot_item, "vb", None)

    def _plot_data_bounds(self):
        """Compute x/y bounds from current plot data items."""
        x_vals: list[float] = []
        y_vals: list[float] = []
        try:
            plot_item = self.plot_widget.getPlotItem()
        except Exception:
            plot_item = getattr(self.plot_widget, "plotItem", None)
        if plot_item is None:
            return None

        try:
            items = list(plot_item.listDataItems())
        except Exception:
            items = []

        for item in items:
            try:
                x, y = item.getData()
            except Exception:
                continue
            if x is None or y is None:
                continue
            try:
                x_arr = np.asarray(x, dtype=float)
                y_arr = np.asarray(y, dtype=float)
            except Exception:
                continue
            if x_arr.size == 0 or y_arr.size == 0:
                continue
            x_arr = x_arr[np.isfinite(x_arr)]
            y_arr = y_arr[np.isfinite(y_arr)]
            if x_arr.size == 0 or y_arr.size == 0:
                continue
            x_vals.extend([float(np.min(x_arr)), float(np.max(x_arr))])
            y_vals.extend([float(np.min(y_arr)), float(np.max(y_arr))])

        if not x_vals or not y_vals:
            return None

        x0, x1 = min(x_vals), max(x_vals)
        y0, y1 = min(y_vals), max(y_vals)
        if x0 == x1:
            x0 -= 1.0
            x1 += 1.0
        if y0 == y1:
            y0 -= 1.0
            y1 += 1.0
        return (x0, x1, y0, y1)

    def _follow_strip_chart_window(self) -> None:
        """Keep the strip-chart x-axis pinned to the current acquisition window."""
        if getattr(self, "_plot_mode", "strip") != "strip":
            return
        if not getattr(self, "_follow_strip_x_window", True):
            return

        x1 = None
        for times in self._detector_times.values():
            try:
                if times:
                    end = float(times[-1])
                    x1 = end if x1 is None else max(x1, end)
            except Exception:
                continue

        if self._strip_chart_running:
            try:
                current_elapsed = time.time() - float(self._t0)
                x1 = current_elapsed if x1 is None else max(x1, current_elapsed)
            except (TypeError, ValueError):
                if x1 is None:
                    return
        elif self._strip_chart_frozen_end is not None:
            x1 = self._strip_chart_frozen_end if x1 is None else max(x1, self._strip_chart_frozen_end)

        if x1 is None:
            return
        window_seconds = max(0.001, float(getattr(self, "_strip_window_seconds", 30.0)))
        x0 = max(0.0, x1 - window_seconds)
        if x0 == x1:
            x1 = x0 + min(1.0, window_seconds)

        vb = self._plot_view_box()
        if vb is None:
            return
        try:
            vb.setXRange(x0, x1, padding=0.0)
        except Exception:
            pass

    def _sync_temperature_viewbox(self) -> None:
        """Keep auxiliary right-side ViewBoxes aligned with the main plot area."""
        try:
            plot_item = self.plot_widget.getPlotItem()
            self._temp_viewbox.setGeometry(plot_item.vb.sceneBoundingRect())
            self._temp_viewbox.linkedViewChanged(plot_item.vb, self._temp_viewbox.XAxis)
            self._res_viewbox.setGeometry(plot_item.vb.sceneBoundingRect())
            self._res_viewbox.linkedViewChanged(plot_item.vb, self._res_viewbox.XAxis)
        except Exception:
            pass

    def _axis_rect_in_viewport(self, axis_name: str | None = None, axis_item=None):
        """Return an axis scene rect mapped into plot viewport coordinates."""
        try:
            if axis_item is None:
                plot_item = self.plot_widget.getPlotItem()
                axis = plot_item.getAxis(axis_name)
            else:
                axis = axis_item
            poly = self.plot_widget.mapFromScene(axis.sceneBoundingRect())
            return poly.boundingRect()
        except Exception:
            return None

    def _zoom_temperature_axis_at(self, scene_pos, wheel_delta: int) -> bool:
        """Zoom the right-side temperature axis around the mouse position."""
        try:
            if wheel_delta == 0:
                return False
            self._temp_viewbox.enableAutoRange(axis=pg.ViewBox.YAxis, enable=False)
            temp_range = self._temp_viewbox.viewRange()[1]
            y0 = float(temp_range[0])
            y1 = float(temp_range[1])
            span = y1 - y0
            if span == 0:
                return False
            mouse_point = self._temp_viewbox.mapSceneToView(scene_pos)
            mouse_y = float(mouse_point.y())
            frac = (mouse_y - y0) / span
            frac = min(max(frac, 0.0), 1.0)
            zoom_factor = 0.9 if wheel_delta > 0 else (1.0 / 0.9)
            new_span = span * zoom_factor
            new_y0 = mouse_y - frac * new_span
            new_y1 = new_y0 + new_span
            self._syncing_temp_range = True
            self._temp_viewbox.setYRange(new_y0, new_y1, padding=0.0)
            return True
        except Exception:
            return False
        finally:
            self._syncing_temp_range = False

    def _zoom_resistance_axis_at(self, scene_pos, wheel_delta: int) -> bool:
        """Zoom the resistance axis around the mouse position."""
        try:
            if wheel_delta == 0:
                return False
            self._res_viewbox.enableAutoRange(axis=pg.ViewBox.YAxis, enable=False)
            res_range = self._res_viewbox.viewRange()[1]
            y0 = float(res_range[0])
            y1 = float(res_range[1])
            span = y1 - y0
            if span == 0:
                return False
            mouse_point = self._res_viewbox.mapSceneToView(scene_pos)
            mouse_y = float(mouse_point.y())
            frac = (mouse_y - y0) / span
            frac = min(max(frac, 0.0), 1.0)
            zoom_factor = 0.9 if wheel_delta > 0 else (1.0 / 0.9)
            new_span = span * zoom_factor
            new_y0 = mouse_y - frac * new_span
            new_y1 = new_y0 + new_span
            self._syncing_res_range = True
            self._res_viewbox.setYRange(new_y0, new_y1, padding=0.0)
            return True
        except Exception:
            return False
        finally:
            self._syncing_res_range = False

    def eventFilter(self, watched, event):
        try:
            viewport = self.plot_widget.viewport()
        except Exception:
            viewport = None

        if watched is viewport and event.type() == QtCore.QEvent.Type.Wheel:
            try:
                pos = event.position().toPoint()
            except Exception:
                try:
                    pos = event.pos()
                except Exception:
                    pos = None

            if pos is not None:
                res_rect = self._axis_rect_in_viewport(axis_item=self._res_axis)
                if res_rect is not None and res_rect.contains(pos):
                    try:
                        scene_pos = self.plot_widget.mapToScene(pos)
                    except Exception:
                        scene_pos = None
                    if scene_pos is not None:
                        try:
                            delta = int(event.angleDelta().y())
                        except Exception:
                            delta = 0
                        if self._zoom_resistance_axis_at(scene_pos, delta):
                            event.accept()
                            return True
                right_rect = self._axis_rect_in_viewport("right")
                if right_rect is not None and right_rect.contains(pos):
                    try:
                        scene_pos = self.plot_widget.mapToScene(pos)
                    except Exception:
                        scene_pos = None
                    if scene_pos is not None:
                        try:
                            delta = int(event.angleDelta().y())
                        except Exception:
                            delta = 0
                        if self._zoom_temperature_axis_at(scene_pos, delta):
                            event.accept()
                            return True

        if watched is viewport and event.type() == QtCore.QEvent.Type.MouseButtonPress:
            try:
                button = event.button()
            except Exception:
                button = None
            if button == QtCore.Qt.MouseButton.RightButton:
                try:
                    pos = event.position().toPoint()
                except Exception:
                    try:
                        pos = event.pos()
                    except Exception:
                        pos = None

                if pos is not None:
                    try:
                        global_pos = viewport.mapToGlobal(pos)
                    except Exception:
                        global_pos = None
                    if global_pos is not None:
                        res_rect = self._axis_rect_in_viewport(axis_item=self._res_axis)
                        if res_rect is not None and res_rect.contains(pos):
                            self._show_axis_context_menu("resistance", global_pos)
                            event.accept()
                            return True
                        right_rect = self._axis_rect_in_viewport("right")
                        if right_rect is not None and right_rect.contains(pos):
                            self._show_axis_context_menu("temperature", global_pos)
                            event.accept()
                            return True

        return super().eventFilter(watched, event)

    def _fit_temperature_y_range(self) -> None:
        """Auto-range right Y axis based on visible temperature traces."""
        if not getattr(self, "_temp_axis_visible", True):
            return
        vals: list[float] = []
        for det_id, buf in self._temperature_buffers.items():
            try:
                if not self._is_detector_visible(det_id):
                    continue
            except Exception:
                pass
            try:
                vals.extend([float(v) for v in buf if np.isfinite(v)])
            except Exception:
                continue

        if not vals:
            return

        y0 = min(vals)
        y1 = max(vals)
        if y0 == y1:
            y0 -= 1.0
            y1 += 1.0

        try:
            self._syncing_temp_range = True
            self._temp_viewbox.setYRange(y0, y1, padding=0.05)
        except Exception:
            pass
        finally:
            self._syncing_temp_range = False

    def _fit_resistance_y_range(self) -> None:
        """Auto-range resistance Y axis based on visible resistance traces."""
        if not getattr(self, "_res_axis_visible", True):
            return
        vals: list[float] = []
        if getattr(self, "_plot_mode", "strip") == "multiaxis" and self.multi_coords:
            for det_id, det_list in self.multi_coords.items():
                try:
                    if not self._is_detector_visible(det_id):
                        continue
                except Exception:
                    pass
                for state, value in det_list:
                    try:
                        kind = str(state.get("measurement_kind", "voltage")).strip().lower()
                        if kind != "resistance":
                            continue
                        if np.isfinite(float(value)):
                            vals.append(float(value))
                    except Exception:
                        continue
        else:
            for det_id, buf in self._resistance_buffers.items():
                try:
                    if not self._is_detector_visible(det_id):
                        continue
                except Exception:
                    pass
                try:
                    vals.extend([float(v) for v in buf if np.isfinite(v)])
                except Exception:
                    continue

        if not vals:
            return

        y0 = min(vals)
        y1 = max(vals)
        if y0 == y1:
            y0 -= 1.0
            y1 += 1.0

        try:
            self._syncing_res_range = True
            self._res_viewbox.setYRange(y0, y1, padding=0.05)
        except Exception:
            pass
        finally:
            self._syncing_res_range = False

    def _ensure_temperature_legend(self) -> None:
        """Create the in-plot temperature legend anchored near the right Y axis."""
        try:
            if self._temp_legend is not None:
                return
            plot_item = self.plot_widget.getPlotItem()
            vb = getattr(plot_item, "vb", None)
            if vb is None:
                return
            self._temp_legend = pg.LegendItem(offset=(-10, 10))
            self._temp_legend.setParentItem(vb)
            self._temp_legend.hide()
        except Exception:
            self._temp_legend = None

    def _rebuild_temperature_legend(self) -> None:
        """Rebuild the in-plot temperature legend from visible temperature curves."""
        try:
            old = self._temp_legend
            self._temp_legend = None
            if old is not None:
                try:
                    scene = old.scene()
                    if scene is not None:
                        scene.removeItem(old)
                except Exception:
                    pass
                try:
                    old.setParentItem(None)
                except Exception:
                    pass
            self._ensure_temperature_legend()
            if self._temp_legend is None:
                return
            if not getattr(self, "_temp_axis_visible", True):
                self._temp_legend.hide()
                return

            show = False
            for det_id, curve in self._temperature_curves.items():
                try:
                    if not self._is_detector_visible(det_id):
                        continue
                    x_data, y_data = curve.getData()
                    if x_data is None or y_data is None or len(x_data) == 0:
                        continue
                    self._temp_legend.addItem(curve, str(det_id))
                    show = True
                except Exception:
                    continue

            if show:
                self._temp_legend.show()
            else:
                self._temp_legend.hide()
        except Exception:
            pass

    def _update_temperature_legend_visibility(self) -> None:
        """Refresh the in-plot temperature legend visibility and contents."""
        self._rebuild_temperature_legend()

    def _reset_plot_x_axis(self) -> None:
        self._follow_strip_x_window = True
        try:
            self._follow_strip_chart_window()
        except Exception:
            pass
        if getattr(self, "_plot_mode", "strip") != "strip":
            return
        if not self._detector_times:
            vb = self._plot_view_box()
            if vb is not None:
                try:
                    vb.autoRange()
                except Exception:
                    pass

    def _reset_plot_y_axis(self) -> None:
        vb = self._plot_view_box()
        bounds = self._plot_data_bounds()
        if vb is None or bounds is None:
            return
        _, _, y0, y1 = bounds
        try:
            vb.setYRange(y0, y1, padding=0.05)
        except Exception:
            try:
                vb.autoRange()
            except Exception:
                pass

    def _reset_plot_axes(self) -> None:
        self._follow_strip_x_window = True
        vb = self._plot_view_box()
        if vb is None:
            return
        try:
            vb.autoRange()
        except Exception:
            pass

    def _fit_multiaxis_x_range(self, curves: list[list[float]]) -> None:
        """Fit the plot x-range to the full multi-axis scan span."""
        if getattr(self, "_plot_mode", "strip") != "multiaxis":
            return
        if not getattr(self, "_follow_multiaxis_x_window", True):
            return
        x0 = None
        x1 = None
        for xs in curves:
            try:
                if not xs:
                    continue
                finite = [float(x) for x in xs if np.isfinite(x)]
                if not finite:
                    continue
                lo = min(finite)
                hi = max(finite)
                x0 = lo if x0 is None else min(x0, lo)
                x1 = hi if x1 is None else max(x1, hi)
            except Exception:
                continue

        if x0 is None or x1 is None:
            return
        if x0 == x1:
            x0 -= 1.0
            x1 += 1.0

        vb = self._plot_view_box()
        if vb is None:
            return
        try:
            vb.setXRange(x0, x1, padding=0.05)
        except Exception:
            try:
                vb.autoRange()
            except Exception:
                pass

    def _show_plot_context_menu(self, pos) -> None:
        """Show right-click context menu on the plot with export and reset actions."""
        try:
            menu = QtWidgets.QMenu(self)
            follow_x_action = menu.addAction("Follow X")
            follow_x_action.setCheckable(True)
            follow_x_action.setChecked(bool(self._follow_strip_x_window))
            menu.addSeparator()
            reset_x_action = menu.addAction("Reset X Axis")
            reset_y_action = menu.addAction("Reset Y Axis")
            reset_all_action = menu.addAction("Reset X/Y Axes")
            menu.addSeparator()
            temp_axis_action = menu.addAction("Show Temperature Axis")
            temp_axis_action.setCheckable(True)
            temp_axis_action.setChecked(bool(getattr(self, "_temp_axis_visible", True)))
            res_axis_action = menu.addAction("Show Resistance Axis")
            res_axis_action.setCheckable(True)
            res_axis_action.setChecked(bool(getattr(self, "_res_axis_visible", True)))
            menu.addSeparator()
            export_action = menu.addAction("Export Plot Data...")
            chosen = menu.exec(self.plot_widget.mapToGlobal(pos))
            if chosen == follow_x_action:
                self._on_follow_strip_x_toggled(not self._follow_strip_x_window)
            elif chosen == reset_x_action:
                self._reset_plot_x_axis()
            elif chosen == reset_y_action:
                self._reset_plot_y_axis()
            elif chosen == reset_all_action:
                self._reset_plot_axes()
            elif chosen == temp_axis_action:
                self._set_temperature_axis_visible(bool(temp_axis_action.isChecked()))
            elif chosen == res_axis_action:
                self._set_resistance_axis_visible(bool(res_axis_action.isChecked()))
            elif chosen == export_action:
                self._on_export_plot_data()
        except Exception:
            pass

    def _show_axis_context_menu(self, axis_kind: str, global_pos) -> None:
        """Show a context menu for a specific Y axis."""
        try:
            menu = QtWidgets.QMenu(self)
            if axis_kind == "temperature":
                is_visible = bool(getattr(self, "_temp_axis_visible", True))
                toggle_action = menu.addAction(
                    "Hide Temperature Axis" if is_visible else "Show Temperature Axis"
                )
                chosen = menu.exec(global_pos)
                if chosen == toggle_action:
                    self._set_temperature_axis_visible(not is_visible)
                return
            if axis_kind == "resistance":
                is_visible = bool(getattr(self, "_res_axis_visible", True))
                toggle_action = menu.addAction(
                    "Hide Resistance Axis" if is_visible else "Show Resistance Axis"
                )
                chosen = menu.exec(global_pos)
                if chosen == toggle_action:
                    self._set_resistance_axis_visible(not is_visible)
                return
        except Exception:
            pass

    def _set_temperature_axis_visible(self, visible: bool) -> None:
        """Show/hide temperature axis and temperature curves together.
        
        Temperature is hidden in strip-chart mode to reduce visual clutter.
        """
        # In strip mode, always hide temperature regardless of the visible parameter
        if getattr(self, "_plot_mode", "strip") == "strip":
            visible = False
        
        self._temp_axis_visible = bool(visible)
        try:
            plot_item = self.plot_widget.getPlotItem()
            if self._temp_axis_visible:
                plot_item.showAxis("right")
            else:
                plot_item.hideAxis("right")
        except Exception:
            pass

        for det_id, curve in list(self._temperature_curves.items()):
            try:
                curve.setVisible(self._temp_axis_visible and self._is_detector_visible(det_id))
            except Exception:
                pass

        try:
            self._update_temperature_legend_visibility()
        except Exception:
            pass

    def _set_resistance_axis_visible(self, visible: bool) -> None:
        """Show/hide resistance axis and resistance curves together."""
        self._res_axis_visible = bool(visible)
        try:
            if self._res_axis is not None:
                self._res_axis.setVisible(self._res_axis_visible)
        except Exception:
            pass

        for det_id, curve in list(self._resistance_curves.items()):
            try:
                curve.setVisible(self._res_axis_visible and self._is_detector_visible(det_id))
            except Exception:
                pass

    # -----------------------------
    # view mode
    # -----------------------------
    def _apply_view_mode(self, mode: str, *, emit_signal: bool = True) -> None:
        """Update view_mode state and button appearance.

        Parameters
        ----------
        mode : "camera" | "detector"
        emit_signal : bool
            When True (the default), ``view_changed`` is emitted so that the
            main window can show/hide the appropriate dock widgets.
            Pass False when calling from data-loading paths where dock layout
            must **not** be disturbed (the caller is responsible for any dock
            management after data is fully loaded).
        """
        self.view_mode = mode
        is_det = (mode == "detector")
        self.camera_btn.setChecked(not is_det)
        self.detector_btn.setChecked(is_det)

        # Only touch widget visibility when NOT inside a dock; when docked the
        # main window handles show/hide via the view_changed signal.
        try:
            det_parent = self.detector_image_panel.parent()
            cam_parent = self.camera_panel.parent()
            in_dock = isinstance(det_parent, QtWidgets.QDockWidget) or isinstance(cam_parent, QtWidgets.QDockWidget)
        except Exception:
            in_dock = False

        if not in_dock:
            try:
                if is_det:
                    self.camera_panel.hide()
                    self.detector_image_panel.show()
                else:
                    self.camera_panel.show()
                    self.detector_image_panel.hide()
            except Exception:
                pass

        if emit_signal:
            try:
                self.view_changed.emit(self.view_mode)
            except Exception:
                pass

    def _set_camera_view(self):
        self._apply_view_mode("camera", emit_signal=True)

    def _set_detector_view(self):
        self._apply_view_mode("detector", emit_signal=True)

    # -----------------------------
    # reset helpers
    # -----------------------------
    def reset_1d_detector(self):
        self._t0 = time.time()
        for k in list(self._detector_times.keys()):
            self._detector_times[k].clear()
            self._detector_buffers[k].clear()
        for k in list(self._temperature_times.keys()):
            self._temperature_times[k].clear()
            self._temperature_buffers[k].clear()
        for k in list(self._resistance_times.keys()):
            self._resistance_times[k].clear()
            self._resistance_buffers[k].clear()
        for k in list(self._detector_display_recent.keys()):
            self._detector_display_recent[k].clear()
        try:
            self._update_temperature_legend_visibility()
        except Exception:
            pass

    def _effective_display_offset(self, detector_id: str) -> float:
        """Return active display-only offset for a detector (0 when disabled)."""
        try:
            cb = self._detector_offset_cbs.get(detector_id)
            if cb is None or (not cb.isChecked()):
                return 0.0
            return float(self._detector_display_offsets.get(detector_id, 0.0))
        except Exception:
            return 0.0

    def _update_offset_value_label(self, detector_id: str, value: float | None = None) -> None:
        if value is None:
            try:
                value = float(self._detector_display_offsets.get(detector_id, 0.0))
            except Exception:
                value = 0.0
        try:
            lbl = self._detector_offset_value_labels.get(detector_id)
            if lbl is not None:
                lbl.setText(f"{float(value):.4g}")
        except Exception:
            pass

    def _set_manual_display_offset(self, detector_id: str, value: float) -> None:
        """Set display-only offset and sync all row widgets for a detector."""
        try:
            v = float(value)
        except Exception:
            v = 0.0
        self._detector_display_offsets[detector_id] = v
        try:
            spin = self._detector_offset_spins.get(detector_id)
            if spin is not None:
                spin.blockSignals(True)
                spin.setValue(v)
                spin.blockSignals(False)
        except Exception:
            pass
        self._update_offset_value_label(detector_id, v)

    def set_detector_display_offset_state(self, detector_id: str, enabled: bool | None = None, value: float | None = None) -> float:
        """Apply per-detector display-offset state from external UI controls."""
        det_id = str(detector_id)
        if det_id not in self._detector_buffers:
            try:
                self.register_detector(det_id)
            except Exception:
                pass
        if value is not None:
            self._set_manual_display_offset(det_id, float(value))
        if enabled is not None:
            cb = self._detector_offset_cbs.get(det_id)
            if cb is not None:
                if bool(enabled):
                    if value is None:
                        captured = self._capture_display_offset_from_recent(det_id)
                        if captured is not None:
                            self._set_manual_display_offset(det_id, captured)
                    try:
                        cb.blockSignals(True)
                        cb.setChecked(True)
                        cb.blockSignals(False)
                    except Exception:
                        pass
                else:
                    try:
                        cb.blockSignals(True)
                        cb.setChecked(False)
                        cb.blockSignals(False)
                    except Exception:
                        pass
        try:
            self._multi_dirty = True
        except Exception:
            pass
        return float(self._detector_display_offsets.get(det_id, 0.0))

    def _capture_display_offset_from_recent(self, detector_id: str) -> float | None:
        """Capture mean from the larger window between last 10 s and last 10 points."""
        rec = []
        try:
            rec = list(self._detector_display_recent.get(detector_id, []))
        except Exception:
            rec = []
        if not rec:
            return None

        points_window = []
        try:
            points_window = [float(v) for _t, v in rec[-10:] if np.isfinite(float(v))]
        except Exception:
            points_window = []

        sec_window = []
        try:
            t_end = float(rec[-1][0])
            t_start = t_end - 10.0
            sec_window = [
                float(v)
                for t, v in rec
                if np.isfinite(float(t)) and np.isfinite(float(v)) and float(t) >= t_start
            ]
        except Exception:
            sec_window = []

        chosen = sec_window if len(sec_window) >= len(points_window) else points_window
        if not chosen:
            return None
        try:
            return float(np.mean(np.asarray(chosen, dtype=float)))
        except Exception:
            return None

    def clear_detectors(self) -> None:
        """Remove all registered detectors and reset the plot legend.

        Used when switching hardware configs so stale detector curves, control
        rows and legend entries do not linger from the previous configuration.
        """
        # Remove main strip-chart curves from the plot.
        for curve in list(self._detector_curves.values()):
            try:
                self.plot_widget.removeItem(curve)
            except Exception:
                pass
        # Remove right-axis temperature/resistance curves from their viewboxes.
        for curve in list(self._temperature_curves.values()):
            try:
                self._temp_viewbox.removeItem(curve)
            except Exception:
                pass
        for curve in list(self._resistance_curves.values()):
            try:
                self._res_viewbox.removeItem(curve)
            except Exception:
                pass

        # Delete per-detector control rows.
        for row in list(self._detector_control_rows.values()):
            try:
                self.detector_controls_layout.removeWidget(row)
            except Exception:
                pass
            try:
                row.setParent(None)
                row.deleteLater()
            except Exception:
                pass

        # Reset all per-detector tracking state.
        self._detector_buffers.clear()
        self._detector_times.clear()
        self._detector_curves.clear()
        self._temperature_buffers.clear()
        self._temperature_times.clear()
        self._temperature_curves.clear()
        self._resistance_buffers.clear()
        self._resistance_times.clear()
        self._resistance_curves.clear()
        self._detector_show_cbs.clear()
        self._detector_stream_cbs.clear()
        self._detector_offset_cbs.clear()
        self._detector_offset_spins.clear()
        self._detector_offset_value_labels.clear()
        self._detector_display_offsets.clear()
        self._detector_display_recent.clear()
        self._detector_control_rows.clear()
        self._detector_labels.clear()
        self._detector_image_views.clear()
        try:
            self._detector_last_images.clear()
        except Exception:
            pass
        try:
            self.multi_coords.clear()
        except Exception:
            pass
        self._det_color_idx = 0

        # Reset the heatmap image panel.
        try:
            self.detector_image_panel.clear_detectors()
        except Exception:
            pass

        # Finally clear and rebuild the (now empty) plot legend.
        try:
            self._clear_plot_and_legend()
        except Exception:
            pass

    def register_detector(self, detector_id: str):
        """Ensure UI and buffers exist for a detector id."""
        if detector_id in self._detector_buffers:
            return
        self._detector_buffers[detector_id] = deque(maxlen=self._window_size)
        self._detector_times[detector_id] = deque(maxlen=self._window_size)

        # Assign next color from the palette (wrapping)
        color = self._det_colors[self._det_color_idx % len(self._det_colors)]
        self._det_color_idx += 1

        pen = pg.mkPen(color=color, width=2)
        curve = self.plot_widget.plot([], [], pen=pen, name=detector_id)
        self._detector_curves[detector_id] = curve
        
        # Ensure the curve is visible based on current plot mode
        # In strip mode, all detector curves should be visible by default
        # In multiaxis mode, visibility is controlled separately
        if getattr(self, "_plot_mode", "strip") == "strip":
            curve.setVisible(True)
        else:
            curve.setVisible(False)  # Will be made visible when data arrives in multiaxis mode

        # Create a small control row: label (colored), visibility checkbox, stream checkbox
        row = QtWidgets.QWidget()
        row_layout = QtWidgets.QHBoxLayout(row)
        row_layout.setContentsMargins(1, 1, 1, 1)  # Reduced margins
        row_layout.setSpacing(3)  # Reduced spacing
        lbl = QtWidgets.QLabel(detector_id)
        r, g, b = color
        lbl.setStyleSheet(f"color: rgb({r},{g},{b}); font-weight: bold; font-size: 10px;")
        lbl.setMinimumWidth(80)  # Fixed width to prevent jumping when temperature is displayed
        lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)
        vis_cb = QtWidgets.QCheckBox("Show")
        vis_cb.setStyleSheet("font-size: 9px;")
        vis_cb.setChecked(self._detector_visibility_state.get(detector_id, True))
        stream_cb = QtWidgets.QCheckBox("Stream")
        stream_cb.setStyleSheet("font-size: 9px;")
        stream_cb.setChecked(False)
        offset_cb = QtWidgets.QCheckBox("Off")
        offset_cb.setStyleSheet("font-size: 9px;")
        offset_cb.setChecked(False)
        offset_lbl = QtWidgets.QLabel("=")
        offset_lbl.setStyleSheet("font-size: 9px;")
        offset_val_lbl = QtWidgets.QLabel("0")
        offset_val_lbl.setMinimumWidth(35)  # Reduced width
        offset_val_lbl.setStyleSheet("font-size: 9px; font-family: monospace;")
        offset_spin = QtWidgets.QDoubleSpinBox()
        offset_spin.setDecimals(6)
        offset_spin.setRange(-1e12, 1e12)
        offset_spin.setSingleStep(0.1)
        offset_spin.setValue(0.0)
        offset_spin.setMaximumWidth(70)  # Reduced width
        offset_spin.setStyleSheet("font-size: 9px;")
        
        # Single row layout for compactness
        row_layout.addWidget(lbl)
        row_layout.addWidget(vis_cb)
        row_layout.addWidget(stream_cb)
        row_layout.addWidget(offset_cb)
        row_layout.addWidget(offset_lbl)
        row_layout.addWidget(offset_val_lbl)
        row_layout.addWidget(offset_spin)
        row_layout.addStretch(1)
        self.detector_controls_layout.addWidget(row)
        self._detector_labels[detector_id] = lbl
        
        self._detector_show_cbs[detector_id] = vis_cb
        self._detector_stream_cbs[detector_id] = stream_cb
        self._detector_offset_cbs[detector_id] = offset_cb
        self._detector_offset_spins[detector_id] = offset_spin
        self._detector_offset_value_labels[detector_id] = offset_val_lbl
        self._detector_display_offsets[detector_id] = 0.0
        self._detector_display_recent[detector_id] = deque(maxlen=5000)
        self._detector_control_rows[detector_id] = row

        # Temperature curve uses the same color and is rendered on right axis.
        temp_pen = pg.mkPen(color=color, width=1, style=QtCore.Qt.PenStyle.DashLine)
        try:
            tcurve = pg.PlotDataItem([], [], pen=temp_pen, name=f"{detector_id} (temp)")
            self._temp_viewbox.addItem(tcurve)
            self._temperature_curves[detector_id] = tcurve
            # In strip mode, always hide temperature curves
            temp_visible = (getattr(self, "_temp_axis_visible", True) and 
                          self._is_detector_visible(detector_id) and 
                          getattr(self, "_plot_mode", "strip") != "strip")
            tcurve.setVisible(temp_visible)
        except Exception:
            pass
        self._temperature_buffers[detector_id] = deque(maxlen=self._window_size)
        self._temperature_times[detector_id] = deque(maxlen=self._window_size)
        try:
            rcurve = pg.PlotDataItem([], [], pen=pg.mkPen(color=color, width=2, style=QtCore.Qt.PenStyle.DotLine), name=f"{detector_id} (res)")
            self._res_viewbox.addItem(rcurve)
            self._resistance_curves[detector_id] = rcurve
            rcurve.setVisible(bool(getattr(self, "_res_axis_visible", True) and self._is_detector_visible(detector_id)))
        except Exception:
            pass
        self._resistance_buffers[detector_id] = deque(maxlen=self._window_size)
        self._resistance_times[detector_id] = deque(maxlen=self._window_size)
        try:
            self._update_temperature_legend_visibility()
        except Exception:
            pass

        def _on_vis(chk):
            self._detector_visibility_state[detector_id] = bool(chk)
            selected = self._is_detector_selected(detector_id)
            try:
                self._detector_curves[detector_id].setVisible(bool(chk) and selected)
            except Exception:
                pass
            try:
                self._temperature_curves[detector_id].setVisible(
                    bool(chk) and bool(getattr(self, "_temp_axis_visible", True))
                )
            except Exception:
                pass
            try:
                self._resistance_curves[detector_id].setVisible(
                    bool(chk) and bool(getattr(self, "_res_axis_visible", True))
                )
            except Exception:
                pass
            try:
                self.detector_image_panel._detector_widgets[detector_id].setVisible(bool(chk))
            except Exception:
                pass
            # Ensure the multi-axis numeric plot + overlay reflect the new visibility immediately.
            try:
                self._multi_dirty = True
            except Exception:
                pass
            try:
                if getattr(self, 'detector_image_panel', None) and self.detector_image_panel.overlay_enabled():
                    self._update_false_color_overlay()
            except Exception:
                pass
            try:
                self._update_temperature_legend_visibility()
            except Exception:
                pass

        def _on_stream(chk):
            self.stream_toggled.emit(detector_id, bool(chk))

        def _on_offset_toggled(chk):
            if bool(chk):
                captured = self._capture_display_offset_from_recent(detector_id)
                if captured is not None:
                    self._set_manual_display_offset(detector_id, captured)
            self._multi_dirty = True

        def _on_offset_manual_changed(v):
            self._set_manual_display_offset(detector_id, float(v))
            self._multi_dirty = True

        vis_cb.toggled.connect(_on_vis)
        stream_cb.toggled.connect(_on_stream)
        offset_cb.toggled.connect(_on_offset_toggled)
        offset_spin.valueChanged.connect(_on_offset_manual_changed)

        # create a small image view for this detector (for multi-axis heatmaps)
        img_view = pg.ImageView()
        try:
            img_view.getView().setMinimumWidth(180)
            img_view.getView().setMinimumHeight(160)
        except Exception:
            pass
        self._detector_image_views[detector_id] = img_view

        # Let the panel create the container + colormap selector.
        try:
            self.detector_image_panel.add_detector_view(detector_id, img_view)
        except Exception:
            # fallback: keep old behavior if something goes wrong
            try:
                self.detector_images_layout.addWidget(img_view)
            except Exception:
                pass

        # ensure data storage
        self.multi_coords.setdefault(detector_id, [])
        
        # Apply global selection filter after the detector exists.
        try:
            self._apply_selection_filter_to_detector(detector_id)
        except Exception:
            pass

        # refresh available x-axis options
        self._refresh_xaxis_options()

        # connect hover from this image view to include detector id
        try:
            img_view.scene.sigMouseMoved.connect(lambda pos, did=detector_id, iv=img_view: self._on_detector_image_mouse_move(pos, did, iv))
        except Exception:
            try:
                img_view.getView().scene.sigMouseMoved.connect(lambda pos, did=detector_id, iv=img_view: self._on_detector_image_mouse_move(pos, did, iv))
            except Exception:
                pass

    def set_stream_enabled(self, detector_id: str, enabled: bool) -> None:
        """Programmatically set the Stream checkbox for a detector."""
        cb = self._detector_stream_cbs.get(detector_id)
        if cb is None:
            return
        try:
            cb.blockSignals(True)
            cb.setChecked(bool(enabled))
        finally:
            try:
                cb.blockSignals(False)
            except Exception:
                pass

    def reset_multiaxis(self):
        for v in self.multi_coords.values():
            v.clear()
        self.multi_coords.clear()
        try:
            self._multiaxis_queue.clear()
        except Exception:
            pass
        self._multi_dirty = False
        self._z_values_set.clear()
        self._z_values = []
        self.z_slider.setMaximum(0)
        self.z_slider.setValue(0)
        try:
            self._detector_last_images.clear()
        except Exception:
            pass

        # Reset plot mode back to strip-chart.
        try:
            self._plot_mode = "strip"
            # Hide temperature axis when returning to strip-chart mode
            self._set_temperature_axis_visible(False)
            # Reset detector labels to just detector name (remove temperature display)
            for det_id, lbl in self._detector_labels.items():
                try:
                    lbl.setText(det_id)
                except Exception:
                    pass
        except Exception:
            pass
        # Clear any run-scoped x-axis preference so strip-chart mode is unaffected.

    def prepare_multiaxis_plot(
        self,
        detector_ids: list[str] | None = None,
        *,
        preserve_strip_plot: bool = False,
    ) -> None:
        """Prepare detector buffers and plot state before a multi-axis run."""
        self.reset_multiaxis()
        if detector_ids is not None and not preserve_strip_plot:
            self.set_selected_detectors(detector_ids)
        if detector_ids is not None:
            for detector_id in detector_ids:
                self.register_detector(detector_id)

        self.reset_1d_detector()
        if not preserve_strip_plot:
            self._clear_plot_and_legend()
            self._plot_mode = "strip"
        self._strip_owns_plot = bool(preserve_strip_plot)
        self._last_multi_render = 0.0
        self._multi_dirty = False
        if not self.plot_timer.isActive():
            self.plot_timer.start(100)

    def get_multiaxis_scan_data(self):
        """Get the current multi-axis scan data for plugin processing.
        
        Returns:
            dict: Multi-axis scan data in format suitable for plugins
                  {
                      'detector_data': {det_id: [values]},
                      'positions': [{'x': x, 'y': y, 'z': z}, ...],
                      'timestamps': [timestamps],
                      'detector_ids': [det_ids],
                      'scan_dimensions': {'dim_x': int, 'dim_y': int}
                  }
        """
        print(f"[LiveTab] get_multiaxis_scan_data called")
        print(f"[LiveTab] multi_coords keys: {list(self.multi_coords.keys())}")
        print(f"[LiveTab] multi_coords empty: {not self.multi_coords}")
        
        if not self.multi_coords:
            print("[LiveTab] No multi_coords data available")
            return None
        
        scan_data = {
            'detector_data': {},
            'positions': [],
            'timestamps': [],
            'detector_ids': list(self.multi_coords.keys()),
            'scan_dimensions': None
        }
        
        # Collect all unique positions to determine scan dimensions
        all_x_positions = set()
        all_y_positions = set()
        
        # Use the first detector as reference for positions and timestamps
        first_det_id = list(self.multi_coords.keys())[0] if self.multi_coords else None
        
        for det_id, coord_list in self.multi_coords.items():
            values = []
            
            for state, value in coord_list:
                # Extract position information
                x = state.get('X', 0)
                y = state.get('Y', 0)
                z = state.get('Z', 0)
                
                all_x_positions.add(x)
                all_y_positions.add(y)
                
                values.append(float(value))
            
            scan_data['detector_data'][det_id] = values
        
        # Extract positions and timestamps from the first detector
        if first_det_id and first_det_id in self.multi_coords:
            coord_list = self.multi_coords[first_det_id]
            for i, (state, value) in enumerate(coord_list):
                x = state.get('X', 0)
                y = state.get('Y', 0)
                z = state.get('Z', 0)
                scan_data['positions'].append({'x': x, 'y': y, 'z': z})
                scan_data['timestamps'].append(i)  # Use index as timestamp
        
        # Determine scan dimensions
        if all_x_positions and all_y_positions:
            scan_data['scan_dimensions'] = {
                'dim_x': len(all_x_positions),
                'dim_y': len(all_y_positions),
                'x_positions': sorted(all_x_positions),
                'y_positions': sorted(all_y_positions)
            }
        
        return scan_data
        self._preferred_plot_xaxis = None
        # refresh x-axis choices
        self._refresh_xaxis_options()

    def prepare_strip_chart_plot(self):
        """Reset shared plot state so strip-chart traces render after multi-axis runs."""
        # Drop multi-axis data/queue so _update_plot no longer overwrites with scan curves.
        self.reset_multiaxis()
        self._follow_strip_x_window = True

        # Multi-axis rendering clears the plot widget, so recreate detector curves.
        try:
            self._clear_plot_and_legend()
            self.plot_widget.setLabel("bottom", "Time [s]")
            self.plot_widget.setLabel("left", "Signal")
        except Exception:
            pass

        # Ensure all registered detectors have curves recreated
        for det_id in list(self._detector_curves.keys()):
            try:
                old_curve = self._detector_curves.get(det_id)
                pen = old_curve.opts.get("pen") if old_curve is not None else pg.mkPen(color=(255, 255, 255), width=2)
                visible = old_curve.isVisible() if old_curve is not None else True
                self._detector_curves[det_id] = self.plot_widget.plot([], [], pen=pen, name=det_id)
                self._detector_curves[det_id].setVisible(bool(visible))
            except Exception:
                pass
            try:
                old_tcurve = self._temperature_curves.get(det_id)
                tpen = old_tcurve.opts.get("pen") if old_tcurve is not None else pg.mkPen(color=(255, 255, 255), width=1, style=QtCore.Qt.PenStyle.DashLine)
                tcurve = pg.PlotDataItem([], [], pen=tpen, name=f"{det_id} (temp)")
                self._temp_viewbox.addItem(tcurve)
                self._temperature_curves[det_id] = tcurve
                # Hide temperature curves in strip-chart mode
                tcurve.setVisible(False)
            except Exception:
                pass
            try:
                old_rcurve = self._resistance_curves.get(det_id)
                rpen = old_rcurve.opts.get("pen") if old_rcurve is not None else pg.mkPen(color=(255, 255, 255), width=2, style=QtCore.Qt.PenStyle.DotLine)
                rcurve = pg.PlotDataItem([], [], pen=rpen, name=f"{det_id} (res)")
                self._res_viewbox.addItem(rcurve)
                self._resistance_curves[det_id] = rcurve
                # Hide resistance curves in strip-chart mode
                rcurve.setVisible(False)
            except Exception:
                pass

    def _map_and_filter_detector_id(self, detector_id: str) -> str | None:
        """Map and filter detector ids according to the global selection.

        This function is safe to call from worker threads because it only
        touches pure-Python state (the selection set) and does not access Qt.

        Returns:
            - A detector id to use (possibly remapped)
            - None if this detector should be ignored for display
        """
        try:
            det_id = str(detector_id)
        except Exception:
            det_id = detector_id

        wanted = self._selected_detectors_filter
        if wanted is None:
            return det_id

        if det_id in wanted:
            return det_id

        if det_id.endswith(" CH1") or det_id.endswith(" CH2"):
            base_id = det_id.rsplit(" CH", 1)[0]
            if base_id in wanted:
                return det_id

        # Some upstream paths use a generic id. If exactly one detector is
        # selected, map it so filtering works.
        try:
            if det_id == "detector" and len(wanted) == 1:
                return next(iter(wanted))
        except Exception:
            pass

        return None

    def _is_detector_selected(self, detector_id: str) -> bool:
        selected = self._selected_detectors_filter
        if selected is None or detector_id in selected:
            return True
        if detector_id.endswith((" CH1", " CH2")):
            return detector_id.rsplit(" CH", 1)[0] in selected
        return False
        
    def set_selected_detectors(self, detector_ids: list[str] | None):
        """Apply a global detector selection filter.

        - Empty/None means "show all".
        - Non-empty list means show ONLY those detectors.
        """
        wanted = set(detector_ids or [])
        self._selected_detectors_filter = wanted if wanted else None

        # Ensure controls exist for wanted detectors even before samples arrive.
        for det_id in sorted(wanted):
            try:
                if det_id not in self._detector_buffers:
                    self.register_detector(det_id)
            except Exception:
                pass

        # Apply to existing detectors.
        for det_id in list(self._detector_buffers.keys()):
            try:
                self._apply_selection_filter_to_detector(det_id)
            except Exception:
                pass

        # Recompute x-axis options and Z slider range to reflect what is visible.
        try:
            self._refresh_xaxis_options()
        except Exception:
            pass
        try:
            self._recompute_z_values_from_visible_detectors()
        except Exception:
            pass

        # Overlay composition should reflect current visibility.
        try:
            self._update_false_color_overlay()
        except Exception:
            pass

    def _recompute_z_values_from_visible_detectors(self) -> None:
        """Recompute the Z slice list using only currently visible detectors."""
        if not hasattr(self, "z_slider"):
            return
        z_set: set = set()
        try:
            for det_id, det_list in self.multi_coords.items():
                if not self._is_detector_visible(det_id):
                    continue
                for state, _val in det_list:
                    try:
                        if isinstance(state, dict) and "Z" in state:
                            z_set.add(state["Z"])
                    except Exception:
                        continue
        except Exception:
            z_set = set()

        self._z_values_set = set(z_set)
        self._z_values = sorted(self._z_values_set)
        try:
            self.z_slider.setMaximum(max(0, len(self._z_values) - 1))
            if self.z_slider.value() > self.z_slider.maximum():
                self.z_slider.setValue(self.z_slider.maximum())
        except Exception:
            pass

    def _apply_selection_filter_to_detector(self, detector_id: str) -> None:
        cb = self._detector_show_cbs.get(detector_id)
        if cb is None:
            return

        selected = self._is_detector_selected(detector_id)
        visible = bool(cb.isChecked()) and selected
        try:
            self._detector_curves[detector_id].setVisible(visible)
        except Exception:
            pass
        try:
            self._temperature_curves[detector_id].setVisible(
                visible and bool(getattr(self, "_temp_axis_visible", True))
            )
        except Exception:
            pass
        try:
            self._resistance_curves[detector_id].setVisible(
                visible and bool(getattr(self, "_res_axis_visible", True))
            )
        except Exception:
            pass

    def _is_detector_visible(self, detector_id: str) -> bool:
        if not self._is_detector_selected(detector_id):
            return False
        cb = self._detector_show_cbs.get(detector_id)
        if cb is None:
            return True
        try:
            return bool(cb.isChecked())
        except Exception:
            return True

    def _refresh_xaxis_options(self):
        # Schedule UI updates on the event loop to avoid nested selection-change modifications
        def _do():
            keys = set()
            for det_id, det_list in self.multi_coords.items():
                if not det_list:
                    continue
                # Only include axes coming from visible detectors.
                try:
                    if not self._is_detector_visible(det_id):
                        continue
                except Exception:
                    pass

                sample_state, _ = det_list[0]
                try:
                    for k in sample_state.keys():
                        keys.add(k)
                except Exception:
                    continue
            current = self.xaxis_combo.currentText() if hasattr(self, 'xaxis_combo') else 'Index'
            items = ['Index'] + sorted(keys)
            try:
                self.xaxis_combo.blockSignals(True)
                self.xaxis_combo.clear()
                for it in items:
                    self.xaxis_combo.addItem(it)

                # _preferred_plot_xaxis stays set for the entire run so that every
                # rebuild of the combo (from register_detector, visibility changes,
                # etc.) consistently re-applies the user's chosen axis.
                # It is only cleared by reset_multiaxis() when the run ends.
                desired = self._preferred_plot_xaxis or current
                idx = self.xaxis_combo.findText(desired)
                if idx >= 0:
                    self.xaxis_combo.setCurrentIndex(idx)
                else:
                    # Desired axis not available yet (no data); fall back to
                    # prior selection if possible.
                    idx2 = self.xaxis_combo.findText(current)
                    if idx2 >= 0:
                        self.xaxis_combo.setCurrentIndex(idx2)
            finally:
                try:
                    self.xaxis_combo.blockSignals(False)
                except Exception:
                    pass

        QtCore.QTimer.singleShot(0, _do)

    def set_strip_owns_plot(self, owns: bool) -> None:
        """Mark whether the Strip Chart currently owns the Live plot.

        When True, a concurrently-running multi-axis scan must not switch the
        plot into multi-axis numeric mode or change the x-axis label; the strip
        chart's time-based plot stays in control. The multi-axis heatmap and
        detector images still update.
        """
        self._strip_owns_plot = bool(owns)

    @QtCore.pyqtSlot(bool)
    def set_strip_chart_running(self, running: bool) -> None:
        """Start following live time or freeze the window at the stop time."""
        was_running = self._strip_chart_running
        self._strip_chart_running = bool(running)
        if running:
            self._strip_chart_frozen_end = None
        elif was_running or self._strip_chart_frozen_end is None:
            try:
                self._strip_chart_frozen_end = max(0.0, time.time() - float(self._t0))
            except (TypeError, ValueError):
                self._strip_chart_frozen_end = None
        self._follow_strip_chart_window()

    def set_preferred_plot_xaxis(self, axis_name: str | None) -> None:
        """Request selecting a specific x-axis after the next x-axis refresh.

        Useful when starting a multi-axis run: the available axes are only known
        after the first samples arrive, so we store a preference and apply it
        when `_refresh_xaxis_options()` next runs.
        """
        try:
            name = str(axis_name) if axis_name is not None else ""
        except Exception:
            name = ""
        name = name.strip()
        self._preferred_plot_xaxis = name or None

        # If the axis is already available, apply immediately.
        try:
            if self._preferred_plot_xaxis is not None and hasattr(self, "xaxis_combo"):
                idx = self.xaxis_combo.findText(self._preferred_plot_xaxis)
                if idx >= 0:
                    self.xaxis_combo.setCurrentIndex(idx)
                    self._preferred_plot_xaxis = None
        except Exception:
            pass

    # -----------------------------
    # Load saved data
    # -----------------------------
    def _infer_loaded_detector_id(self, file_path: str, h5_detector: str | None = None) -> str:
        """Infer detector id from file metadata or the StreamSaver filename pattern."""
        if measurement_loader is None:
            return "detector"
        return measurement_loader.infer_detector_id(file_path, h5_detector)

    def _on_load_data(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Load Data",
            "",
            "Data files (*.h5 *.hdf5 *.txt *.npy *.csv);;All files (*)",
        )
        if not paths:
            return

        # ── Snapshot current display layout before touching anything ──────
        layout_snapshot = self._capture_display_layout()

        try:
            self.status_message.emit(f"Loading {len(paths)} file(s) …", 0)
        except Exception:
            pass

        # ── 1. Parse every selected file ──────────────────────────────────
        parsed: list[tuple] = []
        errors: list[str] = []
        image_warnings: list[str] = []
        for path in paths:
            try:
                mid, channels, file_layout = self._parse_data_file(path)
                image_data = None
                if Path(path).suffix.lower() in (".h5", ".hdf5"):
                    try:
                        image_data = multichannel_h5.load_images(path)
                    except Exception as exc:
                        image_warnings.append(f"{Path(path).name}: {exc}")
                parsed.append((path, mid, channels, file_layout, image_data))
            except Exception as exc:
                errors.append(f"{Path(path).name}: {exc}")

        if errors:
            QtWidgets.QMessageBox.warning(
                self, "Load errors",
                "Some files could not be read:\n" + "\n".join(errors),
            )

        if not parsed:
            self.status_message.emit("Load failed — no valid files.", 6000)
            return

        # ── 2. Group files by measurement UUID ────────────────────────────
        import uuid as _uuid
        groups: dict[str, list[dict]] = {}
        saved_layouts: list[dict] = []        # collect all non-None saved layouts
        for _path, mid, channels, file_layout, _image_data in parsed:
            key = mid if mid else str(_uuid.uuid4())
            groups.setdefault(key, []).append(channels)
            if file_layout:
                saved_layouts.append(file_layout)

        image_sources = [
            (Path(path).name, image_data)
            for path, _mid, _channels, _layout, image_data in parsed
            if image_data is not None
        ]
        images = None
        image_timestamp_parts: list[np.ndarray] = []
        all_image_timestamps_available = True
        for source_name, image_data in image_sources:
            frames, timestamps = image_data
            if images is None:
                images = frames
            elif images.shape[1:] == frames.shape[1:]:
                images = np.concatenate((images, frames), axis=0)
            else:
                image_warnings.append(
                    f"{source_name}: camera frame size differs from the loaded stack"
                )
                continue
            if timestamps is None:
                all_image_timestamps_available = False
            else:
                image_timestamp_parts.append(timestamps)

        # ── 3. Warn when files belong to different measurements ───────────
        if len(groups) > 1:
            msg_lines = ["The selected files belong to different measurements:"]
            for k, grp in groups.items():
                total_ch = sum(len(g) for g in grp)
                short_k = (k[:8] + "…") if len(k) >= 8 else k
                msg_lines.append(f"  • {short_k}  ({total_ch} channel(s))")
            msg_lines.append(
                "\nThey will be loaded together.\n"
                "Conflicting channel names are renamed automatically "
                "(e.g. detector1 → detector1_2)."
            )
            QtWidgets.QMessageBox.information(
                self, "Multiple measurements", "\n".join(msg_lines)
            )

        # ── 4. Merge all groups, renaming duplicate channel ids ───────────
        merged: dict[str, np.ndarray] = {}
        for group_list in groups.values():
            for channels in group_list:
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

        # ── 5. Keep or replace the layout based on the persistent toggle ──
        keep_layout = self._load_keep_layout

        # ── 6. Load data (always data-driven first) ───────────────────────
        self._load_channels_into_view(merged)
        if images is not None:
            display_timestamps = None
            if all_image_timestamps_available:
                combined_timestamps = np.concatenate(image_timestamp_parts)
                if (
                    len(combined_timestamps) == len(images)
                    and np.all(np.isfinite(combined_timestamps))
                    and np.all(np.diff(combined_timestamps) > 0)
                ):
                    display_timestamps = combined_timestamps
            self._show_loaded_camera_frames(images, display_timestamps)

        # ── 7. Apply layout ───────────────────────────────────────────────
        if keep_layout:
            # User wants to preserve the current display layout
            self._restore_display_layout(layout_snapshot)
        else:
            # Try to restore the layout saved in the file(s).
            # Use the first file's layout; if none found or restore fails,
            # silently fall back to the data-driven layout already applied.
            if saved_layouts:
                try:
                    self._restore_display_layout(saved_layouts[0])
                except Exception:
                    pass   # data-driven layout already in place — keep it
            if images is not None:
                self._apply_view_mode("camera", emit_signal=False)

        # ── 8. Emit view_changed so docks settle into the final state ────────
        # When the user chose to KEEP the current layout, the docks have not
        # moved at all (every internal state change used emit_signal=False).
        # Emitting here would cause _on_live_view_changed to aggressively
        # hide/show docks based on view_mode, overriding the user's layout.
        # So only emit when we actually want the docks to follow the data.
        if not keep_layout:
            try:
                self.view_changed.emit(self.view_mode)
            except Exception:
                pass

        total_pts = sum(len(a) for a in merged.values())
        uuid_count = len(groups)
        label = "same measurement" if uuid_count == 1 else f"{uuid_count} different measurements"
        try:
            self._loaded_replay_channels = {
                str(k): np.asarray(v, dtype=float).copy() for k, v in merged.items()
            }
            self._loaded_replay_paths = [str(p) for p in paths]
            if len(paths) == 1:
                self._loaded_replay_label = Path(paths[0]).name
            else:
                self._loaded_replay_label = f"{len(paths)} loaded files ({Path(paths[0]).name})"
        except Exception:
            self._loaded_replay_channels = None
            self._loaded_replay_label = None
            self._loaded_replay_paths = []
        message = f"Loaded {len(merged)} channel(s), {total_pts} points  ({label})"
        if images is not None:
            message += f"; {len(images)} camera frame(s)"
        if image_warnings:
            message += f"; skipped {len(image_warnings)} incompatible camera stack(s)"
            QtWidgets.QMessageBox.warning(
                self,
                "Camera frame loading",
                "Some camera frames were not added:\n" + "\n".join(image_warnings),
            )
        self.status_message.emit(message, 8000)
        return

        try:
            # Load into numpy arrays
            times = None
            vals = None
            xs = None
            ys = None
            zs = None
            detector_from_file = None

            p = Path(path)
            suffix = p.suffix.lower()

            if suffix in (".h5", ".hdf5"):
                import h5py

                with h5py.File(path, "r") as f:
                    # Two supported shapes:
                    # - stream saver: dataset 'data' columns [timestamp,value,x,y,z]
                    # - camera frame: dataset 'image'
                    if "data" in f:
                        ds = f["data"]
                        try:
                            detector_from_file = ds.attrs.get("detector")
                        except Exception:
                            detector_from_file = None
                        arr = ds[:]
                        if arr.ndim == 1:
                            arr = arr.reshape(1, -1)
                        if arr.shape[1] < 2:
                            raise ValueError("HDF5 'data' dataset must have at least 2 columns")
                        times = np.asarray(arr[:, 0], dtype=float)
                        vals = np.asarray(arr[:, 1], dtype=float)
                        xs = np.asarray(arr[:, 2], dtype=float) if arr.shape[1] > 2 else None
                        ys = np.asarray(arr[:, 3], dtype=float) if arr.shape[1] > 3 else None
                        zs = np.asarray(arr[:, 4], dtype=float) if arr.shape[1] > 4 else None
                    elif "image" in f:
                        img = f["image"][:]
                        self._set_camera_view()
                        # Display like the live camera path (transpose for consistency).
                        try:
                            self.image_view.setImage(np.asarray(img).T, autoLevels=True)
                        except Exception:
                            self.image_view.setImage(np.asarray(img), autoLevels=True)
                        return
                    else:
                        raise KeyError("No 'data' or 'image' dataset found")

            elif suffix == ".npy":
                arr = np.load(path)
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                if arr.shape[1] < 2:
                    raise ValueError(".npy data must have at least 2 columns: timestamp,value")
                times = np.asarray(arr[:, 0], dtype=float)
                vals = np.asarray(arr[:, 1], dtype=float)
                xs = np.asarray(arr[:, 2], dtype=float) if arr.shape[1] > 2 else None
                ys = np.asarray(arr[:, 3], dtype=float) if arr.shape[1] > 3 else None
                zs = np.asarray(arr[:, 4], dtype=float) if arr.shape[1] > 4 else None

            else:
                # StreamSaver .txt has an unquoted python dict in the final 'meta' column,
                # which may contain commas. Parse by splitting only the first 5 commas.
                t_list: list[float] = []
                v_list: list[float] = []
                x_list: list[float] = []
                y_list: list[float] = []
                z_list: list[float] = []

                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    header = f.readline()
                    # If the file doesn't have a header, treat it as data.
                    if header and ("timestamp" not in header.lower()):
                        # rewind
                        f.seek(0)
                    for ln in f:
                        ln = ln.strip()
                        if not ln:
                            continue
                        if ln.startswith("#"):
                            continue
                        parts = ln.split(",", 5)
                        if len(parts) < 2:
                            continue

                        def _to_float(s: str) -> float:
                            s = (s or "").strip()
                            if s == "":
                                return float("nan")
                            try:
                                return float(s)
                            except Exception:
                                return float("nan")

                        t_list.append(_to_float(parts[0]))
                        v_list.append(_to_float(parts[1]))
                        x_list.append(_to_float(parts[2]) if len(parts) > 2 else float("nan"))
                        y_list.append(_to_float(parts[3]) if len(parts) > 3 else float("nan"))
                        z_list.append(_to_float(parts[4]) if len(parts) > 4 else float("nan"))

                if not t_list:
                    raise ValueError("No numeric rows found")

                times = np.asarray(t_list, dtype=float)
                vals = np.asarray(v_list, dtype=float)
                xs = np.asarray(x_list, dtype=float)
                ys = np.asarray(y_list, dtype=float)
                zs = np.asarray(z_list, dtype=float)

            det_id = self._infer_loaded_detector_id(path, detector_from_file)
            try:
                # Show only this detector when loading a single stream.
                self.set_selected_detectors([det_id])
            except Exception:
                pass

            # Decide whether this looks like multi-axis data (has usable X+Y)
            finite_vals = np.isfinite(vals) if vals is not None else None
            finite_xy = None
            try:
                if xs is not None and ys is not None:
                    finite_xy = np.isfinite(xs) & np.isfinite(ys)
            except Exception:
                finite_xy = None

            looks_like_scan = False
            try:
                if finite_xy is not None and finite_vals is not None:
                    n_good = int(np.sum(finite_xy & finite_vals))
                    looks_like_scan = n_good >= 4
            except Exception:
                looks_like_scan = False

            if looks_like_scan:
                # Clear prior scan/strip data so the loaded scan is what renders.
                try:
                    self.reset_1d_detector()
                except Exception:
                    pass
                try:
                    self.reset_multiaxis()
                except Exception:
                    pass

                self.register_detector(det_id)

                mask = np.isfinite(vals)
                if xs is not None:
                    mask = mask & np.isfinite(xs)
                if ys is not None:
                    mask = mask & np.isfinite(ys)
                coords: list[tuple[dict, float]] = []
                zvals: set[float] = set()
                for i in np.where(mask)[0]:
                    st: dict = {}
                    try:
                        st["X"] = float(xs[i])
                        st["Y"] = float(ys[i])
                        if zs is not None and np.isfinite(zs[i]):
                            zf = float(zs[i])
                            st["Z"] = zf
                            zvals.add(zf)
                    except Exception:
                        continue
                    try:
                        coords.append((st, float(vals[i])))
                    except Exception:
                        pass

                self.multi_coords[det_id] = coords
                self._multi_dirty = True
                self._last_multi_render = 0.0
                self._z_values_set = set(zvals)
                self._z_values = sorted(self._z_values_set)
                try:
                    self.z_slider.setMaximum(max(0, len(self._z_values) - 1))
                except Exception:
                    pass

                # Switch to detector view and render once immediately.
                self._set_detector_view()
                try:
                    self._refresh_xaxis_options()
                except Exception:
                    pass
                try:
                    self._update_multiaxis_visualization()
                except Exception:
                    pass
                try:
                    n_pts = len(coords)
                    self.status_message.emit(
                        f"Loaded scan: {Path(path).name}  ({n_pts} points, detector: {det_id})", 8000
                    )
                except Exception:
                    pass

            else:
                # Treat as strip chart (value vs time)
                try:
                    self.prepare_strip_chart_plot()
                except Exception:
                    try:
                        self.reset_multiaxis()
                    except Exception:
                        pass

                self.register_detector(det_id)

                # Use seconds relative to first sample for a clean x-axis.
                try:
                    t0 = float(times[0])
                except Exception:
                    t0 = 0.0
                try:
                    t_rel = np.asarray(times, dtype=float) - t0
                except Exception:
                    t_rel = np.arange(len(vals), dtype=float)

                # Expand window size so loaded traces are visible (cap to UI limit)
                try:
                    desired = int(min(max(len(vals), self._window_size), 10000))
                    if desired != self._window_size:
                        try:
                            self.window_spin.blockSignals(True)
                            self.window_spin.setValue(desired)
                        finally:
                            self.window_spin.blockSignals(False)
                        self.set_window_size(desired)
                except Exception:
                    pass

                mask = np.isfinite(vals)
                try:
                    t_plot = list(t_rel[mask])
                    v_plot = list(vals[mask])
                except Exception:
                    t_plot = list(t_rel)
                    v_plot = list(vals)

                self._detector_times[det_id] = deque(t_plot, maxlen=self._window_size)
                self._detector_buffers[det_id] = deque(v_plot, maxlen=self._window_size)

                # Prefer camera view for strip chart mode (keeps camera panel visible);
                # plot is always visible underneath.
                self._set_camera_view()
                try:
                    n_pts = len(t_plot)
                    self.status_message.emit(
                        f"Loaded strip chart: {Path(path).name}  ({n_pts} samples, detector: {det_id})", 8000
                    )
                except Exception:
                    pass

        except Exception as e:
            try:
                self.status_message.emit(f"Load failed: {Path(path).name} — {e}", 8000)
            except Exception:
                pass
            QtWidgets.QMessageBox.warning(self, "Load Data", f"Failed to load: {path}\n\nError: {e}")

    def _load_multichannel_h5(self, path: str) -> None:
        """Load all detectors from a multi-channel HDF5 file."""
        h5_helpers = _load_multichannel_h5()
        if h5_helpers is None:
            QtWidgets.QMessageBox.warning(self, "Load Data", "multichannel_h5 module not available.")
            return
        try:
            channels = h5_helpers.load_phased(path)
        except Exception as e:
            self.status_message.emit(f"Load failed: {Path(path).name} — {e}", 8000)
            QtWidgets.QMessageBox.warning(self, "Load Data", f"Failed to load: {path}\n\n{e}")
            return

        if not channels:
            self.status_message.emit(f"No channels found in {Path(path).name}", 6000)
            return

        # Reset prior data
        try:
            self.reset_1d_detector()
        except Exception:
            pass
        try:
            self.reset_multiaxis()
        except Exception:
            pass

        det_ids = list(channels.keys())
        try:
            self.set_selected_detectors(det_ids)
        except Exception:
            pass

        total_pts = 0
        for det_id, arr in channels.items():
            # arr columns: [timestamp, value, x, y, z]
            if arr.ndim != 2 or arr.shape[1] < 2:
                continue
            vals = arr[:, 1]
            xs = arr[:, 2] if arr.shape[1] > 2 else None
            ys = arr[:, 3] if arr.shape[1] > 3 else None
            zs = arr[:, 4] if arr.shape[1] > 4 else None
            temps = arr[:, 5] if arr.shape[1] > 5 else None

            finite_vals = np.isfinite(vals)
            has_xy = (xs is not None and ys is not None and
                      np.any(np.isfinite(xs) & np.isfinite(ys) & finite_vals))

            self.register_detector(det_id)

            if has_xy:
                coords: list[tuple[dict, float]] = []
                zvals: set[float] = set()
                for i in range(len(vals)):
                    if not np.isfinite(vals[i]):
                        continue
                    st: dict = {}
                    try:
                        st["X"] = float(xs[i])
                        st["Y"] = float(ys[i])
                        if zs is not None and np.isfinite(zs[i]):
                            zf = float(zs[i])
                            st["Z"] = zf
                            zvals.add(zf)
                        if temps is not None and np.isfinite(temps[i]):
                            st["temperature"] = float(temps[i])
                    except Exception:
                        continue
                    coords.append((st, float(vals[i])))
                self.multi_coords[det_id] = coords
                total_pts += len(coords)
                for z in zvals:
                    self._z_values_set.add(z)
            else:
                # strip-chart channel
                times = arr[:, 0]
                t0 = float(times[0]) if len(times) > 0 else 0.0
                t_rel = times - t0
                mask = np.isfinite(vals)
                self._detector_times[det_id] = deque(t_rel[mask].tolist(), maxlen=self._window_size)
                self._detector_buffers[det_id] = deque(vals[mask].tolist(), maxlen=self._window_size)
                total_pts += int(mask.sum())

        if self.multi_coords:
            self._z_values = sorted(self._z_values_set)
            try:
                self.z_slider.setMaximum(max(0, len(self._z_values) - 1))
            except Exception:
                pass
            self._multi_dirty = True
            self._last_multi_render = 0.0
            self._set_detector_view()
            try:
                self._refresh_xaxis_options()
            except Exception:
                pass
            try:
                self._update_multiaxis_visualization()
            except Exception:
                pass
        else:
            self._set_camera_view()

        self.status_message.emit(
            f"Loaded {len(det_ids)} channel(s) from {Path(path).name}  ({total_pts} points)", 8000
        )

    def _capture_display_layout(self) -> dict:
        """Return a snapshot of the current display settings.

        Captured state
        --------------
        view_mode      : "camera" | "detector"
        xaxis          : current X-axis combo text
        z_slider       : z-slider integer value
        draw_lines     : bool
        window_size    : int
        """
        snap: dict = {}
        try:
            snap["view_mode"] = str(getattr(self, "view_mode", "camera"))
        except Exception:
            snap["view_mode"] = "camera"
        try:
            snap["xaxis"] = self.xaxis_combo.currentText()
        except Exception:
            snap["xaxis"] = "Index"
        try:
            snap["z_slider"] = self.z_slider.value()
        except Exception:
            snap["z_slider"] = 0
        try:
            snap["draw_lines"] = bool(self.draw_lines_cb.isChecked())
        except Exception:
            snap["draw_lines"] = True
        try:
            snap["window_size"] = int(self._window_size)
        except Exception:
            snap["window_size"] = 200
        return snap

    def get_display_layout_json(self) -> str:
        """Return the current display layout as a JSON string for embedding in HDF5 headers."""
        import json as _json
        try:
            return _json.dumps(self._capture_display_layout())
        except Exception:
            return "{}"

    def _restore_display_layout(self, snap: dict) -> None:
        """Restore display settings from a snapshot produced by _capture_display_layout.

        Does NOT emit view_changed — the caller (_on_load_data) emits it once
        after all layout decisions have been made.
        """
        try:
            mode = snap.get("view_mode", "camera")
            self._apply_view_mode(mode, emit_signal=False)
        except Exception:
            pass

        # Restore X-axis selection — the combo may have been repopulated by the
        # load, so we try to find the same text first; if missing, keep whatever
        # the load chose.
        try:
            target = snap.get("xaxis", "Index")
            idx = self.xaxis_combo.findText(target)
            if idx >= 0:
                self.xaxis_combo.setCurrentIndex(idx)
        except Exception:
            pass

        try:
            self.z_slider.setValue(int(snap.get("z_slider", 0)))
        except Exception:
            pass

        try:
            self.draw_lines_cb.setChecked(bool(snap.get("draw_lines", True)))
        except Exception:
            pass

        try:
            ws = int(snap.get("window_size", 200))
            self.set_window_size(ws)
            self.window_spin.blockSignals(True)
            self.window_spin.setValue(ws)
            self.window_spin.blockSignals(False)
        except Exception:
            pass

        # Re-render with restored settings
        try:
            self._update_plot()
        except Exception:
            pass

    def _on_keep_layout_toggled(self, checked: bool) -> None:
        """Called when the 'Keep Current Layout When Loading' menu item is toggled."""
        self._load_keep_layout = bool(checked)
        # Keep the action check-state in sync if called programmatically
        try:
            self.keep_layout_action.setChecked(self._load_keep_layout)
        except Exception:
            pass

    def _parse_data_file(self, path: str) -> tuple:
        """Parse one data file.

        Returns
        -------
        (measurement_id | None, {det_id: ndarray(N,6)}, layout_dict | None)

        Output arrays always have exactly 6 columns:
        [timestamp, value, x, y, z, temperature].
        Missing columns are filled with NaN.

        Supported formats:
          • multi-channel HDF5  (format attr == "multichannel_stream")
          • single-channel HDF5 (StreamSaver format, dataset 'data')
          • camera HDF5         (dataset 'images' or legacy 'image')
          • txt / csv           (comma-separated, optional header)
          • npy                 (2-D float array)
        """
        if measurement_loader is None:
            raise RuntimeError("Measurement data loader is unavailable")
        return measurement_loader.load_data_file(path)

<<<<<<< HEAD
        p = Path(path)
        channels: dict[str, np.ndarray] = {}
        mid: str | None = None
        layout: dict | None = None

        if p.suffix.lower() in (".h5", ".hdf5"):
            with h5py.File(path, "r") as f:
                raw_mid = f.attrs.get("measurement_id", None)
                mid = str(raw_mid) if raw_mid is not None else None

                # Read saved display layout (JSON string)
                raw_layout = f.attrs.get("display_layout", None)
                if raw_layout is not None:
                    try:
                        layout = _json.loads(str(raw_layout))
                    except Exception:
                        layout = None

                if str(f.attrs.get("format", "")) == "multichannel_stream":
                    # Keep sequence phases separate because each may use
                    # different scan axes and cannot be plotted as one grid.
                    h5_helpers = _load_multichannel_h5()
                    if h5_helpers is not None:
                        channels = h5_helpers.load_phased(path)
                    else:
                        dets_grp = f.get("detectors")
                        if dets_grp:
                            for det_id in dets_grp:
                                ds = dets_grp[det_id].get("data")
                                if ds is not None:
                                    channels[det_id] = np.asarray(ds[:], dtype=float)
                elif "data" in f:
                    # single-channel StreamSaver format
                    arr = np.asarray(f["data"][:], dtype=float)
                    if arr.ndim == 1:
                        arr = arr.reshape(1, -1)
                    raw_det = f["data"].attrs.get("detector", None)
                    det_id = (
                        str(raw_det)
                        if raw_det is not None
                        else self._infer_loaded_detector_id(path, None)
                    )
                    channels[det_id] = arr
                else:
                    raise KeyError("No 'data' dataset or 'detectors' group found")

        elif p.suffix.lower() in (".txt", ".csv"):
            def _f(s: str) -> float:
                s = (s or "").strip()
                if not s:
                    return float("nan")
                try:
                    return float(s)
                except Exception:
                    return float("nan")

            t_list: list[float] = []
            v_list: list[float] = []
            x_list: list[float] = []
            y_list: list[float] = []
            z_list: list[float] = []
            temp_list: list[float] = []
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                header = fh.readline()
                if header and "timestamp" not in header.lower():
                    fh.seek(0)
                for ln in fh:
                    ln = ln.strip()
                    if not ln or ln.startswith("#"):
                        continue
                    # Keep optional meta payload grouped in the final field.
                    # Format can be: timestamp,value,x,y,z,temperature,meta
                    parts = ln.split(",", 6)
                    if len(parts) < 2:
                        continue
                    t_list.append(_f(parts[0]))
                    v_list.append(_f(parts[1]))
                    x_list.append(_f(parts[2]) if len(parts) > 2 else float("nan"))
                    y_list.append(_f(parts[3]) if len(parts) > 3 else float("nan"))
                    z_list.append(_f(parts[4]) if len(parts) > 4 else float("nan"))
                    temp_list.append(_f(parts[5]) if len(parts) > 5 else float("nan"))
            if not t_list:
                raise ValueError("No numeric rows found")
            arr = np.column_stack([
                np.asarray(t_list, float),
                np.asarray(v_list, float),
                np.asarray(x_list, float),
                np.asarray(y_list, float),
                np.asarray(z_list, float),
                np.asarray(temp_list, float),
            ])
            # infer det_id from filename pattern  YYYYMMDD__<id>__stream
            name_parts = p.stem.split("__")
            det_id = name_parts[1] if len(name_parts) >= 2 else p.stem
            channels[det_id] = arr

        elif p.suffix.lower() == ".npy":
            arr = np.load(path)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            channels[p.stem] = arr

        else:
            raise ValueError(f"Unsupported file format: {p.suffix!r}")

        # Normalise every array to exactly (N, 6)
        for k, a in list(channels.items()):
            if a.ndim == 1:
                a = a.reshape(1, -1)
            if a.shape[1] < 6:
                pad = np.full((a.shape[0], 6 - a.shape[1]), float("nan"))
                a = np.hstack([a, pad])
            channels[k] = a

        if not channels:
            raise ValueError("No channel data could be extracted from the file")

        return mid, channels, layout
=======
    def _show_loaded_camera_frames(
        self, frames: np.ndarray, timestamps: np.ndarray | None = None
    ) -> None:
        """Show a loaded HDF5 frame stack in ImageView with its frame slider."""
        if frames.ndim not in (3, 4):
            raise ValueError(
                f"Expected a grayscale or color image stack, got shape {frames.shape}"
            )
        stack = frames.transpose((0, 2, 1) + ((3,) if frames.ndim == 4 else ()))
        x_axis, y_axis = (
            (0, 1)
            if self.image_view.getImageItem().axisOrder == "col-major"
            else (1, 0)
        )
        axes = {
            "t": 0,
            "x": x_axis + 1,
            "y": y_axis + 1,
            "c": 3 if frames.ndim == 4 else None,
        }
        self.image_view.setImage(
            stack,
            axes=axes,
            xvals=timestamps,
            autoLevels=True,
        )
        self.image_view.setCurrentIndex(len(frames) - 1)
        self._camera_has_frame = True
>>>>>>> 5831a8b (multiput improvement of uis)

    def _load_channels_into_view(self, merged: dict) -> None:
        """Display merged {det_id: ndarray(N,6)} in the live tab.

        Channels that have finite X+Y coordinates are treated as scan data
        (multi_coords).  Channels with only timestamp+value become strip-chart
        traces.
        """
        # Reset prior data
        try:
            self.reset_1d_detector()
        except Exception:
            pass
        try:
            self.reset_multiaxis()
        except Exception:
            pass

        det_ids = list(merged.keys())
        try:
            self.set_selected_detectors(det_ids)
        except Exception:
            pass

        has_scan = False

        for det_id, arr in merged.items():
            arr = np.asarray(arr)
            if arr.ndim != 2 or arr.shape[1] < 2:
                continue

            vals = arr[:, 1]
            xs   = arr[:, 2] if arr.shape[1] > 2 else None
            ys   = arr[:, 3] if arr.shape[1] > 3 else None
            zs   = arr[:, 4] if arr.shape[1] > 4 else None
            temps = arr[:, 5] if arr.shape[1] > 5 else None

            finite_vals = np.isfinite(vals)
            has_xy = (
                xs is not None and ys is not None
                and np.any(np.isfinite(xs) & np.isfinite(ys) & finite_vals)
            )

            self.register_detector(det_id)

            if has_xy:
                has_scan = True
                coords: list[tuple[dict, float]] = []
                zvals: set[float] = set()
                for i in range(len(vals)):
                    if not np.isfinite(vals[i]):
                        continue
                    st: dict = {}
                    try:
                        st["X"] = float(xs[i])
                        st["Y"] = float(ys[i])
                        if zs is not None and np.isfinite(zs[i]):
                            zf = float(zs[i])
                            st["Z"] = zf
                            zvals.add(zf)
                        if temps is not None and np.isfinite(temps[i]):
                            st["temperature"] = float(temps[i])
                    except Exception:
                        continue
                    coords.append((st, float(vals[i])))
                self.multi_coords[det_id] = coords
                for z in zvals:
                    self._z_values_set.add(z)
            else:
                # strip-chart trace
                times = arr[:, 0]
                t0 = float(times[0]) if len(times) > 0 else 0.0
                t_rel = times - t0
                mask = np.isfinite(vals)
                self._detector_times[det_id] = deque(
                    t_rel[mask].tolist(), maxlen=self._window_size
                )
                self._detector_buffers[det_id] = deque(
                    vals[mask].tolist(), maxlen=self._window_size
                )

                # Restore loaded temperature samples for strip-chart files.
                try:
                    if temps is not None:
                        tmask = mask & np.isfinite(temps)
                        self._temperature_times[det_id] = deque(
                            t_rel[tmask].tolist(), maxlen=self._window_size
                        )
                        self._temperature_buffers[det_id] = deque(
                            np.asarray(temps)[tmask].tolist(), maxlen=self._window_size
                        )
                except Exception:
                    pass

        if has_scan:
            self._z_values = sorted(self._z_values_set)
            try:
                self.z_slider.setMaximum(max(0, len(self._z_values) - 1))
            except Exception:
                pass
            self._multi_dirty = True
            self._last_multi_render = 0.0
            # Update internal state only — dock show/hide is handled by the
            # caller (_on_load_data) after layout preference is applied.
            self._apply_view_mode("detector", emit_signal=False)
            try:
                self._refresh_xaxis_options()
            except Exception:
                pass
            try:
                self._update_multiaxis_visualization()
            except Exception:
                pass
        else:
            self._apply_view_mode("camera", emit_signal=False)

    def export_all_channels(self) -> None:
        """Save all currently loaded/acquired multi-channel data to one HDF5 file."""
        h5_helpers = _load_multichannel_h5()
        if h5_helpers is None:
            QtWidgets.QMessageBox.warning(self, "Export", "multichannel_h5 module not available.")
            return
        if not self.multi_coords:
            QtWidgets.QMessageBox.information(self, "Export", "No multi-channel scan data to export.")
            return

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"{ts}__multichannel.h5"
        try:
            default_dir = str(Path(__file__).resolve().parents[2] / "data")
        except Exception:
            default_dir = ""

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export All Channels",
            str(Path(default_dir) / default_name),
            "HDF5 files (*.h5 *.hdf5);;All files (*)",
        )
        if not path:
            return

        try:
            self.status_message.emit(f"Exporting channels to {Path(path).name} …", 0)
            out = h5_helpers.save(path, self.multi_coords)
            self.status_message.emit(
                f"Exported {len(self.multi_coords)} channel(s) → {out.name}", 8000
            )
        except Exception as e:
            self.status_message.emit(f"Export failed: {e}", 8000)
            QtWidgets.QMessageBox.warning(self, "Export", f"Failed to export:\n{e}")

    def get_loaded_replay_source(self):
        """Return loaded replay source as (channels, label, paths), or None."""
        try:
            ch = getattr(self, "_loaded_replay_channels", None)
            if not isinstance(ch, dict) or not ch:
                return None
            label = str(getattr(self, "_loaded_replay_label", None) or "Loaded data")
            paths = list(getattr(self, "_loaded_replay_paths", []) or [])
            channels = {str(k): np.asarray(v, dtype=float).copy() for k, v in ch.items()}
            return channels, label, paths
        except Exception:
            return None

    def set_playback_speed(self, speed: float) -> None:
        """Set playback speed multiplier used by replay."""
        try:
            s = float(speed)
            if s <= 0:
                s = 1.0
        except Exception:
            s = 1.0
        self._replay_speed = s

    def _replay_percent(self) -> int:
        try:
            total = float(self._replay_max_ts - self._replay_min_ts)
            if total <= 0:
                return 100
            elapsed = float(self._replay_paused_elapsed)
            if bool(self._replay_running):
                elapsed += max(0.0, time.time() - float(self._replay_start_wall)) * float(self._replay_speed)
            pct = int(max(0.0, min(100.0, (elapsed / total) * 100.0)))
            return pct
        except Exception:
            return 0

    def _emit_replay_status(self, mode: str) -> None:
        try:
            label = str(getattr(self, "_replay_source_label", None) or "source")
            pct = self._replay_percent()
            if mode == "playing":
                self.status_message.emit(f"Playing {label} - {pct}% at {self._replay_speed:g}x", 0)
            elif mode == "stopped":
                self.status_message.emit(f"Stopped {label} at {pct}%", 8000)
            elif mode == "finished":
                self.status_message.emit(f"Finished {label} - 100%", 8000)
        except Exception:
            pass

    def start_playback(self, channels: dict[str, np.ndarray], source_label: str, speed: float | None = None) -> bool:
        """Start animated playback of merged channels.

        Channels must be arrays with at least [timestamp, value] columns.
        """
        try:
            if speed is not None:
                self.set_playback_speed(float(speed))

            if self._replay_timer is None:
                self._replay_timer = QtCore.QTimer(self)
                self._replay_timer.setInterval(120)
                self._replay_timer.timeout.connect(self._on_replay_tick)

            prepared: dict[str, np.ndarray] = {}
            min_ts = None
            max_ts = None
            for det_id, arr in (channels or {}).items():
                try:
                    a = np.asarray(arr, dtype=float)
                except Exception:
                    continue
                if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] < 2:
                    continue
                if a.shape[1] < 6:
                    pad = np.full((a.shape[0], 6 - a.shape[1]), float("nan"))
                    a = np.hstack([a, pad])
                ts = np.asarray(a[:, 0], dtype=float)
                finite = np.isfinite(ts)
                if np.any(finite):
                    base = float(np.nanmin(ts[finite]))
                    ts = np.where(finite, ts, base)
                else:
                    ts = np.arange(a.shape[0], dtype=float) * 0.05
                a[:, 0] = ts
                order = np.argsort(a[:, 0], kind="mergesort")
                a = a[order]
                t0 = float(a[0, 0])
                t1 = float(a[-1, 0])
                min_ts = t0 if min_ts is None else min(min_ts, t0)
                max_ts = t1 if max_ts is None else max(max_ts, t1)
                prepared[str(det_id)] = a

            if not prepared:
                self.status_message.emit("No source data to play.", 6000)
                return False

            if min_ts is None:
                min_ts = 0.0
            if max_ts is None:
                max_ts = 0.0

            # Normalize all timestamps to start at zero.
            for det_id in list(prepared.keys()):
                prepared[det_id][:, 0] = prepared[det_id][:, 0] - float(min_ts)

            # Reset plot state and prepare detectors.
            try:
                self.reset_multiaxis()
            except Exception:
                pass
            try:
                self.prepare_strip_chart_plot()
            except Exception:
                pass
            try:
                self.reset_1d_detector()
            except Exception:
                pass

            try:
                self.set_selected_detectors(list(prepared.keys()))
            except Exception:
                pass

            for det_id in prepared.keys():
                try:
                    self.register_detector(det_id)
                except Exception:
                    pass

            self._replay_channels = prepared
            self._replay_source_label = str(source_label or "source")
            self._replay_min_ts = 0.0
            self._replay_max_ts = float(max(0.001, float(max_ts - min_ts)))
            self._replay_paused_elapsed = 0.0
            self._replay_start_wall = time.time()
            self._replay_running = True
            self._replay_last_percent = -1
            self._t0 = time.time()

            self._replay_idx = {det_id: 0 for det_id in prepared.keys()}
            self._replay_timer.start()
            self._emit_replay_status("playing")
            return True
        except Exception:
            return False

    def stop_playback(self) -> None:
        """Pause active playback and show paused percentage."""
        try:
            if not bool(self._replay_running):
                self._emit_replay_status("stopped")
                return
            self._replay_paused_elapsed = float(self._replay_paused_elapsed) + (
                max(0.0, time.time() - float(self._replay_start_wall)) * float(self._replay_speed)
            )
            self._replay_running = False
            if self._replay_timer is not None:
                self._replay_timer.stop()
            self._emit_replay_status("stopped")
        except Exception:
            pass

    def _on_replay_tick(self) -> None:
        """Playback timer callback; feeds due samples into existing plot buffers."""
        if not bool(self._replay_running):
            return
        try:
            elapsed = float(self._replay_paused_elapsed) + (
                max(0.0, time.time() - float(self._replay_start_wall)) * float(self._replay_speed)
            )
            cur_t = min(float(self._replay_max_ts), elapsed)

            all_done = True
            ch = self._replay_channels or {}
            for det_id, arr in ch.items():
                idx = int(self._replay_idx.get(det_id, 0))
                n = int(arr.shape[0])
                while idx < n and float(arr[idx, 0]) <= cur_t:
                    row = arr[idx]
                    try:
                        val = float(row[1])
                    except Exception:
                        idx += 1
                        continue
                    if np.isfinite(val):
                        ts = float(self._t0) + float(row[0])
                        temp = None
                        try:
                            if row.shape[0] > 5 and np.isfinite(float(row[5])):
                                temp = float(row[5])
                        except Exception:
                            temp = None
                        self.add_detector_sample(det_id, val, timestamp=ts, temperature=temp)
                    idx += 1
                self._replay_idx[det_id] = idx
                if idx < n:
                    all_done = False

            pct = self._replay_percent()
            if pct != self._replay_last_percent:
                self._replay_last_percent = pct
                self._emit_replay_status("playing")

            if all_done or cur_t >= float(self._replay_max_ts):
                self._replay_paused_elapsed = float(self._replay_max_ts)
                self._replay_running = False
                if self._replay_timer is not None:
                    self._replay_timer.stop()
                self._emit_replay_status("finished")
        except Exception:
            self._replay_running = False
            if self._replay_timer is not None:
                self._replay_timer.stop()

    def _on_draw_lines_toggled(self, checked: bool) -> None:
        """Toggle connecting lines between data points in the multi-axis plot."""
        self._draw_lines = bool(checked)
        # Force immediate re-render with updated line style.
        self._multi_dirty = True
        self._last_multi_render = 0.0

    def _on_follow_strip_x_toggled(self, checked: bool) -> None:
        """Toggle whether the strip-chart x-axis follows the newest samples."""
        self._follow_strip_x_window = bool(checked)
        if checked:
            try:
                self._follow_strip_chart_window()
            except Exception:
                pass

    def set_xaxis(self, name: str):
        if not hasattr(self, 'xaxis_combo'):
            return
        if name is None:
            return
        idx = self.xaxis_combo.findText(name)
        if idx < 0:
            # add it
            self.xaxis_combo.addItem(name)
            idx = self.xaxis_combo.findText(name)
        if idx >= 0:
            self.xaxis_combo.setCurrentIndex(idx)

    # -----------------------------
    # camera image callback
    # -----------------------------
    @QtCore.pyqtSlot(object, dict)
    def update_image(self, img, meta: dict):
        if self.view_mode == "camera":
            frame = np.asarray(img)
            if frame.ndim >= 2:
                frame = frame.transpose((1, 0) + tuple(range(2, frame.ndim)))

            current_range = None
            if self._camera_has_frame:
                current_range = self.image_view.getView().viewRange()
            self.image_view.setImage(
                frame,
                autoRange=not self._camera_has_frame,
                autoLevels=True,
            )
            if current_range is not None:
                self.image_view.getView().setRange(
                    xRange=current_range[0],
                    yRange=current_range[1],
                    padding=0,
                )
            self._camera_has_frame = True

    # -----------------------------
    # 1D detector callback
    # -----------------------------
    @QtCore.pyqtSlot(str, float, float)
    def add_detector_sample_qt(self, detector_id: str, value: float, timestamp: float):
        """Qt-invokable wrapper around add_detector_sample.

        QMetaObject.invokeMethod requires the target to be registered in the
        Qt meta-object system with a matching signature.
        """
        self.add_detector_sample(detector_id, value, timestamp)

    @QtCore.pyqtSlot(str, float, float, float)
    def add_detector_sample_qt_temp(self, detector_id: str, value: float, timestamp: float, temperature: float):
        """Qt-invokable wrapper around add_detector_sample including temperature."""
        self.add_detector_sample(detector_id, value, timestamp, temperature)

    @QtCore.pyqtSlot(str, float, float, object)
    def add_detector_sample_qt_meta(self, detector_id: str, value: float, timestamp: float, meta):
        """Qt-invokable wrapper that carries detector sample metadata."""
        temperature = None
        measurement_kind = None
        try:
            if isinstance(meta, dict) and meta.get("temperature", None) is not None:
                temperature = float(meta.get("temperature"))
            if isinstance(meta, dict) and meta.get("measurement_kind", None) is not None:
                measurement_kind = str(meta.get("measurement_kind")).strip().lower()
        except Exception:
            temperature = None
            measurement_kind = None
        self.add_detector_sample(detector_id, value, timestamp, temperature, measurement_kind)

    def add_detector_sample(
        self,
        detector_id: str,
        value: float,
        timestamp: float | None = None,
        temperature: float | None = None,
        measurement_kind: str | None = None,
    ):
        """Add a sample for a named detector. timestamp in seconds. Thread-safe caller should use queued calls."""
        det_id = self._map_and_filter_detector_id(detector_id)
        if det_id is None:
            return
        if timestamp is None:
            timestamp = time.time()
        t_rel = timestamp - self._t0
        # ensure buffers and UI exist
        if det_id not in self._detector_buffers:
            self.register_detector(det_id)

        kind = str(measurement_kind or "voltage").strip().lower()
        if kind == "resistance":
            self._resistance_times[det_id].append(t_rel)
            self._resistance_buffers[det_id].append(value)
        else:
            self._detector_times[det_id].append(t_rel)
            self._detector_buffers[det_id].append(value)
        try:
            if np.isfinite(float(value)):
                self._detector_display_recent.setdefault(det_id, deque(maxlen=5000)).append((float(t_rel), float(value)))
        except Exception:
            pass
        if temperature is not None:
            try:
                t = float(temperature)
                if np.isfinite(t):
                    self._temperature_times[det_id].append(t_rel)
                    self._temperature_buffers[det_id].append(t)
                    lbl = self._detector_labels.get(det_id)
                    if lbl is not None:
                        # Only show temperature in multiaxis mode, not in strip mode
                        if getattr(self, "_plot_mode", "strip") != "strip":
                            lbl.setText(f"{det_id}  T={t:6.2f}")
                        else:
                            lbl.setText(detector_id)
                    self._update_temperature_legend_visibility()
            except Exception:
                pass

    # -----------------------------
    # multi-axis detector callback
    # -----------------------------
    def queue_multiaxis_sample(self, detector_id: str, state: dict, value: float):
        """Called from worker thread: push sample into thread-safe queue.

        The state dict must already be a copy (not a live reference).
        The GUI timer drains this queue via _update_plot().
        """
        det_id = self._map_and_filter_detector_id(detector_id)
        if det_id is None:
            return
        self._multiaxis_queue.append((det_id, state, value))

    def add_multiaxis_detector(self, detector_id: str, state: dict, value: float):
        """Append a multi-axis sample for a specific detector id."""
        self.multi_coords.setdefault(detector_id, []).append((state.copy(), value))
        self._multi_dirty = True
        
        # Update detector image panel with scan data for tooltips
        if hasattr(self, 'detector_image_panel') and self.detector_image_panel:
            # Extract position for tooltip
            position = (state.get('X', 0), state.get('Y', 0), state.get('Z', 0))
            # Append to existing scan data instead of replacing
            self.detector_image_panel.append_scan_data(detector_id, position, value)
            
            # Update scan dimensions for coordinate mapping
            scan_dims = self._get_scan_dimensions_from_coords()
            if scan_dims:
                self.detector_image_panel.set_scan_dimensions(scan_dims)
        
        # Process with plugins if available
        self._process_with_plugins(detector_id, state, value)
        
        # update Z slider range if Z present — O(1) per sample using a tracked set
        if "Z" in state:
            z_val = state["Z"]
            if z_val not in self._z_values_set:
                self._z_values_set.add(z_val)
                self._z_values = sorted(self._z_values_set)
                self.z_slider.setMaximum(max(0, len(self._z_values) - 1))
    
    def _get_scan_dimensions_from_coords(self) -> dict:
        """Extract scan dimensions from multi_coords data.
        
        Returns:
            dict: Scan dimensions with x_positions, y_positions, dim_x, dim_y
        """
        if not self.multi_coords:
            return None
        
        try:
            # Collect all unique positions
            all_x_positions = set()
            all_y_positions = set()
            
            for coord_list in self.multi_coords.values():
                for state, value in coord_list:
                    x = state.get('X', 0)
                    y = state.get('Y', 0)
                    all_x_positions.add(x)
                    all_y_positions.add(y)
            
            if not all_x_positions or not all_y_positions:
                return None
            
            x_positions = sorted(all_x_positions)
            y_positions = sorted(all_y_positions)
            
            return {
                'x_positions': x_positions,
                'y_positions': y_positions,
                'dim_x': len(x_positions),
                'dim_y': len(y_positions)
            }
        except Exception as e:
            print(f"[LiveTab] Error extracting scan dimensions: {e}")
            return None
    
    def _process_with_plugins(self, detector_id: str, state: dict, value: float):
        """Process detector data with loaded plugins."""
        try:
            # Try to get plugin manager from main window
            from plugins.plugin_manager import get_plugin_manager
            plugin_manager = get_plugin_manager()
            
            if not plugin_manager or not plugin_manager.get_all_plugins():
                return
            
            # Create plugin data container
            from plugins.base_plugin import PluginData
            import numpy as np
            
            # Collect current detector data
            detector_data = {}
            for det_id in self.multi_coords.keys():
                if self.multi_coords[det_id]:
                    latest_state, latest_value = self.multi_coords[det_id][-1]
                    detector_data[det_id] = np.array([latest_value])
            
            # Create timestamps array
            timestamps = np.array([state.get("timestamp", 0)])
            
            plugin_data = PluginData(
                detector_data=detector_data,
                positions=state,
                timestamps=timestamps,
                detector_id=detector_id,
                detector_ids=list(self.multi_coords.keys())
            )
            
            # Process with enabled plugins
            results = plugin_manager.process_data_with_plugins(plugin_data)
            
            # Check for movement commands
            movement_commands = plugin_manager.get_movement_commands(plugin_data)
            
            if movement_commands:
                # Emit signal for main window to handle movement
                self.plugin_movement_commands.emit(movement_commands)
                
        except Exception as e:
            # Silently fail to avoid disrupting main data flow
            pass

    # -----------------------------
    # periodic plot update
    # -----------------------------
    def _update_plot(self):
        # Drain multi-axis samples queued from the worker thread.
        # Batching all pending samples before rendering avoids signal-queue
        # overflow and ensures the heatmap reflects the latest data.
        while self._multiaxis_queue:
            try:
                det_id, state, value = self._multiaxis_queue.popleft()
                self.add_multiaxis_detector(det_id, state, value)
            except IndexError:
                break
            except Exception:
                pass

        # 1D detector plot (strip-chart)
        # When a multi-axis run is active, the shared plot is repurposed for
        # numeric scan plotting; do not update or recreate strip-chart curves.
        if (self._detector_times or self._resistance_times) and not self.multi_coords:
            any_1d_data = False
            any_temp_data = False
            any_res_data = False
            # update each detector curve
            for det_id in sorted(set(self._detector_times.keys()) | set(self._resistance_times.keys())):
                times = self._detector_times.get(det_id, [])
                vals = self._detector_buffers.get(det_id, [])
                display_offset = self._effective_display_offset(det_id)
                curve = self._detector_curves.get(det_id)
                try:
                    # If the shared plot was cleared/repurposed, a curve object may
                    # still exist in the dict but no longer be attached to the scene.
                    if curve is None or curve.scene() is None:
                        pen = None
                        try:
                            if curve is not None:
                                pen = curve.opts.get("pen")
                        except Exception:
                            pen = None
                        if pen is None:
                            pen = pg.mkPen(color=(255, 255, 255), width=2)
                        curve = self.plot_widget.plot([], [], pen=pen, name=det_id)
                        self._detector_curves[det_id] = curve

                    disp_vals = list(vals)
                    if display_offset != 0.0:
                        try:
                            disp_vals = [float(v) - display_offset for v in vals]
                        except Exception:
                            disp_vals = list(vals)
                    curve.setData(list(times), disp_vals)
                    try:
                        if len(times) > 0:
                            any_1d_data = True
                    except Exception:
                        pass
                except Exception:
                    pass

                try:
                    r_times = self._resistance_times.get(det_id, [])
                    r_vals = self._resistance_buffers.get(det_id, [])
                    r_curve = self._resistance_curves.get(det_id)
                    if r_curve is None or r_curve.scene() is None:
                        r_pen = pg.mkPen(color=(255, 255, 255), width=2, style=QtCore.Qt.PenStyle.DotLine)
                        r_curve = pg.PlotDataItem([], [], pen=r_pen, name=f"{det_id} (res)")
                        self._res_viewbox.addItem(r_curve)
                        self._resistance_curves[det_id] = r_curve
                    disp_r_vals = list(r_vals)
                    if display_offset != 0.0:
                        try:
                            disp_r_vals = [float(v) - display_offset for v in r_vals]
                        except Exception:
                            disp_r_vals = list(r_vals)
                    r_curve.setData(list(r_times), disp_r_vals)
                    r_curve.setVisible(bool(self._is_detector_visible(det_id) and getattr(self, "_res_axis_visible", True)))
                    if len(r_times) > 0:
                        any_res_data = True
                except Exception:
                    pass

                # update temperature traces on right axis
                try:
                    t_times = self._temperature_times.get(det_id, [])
                    t_vals = self._temperature_buffers.get(det_id, [])
                    t_curve = self._temperature_curves.get(det_id)
                    if t_curve is None or t_curve.scene() is None:
                        t_pen = None
                        try:
                            if t_curve is not None:
                                t_pen = t_curve.opts.get("pen")
                        except Exception:
                            t_pen = None
                        if t_pen is None:
                            t_pen = pg.mkPen(color=(255, 255, 255), width=1, style=QtCore.Qt.PenStyle.DashLine)
                        t_curve = pg.PlotDataItem([], [], pen=t_pen, name=f"{det_id} (temp)")
                        self._temp_viewbox.addItem(t_curve)
                        self._temperature_curves[det_id] = t_curve

                    t_curve.setData(list(t_times), list(t_vals))
                    t_curve.setVisible(bool(self._is_detector_visible(det_id) and getattr(self, "_temp_axis_visible", True)))
                    if len(t_times) > 0:
                        any_temp_data = True
                except Exception:
                    pass

            # Show legend only once we actually have data points.
            try:
                self._set_legend_visible(bool(any_1d_data))
            except Exception:
                pass

            try:
                self._follow_strip_chart_window()
            except Exception:
                pass

            if any_temp_data and getattr(self, "_follow_strip_x_window", True):
                try:
                    self._fit_temperature_y_range()
                except Exception:
                    pass
            if any_res_data and getattr(self, "_follow_strip_x_window", True):
                try:
                    self._fit_resistance_y_range()
                except Exception:
                    pass

            try:
                self._update_temperature_legend_visibility()
            except Exception:
                pass

        # multi-axis visualization (heatmap + numeric plot)
        # Throttle to avoid UI slowdown on large scans; update regardless of view mode
        # so the heatmap is ready when the user switches to detector view.
        try:
            now = time.time()
            if self.multi_coords and self._multi_dirty and (now - self._last_multi_render) >= 0.25:
                self._last_multi_render = now
                self._multi_dirty = False
                self._update_multiaxis_visualization()
                # When the Strip Chart owns the Live plot, only the heatmap /
                # detector images update for the multi-axis scan. Do not switch
                # the plot into multi-axis numeric mode or change the x-axis
                # label — the running strip chart's time plot stays in control.
                if getattr(self, "_strip_owns_plot", False):
                    return
                # numeric plot: detector value vs. selected axis
                xaxis = self.xaxis_combo.currentText() if hasattr(self, 'xaxis_combo') else 'Index'

                # On entry to multi-axis numeric plotting, clear the plot once so
                # we don't end up with *both* strip-chart curves and scan curves
                # (which would duplicate legend entries).
                try:
                    if getattr(self, "_plot_mode", "strip") != "multiaxis":
                        self._plot_mode = "multiaxis"
                        self._clear_plot_and_legend()
                        # Reset detector labels to show temperature in multiaxis mode
                        for det_id, lbl in self._detector_labels.items():
                            try:
                                lbl.setText(det_id)  # Will be updated with T=... when data arrives
                            except Exception:
                                pass
                        # First data has arrived: refresh x-axis options so the
                        # preferred x-axis (set before data existed) gets applied.
                        self._refresh_xaxis_options()
                except Exception:
                    pass

                any_curve = False
                any_temp_curve = False
                any_res_curve = False
                updated: set[str] = set()
                temp_updated: set[str] = set()
                res_updated: set[str] = set()
                plotted_xs: list[list[float]] = []
                for det_id, det_list in self.multi_coords.items():
                    if not self._is_detector_visible(det_id):
                        continue
                    if not det_list:
                        continue
                    display_offset = self._effective_display_offset(det_id)
                    try:
                        sample_kind = str(det_list[0][0].get("measurement_kind", "voltage")).strip().lower()
                    except Exception:
                        sample_kind = "voltage"
                    xs = []
                    ys = []
                    t_xs = []
                    t_ys = []
                    for idx, (s, v) in enumerate(det_list):
                        if not np.isfinite(v):
                            continue
                        if xaxis == 'Index':
                            x_val = idx
                        else:
                            val = None
                            try:
                                val = s.get(xaxis)
                            except Exception:
                                val = None
                            x_val = float(val) if val is not None else idx
                        xs.append(x_val)
                        ys.append(v)
                        try:
                            temp = s.get("temperature", None)
                            if temp is not None and np.isfinite(float(temp)):
                                t_xs.append(x_val)
                                t_ys.append(float(temp))
                        except Exception:
                            pass
                    if xs:
                        plotted_xs.append(list(xs))
                        # Reuse the existing per-detector curve objects. If the
                        # plot was cleared, recreate them once.
                        curve_dict = self._resistance_curves if sample_kind == "resistance" else self._detector_curves
                        parent_vb = self._res_viewbox if sample_kind == "resistance" else None
                        default_pen = pg.mkPen(color=(255, 255, 255), width=2, style=QtCore.Qt.PenStyle.DotLine) if sample_kind == "resistance" else pg.mkPen(color=(255, 255, 255), width=2)
                        curve = curve_dict.get(det_id)
                        if curve is None or curve.scene() is None:
                            reg_pen = None
                            try:
                                if curve is not None:
                                    reg_pen = curve.opts.get('pen')
                            except Exception:
                                reg_pen = None
                            if reg_pen is None:
                                reg_pen = default_pen
                            if parent_vb is None:
                                curve = self.plot_widget.plot([], [], pen=pg.mkPen(reg_pen, width=2), name=det_id)
                            else:
                                curve = pg.PlotDataItem([], [], pen=reg_pen, name=f"{det_id} (res)")
                                parent_vb.addItem(curve)
                            curve_dict[det_id] = curve

                        # Apply line/dot style based on toggle
                        draw_lines = getattr(self, '_draw_lines', True)
                        try:
                            existing_pen = curve.opts.get('pen')
                            if draw_lines:
                                curve.setPen(existing_pen)
                                curve.setSymbol(None)
                            else:
                                curve.setPen(None)
                                curve.setSymbol('o')
                                curve.setSymbolSize(5)
                                sp = pg.mkPen(existing_pen) if existing_pen else pg.mkPen(color=(255, 255, 255))
                                curve.setSymbolPen(sp)
                                curve.setSymbolBrush(sp.color())
                        except Exception:
                            pass

                        try:
                            can_show = bool(self._is_detector_visible(det_id))
                            if sample_kind == "resistance":
                                can_show = can_show and bool(getattr(self, "_res_axis_visible", True))
                            curve.setVisible(can_show)
                        except Exception:
                            pass
                        try:
                            disp_ys = list(ys)
                            if display_offset != 0.0:
                                try:
                                    disp_ys = [float(v) - display_offset for v in ys]
                                except Exception:
                                    disp_ys = list(ys)
                            curve.setData(xs, disp_ys)
                        except Exception:
                            pass

                        if sample_kind == "resistance":
                            any_res_curve = True
                            res_updated.add(det_id)
                        else:
                            any_curve = True
                            updated.add(det_id)

                        try:
                            dlbl = self._detector_labels.get(det_id)
                            if dlbl is not None and t_ys:
                                # Only show temperature in multiaxis mode, not in strip mode
                                if getattr(self, "_plot_mode", "strip") == "multiaxis":
                                    dlbl.setText(f"{det_id}  T={float(t_ys[-1]):6.2f}")
                                else:
                                    dlbl.setText(detector_id)
                        except Exception:
                            pass

                    if t_xs:
                        try:
                            t_curve = self._temperature_curves.get(det_id)
                            if t_curve is None or t_curve.scene() is None:
                                t_pen = None
                                try:
                                    if t_curve is not None:
                                        t_pen = t_curve.opts.get('pen')
                                except Exception:
                                    t_pen = None
                                if t_pen is None:
                                    t_pen = pg.mkPen(color=(255, 255, 255), width=1, style=QtCore.Qt.PenStyle.DashLine)
                                t_curve = pg.PlotDataItem([], [], pen=t_pen, name=f"{det_id} (temp)")
                                self._temp_viewbox.addItem(t_curve)
                                self._temperature_curves[det_id] = t_curve

                            draw_lines = getattr(self, '_draw_lines', True)
                            try:
                                existing_pen = t_curve.opts.get('pen')
                                if draw_lines:
                                    t_curve.setPen(existing_pen)
                                    t_curve.setSymbol(None)
                                else:
                                    t_curve.setPen(None)
                                    t_curve.setSymbol('o')
                                    t_curve.setSymbolSize(5)
                                    sp = pg.mkPen(existing_pen) if existing_pen else pg.mkPen(color=(255, 255, 255))
                                    t_curve.setSymbolPen(sp)
                                    t_curve.setSymbolBrush(sp.color())
                            except Exception:
                                pass

                            t_curve.setVisible(bool(self._is_detector_visible(det_id) and getattr(self, "_temp_axis_visible", True)))
                            t_curve.setData(t_xs, t_ys)
                            any_temp_curve = True
                            temp_updated.add(det_id)
                        except Exception:
                            pass

                try:
                    if any_curve or any_res_curve:
                        self._fit_multiaxis_x_range(plotted_xs)
                except Exception:
                    pass

                # Hide curves that were not updated (e.g., detector hidden/filtered).
                try:
                    for det_id, curve in list(self._detector_curves.items()):
                        if det_id in updated:
                            continue
                        try:
                            curve.setVisible(False)
                        except Exception:
                            pass
                except Exception:
                    pass
                try:
                    for det_id, curve in list(self._resistance_curves.items()):
                        if det_id in res_updated:
                            continue
                        try:
                            curve.setVisible(False)
                        except Exception:
                            pass
                except Exception:
                    pass
                try:
                    for det_id, curve in list(self._temperature_curves.items()):
                        if det_id in temp_updated:
                            continue
                        try:
                            curve.setVisible(False)
                        except Exception:
                            pass
                except Exception:
                    pass
                if any_curve:
                    try:
                        self._set_legend_visible(True)
                    except Exception:
                        pass
                if any_temp_curve and getattr(self, "_follow_multiaxis_x_window", True):
                    try:
                        self._fit_temperature_y_range()
                    except Exception:
                        pass
                if any_res_curve and getattr(self, "_follow_multiaxis_x_window", True):
                    try:
                        self._fit_resistance_y_range()
                    except Exception:
                        pass
                try:
                    self._update_temperature_legend_visibility()
                except Exception:
                    pass
                try:
                    self.plot_widget.setLabel('bottom', xaxis)
                except Exception:
                    pass
        except Exception:
            pass

    # -----------------------------
    # multi-axis visualization logic
    # -----------------------------
    def _update_multiaxis_visualization(self):
        if not self.multi_coords:
            return

        # For each detector, compute its own axes and display in its image view
        for det_id, det_list in self.multi_coords.items():
            if not det_list:
                continue
            if not self._is_detector_visible(det_id):
                continue
            sample_state, _ = det_list[0]
            axes = [a for a in ("X", "Y", "Z") if a in sample_state]

            # find target image view (fallback to main image_view)
            img_view = self._detector_image_views.get(det_id, self.image_view)

            if len(axes) == 1:
                # 1D scan: plot line on per-detector curve
                ax = axes[0]
                coords = [s[ax] for s, _ in det_list]
                display_offset = self._effective_display_offset(det_id)
                vals = [v - display_offset for _, v in det_list]
                try:
                    curve = self._detector_curves.get(det_id)
                    if curve is not None:
                        curve.setData(coords, vals)
                    else:
                        self.plot_curve.setData(coords, vals)
                except Exception:
                    pass

            elif len(axes) == 2:
                ax1, ax2 = axes
                display_offset = self._effective_display_offset(det_id)
                xs = sorted(set(s[ax1] for s, _ in det_list))
                ys = sorted(set(s[ax2] for s, _ in det_list))
                xi = {v: i for i, v in enumerate(xs)}
                yi = {v: i for i, v in enumerate(ys)}

                arr = np.zeros((len(xs), len(ys)), dtype=np.float32)
                for s, v in det_list:
                    try:
                        arr[xi[s[ax1]], yi[s[ax2]]] = v - display_offset
                    except KeyError:
                        pass

                try:
                    # Use a contiguous array for display/caching. Non-contiguous
                    # transpose views can sometimes lead to confusing artifacts
                    # (looks like images are "mixed") depending on downstream
                    # consumers and pyqtgraph versions.
                    img2d = np.ascontiguousarray(arr.T)
                    img_view.setImage(img2d, autoLevels=True)
                    try:
                        self._detector_last_images[det_id] = np.asarray(img2d).copy()
                    except Exception:
                        pass
                    if self._levels[0] is not None and self._levels[1] is not None:
                        img_view.getImageItem().setLevels([self._levels[0], self._levels[1]])
                except Exception:
                    pass

            elif len(axes) == 3:
                ax1, ax2, ax3 = axes
                display_offset = self._effective_display_offset(det_id)
                xs = sorted(set(s[ax1] for s, _ in det_list))
                ys = sorted(set(s[ax2] for s, _ in det_list))
                zs = sorted(set(s[ax3] for s, _ in det_list))
                xi = {v: i for i, v in enumerate(xs)}
                yi = {v: i for i, v in enumerate(ys)}
                zi = {v: i for i, v in enumerate(zs)}

                arr = np.zeros((len(xs), len(ys), len(zs)), dtype=np.float32)
                for s, v in det_list:
                    try:
                        arr[xi[s[ax1]], yi[s[ax2]], zi[s[ax3]]] = v - display_offset
                    except KeyError:
                        pass

                idx = min(max(self.z_slider.value(), 0), len(zs) - 1)
                slice_img = arr[:, :, idx]
                try:
                    img2d = np.ascontiguousarray(slice_img.T)
                    img_view.setImage(img2d, autoLevels=True)
                    try:
                        self._detector_last_images[det_id] = np.asarray(img2d).copy()
                    except Exception:
                        pass
                    if self._levels[0] is not None and self._levels[1] is not None:
                        img_view.getImageItem().setLevels([self._levels[0], self._levels[1]])
                except Exception:
                    pass

        # Update composite overlay if enabled.
        try:
            if getattr(self, 'detector_image_panel', None) and self.detector_image_panel.overlay_enabled():
                self._update_false_color_overlay()
        except Exception:
            pass
    def set_window_size(self, n: int):
        self._window_size = int(n)
        # resize existing buffers
        for k in list(self._detector_buffers.keys()):
            old_vals = list(self._detector_buffers[k])
            old_times = list(self._detector_times[k])
            self._detector_buffers[k] = deque(old_vals[-self._window_size :], maxlen=self._window_size)
            self._detector_times[k] = deque(old_times[-self._window_size :], maxlen=self._window_size)
        for k in list(self._temperature_buffers.keys()):
            old_vals = list(self._temperature_buffers[k])
            old_times = list(self._temperature_times.get(k, []))
            self._temperature_buffers[k] = deque(old_vals[-self._window_size :], maxlen=self._window_size)
            self._temperature_times[k] = deque(old_times[-self._window_size :], maxlen=self._window_size)
        for k in list(self._resistance_buffers.keys()):
            old_vals = list(self._resistance_buffers[k])
            old_times = list(self._resistance_times.get(k, []))
            self._resistance_buffers[k] = deque(old_vals[-self._window_size :], maxlen=self._window_size)
            self._resistance_times[k] = deque(old_times[-self._window_size :], maxlen=self._window_size)

    def set_strip_window_seconds(self, seconds: float) -> None:
        """Set the visible strip-chart x-axis span in seconds."""
        try:
            self._strip_window_seconds = max(0.001, float(seconds))
        except (TypeError, ValueError):
            self._strip_window_seconds = 30.0
        self._follow_strip_chart_window()

    # -----------------------------
    # image hover and levels
    # -----------------------------
    def _on_image_mouse_move(self, pos):
        vb = self.image_view.getView()
        mouse_point = vb.mapSceneToView(pos)
        x = int(round(mouse_point.x()))
        y = int(round(mouse_point.y()))
        img_item = self.image_view.getImageItem()
        try:
            arr = img_item.image
            if arr is None:
                return
            # arr may be transposed depending on how setImage was called (we sometimes use arr.T).
            # Try both orientations and pick a valid pixel value.
            val = None
            try:
                if 0 <= y < arr.shape[0] and 0 <= x < arr.shape[1]:
                    val = float(arr[y, x])
            except Exception:
                val = None

            if val is None:
                try:
                    if 0 <= x < arr.shape[0] and 0 <= y < arr.shape[1]:
                        val = float(arr[x, y])
                        # swap coordinates for accurate display
                        x, y = y, x
                except Exception:
                    val = None

            if val is None:
                return

            # Include Z slice if present
            z_info = ""
            if hasattr(self, "_z_values") and hasattr(self, "z_slider"):
                try:
                    idx = int(self.z_slider.value())
                    if hasattr(self, "_z_values") and 0 <= idx < len(self._z_values):
                        z_info = f" z={self._z_values[idx]}"
                except Exception:
                    z_info = ""

            self.hover_info.emit(f"x={x} y={y}{z_info} value={val:.6g}")
        except Exception:
            return

    def _on_detector_image_mouse_move(self, pos, detector_id: str, img_view: pg.ImageView):
        # Map mouse position relative to a specific detector image view
        try:
            vb = img_view.getView()
            mouse_point = vb.mapSceneToView(pos)
            x = int(round(mouse_point.x()))
            y = int(round(mouse_point.y()))
            img_item = img_view.getImageItem()
            arr = img_item.image
            if arr is None:
                return
            val = None
            try:
                if 0 <= y < arr.shape[0] and 0 <= x < arr.shape[1]:
                    val = float(arr[y, x])
            except Exception:
                val = None

            if val is None:
                try:
                    if 0 <= x < arr.shape[0] and 0 <= y < arr.shape[1]:
                        val = float(arr[x, y])
                        x, y = y, x
                except Exception:
                    val = None

            if val is None:
                return

            z_info = ""
            if hasattr(self, "_z_values") and hasattr(self, "z_slider"):
                try:
                    idx = int(self.z_slider.value())
                    if hasattr(self, "_z_values") and 0 <= idx < len(self._z_values):
                        z_info = f" z={self._z_values[idx]}"
                except Exception:
                    z_info = ""

            self.hover_info.emit(f"{detector_id}: x={x} y={y}{z_info} value={val:.8g}")
        except Exception:
            return

    def increase_upper(self):
        if self._levels[1] is None:
            item = self.image_view.getImageItem()
            try:
                mn, mx = item.getLevels()
            except Exception:
                return
        else:
            mn, mx = self._levels
        self._levels = (mn, mx * 1.1 if mx is not None else None)
        try:
            self.image_view.getImageItem().setLevels([self._levels[0], self._levels[1]])
            # Update spinbox to reflect new value
            if self._levels[1] is not None:
                try:
                    self.level_max_spin.setValue(self._levels[1])
                except Exception:
                    pass
        except Exception:
            pass

    def decrease_upper(self):
        if self._levels[1] is None:
            item = self.image_view.getImageItem()
            try:
                mn, mx = item.getLevels()
            except Exception:
                return
        else:
            mn, mx = self._levels
        self._levels = (mn, mx * 0.9 if mx is not None else None)
        try:
            self.image_view.getImageItem().setLevels([self._levels[0], self._levels[1]])
            # Update spinbox to reflect new value
            if self._levels[1] is not None:
                try:
                    self.level_max_spin.setValue(self._levels[1])
                except Exception:
                    pass
        except Exception:
            pass

    def decrease_lower(self):
        if self._levels[0] is None:
            item = self.image_view.getImageItem()
            try:
                mn, mx = item.getLevels()
            except Exception:
                return
        else:
            mn, mx = self._levels
        self._levels = (mn * 1.1 if mn is not None else None, mx)
        try:
            self.image_view.getImageItem().setLevels([self._levels[0], self._levels[1]])
            # Update spinbox to reflect new value
            if self._levels[0] is not None:
                try:
                    self.level_min_spin.setValue(self._levels[0])
                except Exception:
                    pass
        except Exception:
            pass

    def reset_levels(self):
        self._levels = (None, None)
        try:
            # Auto-range the levels
            image_item = self.image_view.getImageItem()
            if image_item is not None and image_item.image is not None:
                image = image_item.image
                if not isinstance(image, np.ndarray):
                    image = np.asarray(image)
                finite = image[np.isfinite(image)]
                if len(finite) > 0:
                    data_min = float(np.min(finite))
                    data_max = float(np.max(finite))
                    if data_min == data_max:
                        data_min = data_min - 0.5
                        data_max = data_max + 0.5
                    image_item.setLevels(data_min, data_max)
                    # Update spinboxes with auto-calculated values
                    try:
                        self.level_min_spin.setValue(data_min)
                        self.level_max_spin.setValue(data_max)
                    except Exception:
                        pass
        except Exception:
            try:
                self.image_view.getImageItem().setLevels(None, None)
            except Exception:
                pass
        
        # Reset spinboxes to auto if image not available
        try:
            self.level_min_spin.setValue(0.0)
            self.level_max_spin.setValue(0.0)
        except Exception:
            pass

    def _on_level_min_changed(self, value):
        """Handle minimum level spinbox change."""
        if value == 0.0:
            # Auto mode
            self._levels = (None, self._levels[1])
        else:
            self._levels = (value, self._levels[1])
        
        try:
            self.image_view.getImageItem().setLevels([self._levels[0], self._levels[1]])
        except Exception:
            pass

    def _on_level_max_changed(self, value):
        """Handle maximum level spinbox change."""
        if value == 0.0:
            # Auto mode
            self._levels = (self._levels[0], None)
        else:
            self._levels = (self._levels[0], value)
        
        try:
            self.image_view.getImageItem().setLevels([self._levels[0], self._levels[1]])
        except Exception:
            pass

    def _update_false_color_overlay(self, *_args):
        """Build/refresh composite RGB overlay from cached per-detector heatmaps."""
        try:
            if not getattr(self, 'detector_image_panel', None):
                return
            if not self.detector_image_panel.overlay_enabled():
                return
            if not self._detector_last_images:
                return

            # Determine which sources to overlay.
            # Mode A: use all detectors (palette colors)
            # Mode B: explicit R/G/B mapping
            use_all = True
            try:
                use_all = bool(self.detector_image_panel.overlay_use_all_detectors())
            except Exception:
                use_all = True

            overlay_color_mode = "fixed"
            try:
                overlay_color_mode = str(self.detector_image_panel.overlay_color_mode() or "fixed")
            except Exception:
                overlay_color_mode = "fixed"
            if overlay_color_mode not in ("fixed", "cmap"):
                overlay_color_mode = "fixed"

            det_ids: list[str] = []
            channel_map = None
            if use_all:
                # ensure deterministic order
                det_ids = [
                    d
                    for d in self._detector_image_views.keys()
                    if (d in self._detector_last_images) and self._is_detector_visible(d)
                ]
            else:
                try:
                    channel_map = self.detector_image_panel.overlay_channel_map()
                except Exception:
                    channel_map = {"R": None, "G": None, "B": None}
                # in explicit mode, we only need chosen detectors
                det_ids = [
                    d
                    for d in (channel_map.get("R"), channel_map.get("G"), channel_map.get("B"))
                    if d and self._is_detector_visible(d)
                ]

            if not det_ids:
                return

            # all images should share shape; pick first as reference
            ref = self._detector_last_images.get(det_ids[0])
            if ref is None:
                return
            h, w = int(ref.shape[0]), int(ref.shape[1])
            comp = np.zeros((h, w, 3), dtype=np.float32)

            def _norm2d(img2d: np.ndarray) -> np.ndarray:
                arr = np.asarray(img2d, dtype=np.float32)
                finite = np.isfinite(arr)
                if not np.any(finite):
                    return np.zeros((h, w), dtype=np.float32)
                try:
                    vmin = float(np.nanpercentile(arr[finite], 1))
                    vmax = float(np.nanpercentile(arr[finite], 99))
                except Exception:
                    vmin = float(np.nanmin(arr[finite]))
                    vmax = float(np.nanmax(arr[finite]))
                if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
                    return np.zeros((h, w), dtype=np.float32)
                norm = (arr - vmin) / (vmax - vmin)
                return np.clip(np.nan_to_num(norm, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

            def _lut_for_detector(det_id: str) -> np.ndarray | None:
                """Return uint8 LUT (256,3) for the detector's current ImageView gradient."""
                try:
                    iv = self._detector_image_views.get(det_id)
                    if iv is None:
                        return None
                    hist = getattr(getattr(iv, "ui", None), "histogram", None)
                    grad = getattr(hist, "gradient", None)
                    if grad is None or not hasattr(grad, "getLookupTable"):
                        return None
                    lut = grad.getLookupTable(256, alpha=False)
                    lut = np.asarray(lut)
                    if lut.ndim != 2 or lut.shape[0] < 2:
                        return None
                    # Some versions return Nx4; drop alpha.
                    if lut.shape[1] >= 3:
                        lut = lut[:, :3]
                    # Normalize to uint8 if needed
                    if lut.dtype != np.uint8:
                        lut = np.clip(lut, 0, 255).astype(np.uint8)
                    # Ensure exactly 256 rows by resampling if necessary
                    if lut.shape[0] != 256:
                        xs = np.linspace(0, lut.shape[0] - 1, 256)
                        idx = np.clip(xs.round().astype(int), 0, lut.shape[0] - 1)
                        lut = lut[idx]
                    return lut
                except Exception:
                    return None

            if use_all:
                for det_id in det_ids:
                    img = self._detector_last_images.get(det_id)
                    if img is None or getattr(img, "ndim", 0) != 2:
                        continue
                    if img.shape[0] != h or img.shape[1] != w:
                        continue
                    norm = _norm2d(img)

                    if overlay_color_mode == "cmap":
                        lut = _lut_for_detector(det_id)
                        if lut is None:
                            # fallback to fixed mode for this detector
                            overlay_color_mode_det = "fixed"
                        else:
                            overlay_color_mode_det = "cmap"

                        if overlay_color_mode_det == "cmap":
                            idx = np.clip((norm * 255.0).round().astype(np.int16), 0, 255)
                            layer = lut[idx].astype(np.float32) / 255.0  # (H,W,3)
                            # Screen blend per-channel
                            comp = comp + layer * (1.0 - comp)
                            continue

                    # Fixed false-color tint
                    try:
                        r, g, b = self.detector_image_panel.false_color_for(det_id)
                    except Exception:
                        r, g, b = (1.0, 0.0, 0.0)
                    comp[:, :, 0] = comp[:, :, 0] + (norm * float(r)) * (1.0 - comp[:, :, 0])
                    comp[:, :, 1] = comp[:, :, 1] + (norm * float(g)) * (1.0 - comp[:, :, 1])
                    comp[:, :, 2] = comp[:, :, 2] + (norm * float(b)) * (1.0 - comp[:, :, 2])
            else:
                # Explicit R/G/B sources; each detector feeds exactly one channel.
                if channel_map is None:
                    channel_map = {"R": None, "G": None, "B": None}
                for ch, idx in [("R", 0), ("G", 1), ("B", 2)]:
                    det_id = channel_map.get(ch)
                    if not det_id:
                        continue
                    img = self._detector_last_images.get(det_id)
                    if img is None or getattr(img, "ndim", 0) != 2:
                        continue
                    if img.shape[0] != h or img.shape[1] != w:
                        continue
                    comp[:, :, idx] = _norm2d(img)

            comp = np.clip(comp, 0.0, 1.0)
            rgb8 = (comp * 255.0).astype(np.uint8)
            self.detector_image_panel.set_overlay_image(rgb8)
        except Exception:
            pass
    
    def keyPressEvent(self, event):
        """Handle keyboard events - Ctrl+H hides panel, Ctrl+R reloads panel (hide and show)."""
        if event.key() == QtCore.Qt.Key.Key_H and event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier:
            # Hide panel when Ctrl+H is pressed
            parent_dock = self.parent()
            while parent_dock and not isinstance(parent_dock, QtWidgets.QDockWidget):
                parent_dock = parent_dock.parent()
            
            if parent_dock and isinstance(parent_dock, QtWidgets.QDockWidget):
                parent_dock.setVisible(False)
        elif event.key() == QtCore.Qt.Key.Key_R and event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier:
            # Reload panel (hide and show) when Ctrl+R is pressed
            parent_dock = self.parent()
            while parent_dock and not isinstance(parent_dock, QtWidgets.QDockWidget):
                parent_dock = parent_dock.parent()
            
            if parent_dock and isinstance(parent_dock, QtWidgets.QDockWidget):
                parent_dock.setVisible(False)
                parent_dock.setVisible(True)
                parent_dock.raise_()
        else:
            # Pass other key events to parent
            super().keyPressEvent(event)