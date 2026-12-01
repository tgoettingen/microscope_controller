from __future__ import annotations

from collections import deque
import time
from typing import Any

from PyQt6 import QtWidgets, QtCore, QtGui
import numpy as np
import pyqtgraph as pg


class _ImageTile(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self.title = QtWidgets.QLabel("-")
        self.title.setWordWrap(True)
        layout.addWidget(self.title)

        self.glw = pg.GraphicsLayoutWidget()
        self.view = self.glw.addViewBox(row=0, col=0)
        self.view.setAspectLocked(True)
        self.view.invertY(True)
        self.img_item = pg.ImageItem()
        self.view.addItem(self.img_item)
        layout.addWidget(self.glw, 1)

    def set_image(
        self,
        img: Any,
        label: str,
        horizontal_axis: int = 1,
        horizontal_flip: bool = False,
        vertical_flip: bool = False,
    ) -> None:
        self.title.setText(label)
        if img is None:
            self.img_item.clear()
            return

        try:
            arr = np.asarray(img)
        except Exception:
            return

        if arr.ndim >= 2:
            vertical_axis = 1 - horizontal_axis
            arr = arr.transpose(
                (horizontal_axis, vertical_axis) + tuple(range(2, arr.ndim))
            )
            if horizontal_flip:
                arr = np.flip(arr, axis=0)
            if vertical_flip:
                arr = np.flip(arr, axis=1)
            arr = np.ascontiguousarray(arr)

        try:
            # pyqtgraph expects either 2D (H,W) or 3D (H,W,3)
            self.img_item.setImage(arr, autoLevels=True)
        except Exception:
            return


class _CameraSeriesView(QtWidgets.QGroupBox):
    scroll_requested = QtCore.pyqtSignal(str, int)

    def __init__(self, series_name: str, parent=None):
        super().__init__(series_name, parent)
        self.series_name = series_name
        self._image = None
        self._meta: dict = {}

        layout = QtWidgets.QVBoxLayout(self)
        orientation_controls = QtWidgets.QHBoxLayout()
        orientation_controls.addWidget(QtWidgets.QLabel("Horizontal axis"))
        self.horizontal_axis_combo = QtWidgets.QComboBox()
        for label, selection in (
            ("X →", (1, False)),
            ("X ←", (1, True)),
            ("Y →", (0, False)),
            ("Y ←", (0, True)),
        ):
            self.horizontal_axis_combo.addItem(label, selection)
        orientation_controls.addWidget(self.horizontal_axis_combo)
        orientation_controls.addWidget(QtWidgets.QLabel("Vertical axis"))
        self.vertical_axis_combo = QtWidgets.QComboBox()
        orientation_controls.addWidget(self.vertical_axis_combo)
        orientation_controls.addStretch(1)
        layout.addLayout(orientation_controls)
        self._populate_vertical_axis_options()

        self.image_tile = _ImageTile()
        self.image_tile.setMinimumHeight(260)
        layout.addWidget(self.image_tile, 1)

        scroll_controls = QtWidgets.QHBoxLayout()
        self.scroll_bar = QtWidgets.QScrollBar(QtCore.Qt.Orientation.Horizontal)
        self.scroll_bar.setEnabled(False)
        self.scroll_position_label = QtWidgets.QLabel("0/0")
        scroll_controls.addWidget(self.scroll_bar, 1)
        scroll_controls.addWidget(self.scroll_position_label)
        layout.addLayout(scroll_controls)

        self.horizontal_axis_combo.currentIndexChanged.connect(
            self._on_horizontal_axis_changed
        )
        self.vertical_axis_combo.currentIndexChanged.connect(
            self._render_current_frame
        )
        self.scroll_bar.valueChanged.connect(
            lambda value: self.scroll_requested.emit(self.series_name, value)
        )

    def set_frame(self, image: object, meta: dict, format_label) -> None:
        self._image = image
        self._meta = meta
        self._format_label = format_label
        self._render_current_frame()

    def set_scroll_state(self, count: int, index: int) -> None:
        maximum = max(0, count - 1)
        index = min(max(0, index), maximum)
        blocker = QtCore.QSignalBlocker(self.scroll_bar)
        self.scroll_bar.setRange(0, maximum)
        self.scroll_bar.setPageStep(1)
        self.scroll_bar.setValue(index)
        self.scroll_bar.setEnabled(count > 1)
        del blocker
        self.scroll_position_label.setText(
            f"{index + 1}/{count}" if count else "0/0"
        )

    def _populate_vertical_axis_options(self) -> None:
        horizontal_axis, _horizontal_flip = (
            self.horizontal_axis_combo.currentData() or (1, False)
        )
        previous_flip = self.vertical_axis_combo.currentData()
        vertical_axis_name = "Y" if horizontal_axis == 1 else "X"
        options = (
            (f"{vertical_axis_name} ↓", False),
            (f"{vertical_axis_name} ↑", True),
        )
        blocker = QtCore.QSignalBlocker(self.vertical_axis_combo)
        self.vertical_axis_combo.clear()
        for label, flip in options:
            self.vertical_axis_combo.addItem(label, flip)
        selected = self.vertical_axis_combo.findData(
            previous_flip if previous_flip is not None else False
        )
        self.vertical_axis_combo.setCurrentIndex(max(0, selected))
        del blocker

    def _on_horizontal_axis_changed(self, _index: int) -> None:
        self._populate_vertical_axis_options()
        self._render_current_frame()

    def _render_current_frame(self, _index: int = -1) -> None:
        if self._image is None:
            self.image_tile.set_image(None, "-")
            return
        horizontal_axis, horizontal_flip = (
            self.horizontal_axis_combo.currentData() or (1, False)
        )
        self.image_tile.set_image(
            self._image,
            f"{self.series_name}\n{self._format_label(self._meta)}",
            horizontal_axis=horizontal_axis,
            horizontal_flip=horizontal_flip,
            vertical_flip=bool(self.vertical_axis_combo.currentData()),
        )


class MultiViewCameraTab(QtWidgets.QWidget):
    """Multi-view panel with one independently orientable display per camera axis."""

    enabled_changed = QtCore.pyqtSignal(bool)
    save_enabled_changed = QtCore.pyqtSignal(bool)

    def __init__(self, parent=None, n_views: int = 4):
        super().__init__(parent)
        self._history_limit = max(1, int(n_views))
        self._frames: dict[str, deque[tuple[object, dict]]] = {}
        self._frame_indices: dict[str, int] = {}
        self._view_widgets: dict[str, _CameraSeriesView] = {}
        self._tiles: list[_ImageTile] = []
        self._sync_index = 0
        self._last_scrolled_series: str | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)

        controls = QtWidgets.QHBoxLayout()
        self.sync_scroll_check = QtWidgets.QCheckBox("Sync scrolling")
        self.sync_scroll_check.setChecked(True)
        self.enable_check = QtWidgets.QCheckBox("Sync capture")
        self.enable_check.setChecked(True)
        self.save_check = QtWidgets.QCheckBox("Save frames")
        self.save_check.setChecked(False)
        self.clear_btn = QtWidgets.QPushButton("Clear")
        controls.addWidget(self.sync_scroll_check)
        controls.addWidget(self.enable_check)
        controls.addWidget(self.save_check)
        controls.addStretch(1)
        controls.addWidget(self.clear_btn)
        layout.addLayout(controls)

        self.views_scroll_area = QtWidgets.QScrollArea()
        self.views_scroll_area.setWidgetResizable(True)
        self.views_container = QtWidgets.QWidget()
        self.views_layout = QtWidgets.QVBoxLayout(self.views_container)
        self.views_layout.setContentsMargins(2, 2, 2, 2)
        self.views_layout.setSpacing(8)
        self.views_layout.addStretch(1)
        self.views_scroll_area.setWidget(self.views_container)
        layout.addWidget(self.views_scroll_area, 1)

        self.enable_check.toggled.connect(lambda v: self.enabled_changed.emit(bool(v)))
        self.save_check.toggled.connect(
            lambda v: self.save_enabled_changed.emit(bool(v))
        )
        self.clear_btn.clicked.connect(self.clear)
        self.sync_scroll_check.toggled.connect(self._on_sync_toggled)

    def is_enabled(self) -> bool:
        try:
            return bool(self.enable_check.isChecked())
        except Exception:
            return True

    def is_save_enabled(self) -> bool:
        try:
            return bool(self.save_check.isChecked())
        except Exception:
            return False

    def clear(self) -> None:
        for view in self._view_widgets.values():
            self.views_layout.removeWidget(view)
            view.deleteLater()
        self._frames.clear()
        self._frame_indices.clear()
        self._view_widgets.clear()
        self._tiles.clear()
        self._sync_index = 0
        self._last_scrolled_series = None

    def _format_label(self, meta: dict) -> str:
        try:
            ts = float(meta.get("timestamp", time.time()))
        except Exception:
            ts = time.time()
        try:
            state = meta.get("state") if isinstance(meta, dict) else None
        except Exception:
            state = None

        parts = [time.strftime("%H:%M:%S", time.localtime(ts))]
        if isinstance(state, dict):
            for k in ("X", "Y", "Z"):
                if k in state and state[k] is not None:
                    try:
                        parts.append(f"{k}={float(state[k]):.3f}")
                    except Exception:
                        parts.append(f"{k}={state[k]}")
            if "Channel" in state and state["Channel"] is not None:
                try:
                    ch = state["Channel"]
                    name = getattr(ch, "name", str(ch))
                    parts.append(str(name))
                except Exception:
                    pass
        return "  ".join(parts)

    @QtCore.pyqtSlot(object, dict)
    def add_image(self, img: object, meta: dict) -> None:
        camera_name = (
            str(meta.get("camera_name", "Camera"))
            if isinstance(meta, dict) else "Camera"
        )
        self.add_images([(camera_name, img)], meta if isinstance(meta, dict) else {})

    @QtCore.pyqtSlot(object, dict)
    def add_images(self, images: object, meta: dict) -> None:
        if not isinstance(images, (list, tuple)) or not images:
            return
        valid_images = [
            (str(name), image)
            for entry in images
            if isinstance(entry, (list, tuple)) and len(entry) == 2
            for name, image in [entry]
        ]
        if not valid_images:
            return

        old_counts = {name: len(frames) for name, frames in self._frames.items()}
        old_indices = dict(self._frame_indices)
        was_synced = self.sync_scroll_check.isChecked()
        old_sync_count = min(old_counts.values(), default=0)
        was_at_latest = (
            self._sync_index >= old_sync_count - 1
            if was_synced and old_sync_count
            else not old_sync_count
        )

        frame_meta = dict(meta) if isinstance(meta, dict) else {}
        for name, image in valid_images:
            if name not in self._view_widgets:
                view = _CameraSeriesView(name)
                view.scroll_requested.connect(self._on_scroll_requested)
                self._view_widgets[name] = view
                self._tiles.append(view.image_tile)
                self.views_layout.insertWidget(
                    self.views_layout.count() - 1,
                    view,
                )
            frames = self._frames.setdefault(
                name,
                deque(maxlen=self._history_limit),
            )
            old_count = len(frames)
            old_index = old_indices.get(name, max(0, old_count - 1))
            was_series_at_latest = old_count == 0 or old_index >= old_count - 1
            frames.append((image, frame_meta.copy()))
            if was_synced:
                continue
            if was_series_at_latest:
                self._frame_indices[name] = len(frames) - 1
            else:
                if old_count == self._history_limit:
                    old_index = max(0, old_index - 1)
                self._frame_indices[name] = min(old_index, len(frames) - 1)

        if was_synced:
            common_count = min((len(frames) for frames in self._frames.values()), default=0)
            if was_at_latest:
                self._sync_index = max(0, common_count - 1)
            else:
                if old_sync_count == self._history_limit:
                    self._sync_index = max(0, self._sync_index - 1)
                self._sync_index = min(self._sync_index, max(0, common_count - 1))
            for name, frames in self._frames.items():
                self._frame_indices[name] = min(self._sync_index, len(frames) - 1)
        self._refresh_scroll_controls()

    def _on_scroll_requested(self, name: str, value: int) -> None:
        self._last_scrolled_series = name
        if self.sync_scroll_check.isChecked():
            self._sync_index = value
            for series_name, frames in self._frames.items():
                self._frame_indices[series_name] = min(
                    value,
                    max(0, len(frames) - 1),
                )
        elif name in self._frames:
            self._frame_indices[name] = value
        self._refresh_scroll_controls()

    def _on_sync_toggled(self, checked: bool) -> None:
        if checked and self._frames:
            anchor = self._last_scrolled_series or next(iter(self._frames))
            self._sync_index = self._frame_indices.get(anchor, 0)
            common_count = min(len(frames) for frames in self._frames.values())
            self._sync_index = min(self._sync_index, max(0, common_count - 1))
            for name, frames in self._frames.items():
                self._frame_indices[name] = min(
                    self._sync_index,
                    len(frames) - 1,
                )
        self._refresh_scroll_controls()

    def _refresh_scroll_controls(self) -> None:
        common_count = min((len(frames) for frames in self._frames.values()), default=0)
        for name, view in self._view_widgets.items():
            if self.sync_scroll_check.isChecked():
                count = common_count
                index = self._sync_index
            else:
                count = len(self._frames.get(name, ()))
                index = self._frame_indices.get(name, 0)
            view.set_scroll_state(count, index)
            frames = self._frames.get(name, ())
            if frames:
                image, frame_meta = frames[min(index, len(frames) - 1)]
                view.set_frame(image, frame_meta, self._format_label)
    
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
