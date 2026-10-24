from PyQt6 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg


class CameraPanel(QtWidgets.QWidget):
    """Simple wrapper providing an ImageView for camera display."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.image_view = pg.ImageView()
        self.image_view.setContextMenuPolicy(
            QtCore.Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.image_view.customContextMenuRequested.connect(
            self._show_camera_context_menu
        )

        self.original_size_action = QtGui.QAction("Original Size", self)
        self.original_size_action.setShortcut(QtGui.QKeySequence("0"))
        self.original_size_action.setShortcutContext(
            QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut
        )
        self.original_size_action.triggered.connect(self.set_original_size)
        self.addAction(self.original_size_action)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.image_view)

    def _show_camera_context_menu(self, position) -> None:
        menu = QtWidgets.QMenu(self)
        menu.addAction(self.original_size_action)
        menu.exec(self.image_view.mapToGlobal(position))

    def set_original_size(self) -> None:
        """Show the complete camera frame at its native pixel dimensions."""
        image_item = self.image_view.getImageItem()
        if image_item.image is None:
            return
        bounds = image_item.boundingRect()
        self.image_view.getView().setRange(rect=bounds, padding=0)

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
