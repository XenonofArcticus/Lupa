from typing import List

from PySide6.QtWidgets import QAbstractItemView, QDialog, QListWidgetItem, QMenu, QWidget
from PySide6.QtCore import QPoint, QTimer, QUrl, Signal, Qt
from PySide6.QtGui import QAction, QDesktopServices, QIcon, QKeySequence, QPixmap, QShortcut
from AppStyles import themed_icon
from threads.thumbnails import ThumbnailLoader, face_key, load_face_image, make_placeholder_icon
from ui.ui_FaceGroupWidget import Ui_FaceGroupWidget
import enum
import resources_rc

class FaceIconRoles(enum.IntEnum):
    ImagePathRole = Qt.UserRole + 1
    ClusterIdRole = Qt.UserRole + 2
    FaceKeyRole   = Qt.UserRole + 3

class FaceGroupWidget(QWidget):
    back_pressed = Signal()
    name_assignment_requested = Signal(list)
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.ui = Ui_FaceGroupWidget()
        self.ui.setupUi(self)
        self.ui.back_button.pressed.connect(self.back_pressed)
        self.ui.face_list.doubleClicked.connect(self.open_source_image)
        self.ui.face_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.ui.face_list.customContextMenuRequested.connect(self.show_context_menu)
        self.ui.face_list.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        self.ui.face_list.setDragDropOverwriteMode(False)
        self.ui.face_list.setDragEnabled(False)

        self.assign_name_icon = themed_icon(":/icons/pencil.svg")

        self._key_to_item: dict[str, QListWidgetItem] = {}
        self._placeholder = make_placeholder_icon()
        self.thumb_loader = ThumbnailLoader(self, loader_function=load_face_image)
        self.thumb_loader.setObjectName("FaceGroupWidget.ThumbnailLoader")
        self.thumb_loader.thumbnail_ready.connect(lambda path, img: self._key_to_item.get(path) and self._key_to_item[path].setIcon(QIcon(QPixmap.fromImage(img))))
        self.thumb_loader.start()
        self.visibility_timer = QTimer(self, singleShot=True, interval=80)
        self.visibility_timer.timeout.connect(self._request_visible)
        self.ui.face_list.resizeEvent = self.on_resize
        self.ui.face_list.verticalScrollBar().valueChanged.connect(lambda _: self.visibility_timer.start())
        QShortcut(QKeySequence(Qt.Key.Key_F2), self.ui.face_list).activated.connect(self.assign_name)
        if isinstance(parent, QDialog):
            parent.finished.connect(self.stop_thumb_loader)
    
    def show_context_menu(self, point : QPoint):
        menu = QMenu(parent=self)

        assign_name_action = QAction(self.tr("Assign Name (F2)"), parent=menu)
        assign_name_action.triggered.connect(self.assign_name)
        assign_name_action.setIcon(self.assign_name_icon)
        menu.addAction(assign_name_action)

        menu.move(self.ui.face_list.mapToGlobal(point))
        menu.show()

    def assign_name(self):
        face_ids = [item.data(Qt.UserRole) for item in self.ui.face_list.selectedItems()]
        self.name_assignment_requested.emit(face_ids)

    def remove_selected(self):
        for item in self.ui.face_list.selectedItems():
            k = item.data(FaceIconRoles.FaceKeyRole)
            if k:
                self.thumb_loader.evict([k])
                del self._key_to_item[k]
                self.ui.face_list.takeItem(self.ui.face_list.row(item))

    def clear_list(self):
        self.ui.face_list.clear()
        self.thumb_loader.evict(list(self._key_to_item.keys()))
        self._key_to_item.clear()

    def add_faces(self, faces: list[dict]):
        for face in faces:
            k = face_key(face["image_path"], face["bbox"])
            item = QListWidgetItem(self._placeholder, None)
            item.setData(Qt.UserRole, face["face_id"])
            item.setData(FaceIconRoles.ImagePathRole, face["image_path"])
            item.setData(FaceIconRoles.FaceKeyRole, k)
            self.ui.face_list.addItem(item)
            self._key_to_item[k] = item
        self.thumb_loader.enqueue(list(self._key_to_item.keys()))
        self.visibility_timer.start()

    def _request_visible(self):
        widget = self.ui.face_list
        viewport = widget.viewport().rect()
        visible, seen = [], False
        for i in range(widget.count()):
            item = widget.item(i)
            rect = widget.visualItemRect(item)
            if rect.intersects(viewport):
                seen = True
                if k := item.data(FaceIconRoles.FaceKeyRole): visible.append(k)
            elif seen and rect.top() > viewport.bottom(): break
        visible_set = set(visible)
        to_evict = [k for k in self._key_to_item if k not in visible_set]
        for k in to_evict: self._key_to_item[k].setIcon(self._placeholder)
        if to_evict: self.thumb_loader.evict(to_evict)
        if visible: self.thumb_loader.reprioritize(visible)
    
    def open_source_image(self):
        items = self.ui.face_list.selectedItems()
        if not items:
            return
        image_path = items[0].data(FaceIconRoles.ImagePathRole)
        if image_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(image_path))
    
    def stop_thumb_loader(self):
        self.thumb_loader.stop()
        self.thumb_loader.wait(2000)
    
    def on_resize(self, event):
        type(self.ui.face_list).resizeEvent(self.ui.face_list, event)
        self.visibility_timer.start()