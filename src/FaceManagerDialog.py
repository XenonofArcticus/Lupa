from collections import defaultdict

from PySide6.QtWidgets import (QAbstractItemView, QApplication, QMenu, QDialog,  QListWidgetItem, QMessageBox,
    QDialog, QInputDialog)
from PySide6.QtCore import QPoint, QSettings, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QAction, QIcon, QKeySequence, QPixmap, QDesktopServices, QImage, QShortcut
from PySide6.QtCore import Qt, QUrl, Signal
from AppStyles import themed_icon
from VectorDatabase import VectorDatabase
from threads.thumbnails import ThumbnailLoader, face_key, get_face_icon, load_face_image, make_placeholder_icon

from FaceGroupWidget import FaceGroupWidget, FaceIconRoles

from ui.ui_FaceManagerDialog import Ui_FaceManagerDialog

import resources_rc

class FaceManagerDialog(QDialog):
    people_changed = Signal()   # emitted after any name change

    def __init__(self, db : VectorDatabase, settings : QSettings, valid_paths=None, parent=None):
        super().__init__(parent)
        self.placeholder_icon: QIcon = make_placeholder_icon()
        self.valid_paths = frozenset(valid_paths) if valid_paths is not None else None
        self.ui = Ui_FaceManagerDialog()
        self.ui.setupUi(self)
        self.db : VectorDatabase = db
        self.all_faces = []
        self.setWindowTitle(self.tr("Face Manager"))
        self.resize(920, 660)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.setWindowFlag(Qt.WindowType.WindowMinimizeButtonHint, True)

        self.settings = settings

        self.key_to_item: dict[str, QListWidgetItem] = {}
        self.thumb_loader = ThumbnailLoader(self, loader_function=load_face_image)
        self.thumb_loader.setObjectName("FaceManagerDialog.ThumbnailLoader")
        self.thumb_loader.thumbnail_ready.connect(
            lambda k, img: self.key_to_item.get(k) and
                           self.key_to_item[k].setIcon(QIcon(QPixmap.fromImage(img)))
        )
        self.thumb_loader.start()

        self.visibility_timer = QTimer(self, singleShot=True, interval=80)
        self.visibility_timer.timeout.connect(self._request_visible)
        self.ui.face_list.verticalScrollBar().valueChanged.connect(
            lambda _: self.visibility_timer.start()
        )
        self.ui.face_list.resizeEvent = self.on_resize

        self.face_group_widget : FaceGroupWidget = FaceGroupWidget(parent=self)
        self.face_group_widget.back_pressed.connect(self.show_groups)
        self.face_group_widget.name_assignment_requested.connect(self.assign_name_in_group_widget)
        self.layout().addWidget(self.face_group_widget)

        self.show_groups()

        self.ui.filter_combo.currentIndexChanged.connect(self.apply_filter)
        self.ui.face_list.customContextMenuRequested.connect(self.show_context_menu)
        self.ui.face_list.itemDoubleClicked.connect(self.show_grouped_faces)
        self.ui.face_list.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        self.ui.face_list.setDragDropOverwriteMode(False)
        self.ui.face_list.setDragEnabled(False)
        QShortcut(QKeySequence(Qt.Key.Key_F2), self.ui.face_list).activated.connect(self.assign_name_in_face_list)

        self.open_source_image_icon = themed_icon(":/icons/folder-open.svg")
        self.remove_image_icon = themed_icon(":/icons/trash-bin.svg")
        self.clear_name_icon = themed_icon(":/icons/eraser.svg")

        self.ui.grouping_slider.setValue(settings.value("grouping_intensity", 50, type=int))
        self.ui.grouping_slider.valueChanged.connect(lambda _: self.grouping_slider_timer.start())
        self.grouping_slider_timer = QTimer(self, singleShot=True, interval=200)
        self.grouping_slider_timer.timeout.connect(self.on_grouping_slider_changed)

        self.load_faces()
        QApplication.restoreOverrideCursor()

    def on_grouping_slider_changed(self):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.load_faces()
        QApplication.restoreOverrideCursor()

    def _request_visible(self):
        widget = self.ui.face_list
        viewport = widget.viewport().rect()
        visible, seen = [], False
        for i in range(widget.count()):
            item = widget.item(i)
            rect = widget.visualItemRect(item)
            if rect.intersects(viewport):
                seen = True
                if k := item.data(FaceIconRoles.FaceKeyRole):
                    visible.append(k)
            elif seen and rect.top() > viewport.bottom():
                break
        visible_set = set(visible)
        to_evict = [k for k in self.key_to_item if k not in visible_set]
        for k in to_evict:
            self.key_to_item[k].setIcon(self.placeholder_icon)
        if to_evict:
            self.thumb_loader.evict(to_evict)
        if visible:
            self.thumb_loader.reprioritize(visible)

    # ── Data loading ───────────────────────────────────────────────────────────

    def remap(self, x, in_min, in_max, out_min, out_max):
        return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min

    def get_distance_threshold(self):
        slider_value = self.ui.grouping_slider.value()
        self.settings.setValue("grouping_intensity", slider_value)
        print("Distance threshold:", slider_value, "->", self.remap(slider_value, 0, 99, 0.3, 0.7))
        return self.remap(slider_value, 0, 99, 0.3, 0.7)

    def load_faces(self):
        self.clusters = self.db.get_clustered_faces(self.get_distance_threshold(), 2, self.valid_paths)
        if len(self.clusters) == 0: 
            return

        representative_ids = {}
        cluster_ids = []
        for cluster_id, ids in self.clusters.items():
            representative_ids[ids[0]] = len(ids)
            cluster_ids.append(cluster_id)
        self.all_faces = self.db.get_faces_from_ids(representative_ids.keys())
        for face in self.all_faces:
            face["count"] = representative_ids.get(face["face_id"], 1)
        self.all_faces.sort(key=lambda face: face["count"], reverse=True) # Sort by size of group (largest first)

        self.rebuild_filter_combo()
        self.apply_filter()

    def rebuild_filter_combo(self):
        current_text = self.ui.filter_combo.currentText()
        self.ui.filter_combo.blockSignals(True)
        self.ui.filter_combo.clear()
        self.ui.filter_combo.addItem(self.tr("All faces"))
        self.ui.filter_combo.addItem(self.tr("Unassigned"))
        self.ui.filter_combo.addItem(self.tr("Assigned"))
        filter_index = self.ui.filter_combo.findText(current_text)
        self.ui.filter_combo.setCurrentIndex(filter_index if filter_index >= 0 else 0)
        self.ui.filter_combo.blockSignals(False)

    def apply_filter(self):
        sel = self.ui.filter_combo.currentText()
        if sel == self.tr("All faces"):
            subset = self.all_faces
        elif sel == self.tr("Unassigned"):
            subset = [f for f in self.all_faces if not f["person_name"]]
        else:
            subset = [f for f in self.all_faces if f["person_name"]]

        self.thumb_loader.evict(list(self.key_to_item.keys()))
        self.key_to_item.clear()
        self.ui.face_list.clear()
        print(len(subset), "faces match filter")

        for face in subset:
            key = face_key(face["image_path"], face["bbox"])
            label = face["person_name"].title() if face["person_name"] else "?"
            item = QListWidgetItem(self.placeholder_icon, label)
            item.setData(Qt.UserRole, face["face_id"])
            item.setData(FaceIconRoles.ImagePathRole, face["image_path"])
            item.setData(FaceIconRoles.ClusterIdRole, face["cluster_id"]) 
            item.setData(FaceIconRoles.FaceKeyRole, key)
            item.setToolTip(self.tr(f"{face['image_path']}\nPerson: {label}\n{face['count']} faces"))
            self.ui.face_list.addItem(item)
            self.key_to_item[key] = item
        self.thumb_loader.enqueue(list(self.key_to_item.keys()))
        self.visibility_timer.start()
        self.ui.count_label.setText(f"{len(subset)} face(s)")

    # ── Name assignment ────────────────────────────────────────────────────────

    def known_names(self) -> set:
        return {face["person_name"].lower() for face in self.all_faces if face["person_name"]}
    
    def get_name_from_user(self, prefill: str = "") -> str:
        name, ok = QInputDialog.getText(
            self, self.tr("Assign Name"), self.tr("Enter the person's name:"), text=prefill
        )
        if not ok or not name.strip():
            return
        name = name.strip()

        if name.lower() in self.known_names():
            message = QMessageBox(self)
            message.setWindowTitle(self.tr("Name Already Exists"))
            message.setTextFormat(Qt.RichText)
            message.setText(
                self.tr(f"<b>{name}</b> is already assigned to other faces in your library.<br><br>")
                + self.tr("What would you like to do?")
            )
            merge_button = message.addButton(self.tr("Merge with existing"), QMessageBox.AcceptRole)
            rename_button = message.addButton(self.tr("Use a different name"), QMessageBox.ResetRole)
            cancel_button = message.addButton(self.tr("Cancel"), QMessageBox.RejectRole)
            message.exec()

            clicked = message.clickedButton()
            if clicked == cancel_button:
                return ""
            if clicked == rename_button:
                return self.get_name_from_user(prefill=name)
        return name

    def assign_name_in_group_widget(self, face_ids: list[str]):
        assigned = self.assign_name(face_ids)
        if assigned:
            self.face_group_widget.remove_selected()

    def assign_name_in_face_list(self):
        face_ids_to_update = set()
        selected = self.ui.face_list.selectedItems()
        for item in selected:
            cluster_id = item.data(FaceIconRoles.ClusterIdRole)
            face_ids = [face_id for face_id in self.clusters[cluster_id]]
            face_ids_to_update.update(face_ids)
        self.assign_name(face_ids_to_update)

    def assign_name(self, face_ids_to_update : set[str] = None) -> bool:
        if not face_ids_to_update:
            QMessageBox.information(self, self.tr("No Selection"),
                                    self.tr("Please select one or more faces first."))
            return False

        name = self.get_name_from_user()
        if not name:
            return False

        self.write_name(list(face_ids_to_update), name)
        return True

    def write_name(self, face_ids: list[str], name: str):
        self.db.write_person_name(face_ids, name)

        # Keep local cache in sync
        for face in self.all_faces:
            if face["face_id"] in face_ids:
                face["person_name"] = name

        self.rebuild_filter_combo()
        self.apply_filter()
        self.people_changed.emit()

    def clear_name(self):
        selected = self.ui.face_list.selectedItems()
        ids = [item.data(Qt.UserRole) for item in selected]
        names = [item.data(FaceIconRoles.ClusterIdRole) for item in selected]
        if not names or not ids:
            return
        try:
            for name in names:
                self.db.face_table.update(
                    where=f"person_name = '{name}'",
                    values={"person_name": ""},
                )
            for face in self.all_faces:
                if face["face_id"] in ids:
                    face["person_name"] = ""

            self.rebuild_filter_combo()
            self.apply_filter()
            self.people_changed.emit()
        except Exception as e:
            QMessageBox.critical(self, self.tr("Database Error"), self.tr(f"Could not clear name:\n{e}"))

    def open_source_image(self):
        items = self.ui.face_list.selectedItems()
        if not items:
            return
        image_path = items[0].data(FaceIconRoles.ImagePathRole)
        if image_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(image_path))

    def show_context_menu(self, point : QPoint):
        menu = QMenu(parent=self)

        open_source_action = QAction(self.tr("Open Source Image"), parent=menu)
        open_source_action.triggered.connect(self.open_source_image)
        open_source_action.setIcon(self.open_source_image_icon)
        menu.addAction(open_source_action)

        assign_name_action = QAction(self.tr("Assign Name (F2)"), parent=menu)
        assign_name_action.triggered.connect(self.assign_name_in_face_list)
        assign_name_action.setIcon(themed_icon(":/icons/pencil.svg"))
        menu.addAction(assign_name_action)

        all_have_names = True
        selected = self.ui.face_list.selectedItems()
        for item in selected:
            all_have_names = all_have_names and item.text() not in ("", "?")
        if selected and all_have_names:
            clear_name_action = QAction(self.tr("Clear Name"), parent=menu)
            clear_name_action.triggered.connect(self.clear_name)
            clear_name_action.setIcon(self.clear_name_icon)
            menu.addAction(clear_name_action)

        menu.move(self.ui.face_list.mapToGlobal(point))
        menu.show()

    def show_grouped_faces(self, item):
        self.face_group_widget.clear_list()
        name = item.text().lower()
        faces = self.db.get_faces_from_cluster(item.data(FaceIconRoles.ClusterIdRole)) if name in ("", "?") else self.db.get_faces_from_name(name)
        if self.valid_paths is not None:
            faces = [f for f in faces if f["image_path"] in self.valid_paths]
        self.face_group_widget.add_faces(faces)
        self.hide_groups()
        
    
    def hide_groups(self):
        self.face_group_widget.show()
        self.ui.widget.hide()
    
    def show_groups(self):
        self.face_group_widget.hide()
        self.ui.widget.show()

    def closeEvent(self, event):
        self.thumb_loader.stop()
        self.thumb_loader.wait()
        super().closeEvent(event)

    def on_resize(self, event):
        type(self.ui.face_list).resizeEvent(self.ui.face_list, event)
        self.visibility_timer.start()