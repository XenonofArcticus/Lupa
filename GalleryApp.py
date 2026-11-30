
from dataclasses import dataclass
from importlib.resources import path
from threading import Lock
from pathlib import Path

from PySide6.QtWidgets import (QAbstractItemView, QApplication, QMainWindow, QMenu, QTreeWidgetItem,
                               QListWidgetItem, QMessageBox, QFileDialog, QProgressBar)
from PySide6.QtCore import QLibraryInfo, QLocale, QPoint, QSettings, QSize, QTranslator, Qt, QUrl, QTimer
from PySide6.QtGui import QAction, QIcon, QKeySequence, QPixmap, QImage, QDesktopServices, QShortcut
from send2trash import send2trash

from AppStyles import apply_palette, get_stylesheet, get_theme, themed_icon
from SettingsDialog import SettingsDialog
from ui_GalleryApp import Ui_GalleryApp
from VectorDatabase import VectorDatabase
from threads.SearchThread import SearchThread
from threads.ScannerThread import ScannerThread
from threads.ImageIndexingThread import IndexingThread
from threads.FaceIndexingThread import FaceIndexingThread
from threads.ModelLoaderThread import ModelLoaderThread
from threads.thumbnails import ThumbnailLoader, make_placeholder_icon

import resources_rc

@dataclass
class ImageEntry:
    path: str
    name: str
    icon: QIcon | None
    folder: Path

class GalleryApp(QMainWindow):
    def __init__(self, application : QApplication, settings : QSettings):
        super().__init__()
        self.application = application
        self.settings = settings

        self.base_translator = QTranslator(self.application)
        self.ui_translator = QTranslator(self.application)
        user_language = self.settings.value("language", None, type=str)
        if user_language:
            self.translate(QLocale(user_language))
        else:
            self.translate(QLocale.system())

        self.setWindowTitle("Lupa")
        self.resize(1200, 800)

        self.ui = Ui_GalleryApp()
        self.ui.setupUi(self)

        self.onnx_lock = Lock()

        self.image_database: list[ImageEntry] = []
        self.path_to_entry: dict[str, ImageEntry] = {}
        self.grid_items: dict[str, QListWidgetItem] = {}
        self.placeholder_icon: QIcon = make_placeholder_icon()

        self.current_folder_filter = None
        self.current_person_filter = None
        self.image_session = None
        self.text_session = None
        self.face_detector = None
        self.model_loader_thread : ModelLoaderThread = None
        self.indexing_thread : IndexingThread = None
        self.face_indexing_thread : FaceIndexingThread = None
        self.scanner_thread : ScannerThread = None
        self.scan_done = False
        self.tree_items: dict[Path, QTreeWidgetItem] = {}

        self.active_query: str = ""
        self.search_threads: list[SearchThread] = []

        self.db = VectorDatabase()

        self.settings_dialog = None
        self.thumb_loader = ThumbnailLoader(self)
        self.thumb_loader.thumbnail_ready.connect(self.on_thumbnail_ready)
        self.thumb_loader.start()

        # Re-prioritise visible thumbnails after scroll / resize
        self.visibility_timer = QTimer(self)
        self.visibility_timer.setSingleShot(True)
        self.visibility_timer.setInterval(80)
        self.visibility_timer.timeout.connect(self.request_visible_thumbnails)

        # Delay semantic search until the user pauses typing (300 ms)
        self.search_timer = QTimer(self)
        self.search_timer.setSingleShot(True)
        self.search_timer.setInterval(300)
        self.search_timer.timeout.connect(self.trigger_search)

        self.setup_ui()

    # ── UI wiring ──────────────────────────────────────────────────────────────

    def translate(self, locale : QLocale):
        path = QLibraryInfo.location(QLibraryInfo.TranslationsPath)
        lang = locale.name().split("_")[0]  # remove region ("es" instead of "es_ES")
        
        supported = {"es", "en"}
        if lang not in supported:
            lang = "en"     # fallback to English

        # A little bit redundant, but ensures that the language 
        # is saved in settings if it was not already set
        self.settings.setValue("language", lang)

        self.application.removeTranslator(self.base_translator)
        self.application.removeTranslator(self.ui_translator)

        if self.base_translator.load(f":/translations/qtbase_{lang}.qm"):
            self.application.installTranslator(self.base_translator)

        if self.ui_translator.load(f":/translations/{lang}.qm"):
            self.application.installTranslator(self.ui_translator)

    def setup_ui(self):
        self.ui.add_folder_button.clicked.connect(self.prompt_add_folder)
        self.ui.manage_faces_button.clicked.connect(self.open_face_manager)
        self.ui.settings_button.clicked.connect(self.open_settings)

        self.ui.tree_widget.setContextMenuPolicy(Qt.CustomContextMenu)
        self.ui.tree_widget.customContextMenuRequested.connect(self.show_tree_context_menu)
        self.ui.tree_widget.itemClicked.connect(self.on_tree_item_clicked)
        self.ui.search_bar.textChanged.connect(self.on_search_changed)
        self.ui.search_bar.setClearButtonEnabled(True)
        self.ui.grid_widget.itemDoubleClicked.connect(self.open_file)
        self.ui.splitter.setSizes([300, 900])

        sb = self.ui.grid_widget.verticalScrollBar()
        sb.valueChanged.connect(lambda _: self.visibility_timer.start())
        self.ui.grid_widget.resizeEvent = self.on_grid_resize
        self.ui.grid_widget.customContextMenuRequested.connect(self.show_context_menu)

        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(180)
        self.progress_bar.setToolTip(self.tr("Semantic encoder progress"))
        self.progress_bar.setFormat(self.tr("Images %v/%m"))
        self.progress_bar.setVisible(False)
        self.ui.status_bar.addPermanentWidget(self.progress_bar)

        self.face_progress_bar = QProgressBar()
        self.face_progress_bar.setMaximumWidth(180)
        self.face_progress_bar.setFormat(self.tr("Faces %v/%m"))
        self.face_progress_bar.setVisible(False)
        self.ui.status_bar.addPermanentWidget(self.face_progress_bar)

        self.scan_progress_bar = QProgressBar()
        self.scan_progress_bar.setMaximumWidth(180)
        self.scan_progress_bar.setFormat(self.tr("Scanning... %v found"))
        self.scan_progress_bar.setVisible(False)
        self.ui.status_bar.addPermanentWidget(self.scan_progress_bar)

        self.ui.status_bar.showMessage(self.tr("Loading semantic encoder model…"))

        self.ui.grid_widget.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        self.ui.grid_widget.setDragDropOverwriteMode(False)
        self.ui.grid_widget.setDragEnabled(False)

        self.open_source_icon = themed_icon(":/icons/folder-open.svg")
        self.remove_icon = themed_icon(":/icons/trash-bin.svg")

        grid_delete_shortcut = QShortcut(QKeySequence(Qt.Key_Delete), self.ui.grid_widget)
        grid_delete_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        grid_delete_shortcut.activated.connect(self.remove_selected_items)

        tree_delete_shortcut = QShortcut(QKeySequence(Qt.Key_Delete), self.ui.tree_widget)
        tree_delete_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        tree_delete_shortcut.activated.connect(self.remove_selected_folders)

    def open_settings(self):
        if not self.settings_dialog:
            self.settings_dialog = SettingsDialog(parent=self, db=self.db, settings=self.settings)
            self.settings_dialog.language_changed.connect(self.on_language_changed)
            self.settings_dialog.theme_changed.connect(self.on_theme_changed)
            self.settings_dialog.database_cleared.connect(self.restart_indexing_threads)
            self.settings_dialog.icon_size_slider.valueChanged.connect(lambda: self.ui.grid_widget.setIconSize(QSize(self.settings_dialog.icon_size_slider.value(), self.settings_dialog.icon_size_slider.value())))

        self.settings_dialog.exec()

    def on_grid_resize(self, event):
        type(self.ui.grid_widget).resizeEvent(self.ui.grid_widget, event)
        self.visibility_timer.start()

    def closeEvent(self, event):
        self.thumb_loader.stop()
        self.thumb_loader.wait(2000)
        super().closeEvent(event)

    # ── Model loading ──────────────────────────────────────────────────────────

    def load_models(self):
        self.model_loader_thread = ModelLoaderThread()
        self.model_loader_thread.finished.connect(self.on_model_loaded)
        self.model_loader_thread.error.connect(self.on_model_error)
        self.model_loader_thread.start()

    def on_model_loaded(self, image_session, text_session, tokenizer, detector): # (ort.InferenceSession x2, Tokenizer, FaceAnalysis) types skipped to avoid extra imports
        self.image_session = image_session
        self.text_session = text_session
        self.tokenizer = tokenizer
        self.face_detector = detector
        self.ui.search_bar.setEnabled(True)
        self.ui.search_bar.setPlaceholderText(
            self.tr("Describe what you're looking for (e.g. 'sunset over mountains')…")
        )
        self.ui.status_bar.showMessage(self.tr("Semantic search model ready."))
        if self.image_database and self.scan_done:
            self.index_new_images()
            self.index_faces()

    def on_model_error(self, msg):
        self.ui.search_bar.setEnabled(True)
        self.ui.search_bar.setPlaceholderText(self.tr("Search by filename…"))
        self.ui.status_bar.showMessage(
            self.tr(f"Semantic model failed to load ({msg}). Falling back to filename search.")
        )

    # ── Folder scanning ────────────────────────────────────────────────────────

    def check_stored_paths(self) -> bool:
        try:
            with open("image_paths.txt", "r") as file:
                for line in file:
                    folder_path = Path(line.strip())
                    if folder_path.is_dir():
                        self.scan_and_add_folder(folder_path)
            return True
        except Exception as e:
            print(f"Error loading folder file: {e}")
            return False

    def showEvent(self, event):
        super().showEvent(event)
        # Delay initialization to allow the window to render first
        # Two separate calls to allow them to run concurrently on the event loop
        QTimer.singleShot(100, self.initialize)
        QTimer.singleShot(100, self.ask_to_add_folder)
    
    def ask_to_add_folder(self):
        if not self.check_stored_paths():
            reply = QMessageBox.question(
                self, "Welcome",
                "Your gallery is empty. Would you like to add a folder?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply == QMessageBox.Yes:
                self.prompt_add_folder()

    def initialize(self):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.ui.status_bar.showMessage(self.tr("Looking for images and models..."))
        self.refresh_people_tree()
        self.load_models()
        QApplication.restoreOverrideCursor()

    def prompt_add_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, self.tr("Select a folder containing images"), "", options = QFileDialog.Option.ReadOnly)

        if folder_path:
            with open("image_paths.txt", "a") as file:
                file.write(str(folder_path) + "\n")
            self.scan_and_add_folder(Path(folder_path))

    def scan_and_add_folder(self, root_path: Path):
        if root_path in self.tree_items:
            return

        if self.scanner_thread and self.scanner_thread.isRunning():
            self.scanner_thread.quit()
            self.scanner_thread.wait()

        root_item = QTreeWidgetItem(self.ui.tree_widget, [root_path.name])
        root_item.setData(0, Qt.UserRole, root_path)
        root_item.setExpanded(True)
        self.tree_items[root_path] = root_item

        self.scan_progress_bar.setMaximum(0)
        self.scan_progress_bar.setValue(0)
        self.scan_progress_bar.setVisible(True)
        self.ui.status_bar.showMessage(self.tr("Scanning folder..."))

        self.scanner_thread = ScannerThread(root_path)
        self.scanner_thread.folder_found.connect(self.on_folder_found)
        self.scanner_thread.image_found.connect(self.on_image_found)
        self.scanner_thread.progress.connect(self.on_scan_progress)
        self.scanner_thread.done.connect(self.on_scan_done)
        self.scan_done = False
        self.scanner_thread.start()
    
    def remove_selected_folders(self):
        for item in self.ui.tree_widget.selectedItems():
            if item.parent() is None:
                self.remove_folder(item.data(0, Qt.UserRole))
    
    def remove_folder(self, root_path: Path):
        root_str = str(root_path)

        paths_to_remove = [str(entry.path) for entry in self.image_database
                        if str(entry.path).startswith(root_str)]

        self.image_database = [entry for entry in self.image_database
                            if not str(entry.path).startswith(root_str)]
        for p in paths_to_remove:
            self.path_to_entry.pop(p, None)
            self.grid_items.pop(p, None)

        root_item = self.tree_items.get(root_path)
        if root_item:
            idx = self.ui.tree_widget.indexOfTopLevelItem(root_item)
            if idx >= 0:
                self.ui.tree_widget.takeTopLevelItem(idx)

        for k in [k for k in self.tree_items if str(k).startswith(root_str)]:
            self.tree_items.pop(k)

        try:
            with open("image_paths.txt", "r+") as f:
                lines = f.readlines()
                f.seek(0)
                f.writelines(l for l in lines if Path(l.strip()) != root_path)
                f.truncate()
        except Exception as e:
            print(f"Error updating image_paths.txt: {e}")

        reply = QMessageBox.question(
            self, self.tr("Confirm"),
            self.tr(f"Remove entries from the database too?\nImages will need to be re-encoded if you add the folder again"),
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.db.remove_images(paths_to_remove)

        self.thumb_loader.evict(paths_to_remove)

        if self.current_folder_filter and str(self.current_folder_filter).startswith(root_str):
            self.current_folder_filter = None

        self.refresh_grid()

    def on_folder_found(self, path: Path, parent_path: Path):
        parent_item = self.tree_items.get(parent_path)
        if parent_item is None:
            return
        child = QTreeWidgetItem(parent_item, [path.name])
        child.setData(0, Qt.UserRole, path)
        self.tree_items[path] = child

    def on_image_found(self, path: Path, folder: Path):
        path_str = str(path)
        entry = ImageEntry(path=path, name=path.name, icon=None, folder=folder)
        self.image_database.append(entry)
        self.path_to_entry[path_str] = entry

        if self.matches_filter(path):
            item = QListWidgetItem(self.placeholder_icon, path.name)
            item.setData(Qt.UserRole, path_str)
            self.ui.grid_widget.addItem(item)
            self.grid_items[path_str] = item
            self.visibility_timer.start()

    def on_scan_progress(self, count: int):
        self.ui.status_bar.showMessage(self.tr(f"Scanning... {count} image(s) found so far"))

    def on_scan_done(self, count: int):
        self.scan_done = True
        self.scan_progress_bar.setVisible(False)
        self.ui.status_bar.showMessage(self.tr(f"{count} image(s) found"))
        self.request_visible_thumbnails()
        if self.image_session:
            self.index_new_images()
        else:
            self.ui.status_bar.showMessage(
                self.tr(f"{count} image(s) found — semantic encoding will start once the model is ready.")
            )
        if self.face_detector:
            self.index_faces()

    def matches_filter(self, path: Path) -> bool:
        if self.active_query:
            return False
        if self.current_person_filter:
            return False
        if self.current_folder_filter:
            return str(path).startswith(str(self.current_folder_filter))
        return True

    # ── Lazy thumbnail management ──────────────────────────────────────────────

    def visible_paths(self) -> list[str]:
        """
        O(k) scan: iterates items until it has passed the bottom of the
        viewport, so performance scales with visible count, not total count.
        In QListWidget icon-mode rows are laid out top-to-bottom; once an
        item's top edge is below the viewport we can stop safely.
        """
        widget = self.ui.grid_widget
        vp_rect = widget.viewport().rect()
        paths: list[str] = []
        seen_visible = False
        for i in range(widget.count()):
            item = widget.item(i)
            item_rect = widget.visualItemRect(item)
            if item_rect.intersects(vp_rect):
                seen_visible = True
                if path_str := item.data(Qt.UserRole):
                    paths.append(path_str)
            elif seen_visible and item_rect.top() > vp_rect.bottom():
                break   # every following row is also below the viewport
        return paths

    def request_visible_thumbnails(self):
        visible = self.visible_paths()
        visible_set = set(visible)

        # Remove thumbnails for items that are no longer visible to free up memory
        to_evict = []
        for item in self.grid_items:
            has_icon = self.path_to_entry.get(item, {}).icon is not None
            if item not in visible_set and has_icon:
                to_evict.append(item)
                if entry := self.path_to_entry.get(item):
                    entry.icon = None
                if item := self.grid_items.get(item):
                    item.setIcon(self.placeholder_icon)
        if to_evict:
            self.thumb_loader.evict(to_evict)

        if visible:
            self.thumb_loader.reprioritize(visible)

    def on_thumbnail_ready(self, path_str: str, img: QImage):
        icon = QIcon(QPixmap.fromImage(img))
        if entry := self.path_to_entry.get(path_str):
            entry.icon = icon
        if item := self.grid_items.get(path_str):
            item.setIcon(icon)

    # ── CLIP indexing ──────────────────────────────────────────────────────────

    def index_new_images(self):
        if self.indexing_thread and self.indexing_thread.isRunning():
            return
        all_paths = [entry.path for entry in self.image_database]
        self.indexing_thread = IndexingThread(self.image_session, self.db,
                                              all_paths, self.onnx_lock, self.settings)
        self.indexing_thread.progress.connect(self.on_index_progress)
        self.indexing_thread.finished.connect(self.on_index_finished)
        self.indexing_thread.error.connect(
            lambda e: self.ui.status_bar.showMessage(self.tr(f"Indexing error: {e}"))
        )
        self.indexing_thread.start()
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.ui.status_bar.showMessage(self.tr("Indexing new images with semantic encoder..."))

    def on_index_progress(self, current, total):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)
        # self.ui.status_bar.showMessage(self.tr(f"Indexing: {current} / {total} images…"))

    def on_index_finished(self, count):
        self.progress_bar.setVisible(False)
        self.ui.status_bar.showMessage(
            self.tr(f"Done! Encoded {count} new image(s).") if count else self.tr("All images already encoded.")
        )

    # ── Face indexing ──────────────────────────────────────────────────────────

    def index_faces(self):
        if self.face_indexing_thread and self.face_indexing_thread.isRunning():
            return
        all_paths = [entry.path for entry in self.image_database]
        self.face_indexing_thread = FaceIndexingThread(self.db, self.face_detector, self.onnx_lock, all_paths)
        self.face_indexing_thread.progress.connect(self.on_face_index_progress)
        self.face_indexing_thread.finished.connect(self.on_face_index_finished)
        self.face_indexing_thread.error.connect(self.on_face_index_error)
        self.face_indexing_thread.start()
        self.face_progress_bar.setValue(0)
        self.face_progress_bar.setVisible(True)

    def on_face_index_progress(self, current, total):
        self.face_progress_bar.setMaximum(total)
        self.face_progress_bar.setValue(current)

    def on_face_index_finished(self, count):
        self.face_progress_bar.setVisible(False)
        self.ui.status_bar.showMessage(
            self.tr(f"Face detection complete — {count} new face(s) found." if count
            else self.tr("Face detection complete."))
        )
        self.refresh_people_tree()

    def on_face_index_error(self, msg):
        self.face_progress_bar.setVisible(False)
        self.ui.status_bar.showMessage(self.tr(f"Face detection unavailable: {msg}"))

    # ── People tree ────────────────────────────────────────────────────────────

    def refresh_people_tree(self):
        for i in range(self.ui.tree_widget.topLevelItemCount()):
            item = self.ui.tree_widget.topLevelItem(i)
            if item.data(0, Qt.UserRole) == "__people__":
                self.ui.tree_widget.takeTopLevelItem(i)
                break

        names: set[str] = set()
        arrow = self.db.face_table.to_arrow()
        if arrow.num_rows > 0:
            names = {name.as_py() for name in arrow.column("person_name") if name.as_py()}

        if not names:
            return

        people_root = QTreeWidgetItem(self.ui.tree_widget, ["People"])
        people_root.setData(0, Qt.UserRole, "__people__")
        for name in sorted(names):
            child = QTreeWidgetItem(people_root, [name.title()])
            child.setData(0, Qt.UserRole, f"__person__{name}")
        people_root.setExpanded(True)

    # ── Face manager ───────────────────────────────────────────────────────────

    def open_face_manager(self):
        from FaceManagerDialog import FaceManagerDialog
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        dialog = FaceManagerDialog(self.db, self.settings, valid_paths=set(self.path_to_entry.keys()), parent=self)
        dialog.people_changed.connect(self.refresh_people_tree)
        dialog.people_changed.connect(self.refresh_grid)
        dialog.exec()
        QApplication.restoreOverrideCursor()

    # ── Tree click ─────────────────────────────────────────────────────────────

    def on_tree_item_clicked(self, item: QTreeWidgetItem, column: int):
        user_data = item.data(0, Qt.UserRole)
        if user_data == "__people__":
            self.current_folder_filter = None
            self.current_person_filter = "_all_named__"
        elif isinstance(user_data, str) and user_data.startswith("__person__"):
            self.current_folder_filter = None
            self.current_person_filter = user_data[len("__person__"):]
        else:
            self.current_folder_filter = user_data
            self.current_person_filter = None
        self.ui.search_bar.clear()
        self.active_query = ""
        self.refresh_grid()

    # ── Search ─────────────────────────────────────────────────────────────────

    def on_search_changed(self, text: str):
        self.active_query = text.strip()
        if self.active_query:
            self.current_folder_filter = None
            self.current_person_filter = None
            self.ui.tree_widget.clearSelection()
        self.search_timer.start()

    def trigger_search(self):
        query = self.active_query
        self.ui.grid_widget.clear()
        self.grid_items.clear()

        if not query or not self.text_session:
            self.filtered_display(query)
            self.request_visible_thumbnails()
            self.visibility_timer.start()
            return

        # Asynchronous path: CLIP encode + vector search in a background thread
        self.ui.status_bar.showMessage(self.tr(f'Searching for "{query}"...'))
        thread = SearchThread(self.text_session, self.tokenizer, self.onnx_lock, self.db, query, self.settings)
        thread.results_ready.connect(self.on_search_results)
        thread.error.connect(self.on_search_error)
        thread.finished.connect(
            lambda: self.search_threads.remove(thread)
            if thread in self.search_threads else None
        )
        self.search_threads.append(thread)
        thread.start()

    def on_search_results(self, query: str, results: list):
        """Slot — runs on the main thread when SearchThread finishes."""
        if query != self.active_query:
            return   # user has already typed something else; discard

        for res in results:
            path_str = res["path"]
            entry = self.path_to_entry.get(path_str)
            if not entry:
                continue
            if self.current_folder_filter and not path_str.startswith(
                    str(self.current_folder_filter)):
                continue

            self.add_grid_item(
                path_str, entry.name, entry.icon,
                tooltip="",
            )

        count = self.ui.grid_widget.count()
        self.ui.status_bar.showMessage(self.tr(f'{count} result(s) for "{query}"'))
        self.request_visible_thumbnails()
        self.visibility_timer.start()
        print("Finished empty search")

    def on_search_error(self, query: str, msg: str):
        if query != self.active_query:
            return
        self.ui.status_bar.showMessage(
            self.tr(f"Search error: {msg}")
        )
        self.filtered_display(query)
        self.request_visible_thumbnails()
        self.visibility_timer.start()

    def refresh_grid(self):
        """
        Synchronous rebuild used by folder/person filter changes (no CLIP
        search).  Search-bar queries go through on_search_changed → debounce
        → trigger_search → SearchThread instead.
        """
        self.ui.grid_widget.clear()
        self.grid_items.clear()
        self.filtered_display(self.ui.search_bar.text().strip())
        self.request_visible_thumbnails()
        self.visibility_timer.start()

    # ── Display helpers ────────────────────────────────────────────────────────

    def add_grid_item(self, path_str: str, name: str,
                       icon: QIcon | None, tooltip: str = "") -> QListWidgetItem:
        item = QListWidgetItem(icon or self.placeholder_icon, name)
        item.setData(Qt.UserRole, path_str)
        if tooltip:
            item.setToolTip(tooltip)
        self.ui.grid_widget.addItem(item)
        self.grid_items[path_str] = item
        return item

    def paths_for_person(self, name: str) -> set[str]:
        if name == "__all_named__":
            return set(self.db.face_table.search().select(["image_path"]).where("person_name != ''").to_arrow().column("image_path").to_pylist())
        return set(self.db.face_table.search().select(["image_path"]).where(f"person_name == '{name.lower()}'").to_arrow().column("image_path").to_pylist())

    def filtered_display(self, query: str):
        person_paths = (
            self.paths_for_person(self.current_person_filter)
            if self.current_person_filter else None
        )
        query_lower = query.lower()
        for data in self.image_database:
            path_str = str(data.path)
            if self.current_folder_filter and not path_str.startswith(
                    str(self.current_folder_filter)):
                continue
            if person_paths is not None and path_str not in person_paths:
                continue
            if query_lower and query_lower not in data.name.lower():
                continue
            self.add_grid_item(path_str, data.name, data.icon)

    def open_file(self, item: QListWidgetItem):
        QDesktopServices.openUrl(QUrl.fromLocalFile(item.data(Qt.UserRole)))
    
    def open_source_folder(self, items, column=0):
        if not items:
            return
        first_item = items[0]
        if isinstance(first_item, QListWidgetItem):
            path = first_item.data(Qt.UserRole)
        else:
            path = first_item.data(column, Qt.UserRole)
        if path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(Path(path).parent.absolute()))

    def remove_selected_items(self):
        items = self.ui.grid_widget.selectedItems()
        if not items:
            return
        reply = QMessageBox.question(
            self, self.tr("Confirm"),
            self.tr(f"Remove {len(items)} selected picture(s) from disk? They will be sent to the recycle bin"),
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        paths_to_remove = []
        for item in items:
            path = item.data(Qt.UserRole)
            paths_to_remove.append(path)
            self.image_database = [entry for entry in self.image_database if str(entry.path) != path]
            self.path_to_entry.pop(path, None)
            self.grid_items.pop(path, None)

        for item in items: # remove from UI after collecting paths to avoid modifying the list while iterating
            self.ui.grid_widget.takeItem(self.ui.grid_widget.row(item))

        send2trash(paths_to_remove)
        self.thumb_loader.evict(paths_to_remove)
        self.db.remove_images(paths_to_remove) # also remove from vector database

    def show_context_menu(self, point : QPoint):
        menu = QMenu(parent=self)

        open_source_action = QAction(self.tr("Open Source Folder"), parent=menu)
        open_source_action.triggered.connect(lambda: self.open_source_folder(self.ui.grid_widget.selectedItems()))
        open_source_action.setIcon(self.open_source_icon)
        if len(self.ui.grid_widget.selectedItems()) == 1:
            menu.addAction(open_source_action)

        remove_action = QAction(self.tr("Remove"), parent=menu)
        remove_action.triggered.connect(self.remove_selected_items)
        remove_action.setIcon(self.remove_icon)
        menu.addAction(remove_action)

        menu.move(self.ui.grid_widget.mapToGlobal(point))
        menu.show()
    
    def show_tree_context_menu(self, point : QPoint):
        menu = QMenu(parent=self)

        index = self.ui.tree_widget.indexAt(point)
        if not index.isValid():
            return

        open_source_action = QAction(self.tr("Open Source Folder"), parent=menu)
        open_source_action.triggered.connect(lambda: self.open_source_folder(self.ui.tree_widget.selectedItems(), index.column()))
        open_source_action.setIcon(self.open_source_icon)
        if len(self.ui.tree_widget.selectedItems()) == 1:
            menu.addAction(open_source_action)

        remove_action = QAction(self.tr("Remove"), parent=menu)
        remove_action.triggered.connect(self.remove_selected_folders)
        remove_action.setIcon(self.remove_icon)
        if index.column() == 0:
            menu.addAction(remove_action)

        menu.move(self.ui.tree_widget.mapToGlobal(point))
        menu.show()

    def on_language_changed(self, language_code: str):
        print(f"Changing language to {language_code}")
        self.translate(QLocale(language_code))
        self.ui.retranslateUi(self)
        self.refresh_people_tree()
        # self.refresh_grid()

    def on_theme_changed(self, theme: str):
        self.settings.setValue("theme", theme)
        theme = get_theme(self.settings)
        apply_palette(self.application, theme)
        self.application.setStyleSheet(get_stylesheet(theme))
        self.update()
        for widget in self.application.allWidgets():
            self.application.style().unpolish(widget)
            self.application.style().polish(widget)
            widget.update()

    def stop_indexing_threads(self):
        if self.indexing_thread:
            self.indexing_thread.stop()
            self.indexing_thread.quit()
            self.indexing_thread.wait()
            self.indexing_thread = None
            self.progress_bar.setVisible(False)
        if self.face_indexing_thread:
            self.face_indexing_thread.stop()
            self.face_indexing_thread.quit()
            self.face_indexing_thread.wait()
            self.face_indexing_thread = None
            self.face_progress_bar.setVisible(False)

    def restart_indexing_threads(self):
        self.stop_indexing_threads()
        self.index_faces()
        self.index_new_images()
        self.refresh_people_tree()