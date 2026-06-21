from pathlib import Path
from PySide6.QtCore import QThread, Signal

from threads.thumbnails import VALID_EXTENSIONS 

class ScannerThread(QThread):
    folder_found = Signal(Path, Path)
    image_found= Signal(Path, Path)
    progress= Signal(int)
    done= Signal(int)

    def __init__(self, root_path: Path):
        super().__init__()
        self.root_path = root_path
        self.count= 0

    def run(self):
        self.scan(self.root_path, self.root_path)
        if self.count % 50 == 0:
            self.progress.emit(self.count)
        self.done.emit(self.count)

    def scan(self, current_path: Path, parent_path: Path):
        try:
            paths = sorted(current_path.iterdir())
        except PermissionError:
            return
        for item_path in paths:
            if item_path.is_dir():
                self.folder_found.emit(item_path, current_path)
                self.scan(item_path, item_path)
            elif item_path.is_file() and item_path.suffix.lower() in VALID_EXTENSIONS:
                self.count += 1
                self.image_found.emit(item_path, current_path)
                if self.count % 50 == 0:
                    self.progress.emit(self.count)