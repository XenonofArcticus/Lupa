"""Lupa desktop browser: browse and search the published catalog (docs/BROWSER.md). Read-only: originals are only
ever opened, never modified. Started by `python lupa_browser.py` with no command.

Everything slow runs off the UI thread: syncing the catalog, loading the text encoder, catalog queries (one worker;
single-row lookups for the viewer are quick and run inline), thumbnail reads from the share's packs and decoding (a small pool, cancelled
when they scroll out of view), and decoding originals. The grid paints only what is visible: no widget or decoded
image per catalog entry.
"""
import bisect
import io
import json
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
from PIL import Image
from PySide6.QtCore import QDate, QLocale, QObject, QPointF, QRectF, QSettings, QSize, QStringListModel, Qt, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import (QAction, QColor, QDesktopServices, QFont, QIcon, QImage, QKeySequence, QPainter, QPixmap,
                           QPixmapCache)
from PySide6.QtWidgets import (QAbstractScrollArea, QApplication, QComboBox, QCompleter, QDateEdit, QFileDialog,
                               QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QMessageBox, QPushButton, QScrollArea, QSplitter, QStackedWidget, QToolTip,
                               QVBoxLayout, QWidget)

import client
import embedding
from catalog import Filters

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

Image.MAX_IMAGE_PIXELS = 400_000_000      # own archive, not untrusted input; stitched panoramas exceed Pillow's default
PAGE = 200                                # search results per page; scrolling near the end loads the next page
ROW_HEIGHT, MIN_ROW, MAX_ROW = 200, 100, 480
GAP, HEADER_H = 4, 44
THUMB_THREADS = 4
PIXMAP_CACHE_KB = 256 * 1024
HISTORY = 50
ANY_DATE = QDate(1800, 1, 1)


# ── layout ───────────────────────────────────────────────────────────────────
def pack_rows(aspects, width: float, target: float, gap: float = GAP) -> list[tuple[int, int, float]]:
    """Justified rows: (start, end, height). Each full row is scaled to fill `width` exactly; the last row of a group
    keeps the target height. A single very wide image gets a row of its own, scaled down to fit."""
    rows, start, acc = [], 0, 0.0
    for i, aspect in enumerate(aspects):
        acc += aspect
        if acc * target + gap * (i - start) >= width:
            rows.append((start, i + 1, (width - gap * (i - start)) / acc))
            start, acc = i + 1, 0.0
    if start < len(aspects):
        rows.append((start, len(aspects), target))
    return rows


def day_groups(dates: list[str]) -> list[tuple[str, int, int]]:
    """Consecutive runs of the same day: (heading, start, end)."""
    groups, start = [], 0
    for i in range(1, len(dates) + 1):
        if i == len(dates) or (dates[i] or "")[:10] != (dates[start] or "")[:10]:
            groups.append((_day_title((dates[start] or "")[:10]), start, i))
            start = i
    return groups


def _day_title(day: str) -> str:
    qdate = QDate.fromString(day, Qt.DateFormat.ISODate)
    return QLocale().toString(qdate, "dddd, d MMMM yyyy") if qdate.isValid() else "Unknown date"


def camera_name(make: str | None, model: str | None) -> str:
    make, model = make or "", model or ""
    return (model if model.startswith(make) else f"{make} {model}").strip()


def _aspects(table: pa.Table) -> np.ndarray:
    w = np.asarray(table["width"].fill_null(0).to_numpy(zero_copy_only=False), np.float32)
    h = np.asarray(table["height"].fill_null(0).to_numpy(zero_copy_only=False), np.float32)
    aspects = np.divide(w, h, out=np.ones_like(w), where=(w > 0) & (h > 0))
    return np.clip(aspects, 0.25, 4.0)    # extreme panoramas are centre-cropped rather than making 1-pixel rows


# ── background work ──────────────────────────────────────────────────────────
class _Relay(QObject):
    done = Signal(object, object)          # (result, exception)


_relays: set = set()


def run_async(pool: QThreadPool, fn, callback):
    """Run fn() on the pool; callback(result, error) runs on the UI thread."""
    relay = _Relay()
    _relays.add(relay)

    def finish(result, error):
        _relays.discard(relay)
        callback(result, error)
    relay.done.connect(finish)

    def task():
        try:
            relay.done.emit(fn(), None)
        except Exception as e:             # delivered to the UI thread, which reports it
            relay.done.emit(None, e)
    pool.start(task)


class ThumbLoader(QObject):
    """Reads thumbnails from the share's packs and decodes them on a small pool. Requests that scrolled out of
    view are dropped before they touch the share. Decoded pixmaps live in QPixmapCache (bounded, LRU)."""
    loaded = Signal(str)

    def __init__(self, gen: client.Generation, parent=None):
        super().__init__(parent)
        self.gen, self.wanted, self.pending, self.failed, self.height = gen, set(), set(), set(), 0
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(THUMB_THREADS)
        self._ready = _Relay()
        self._ready.done.connect(self._store)

    def pixmap(self, key: str) -> QPixmap | None:
        pixmap = QPixmapCache.find(f"{key}@{self.height}")
        return pixmap if pixmap is not None and not pixmap.isNull() else None

    def want(self, keys: list[str], height: int):
        if height != self.height:
            self.height, self.failed = height, set()
            QPixmapCache.clear()
        self.wanted = set(keys)
        for key in keys:
            if key and key not in self.pending and key not in self.failed and self.pixmap(key) is None:
                self.pending.add(key)
                self.pool.start(partial(self._load, key, height))

    def _load(self, key: str, height: int):            # worker thread
        image = None
        if key in self.wanted and height == self.height:
            data = self.gen.thumbnail(key)
            image = QImage.fromData(data, "WEBP") if data else QImage()
            if not image.isNull() and image.height() > height:
                image = image.scaledToHeight(height, Qt.TransformationMode.SmoothTransformation)
        self._ready.done.emit((key, height), image)

    def _store(self, job, image):
        key, height = job
        self.pending.discard(key)
        if image is None or height != self.height:     # dropped: requested again if it scrolls back into view
            return
        if image.isNull():
            self.failed.add(key)
        else:
            QPixmapCache.insert(f"{key}@{height}", QPixmap.fromImage(image))
        self.loaded.emit(key)


# ── the grid ─────────────────────────────────────────────────────────────────
class Grid(QAbstractScrollArea):
    """Justified, date-grouped thumbnail grid. Virtualised: positions are numpy arrays, painting touches only the
    visible rows, thumbnails are requested for the visible rows plus one screen either side."""
    activated = Signal(int)
    near_end = Signal()

    def __init__(self, theme: dict, parent=None):
        super().__init__(parent)
        self.theme, self.loader, self.row_height = theme, None, ROW_HEIGHT
        self.keys, self.aspects, self.groups, self.tips = [], np.empty(0, np.float32), [], None
        self.x = self.y = self.w = self.h = np.empty(0, np.float32)
        self.row_tops, self.row_starts, self.headers, self.header_tops, self.total = [], [], [], [], 0
        self.current, self.message, self._requested = -1, "", None
        self._relayout = QTimer(self, singleShot=True, interval=60, timeout=self.relayout)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.viewport().setMouseTracking(True)
        self.verticalScrollBar().valueChanged.connect(lambda _: self.viewport().update())

    def set_loader(self, loader: ThumbLoader):
        self.loader = loader
        loader.loaded.connect(lambda _: self.viewport().update())

    def set_items(self, keys: list[str], aspects: np.ndarray, groups: list, tips, keep_scroll=False, message=""):
        """tips(i) -> tooltip text; message is shown when there are no items."""
        scroll = self.verticalScrollBar().value()
        self.keys, self.aspects, self.groups, self.tips, self.message = keys, aspects, groups, tips, message
        self.current = min(self.current, len(keys) - 1) if keep_scroll else -1
        self.relayout()
        self.verticalScrollBar().setValue(scroll if keep_scroll else 0)

    def relayout(self):
        """Rows per group (pack_rows), then every tile position in whole-array numpy steps (500k tiles: ~0.3 s)."""
        width = max(self.viewport().width() - 2 * GAP, 100)
        starts, heights, first = [], [], []
        for _, start, end in self.groups:
            for k, (a, _, height) in enumerate(pack_rows(self.aspects[start:end], width, self.row_height)):
                starts.append(start + a)
                heights.append(height)
                first.append(k == 0)
        n, heights = len(self.keys), np.asarray(heights, np.float64)
        starts = np.asarray(starts, np.int64)
        # a row's top: the headings of its group and all earlier groups, plus every earlier row and its gap
        tops = HEADER_H * np.cumsum(first) + np.concatenate(([0.0], np.cumsum(heights + GAP)[:-1]))
        row_of = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, n)))
        self.h = heights[row_of].astype(np.float32)
        self.w = self.aspects * self.h
        ends = np.cumsum(self.w + GAP)                   # running right edges, restarted at every row start
        self.x = (GAP + ends - (self.w + GAP) - np.concatenate(([0.0], ends))[starts][row_of]).astype(np.float32)
        self.y = tops[row_of].astype(np.float32)
        self.row_tops, self.row_starts = tops.tolist(), starts.tolist() + [n]
        self.headers = [(tops[r] - HEADER_H, title) for r, (title, _, _) in zip(np.flatnonzero(first), self.groups)]
        self.header_tops = [y for y, _ in self.headers]
        self.total = int(tops[-1] + heights[-1] + 2 * GAP) if len(starts) else 0
        bar = self.verticalScrollBar()
        bar.setRange(0, max(0, self.total - self.viewport().height()))
        bar.setPageStep(self.viewport().height())
        bar.setSingleStep(max(20, self.row_height // 3))
        self._requested = None
        self.viewport().update()

    def _rows_between(self, top: float, bottom: float) -> range:
        first = max(0, bisect.bisect_right(self.row_tops, top) - 1)
        return range(first, bisect.bisect_right(self.row_tops, bottom))

    def item_at(self, pos) -> int:
        y = pos.y() + self.verticalScrollBar().value()
        row = bisect.bisect_right(self.row_tops, y) - 1
        if row < 0:
            return -1
        for i in range(self.row_starts[row], self.row_starts[row + 1]):
            if self.x[i] <= pos.x() < self.x[i] + self.w[i] and self.y[i] <= y < self.y[i] + self.h[i]:
                return i
        return -1

    def paintEvent(self, event):
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        top, height = self.verticalScrollBar().value(), self.viewport().height()
        if not self.keys:
            painter.setPen(QColor(self.theme["text_secondary"]))
            painter.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter, self.message)
            return
        heading = QFont(self.font())
        heading.setPointSizeF(heading.pointSizeF() * 1.15)
        heading.setBold(True)
        painter.setFont(heading)
        painter.setPen(QColor(self.theme["text_base"]))
        first = max(0, bisect.bisect_right(self.header_tops, top) - 1)
        for y, title in self.headers[first:]:
            if y > top + height:
                break
            painter.drawText(QRectF(GAP + 4, y - top, self.viewport().width(), HEADER_H),
                             Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, title)
        rows = self._rows_between(top, top + height)
        placeholder = QColor(self.theme["surface_hover"])
        for i in range(self.row_starts[rows.start], self.row_starts[rows.stop]) if rows else ():
            rect = QRectF(float(self.x[i]), float(self.y[i]) - top, float(self.w[i]), float(self.h[i]))
            pixmap = self.loader.pixmap(self.keys[i]) if self.loader else None
            if pixmap is None:
                painter.fillRect(rect, placeholder)
            else:
                painter.drawPixmap(rect, pixmap, _crop(pixmap, rect))
            if i == self.current:
                painter.setPen(QColor(self.theme["accent"]))
                painter.drawRect(rect.adjusted(1, 1, -1, -1))
        if self.headers and self.headers[first][0] < top:      # sticky heading for the day scrolled into
            title = self.headers[first][1]
            box = QRectF(GAP, GAP, painter.fontMetrics().horizontalAdvance(title) + 24, HEADER_H - 2 * GAP)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(self.theme["bg"]))
            painter.drawRoundedRect(box, 6, 6)
            painter.setPen(QColor(self.theme["text_base"]))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, title)
        self._request(top, height)
        if self.total - (top + height) < height:
            self.near_end.emit()

    def _request(self, top: float, height: float):
        """Thumbnails for the visible rows first, then one screen below and above."""
        if self.loader is None:
            return
        span = (int(top // max(height, 1)), self.row_height)
        if span == self._requested:
            return
        self._requested = span
        order = []
        for rows in (self._rows_between(top, top + height), self._rows_between(top + height, top + 2 * height),
                     self._rows_between(top - height, top)):
            if rows:
                order.extend(self.keys[self.row_starts[rows.start]:self.row_starts[rows.stop]])
        dpr = self.devicePixelRatioF()
        self.loader.want(order, int(min(self.row_height * 1.6, 512) * dpr))

    # ── interaction ──
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._relayout.start()

    def wheelEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:     # zoom, keeping the item under the cursor
            anchor = self.item_at(event.position())
            self.row_height = int(np.clip(self.row_height * (1.15 if event.angleDelta().y() > 0 else 1 / 1.15),
                                          MIN_ROW, MAX_ROW))
            self.relayout()
            if anchor >= 0:
                self.verticalScrollBar().setValue(int(self.y[anchor] - event.position().y()))
            return
        super().wheelEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and (i := self.item_at(event.position())) >= 0:
            self.set_current(i)
            self.activated.emit(i)

    def viewportEvent(self, event):
        if event.type() == event.Type.ToolTip and self.tips:
            i = self.item_at(QPointF(event.pos()))
            QToolTip.showText(event.globalPos(), self.tips(i) if i >= 0 else "", self.viewport())
            return True
        return super().viewportEvent(event)

    def set_current(self, i: int):
        if not 0 <= i < len(self.keys):
            return
        self.current = i
        bar, top = self.verticalScrollBar(), self.verticalScrollBar().value()
        if self.y[i] < top + HEADER_H:
            bar.setValue(int(self.y[i] - HEADER_H))
        elif self.y[i] + self.h[i] > top + self.viewport().height():
            bar.setValue(int(self.y[i] + self.h[i] - self.viewport().height() + GAP))
        self.viewport().update()

    def keyPressEvent(self, event):
        i, key = self.current, event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and i >= 0:
            self.activated.emit(i)
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self.set_current(max(0, i + (1 if key == Qt.Key.Key_Right else -1)))
        elif key in (Qt.Key.Key_Up, Qt.Key.Key_Down) and len(self.keys):
            i = max(i, 0)
            row = bisect.bisect_right(self.row_starts, i) - 1 + (1 if key == Qt.Key.Key_Down else -1)
            if 0 <= row < len(self.row_starts) - 1:
                centre = self.x[i] + self.w[i] / 2
                span = range(self.row_starts[row], self.row_starts[row + 1])
                self.set_current(min(span, key=lambda j: abs(self.x[j] + self.w[j] / 2 - centre)))
        elif key == Qt.Key.Key_Home:
            self.set_current(0)
        elif key == Qt.Key.Key_End:
            self.set_current(len(self.keys) - 1)
        else:
            super().keyPressEvent(event)


def _crop(pixmap: QPixmap, rect: QRectF) -> QRectF:
    """Centre crop of the pixmap matching the target's aspect ratio."""
    pw, ph = pixmap.width(), pixmap.height()
    scale = max(rect.width() / pw, rect.height() / ph)
    w, h = rect.width() / scale, rect.height() / scale
    return QRectF((pw - w) / 2, (ph - h) / 2, w, h)


# ── the viewer ───────────────────────────────────────────────────────────────
class ImageView(QGraphicsView):
    """Zoom with the wheel (anchored under the cursor), pan by dragging, double-click toggles fit / 100 %."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.item = QGraphicsPixmapItem()
        self.item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.scene().addItem(self.item)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.fitted = True

    def show_pixmap(self, pixmap: QPixmap, logical_size: QSize | None = None):
        """logical_size: the original's size, so a thumbnail placeholder fills the same area as the original."""
        self.item.setPixmap(pixmap)
        if pixmap.isNull():
            return
        size = logical_size or pixmap.size()
        self.item.setScale(size.width() / max(pixmap.width(), 1))
        self.scene().setSceneRect(QRectF(0, 0, size.width(), size.height()))
        if self.fitted:
            self.fit()

    def fit(self):
        self.fitted = True
        self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def actual_size(self):
        self.fitted = False
        self.resetTransform()

    def wheelEvent(self, event):
        self.fitted = False
        factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        self.scale(factor, factor)

    def mouseDoubleClickEvent(self, event):
        self.actual_size() if self.fitted else self.fit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fitted:
            self.fit()


class Viewer(QWidget):
    back = Signal()
    step = Signal(int)
    similar = Signal(str)

    def __init__(self, theme: dict, parent=None):
        super().__init__(parent)
        self.row, self.path, self.token = None, None, 0
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.view = ImageView()
        self.notice = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.notice.setStyleSheet(f"color: {theme['text_secondary']}")
        self.info = QLabel(textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse, wordWrap=True,
                           alignment=Qt.AlignmentFlag.AlignTop)
        self.info.setMinimumWidth(260)
        panel = QScrollArea(widgetResizable=True)
        panel.setWidget(self.info)
        bar = QHBoxLayout()
        for text, tip, slot in [("←  Back", "Back to the photos (Esc)", self.back.emit),
                                ("‹", "Previous (Left)", lambda: self.step.emit(-1)),
                                ("›", "Next (Right)", lambda: self.step.emit(1)),
                                ("Fit", "Fit to window (F)", self.view.fit),
                                ("100%", "Actual size (1)", self.view.actual_size),
                                ("Open original", "Open in the default viewer (O)", self.open_original),
                                ("Show in folder", "Reveal in the file manager", self.reveal),
                                ("Find similar", "Photos that look like this one (S)",
                                 lambda: self.row and self.similar.emit(self.row["asset_id"]))]:
            button = QPushButton(text, toolTip=tip, focusPolicy=Qt.FocusPolicy.NoFocus)
            button.clicked.connect(slot)
            bar.addWidget(button)
            if text == "100%":
                bar.addStretch(1)
        left = QVBoxLayout()
        left.addWidget(self.view, 1)
        left.addWidget(self.notice)
        holder = QWidget()
        holder.setLayout(left)
        split = QSplitter()
        split.addWidget(holder)
        split.addWidget(panel)
        split.setStretchFactor(0, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(bar)
        layout.addWidget(split, 1)
        for keys, slot in [("Escape", self.back.emit), ("Backspace", self.back.emit),
                           ("Left", lambda: self.step.emit(-1)), ("Right", lambda: self.step.emit(1)),
                           ("F", self.view.fit), ("1", self.view.actual_size), ("O", self.open_original),
                           ("S", lambda: self.row and self.similar.emit(self.row["asset_id"]))]:
            action = QAction(self, shortcut=QKeySequence(keys), shortcutContext=Qt.ShortcutContext.WidgetWithChildrenShortcut)
            action.triggered.connect(slot)
            self.addAction(action)

    def show_asset(self, row: dict, path: Path | None, thumb: QPixmap | None):
        """Show the thumbnail at once, then the original when decoded. `row` is the full catalog row."""
        self.row, self.path, self.token = row, path, self.token + 1
        size = QSize(row.get("width") or 0, row.get("height") or 0)
        self.view.fitted = True
        if thumb is not None:
            self.view.show_pixmap(thumb, size if size.width() > 0 else None)
        else:
            self.view.show_pixmap(QPixmap())
        self.notice.setText("Loading original…")
        self.info.setText(_describe(row, path))
        if path is None:
            self.notice.setText("Original location unknown on this computer (set its root in browser.toml).")
            return
        token = self.token
        run_async(self.pool, partial(_load_original, path), lambda image, error: self._loaded(token, image, error))

    def _loaded(self, token: int, image, error):
        if token != self.token:
            return                                  # the user already moved on
        if error is not None:
            self.notice.setText(f"Original unavailable ({type(error).__name__}: {error}). Showing the thumbnail.")
            return
        self.notice.setText("")
        self.view.show_pixmap(QPixmap.fromImage(image))

    def open_original(self):
        if self.path is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path)))

    def reveal(self):
        if self.path is None:
            return
        if sys.platform == "win32":
            subprocess.Popen(f'explorer /select,"{self.path}"')
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(self.path)])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path.parent)))


def _load_original(path: Path) -> QImage:                # worker thread
    data = io.BytesIO(path.read_bytes())                  # one sequential read over SMB, for RAW and others alike
    image = embedding.load_image(data, raw=path.suffix.lower() in embedding.RAW_EXTS)
    data = image.tobytes("raw", "RGB")
    return QImage(data, image.width, image.height, 3 * image.width, QImage.Format.Format_RGB888).copy()


def _describe(row: dict, path: Path | None) -> str:
    def esc(value) -> str:
        return str(value).replace("&", "&amp;").replace("<", "&lt;")
    camera = camera_name(row.get("camera_make"), row.get("camera_model"))
    lines = [("Taken", f"{row.get('taken_at') or '?'}  <i>({row.get('taken_at_source') or '?'})</i>"),
             ("Camera", camera or "unknown"),
             ("Size", f"{row.get('width')} × {row.get('height')} px, {(row.get('size') or 0) / 1e6:.1f} MB"),
             ("Type", row.get("media_type") or "?"),
             ("Folder", f"{row.get('root_id')}/{esc(row.get('rel_path', ''))}")]
    if row.get("gps_lat") is not None and row.get("gps_lon") is not None:
        lines.append(("Location", f"{row['gps_lat']:.5f}, {row['gps_lon']:.5f}  <i>({row.get('gps_source')})</i>"))
    lines.append(("Original", esc(path) if path else "unknown on this computer"))
    lines.append(("Indexed", row.get("indexed_at") or "?"))
    return "<h3>{}</h3>".format(esc(row.get("filename", ""))) + "".join(
        f"<p><b>{label}</b><br>{value if label in ('Taken', 'Location', 'Size') else esc(value)}</p>"
        for label, value in lines)


# ── the window ───────────────────────────────────────────────────────────────
class MainWindow(QMainWindow):
    def __init__(self, open_generation, settings: QSettings, theme: dict, encoder_factory=None):
        """open_generation() -> client.Generation (runs off the UI thread). encoder_factory(gen) -> (text -> vector),
        default: the generation's text encoder (loading it takes a while; browsing works meanwhile)."""
        super().__init__()
        self.open_generation, self.settings, self.theme = open_generation, settings, theme
        self.encoder_factory = encoder_factory or _text_encoder
        self.gen, self.encoder, self.table, self.mode = None, None, None, ("browse",)
        self.limit, self.query_token, self.pending_query, self.loading_more = PAGE, 0, None, False
        self.encoder_loading, self.shown_token = False, -1
        self.db = QThreadPool(self)
        self.db.setMaxThreadCount(1)                    # one catalog query at a time
        self.model_pool = QThreadPool(self)
        self.model_pool.setMaxThreadCount(1)
        self.setWindowTitle("Lupa")
        icon = Path(__file__).with_name("icon.png")
        if icon.is_file():
            self.setWindowIcon(QIcon(str(icon)))

        self.search = QLineEdit(placeholderText="Search your photos…", clearButtonEnabled=True)
        self.search.setMinimumWidth(320)
        self.history = QStringListModel(settings.value("history", [], type=list))
        completer = QCompleter(self.history, self)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.search.setCompleter(completer)
        self.debounce = QTimer(self, singleShot=True, interval=600, timeout=self.run_query)
        self.filter_timer = QTimer(self, singleShot=True, interval=400, timeout=self.refresh)
        self.search.textEdited.connect(lambda _: (self._load_encoder(), self.debounce.start()))
        self.search.returnPressed.connect(self.run_query)
        self.date_from, self.date_to = (self._date_edit(tip) for tip in ("Taken on or after", "Taken on or before"))
        self.folder = QComboBox(toolTip="Folder (includes subfolders)", minimumContentsLength=18)
        self.folder.setEditable(True)
        self.folder.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.folder.completer().setFilterMode(Qt.MatchFlag.MatchContains)
        self.folder.completer().setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.camera = QComboBox(toolTip="Camera", minimumContentsLength=14)
        for combo in (self.folder, self.camera):
            combo.activated.connect(lambda _: self.refresh())
        reset = QPushButton("Reset", toolTip="Clear the search and all filters")
        reset.clicked.connect(self.reset)
        top = QHBoxLayout()
        top.addWidget(self.search, 3)
        for label, widget in [("From", self.date_from), ("to", self.date_to), (None, self.folder),
                              (None, self.camera)]:
            if label:
                top.addWidget(QLabel(label))
            top.addWidget(widget, 1 if widget in (self.folder, self.camera) else 0)
        top.addWidget(reset)
        self.banner = QLabel(wordWrap=True, visible=False)
        self.banner.setStyleSheet("background: #7a5a00; color: white; padding: 6px; border-radius: 4px")

        self.grid = Grid(theme)
        self.grid.activated.connect(self.open_item)
        self.grid.near_end.connect(self.more)
        self.grid.set_items([], np.empty(0, np.float32), [], None, message="Opening the catalog…")
        self.viewer = Viewer(theme)
        self.viewer.back.connect(self.close_viewer)
        self.viewer.step.connect(lambda d: self.open_item(self.grid.current + d))
        self.viewer.similar.connect(self.find_similar)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.grid)
        self.stack.addWidget(self.viewer)
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addLayout(top)
        layout.addWidget(self.banner)
        layout.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        for keys, slot in [("Ctrl+F", self.search.setFocus), ("Ctrl+L", self.search.setFocus), ("F5", self.reload)]:
            action = QAction(self, shortcut=QKeySequence(keys))
            action.triggered.connect(slot)
            self.addAction(action)
        if geometry := settings.value("geometry"):
            self.restoreGeometry(geometry)
        else:
            self.resize(1400, 900)
        self.reload()

    def _date_edit(self, tip: str) -> QDateEdit:
        edit = QDateEdit(calendarPopup=True, toolTip=f"{tip} (set to the earliest date for 'any')",
                         displayFormat="yyyy-MM-dd")
        edit.setMinimumDate(ANY_DATE)
        edit.setSpecialValueText("any")
        edit.setDate(ANY_DATE)
        edit.dateChanged.connect(lambda _: self.filter_timer.start())
        return edit

    # ── catalog lifecycle ──
    def reload(self):
        self.statusBar().showMessage("Opening the catalog (the first run also downloads the search model)…")
        run_async(self.db, self.open_generation, self._opened)

    def _opened(self, gen, error):
        if error is not None:
            self.grid.set_items([], np.empty(0, np.float32), [], None, message=f"No catalog: {error}")
            self.statusBar().showMessage("Catalog unavailable. Press F5 to retry.")
            return
        if self.gen is not None and self.gen is not gen:
            self.gen.close()
        self.gen = gen
        loader = ThumbLoader(gen, self)
        self.grid.set_loader(loader)
        problems = []
        if gen.cached_only:
            problems.append(f"Showing the cached catalog published {gen.manifest['created_at']}: the share is "
                            f"unavailable or invalid ({gen.problem}). Thumbnails and originals may be missing.")
        self._set_banner(problems)
        run_async(QThreadPool.globalInstance(), lambda: [r for r, p in gen.roots.items() if not Path(p).is_dir()],
                  lambda offline, e: self._set_banner(problems + ([f"Offline: {', '.join(offline)}: originals in "
                                                                   "these roots cannot be opened."] if offline else [])))
        QTimer.singleShot(3000, self._load_encoder)  # not at once: the first screen of thumbnails comes first
        self.refresh()
        run_async(self.db, gen.catalog.facets, self._facets)   # after the gallery query: same worker

    def _load_encoder(self):
        if self.encoder is None and self.gen is not None and not self.encoder_loading:
            self.encoder_loading = True
            self.search.setPlaceholderText("Search your photos… (loading the search model)")
            run_async(self.model_pool, partial(self.encoder_factory, self.gen), self._encoder_ready)

    def _set_banner(self, problems: list[str]):
        self.banner.setText("\n".join(problems))
        self.banner.setVisible(bool(problems))

    def _encoder_ready(self, encoder, error):
        self.encoder_loading = False
        if error is not None:
            self.search.setPlaceholderText(f"Search unavailable: {error}")
            return
        self.encoder = encoder
        self.search.setPlaceholderText("Search your photos…")
        if self.pending_query:
            self.run_query()

    def _facets(self, facets, error):
        if error is not None:
            return
        self.folder.blockSignals(True)
        self.folder.clear()
        self.folder.addItem("All folders", None)
        for (root_id, folder), count in sorted(facets["folders"].items()):
            self.folder.addItem(f"{root_id}/{folder}  ({count:,})" if folder else f"{root_id}  ({count:,})",
                                (root_id, folder))
        self.folder.blockSignals(False)
        self.camera.clear()
        self.camera.addItem("All cameras", None)
        for (make, model), count in facets["cameras"].most_common():
            self.camera.addItem(f"{camera_name(make, model) or 'Unknown camera'}  ({count:,})", (make, model))

    # ── queries ──
    def filters(self) -> Filters:
        folder, camera = self.folder.currentData(), self.camera.currentData()
        if self.folder.currentIndex() > 0 and self.folder.currentText() != self.folder.itemText(self.folder.currentIndex()):
            folder = None                               # free text typed but not chosen
        day = lambda edit: "" if edit.date() == ANY_DATE else edit.date().toString(Qt.DateFormat.ISODate)  # noqa: E731
        return Filters(date_from=day(self.date_from), date_to=day(self.date_to),
                       root_id=folder[0] if folder else "", folder=folder[1] if folder else "", camera=camera)

    def run_query(self):
        self.debounce.stop()
        text = self.search.text().strip()
        if not text and self.mode[0] == "similar":
            self.refresh()                              # filters changed while showing similar photos
            return
        if not text:
            self.mode = ("browse",)
        elif self.encoder is None:
            self.pending_query = text
            self.statusBar().showMessage("The search will run as soon as the search model has loaded…")
            return
        else:
            self.mode = ("search", text)
            self._remember(text)
        self.pending_query = None
        self.refresh()

    def find_similar(self, asset_id: str):
        self.mode = ("similar", asset_id)
        self.search.clear()
        self.close_viewer()
        self.refresh()

    def reset(self):
        self.search.clear()
        for edit in (self.date_from, self.date_to):
            edit.blockSignals(True)
            edit.setDate(ANY_DATE)
            edit.blockSignals(False)
        self.folder.setCurrentIndex(0)
        self.camera.setCurrentIndex(0)
        self.mode = ("browse",)
        self.refresh()

    def refresh(self, more: bool = False):
        """Re-run the current mode with the current filters; `more` extends a ranked list by one page."""
        if self.gen is None:
            return
        self.limit = self.limit + PAGE if more else PAGE
        self.query_token += 1
        token, mode, filters, limit, gen, encoder = self.query_token, self.mode, self.filters(), self.limit, self.gen, self.encoder

        def query():
            if mode[0] == "browse":
                return gen.catalog.browse(filters)
            if mode[0] == "search":
                vector = encoder(mode[1])
            else:
                vector = gen.catalog.asset(mode[1], vector=True)["vector"]
            return pa.Table.from_pylist(gen.catalog.search(vector, limit, filters))
        self.statusBar().showMessage("Searching…" if mode[0] != "browse" else "Loading…")
        run_async(self.db, query, lambda table, error: self._show(token, table, error, more))

    def more(self):
        """Scrolled near the end of a ranked list that filled its page: fetch one more page."""
        if self.mode[0] != "browse" and self.table is not None and self.table.num_rows >= self.limit \
                and not self.loading_more:
            self.loading_more = True
            self.refresh(more=True)

    def _show(self, token: int, table, error, more: bool):
        self.loading_more = False
        if token != self.query_token:
            return                                      # superseded by a newer query
        self.shown_token = token
        if error is not None:
            self.statusBar().showMessage(f"Query failed: {type(error).__name__}: {error}")
            return
        self.table = table
        n = table.num_rows
        keys = table["thumb"].to_pylist() if n else []
        if self.mode[0] == "browse":
            groups = day_groups(table["taken_at"].to_pylist()) if n else []
            message, status = "No photos match these filters.", f"{n:,} photos"
        else:
            title = (f"Results for “{self.mode[1]}”" if self.mode[0] == "search"
                     else f"Similar to {self._name(self.mode[1])}")
            groups = [(title, 0, n)] if n else []
            message, status = "Nothing found.", f"{title}: {n:,}{'+' if n >= self.limit else ''} shown, best first"
        tips = partial(self._tip, table)
        self.grid.set_items(keys, _aspects(table) if n else np.empty(0, np.float32), groups, tips,
                            keep_scroll=more, message=message)
        if self.gen is not None:
            status += f"  ·  catalog published {self.gen.manifest['created_at']}"
            if self.gen.cached_only:
                status += " (cached copy)"
        self.statusBar().showMessage(status)

    def _name(self, asset_id: str) -> str:
        row = self.gen.catalog.asset(asset_id) if self.gen else None
        return row["filename"] if row else "photo"

    @staticmethod
    def _tip(table: pa.Table, i: int) -> str:
        row = table.slice(i, 1).to_pylist()[0]
        score = f"\nscore {row['score']:.3f}" if "score" in row else ""
        return f"{row['rel_path']}\n{row['taken_at']}{score}"

    def _remember(self, text: str):
        items = [text] + [h for h in self.history.stringList() if h != text]
        self.history.setStringList(items[:HISTORY])
        self.settings.setValue("history", self.history.stringList())

    # ── viewer ──
    def open_item(self, i: int):
        if self.table is None or not 0 <= i < self.table.num_rows:
            return
        self.grid.set_current(i)
        brief = self.table.slice(i, 1).to_pylist()[0]
        row = self.gen.catalog.asset(brief["asset_id"]) or brief
        try:
            path = self.gen.resolve(row["root_id"], row["rel_path"])
        except client.ClientError:
            path = None
        self.viewer.show_asset(row, path, self.grid.loader.pixmap(brief["thumb"]) if self.grid.loader else None)
        self.stack.setCurrentWidget(self.viewer)
        self.viewer.view.setFocus()

    def close_viewer(self):
        self.stack.setCurrentWidget(self.grid)
        self.grid.setFocus()

    def closeEvent(self, event):
        self.settings.setValue("geometry", self.saveGeometry())
        if self.gen is not None:
            self.gen.close()
        super().closeEvent(event)


def _text_encoder(gen: client.Generation):
    import onnxruntime as ort
    session = ort.InferenceSession(str(gen.models[embedding.TEXT_ENCODER]), providers=ort.get_available_providers())
    tokenizer = embedding.load_tokenizer(gen.models[embedding.TOKENIZER])
    return lambda text: embedding.encode_texts(session, tokenizer, [text])[0]


def _ask_for_share(settings_path: Path) -> Path | None:
    """First run with nothing configured: ask for the share folder and remember it in the per-user browser.toml."""
    while True:
        chosen = QFileDialog.getExistingDirectory(None, "Choose the Lupa catalog folder on the NAS (contains "
                                                        "'generations' and 'blobs')")
        if not chosen:
            return None
        path = Path(chosen)
        if (path / "generations").is_dir() and (path / "blobs").is_dir():
            settings_path.parent.mkdir(parents=True, exist_ok=True)
            old = settings_path.read_text(encoding="utf-8") if settings_path.is_file() else "version = 1\n"
            # top-level key first (before any [roots] table); a JSON string is a valid TOML basic string
            settings_path.write_text(f"publish_dir = {json.dumps(str(path))}\n{old}", encoding="utf-8")
            return path
        QMessageBox.warning(None, "Lupa", f"{path} is not a Lupa catalog folder.")


def run(publish_dir: Path | None, cache_dir: Path | None, roots: dict | None, settings_path: Path) -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Lupa")
    QPixmapCache.setCacheLimit(PIXMAP_CACHE_KB)
    from AppStyles import apply_palette, get_stylesheet, get_theme
    settings = QSettings("Lupa", "Browser")
    theme = get_theme(settings)
    apply_palette(app, theme)
    app.setStyleSheet(get_stylesheet(theme))
    if publish_dir is None:
        publish_dir = _ask_for_share(settings_path)
        if publish_dir is None:
            return 2
    window = MainWindow(lambda: client.open_catalog(publish_dir, cache_dir, roots), settings, theme)
    window.show()
    return app.exec()
