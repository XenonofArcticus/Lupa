"""Lupa desktop browser: browse and search the published catalog (docs/BROWSER.md). Read-only: originals are only
ever opened, never modified. Started by `python lupa_browser.py` with no command.

Everything slow runs off the UI thread: syncing the catalog, loading the text encoder, catalog queries (one worker;
single-row lookups for the viewer are quick and run inline), thumbnail reads from the share's packs and decoding (a small pool, cancelled
when they scroll out of view), and decoding originals. The grid paints only what is visible: no widget or decoded
image per catalog entry.

People, recognised text and duplicate groups come with the catalog. Naming people is the one thing the browser can
change, and only when an edits folder is configured: each change is a new small file there, which the indexer merges
at its next run (faces.py); this window previews its own pending edits meanwhile.
"""
import bisect
import copy
import dataclasses
import io
import json
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from PIL import Image
from PySide6.QtCore import (QDate, QItemSelectionModel, QLocale, QObject, QPointF, QRect, QRectF, QSettings, QSize,
                            QStringListModel, Qt, QThreadPool, QTimer, QUrl, Signal)
from PySide6.QtGui import (QAction, QColor, QDesktopServices, QFont, QIcon, QImage, QKeySequence, QPainter, QPen,
                           QPixmap, QPixmapCache)
from PySide6.QtWidgets import (QAbstractItemView, QAbstractScrollArea, QApplication, QButtonGroup, QCheckBox,
                               QComboBox, QCompleter, QDateEdit, QFileDialog, QGraphicsPixmapItem, QGraphicsScene,
                               QGraphicsView, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListView, QListWidget,
                               QListWidgetItem, QMainWindow, QMessageBox, QPushButton, QScrollArea, QSplitter,
                               QStackedWidget, QToolTip, QVBoxLayout, QWidget)

import client
import embedding
import faces as facelib
import query as query_parser
from catalog import Filters

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

PAGE = 1000                               # search results per page; the More button loads the next page
ROW_HEIGHT, MIN_ROW, MAX_ROW = 200, 100, 480
GAP, HEADER_H = 4, 44
THUMB_THREADS = 4
PIXMAP_CACHE_KB = 256 * 1024
HISTORY = 50
ANY_DATE = QDate(1800, 1, 1)
FACE_ICON = 112
CLOSEUP, PANEL, SAMPLES = 240, 360, 24   # People view side panel: close-up size, photo width, faces added at a time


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


def country_name(cc: str) -> str:
    territory = QLocale.codeToTerritory(cc) if cc else QLocale.Territory.AnyTerritory
    return QLocale.territoryToString(territory) if territory != QLocale.Territory.AnyTerritory else cc


def place_label(place: tuple) -> str:
    """(cc[, region[, city]]) -> 'city, region, country'."""
    return ", ".join([*reversed(place[1:]), country_name(place[0])]) if place else ""


class Duplicates:
    """Groups of identical-looking files (catalog `duplicates`): the gallery shows each group's primary only."""

    def __init__(self, table: pa.Table | None = None):
        self.group_of, self.members = {}, {}
        if table is not None:
            for asset_id, group in zip(table["asset_id"].to_pylist(), table["group"].to_pylist()):
                self.group_of[asset_id] = group
                self.members.setdefault(group, []).append(asset_id)
        self.hidden = pa.array([a for a, g in self.group_of.items() if a != g], pa.string())

    def copies(self, asset_id: str) -> list[str]:
        return [a for a in self.members.get(self.group_of.get(asset_id), []) if a != asset_id]

    def collapse(self, table: pa.Table) -> pa.Table:
        if not len(self.hidden) or not table.num_rows:
            return table
        return table.filter(pc.invert(pc.is_in(table["asset_id"], value_set=self.hidden)))


def face_crop(image: QImage, box, size: int) -> QImage:
    """A square around a face (box in 0..1 of the oriented image), with some margin."""
    w, h = image.width(), image.height()
    side = min(max((box[2] - box[0]) * w, (box[3] - box[1]) * h) * 1.7, w, h)
    x = min(max((box[0] + box[2]) / 2 * w - side / 2, 0), w - side)     # shifted, not cut, at the image's edge
    y = min(max((box[1] + box[3]) / 2 * h - side / 2, 0), h - side)
    return image.copy(QRect(int(x), int(y), max(int(side), 1), max(int(side), 1))).scaled(
        size, size, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)


def ask_name(parent, names, title: str, text: str = "") -> str:
    """The name exactly as typed. Existing names are offered as you type, in any case, but never replace what was
    typed (a combo box would swap 'Ann Lee' for an existing 'ANn Lee', so capitals could never be corrected)."""
    dialog = QInputDialog(parent, windowTitle="Lupa", labelText=title, textValue=text)
    completer = QCompleter(sorted(names, key=str.casefold), dialog)
    completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
    completer.setFilterMode(Qt.MatchFlag.MatchContains)
    dialog.findChild(QLineEdit).setCompleter(completer)
    return dialog.textValue().strip() if dialog.exec() else ""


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

    def __init__(self, theme: dict, parent=None):
        super().__init__(parent)
        self.theme, self.loader, self.row_height = theme, None, ROW_HEIGHT
        self.keys, self.aspects, self.groups, self.tips, self.badges = [], np.empty(0, np.float32), [], None, {}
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

    def set_items(self, keys: list[str], aspects: np.ndarray, groups: list, tips, keep_scroll=False, message="",
                  badges=None):
        """tips(i) -> tooltip text; message is shown when there are no items; badges: index -> short text."""
        scroll = self.verticalScrollBar().value()
        self.keys, self.aspects, self.groups, self.tips, self.message = keys, aspects, groups, tips, message
        self.badges = badges or {}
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
            if i in self.badges:                     # e.g. "+2": copies of this photo are hidden
                text = self.badges[i]
                box = QRectF(rect.right() - painter.fontMetrics().horizontalAdvance(text) - 14, rect.top() + 4,
                             painter.fontMetrics().horizontalAdvance(text) + 10, painter.fontMetrics().height() + 2)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(0, 0, 0, 150))
                painter.drawRoundedRect(box, 4, 4)
                painter.setPen(QColor("white"))
                painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
            if i == self.current:
                painter.setPen(QColor(self.theme["accent"]))
                painter.setBrush(Qt.BrushStyle.NoBrush)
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


# ── people ───────────────────────────────────────────────────────────────────
class _IconRelay(QObject):
    ready = Signal(int, str, str, QImage)  # (token, group key or '' for the side panel, face id, face crop)
    preview = Signal(int, str, QImage)     # (preview token, 'photo' or 'closeup', image)


def _icon_list(size: int, extra: int, theme: dict, **kwargs) -> QListWidget:
    """An icon grid whose selection shows (the app style draws selected items in the background colour)."""
    view = QListWidget(viewMode=QListView.ViewMode.IconMode, movement=QListView.Movement.Static,
                       resizeMode=QListView.ResizeMode.Adjust, wordWrap=True, uniformItemSizes=True, **kwargs)
    view.setIconSize(QSize(size, size))
    view.setGridSize(QSize(size + extra, size + extra))
    accent = QColor(theme["accent"])
    view.setStyleSheet(f"QListWidget::item:selected {{ background: rgba({accent.red()}, {accent.green()}, "
                       f"{accent.blue()}, 110); border: 2px solid {theme['accent']}; }}")
    return view


class PeoplePage(QWidget):
    """Named people, then unnamed groups of similar faces (largest first), one list item per group, not per photo.
    Beside it, the group under the cursor: its face sharp from the original, the whole photo with the face marked,
    and more of its faces (one per photo) to look at and, for a named person, to choose as their picture."""
    show_people = Signal(list)            # group keys: photos showing all of them
    name_groups = Signal(list)            # group keys: one name for all of them
    open_asset = Signal(str)
    set_cover = Signal(str, str)          # (person id, face id)

    def __init__(self, theme: dict, parent=None):
        super().__init__(parent)
        self.theme, self.gen, self.people, self.groups, self.info = theme, None, None, [], {}
        self.token, self.items, self.crops = 0, {}, {}                     # crops: face id -> QIcon
        self.group, self.face_id, self.preview_token, self.sample_items, self.sample_order = None, "", 0, {}, []
        self.list = _icon_list(FACE_ICON, 36, theme, selectionMode=QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.itemActivated.connect(lambda item: self.show_people.emit([item.data(Qt.ItemDataRole.UserRole)]))
        self.list.itemSelectionChanged.connect(self._selection)
        self.summary = QLabel()
        self.summary.setStyleSheet(f"color: {theme['text_secondary']}")
        self.show_button = QPushButton("Show photos", toolTip="Photos showing everyone selected", enabled=False)
        self.show_button.clicked.connect(lambda: self.show_people.emit(self.selected()))
        self.name_button = QPushButton("Name…", enabled=False)
        self.name_button.clicked.connect(lambda: self.name_groups.emit(self.selected()))
        bar = QHBoxLayout()
        bar.addWidget(self.summary, 1)
        bar.addWidget(self.show_button)
        bar.addWidget(self.name_button)

        self.title = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.title.setStyleSheet("font-weight: bold")
        self.closeup = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.closeup.setFixedSize(CLOSEUP, CLOSEUP)
        self.photo = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.photo.setFixedSize(PANEL, PANEL * 3 // 4)
        self.samples = _icon_list(56, 8, theme)
        self.samples.currentItemChanged.connect(
            lambda item, _: item is not None and self._show_face(item.data(Qt.ItemDataRole.UserRole)))
        scroll = self.samples.verticalScrollBar()             # more faces as you scroll to the end...
        scroll.valueChanged.connect(lambda value: value == scroll.maximum() and self._more_samples())
        scroll.rangeChanged.connect(lambda _, top: top == 0 and self._more_samples())   # ...or once they all fit
        open_button = QPushButton("Open photo", toolTip="This photo full size, with everything known about it")
        open_button.clicked.connect(lambda: self.open_asset.emit(self.people.faces[self.face_id].asset_id))
        self.cover_button = QPushButton("Use as picture")
        self.cover_button.clicked.connect(lambda: self.set_cover.emit(self.group.key[2:], self.face_id))
        buttons = QHBoxLayout()
        buttons.addWidget(open_button)
        buttons.addWidget(self.cover_button)
        self.panel = QWidget(visible=False)
        self.panel.setFixedWidth(PANEL + 16)
        side = QVBoxLayout(self.panel)
        side.setContentsMargins(8, 0, 0, 0)
        side.addWidget(self.title)
        side.addWidget(self.closeup, 0, Qt.AlignmentFlag.AlignHCenter)
        side.addWidget(self.photo)
        side.addLayout(buttons)
        side.addWidget(QLabel("More of their faces, clearest first, one a day, newest first. Click one; scroll for "
                              "more.", wordWrap=True))
        side.addWidget(self.samples, 1)
        body = QHBoxLayout()
        body.addWidget(self.list, 1)
        body.addWidget(self.panel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(bar)
        layout.addLayout(body, 1)
        self.placeholder = QPixmap(FACE_ICON, FACE_ICON)
        self.placeholder.fill(QColor(theme["surface_hover"]))
        self.relay = _IconRelay()
        self.relay.ready.connect(self._icon)
        self.relay.preview.connect(self._preview)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(4)
        self.editable = False

    def selected(self) -> list[str]:
        return [item.data(Qt.ItemDataRole.UserRole) for item in self.list.selectedItems()]

    def _selection(self):
        n = len(self.list.selectedItems())
        self.show_button.setEnabled(n > 0)
        self.name_button.setEnabled(self.editable and n > 0)
        self.name_button.setText(f"Name {n} as one person…" if n > 1 else "Name…")
        item = self.list.currentItem()
        key = item.data(Qt.ItemDataRole.UserRole) if item is not None and item.isSelected() else None
        if key != (self.group.key if self.group else None):
            self._show_group(key)

    def set_people(self, gen: client.Generation, people: facelib.People, groups: list, editable: bool,
                   info: dict | None = None):
        """info: asset id -> (width, height, taken_at), for ordering faces (facelib.rank)."""
        if gen is not self.gen:
            self.crops = {}
        covers = {g.key: g.cover for g in self.groups}      # selection follows faces: naming changes a group's key
        keep, current = {covers.get(k) for k in self.selected()} - {None}, self.list.currentItem()
        current = covers.get(current.data(Qt.ItemDataRole.UserRole)) if current is not None else None
        self.gen, self.people, self.groups, self.info = gen, people, groups, info or {}
        self.editable, self.token, self.group = editable, self.token + 1, None
        self.panel.hide()                                   # shown again below if a group stays selected
        named = sum(1 for g in groups if g.name)
        self.summary.setText(f"{named} named, {len(groups) - named} unnamed groups of similar faces  ·  click to look, "
                             "Ctrl+click or Shift+click to select several"
                             + ("" if editable else "  ·  naming is off: set people_edits in browser.toml"))
        self.name_button.setToolTip("Name the selected group, or rename a person; groups named alike become one "
                                    "person" if editable else
                                    "Naming needs an edits folder (people_edits in browser.toml, or --people-edits)")
        self.list.blockSignals(True)                        # rebuilt after every edit: keep what was selected
        self.list.clear()
        self.items = {}
        for g in groups:
            text = f"{g.name or 'Unnamed'} · {g.photos:,}"
            item = QListWidgetItem(self.crops.get(g.cover) or QIcon(self.placeholder), text)
            item.setData(Qt.ItemDataRole.UserRole, g.key)
            item.setToolTip(f"{people.label(g.key)}: {g.photos:,} photos, {len(g.faces):,} faces")
            self.list.addItem(item)
            self.items[g.key] = item
            if current in g.faces:
                self.list.setCurrentItem(item, QItemSelectionModel.SelectionFlag.NoUpdate)
            if keep and not keep.isdisjoint(g.faces):
                item.setSelected(True)
        self.list.blockSignals(False)
        covers = [(g.key, g.cover, people.faces[g.cover]) for g in groups if g.cover not in self.crops]
        for i in range(4):                                  # four readers: one SMB round trip each at a time
            self.pool.start(partial(self._load_icons, gen, covers[i::4], self.token))
        self._selection()

    def _show_group(self, key: str | None):
        self.group = next((g for g in self.groups if g.key == key), None) if key else None
        self.panel.setVisible(self.group is not None)
        self.samples.blockSignals(True)
        self.samples.clear()
        self.sample_items, self.sample_order = {}, []
        if self.group is None:
            self.samples.blockSignals(False)
            return
        g, faces = self.group, self.people.faces
        self.title.setText(f"{g.name or 'Unnamed person'}  ·  {g.photos:,} photo{'s' if g.photos != 1 else ''}")
        first, rest, seen, days = [g.cover], [], {faces[g.cover].asset_id}, {facelib.rank(faces[g.cover], self.info)[3]}
        for r, f in sorted(((facelib.rank(faces[f], self.info), f) for f in g.faces), reverse=True):
            if faces[f].asset_id not in seen:                # one face per photo, the best one a day first
                seen.add(faces[f].asset_id)
                (rest if r[3] in days else first).append(f)
                days.add(r[3])
        self.sample_order = first + rest
        self._more_samples()
        self.samples.setCurrentRow(0)
        self.samples.blockSignals(False)
        self._show_face(g.cover)

    def _more_samples(self):
        batch = self.sample_order[self.samples.count():self.samples.count() + SAMPLES]
        for f in batch:
            item = QListWidgetItem(self.crops.get(f) or QIcon(self.placeholder), "")
            item.setData(Qt.ItemDataRole.UserRole, f)
            self.samples.addItem(item)
            self.sample_items[f] = item
        missing = [("", f, self.people.faces[f]) for f in batch if f not in self.crops]
        if missing:
            self.pool.start(partial(self._load_icons, self.gen, missing, self.token))
        if batch:
            QTimer.singleShot(0, self._fill_samples)

    def _fill_samples(self):        # all fit (adding them did not change the scroll range): no scrolling to ask for more
        self.samples.doItemsLayout()
        if self.samples.verticalScrollBar().maximum() == 0:
            self._more_samples()

    def _show_face(self, face_id: str):
        self.face_id, self.preview_token = face_id, self.preview_token + 1
        named = self.group.key.startswith("p:")
        self.cover_button.setEnabled(self.editable and named and face_id != self.group.cover)
        self.cover_button.setToolTip("Show this person with this face in the list" if named
                                     else "Name this person first")
        self.closeup.setPixmap(QPixmap())
        self.photo.setPixmap(QPixmap())
        self.pool.start(partial(self._load_preview, self.gen, self.people.faces[face_id], self.preview_token))

    def _load_preview(self, gen, face: facelib.Face, token: int):     # worker thread
        row = gen.catalog.asset(face.asset_id)
        if row is None or token != self.preview_token:
            return
        data = gen.thumbnail(row["thumb"])
        thumb = QImage.fromData(data, "WEBP") if data else QImage()
        if not thumb.isNull():
            self.relay.preview.emit(token, "photo", thumb)
            self.relay.preview.emit(token, "closeup", face_crop(thumb, face.box, CLOSEUP))   # soft, until...
        try:
            original = _load_original(gen.resolve(row["root_id"], row["rel_path"]))
        except Exception:                 # offline, moved or unreadable: the thumbnail's close-up stays
            return
        if token == self.preview_token:
            self.relay.preview.emit(token, "closeup", face_crop(original, face.box, CLOSEUP))  # ...the sharp one

    def _preview(self, token: int, kind: str, image: QImage):
        if token != self.preview_token:
            return
        if kind == "closeup":
            self.closeup.setPixmap(QPixmap.fromImage(image))
            return
        pixmap = QPixmap.fromImage(image.scaled(self.photo.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                Qt.TransformationMode.SmoothTransformation))
        box, w, h = self.people.faces[self.face_id].box, pixmap.width(), pixmap.height()
        painter = QPainter(pixmap)
        painter.setPen(QPen(QColor(self.theme["accent"]), 2))
        painter.drawRect(QRectF(box[0] * w, box[1] * h, (box[2] - box[0]) * w, (box[3] - box[1]) * h))
        painter.end()
        self.photo.setPixmap(pixmap)

    def _load_icons(self, gen, covers, token):             # worker thread
        thumbs = {}
        if covers:
            table = gen.catalog.browse(Filters(assets=frozenset(face.asset_id for _, _, face in covers)))
            thumbs = dict(zip(table["asset_id"].to_pylist(), table["thumb"].to_pylist()))
        for key, face_id, face in covers:
            if token != self.token:
                return
            data = gen.thumbnail(thumbs.get(face.asset_id, ""))
            image = QImage.fromData(data, "WEBP") if data else QImage()
            if not image.isNull():
                self.relay.ready.emit(token, key, face_id, face_crop(image, face.box, FACE_ICON))

    def _icon(self, token: int, key: str, face_id: str, image: QImage):
        self.crops[face_id] = QIcon(QPixmap.fromImage(image))
        if token == self.token and key in self.items:
            self.items[key].setIcon(self.crops[face_id])
        if face_id in self.sample_items:
            self.sample_items[face_id].setIcon(self.crops[face_id])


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
    link = Signal(str)                    # "person:<group key>", "asset:<id>", "remove:<face id>", "name:<face id>"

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
        self.info.linkActivated.connect(self.link.emit)
        self.extra = ""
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

    def set_extra(self, html: str):
        """People, text, place and copies (from the window, which knows them) below the file's own details."""
        self.extra = html
        if self.row is not None:
            self.info.setText(_describe(self.row, self.path) + html)

    def show_asset(self, row: dict, path: Path | None, thumb: QPixmap | None, extra: str = ""):
        """Show the thumbnail at once, then the original when decoded. `row` is the full catalog row."""
        self.row, self.path, self.token, self.extra = row, path, self.token + 1, extra
        size = QSize(row.get("width") or 0, row.get("height") or 0)
        self.view.fitted = True
        if thumb is not None:
            self.view.show_pixmap(thumb, size if size.width() > 0 else None)
        else:
            self.view.show_pixmap(QPixmap())
        self.notice.setText("Loading original…")
        self.info.setText(_describe(row, path) + extra)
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
    data = path.read_bytes()                              # one sequential read over SMB, for RAW and others alike
    image = embedding.load_image(io.BytesIO(data), raw=embedding.is_raw(path.suffix, data))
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
    def __init__(self, open_generation, settings: QSettings, theme: dict, encoder_factory=None,
                 edits_dir: Path | None = None):
        """open_generation() -> client.Generation (runs off the UI thread). encoder_factory(gen) -> (text -> vector),
        default: the generation's text encoder (loading it takes a while; browsing works meanwhile). edits_dir: where
        people edits go (None: naming is off)."""
        super().__init__()
        self.open_generation, self.settings, self.theme = open_generation, settings, theme
        self.encoder_factory, self.edits_dir = encoder_factory or _text_encoder, edits_dir
        self.gen, self.encoder, self.table, self.mode = None, None, None, ("browse",)
        self.limit, self.query_token, self.pending_query, self.loading_more = PAGE, 0, None, False
        self.encoder_loading, self.shown_token, self.raw_rows = False, -1, 0
        self.dups, self.people, self.texts, self.paths, self.info = Duplicates(), None, {}, None, {}
        self.person_filter, self.parsed, self.place_names, self.groups = [], None, {}, []
        self.db = QThreadPool(self)
        self.db.setMaxThreadCount(1)                    # one catalog query at a time
        self.model_pool = QThreadPool(self)
        self.model_pool.setMaxThreadCount(1)
        self.setWindowTitle("Lupa")
        icon = Path(__file__).with_name("icon.png")
        if icon.is_file():
            self.setWindowIcon(QIcon(str(icon)))

        self.search = QLineEdit(placeholderText="Search your photos…", clearButtonEnabled=True,
                                toolTip='Describe a photo. Known names, years ("June 2018"), places and "quoted '
                                        'words" (text in the photo or its file name) become exact filters.')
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
        self.place = QComboBox(toolTip="Place (from the photo's GPS position)", minimumContentsLength=12)
        for combo in (self.folder, self.camera, self.place):
            combo.activated.connect(lambda _: self.refresh())
        self.copies = QCheckBox("Copies", toolTip="Also show copies of the same photo (resized, exported, rotated "
                                                  "or duplicated files). Off: one per photo, marked +N.")
        self.copies.toggled.connect(lambda _: self.refresh())
        reset = QPushButton("Reset", toolTip="Clear the search and all filters")
        reset.clicked.connect(self.reset)
        self.pages = QButtonGroup(self)
        top = QHBoxLayout()
        for i, (text, tip) in enumerate([("Photos", "All photos, newest first"),
                                         ("People", "People and groups of similar faces")]):
            button = QPushButton(text, toolTip=tip, checkable=True, checked=i == 0)
            self.pages.addButton(button, i)
            top.addWidget(button)
        self.pages.idClicked.connect(lambda i: self.show_people_page() if i else self.close_viewer())
        top.addWidget(self.search, 3)
        for label, widget in [("From", self.date_from), ("to", self.date_to), (None, self.folder),
                              (None, self.camera), (None, self.place)]:
            if label:
                top.addWidget(QLabel(label))
            top.addWidget(widget, 1 if isinstance(widget, QComboBox) else 0)
        top.addWidget(self.copies)
        top.addWidget(reset)
        self.chips = QHBoxLayout()
        chips = QWidget()
        chips.setLayout(self.chips)
        self.chips.setContentsMargins(0, 0, 0, 0)
        self.chip_row = chips
        self.banner = QLabel(wordWrap=True, visible=False)
        self.banner.setStyleSheet("background: #7a5a00; color: white; padding: 6px; border-radius: 4px")

        self.grid = Grid(theme)
        self.grid.activated.connect(self.open_item)
        self.grid.set_items([], np.empty(0, np.float32), [], None, message="Opening the catalog…")
        self.viewer = Viewer(theme)
        self.viewer.back.connect(self.close_viewer)
        self.viewer.step.connect(lambda d: self.open_item(self.grid.current + d))
        self.viewer.similar.connect(self.find_similar)
        self.viewer.link.connect(self._link)
        self.people_page = PeoplePage(theme)
        self.people_page.show_people.connect(self.show_people)
        self.people_page.name_groups.connect(self.name_groups)
        self.people_page.open_asset.connect(lambda asset_id: self._link(f"asset:{asset_id}"))
        self.people_page.set_cover.connect(lambda pid, face: self.edit([{"op": "cover", "person": pid, "face": face}]))
        self.stack = QStackedWidget()
        for page in (self.grid, self.viewer, self.people_page):
            self.stack.addWidget(page)
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addLayout(top)
        layout.addWidget(self.chip_row)
        layout.addWidget(self.banner)
        layout.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self.more_button = QPushButton(f"Show {PAGE:,} more", toolTip="Add the next best matches", visible=False)
        self.more_button.clicked.connect(self.more)
        self.statusBar().addPermanentWidget(self.more_button)
        self._update_chips()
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

        def open_():
            gen = self.open_generation()
            return gen, Duplicates(gen.catalog.duplicate_rows())     # small, and the gallery needs it first
        run_async(self.db, open_, self._opened)

    def _opened(self, result, error):
        if error is not None:
            self.grid.set_items([], np.empty(0, np.float32), [], None, message=f"No catalog: {error}")
            self.statusBar().showMessage("Catalog unavailable. Press F5 to retry.")
            return
        gen, self.dups = result
        if self.gen is not None and self.gen is not gen:
            self.gen.close()
        self.gen, self.paths = gen, None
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
        run_async(self.db, partial(_load_people, gen, self.edits_dir), self._people_ready)

    def _people_ready(self, result, error):
        if error is not None:
            self.statusBar().showMessage(f"People unavailable: {type(error).__name__}: {error}")
            return
        self.people, self.groups, self.info, texts = result
        if texts is not None:
            self.texts = texts
        self._people_changed()

    def _people_changed(self):
        self.people_page.set_people(self.gen, self.people, self.groups, self.edits_dir is not None, self.info)
        self._update_chips()
        if self.stack.currentWidget() is self.viewer and self.viewer.row:
            self.viewer.set_extra(self._details(self.viewer.row))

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
        self.place.clear()
        self.place.addItem("All places" if facets["places"] else "No GPS positions", ())
        self.place_names = {}
        for place, count in sorted(facets["places"].items(), key=lambda kv: [country_name(kv[0][0]), *kv[0][1:]]):
            name = place[-1] if len(place) > 1 else country_name(place[0])
            self.place.addItem(f"{'    ' * (len(place) - 1)}{name}  ({count:,})", place)
            self.place_names.setdefault(name, place)
        self.place.setEnabled(bool(facets["places"]))

    # ── queries ──
    def filters(self) -> Filters:
        folder, camera = self.folder.currentData(), self.camera.currentData()
        if self.folder.currentIndex() > 0 and self.folder.currentText() != self.folder.itemText(self.folder.currentIndex()):
            folder = None                               # free text typed but not chosen
        day = lambda edit: "" if edit.date() == ANY_DATE else edit.date().toString(Qt.DateFormat.ISODate)  # noqa: E731
        date_from, date_to, place = day(self.date_from), day(self.date_to), self.place.currentData() or ()
        if parsed := self.parsed:                       # recognised in the query: narrows the explicit filters
            date_from = max(date_from, parsed.date_from) if parsed.date_from else date_from
            date_to = min(filter(None, [date_to, parsed.date_to]), default="")
            place = parsed.place or place
        return Filters(date_from=date_from, date_to=date_to, root_id=folder[0] if folder else "",
                       folder=folder[1] if folder else "", camera=camera, place=tuple(place))

    def run_query(self):
        self.debounce.stop()
        text = self.search.text().strip()
        names = {name: f"p:{pid}" for pid, name in (self.people.names.items() if self.people else ())}
        parsed = query_parser.parse(text, names, self.place_names) if text else None
        self.parsed = parsed if parsed and parsed.recognised else None
        semantic = parsed.semantic if parsed else ""
        if not text and self.mode[0] == "similar":
            self.refresh()                              # filters changed while showing similar photos
            return
        if not semantic:
            self.mode = ("browse",)
            if text:
                self._remember(text)
        elif self.encoder is None:
            self.pending_query = text
            self.statusBar().showMessage("The search will run as soon as the search model has loaded…")
            return
        else:
            self.mode = ("search", semantic)
            self._remember(text)
        self.pending_query = None
        self._update_chips()
        self.refresh()

    def find_similar(self, asset_id: str):
        self.mode = ("similar", asset_id)
        self.search.clear()
        self.parsed = None
        self.close_viewer()
        self.refresh()

    def show_people(self, keys: list[str]):
        """Photos showing everyone in `keys` (group keys)."""
        self.person_filter = list(keys)
        self.search.clear()
        self.parsed, self.mode = None, ("browse",)
        self.close_viewer()
        self._update_chips()
        self.refresh()

    def reset(self):
        self.search.clear()
        for edit in (self.date_from, self.date_to):
            edit.blockSignals(True)
            edit.setDate(ANY_DATE)
            edit.blockSignals(False)
        for combo in (self.folder, self.camera, self.place):
            combo.setCurrentIndex(0)
        self.person_filter, self.parsed, self.mode = [], None, ("browse",)
        self._update_chips()
        self.refresh()

    def _update_chips(self):
        """Active people filters (removable) and what the query was understood as."""
        while self.chips.count():
            widget = self.chips.takeAt(0).widget()
            if widget is not None:
                widget.deleteLater()
        for key in self.person_filter:
            label = self.people.label(key) if self.people else "person"
            chip = QPushButton(f"{label}  ×", toolTip="Remove this person from the filter")
            chip.clicked.connect(partial(self._drop_person, key))
            self.chips.addWidget(chip)
        if self.parsed:
            parts = [f"{kind}: {text}" for kind, text in self.parsed.recognised]
            semantic = f'  ·  looking for “{self.parsed.semantic}”' if self.parsed.semantic else ""
            self.chips.addWidget(QLabel("Understood as " + ", ".join(parts) + semantic))
        self.chips.addStretch(1)
        self.chip_row.setVisible(bool(self.person_filter or self.parsed))

    def _drop_person(self, key: str):
        self.person_filter = [k for k in self.person_filter if k != key]
        self._update_chips()
        self.refresh()

    def refresh(self, more: bool = False):
        """Re-run the current mode with the current filters; `more` extends a ranked list by one page."""
        if self.gen is None:
            return
        self.limit = self.limit + PAGE if more else PAGE
        self.query_token += 1
        token, mode, filters, limit, gen, encoder = self.query_token, self.mode, self.filters(), self.limit, self.gen, self.encoder
        keys = list(dict.fromkeys(self.person_filter + (self.parsed.people if self.parsed else [])))
        phrases = list(self.parsed.phrases) if self.parsed else []
        people, dups, collapse = self.people, self.dups, not self.copies.isChecked()

        def query():
            restrict = None
            if keys:
                restrict = set(people.assets_with_all(keys)) if people else set()
            if phrases:
                found = self._text_matches(gen, phrases)
                restrict = found if restrict is None else restrict & found
            f = filters if restrict is None else dataclasses.replace(filters, assets=frozenset(restrict))
            if mode[0] == "browse":
                table = gen.catalog.browse(f)
            else:
                vector = encoder(mode[1]) if mode[0] == "search" else gen.catalog.asset(mode[1], vector=True)["vector"]
                table = pa.Table.from_pylist(gen.catalog.search(vector, limit, f))
            return (dups.collapse(table) if collapse else table), table.num_rows
        self.statusBar().showMessage("Searching…" if mode[0] != "browse" else "Loading…")
        run_async(self.db, query, lambda result, error: self._show(token, result, error, more))

    def _text_matches(self, gen, phrases) -> set[str]:      # db worker: phrases in the recognised text or the path
        if self.paths is None or self.paths[0] is not gen:
            t = gen.catalog.asset_columns(["asset_id", "rel_path"])
            self.paths = (gen, dict(zip(t["asset_id"].to_pylist(), t["rel_path"].to_pylist())))
        needles, texts = [p.casefold() for p in phrases], self.texts
        return {a for a, path in self.paths[1].items()
                if all(n in f"{texts.get(a, '')}\n{path}".casefold() for n in needles)}

    def more(self):
        """More clicked on a ranked list that filled its page: fetch one more page."""
        if self.mode[0] != "browse" and self.table is not None and self.raw_rows >= self.limit \
                and not self.loading_more:
            self.loading_more = True
            self.refresh(more=True)

    def _show(self, token: int, result, error, more: bool):
        self.loading_more = False
        if token != self.query_token:
            return                                      # superseded by a newer query
        self.shown_token = token
        if error is not None:
            self.statusBar().showMessage(f"Query failed: {type(error).__name__}: {error}")
            return
        table, self.raw_rows = result
        self.more_button.setVisible(self.mode[0] != "browse" and self.raw_rows >= self.limit)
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
            more_ = "+" if self.raw_rows >= self.limit else ""
            message, status = "Nothing found.", f"{title}: {n:,}{more_} shown, best first"
        badges = {}
        if not self.copies.isChecked() and self.dups.members and n:
            for i, asset_id in enumerate(table["asset_id"].to_pylist()):
                if len(self.dups.members.get(asset_id, ())) > 1:
                    badges[i] = f"+{len(self.dups.members[asset_id]) - 1}"
        tips = partial(self._tip, table)
        self.grid.set_items(keys, _aspects(table) if n else np.empty(0, np.float32), groups, tips,
                            keep_scroll=more, message=message, badges=badges)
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
        self._view(self.gen.catalog.asset(brief["asset_id"]) or brief,
                   self.grid.loader.pixmap(brief["thumb"]) if self.grid.loader else None)

    def _view(self, row: dict, thumb: QPixmap | None):
        try:
            path = self.gen.resolve(row["root_id"], row["rel_path"])
        except client.ClientError:
            path = None
        self.viewer.show_asset(row, path, thumb, self._details(row))
        self.stack.setCurrentWidget(self.viewer)
        self.pages.button(0).setChecked(True)
        self.viewer.view.setFocus()

    def _details(self, row: dict) -> str:
        """People, place, recognised text and copies of the photo, for the viewer's side panel (with links)."""
        def esc(value) -> str:
            return str(value).replace("&", "&amp;").replace("<", "&lt;")
        asset_id, sections, editable = row["asset_id"], [], self.edits_dir is not None
        if self.people is not None and (found := self.people.in_photo(asset_id)):
            shown = {g.key for g in self.groups}
            lines = []
            for face_id, face in found:
                if face.person:
                    line = f'<a href="person:p:{face.person}">{esc(self.people.names.get(face.person, "?"))}</a>'
                    line += "" if face.confirmed else " <i>(suggested)</i>"
                    line += f' · <a href="remove:{face_id}">not them</a>' if editable else ""
                elif f"c:{face.cluster}" in shown:
                    line = f'<a href="person:c:{face.cluster}">Unnamed person</a>'
                    line += f' · <a href="name:{face_id}">name…</a>' if editable else ""
                else:
                    line = "Face" + (f' · <a href="name:{face_id}">name…</a>' if editable else "")
                lines.append(line)
            sections.append(("People, left to right", "<br>".join(lines)))
        if row.get("place_cc"):
            sections.append(("Place", esc(place_label((row["place_cc"], row.get("place_region") or "",
                                                       row.get("place_city") or "")))))
        if text := self.texts.get(asset_id):
            sections.append(("Text in the photo", esc(text).replace("\n", "<br>")))
        copies = [self.gen.catalog.asset(a) for a in self.dups.copies(asset_id)] if self.gen else []
        if copies := [c for c in copies if c]:
            sections.append((f"Same photo, {len(copies)} other file{'s' if len(copies) > 1 else ''}", "<br>".join(
                f'<a href="asset:{c["asset_id"]}">{esc(c["root_id"])}/{esc(c["rel_path"])}</a>' for c in copies)))
        return "".join(f"<p><b>{label}</b><br>{value}</p>" for label, value in sections)

    def _link(self, href: str):
        kind, _, value = href.partition(":")
        if kind == "person":
            self.show_people([value])
        elif kind == "asset" and (row := self.gen.catalog.asset(value)):
            self._view(row, None)
        elif kind == "remove":
            self.edit([{"op": "remove", "faces": [value]}])
        elif kind == "name" and (name := ask_name(self, self.people.names.values(), "Who is this?")):
            self.edit([{"op": "name", "name": name, "faces": [value], "clusters": []}])

    def name_groups(self, keys: list[str]):
        """One name for the groups: unnamed ones are named, named people renamed (a name in use merges them)."""
        groups = [g for g in self.groups if g.key in keys]
        if not groups or self.edits_dir is None:
            return
        named, unnamed = [g for g in groups if g.name], [g for g in groups if not g.name]
        photos = sum(g.photos for g in groups)
        if len(groups) == 1 and named:
            title, text = f"Rename {named[0].name} (a name already in use merges the two):", named[0].name
        else:
            title, text = (f"Who is this? ({photos:,} photos" + (f" in {len(groups)} groups)" if len(groups) > 1
                                                                  else ")"), "")
        name = ask_name(self, self.people.names.values(), title, text)
        if not name or (len(groups) == 1 and name == groups[0].name):
            return
        ops = [{"op": "rename", "person": g.key[2:], "name": name} for g in named]
        if unnamed:
            ops.append({"op": "name", "name": name, "faces": [f for g in unnamed for f in g.faces],
                        "clusters": [g.key[2:] for g in unnamed]})
        self.edit(ops)

    def edit(self, ops: list[dict]):
        """Record a people edit for the indexer and preview it here."""
        try:
            facelib.write_edit(self.edits_dir, ops)
        except OSError as e:
            QMessageBox.warning(self, "Lupa", f"Could not save the change in {self.edits_dir}: {e}")
            return
        old, info = self.people, self.info

        def apply():                                      # a copy: a query may be reading the old one meanwhile
            people = copy.deepcopy(old)
            people.apply(ops)
            return _indexed(people, info) + (None,)
        run_async(self.db, apply, self._edited)

    def _edited(self, result, error):
        self._people_ready(result, error)
        if error is None:
            if self.person_filter:
                self.refresh()
            self.statusBar().showMessage("Saved. Shown here now; everyone else sees it after the indexer's next run.")

    def show_people_page(self):
        self.stack.setCurrentWidget(self.people_page)
        self.pages.button(1).setChecked(True)

    def close_viewer(self):
        self.stack.setCurrentWidget(self.grid)
        self.pages.button(0).setChecked(True)
        self.grid.setFocus()

    def closeEvent(self, event):
        self.settings.setValue("geometry", self.saveGeometry())
        if self.gen is not None:
            self.gen.close()
        super().closeEvent(event)


def _load_people(gen: client.Generation, edits_dir: Path | None):
    """People (with this computer's pending edits previewed) and recognised text of a generation."""
    people = facelib.People.from_tables(gen.catalog.face_state(), gen.catalog.people_table())
    for _, ops in facelib.pending_edits(edits_dir):
        people.apply(ops)
    t = gen.catalog.asset_columns(["asset_id", "width", "height", "taken_at"])
    info = dict(zip(t["asset_id"].to_pylist(), zip(*(t[c].to_pylist() for c in ("width", "height", "taken_at")))))
    return _indexed(people, info) + (gen.catalog.texts(),)


def _indexed(people: facelib.People, info: dict) -> tuple:
    """(people, groups, info), with the per-photo index built: the slow parts (seconds at ~1M faces), off the UI."""
    people.in_photo("")
    return people, people.groups(info=info), info


def _text_encoder(gen: client.Generation):
    encode = embedding.load_text_encoder(gen.models)
    return lambda text: encode([text])[0]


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


def run(publish_dir: Path | None, cache_dir: Path | None, roots: dict | None, settings_path: Path,
        edits_dir: Path | None = None) -> int:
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
    window = MainWindow(lambda: client.open_catalog(publish_dir, cache_dir, roots), settings, theme,
                        edits_dir=edits_dir)
    window.show()
    return app.exec()
