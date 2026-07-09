from pathlib import Path

import darkdetect
from PySide6.QtGui import QIcon, QPalette, QPixmap, QPainter, QColor, QFont, Qt
from PySide6.QtCore import QByteArray, QFile, QSettings
from PySide6.QtSvg import QSvgRenderer

from string import Template
import resources_rc

DARK = {
    "bg": "#141414",
    "surface": "#1c1c1c",
    "surface_hover": "#2a2a2a",

    "border_base": "#2e2e2e",

    "accent": "#2f7df2",
    "accent_hover": "#3050c7",
    "accent_pressed": "#233a8d",

    "text_base": "#e2e2e2",
    "text_secondary": "#aaaaaa",
    "text_disabled": "#666666",
    "text_on_accent": "#ffffff",
}

LIGHT = {
    "bg": "#f6f6f6",
    "surface": "#ffffff",
    "surface_hover": "#f0f0f0",

    "border_base": "#d6d6d6",

    "accent": "#2f7df2",
    "accent_hover": "#3050c7",
    "accent_pressed": "#233a8d",

    "text_base": "#202020",
    "text_secondary": "#666666",
    "text_disabled": "#999999",
    "text_on_accent": "#000000",
}

def get_theme(settings : QSettings):
    theme_value = settings.value("theme", None, type=str)
    if not theme_value:
        if darkdetect.isDark():
            return DARK
        else:
            return LIGHT
    elif theme_value == "dark":
        return DARK
    else:
        return LIGHT

def get_stylesheet(theme):
    file = QFile(":/style.qss")
    file.open(QFile.ReadOnly)

    stylesheet = bytes(file.readAll()).decode("utf-8")
    file.close()

    return Template(stylesheet).substitute(theme)

def apply_palette(app, theme):
    p = QPalette()

    p.setColor(QPalette.Window, QColor(theme["bg"]))
    p.setColor(QPalette.Base, QColor(theme["surface"]))
    p.setColor(QPalette.AlternateBase, QColor(theme["surface_hover"]))

    p.setColor(QPalette.Text, QColor(theme["text_base"]))
    p.setColor(QPalette.WindowText, QColor(theme["text_base"]))
    p.setColor(QPalette.ButtonText, QColor(theme["text_base"]))

    p.setColor(QPalette.Button, QColor(theme["surface"]))
    p.setColor(QPalette.PlaceholderText, QColor(theme["text_secondary"]))

    p.setColor(QPalette.Highlight, QColor(theme["accent"]))
    p.setColor(QPalette.HighlightedText, QColor(theme["text_on_accent"]))
    p.setColor(QPalette.Link, QColor(theme["accent"]))
    p.setColor(QPalette.LinkVisited, QColor(theme["accent_hover"]))
    p.setColor(QPalette.Disabled, QPalette.Highlight, QColor(theme["accent_pressed"]))
    p.setColor(QPalette.Accent, QColor(theme["accent"]))

    app.setPalette(p)

def make_splash_pixmap(theme) -> QPixmap:
    pm = QPixmap(380, 240)
    pm.fill(Qt.transparent)

    painter = QPainter(pm)
    painter.setRenderHint(QPainter.Antialiasing)

    painter.setBrush(QColor(theme["bg"]))
    painter.setPen(Qt.NoPen)
    painter.drawRoundedRect(pm.rect(), 64, 64)

    font = QFont("Segoe UI", 56, QFont.Bold)
    painter.setFont(font)
    painter.setPen(QColor(theme["text_base"]))
    painter.drawText(pm.rect().adjusted(0, 60, 0, 0),
                     Qt.AlignHCenter | Qt.AlignTop,
                     "Lupa")

    # font.setPointSize(18)
    # font.setBold(False)
    # painter.setFont(font)
    # painter.setPen(QColor(theme["text_disabled"]))
    # painter.drawText(pm.rect().adjusted(0, 150, 0, 0),
    #                  Qt.AlignHCenter | Qt.AlignTop,
    #                  "Loading...")

    painter.end()
    return pm

# themed_icon.py
from PySide6.QtGui import QIcon, QIconEngine, QPixmap, QPainter, QPalette, QColor
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtWidgets import QApplication


class ThemedSvgIcon(QIconEngine):
    def __init__(
        self,
        path: str,
        role: QPalette.ColorRole = QPalette.ColorRole.WindowText,
    ):
        super().__init__()
        self._path = path
        self._role = role

    def _color(self, mode: QIcon.Mode) -> QColor:
        palette = QApplication.palette()
        match mode:
            case QIcon.Mode.Disabled:
                return palette.color(QPalette.ColorGroup.Disabled, self._role)
            case QIcon.Mode.Selected:
                return palette.color(QPalette.ColorRole.HighlightedText)
            case _:
                return palette.color(self._role)

    def _render(self, size: QSize, color: QColor) -> QPixmap:
        pm = QPixmap(size)
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        QSvgRenderer(self._path).render(painter, QRectF(pm.rect()))
        # Replace all RGB with `color`, keep alpha from the SVG shape
        painter.setCompositionMode(
            QPainter.CompositionMode.CompositionMode_SourceIn
        )
        painter.fillRect(pm.rect(), color)
        painter.end()
        return pm

    def paint(self, painter: QPainter, rect, mode, state):
        pm = self._render(QSize(rect.width(), rect.height()), self._color(mode))
        painter.drawPixmap(rect.topLeft(), pm)

    def pixmap(self, size: QSize, mode, state) -> QPixmap:
        return self._render(size, self._color(mode))

    def clone(self) -> "ThemedSvgIcon":
        return ThemedSvgIcon(self._path, self._role)


def themed_icon(
    path: str,
    role: QPalette.ColorRole = QPalette.ColorRole.WindowText,
) -> QIcon:
    return QIcon(ThemedSvgIcon(path, role))