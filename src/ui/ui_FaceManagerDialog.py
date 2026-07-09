# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'FaceManagerDialog.ui'
##
## Created by: Qt User Interface Compiler version 6.11.1
##
## WARNING! All changes made in this file will be lost when recompiling UI file!
################################################################################

from PySide6.QtCore import (QCoreApplication, QDate, QDateTime, QLocale,
    QMetaObject, QObject, QPoint, QRect,
    QSize, QTime, QUrl, Qt)
from PySide6.QtGui import (QBrush, QColor, QConicalGradient, QCursor,
    QFont, QFontDatabase, QGradient, QIcon,
    QImage, QKeySequence, QLinearGradient, QPainter,
    QPalette, QPixmap, QRadialGradient, QTransform)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDialog,
    QHBoxLayout, QLabel, QListView, QListWidget,
    QListWidgetItem, QSizePolicy, QSlider, QSpacerItem,
    QVBoxLayout, QWidget)

class Ui_FaceManagerDialog(object):
    def setupUi(self, FaceManagerDialog):
        if not FaceManagerDialog.objectName():
            FaceManagerDialog.setObjectName(u"FaceManagerDialog")
        FaceManagerDialog.resize(502, 490)
        self.verticalLayout_2 = QVBoxLayout(FaceManagerDialog)
        self.verticalLayout_2.setObjectName(u"verticalLayout_2")
        self.widget = QWidget(FaceManagerDialog)
        self.widget.setObjectName(u"widget")
        self.verticalLayout = QVBoxLayout(self.widget)
        self.verticalLayout.setObjectName(u"verticalLayout")
        self.verticalLayout.setContentsMargins(0, 0, 0, 0)
        self.filter_row = QHBoxLayout()
        self.filter_row.setObjectName(u"filter_row")
        self.filter_row.setContentsMargins(-1, 0, -1, -1)
        self.label = QLabel(self.widget)
        self.label.setObjectName(u"label")

        self.filter_row.addWidget(self.label)

        self.filter_combo = QComboBox(self.widget)
        self.filter_combo.setObjectName(u"filter_combo")
        self.filter_combo.setMinimumSize(QSize(0, 0))

        self.filter_row.addWidget(self.filter_combo)

        self.horizontalSpacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.filter_row.addItem(self.horizontalSpacer)

        self.grouping_label = QLabel(self.widget)
        self.grouping_label.setObjectName(u"grouping_label")

        self.filter_row.addWidget(self.grouping_label)

        self.grouping_slider = QSlider(self.widget)
        self.grouping_slider.setObjectName(u"grouping_slider")
        self.grouping_slider.setMinimum(0)
        self.grouping_slider.setMaximum(99)
        self.grouping_slider.setValue(50)
        self.grouping_slider.setOrientation(Qt.Orientation.Horizontal)
        self.grouping_slider.setInvertedAppearance(False)
        self.grouping_slider.setInvertedControls(False)

        self.filter_row.addWidget(self.grouping_slider)

        self.count_label = QLabel(self.widget)
        self.count_label.setObjectName(u"count_label")

        self.filter_row.addWidget(self.count_label)


        self.verticalLayout.addLayout(self.filter_row)

        self.face_list = QListWidget(self.widget)
        self.face_list.setObjectName(u"face_list")
        self.face_list.setMinimumSize(QSize(0, 440))
        self.face_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.face_list.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        self.face_list.setDefaultDropAction(Qt.DropAction.IgnoreAction)
        self.face_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.face_list.setIconSize(QSize(100, 100))
        self.face_list.setResizeMode(QListView.ResizeMode.Adjust)
        self.face_list.setSpacing(8)
        self.face_list.setViewMode(QListView.ViewMode.IconMode)
        self.face_list.setAcceptDrops(False)
        self.face_list.setDragEnabled(False)

        self.verticalLayout.addWidget(self.face_list)


        self.verticalLayout_2.addWidget(self.widget)


        self.retranslateUi(FaceManagerDialog)

        QMetaObject.connectSlotsByName(FaceManagerDialog)
    # setupUi

    def retranslateUi(self, FaceManagerDialog):
        FaceManagerDialog.setWindowTitle(QCoreApplication.translate("FaceManagerDialog", u"Dialog", None))
        self.label.setText(QCoreApplication.translate("FaceManagerDialog", u"Show:", None))
        self.grouping_label.setText(QCoreApplication.translate("FaceManagerDialog", u"Grouping strength:", None))
        self.count_label.setText("")
    # retranslateUi

