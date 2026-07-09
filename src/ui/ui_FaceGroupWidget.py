# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'FaceGroup.ui'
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
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QHBoxLayout, QListView,
    QListWidget, QListWidgetItem, QPushButton, QSizePolicy,
    QSpacerItem, QVBoxLayout, QWidget)
import resources_rc

from AppStyles import themed_icon

class Ui_FaceGroupWidget(object):
    def setupUi(self, FaceGroupWidget):
        if not FaceGroupWidget.objectName():
            FaceGroupWidget.setObjectName(u"FaceGroupWidget")
        FaceGroupWidget.resize(400, 300)
        self.verticalLayout = QVBoxLayout(FaceGroupWidget)
        self.verticalLayout.setObjectName(u"verticalLayout")
        self.horizontalLayout = QHBoxLayout()
        self.horizontalLayout.setObjectName(u"horizontalLayout")
        self.back_button = QPushButton(FaceGroupWidget)
        self.back_button.setObjectName(u"back_button")
        icon = QIcon(themed_icon(":/icons/arrow-left.svg"))
        self.back_button.setIcon(icon)

        self.horizontalLayout.addWidget(self.back_button)

        self.horizontalSpacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.horizontalLayout.addItem(self.horizontalSpacer)


        self.verticalLayout.addLayout(self.horizontalLayout)

        self.face_list = QListWidget(FaceGroupWidget)
        self.face_list.setObjectName(u"face_list")
        self.face_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.face_list.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        self.face_list.setDefaultDropAction(Qt.DropAction.IgnoreAction)
        self.face_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.face_list.setIconSize(QSize(100, 100))
        self.face_list.setResizeMode(QListView.ResizeMode.Adjust)
        self.face_list.setViewMode(QListView.ViewMode.IconMode)
        self.face_list.setAcceptDrops(False)
        self.face_list.setDragEnabled(False)

        self.verticalLayout.addWidget(self.face_list)


        self.retranslateUi(FaceGroupWidget)

        QMetaObject.connectSlotsByName(FaceGroupWidget)
    # setupUi

    def retranslateUi(self, FaceGroupWidget):
        FaceGroupWidget.setWindowTitle(QCoreApplication.translate("FaceGroupWidget", u"Form", None))
        self.back_button.setText(QCoreApplication.translate("FaceGroupWidget", u"Back", None))
    # retranslateUi

