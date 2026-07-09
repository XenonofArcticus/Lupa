from math import log2

from PySide6.QtWidgets import (QDialog, QGroupBox, QSlider, QSpinBox, QToolTip, QVBoxLayout, QHBoxLayout, QFormLayout,
                                QComboBox, QPushButton, QLabel, QMessageBox, QDialogButtonBox, QWidget)
from PySide6.QtCore import QEvent, QSettings, Qt, Signal
from PySide6.QtGui import QCursor
from VectorDatabase import VectorDatabase
from threads.thumbnails import clear_thumbnail_cache

class SettingsDialog(QDialog):
    language_changed = Signal(str)
    theme_changed = Signal(str)
    database_cleared = Signal()

    def __init__(self, db: VectorDatabase, settings : QSettings, parent=None):
        super().__init__(parent)
        self.db = db
        self.settings = settings
        self.setMinimumWidth(350)
        self.setSizeGripEnabled(False)
        self.languages = [
            ("English", "en"),
            ("Español", "es"),
        ]
        current_language : str = self.settings.value("language", "en", type=str)

        self.setSizeGripEnabled(False)
        layout = QVBoxLayout(self)
        self.form = QFormLayout()
        self.application_widget : QGroupBox = QGroupBox(parent=self)
        self.application_widget.setLayout(self.form)
        self.persistence_widget : QGroupBox = QGroupBox(parent=self)
        self.persistence_widget.setLayout(QVBoxLayout())
        self.search_form : QFormLayout = QFormLayout()
        self.search_widget : QGroupBox = QGroupBox(parent=self)
        self.search_widget.setLayout(self.search_form)
        layout.addWidget(self.application_widget)
        layout.addWidget(self.persistence_widget)
        layout.addWidget(self.search_widget)

        self.language_combo = QComboBox(parent=self)
        for label, code in self.languages:
            self.language_combo.addItem(label, userData=code)
        current_index : int = next((i for i, (_, c) in enumerate(self.languages) if c == current_language), 0)
        self.language_combo.setCurrentIndex(current_index)
        self.language_combo.currentIndexChanged.connect(lambda _: self.language_changed.emit(self.language_combo.currentData()))

        self.theme_combo = QComboBox(parent=self)
        self.theme_combo.currentIndexChanged.connect(lambda _: self.theme_changed.emit(self.theme_combo.currentData()))

        self.icon_size_slider = QSlider(orientation=Qt.Orientation.Horizontal, parent=self)
        self.icon_size_slider.setMinimum(64)
        self.icon_size_slider.setMaximum(224)
        self.icon_size_slider.setValue(200)

        self.icon_size_label = QLabel(parent=self)
        self.language_label = QLabel(parent=self)
        self.theme_label = QLabel(parent=self)
        self.form.addRow(self.language_label, self.language_combo)
        self.form.addRow(self.theme_label, self.theme_combo)
        self.form.addRow(self.icon_size_label, self.icon_size_slider)
        
        self.clear_database_button = QPushButton("")
        self.clear_database_button.clicked.connect(self.clear_database)
        self.persistence_widget.layout().addWidget(self.clear_database_button)

        self.clear_cache_button = QPushButton("")
        self.clear_cache_button.clicked.connect(self.clear_cache)
        self.persistence_widget.layout().addWidget(self.clear_cache_button)

        self.result_number_label = QLabel(parent=self)
        self.result_number_spinbox = QSpinBox(minimum=1, maximum=1000, value=self.settings.value("max_results", 20, type=int), parent=self)
        self.result_number_spinbox.valueChanged.connect(lambda value: self.settings.setValue("max_results", value))

        self.words_per_name_label = QLabel(parent=self)
        self.words_per_name_spinbox = QSpinBox(minimum=1, maximum=8, value=self.settings.value("max_person_name_size", 3, type=int), parent=self)
        self.words_per_name_spinbox.valueChanged.connect(lambda value: self.settings.setValue("max_person_name_size", value))

        self.batch_size_label = QLabel(parent=self)
        stored_batch_size = int(log2(self.settings.value("batch_size", 4, type=int))) + 1
        self.batch_size_slider = QSlider(orientation=Qt.Orientation.Horizontal, minimum=1, maximum=7, value=stored_batch_size, parent=self)
        self.batch_size_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.batch_size_slider.setTickInterval(1)
        self.batch_size_slider.valueChanged.connect(lambda value: self.settings.setValue("batch_size", 2**(value-1)))
        self.batch_size_slider.sliderMoved.connect(lambda value: QToolTip.showText(QCursor.pos(), str(2**(value-1))))

        self.search_form.addRow(self.result_number_label, self.result_number_spinbox)
        self.search_form.addRow(self.words_per_name_label, self.words_per_name_spinbox)
        self.search_form.addRow(self.batch_size_label, self.batch_size_slider)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.retranslateUi()

    def accept(self):
        code = self.language_combo.currentData()
        self.settings.setValue("language", code)
        super().accept()

    def clear_database(self):
        if QMessageBox.question(self, self.tr("Confirm"), self.tr("Clear all indexed data?")) == QMessageBox.Yes:
            self.db.clear_database()
            self.database_cleared.emit()
    
    def clear_cache(self):
        if QMessageBox.question(self, self.tr("Confirm"), self.tr("Clear all cached thumbnails?")) == QMessageBox.Yes:
            clear_thumbnail_cache()
            QMessageBox.information(self, self.tr("Done"), self.tr("Thumbnail cache cleared"))

    def retranslateUi(self):
        self.setWindowTitle(self.tr("Settings"))
        self.application_widget.setTitle(self.tr("Application"))
        self.language_label.setText(self.tr("Language:"))
        self.theme_label.setText(self.tr("Theme:"))
        self.theme_combo.blockSignals(True)
        self.theme_combo.clear()
        self.theme_combo.addItem(self.tr("Light"), userData="light")
        self.theme_combo.addItem(self.tr("Dark"), userData="dark")
        self.theme_combo.addItem(self.tr("System"), userData=None)
        current_theme : str = self.settings.value("theme", None, type=str)
        self.theme_combo.setCurrentIndex(0 if current_theme == "light" else 1 if current_theme == "dark" else 2)
        self.theme_combo.blockSignals(False)
        self.icon_size_label.setText(self.tr("Icon Size:"))

        self.persistence_widget.setTitle(self.tr("File Management"))
        self.clear_database_button.setText(self.tr("Clear Database"))
        self.clear_cache_button.setText(self.tr("Clear Cache Folder"))

        self.search_widget.setTitle(self.tr("Search and Encoding"))
        self.result_number_label.setText(self.tr("Number of Results:"))
        words_per_name_tooltip = self.tr("Maximum number of words in a person's name. E.g. 'John Doe' has 2 words. Higher values are slower")
        self.words_per_name_label.setToolTip(words_per_name_tooltip)
        self.words_per_name_spinbox.setToolTip(words_per_name_tooltip)
        self.words_per_name_label.setText(self.tr("Max Words per Name:"))
        batch_size_tooltip = self.tr("Number of images to encode at once. Higher values work better on more capable hardware")
        self.batch_size_label.setToolTip(batch_size_tooltip)
        self.batch_size_slider.setToolTip(batch_size_tooltip)
        self.batch_size_label.setText(self.tr("Batch Size:"))
        

    def changeEvent(self, event):
        if event.type() == QEvent.LanguageChange:
            self.retranslateUi()
        super().changeEvent(event)