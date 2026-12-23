import qtawesome as qta
from PySide6 import QtWidgets as W
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPainter, QPixmap

from .core import DATA

STYLE = """
QWidget {font: 10.5pt "Segoe UI";color:#17233c;background:white}
QWidget#nav, #nav QLabel, #nav QPushButton {background:#0b1733;color:white;border:0}
#nav QPushButton {text-align:left;padding:13px 10px}
#nav QPushButton:hover {background:#21365b}
#nav QPushButton:checked {background:#315ab0}
QLabel#brand {font-size:20pt;font-weight:bold;padding:10px 0}
QLabel#title {font-size:21pt;font-weight:bold}
QLabel#head {font-size:14pt;font-weight:600;padding:6px 0}
QLabel#hint {color:#51627b}
QLabel#note {background:#eef4ff;color:#244a92;border-radius:6px;padding:10px}
QPushButton, QComboBox,QSpinBox,QDoubleSpinBox,QLineEdit {border:1px solid #cad3e2;border-radius:6px;padding:7px;min-height:20px}
QPushButton:hover,QPushButton:checked {background:#eaf2ff;border-color:#487aff;color:#164dcc}
QPushButton#primary {background:#1655e8;color:white;border:none;font-weight:600;padding:12px}
QPushButton#primary:hover {background:#1044bf}
QPushButton:disabled,QPushButton#primary:disabled {background:#edf1f7;color:#7889a4}
QFrame#panel {border-left:1px solid #dae1ec}
QGraphicsView,QListWidget,QTableWidget {border:1px solid #dce3ee;border-radius:7px;gridline-color:#e4e9f2}
QListWidget::item:selected {background:#dbeaff;color:#164dcc}
QHeaderView::section {background:#f2f6fb;padding:6px;border:none;font-weight:600}
QProgressBar {background:#edf1fa;border:0;border-radius:4px;max-height:8px}
QProgressBar::chunk {background:#1655e8;border-radius:4px}
QToolTip {color:white;background:#162342}
"""


def label(text, kind="hint"):
    w = W.QLabel(text)
    w.setObjectName(kind)
    w.setWordWrap(True)
    w.setTextFormat(Qt.TextFormat.PlainText)
    return w


def button(text, slot, icon="", primary=False, white=False):
    b = W.QPushButton(text)
    if icon:
        b.setIcon(
            qta.icon("fa5s." + icon, color="white" if white or primary else "#344669")
        )
    if primary:
        b.setObjectName("primary")
    b.clicked.connect(slot)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


def row(*items):
    layout = W.QHBoxLayout()
    for item in items:
        if item is None:
            layout.addStretch()
        else:
            layout.addWidget(item)
    return layout


def spin(low, high, value):
    field = W.QSpinBox()
    field.setRange(low, high)
    field.setValue(value)
    field.setKeyboardTracking(False)
    return field


def pix(img):
    h, w = img.shape[:2]
    return QPixmap.fromImage(
        QImage(img.data, w, h, img.strides[0], QImage.Format.Format_BGR888).copy()
    )


class Canvas(W.QGraphicsView):
    picked = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setScene(W.QGraphicsScene(self))
        from PySide6.QtGui import QColor

        self.setBackgroundBrush(QColor("#f3f6fa"))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(self.ViewportAnchor.AnchorUnderMouse)
        self.setMinimumSize(320, 210)
        self.setDragMode(self.DragMode.ScrollHandDrag)
        self.empty("Open an image to begin")

    def empty(self, message):
        self.scene().clear()
        text = self.scene().addText(message)
        text.setDefaultTextColor("#63738c")
        self.setSceneRect(text.boundingRect())
        self.resetTransform()
        self.has_image = False

    def display(self, img, fit=True):
        self.scene().clear()
        item = self.scene().addPixmap(pix(img))
        self.setSceneRect(item.boundingRect())
        self.has_image = True
        if fit:
            self.fit()

    def fit(self):
        if self.has_image:
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()

    def zoom(self, k):
        if self.has_image and 0.005 < self.transform().m11() * k < 40:
            self.scale(k, k)

    def wheelEvent(self, event):
        self.zoom(1.2 if event.angleDelta().y() > 0 else 1 / 1.2)

    def mousePressEvent(self, event):
        self.start = event.position()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        p = self.mapToScene(event.position().toPoint())
        if (
            self.has_image
            and event.button() == Qt.MouseButton.LeftButton
            and (event.position() - self.start).manhattanLength() < 4
            and self.sceneRect().contains(p)
        ):
            self.picked.emit(p.x(), p.y())


class Page(W.QWidget):
    def __init__(self, guide):
        super().__init__()
        self.profile = None
        self.view = Canvas()
        self.message = label(guide)
        body = W.QVBoxLayout(self)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(16)
        body.addWidget(self.message)
        columns = W.QHBoxLayout()
        body.addLayout(columns, 1)
        self.left = W.QVBoxLayout()
        self.left.setSpacing(12)
        columns.addLayout(self.left, 1)
        self.caption = label("Preview")
        self.left.addLayout(
            row(
                self.caption,
                None,
                button("", lambda: self.view.zoom(0.8), "search-minus"),
                button("", lambda: self.view.zoom(1.25), "search-plus"),
                button("Fit", self.view.fit, "expand"),
            )
        )
        self.left.addWidget(self.view, 1)
        panel = W.QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(310)
        self.side = W.QVBoxLayout(panel)
        self.side.setContentsMargins(18, 0, 0, 0)
        self.side.setSpacing(13)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        scroll.setWidget(panel)
        scroll.setFixedWidth(330)
        columns.addSpacing(12)
        columns.addWidget(scroll)

    def image_path(self):
        return W.QFileDialog.getOpenFileName(
            self,
            "Select image",
            str(DATA / "images"),
            "Images (*.jpg *.png *.jpeg *.bmp *.tif)",
        )[0]

    def error(self, err):
        W.QMessageBox.warning(self, "Calibra", str(err))
