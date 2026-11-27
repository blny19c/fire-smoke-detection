#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
专业高级技能实践 —— 目标检测可视化平台
=====================================
界面版式：顶部标题栏 + 左侧功能分组 + 右侧预览画布 + 底部状态栏

四个功能模块（对应实践指导书的四个环节）：
  1 视频处理   选择视频 / 按间隔抽帧 / 预览当前帧
  2 数据集处理 labelme 标注 -> VOC 数据集，并展示带框预览
  3 模型训练   后台启动 train.py / 用已有权重做批量或单张测试
  4 可视化输出 评估图表轮播 / 视频实时检测
"""

import warnings
warnings.filterwarnings('ignore')

import contextlib
import json
import os
import re
import subprocess
import sys
import time

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (QApplication, QFileDialog, QFrame, QHBoxLayout,
                             QLabel, QMainWindow, QMessageBox, QProgressBar,
                             QPushButton, QSizePolicy, QSpinBox, QVBoxLayout, QWidget)

# ---------------------------------------------------------------------------
# 路径：全部以本文件所在目录（practice_deeplearning）为基准
# ---------------------------------------------------------------------------
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
YOLO_DIR    = os.path.join(BASE_DIR, 'yolov7-practice')
PICS_DIR    = os.path.join(BASE_DIR, 'original_pics')
VOC_DIR     = os.path.join(BASE_DIR, 'VOCdevkit', 'VOC2007')
DEFAULT_VIDEO = os.path.join(BASE_DIR, 'vedio_org.mp4')
IMG_OUT     = os.path.join(YOLO_DIR, 'img_out')
MAP_RESULT  = os.path.join(YOLO_DIR, 'map_out', 'results')
PREVIEW_DIR = os.path.join(BASE_DIR, '.preview_cache')
BG_SRC      = os.path.join(BASE_DIR, 'zsc_bg.png')                       # 学校背景原图
BG_BLUR     = 7.0      # 虚化半径（数值越大越糊）
BG_WHITEN   = 0.18     # 叠白比例：0=原色，1=纯白。原图是浅蓝渐变，压一点白就够
BG_CACHE    = os.path.join(PREVIEW_DIR, 'bg_gradient_%g_%g.jpg' % (BG_BLUR, BG_WHITEN))
LOGO_CACHE  = os.path.join(PREVIEW_DIR, 'school_logo.png')

# 当前数据集的类别表：与 train.py / voc_annotation.py / yolo.py 里的 classes_path 保持一致。
# 顺序即类别 id，改数据集时只改这一处和那三个脚本即可。
CLASSES_FILE = os.path.join(YOLO_DIR, 'model_data', 'voc_fire_smoke_classes.txt')

STYLE = """
{ROOT_BG}
QFrame#card           { background: rgba(255, 255, 255, 0.86); border: 1px solid rgba(255, 255, 255, 0.95);
                        border-radius: 12px; }
QLabel#title          { font-size: 22px; font-weight: 700; color: #1f2937; }
QLabel#subtitle       { font-size: 12px; color: #8a94a6; }
QLabel#groupTitle     { font-size: 12px; font-weight: 700; color: #2f6fed; letter-spacing: 1px; }
QLabel#hint           { font-size: 12px; color: #8a94a6; }
QLabel#status         { font-size: 13px; color: #374151; }
QLabel#canvas         { background: #f7f9fc; border: 1px dashed #d5dced; border-radius: 10px;
                        color: #98a2b3; font-size: 14px; }
QPushButton#primary   { background: #2f6fed; color: #ffffff; border: none; border-radius: 8px;
                        padding: 10px 16px; font-size: 14px; font-weight: 600; }
QPushButton#primary:hover    { background: #4a82f2; }
QPushButton#primary:pressed  { background: #2559c4; }
QPushButton#primary:disabled { background: #b9cbf5; }
QPushButton#action    { background: #ffffff; color: #1f2937; border: 1px solid #dfe4ec;
                        border-radius: 8px; padding: 9px 12px; font-size: 13.5px; text-align: left; }
QPushButton#action:hover     { background: #eef4ff; border-color: #a9c4ff; }
QPushButton#action:pressed   { background: #e0ebff; }
QPushButton#action:disabled  { color: #b3bccb; background: #f7f9fc; border-color: #e8ecf3; }
QPushButton#danger    { background: #fff1f0; color: #c53030; border: 1px solid #f5c2c0;
                        border-radius: 8px; padding: 9px 12px; font-size: 13.5px; }
QPushButton#danger:hover     { background: #ffe3e0; }
QPushButton#danger:disabled  { color: #c9bfbf; background: #faf7f7; border-color: #eee6e6; }
QProgressBar          { background: #e7ecf5; border: none; border-radius: 4px; height: 8px;
                        text-align: center; font-size: 10px; color: #5b6478; }
QProgressBar::chunk   { background: #2f6fed; border-radius: 4px; }
QSpinBox              { border: 1px solid #dfe4ec; border-radius: 6px; padding: 3px 6px;
                        background: #ffffff; font-size: 13px; }
"""


def read_classes():
    """读取当前数据集的类别表（顺序即类别 id，必须与训练用的 classes_path 一致）。

    优先用 CLASSES_FILE；文件缺失时直接从 original_pics 的 json 里推断，
    这样换了数据集也不至于静默把所有框都当成第一类。
    """
    if os.path.isfile(CLASSES_FILE):
        with open(CLASSES_FILE, 'r', encoding='utf-8') as f:
            names = [n.strip() for n in f if n.strip()]
        if names:
            return names
    if os.path.isdir(PICS_DIR):
        found = []
        for fn in sorted(os.listdir(PICS_DIR)):
            if not fn.lower().endswith('.json'):
                continue
            try:
                with open(os.path.join(PICS_DIR, fn), 'r', encoding='utf-8') as fh:
                    for s in json.load(fh).get('shapes', []):
                        lab = s.get('label', '')
                        if lab and lab not in found:
                            found.append(lab)
            except Exception:
                continue
        if found:
            print('[提醒] 未找到 %s，已从标注推断类别：%s' % (os.path.basename(CLASSES_FILE), found))
            return found
    return ['basketball']


@contextlib.contextmanager
def in_dir(path):
    """临时切换工作目录：yolo.py 内部使用 'model_data/...'、'logs/...' 相对路径。"""
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _find_logo_bbox(im):
    """在图片底部 30% 区域里找出校徽/校名所在的矩形。

    校徽是深色元素，扫描亮度明显偏暗的像素即可定位；找不到就返回 None，
    此时整图直接虚化（不会裁掉任何内容）。
    """
    a = np.asarray(im).astype(int)
    h, w, _ = a.shape
    top = int(h * 0.70)
    band = a[top:, :, :]
    dark = band.sum(axis=2) < 3 * 200
    ys, xs = np.nonzero(dark)
    if len(xs) < 200:          # 零星噪点不算
        return None
    return int(xs.min()), int(ys.min()) + top, int(xs.max()), int(ys.max()) + top


def prepare_background(blur_radius=BG_BLUR, whiten=BG_WHITEN, force=False):
    """生成界面底图与校徽图，返回 (底图路径, 校徽路径或 None)。

    设计取舍：直接把整张图（含右下角校徽）虚化，校徽会被糊成一块像污渍的色斑。
    所以拆成两步——底图只留浅蓝渐变并虚化，校徽单独裁出来、清晰地放进顶栏。
    底图做法：缩到 1/4 再模糊（大半径在小图上更均匀、也快十几倍），
    放回原尺寸后按 whiten 与白色混合，最后补一次小半径模糊消掉放大块感。
    """
    if not os.path.isfile(BG_SRC):
        return None, None
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    fresh = (os.path.isfile(BG_CACHE) and os.path.isfile(LOGO_CACHE)
             and os.path.getmtime(BG_CACHE) >= os.path.getmtime(BG_SRC))
    if fresh and not force:
        return BG_CACHE, LOGO_CACHE
    try:
        from PIL import Image, ImageFilter
        im = Image.open(BG_SRC).convert('RGB')
        w, h = im.size

        logo_path = None
        bbox = _find_logo_bbox(im)
        if bbox:
            pad = 10
            box = (max(0, bbox[0] - pad), max(0, bbox[1] - pad),
                   min(w, bbox[2] + pad), min(h, bbox[3] + pad))
            im.crop(box).save(LOGO_CACHE)
            logo_path = LOGO_CACHE
            # 底图裁掉带校徽的那一条，避免虚化后留下色斑
            im = im.crop((0, 0, w, max(1, box[1] - pad)))

        small = im.resize((max(1, im.width // 4), max(1, im.height // 4)), Image.LANCZOS)
        small = small.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        soft = small.resize(im.size, Image.LANCZOS)
        if whiten > 0:
            soft = Image.blend(soft, Image.new('RGB', soft.size, (255, 255, 255)), whiten)
        soft = soft.filter(ImageFilter.GaussianBlur(radius=1.0))
        soft.save(BG_CACHE, quality=92)
        return BG_CACHE, logo_path
    except Exception as e:
        print('[背景虚化失败]', e)
        return None, None


class PreviewLabel(QLabel):
    """预览画布：保持长宽比自动缩放，窗口变大变小都跟得上。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("canvas")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(520, 380)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setText("尚未载入画面\n\n点击右上角「选择视频文件」载入视频，或直接使用左侧已有功能")
        self._pix = None

    def set_image(self, pixmap):
        if isinstance(pixmap, str):
            pixmap = QtGui.QPixmap(pixmap)
        if pixmap is None or pixmap.isNull():
            return False
        self._pix = pixmap
        self._rescale()
        return True

    def clear_image(self, text=""):
        self._pix = None
        self.setPixmap(QtGui.QPixmap())
        self.setText(text or "尚未载入画面")

    def _rescale(self):
        if self._pix is None:
            return
        area = self.size() - QtCore.QSize(12, 12)
        super().setPixmap(self._pix.scaled(area, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        # ---- 运行期状态 ----
        self.video_path = None
        self.yolo = None
        self.cap = None
        self.timer = None
        self.playing = False
        self.chart_idx = 0
        self._fps = 0.0
        self._t_last = 0.0
        self._labelme_proc = None      # labelme 子进程
        self._labelme_timer = None     # 轮询 labelme 是否退出的定时器

        self.setWindowTitle("深度学习目标检测实践平台")
        self.resize(1200, 800)
        self.setMinimumSize(1000, 680)

        # 先生成虚化底图与校徽（有缓存则直接复用），再搭界面
        self.bg_path, self.logo_path = prepare_background()
        self._build_ui()
        self._apply_style()
        self._sync_buttons()
        self._status("就绪：先选择视频，或直接使用已有的数据集与模型", None)

    def _apply_style(self):
        """把虚化底图写进 QSS：border-image 会自动铺满整个窗口（等比拉伸无所谓，
        反正是糊的，看不出来），卡片保持半透明白，既透出背景又不影响阅读。"""
        if self.bg_path:
            root_rule = 'QWidget#root { border-image: url("%s"); }' % self.bg_path.replace('\\', '/')
        else:
            root_rule = 'QWidget#root { background: #f2f5fa; }'      # 原图缺失时退回纯色
        self.setStyleSheet(STYLE.replace('{ROOT_BG}', root_rule))

    # =====================================================================
    #  界面搭建
    # =====================================================================
    def _build_ui(self):
        root_widget = QWidget()
        root_widget.setObjectName("root")
        self.setCentralWidget(root_widget)
        root = QVBoxLayout(root_widget)
        # 外边距留宽一点，让虚化底图能作为「边框」露出来
        root.setContentsMargins(22, 20, 22, 20)
        root.setSpacing(14)

        root.addWidget(self._build_header())
        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self._build_sidebar(), 0)
        body.addWidget(self._build_preview(), 1)
        root.addLayout(body, 1)
        root.addWidget(self._build_footer())

    # ---------------------------- 顶部栏 ----------------------------
    def _build_header(self):
        card = QFrame()
        card.setObjectName("card")
        lay = QHBoxLayout(card)
        lay.setContentsMargins(20, 14, 20, 14)

        left = QVBoxLayout()
        left.setSpacing(2)
        title = QLabel("深度学习目标检测实践平台")
        title.setObjectName("title")
        subtitle = QLabel("YOLOv7 · 抽帧 → 标注 → 训练 → 检测 → 可视化")
        subtitle.setObjectName("subtitle")
        left.addWidget(title)
        left.addWidget(subtitle)
        lay.addLayout(left)
        lay.addStretch(1)

        # 校徽：从 zsc_bg.png 里裁出来的清晰版，放顶栏右侧（底图里已裁掉，避免虚化成污渍）
        if getattr(self, 'logo_path', None):
            logo = QtGui.QPixmap(self.logo_path)
            if not logo.isNull():
                logo_label = QLabel()
                logo_label.setPixmap(logo.scaledToHeight(24, Qt.SmoothTransformation))
                logo_label.setToolTip("电子科技大学中山学院")
                lay.addWidget(logo_label)
                lay.addSpacing(10)

        self.video_label = QLabel("未选择视频")
        self.video_label.setObjectName("hint")
        self.video_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        lay.addWidget(self.video_label)

        self.btn_video_pick = QPushButton("选择视频文件")
        self.btn_video_pick.setObjectName("primary")
        self.btn_video_pick.setCursor(Qt.PointingHandCursor)
        self.btn_video_pick.setToolTip("选择任意 mp4/avi/mov/mkv 视频，用于抽帧和实时检测")
        self.btn_video_pick.clicked.connect(self.pick_video)
        lay.addWidget(self.btn_video_pick)
        return card

    # ---------------------------- 左侧功能栏 ----------------------------
    def _build_sidebar(self):
        card = QFrame()
        card.setObjectName("card")
        card.setFixedWidth(330)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(4)

        # 1 视频处理
        lay.addWidget(self._group_title("1  视频处理"))
        self.spin_interval = QSpinBox()
        self.spin_interval.setRange(1, 120)
        self.spin_interval.setValue(12)
        self.spin_interval.setSuffix(" 帧抽 1 张")
        self.spin_interval.setToolTip("抽帧间隔：数值越小，抽出的图片越多、标注工作量越大")
        lay.addWidget(self.spin_interval)
        self.btn_extract = self._button("按间隔抽取图片", self.run_extract,
                                        "从已选择的视频中抽取图片，输出到 original_pics")
        lay.addWidget(self.btn_extract)

        # 2 数据集处理
        lay.addSpacing(10)
        lay.addWidget(self._group_title("2  数据集处理"))
        self.btn_labelme = self._button("打开 labelme 标注", self.open_labelme,
                                        "在 original_pics 目录上启动 labelme，框选目标并保存 json")
        lay.addWidget(self.btn_labelme)
        self.btn_voc = self._button("生成 VOC 数据集", self.run_voc,
                                    "把 original_pics 里的 labelme json 转成 VOC 格式的 xml")
        lay.addWidget(self.btn_voc)

        # 3 模型训练与测试
        lay.addSpacing(10)
        lay.addWidget(self._group_title("3  模型训练与测试"))
        self.btn_train = self._button("开始训练", self.run_train,
                                      "在独立控制台运行 train.py，不阻塞本界面")
        lay.addWidget(self.btn_train)
        self.btn_test = self._button("测试 img/ 目录", self.run_test,
                                     "用已有权重批量检测 yolov7-practice/img/ 下的图片")
        lay.addWidget(self.btn_test)
        self.btn_test_one = self._button("测试单张图片", self.run_test_single,
                                         "选择自己的一张图片做检测，结果保存到 img_out")
        lay.addWidget(self.btn_test_one)

        # 4 可视化输出
        lay.addSpacing(10)
        lay.addWidget(self._group_title("4  可视化输出"))
        self.btn_chart = self._button("查看评估图表", self.show_chart,
                                      "mAP / F1 / Recall / Precision 曲线，连续点击轮流查看")
        lay.addWidget(self.btn_chart)
        self.btn_video_run = self._button("视频实时检测", self.start_video,
                                          "对已选择的视频逐帧检测并显示在预览区")
        lay.addWidget(self.btn_video_run)
        self.btn_stop = QPushButton("停止检测")
        self.btn_stop.setObjectName("danger")
        self.btn_stop.setCursor(Qt.PointingHandCursor)
        self.btn_stop.setMinimumHeight(38)
        self.btn_stop.clicked.connect(self.stop_video)
        lay.addWidget(self.btn_stop)

        lay.addStretch(1)
        tip = QLabel("提示：先「选择视频」→ 抽帧 → labelme 标注 → 生成 VOC → 训练 → 测试/可视化")
        tip.setObjectName("hint")
        tip.setWordWrap(True)
        lay.addWidget(tip)
        return card

    # ---------------------------- 右侧预览 ----------------------------
    def _build_preview(self):
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(8)

        bar = QHBoxLayout()
        self.preview_title = QLabel("预览")
        self.preview_title.setObjectName("groupTitle")
        self.preview_info = QLabel("")
        self.preview_info.setObjectName("hint")
        self.preview_info.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        bar.addWidget(self.preview_title)
        bar.addStretch(1)
        bar.addWidget(self.preview_info)
        lay.addLayout(bar)

        self.preview = PreviewLabel()
        lay.addWidget(self.preview, 1)
        return card

    # ---------------------------- 底部状态栏 ----------------------------
    def _build_footer(self):
        card = QFrame()
        card.setObjectName("card")
        lay = QHBoxLayout(card)
        lay.setContentsMargins(20, 10, 20, 10)
        lay.setSpacing(14)

        self.status_label = QLabel("就绪")
        self.status_label.setObjectName("status")
        self.status_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        lay.addWidget(self.status_label, 1)

        self.progress = QProgressBar()
        self.progress.setFixedWidth(240)
        self.progress.setTextVisible(True)
        self.progress.setVisible(False)
        lay.addWidget(self.progress)
        return card

    def _group_title(self, text):
        lab = QLabel(text)
        lab.setObjectName("groupTitle")
        return lab

    def _button(self, text, slot, tip=""):
        btn = QPushButton(text)
        btn.setObjectName("action")
        btn.setCursor(Qt.PointingHandCursor)
        btn.setMinimumHeight(38)
        btn.setToolTip(tip)
        btn.clicked.connect(slot)
        return btn

    # =====================================================================
    #  通用工具
    # =====================================================================
    def _pump(self, ms=0):
        QApplication.instance().processEvents()
        if ms:
            time.sleep(ms / 1000.0)
            QApplication.instance().processEvents()

    def _status(self, text, progress=None):
        """progress: None=隐藏；-1=不确定进度；0~100=百分比"""
        self.status_label.setText(text)
        if progress is None:
            self.progress.setVisible(False)
        elif progress < 0:
            self.progress.setRange(0, 0)
            self.progress.setVisible(True)
        else:
            self.progress.setRange(0, 100)
            self.progress.setValue(int(progress))
            self.progress.setVisible(True)
        self._pump()

    def _sync_buttons(self):
        """没有选视频时，依赖视频的两个按钮置灰。"""
        has_video = bool(self.video_path)
        self.btn_extract.setEnabled(has_video)
        self.btn_video_run.setEnabled(has_video)
        self.btn_stop.setEnabled(self.playing)

    def _show_path(self, path, caption=""):
        if not self.preview.set_image(QtGui.QPixmap(path)):
            self._status("图片读取失败：%s" % path, None)
            return False
        self.preview_info.setText(caption)
        self._pump()
        return True

    def _show_pil(self, pil_image, caption=""):
        rgb = pil_image.convert('RGB')
        w, h = rgb.size
        qimg = QtGui.QImage(rgb.tobytes(), w, h, 3 * w, QtGui.QImage.Format_RGB888)
        self.preview.set_image(QtGui.QPixmap.fromImage(qimg))
        self.preview_info.setText(caption)

    # =====================================================================
    #  0. 选择视频
    # =====================================================================
    def pick_video(self):
        start = BASE_DIR if os.path.isdir(BASE_DIR) else ''
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", start,
            "视频文件 (*.mp4 *.avi *.mov *.mkv *.flv);;所有文件 (*.*)")
        if not path:
            return
        self._apply_video(path)

    def _apply_video(self, path):
        """应用一个视频：读取信息、显示首帧、启用相关按钮。"""
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            QMessageBox.warning(self, "打不开视频", "无法读取该文件：\n%s" % path)
            return False
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, frame = cap.read()
        cap.release()

        self.video_path = path
        self.video_label.setText("当前视频：%s" % os.path.basename(path))
        self._sync_buttons()
        if ok:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hh, ww = rgb.shape[:2]
            qimg = QtGui.QImage(rgb.tobytes(), ww, hh, 3 * ww, QtGui.QImage.Format_RGB888)
            self.preview.set_image(QtGui.QPixmap.fromImage(qimg))
        self.preview_info.setText("%d×%d · %.1f fps · %d 帧 · %.1f 秒"
                                  % (w, h, fps, total, total / fps if fps else 0))
        self._status("已载入视频：%s" % os.path.basename(path), None)
        return True

    # =====================================================================
    #  1. 视频处理：抽帧
    # =====================================================================
    def run_extract(self):
        if not self.video_path:
            QMessageBox.information(self, "请先选择视频", "请点击右上角「选择视频文件」。")
            return
        interval = self.spin_interval.value()
        # 文件名里不能留空格：voc_annotation.py 与训练数据加载器都按空格切分
        # 「图片名 + 标注框」，带空格的 id 会被截断（Video Project 3_0020 -> Video）导致训练报错。
        stem = os.path.splitext(os.path.basename(self.video_path))[0]
        stem = re.sub(r'[^0-9A-Za-z_\u4e00-\u9fa5-]+', '_', stem)
        stem = re.sub(r'_+', '_', stem).strip('_') or 'frame'
        os.makedirs(PICS_DIR, exist_ok=True)

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            QMessageBox.warning(self, "抽帧失败", "视频无法打开。")
            return
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

        saved = 0
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % interval:
                if idx % 60 == 0:                       # 定期刷新进度
                    self._status("正在抽帧 %d / %d，已保存 %d 张"
                                 % (idx, total, saved), idx * 100.0 / total)
                continue
            out = os.path.join(PICS_DIR, "%s_%04d.jpg" % (stem, idx))
            cv2.imwrite(out, frame)
            saved += 1
            if saved <= 3 or saved % 10 == 0:           # 抽出的图直接显示在预览区
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                hh, ww = rgb.shape[:2]
                qimg = QtGui.QImage(rgb.tobytes(), ww, hh, 3 * ww, QtGui.QImage.Format_RGB888)
                self.preview.set_image(QtGui.QPixmap.fromImage(qimg))
                self.preview_info.setText("%s" % os.path.basename(out))
                self._status("正在抽帧 %d / %d，已保存 %d 张" % (idx, total, saved),
                             idx * 100.0 / total)
        cap.release()
        self._status("抽帧完成：共 %d 张，保存在 original_pics。下一步用 labelme 标注。"
                     % saved, None)

    # =====================================================================
    #  2. 数据集处理：labelme 标注 + json -> VOC
    # =====================================================================
    def _labelme_command(self):
        """构造 labelme 启动命令。

        优先用「当前解释器 -m labelme」：这样标注软件一定跑在 yolo-test 环境里，
        不会被 PATH 上别的环境的 labelme 抢走（多环境共存时很常见）。
        """
        import importlib.util
        if importlib.util.find_spec('labelme') is not None:
            return [sys.executable, '-m', 'labelme', PICS_DIR]
        exe = os.path.join(os.path.dirname(sys.executable), 'Scripts', 'labelme.exe')
        if os.path.isfile(exe):
            return [exe, PICS_DIR]
        return None

    def _broken_image_paths(self):
        """找出 imagePath 与实际图片名不一致的 json（labelme 依此找图，不一致就会报错）。"""
        bad = []
        if not os.path.isdir(PICS_DIR):
            return bad
        for fn in sorted(os.listdir(PICS_DIR)):
            if not fn.lower().endswith('.json'):
                continue
            stem = os.path.splitext(fn)[0]
            try:
                with open(os.path.join(PICS_DIR, fn), 'r', encoding='utf-8') as f:
                    ip = os.path.basename(json.load(f).get('imagePath', ''))
            except Exception:
                bad.append(fn)
                continue
            if not ip or not os.path.isfile(os.path.join(PICS_DIR, ip)) or ip != os.path.basename(ip):
                bad.append(fn)
        return bad

    def _repair_image_paths(self, files):
        """把 json 的 imagePath 改写成同目录下真实存在的图片名，返回修正条数。"""
        n = 0
        for fn in files:
            stem = os.path.splitext(fn)[0]
            real = None
            for ext in ('.jpg', '.jpeg', '.png', '.bmp'):
                if os.path.isfile(os.path.join(PICS_DIR, stem + ext)):
                    real = stem + ext
                    break
            if real is None:
                continue
            p = os.path.join(PICS_DIR, fn)
            try:
                with open(p, 'r', encoding='utf-8') as f:
                    d = json.load(f)
                d['imagePath'] = real
                with open(p, 'w', encoding='utf-8') as f:
                    json.dump(d, f, ensure_ascii=False)
                n += 1
            except Exception:
                continue
        return n

    def open_labelme(self):
        os.makedirs(PICS_DIR, exist_ok=True)
        imgs = [f for f in os.listdir(PICS_DIR)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        if not imgs:
            QMessageBox.information(self, "还没有图片",
                                    "original_pics 里没有图片。\n\n请先「按间隔抽取图片」，再来标注。")
            return
        cmd = self._labelme_command()
        if not cmd:
            QMessageBox.critical(self, "找不到 labelme",
                                 "当前环境没有安装 labelme。\n\n请执行：pip install labelme")
            return
        # labelme 打开 json 时会按 imagePath 去找图；文件被重命名过就会报“文件出错”。
        # 这里先自检一遍，不一致就提示一键修正，避免用户面对一个看不懂的错误弹窗。
        bad = self._broken_image_paths()
        if bad:
            ret = QMessageBox.question(
                self, "标注文件与图片名不一致",
                "有 %d 个 json 里的 imagePath 与实际图片名不一致（通常是图片被重命名过），\n"
                "labelme 打开时会提示“文件出错”。\n\n是否自动修正这些 imagePath？" % len(bad),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if ret != QMessageBox.Yes:
                return
            n = self._repair_image_paths(bad)
            self._status("已修正 %d 个 json 的 imagePath" % n, None)
        try:
            self._labelme_proc = subprocess.Popen(cmd, cwd=BASE_DIR)
        except Exception as e:
            QMessageBox.critical(self, "启动失败", "%s\n\n命令：%s" % (e, ' '.join(cmd)))
            return
        self._status("已打开 labelme，共 %d 张待标注图片。关闭 labelme 后这里会自动统计。"
                     % len(imgs), None)
        # 轮询等待 labelme 退出（不阻塞界面），退出后自动汇报标注进度
        self._labelme_timer = QTimer(self)
        self._labelme_timer.timeout.connect(self._check_labelme)
        self._labelme_timer.start(2000)

    def _check_labelme(self):
        if self._labelme_proc is None or self._labelme_proc.poll() is None:
            return
        self._labelme_timer.stop()
        self._labelme_proc = None
        jsons = [f for f in os.listdir(PICS_DIR) if f.lower().endswith('.json')]
        imgs = [f for f in os.listdir(PICS_DIR)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        self._status("labelme 已关闭：已标注 %d 张 / 共 %d 张图片。下一步点「生成 VOC 数据集」。"
                     % (len(jsons), len(imgs)), None)

    def run_voc(self):
        self._status("正在生成 VOC 数据集...", -1)
        try:
            stats = self._labelme_to_voc()
        except Exception as e:
            self._status("数据集转换失败：%s" % e, None)
            QMessageBox.critical(self, "转换失败", str(e))
            return

        msg = ("VOC 数据集完成：%d 张图 / %d 个标注框 / 类别 %s / 训练 %d · 验证 %d"
               % (stats['images'], stats['objects'], ','.join(stats['classes']),
                  stats['train'], stats['val']))
        if stats.get('skipped'):
            msg += "（跳过 %d 张未标注图片）" % stats['skipped']
        if stats.get('preview'):
            self._show_path(stats['preview'], "标注预览 · " + msg)
        self._status(msg, None)

        # 数据集里出现了类别表里没有的标签 → 这些框会被回退成第一类，
        # 属于「静默出错」，必须显式提示，否则训练出来的模型类别是错的。
        if stats.get('unknown'):
            QMessageBox.warning(
                self, "类别不匹配",
                "以下标签不在类别文件 %s 中：\n\n%s\n\n"
                "它们的标注框已被当作「%s」写入，会影响训练结果。\n\n"
                "请在 model_data 下新建/修改类别 txt，并同步修改 "
                "train.py、voc_annotation.py、yolo.py 的 classes_path。"
                % (os.path.basename(CLASSES_FILE), '、'.join(stats['unknown']),
                   stats['classes'][0]))

    def _labelme_to_voc(self):
        ann_dir = os.path.join(VOC_DIR, 'Annotations')
        jpg_dir = os.path.join(VOC_DIR, 'JPEGImages')
        set_dir = os.path.join(VOC_DIR, 'ImageSets', 'Main')
        for d in (ann_dir, jpg_dir, set_dir):
            os.makedirs(d, exist_ok=True)

        classes = read_classes()
        jsons = sorted(f for f in os.listdir(PICS_DIR) if f.lower().endswith('.json'))
        if not jsons:
            raise RuntimeError("original_pics 下没有 .json 标注文件，请先用 labelme 标注")

        n_obj = 0
        unknown = set()
        names = []
        preview_path = None

        for k, jf in enumerate(jsons):
            stem = os.path.splitext(jf)[0]
            names.append(stem)
            with open(os.path.join(PICS_DIR, jf), 'r', encoding='utf-8') as f:
                data = json.load(f)

            img = cv2.imread(os.path.join(PICS_DIR, stem + '.jpg'))
            if img is None:
                print('[跳过] 缺少对应图片:', stem)
                continue
            height, width, channels = img.shape

            canvas = None
            with open(os.path.join(ann_dir, stem + '.xml'), 'w', encoding='utf-8') as xml:
                xml.write('<annotation>\n')
                xml.write('\t<folder>UAV_data</folder>\n')
                xml.write('\t<filename>' + stem + '.jpg</filename>\n')
                xml.write('\t<size>\n')
                xml.write('\t\t<width>' + str(width) + '</width>\n')
                xml.write('\t\t<height>' + str(height) + '</height>\n')
                xml.write('\t\t<depth>' + str(channels) + '</depth>\n')
                xml.write('\t</size>\n')
                xml.write('\t\t<segmented>0</segmented>\n')
                for shape in data.get('shapes', []):
                    pts = np.array(shape['points'])
                    xmin, xmax = float(pts[:, 0].min()), float(pts[:, 0].max())
                    ymin, ymax = float(pts[:, 1].min()), float(pts[:, 1].max())
                    if xmax <= xmin or ymax <= ymin:
                        continue
                    label = shape.get('label', classes[0])
                    if label not in classes:
                        unknown.add(label)
                        label = classes[0]
                    xml.write('\t<object>\n')
                    xml.write('\t\t<name>' + label + '</name>\n')
                    xml.write('\t\t<pose>Unspecified</pose>\n')
                    xml.write('\t\t<truncated>0</truncated>\n')
                    xml.write('\t\t<difficult>0</difficult>\n')
                    xml.write('\t\t<bndbox>\n')
                    xml.write('\t\t\t<xmin>' + str(int(xmin)) + '</xmin>\n')
                    xml.write('\t\t\t<ymin>' + str(int(ymin)) + '</ymin>\n')
                    xml.write('\t\t\t<xmax>' + str(int(xmax)) + '</xmax>\n')
                    xml.write('\t\t\t<ymax>' + str(int(ymax)) + '</ymax>\n')
                    xml.write('\t\t</bndbox>\n')
                    xml.write('\t</object>\n')
                    n_obj += 1

                    if preview_path is None:
                        if canvas is None:
                            canvas = img.copy()
                        cv2.rectangle(canvas, (int(xmin), int(ymin)), (int(xmax), int(ymax)),
                                      (0, 0, 255), 3)
                        cv2.putText(canvas, label, (int(xmin), max(20, int(ymin) - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                xml.write('</annotation>')

            if preview_path is None and canvas is not None:
                os.makedirs(PREVIEW_DIR, exist_ok=True)
                preview_path = os.path.join(PREVIEW_DIR, 'preview_' + stem + '.jpg')
                cv2.imwrite(preview_path, canvas)

            if k % 20 == 0:
                self._status("正在生成 VOC %d / %d" % (k + 1, len(jsons)),
                             (k + 1) * 100.0 / len(jsons))

        # 只复制「有标注」的图片：未标注的图片进 VOC 会让 JPEGImages 与 Annotations 数量不一致，
        # 而 voc_annotation.py / get_map.py 都按标注列表取图，多出来的图纯属噪音。
        skipped = 0
        for f in os.listdir(PICS_DIR):
            if not f.lower().endswith(('.jpg', '.jpeg', '.png')) or f.startswith('.'):
                continue
            if os.path.splitext(f)[0] not in names:
                skipped += 1
                continue
            src = os.path.join(PICS_DIR, f)
            dst = os.path.join(jpg_dir, f)
            if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
                with open(src, 'rb') as fs, open(dst, 'wb') as fd:
                    fd.write(fs.read())
        if skipped:
            print('[提醒] 有 %d 张图片没有对应的 json 标注，已跳过（不进 VOC 数据集）' % skipped)

        from sklearn.model_selection import train_test_split
        train_files, val_files = train_test_split(names, test_size=0.15, random_state=42)
        with open(os.path.join(set_dir, 'trainval.txt'), 'w', encoding='utf-8') as f:
            f.writelines(n + '\n' for n in names)
        with open(os.path.join(set_dir, 'train.txt'), 'w', encoding='utf-8') as f:
            f.writelines(n + '\n' for n in train_files)
        with open(os.path.join(set_dir, 'val.txt'), 'w', encoding='utf-8') as f:
            f.writelines(n + '\n' for n in val_files)
        test_txt = os.path.join(set_dir, 'test.txt')
        if not os.path.isfile(test_txt) or os.path.getsize(test_txt) == 0:
            with open(test_txt, 'w', encoding='utf-8') as f:
                f.writelines(n + '\n' for n in val_files)

        if unknown:
            print('[提醒] 不在类别文件中的标签，已回退为 %s：%s'
                  % (classes[0], ','.join(sorted(unknown))))
        return {'images': len(names), 'objects': n_obj, 'classes': classes,
                'train': len(train_files), 'val': len(val_files),
                'preview': preview_path, 'skipped': skipped,
                'unknown': sorted(unknown)}

    # =====================================================================
    #  3. 模型训练与测试
    # =====================================================================
    def run_train(self):
        train_py = os.path.join(YOLO_DIR, 'train.py')
        if not os.path.isfile(train_py):
            QMessageBox.warning(self, "找不到训练脚本", train_py)
            return
        ret = QMessageBox.question(
            self, "开始训练",
            "将新开一个控制台窗口运行 train.py（全量 300 轮约 2 小时）。\n\n确定开始吗？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ret != QMessageBox.Yes:
            return

        # train.py 读的是 2007_train.txt / 2007_val.txt，缺失会直接报错。
        # 这里先跑一次 voc_annotation.py 生成标注列表（几秒钟），避免用户手动漏掉这一步。
        txt_train = os.path.join(YOLO_DIR, '2007_train.txt')
        if not os.path.isfile(txt_train):
            self._status("正在生成训练用标注列表（voc_annotation.py）...", -1)
            try:
                r = subprocess.run([sys.executable, 'voc_annotation.py'], cwd=YOLO_DIR,
                                   capture_output=True, text=True,
                                   encoding='utf-8', errors='replace', timeout=600)
                if r.returncode != 0 or not os.path.isfile(txt_train):
                    QMessageBox.critical(
                        self, "生成标注列表失败",
                        "voc_annotation.py 执行失败，请检查 VOC 数据集是否已生成。\n\n"
                        + (r.stderr or r.stdout or '')[-800:])
                    self._status("生成标注列表失败", None)
                    return
            except Exception as e:
                QMessageBox.critical(self, "生成标注列表失败", str(e))
                return

        flags = getattr(subprocess, 'CREATE_NEW_CONSOLE', 0)
        try:
            subprocess.Popen([sys.executable, 'train.py'], cwd=YOLO_DIR, creationflags=flags)
            self._status("训练已在独立控制台启动，训练结束后可点「测试 img/ 目录」", None)
        except Exception as e:
            self._status("启动训练失败：%s" % e, None)

    def _pick_weight(self):
        """返回 (权重路径, 是否自训)。logs 为空时返回 (None, False)。

        注意：不能退回 model_data/yolov7_weights.pth —— 那是 COCO 80 类权重
        （检测头输出 255=3*(80+5)），而本项目的模型是单类 basketball（18=3*(1+5)），
        加载必然 shape mismatch。所以没有自训权重时直接明确报错，不做无意义的降级。
        """
        for name in ('best_epoch_weights.pth', 'last_epoch_weights.pth'):
            p = os.path.join(YOLO_DIR, 'logs', name)
            if os.path.isfile(p):
                return p, True
        return None, False

    def _load_yolo(self):
        if self.yolo is not None:
            return self.yolo
        weight, trained = self._pick_weight()
        if weight is None:
            raise RuntimeError(
                "logs/ 下没有任何训练好的权重文件。\n\n"
                "请先点「开始训练」完成一次训练（约 2 小时），\n"
                "或把已有的 .pth 文件放回 yolov7-practice/logs/ 后再试。")
        if YOLO_DIR not in sys.path:
            sys.path.insert(0, YOLO_DIR)
        self._status("正在加载检测模型...", -1)
        from yolo import YOLO
        with in_dir(YOLO_DIR):
            self.yolo = YOLO(model_path=weight)
        self._status("模型加载完成：%s" % os.path.basename(weight), None)
        return self.yolo

    def run_test(self):
        img_dir = os.path.join(YOLO_DIR, 'img')
        if not os.path.isdir(img_dir):
            QMessageBox.warning(self, "没有图片目录", img_dir)
            return
        self._batch_detect(img_dir, limit=None)

    def run_test_single(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择要检测的图片", BASE_DIR,
            "图片文件 (*.jpg *.jpeg *.png *.bmp);;所有文件 (*.*)")
        if not path:
            return
        try:
            yolo = self._load_yolo()
        except Exception as e:
            QMessageBox.critical(self, "模型加载失败", str(e))
            return
        from PIL import Image
        os.makedirs(IMG_OUT, exist_ok=True)
        self._status("正在检测：%s" % os.path.basename(path), -1)
        with in_dir(YOLO_DIR):
            r_image = yolo.detect_image(Image.open(path).convert('RGB'))
        out_path = os.path.join(IMG_OUT, os.path.splitext(os.path.basename(path))[0] + '.png')
        r_image.save(out_path)
        self._show_path(out_path, "检测结果 · %s" % os.path.basename(out_path))
        self._status("检测完成，结果已保存到 img_out/%s" % os.path.basename(out_path), None)

    def _batch_detect(self, img_dir, limit=None):
        try:
            yolo = self._load_yolo()
        except Exception as e:
            QMessageBox.critical(self, "模型加载失败", str(e))
            return
        from PIL import Image
        os.makedirs(IMG_OUT, exist_ok=True)
        files = sorted(f for f in os.listdir(img_dir)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')))
        if limit:
            files = files[:limit]
        if not files:
            self._status("目录下没有图片：%s" % img_dir, None)
            return

        first_out = None
        t0 = time.time()
        for i, name in enumerate(files):
            self._status("正在检测 %d / %d：%s" % (i + 1, len(files), name),
                         (i + 1) * 100.0 / len(files))
            with in_dir(YOLO_DIR):
                r_image = yolo.detect_image(Image.open(os.path.join(img_dir, name)).convert('RGB'))
            out = os.path.join(IMG_OUT, os.path.splitext(name)[0] + '.png')
            r_image.save(out)
            if first_out is None:
                first_out = out
                self._show_path(out, "检测结果 · %s" % os.path.basename(out))
        self._status("批量检测完成：%d 张，用时 %.1f 秒，输出在 img_out"
                     % (len(files), time.time() - t0), None)

    # =====================================================================
    #  4. 可视化输出
    # =====================================================================
    def _chart_list(self):
        charts = [os.path.join(MAP_RESULT, 'mAP.png')]
        for sub in ('AP', 'F1', 'Recall', 'Precision'):
            for c in read_classes():
                charts.append(os.path.join(MAP_RESULT, sub, c + '.png'))
        charts += [os.path.join(MAP_RESULT, 'lamr.png'),
                   os.path.join(MAP_RESULT, 'ground-truth-info.png')]
        return [p for p in charts if os.path.isfile(p)]

    def show_chart(self):
        charts = self._chart_list()
        if not charts:
            self._status("没有找到评估图表，请先运行 get_map.py", None)
            QMessageBox.information(self, "暂无图表",
                                    "map_out/results 下没有图片，请先运行 get_map.py 评估。")
            return
        idx = self.chart_idx % len(charts)
        path = charts[idx]
        self.chart_idx = idx + 1
        rel = os.path.relpath(path, MAP_RESULT)
        self._show_path(path, "评估图表 %d / %d · %s" % (idx + 1, len(charts), rel))
        self._status("评估图表 %d / %d：%s（再次点击可看下一张）" % (idx + 1, len(charts), rel), None)

    def start_video(self):
        if not self.video_path:
            QMessageBox.information(self, "请先选择视频", "请点击右上角「选择视频文件」。")
            return
        if self.playing:
            return
        try:
            yolo = self._load_yolo()
        except Exception as e:
            QMessageBox.critical(self, "模型加载失败", str(e))
            return
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            QMessageBox.warning(self, "打不开视频", self.video_path)
            return
        self.playing = True
        self._sync_buttons()
        self._fps = 0.0
        self._t_last = time.time()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_frame)
        self.timer.start(1)

    def _on_frame(self):
        if not self.playing or self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            self.stop_video()
            self._status("视频检测结束", None)
            return
        from PIL import Image
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with in_dir(YOLO_DIR):
            r_image = self.yolo.detect_image(Image.fromarray(np.uint8(rgb)))
        now = time.time()
        dt = max(now - self._t_last, 1e-6)
        self._fps = 0.7 * self._fps + 0.3 * (1.0 / dt) if self._fps else 1.0 / dt
        self._t_last = now
        self._show_pil(r_image, "实时检测 · fps ≈ %.1f" % self._fps)
        self._status("视频实时检测中（fps ≈ %.1f），点「停止检测」结束" % self._fps, -1)

    def stop_video(self):
        self.playing = False
        if self.timer is not None:
            self.timer.stop()
            self.timer = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._sync_buttons()

    def closeEvent(self, event):
        self.stop_video()
        if self._labelme_timer is not None:
            self._labelme_timer.stop()
            self._labelme_timer = None
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setFont(QtGui.QFont("Microsoft YaHei", 9))
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
