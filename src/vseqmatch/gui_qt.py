"""图形界面 (PySide6 / Qt) —— 与 FolderScout 相同的技术栈。

选择 Qt 而非 tkinter 的原因:
    tkinter 打包后极易因 tk/tcl DLL 缺失导致"程序无法正常启动";
    PySide6 有成熟的 PyInstaller hook, 且与 FolderScout 使用同一套已验证的环境。

交互:
    · 选择文件夹 / 选两个视频 -> 选模式 -> 开始
    · 结果表格双击或右键 -> 在资源管理器中定位文件
    · 运行任务在线程池中执行, 界面不卡
"""

from __future__ import annotations

import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import __version__

# 配色: 极简
BG = "#ffffff"
FG = "#111827"
FG2 = "#6b7280"
FG3 = "#9ca3af"
LINE = "#e5e7eb"
ACCENT = "#2563eb"
OK_C = "#059669"
WARN_C = "#d97706"
ERR_C = "#dc2626"

STYLE = f"""
QMainWindow, QWidget {{ background: {BG}; color: {FG}; }}
QLabel {{ color: {FG}; }}
QLabel#h1 {{ font-size: 26px; font-weight: 700; color: {FG}; }}
QLabel#h2 {{ font-size: 15px; font-weight: 600; color: {FG}; }}
QLabel#sub {{ font-size: 13px; color: {FG2}; }}
QLabel#hint {{ font-size: 12px; color: {FG3}; }}
QLabel#status {{ font-size: 13px; color: {FG3}; }}
QPushButton {{
    background: {BG}; color: {FG}; border: 1px solid {LINE};
    border-radius: 6px; padding: 7px 16px; font-size: 14px;
}}
QPushButton:hover {{ background: #f9fafb; }}
QPushButton:pressed {{ background: #f3f4f6; }}
QPushButton:disabled {{ color: #d1d5db; border-color: #f3f4f6; }}
QPushButton#primary {{ background: {ACCENT}; color: white; border: none; font-weight: 600; }}
QPushButton#primary:hover {{ background: #1d4ed8; }}
QPushButton#primary:disabled {{ background: #bfdbfe; }}
QPushButton#seg {{ border-radius: 6px; padding: 7px 18px; font-size: 14px; }}
QPushButton#segOn {{ background: {ACCENT}; color: white; border: 1px solid {ACCENT};
                     border-radius: 6px; padding: 7px 18px; font-size: 14px; font-weight: 600; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    border: 1px solid {LINE}; border-radius: 6px; padding: 6px 8px;
    font-size: 14px; background: {BG}; color: {FG};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {ACCENT}; }}
QTableWidget {{
    border: none; gridline-color: transparent; font-size: 14px;
    selection-background-color: #eff6ff; selection-color: {FG};
    alternate-background-color: #fafafa;
}}
QHeaderView::section {{
    background: {BG}; color: {FG3}; border: none;
    border-bottom: 1px solid {LINE}; padding: 9px 8px; font-size: 13px;
}}
QProgressBar {{ border: none; background: {LINE}; height: 3px; text-align: center; }}
QProgressBar::chunk {{ background: {ACCENT}; }}
QCheckBox {{ font-size: 13px; color: {FG2}; }}
QScrollBar:vertical {{ width: 10px; background: transparent; }}
QScrollBar::handle:vertical {{ background: #d1d5db; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QFrame#hline {{ background: {LINE}; max-height: 1px; border: none; }}
"""


def fmt_time(sec) -> str:
    try:
        sec = float(sec)
    except (TypeError, ValueError):
        return "—"
    sec = max(0.0, sec)
    h, m, s = int(sec // 3600), int((sec % 3600) // 60), int(sec % 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def fmt_size(n: int) -> str:
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {u}"
        n /= 1024.0
    return f"{n:.1f} TB"


# ---------------------------------------------------------------------------
# 后台任务
# ---------------------------------------------------------------------------
class Worker(QObject):
    log = Signal(str, str)
    progress = Signal(float)
    finished = Signal(object)
    failed = Signal(str)
    status = Signal(str, str)

    def __init__(self):
        super().__init__()
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def is_stopped(self) -> bool:
        return self._stop.is_set()

    def run_quick(self, target, fps, workers, thr, recursive):
        from .quick import build_profiles_scan

        t0 = time.time()

        def p(msg):
            if self.is_stopped():
                raise _Stopped()
            self.log.emit(msg, "dim")

        hits, _ = build_profiles_scan(target, fps=fps, workers=workers, min_score=thr,
                                      recursive=recursive, progress=p)
        if self.is_stopped():
            raise _Stopped()
        self.log.emit(f"完成 · {len(hits)} 条 · {time.time() - t0:.1f}s", "ok")
        self.progress.emit(1.0)
        self.status.emit(f"完成 · {len(hits)} 条疑似相关", OK_C if hits else FG3)
        self.finished.emit(hits)

    def run_dedup(self, target, fps, minov, thr, workers, recursive):
        from .report import JobConfig, pairwise
        from .video import list_videos

        vids = list_videos(target, recursive=recursive)
        if len(vids) < 2:
            self.log.emit("至少需要 2 个视频", "err")
            self.status.emit("视频不足", WARN_C)
            self.finished.emit([])
            return
        cfg = JobConfig(fps_sample=max(2.0, fps), min_overlap_sec=minov,
                        min_confidence=thr, workers=workers, progress=False, cascade=True)
        self.log.emit(f"{len(vids)} 个视频 · {len(vids) * (len(vids) - 1) // 2} 对", "dim")

        def p(m):
            if self.is_stopped():
                raise _Stopped()
            self.log.emit(m, "dim")

        t0 = time.time()
        res = pairwise(vids, cfg, logger=p)
        if self.is_stopped():
            raise _Stopped()
        self.log.emit(f"完成 · {len(res)} 对重叠 · {time.time() - t0:.1f}s",
                      "ok" if res else "warn")
        self.progress.emit(1.0)
        self.status.emit(f"完成 · {len(res)} 对重叠", OK_C if res else FG3)
        self.finished.emit(res)

    def run_pair(self, a, b, fps, minov, thr):
        from .detect import CompareOptions, compare_clips
        from .video import extract_clip

        self.log.emit(f"读取 A：{Path(a).name}", "dim")
        ca = extract_clip(a, fps_sample=max(2.0, fps))
        if self.is_stopped():
            raise _Stopped()
        self.log.emit(f"读取 B：{Path(b).name}", "dim")
        cb = extract_clip(b, fps_sample=max(2.0, fps))
        if self.is_stopped():
            raise _Stopped()
        res = compare_clips(ca, cb, CompareOptions(min_overlap_sec=minov,
                                                   min_confidence=thr))
        if res.has_overlap:
            self.log.emit(f"存在重叠 · 置信度 {res.confidence:.2f}", "ok")
            for s in res.segments:
                self.log.emit(
                    f"  A {s.a_start * ca.da:.1f}–{s.a_end * ca.da:.1f}s  ↔  "
                    f"B {s.b_start * cb.da:.1f}–{s.b_end * cb.da:.1f}s  "
                    f"相似度 {s.mean_similarity:.3f}", "ok")
            self.status.emit(f"存在重叠 · {res.confidence:.2f}", OK_C)
        else:
            self.log.emit("未检测到重叠", "warn")
            self.status.emit("无重叠", FG3)
        self.finished.emit([])


class _Stopped(Exception):
    pass


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"VidSeqMatch  v{__version__}")
        self.resize(1280, 840)
        self.setStyleSheet(STYLE)
        self.setAcceptDrops(True)

        self.work_thread: Optional[QThread] = None
        self.worker: Optional[Worker] = None
        self.hits: List = []
        self.mode = "quick"
        self._build()

    # ---------------- 构建界面 ----------------
    def _hline(self, layout):
        f = QFrame()
        f.setObjectName("hline")
        f.setFixedHeight(1)
        layout.addWidget(f)

    def _build(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(30, 22, 30, 18)
        root.setSpacing(0)

        # 标题
        head = QHBoxLayout()
        h1 = QLabel("VidSeqMatch")
        h1.setObjectName("h1")
        head.addWidget(h1)
        sub = QLabel("视频查重")
        sub.setObjectName("hint")
        head.addWidget(sub, 0, Qt.AlignBottom)
        head.addStretch()
        self.lbl_ver = QLabel(f"v{__version__}")
        self.lbl_ver.setObjectName("hint")
        head.addWidget(self.lbl_ver, 0, Qt.AlignBottom)
        root.addLayout(head)
        root.addSpacing(16)
        self._hline(root)
        root.addSpacing(14)

        # 1 选择
        s1 = QHBoxLayout()
        n1 = QLabel("1")
        n1.setObjectName("hint")
        t1 = QLabel("选择要检查的内容")
        t1.setObjectName("h2")
        s1.addWidget(n1)
        s1.addWidget(t1)
        s1.addStretch()
        root.addLayout(s1)
        root.addSpacing(10)

        r1 = QHBoxLayout()
        r1.setSpacing(8)
        self.btn_pick_dir = QPushButton("选择文件夹")
        self.btn_pick_dir.setObjectName("primary")
        self.btn_pick_dir.clicked.connect(self.pick_folder)
        r1.addWidget(self.btn_pick_dir)
        self.btn_pick_two = QPushButton("选两个视频")
        self.btn_pick_two.clicked.connect(self.pick_two)
        r1.addWidget(self.btn_pick_two)
        self.edit_path = QLineEdit()
        self.edit_path.setPlaceholderText("路径…")
        r1.addWidget(self.edit_path, 1)
        root.addLayout(r1)

        self.lbl_info = QLabel("")
        self.lbl_info.setObjectName("hint")
        root.addSpacing(6)
        root.addWidget(self.lbl_info)

        root.addSpacing(14)
        self._hline(root)
        root.addSpacing(14)

        # 2 模式
        s2 = QHBoxLayout()
        n2 = QLabel("2")
        n2.setObjectName("hint")
        t2 = QLabel("选择模式")
        t2.setObjectName("h2")
        s2.addWidget(n2)
        s2.addWidget(t2)
        s2.addStretch()
        root.addLayout(s2)
        root.addSpacing(10)

        r2 = QHBoxLayout()
        r2.setSpacing(0)
        self.mode_btns = {}
        labels = [("quick", "快速初筛"), ("dedup", "精确查重"), ("pair", "两两比对")]
        for key, text in labels:
            b = QPushButton(text)
            b.setObjectName("segOn" if key == self.mode else "seg")
            b.setCheckable(False)
            b.clicked.connect(lambda checked=False, k=key: self.set_mode(k))
            r2.addWidget(b)
            self.mode_btns[key] = b
        r2.addSpacing(18)
        self.chk_rec = QCheckBox("包含子文件夹")
        r2.addWidget(self.chk_rec)
        r2.addStretch()
        root.addLayout(r2)

        self.lbl_desc = QLabel("")
        self.lbl_desc.setObjectName("sub")
        root.addSpacing(8)
        root.addWidget(self.lbl_desc)

        # 参数
        prm = QHBoxLayout()
        prm.setSpacing(20)
        self.sp_fps = self._dspin("采样帧率", 0.1, 10.0, 0.25, 2)
        self.sp_thr = self._dspin("相似度阈值", 0.01, 0.99, 0.05, 2)
        self.sp_min = self._dspin("最短重叠 (秒)", 1, 7200, 3, 0)
        self.sp_wk = self._spin("并行数", 1, 32, max(1, (os.cpu_count() or 2) // 2))
        for w in (self.sp_fps, self.sp_thr, self.sp_min, self.sp_wk):
            prm.addWidget(w[0])
        prm.addStretch()
        root.addSpacing(12)
        root.addLayout(prm)

        root.addSpacing(16)
        self._hline(root)
        root.addSpacing(12)

        # 操作
        ops = QHBoxLayout()
        ops.setSpacing(8)
        self.btn_start = QPushButton("开始")
        self.btn_start.setObjectName("primary")
        self.btn_start.clicked.connect(self.start)
        ops.addWidget(self.btn_start)
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop)
        ops.addWidget(self.btn_stop)
        ops.addSpacing(8)
        self.btn_reveal = QPushButton("在文件夹中定位")
        self.btn_reveal.setEnabled(False)
        self.btn_reveal.clicked.connect(self.reveal_selected)
        ops.addWidget(self.btn_reveal)
        self.btn_csv = QPushButton("导出 CSV")
        self.btn_csv.setEnabled(False)
        self.btn_csv.clicked.connect(self.export_csv)
        ops.addWidget(self.btn_csv)
        ops.addStretch()
        self.lbl_status = QLabel("")
        self.lbl_status.setObjectName("status")
        ops.addWidget(self.lbl_status)
        root.addLayout(ops)

        self.pbar = QProgressBar()
        self.pbar.setTextVisible(False)
        self.pbar.setFixedHeight(3)
        self.pbar.setRange(0, 100)
        self.pbar.setValue(0)
        root.addSpacing(12)
        root.addWidget(self.pbar)

        # 3 结果
        root.addSpacing(16)
        s3 = QHBoxLayout()
        n3 = QLabel("3")
        n3.setObjectName("hint")
        t3 = QLabel("结果")
        t3.setObjectName("h2")
        s3.addWidget(n3)
        s3.addWidget(t3)
        s3.addSpacing(16)
        self.lbl_hint = QLabel("双击或右键结果行 → 在文件夹中定位这两个文件")
        self.lbl_hint.setObjectName("hint")
        s3.addWidget(self.lbl_hint)
        s3.addStretch()
        self.lbl_count = QLabel("")
        self.lbl_count.setObjectName("hint")
        s3.addWidget(self.lbl_count)
        root.addLayout(s3)
        root.addSpacing(8)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["相似度", "判断", "时长 A", "文件 A", "时长 B", "文件 B"])
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setWordWrap(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.Fixed)
        hdr.setSectionResizeMode(3, QHeaderView.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.Fixed)
        hdr.setSectionResizeMode(5, QHeaderView.Stretch)
        for col, w in ((0, 90), (1, 110), (2, 90), (4, 90)):
            self.table.setColumnWidth(col, w)
        self.table.verticalHeader().setDefaultSectionSize(32)
        self.table.doubleClicked.connect(lambda idx: self.reveal_selected())
        self.table.itemSelectionChanged.connect(self._on_sel)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._ctx_menu)
        root.addWidget(self.table, 1)

        # 日志
        root.addSpacing(6)
        self.lbl_log = QLabel("运行详情 ▸")
        self.lbl_log.setObjectName("hint")
        self.lbl_log.setCursor(Qt.PointingHandCursor)
        self.lbl_log.mousePressEvent = lambda e: self.toggle_log()
        lrow = QHBoxLayout()
        lrow.addStretch()
        lrow.addWidget(self.lbl_log)
        root.addLayout(lrow)
        self.log_view = QTableWidget(0, 1)
        self.log_view.horizontalHeader().setVisible(False)
        self.log_view.verticalHeader().setVisible(False)
        self.log_view.setShowGrid(False)
        self.log_view.setMaximumHeight(150)
        self.log_view.setStyleSheet(
            f"background:#fafafa; border:1px solid {LINE}; font-family:Consolas; font-size:12px;")
        self.log_visible = False

        self.set_mode("quick")

    def _dspin(self, label, lo, hi, val, dec):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lb = QLabel(label)
        lb.setObjectName("hint")
        lay.addWidget(lb)
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(dec)
        sp.setSingleStep(0.25 if dec else 1)
        sp.setValue(val)
        sp.setFixedWidth(100)
        lay.addWidget(sp)
        return (w, sp)

    def _spin(self, label, lo, hi, val):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lb = QLabel(label)
        lb.setObjectName("hint")
        lay.addWidget(lb)
        sp = QSpinBox()
        sp.setRange(lo, hi)
        sp.setValue(val)
        sp.setFixedWidth(80)
        lay.addWidget(sp)
        return (w, sp)

    # ---------------- 模式 ----------------
    def set_mode(self, m: str):
        self.mode = m
        for k, b in self.mode_btns.items():
            b.setObjectName("segOn" if k == m else "seg")
            b.style().unpolish(b)
            b.style().polish(b)
        if m == "quick":
            self.lbl_desc.setText("扫描整个文件夹，列出疑似相关的视频对，按相似度排序。")
            self.sp_thr[1].setValue(0.05)
            self.sp_fps[1].setValue(0.25)
            self.sp_min[0].setVisible(False)
        elif m == "dedup":
            self.lbl_desc.setText("两两精确比对，给出确切的重叠时间段与播放模式。")
            self.sp_thr[1].setValue(0.30)
            self.sp_fps[1].setValue(2.0)
            self.sp_min[0].setVisible(True)
        else:
            self.lbl_desc.setText("只比较你选择的两个视频，给出确切的重叠时间段。")
            self.sp_thr[1].setValue(0.30)
            self.sp_fps[1].setValue(2.0)
            self.sp_min[0].setVisible(True)

    # ---------------- 选择 ----------------
    def pick_folder(self):
        d = QFileDialog.getExistingDirectory(self, "选择包含视频的文件夹")
        if d:
            self.edit_path.setText(d)
            self._scan_info(d)

    def _scan_info(self, folder: str):
        try:
            from .video import list_videos

            vids = list_videos(folder, recursive=self.chk_rec.isChecked())
            if not vids:
                self.lbl_info.setText("该文件夹里没有找到视频文件")
                return
            size = 0
            for v in vids:
                try:
                    size += Path(v).stat().st_size
                except OSError:
                    pass
            pairs = len(vids) * (len(vids) - 1) // 2
            self.lbl_info.setText(f"{len(vids)} 个视频 · {fmt_size(size)} · 需比较 {pairs} 对")
            self.sp_wk[1].setValue(max(1, min(len(vids), (os.cpu_count() or 2) // 2)))
        except Exception as e:  # noqa: BLE001
            self.lbl_info.setText(f"读取失败：{e}")

    def pick_two(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择两个视频", "",
            "视频文件 (*.mp4 *.mkv *.avi *.mov *.flv *.wmv *.webm *.m4v *.ts *.rmvb *.mpg *.m2ts);;所有文件 (*)")
        if not files:
            return
        if len(files) != 2:
            self.status("请正好选择 2 个视频文件", WARN_C)
            return
        self.edit_path.setText(files[0] + " || " + files[1])
        self.set_mode("pair")
        self.lbl_info.setText(f"A：{Path(files[0]).name}    B：{Path(files[1]).name}")

    # ---------------- 运行 ----------------
    def status(self, msg: str, color: str = FG3):
        self.lbl_status.setText(msg)
        self.lbl_status.setStyleSheet(f"color:{color}; font-size:13px;")

    def log(self, msg: str, tag: str = ""):
        row = self.log_view.rowCount()
        self.log_view.insertRow(row)
        it = QTableWidgetItem(msg)
        color = {"ok": OK_C, "err": ERR_C, "warn": WARN_C, "dim": FG3}.get(tag, FG)
        it.setForeground(QColor(color))
        it.setFlags(Qt.ItemIsEnabled)
        self.log_view.setItem(row, 0, it)
        self.log_view.resizeColumnToContents(0)
        self.log_view.scrollToBottom()

    def toggle_log(self):
        self.log_visible = not self.log_visible
        if self.log_visible:
            self.log_view.setVisible(True)
            self.lbl_log.setText("运行详情 ▾")
        else:
            self.log_view.setVisible(False)
            self.lbl_log.setText("运行详情 ▸")

    def start(self):
        if self.worker is not None:
            return
        target = self.edit_path.text().strip()
        if not target:
            self.status("请先选择文件夹或两个视频", WARN_C)
            return
        if self.mode == "pair" and "||" not in target:
            self.status("两两比对请先点「选两个视频」", WARN_C)
            return

        self.table.setRowCount(0)
        self.log_view.setRowCount(0)
        self.hits = []
        self.pbar.setValue(0)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_csv.setEnabled(False)
        self.btn_reveal.setEnabled(False)
        self.status("运行中…", ACCENT)
        self.lbl_count.setText("")

        fps = self.sp_fps[1].value()
        thr = self.sp_thr[1].value()
        minov = self.sp_min[1].value()
        wk = self.sp_wk[1].value()
        rec = self.chk_rec.isChecked()

        self.worker = Worker()
        self.worker.log.connect(self.log)
        self.worker.progress.connect(lambda f: self.pbar.setValue(int(f * 100)))
        self.worker.status.connect(self.status)
        self.worker.finished.connect(self._on_done)
        self.work_thread = QThread()
        self.worker.moveToThread(self.work_thread)

        def job():
            try:
                if self.mode == "quick":
                    self.worker.run_quick(target, fps, wk, thr, rec)
                elif self.mode == "dedup":
                    self.worker.run_dedup(target, fps, minov, thr, wk, rec)
                else:
                    a, b = [x.strip() for x in target.split("||")]
                    self.worker.run_pair(a, b, fps, minov, thr)
            except _Stopped:
                self.worker.log.emit("已停止", "warn")
                self.worker.status.emit("已停止", WARN_C)
                self.worker.finished.emit([])
            except Exception:  # noqa: BLE001
                self.worker.log.emit(traceback.format_exc(), "err")
                self.worker.status.emit("运行出错，详见运行详情", ERR_C)
                self.worker.finished.emit([])

        self.work_thread.started.connect(job)
        self.work_thread.start()

    def stop(self):
        if self.worker:
            self.worker.stop()
            self.status("正在停止…", WARN_C)

    def _on_done(self, hits):
        if self.work_thread:
            self.work_thread.quit()
            self.work_thread.wait(3000)
        self.work_thread = None
        self.worker = None
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.hits = list(hits or [])
        self.fill_table(self.hits)

    # ---------------- 表格 ----------------
    def fill_table(self, hits):
        self.table.setRowCount(0)
        for i, h in enumerate(hits):
            if hasattr(h, "score") and hasattr(h, "a"):
                vals = [f"{h.score * 100:.1f}%", h.kind, fmt_time(h.dur_a), h.a,
                        fmt_time(h.dur_b), h.b]
            else:
                vals = [f"{getattr(h, 'confidence', 0) * 100:.0f}%",
                        getattr(h, "relation", ""),
                        fmt_time(getattr(h, "duration_query", 0)), getattr(h, "query", ""),
                        fmt_time(getattr(h, "duration_ref", 0)), getattr(h, "ref", "")]
            self.table.insertRow(i)
            for c, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                if c in (0, 2, 4):
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if c == 0:
                    try:
                        sc = float(str(v).rstrip("%"))
                    except ValueError:
                        sc = 0.0
                    it.setForeground(QColor(OK_C if sc >= 30 else (WARN_C if sc >= 14 else FG)))
                self.table.setItem(i, c, it)
        n = len(hits)
        self.lbl_count.setText(f"{n} 条" if n else "")
        self.btn_csv.setEnabled(bool(n))

    def _on_sel(self):
        self.btn_reveal.setEnabled(bool(self.table.selectionModel().selectedRows()))

    def selected_files(self) -> List[str]:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return []
        r = rows[0].row()
        out: List[str] = []
        for c in (3, 5):
            it = self.table.item(r, c)
            if it and it.text() and Path(it.text()).exists() and it.text() not in out:
                out.append(it.text())
        return out

    # ---------------- 定位文件 ----------------
    def reveal_selected(self):
        """双击结果行: 在资源管理器中打开文件夹并选中该行的文件。

        说明: 资源管理器一次只能高亮选中一个文件, 无法同时选中两个。
        因此定位 A 文件, 两个文件的完整路径都放进剪贴板。
        """
        files = self.selected_files()
        if not files:
            self.status("文件不存在（可能已被移动或删除）", WARN_C)
            return
        ok = 0
        selected = False
        for f in files:
            opened, sel = self._reveal(f)
            if opened:
                ok += 1
            selected = selected or sel
        # 无论定位是否成功, 都把完整路径放进剪贴板, 保证有可用结果
        try:
            QApplication.clipboard().setText("\r\n".join(files))
        except Exception:  # noqa: BLE001
            pass
        if ok:
            if selected:
                tip = "已在资源管理器中高亮选中该文件" if len(files) == 1 else "已在资源管理器中高亮选中 A 文件"
                self.status(f"{tip}；{len(files)} 条完整路径已复制到剪贴板", OK_C)
            else:
                # 只打开了目录、没能选中文件
                self.status(
                    "已打开所在文件夹（未能高亮选中文件：请以管理员身份运行本程序）；"
                    "路径已复制到剪贴板", WARN_C)
            for f in files:
                self.log(f"  {f}", "dim")
        else:
            # 打开失败时, 至少把路径亮出来供手动复制
            self.status("无法自动打开文件夹，路径已复制到剪贴板", WARN_C)
            for f in files:
                self.log(f"  {f}", "warn")
            self._show_paths_dialog(files)

    @staticmethod
    def _show_paths_dialog(files: List[str]) -> None:
        """打开失败时的兜底: 显示完整路径, 可一键复制。"""
        try:
            from PySide6.QtGui import QGuiApplication
            from PySide6.QtWidgets import QDialog, QHBoxLayout, QPlainTextEdit, QPushButton, QVBoxLayout

            dlg = QDialog()
            dlg.setWindowTitle("文件位置")
            lay = QVBoxLayout(dlg)
            lay.addWidget(QLabel("无法自动打开资源管理器，以下是需要的文件位置："))
            te = QPlainTextEdit("\n".join(files))
            te.setReadOnly(True)
            te.setMinimumWidth(640)
            lay.addWidget(te)
            row = QHBoxLayout()
            row.addStretch()
            btn_copy = QPushButton("复制全部路径")
            btn_copy.clicked.connect(lambda: QGuiApplication.clipboard().setText("\n".join(files)))
            row.addWidget(btn_copy)
            btn_ok = QPushButton("关闭")
            btn_ok.clicked.connect(dlg.accept)
            row.addWidget(btn_ok)
            lay.addLayout(row)
            dlg.exec()
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _reveal(path: str) -> "tuple[bool, bool]":
        """打开 path 所在文件夹, 并尽量高亮选中该文件。

        返回 (是否打开了文件夹, 是否成功高亮选中了文件)。

        要让资源管理器"高亮选中某个文件", 必须给它传 /select 参数:
          1) ShellExecuteW(..., "explorer.exe", '/select,"<path>"', ...)
             标准做法。普通权限进程向已运行的资源管理器发命令会受
             UIPI(用户界面权限隔离) 限制 —— 此时只会打开目录、不选中文件;
             以管理员权限运行本程序时必定成功。
          2) subprocess 起 explorer /select,<path> —— 等价的进程级写法。
          3) os.startfile(folder) —— 一定可用, 但只能打开目录, 无法选中文件。
        """
        folder = str(Path(path).parent)

        if sys.platform.startswith("win"):
            # (1) ShellExecuteW 精确定位
            try:
                import ctypes

                res = ctypes.windll.shell32.ShellExecuteW(
                    None, "open", "explorer.exe", f'/select,"{path}"', None, 5
                )
                if int(res or 0) > 32:
                    return True, True
            except Exception:  # noqa: BLE001
                pass
            # (2) 起 explorer 进程定位
            try:
                import subprocess

                subprocess.Popen(["explorer", f"/select,{path}"], close_fds=True)
                return True, True
            except Exception:  # noqa: BLE001
                pass
            # (3) 已确认可用: 只打开目录
            try:
                os.startfile(folder)  # noqa: S606
                return True, False
            except Exception:  # noqa: BLE001
                pass

        # 非 Windows / 全部失败时的 Qt 兜底
        try:
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices

            return bool(QDesktopServices.openUrl(QUrl.fromLocalFile(folder))), False
        except Exception:  # noqa: BLE001
            return False

    def open_folder(self):
        files = self.selected_files()
        if not files:
            return
        folder = str(Path(files[0]).parent)
        try:
            if sys.platform.startswith("win"):
                os.startfile(folder)  # noqa: S606
            else:
                from PySide6.QtCore import QUrl
                from PySide6.QtGui import QDesktopServices

                QDesktopServices.openUrl(QUrl.fromLocalFile(folder))
            self.status(f"已打开 {folder}", OK_C)
        except Exception as e:  # noqa: BLE001
            self.status(f"打开失败：{e}", ERR_C)

    def play_file(self, which: int):
        files = self.selected_files()
        if not files:
            return
        f = files[min(which, len(files) - 1)]
        try:
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices

            QDesktopServices.openUrl(QUrl.fromLocalFile(f))
            self.status(f"已用默认程序打开：{Path(f).name}", OK_C)
        except Exception as e:  # noqa: BLE001
            self.status(f"打开失败：{e}", ERR_C)

    def copy_paths(self):
        files = self.selected_files()
        if not files:
            return
        QApplication.clipboard().setText("\r\n".join(files))
        self.status(f"已复制 {len(files)} 条路径", OK_C)

    @staticmethod
    def _is_admin() -> bool:
        """当前进程是否以管理员权限运行。"""
        try:
            if not sys.platform.startswith("win"):
                return False
            import ctypes

            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        except Exception:  # noqa: BLE001
            return False

    def _relaunch_as_admin(self):
        """以管理员身份重新启动本程序。

        资源管理器要"高亮选中文件"必须接收 /select 命令, 而普通权限进程向
        已运行的资源管理器发命令会被 UIPI 拦截。以管理员权限运行本程序后,
        定位即可正常工作。
        """
        try:
            import ctypes

            if getattr(sys, "frozen", False):
                exe = sys.executable
                ctypes.windll.shell32.ShellExecuteW(None, "runas", exe, None, None, 1)
                self.close()
            else:
                self.status("源码模式下请手动以管理员身份运行", WARN_C)
        except Exception as e:  # noqa: BLE001
            self.status(f"提权失败：{e}", ERR_C)

    def _ctx_menu(self, pos):
        if not self.table.selectionModel().selectedRows():
            return
        m = QMenu(self)
        a1 = QAction("在资源管理器中定位（选中文件）", self)
        a1.triggered.connect(self.reveal_selected)
        m.addAction(a1)
        a2 = QAction("只打开文件夹", self)
        a2.triggered.connect(self.open_folder)
        m.addAction(a2)
        if sys.platform.startswith("win") and not self._is_admin():
            a_admin = QAction("以管理员身份重新打开（可定位文件）", self)
            a_admin.triggered.connect(self._relaunch_as_admin)
            m.addAction(a_admin)
        m.addSeparator()
        a3 = QAction("用默认程序打开 A", self)
        a3.triggered.connect(lambda: self.play_file(0))
        m.addAction(a3)
        a4 = QAction("用默认程序打开 B", self)
        a4.triggered.connect(lambda: self.play_file(1))
        m.addAction(a4)
        m.addSeparator()
        a5 = QAction("复制完整路径", self)
        a5.triggered.connect(self.copy_paths)
        m.addAction(a5)
        m.exec(self.table.viewport().mapToGlobal(pos))

    # ---------------- 导出 ----------------
    def export_csv(self):
        if not self.hits:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出结果", "视频查重结果.csv", "CSV 文件 (*.csv)")
        if not path:
            return
        import csv

        try:
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["相似度", "判断", "时长A", "文件A", "时长B", "文件B", "详情"])
                for h in self.hits:
                    if hasattr(h, "score") and hasattr(h, "a"):
                        w.writerow([f"{h.score:.4f}", h.kind, fmt_time(h.dur_a), h.a,
                                    fmt_time(h.dur_b), h.b, f"共享 {h.shared} 个指纹桶"])
                    else:
                        segs = "; ".join(
                            f"A {s['a_time'][0]:.1f}-{s['a_time'][1]:.1f}s <-> "
                            f"B {s['b_time'][0]:.1f}-{s['b_time'][1]:.1f}s"
                            for s in getattr(h, "segments", [])[:8])
                        w.writerow([f"{getattr(h, 'confidence', 0):.4f}",
                                    getattr(h, "relation", ""),
                                    fmt_time(getattr(h, "duration_query", 0)),
                                    getattr(h, "query", ""),
                                    fmt_time(getattr(h, "duration_ref", 0)),
                                    getattr(h, "ref", ""), segs])
            self.status(f"已导出到 {Path(path).name}", OK_C)
        except Exception as e:  # noqa: BLE001
            self.status(f"导出失败：{e}", ERR_C)

    # ---------------- 拖放 ----------------
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if not urls:
            return
        p = urls[0].toLocalFile()
        if Path(p).is_dir():
            self.edit_path.setText(p)
            self._scan_info(p)
        else:
            self.edit_path.setText(p)

    def closeEvent(self, e):
        if self.worker:
            self.worker.stop()
            if self.work_thread:
                self.work_thread.quit()
                self.work_thread.wait(2000)
        e.accept()


def run() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("VidSeqMatch")
    w = MainWindow()
    w.show()
    return app.exec()
