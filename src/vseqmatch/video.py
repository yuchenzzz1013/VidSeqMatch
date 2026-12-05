"""视频读取与帧指纹提取 (FFmpeg 优先, OpenCV 回退)。"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from .hashing import FrameFeatures, extract_features

VIDEO_EXTS = {
    ".mp4", ".mkv", ".avi", ".mov", ".flv", ".wmv", ".webm", ".m4v", ".mpg",
    ".mpeg", ".ts", ".m2ts", ".rmvb", ".rm", ".3gp", ".vob", ".ogv", ".mts",
}

# 批量指纹计算的块大小 (帧)。越大越快, 但峰值内存越高;
# 256 帧 @256px 约 56MB 原始数据, 对 16GB 机器很安全。
_BATCH_CHUNK = int(os.environ.get("VSEQM_BATCH_CHUNK", "256"))


@dataclass
class VideoMeta:
    path: str
    duration: float = 0.0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    n_frames: int = 0
    codec: str = ""
    bitrate: int = 0

    def to_dict(self):
        return {
            "path": self.path,
            "duration_sec": round(self.duration, 3),
            "fps": round(self.fps, 3),
            "size": [int(self.width), int(self.height)],
            "codec": self.codec,
            "bitrate": int(self.bitrate),
            "sampled_frames": int(self.n_frames),
        }


@dataclass
class Clip:
    """一个视频的指纹档案。"""

    meta: VideoMeta
    fps_sample: float  # 采样帧率 (每秒抽几帧)
    frames: List[FrameFeatures] = field(default_factory=list)
    frame_times: List[float] = field(default_factory=list)  # 每个指纹对应的原视频时间戳(秒)
    method: str = "ffmpeg"

    @property
    def da(self) -> float:
        """帧间隔 (秒)。"""
        return 1.0 / self.fps_sample if self.fps_sample > 0 else 0.0

    @property
    def informative_mask(self) -> np.ndarray:
        q = np.array([f.quality for f in self.frames], dtype=np.float32)
        return q > 0.02

    def to_dict(self) -> dict:
        return {
            "schema": "vseqmatch/1",
            "meta": self.meta.to_dict(),
            "fps_sample": self.fps_sample,
            "frame_times": [round(t, 4) for t in self.frame_times],
            "frames": [f.as_dict() for f in self.frames],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Clip":
        m = d["meta"]
        meta = VideoMeta(
            path=m.get("path", ""),
            duration=float(m.get("duration_sec", 0)),
            fps=float(m.get("fps", 0)),
            width=int((m.get("size") or [0, 0])[0]),
            height=int((m.get("size") or [0, 0])[1]),
            n_frames=int(m.get("sampled_frames", 0)),
            codec=m.get("codec", ""),
            bitrate=int(m.get("bitrate", 0)),
        )
        frames = [FrameFeatures.from_dict(f) for f in d.get("frames", [])]
        meta.n_frames = len(frames)
        times = list(d.get("frame_times") or [i / float(d.get("fps_sample", 2.0) or 2.0) for i in range(len(frames))])
        return cls(meta=meta, fps_sample=float(d.get("fps_sample", 2.0)), frames=frames, frame_times=times)


# ---------------------------------------------------------------------------
# FFmpeg 定位
# ---------------------------------------------------------------------------
def find_ffmpeg() -> Optional[str]:
    """按优先级查找 ffmpeg: 环境变量 > 打包目录(_MEIPASS) > 程序目录 > 源码树 bin/ > PATH。"""
    for env in ("VSEQM_FFMPEG", "FFMPEG_BINARY"):
        p = os.environ.get(env)
        if p and Path(p).exists():
            return p
    roots = []
    meipass = getattr(sys, "_MEIPASS", None)  # PyInstaller 解包目录, 打进去的 ffmpeg 在这里
    if meipass:
        roots.append(Path(meipass))
    here = Path(__file__).resolve().parent
    roots += [
        Path(sys_executable_dir()),
        Path(sys_executable_dir()) / "bin",
        Path(sys_executable_dir()).parent,
        here, here.parent, here.parent.parent, here.parent.parent / "bin",
    ]
    for r in roots:
        for name in ("ffmpeg.exe", "ffmpeg"):
            cand = r / name
            if cand.exists():
                return str(cand)
    w = shutil.which("ffmpeg")
    return w or None


def sys_executable_dir() -> str:
    return str(Path(sys.executable).resolve().parent)


# ---------------------------------------------------------------------------
# 子进程静默启动
# ---------------------------------------------------------------------------
# 打包成 GUI 程序 (console=False) 后, 每启动一个子进程, Windows 都会给控制台程序
# (ffmpeg.exe / ffprobe.exe) 新建一个黑色控制台窗口 —— 一个视频就是一次, 于是出现
# "运行时一堆弹窗"。CREATE_NO_WINDOW 让子进程直接无窗口运行。
# 同时把 stdin 接到 DEVNULL, 避免子进程等待输入而挂住。
_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _no_window_kwargs() -> dict:
    if os.name != "nt":
        return {}
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = 0  # SW_HIDE
    return {"creationflags": _CREATE_NO_WINDOW, "startupinfo": si}


def _run_hidden(cmd, **kw):
    """静默运行子进程并收集输出 (不弹控制台)。"""
    kw.setdefault("capture_output", True)
    kw.setdefault("stdin", subprocess.DEVNULL)
    kw.setdefault("check", False)
    return subprocess.run(cmd, **_no_window_kwargs(), **kw)


def _popen_hidden(cmd, **kw):
    """静默启动子进程 (不弹控制台)。"""
    kw.setdefault("stdin", subprocess.DEVNULL)
    return subprocess.Popen(cmd, **_no_window_kwargs(), **kw)


# ---------------------------------------------------------------------------
# 视频元数据
# ---------------------------------------------------------------------------
def probe_video_ffmpeg(ffmpeg: str, path: str) -> VideoMeta:
    meta = VideoMeta(path=path)
    ffprobe = str(Path(ffmpeg).with_name("ffprobe.exe"))
    if Path(ffprobe).exists():
        try:
            out = _run_hidden(
                [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "stream=width,height,r_frame_rate,avg_frame_rate,codec_name,bit_rate:format=duration,bit_rate",
                 "-of", "json", path],
                capture_output=True, timeout=60, check=False,
            )
            info = json.loads(out.stdout.decode("utf-8", "ignore") or "{}")
            streams = info.get("streams") or [{}]
            st = streams[0]
            meta.width = int(st.get("width", 0) or 0)
            meta.height = int(st.get("height", 0) or 0)
            meta.codec = st.get("codec_name", "") or ""
            for key in ("avg_frame_rate", "r_frame_rate"):
                v = st.get(key, "0/0")
                try:
                    num, den = v.split("/")
                    num, den = float(num), float(den)
                    if den > 0 and num > 0:
                        meta.fps = num / den if key == "avg_frame_rate" else meta.fps or num / den
                except Exception:
                    pass
            try:
                meta.duration = float((info.get("format") or {}).get("duration", 0) or 0)
            except Exception:
                pass
            try:
                meta.bitrate = int((info.get("format") or {}).get("bit_rate", 0) or 0)
            except Exception:
                pass
            if meta.duration and meta.fps:
                meta.n_frames = int(round(meta.duration * meta.fps))
            return meta
        except Exception:
            pass
    # 无 ffprobe: 用 ffmpeg -i 解析 stderr
    try:
        out = _run_hidden(
            [ffmpeg, "-hide_banner", "-i", path], timeout=60
        )
        txt = out.stderr.decode("utf-8", "ignore")
        import re

        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", txt)
        if m:
            meta.duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
        m = re.search(r"(\d{2,5})x(\d{2,5})", txt)
        if m:
            meta.width, meta.height = int(m.group(1)), int(m.group(2))
        m = re.search(r"Video:\s*([a-zA-Z0-9_]+)", txt)
        if m:
            meta.codec = m.group(1)
        m = re.search(r"(\d+\.?\d*)\s*fps", txt)
        if m:
            meta.fps = float(m.group(1))
    except Exception:
        pass
    return meta


def probe_video_cv(path: str) -> VideoMeta:
    import cv2

    meta = VideoMeta(path=path)
    cap = cv2.VideoCapture(path)
    if cap.isOpened():
        meta.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        meta.n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        meta.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        meta.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if meta.fps > 0 and meta.n_frames > 0:
            meta.duration = meta.n_frames / meta.fps
    cap.release()
    return meta


# ---------------------------------------------------------------------------
# 指纹提取
# ---------------------------------------------------------------------------
def extract_with_ffmpeg(ffmpeg: str, path: str, fps_sample: float, meta: VideoMeta,
                        workers: int = 4) -> List[FrameFeatures]:
    """用 ffmpeg 解码 + fps 滤镜采样, 统一缩放到固定 256x256-ish 的 RGB 帧。

    尺寸固定为 256 宽、按源宽高比取偶数高 (scale=256:-2)。若源比例异常导致
    帧尺寸不可预测, 用"一次性探测首帧字节数"的方式得到真实帧尺寸。
    """
    scale_w = 256
    w, h = probe_frame_size(ffmpeg, path, scale_w)
    frame_bytes = w * h * 3
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", path,
        "-vf", f"fps={fps_sample},scale={w}:{h}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    proc = _popen_hidden(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frames_rgb: List[np.ndarray] = []
    try:
        while True:
            buf = _read_exact(proc.stdout, frame_bytes)
            if buf is None:
                break
            frames_rgb.append(np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3))
            if len(frames_rgb) > 2_000_000:
                break
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        proc.kill()
        proc.wait()
    return _features_from_frames(frames_rgb, workers)


def _read_exact(stream, n: int) -> Optional[bytes]:
    if stream is None or n <= 0:
        return None
    chunks = []
    got = 0
    while got < n:
        b = stream.read(n - got)
        if not b:
            return None
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


_size_cache: dict = {}


def probe_frame_size(ffmpeg: str, path: str, scale_w: int) -> tuple:
    key = (path, scale_w)
    if key in _size_cache:
        return _size_cache[key]
    w = scale_w
    h = 144
    try:
        out = _run_hidden(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", path,
             "-vf", f"scale={scale_w}:-2:flags=area", "-frames:v", "1",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True, timeout=120, check=False,
        )
        size = len(out.stdout)
        if size > 0 and size % (w * 3) == 0:
            h = size // (w * 3)
    except Exception:
        pass
    _size_cache[key] = (w, h)
    return (w, h)


def probe_first_frame_bytes(ffmpeg: str, path: str, scale_w: int) -> int:
    w, h = probe_frame_size(ffmpeg, path, scale_w)
    return w * h * 3


def extract_with_cv(ffmpeg_meta: Optional[VideoMeta], path: str, fps_sample: float,
                    workers: int = 4) -> List[FrameFeatures]:
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return []
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if src_fps <= 0:
        src_fps = 25.0
    step = max(1, int(round(src_fps / fps_sample)))
    frames_rgb: List[np.ndarray] = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                frames_rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            idx += 1
    finally:
        cap.release()
    return _features_from_frames(frames_rgb, workers)


def _features_from_frames(frames_rgb: Sequence[np.ndarray], workers: int) -> List[FrameFeatures]:
    """批量计算帧指纹。

    以前是逐帧调用 extract_features (Python 循环 + PIL 往返, ~1.8ms/帧);
    现在按块批量计算 (~0.9ms/帧), 长视频的指纹提取时间约减半。
    """
    n = len(frames_rgb)
    if n == 0:
        return []
    try:
        from .hashing import extract_features_batch

        chunk = max(64, int(_BATCH_CHUNK))
        out: List[FrameFeatures] = []
        for s in range(0, n, chunk):
            part = frames_rgb[s : s + chunk]
            feats = extract_features_batch(part)
            for k, f in enumerate(feats):
                f.idx = s + k
            out.extend(feats)
        return out
    except Exception:
        # 批量路径不可用时退回逐帧, 保证可用性优先
        pass
    out2: List[Optional[FrameFeatures]] = [None] * n
    workers = max(1, min(int(workers or 1), n, os.cpu_count() or 1))

    def work(i: int):
        out2[i] = extract_features(frames_rgb[i], i)

    if workers <= 1:
        for i in range(n):
            work(i)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(work, range(n)))
    return [f for f in out2 if f is not None]


def extract_clip(path: str, fps_sample: float = 2.0, start: float = 0.0,
                 duration: Optional[float] = None, workers: int = 4,
                 prefer: str = "auto", hash_cfg: Optional[dict] = None) -> Clip:
    """提取一个视频/片段的指纹。start/duration 为秒, 用于只看某一区间。"""
    path = str(Path(path).resolve())
    if not Path(path).exists():
        raise FileNotFoundError(f"找不到视频: {path}")
    ffmpeg = find_ffmpeg() if prefer != "opencv" else None
    if ffmpeg:
        meta = probe_video_ffmpeg(ffmpeg, path)
        method = "ffmpeg"
    else:
        meta = probe_video_cv(path)
        method = "opencv"
    if start > 0 or duration is not None:
        # 片段裁剪: 用 -ss/-t 走 ffmpeg 更快; 无 ffmpeg 时退化为整体提取后切片
        seg = _extract_segment(path, fps_sample, start, duration, workers, method, ffmpeg)
        seg.meta.path = path
        seg.meta.codec = seg.meta.codec or meta.codec
        return seg
    if method == "ffmpeg":
        frames = extract_with_ffmpeg(ffmpeg, path, fps_sample, meta, workers)
    else:
        frames = extract_with_cv(meta, path, fps_sample, workers)
    da = 1.0 / fps_sample
    times = [i * da for i in range(len(frames))]
    meta.n_frames = len(frames)
    return Clip(meta=meta, fps_sample=fps_sample, frames=frames, frame_times=times, method=method)


def _extract_segment(path: str, fps_sample: float, start: float, duration: Optional[float],
                     workers: int, method: str, ffmpeg: Optional[str]) -> Clip:
    tmp = None
    try:
        if method == "ffmpeg" and duration is not None:
            import tempfile

            fd, tmp = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)
            cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                   "-ss", f"{start:.3f}", "-i", path, "-t", f"{duration:.3f}",
                   "-c:v", "copy", "-an", "-y", tmp]
            r = _run_hidden(cmd, timeout=600)
            if r.returncode != 0 or not Path(tmp).exists() or Path(tmp).stat().st_size == 0:
                cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                       "-ss", f"{start:.3f}", "-i", path, "-t", f"{duration:.3f}",
                       "-an", "-y", tmp]
                _run_hidden(cmd, timeout=1800)
            clip = extract_clip(tmp, fps_sample, 0.0, None, workers, method)
            return clip
        # opencv / 无时长: 整体提取后按时间切片
        full = extract_clip(path, fps_sample, 0.0, None, workers, method)
        t0 = start
        t1 = start + duration if duration is not None else float("inf")
        sel = [i for i, t in enumerate(full.frame_times) if t0 - 1e-9 <= t < t1 - 1e-9]
        frames = [full.frames[i] for i in sel]
        frames = [FrameFeatures(**{**f.__dict__, "idx": k}) for k, f in enumerate(frames)]
        return Clip(meta=full.meta, fps_sample=fps_sample, frames=frames,
                    frame_times=[full.frame_times[i] for i in sel], method=full.method)
    finally:
        if tmp and Path(tmp).exists():
            try:
                os.unlink(tmp)
            except Exception:
                pass


def cache_key(path: str, fps_sample: float, start: float, duration: Optional[float]) -> str:
    p = Path(path).resolve()
    try:
        st = p.stat()
        sig = f"{p}|{st.st_size}|{int(st.st_mtime)}|{fps_sample}|{start:.3f}|{duration}"
    except OSError:
        sig = f"{p}|{fps_sample}|{start:.3f}|{duration}"
    return hashlib.sha1(sig.encode("utf-8")).hexdigest()


def list_videos(root: str, recursive: bool = True) -> List[str]:
    p = Path(root)
    if p.is_file():
        return [str(p)]
    it = p.rglob("*") if recursive else p.glob("*")
    return sorted(str(x) for x in it if x.is_file() and x.suffix.lower() in VIDEO_EXTS)
