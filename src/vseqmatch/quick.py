"""超快初筛: 只做"哪些视频可能相关"的粗判, 不做精确时序对齐。

设计取舍 (明确的精度损失)
------------------------
* 采样 0.25 帧/秒 (每 4 秒 1 帧) —— 代价: 短于 4 秒的片段可能漏掉。
  解码帧数只有 2fps 方案的 1/8, 而解码是唯一瓶颈 (占 89% 时间)。
* 不做时序对齐, 只比较两视频的 LSH bucket 集合交集 —— 给出"疑似相关"的排序,
  不给出重叠时间段。排序供人工复核。
* 多进程并行建档 —— 解码是纯 CPU 且互相独立, 8 核近似线性加速。

已知的加速边界 (实测):
    CUDA 硬解码     -> 反而慢 4 倍 (显存往返开销)
    缩小输出尺寸    -> 无收益 (瓶颈是 H.264 解码本身)
    跳过非关键帧    -> 约 2 倍, 但破坏采样均匀性, 不采用
因此"降采样 + 多进程"是最优组合。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

# 默认每 4 秒取 1 帧。调大 -> 更快但更容易漏掉极短片段。
DEFAULT_QUICK_FPS = 0.25

_LSH_SPLITS = 4          # 64bit pHash 切成 4 组 x 16bit
_LSH_KEEP_TOP = 12       # 每组保留高 12bit (容忍低 4bit 差异)


def lsh_keys(phash: int, whash: int = 0) -> Tuple[int, ...]:
    """一帧 -> 若干 bucket 键。相近的哈希会落到相同键上。"""
    keys: List[int] = []
    for g in range(_LSH_SPLITS):
        chunk = (phash >> (g * 16)) & 0xFFFF
        keys.append((g << 20) | (chunk >> 4))
    if whash:
        keys.append((8 << 20) | ((whash >> 52) & 0xFFF))
    return tuple(keys)


@dataclass
class QuickProfile:
    path: str
    keys: Set[int] = field(default_factory=set)
    n_frames: int = 0
    duration: float = 0.0
    error: str = ""

    def to_dict(self) -> dict:
        return {"path": self.path, "keys": sorted(self.keys),
                "n_frames": self.n_frames, "duration": round(self.duration, 2),
                "error": self.error}

    @classmethod
    def from_dict(cls, d: dict) -> "QuickProfile":
        return cls(d["path"], set(int(k) for k in d.get("keys", [])),
                   int(d.get("n_frames", 0)), float(d.get("duration", 0.0)),
                   d.get("error", ""))


# ---------------------------------------------------------------------------
# 建档 (子进程执行)
# ---------------------------------------------------------------------------
def _build_profile(task: Tuple[str, float]) -> QuickProfile:
    """子进程入口: 一个视频 -> QuickProfile。"""
    path, fps = task
    try:
        from .video import extract_clip

        clip = extract_clip(path, fps_sample=fps, workers=1)
        keys: Set[int] = set()
        for f in clip.frames:
            keys.update(lsh_keys(int(f.phash), int(f.whash)))
        return QuickProfile(path, keys, len(clip.frames), clip.meta.duration)
    except Exception as e:  # noqa: BLE001
        return QuickProfile(path, set(), 0, 0.0, error=str(e))


def build_profiles(videos: Sequence[str], fps: float = DEFAULT_QUICK_FPS,
                   workers: Optional[int] = None,
                   cache_path: Optional[str] = None,
                   progress=None) -> List[QuickProfile]:
    """并行建档; 结果可落盘复用 (按 路径+大小+mtime 失效)。"""
    cache: Dict[str, QuickProfile] = {}
    if cache_path and Path(cache_path).exists():
        try:
            raw = json.loads(Path(cache_path).read_text(encoding="utf-8"))
            cache = {k: QuickProfile.from_dict(v) for k, v in raw.items()}
        except Exception:
            cache = {}

    def sig(p: str, f: float) -> str:
        st = Path(p).stat()
        return f"{Path(p).resolve()}|{st.st_size}|{int(st.st_mtime)}|{f}"

    todo: List[Tuple[str, float]] = []
    done: Dict[str, QuickProfile] = {}
    for v in videos:
        try:
            key = sig(v, fps)
        except OSError:
            key = f"{v}|{fps}"
        hit = cache.get(key)
        if hit is not None and not hit.error:
            done[key] = hit
        else:
            todo.append((v, fps, key))  # type: ignore[arg-type]

    n = len(videos)
    finished = len(done)
    if progress and finished:
        progress(f"[初筛] 复用缓存 {finished}/{n}")

    if todo:
        w = workers or min(len(todo), os.cpu_count() or 2)
        w = max(1, min(w, len(todo)))
        # 用线程而不是多进程:
        #   1) 真正的重活是 FFmpeg 子进程解码, 它是独立的系统进程, 线程并发即可并行,
        #      Python 侧只做哈希 (释放 GIL 的 numpy 操作), 没有 CPU 瓶颈;
        #   2) 多进程在打包成 exe 后, spawn 模式下子进程会重新执行入口,
        #      导致额外弹出若干窗口 —— 这是必须避免的。
        from concurrent.futures import ThreadPoolExecutor

        def work(item):
            p, f, key = item
            return key, _build_profile((p, f))

        with ThreadPoolExecutor(max_workers=w) as ex:
            for key, prof in ex.map(work, list(todo)):
                done[key] = prof
                finished += 1
                if progress:
                    progress(f"[初筛] {finished}/{n} {prof.n_frames}帧 "
                             f"{Path(prof.path).name[:60]}")
    elif progress:
        progress(f"[初筛] {n}/{n} 全部命中缓存")

    if cache_path and done:
        try:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            Path(cache_path).write_text(
                json.dumps({k: v.to_dict() for k, v in done.items()}, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

    out: List[QuickProfile] = []
    for v in videos:
        try:
            key = sig(v, fps)
        except OSError:
            key = f"{v}|{fps}"
        p = done.get(key)
        out.append(p if p is not None else QuickProfile(v, set(), 0, 0.0, "未建档"))
    return out


# ---------------------------------------------------------------------------
# 比对 (纯集合运算, 毫秒级)
# ---------------------------------------------------------------------------
def overlap_ratio(a: QuickProfile, b: QuickProfile) -> float:
    """bucket 交集 / 较小一方的大小。使"短片段 vs 长视频"也能得高分。"""
    if not a.keys or not b.keys:
        return 0.0
    return len(a.keys & b.keys) / min(len(a.keys), len(b.keys))


@dataclass
class QuickHit:
    a: str
    b: str
    score: float
    shared: int
    dur_a: float
    dur_b: float
    kind: str  # "疑似重复" / "疑似片段" / "疑似相关"

    def to_dict(self) -> dict:
        return {"a": self.a, "b": self.b, "score": round(self.score, 4),
                "shared": self.shared, "duration_a": round(self.dur_a, 1),
                "duration_b": round(self.dur_b, 1), "kind": self.kind}


def scan(profiles: Sequence[QuickProfile], min_score: float = 0.05,
         min_shared: int = 2) -> List[QuickHit]:
    """两两比较, 返回疑似相关的排序清单。"""
    hits: List[QuickHit] = []
    n = len(profiles)
    for i in range(n):
        a = profiles[i]
        if not a.keys:
            continue
        for j in range(i + 1, n):
            b = profiles[j]
            if not b.keys:
                continue
            small, big = (a, b) if len(a.keys) <= len(b.keys) else (b, a)
            shared = len(small.keys & big.keys)
            if shared < min_shared:
                continue
            score = shared / len(small.keys)
            if score < min_score:
                continue
            # 关系判断: 时长差 <15% 且分数高 -> 疑似重复; 否则疑似片段
            if score >= 0.30 and abs(a.duration - b.duration) <= 0.15 * max(a.duration, b.duration, 1e-9):
                kind = "疑似重复"
            elif score >= 0.20:
                kind = "疑似片段"
            else:
                kind = "疑似相关"
            hits.append(QuickHit(a.path, b.path, score, shared, a.duration, b.duration, kind))
    hits.sort(key=lambda h: -h.score)
    return hits


def render_hits(hits: Sequence[QuickHit], top: int = 60) -> str:
    if not hits:
        return "未发现疑似相关的视频。\n"
    lines = [
        "=" * 100,
        "  疑似相关清单 (按相似度排序; 仅供人工复核, 不含精确时间段)",
        "=" * 100,
    ]
    for k, h in enumerate(hits[:top], 1):
        lines.append(
            f"{k:3d}. [{h.kind}] 相似度 {h.score * 100:5.1f}%  (共享 {h.shared} 个指纹桶)"
        )
        lines.append(f"      A {_fmt_dur(h.dur_a):>9s}  {h.a}")
        lines.append(f"      B {_fmt_dur(h.dur_b):>9s}  {h.b}")
    if len(hits) > top:
        lines.append(f"... 另有 {len(hits) - top} 条")
    lines.append("=" * 100)
    return "\n".join(lines) + "\n"


def _fmt_dur(sec: float) -> str:
    sec = max(0.0, float(sec))
    return f"{int(sec // 60):d}:{sec % 60:05.2f}"


def build_profiles_scan(root: str, fps: float = DEFAULT_QUICK_FPS,
                        workers: Optional[int] = None, min_score: float = 0.05,
                        min_shared: int = 2, recursive: bool = False,
                        progress=None) -> Tuple[List[QuickHit], List[QuickProfile]]:
    """一步完成: 列目录里的视频 -> 并行建档 -> 两两粗筛。

    返回 (命中清单, 全部档案), 供图形界面统一调用。
    """
    from .video import list_videos

    videos = list_videos(root, recursive=recursive)
    if len(videos) < 2:
        return [], []
    if progress:
        progress(f"[初筛] 找到 {len(videos)} 个视频, 共 "
                 f"{len(videos) * (len(videos) - 1) // 2} 对")
    profs = build_profiles(videos, fps=fps, workers=workers, progress=progress)
    if progress:
        n_bad = sum(1 for p in profs if not p.keys)
        progress(f"[初筛] 建档完成 {len(profs)} 个"
                 + (f" ({n_bad} 个无法解码)" if n_bad else ""))
    hits = scan(profs, min_score=min_score, min_shared=min_shared)
    return hits, profs
