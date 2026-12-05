"""库构建、批量比对、报告输出。

三种需求分别对应:
  * "过于相似"      → 两两比对全部库视频, 报告每一对的重叠与相似度 (dedup 模式)
  * "一个是另一个的片段" → 用短的那条当查询, 在长视频里定位; 用双向覆盖率给出结论
  * "两者有重叠"    → 直接给重叠时间段 (A 的区间 ↔ B 的区间) 与总重叠秒数
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .cascade import coarse_score, passes_coarse
from .detect import CompareOptions, compare_clips
from .video import Clip, cache_key, extract_clip


# ---------------------------------------------------------------------------
# 指纹缓存
# ---------------------------------------------------------------------------
class FeatureCache:
    def __init__(self, root: Optional[str]):
        self.root = Path(root) if root else None
        if self.root:
            self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        assert self.root is not None
        return self.root / f"{key}.json"

    def get(self, key: str) -> Optional[Clip]:
        if not self.root:
            return None
        p = self._path(key)
        if not p.exists():
            return None
        try:
            with p.open("r", encoding="utf-8") as f:
                return Clip.from_dict(json.load(f))
        except Exception:
            return None

    def put(self, key: str, clip: Clip) -> None:
        if not self.root:
            return
        p = self._path(key)
        tmp = p.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(clip.to_dict(), f, ensure_ascii=False)
        os.replace(tmp, p)


# ---------------------------------------------------------------------------
# 片段类型判断
# ---------------------------------------------------------------------------
def relation_label(res, dur_a: float, dur_b: float, sim_threshold: float = 0.92) -> str:
    """把比对结果翻译成人类可读的关系。"""
    if not res.has_overlap:
        return "无重叠"
    cov_a, cov_b = res.coverage_query, res.coverage_ref
    near_full = min(dur_a, dur_b) > 0 and (res.total_overlap_sec_query / max(dur_a, 1e-9)) > 0.9
    if near_full and abs(dur_a - dur_b) / max(dur_a, dur_b, 1e-9) < 0.08 and res.segments and \
            all(s.pattern == "normal" for s in res.segments):
        return "同一视频 (几乎完全一致)"
    if cov_a >= 0.9 and cov_b < 0.6:
        return "A 是 B 的片段"
    if cov_b >= 0.9 and cov_a < 0.6:
        return "B 是 A 的片段"
    if cov_a >= 0.6 and cov_b >= 0.6:
        return "高度重叠 (互为大部分内容)"
    return "部分重叠"


# ---------------------------------------------------------------------------
# 批处理
# ---------------------------------------------------------------------------
@dataclass
class JobConfig:
    fps_sample: float = 2.0
    min_overlap_sec: float = 3.0
    match_threshold: float = 0.70
    vote_threshold: float = 0.35
    min_confidence: float = 0.30
    refine: str = "lcss"
    # ---- 两阶段级联 (粗筛) ----
    cascade: bool = True
    coarse_fps: Optional[float] = 1.0
    coarse_hamming: int = 16
    coarse_coverage: float = 0.25
    # ---- 精查选项 ----
    detect_speed: bool = True
    max_matrix_cells: int = 20_000_000
    block_size: int = 2048
    block_overlap_sec: float = 8.0
    weights: Optional[Dict[str, float]] = None
    workers: int = 4
    cache_dir: Optional[str] = None
    progress: bool = True


def _log(msg: str, on: bool = True):
    if on:
        print(msg, file=sys.stderr, flush=True)


def extract_cached(path: str, cfg: JobConfig, cache: FeatureCache,
                   start: float = 0.0, duration: Optional[float] = None,
                   quiet: bool = False) -> Clip:
    key = cache_key(path, cfg.fps_sample, start, duration)
    clip = cache.get(key)
    if clip is not None:
        return clip
    t0 = time.time()
    clip = extract_clip(path, fps_sample=cfg.fps_sample, start=start, duration=duration,
                        workers=cfg.workers)
    if clip.frame_times and duration is not None and start > 0:
        clip.frame_times = [t + start for t in clip.frame_times]
    cache.put(key, clip)
    if not quiet:
        _log(f"  [指纹] {Path(path).name}  {len(clip.frames)} 帧  {time.time() - t0:.1f}s", cfg.progress)
    return clip


@dataclass
class PairResult:
    query: str
    ref: str
    has_overlap: bool
    confidence: float
    relation: str
    overlap_query_sec: float
    overlap_ref_sec: float
    coverage_query: float
    coverage_ref: float
    segments: List[dict] = field(default_factory=list)
    patterns: List[str] = field(default_factory=list)
    mean_similarity: float = 0.0
    duration_query: float = 0.0
    duration_ref: float = 0.0
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _opts(cfg: JobConfig) -> CompareOptions:
    return CompareOptions(
        min_overlap_sec=cfg.min_overlap_sec,
        weights=cfg.weights,
        match_threshold=cfg.match_threshold,
        vote_threshold=cfg.vote_threshold,
        min_confidence=cfg.min_confidence,
        refine=cfg.refine,
    )


def compare_one(query_path: str, ref_path: str, cfg: JobConfig,
                cache: FeatureCache, q_start: float = 0.0, q_dur: Optional[float] = None,
                r_start: float = 0.0, r_dur: Optional[float] = None) -> PairResult:
    try:
        a = extract_cached(query_path, cfg, cache, q_start, q_dur)
        b = extract_cached(ref_path, cfg, cache, r_start, r_dur)
    except Exception as e:  # noqa: BLE001
        return PairResult(query=query_path, ref=ref_path, has_overlap=False, confidence=0.0,
                          relation="错误", overlap_query_sec=0, overlap_ref_sec=0,
                          coverage_query=0, coverage_ref=0, error=str(e))
    if not a.frames or not b.frames:
        return PairResult(query=query_path, ref=ref_path, has_overlap=False, confidence=0.0,
                          relation="无法解码", overlap_query_sec=0, overlap_ref_sec=0,
                          coverage_query=0, coverage_ref=0, error="没有可用的帧")
    da, db = a.da, b.da
    res = compare_clips(a, b, _opts(cfg))
    a_off = q_start
    b_off = r_start
    segs = [s.to_dict(da, db) for s in res.segments]
    for s in segs:
        s["a_time"] = [round(t + a_off, 3) for t in s["a_time"]]
        s["b_time"] = [round(t + b_off, 3) for t in s["b_time"]]
    dur_a = len(a.frames) * da
    dur_b = len(b.frames) * db
    mean_sim = float(np.mean([s.mean_similarity for s in res.segments])) if res.segments else 0.0
    return PairResult(
        query=query_path,
        ref=ref_path,
        has_overlap=res.has_overlap,
        confidence=round(res.confidence, 4),
        relation=relation_label(res, dur_a, dur_b),
        overlap_query_sec=round(res.total_overlap_sec_query, 3),
        overlap_ref_sec=round(res.total_overlap_sec_ref, 3),
        coverage_query=round(res.coverage_query, 4),
        coverage_ref=round(res.coverage_ref, 4),
        segments=segs,
        patterns=sorted({s.pattern for s in res.segments}),
        mean_similarity=round(mean_sim, 4),
        duration_query=round(dur_a, 3),
        duration_ref=round(dur_b, 3),
    )


def pairwise(videos: Sequence[str], cfg: JobConfig, logger=None) -> List[PairResult]:
    """两两查重 (带两阶段级联加速)。

    流程:
      1. 全部视频先按"粗筛帧率"(默认 1fps) 提取一次稀疏指纹并缓存;
      2. 每对先做 pHash 粗筛 (毫秒级), 排除绝大部分无关配对;
      3. 只有候选配对才提取全帧率指纹并做完整比对。
    """
    cache = FeatureCache(cfg.cache_dir)
    videos = [str(Path(v).resolve()) for v in videos]
    n = len(videos)
    total = n * (n - 1) // 2
    out: List[PairResult] = []

    # ---- 阶段 1: 稀疏指纹 (全部视频) ----
    coarse_fps = float(cfg.coarse_fps or min(cfg.fps_sample, 1.0))
    coarse_cfg = JobConfig(**{**{f.name: getattr(cfg, f.name) for f in fields(cfg)}, "fps_sample": coarse_fps})
    coarse: List[Optional[Clip]] = []
    _log(f"[粗筛] 提取稀疏指纹 {coarse_fps}fps ({n} 个视频)", cfg.progress)
    for i, v in enumerate(videos, 1):
        try:
            c = extract_cached(v, coarse_cfg, cache, quiet=True)
            coarse.append(c)
            if cfg.progress:
                _log(f"  [{i}/{n}] {Path(v).name}: {len(c.frames)} 帧", True)
        except Exception as e:  # noqa: BLE001
            _log(f"  [{i}/{n}] {Path(v).name}: 读取失败 {e}", cfg.progress)
            coarse.append(None)

    # ---- 阶段 2: 逐对粗筛 + 精查 ----
    done = 0
    skipped = 0
    candidates = 0
    for i in range(n):
        for j in range(i + 1, n):
            done += 1
            ci, cj = coarse[i], coarse[j]
            if ci is None or cj is None or not ci.frames or not cj.frames:
                continue
            cov_min, cov_a, cov_b = coarse_score(ci.frames, cj.frames, cfg.coarse_hamming)
            if not passes_coarse(cov_a, cov_b, cfg.coarse_coverage):
                skipped += 1
                if cfg.progress and done % 20 == 0:
                    _log(f"  ({done}/{total}) 已跳过 {skipped} 对无关视频", True)
                continue
            candidates += 1
            _log(
                f"({done}/{total}) 候选: {Path(videos[i]).name} ⟷ {Path(videos[j]).name} "
                f"(粗筛覆盖 {cov_min:.0%}) → 精查",
                cfg.progress,
            )
            r = compare_one(videos[i], videos[j], cfg, cache)
            if r.has_overlap:
                out.append(r)

    if cfg.progress:
        _log(
            f"[粗筛] 完成: 候选 {candidates} 对 / 跳过 {skipped} 对 / 共 {total} 对",
            True,
        )
    out.sort(key=lambda r: (-r.confidence, -r.overlap_query_sec))
    return out


# ---------------------------------------------------------------------------
# 报告
def _fmt_hms(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    if h:
        return f"{h:02d}:{m:02d}:{s:05.2f}"
    return f"{m:02d}:{s:05.2f}"

