"""检测核心: 两个 Clip 的比对与判定。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .alignment import (
    AlignmentResult,
    SPEED_SLOPES,
    Segment,
    dtw_path,
    infer_pattern,
    lcss_matches,
    offset_votes,
    peak_significance,
    speed_votes,
    votes_to_offsets,
    _runs_from_mask,
    _dedupe,
    _segment_score,
)
from .hashing import WeightConfig, build_similarity

# 投票"尖锐度"下限: 峰值至少要是其余最高区间的 PEAK_RATIO_MIN 倍。
# 真实重叠会在投票曲线上形成明显突出的峰; 噪声/自相似画面只是平缓起伏。
PEAK_RATIO_MIN = 1.35


@dataclass
class CompareOptions:
    min_overlap_sec: float = 3.0  # 判定为"重叠"所需的最短时长
    weights: Optional[Dict[str, float]] = None
    match_threshold: float = 0.70  # 帧对相似度阈值
    vote_threshold: float = 0.35  # 偏移投票阈值 (占期望投票量比例)
    refine: str = "lcss"  # lcss | dtw | none
    dtw_band_sec: float = 6.0
    quality_gamma: float = 0.5
    prefilter: float = 0.0  # >0 时启用 pHash 快速粗筛, 低于该相似度直接判定不重叠
    min_confidence: float = 0.30  # 判定为重叠所需的最低置信度
    detect_speed: bool = True  # 固定偏移投票失败时, 尝试各倍速比的斜带投票
    speed_ratios: Optional[Tuple[float, ...]] = None  # 自定义倍速候选
    # 完整相似度矩阵的元素上限 (n*m)。超过则走分块滑窗, 用于长视频。
    # 2000 万 float32 ≈ 80MB, 在 16GB 机器上可同时跑数个比对任务。
    max_matrix_cells: int = 20_000_000
    block_size: int = 2048  # 分块比对的块大小 (帧) 
    block_overlap_sec: float = 8.0  # 相邻块的重叠时长, 保证跨越块边界的片段不被切断

    def to_weight_config(self) -> WeightConfig:
        w = dict(self.weights) if self.weights else None
        wc = WeightConfig.default()
        if w:
            for k in wc.feature_weights:
                if k in w and w[k] is not None:
                    wc.feature_weights[k] = float(w[k])
        wc.match_threshold = float(self.match_threshold)
        wc.vote_threshold = float(self.vote_threshold)
        wc.quality_gamma = float(self.quality_gamma)
        return wc


def _quality_weights(clip) -> np.ndarray:
    q = np.array([f.quality for f in clip.frames], dtype=np.float64)
    return np.clip(q, 0.02, 1.0)


def compare_clips(
    a,
    b,
    opts: Optional[CompareOptions] = None,
    b_offset_sec: float = 0.0,
) -> AlignmentResult:
    """比较 A(查询) 与 B(库视频, 可整体偏移 b_offset_sec 秒)。

    b_offset_sec 用于分块比对时拼接全局时间。
    """
    opts = opts or CompareOptions()
    wc = opts.to_weight_config()
    if not a.frames or not b.frames:
        return AlignmentResult(has_overlap=False, confidence=0.0)

    n, m = len(a.frames), len(b.frames)
    # 规模过大时走"分块滑窗"流程, 避免构造完整的 n×m 相似度矩阵。
    # 1 小时 @2fps = 7200 帧; 两个 1 小时视频的完整矩阵约 2.07 亿 float32 ≈ 830MB,
    # 加上排序/投票副本会到 GB 级, 在多任务并行时会耗尽内存。
    if n * m > int(opts.max_matrix_cells):
        return _compare_blockwise(a, b, opts, wc, b_offset_sec)

    sim = build_similarity(a.frames, b.frames, wc.normalized_weights())
    qa = _quality_weights(a) ** float(opts.quality_gamma)
    qb = _quality_weights(b) ** float(opts.quality_gamma)
    da, db = a.da or 1.0, b.da or 1.0

    # 期望帧数: A 的时长若长于 B 则受 B 限制
    dur_a = len(a.frames) * da
    dur_b = len(b.frames) * db
    expected_frames = max(1, int(round(min(dur_a, dur_b) * min(a.fps_sample, b.fps_sample))))
    # 最短段长度: min_overlap_sec 秒对应 min_overlap_sec*fps 帧。
    # 注意按 floor 取整并至少为 2 —— 取 ceil 会让"刚好等于阈值"的片段被判不合格
    # (例如 3 秒 @2fps 只有 6 帧, 若要求 7 帧就会漏掉)。
    min_len = max(2, int(round(opts.min_overlap_sec * min(a.fps_sample, b.fps_sample))))

    # ---- 粗筛 ----
    if opts.prefilter > 0 and n > 0 and m > 0:
        if float(sim.max()) < opts.prefilter:
            return AlignmentResult(has_overlap=False, confidence=0.0, method="prefilter")

    # ---- 1. 偏移投票 (先按固定偏移; 若证据不足再尝试各倍速比的斜带投票) ----
    # 某偏移 k 上最多只有 reach(k) 帧能匹配 (受两边长度限制)。用"投票 / 可达帧数"
    # 归一化后再判显著, 才能对"短片段"和"长重叠"一视同仁 —— 否则 3 秒小片段
    # 的绝对票数永远够不上按总时长算出的阈值。
    votes = offset_votes(sim, qa, qb, wc.match_threshold)
    reach = _offset_reachability(n, m)
    with np.errstate(divide="ignore", invalid="ignore"):
        density = np.where(reach > 0, votes / np.maximum(reach, 1), 0.0)
    segments: List[Segment] = []
    if votes.size:
        segs = _vote_segments_absolute(
            votes, n, m, min_len, float(opts.vote_threshold), sim, qa, qb, wc.match_threshold,
            density=density,
        )
        segments.extend(segs)
    detected_speed = 1.0
    if not segments and opts.detect_speed:
        seg, detected_speed, best_votes = _speed_vote_segments(
            sim, qa, qb, n, m, min_len, float(opts.vote_threshold), wc.match_threshold,
            slopes=opts.speed_ratios,
        )
        if seg:
            segments.extend(seg)
            votes = best_votes

    # ---- 2. 精定位 ----
    if opts.refine != "none" and segments:
        refined = _refine_segments(sim, qa, qb, segments, opts, da, db, min_len, wc.match_threshold)
        if refined:
            segments = refined
    # 说明: 投票没有给出候选时不再用全局 LCSS 兜底。
    # 实测无关视频(纯噪声/彩条)靠偶然的局部相似也能凑出"段", 从而误报;
    # 真正的拷贝必然会在投票曲线上留下可辨识的峰。

    segments = _dedupe(segments)

    # ---- 3. 汇总 ----
    top = []
    if votes.size:
        k = np.argsort(votes)[::-1][:5]
        offs = votes_to_offsets(votes, n)
        top = [(int(offs[i]), round(float(votes[i]), 3)) for i in k if votes[i] > 0]

    covered_a = np.zeros(n, dtype=bool)
    total_b = 0.0
    for s in segments:
        covered_a[max(0, s.a_start) : min(n, s.a_end + 1)] = True
        total_b += (s.b_end - s.b_start + 1) * db
    overlap_a = float(covered_a.sum()) * da
    cov_a = overlap_a / (len(a.frames) * da) if len(a.frames) else 0.0
    cov_b = total_b / dur_b if dur_b > 0 else 0.0

    good = [s for s in segments
            if (s.a_end - s.a_start + 1) * da >= opts.min_overlap_sec - 1e-6]
    confidence = _confidence(good, cov_a, cov_b, sim, wc.match_threshold, overlap_a,
                             len(a.frames) * da, len(b.frames) * db)
    # 判定为"重叠"要求: 至少有一个达到最短时长的段, 且置信度过线。
    # 单看"有段"会把两个无关视频里偶然相似的局部片段也算成命中。
    has_overlap = bool(good) and confidence >= float(opts.min_confidence)
    if not has_overlap:
        # 未达到判定标准时, 不对外报告"重叠时间段", 以免下游误读
        segments = []

    return AlignmentResult(
        has_overlap=has_overlap,
        confidence=confidence,
        segments=segments,
        total_overlap_sec_query=overlap_a,
        total_overlap_sec_ref=total_b,
        coverage_query=cov_a,
        coverage_ref=cov_b,
        top_offsets=top,
        method=opts.refine,
    )


def _offset_reachability(n: int, m: int) -> np.ndarray:
    """偏移 k (输出下标 (n-1)+k) 上最多能有多少帧参与匹配。"""
    out = np.zeros(n + m - 1, dtype=np.float64)
    for k in range(-(n - 1), m):
        i0 = max(0, -k)
        i1 = min(n - 1, m - 1 - k)
        out[(n - 1) + k] = max(0, i1 - i0 + 1)
    return out


def _vote_segments_absolute(
    votes: np.ndarray,
    n: int,
    m: int,
    min_len: int,
    vote_thr: float,
    sim: np.ndarray,
    qa: np.ndarray,
    qb: np.ndarray,
    match_threshold: float,
    density: Optional[np.ndarray] = None,
) -> List[Segment]:
    """偏移投票 → 候选段。

    采纳条件:
      1. 归一化密度 = 票数 / 该偏移的可达帧数 >= vote_thr, 对短片段与长重叠一视同仁;
      2. 峰值足够尖锐 (peak_significance >= PEAK_RATIO_MIN), 排除平缓噪声;
      3. 是局部极大值, 且与已采纳偏移不重叠。
    """
    segs: List[Segment] = []
    if votes.size == 0:
        return segs
    dens = density if density is not None else _offset_reachability(n, m)
    if dens.size == 0 or float(dens.max()) < vote_thr:
        return segs
    # 注意: 这里不再要求"峰值尖锐"。
    # 密度的分母是可达帧数, 在短片段的很多偏移上分子分母都很小, 密度会普遍很高,
    # 此时尖锐度指标没有区分力; 真正有效的是"局部极大 + 密度过线 + 成段校验"
    # (成段校验要求连续 min_len 帧都相似, 噪声几乎不可能满足)。
    significant = dens >= vote_thr
    order = np.argsort(dens)[::-1]
    accepted: List[int] = []
    for k_idx in order:
        if not significant[k_idx]:
            break
        lo = max(0, k_idx - 1)
        hi = min(len(dens), k_idx + 2)
        if dens[k_idx] < dens[lo:hi].max() - 1e-12:
            continue
        if any(abs(int(k_idx) - a) <= max(1, min_len // 2) for a in accepted):
            continue
        accepted.append(int(k_idx))
        segs.extend(_runs_for_offset(k_idx, n, m, min_len, sim, qa, qb, match_threshold))
    return segs


def _speed_vote_segments(
    sim: np.ndarray,
    qa: np.ndarray,
    qb: np.ndarray,
    n: int,
    m: int,
    min_len: int,
    vote_thr: float,
    match_threshold: float,
    slopes: Optional[Sequence[float]] = None,
) -> Tuple[List[Segment], float, np.ndarray]:
    """在多个斜带斜率下寻找显著峰, 并还原成真实匹配段。

    返回 (段列表, 最佳倍速比, 该斜率下的投票曲线)。
    倍速比的对外含义: B 的播放速度是 A 的 r 倍 (r>1 表示 B 被快放);
    与内部斜率 slope 的关系为 r = 1 / slope。
    """
    from .alignment import SPEED_SLOPES, speed_votes

    slopes = tuple(slopes) if slopes else SPEED_SLOPES
    best: Tuple[List[Segment], float, np.ndarray] = ([], 1.0, np.zeros(0))
    best_vote = 0.0
    for s, acc, c_vals in speed_votes(sim, qa, qb, match_threshold, slopes):
        if abs(s - 1.0) < 1e-9 or acc.size == 0:
            continue
        if not np.isfinite(acc.max()) or acc.max() <= vote_thr:
            continue
        if peak_significance(acc) < PEAK_RATIO_MIN:
            continue
        c_idx = int(np.argmax(acc))
        v = float(acc[c_idx])
        if v <= best_vote:
            continue
        segs = _runs_for_speed(sim, s, int(c_vals[c_idx]), min_len, match_threshold)
        if segs:
            best = (segs, 1.0 / s, acc)
            best_vote = v
    return best


def _runs_for_speed(sim: np.ndarray, r: float, c: int, min_len: int,
                    match_threshold: float) -> List[Segment]:
    """按斜率 r、截距 c 取 B ≈ r*i + c, 把连续匹配的帧合并成段。"""
    n, m = sim.shape
    idxs = np.arange(n)
    jdxs = np.round(r * idxs).astype(np.int64) + c
    ok = (jdxs >= 0) & (jdxs < m)
    if ok.sum() < min_len:
        return []
    idxs, jdxs = idxs[ok], jdxs[ok]
    vals = sim[idxs, jdxs]
    matched = vals >= match_threshold
    merge_gap = max(1, min_len // 3)
    out: List[Segment] = []
    for (s, e) in _runs_from_mask(matched, merge_gap):
        length = e - s + 1
        if length < min_len:
            continue
        a0, a1 = int(idxs[s]), int(idxs[e])
        b0, b1 = int(jdxs[s]), int(jdxs[e])
        sub = vals[s : e + 1]
        score = float(np.mean(np.clip((sub - match_threshold) / (1 - match_threshold), 0, 1)))
        pattern = "sped" if abs(r - 1.0) > 1e-6 else "normal"
        out.append(Segment(
            a_start=a0, a_end=a1, b_start=b0, b_end=b1,
            score=score, mean_similarity=float(np.mean(sub)),
            offset=int(round(np.median(jdxs[s : e + 1] - idxs[s : e + 1]))),
            pattern=pattern,
        ))
    return out


def _runs_for_offset(k_idx: int, n: int, m: int, min_len: int, sim: np.ndarray,
                     qa: np.ndarray, qb: np.ndarray, match_threshold: float) -> List[Segment]:
    k = k_idx - (n - 1)
    i0 = max(0, -k)
    i1 = min(n - 1, m - 1 - k)
    if i1 < i0:
        return []
    idxs = np.arange(i0, i1 + 1)
    jdxs = idxs + k
    vals = sim[idxs, jdxs]
    matched = vals >= match_threshold
    merge_gap = max(1, min_len // 3)
    out: List[Segment] = []
    for (s, e) in _runs_from_mask(matched, merge_gap):
        if e - s + 1 < min_len:
            continue
        a0, a1 = int(idxs[s]), int(idxs[e])
        b0, b1 = int(jdxs[s]), int(jdxs[e])
        score, mean_sim = _segment_score(sim, a0, a1, b0, b1, qa, qb, match_threshold)
        out.append(Segment(a_start=a0, a_end=a1, b_start=b0, b_end=b1,
                           score=score, mean_similarity=mean_sim, offset=k, pattern="normal"))
    return out


def _lcss_segment_global(sim, qa, qb, min_len, match_threshold) -> Optional[Segment]:
    ai, bi = lcss_matches(sim, qa, qb)
    if ai.size < min_len:
        return None
    vals = sim[ai, bi]
    score = float(np.mean(np.clip((vals - match_threshold) / (1 - match_threshold), 0, 1)))
    pattern = infer_pattern(ai, bi)
    return Segment(
        a_start=int(ai.min()), a_end=int(ai.max()), b_start=int(bi.min()), b_end=int(bi.max()),
        score=score, mean_similarity=float(np.mean(vals)),
        offset=int(np.median(bi - ai)), pattern=pattern,
    )


def _refine_segments(sim, qa, qb, segments, opts, da, db, min_len, match_threshold):
    """在每个候选段内, 用 LCSS / DTW 重新对齐, 得到更准的起止点和播放模式。"""
    refined: List[Segment] = []
    for s in segments:
        margin = max(min_len, int(1.5 * min_len))
        i0 = max(0, s.a_start - margin)
        i1 = min(sim.shape[0] - 1, s.a_end + margin)
        j0 = max(0, s.b_start - margin)
        j1 = min(sim.shape[1] - 1, s.b_end + margin)
        if opts.refine == "dtw":
            band = int(round(opts.dtw_band_sec * max(da, db))) + 2
            ai, bi = dtw_path(sim, band=band, region=(i0, i1, j0, j1))
        else:
            ai, bi = lcss_matches(sim, qa, qb, region=(i0, i1, j0, j1))
        if ai.size < 2:
            refined.append(s)
            continue
        vals = sim[ai, bi]
        keep = vals >= match_threshold * 0.9  # 放宽一点, 保留边界帧
        if keep.sum() >= 2:
            ai, bi, vals = ai[keep], bi[keep], vals[keep]
        a0, a1 = int(ai.min()), int(ai.max())
        b0, b1 = int(bi.min()), int(bi.max())
        if a1 - a0 + 1 < min_len * 0.6:
            refined.append(s)
            continue
        score = float(np.mean(np.clip((vals - match_threshold) / (1 - match_threshold), 0, 1)))
        refined.append(
            Segment(
                a_start=a0, a_end=a1, b_start=b0, b_end=b1,
                score=score if score > 0 else s.score,
                mean_similarity=float(np.mean(vals)),
                offset=int(np.median(bi - ai)),
                pattern=infer_pattern(ai, bi),
            )
        )
    return refined


def _confidence(good, cov_a, cov_b, sim, match_threshold, overlap_sec, dur_a, dur_b) -> float:
    """0..1 置信度: 匹配质量 × 覆盖时长(对数饱和) × 两侧覆盖率。"""
    if not good:
        return 0.0
    q = float(np.mean([s.mean_similarity for s in good]))
    q_term = float(np.clip((q - match_threshold) / (0.98 - match_threshold), 0.0, 1.0))
    q_term = 0.25 + 0.75 * q_term  # 达到段阈值即至少有 0.25 的基础分
    len_term = 1.0 - np.exp(-overlap_sec / 4.0)  # 3 秒约 0.53, 12 秒约 0.95
    cov_term = float(np.sqrt(max(cov_a, 0.02) * max(cov_b, 0.02)))
    conf = q_term * (0.55 + 0.25 * len_term + 0.20 * (len_term * cov_term) ** 0.5)
    return float(max(0.0, min(1.0, conf)))


# ---------------------------------------------------------------------------
# 长视频: 分块滑窗比对
# ---------------------------------------------------------------------------
def _compare_blockwise(a, b, opts: "CompareOptions", wc: WeightConfig,
                       b_offset_sec: float = 0.0) -> AlignmentResult:
    """把 B 切成相互重叠的块, 对每块用完整投票法比对 A, 再合并结果。

    为什么这样切:
      * A 通常是短片段(查询), B 可能是几小时的长片; 按 B 分块后每块只需
        与 A 做 O(len(A) × block) 的计算, 内存恒定;
      * 相邻块留出 block_overlap_sec 的重叠, 保证跨越块边界的片段仍能完整检出;
      * 各块给出的偏移互不相同(k 与块起点相加), 合并后不会重复计数。
    """
    da, db = a.da or 1.0, b.da or 1.0
    qa = _quality_weights(a) ** float(opts.quality_gamma)
    qb_all = _quality_weights(b) ** float(opts.quality_gamma)
    n, m = len(a.frames), len(b.frames)

    fps_min = min(a.fps_sample, b.fps_sample)
    min_len = max(2, int(round(opts.min_overlap_sec * fps_min)))
    ov = max(min_len, int(round(opts.block_overlap_sec * fps_min)))
    block = max(2 * ov, int(opts.block_size))
    step = max(1, block - ov)

    all_segs: List[Segment] = []
    top_offsets: List[Tuple[int, float]] = []
    starts = list(range(0, m, step))
    if not starts:
        starts = [0]
    for b0 in starts:
        b1 = min(m, b0 + block)
        if b1 <= b0:
            continue
        sub_b = b.frames[b0:b1]
        sim = build_similarity(a.frames, sub_b, wc.normalized_weights())
        qb = qb_all[b0:b1]
        votes = offset_votes(sim, qa, qb, wc.match_threshold)
        reach = _offset_reachability(n, b1 - b0)
        with np.errstate(divide="ignore", invalid="ignore"):
            density = np.where(reach > 0, votes / np.maximum(reach, 1), 0.0)
        segs = _vote_segments_absolute(
            votes, n, b1 - b0, min_len, float(opts.vote_threshold),
            sim, qa, qb, wc.match_threshold, density=density,
        )
        if opts.refine != "none" and segs:
            segs = _refine_segments(
                sim, qa, qb, segs, opts, da, db, min_len, wc.match_threshold
            )
        # 还原到 B 的全局帧号
        for s in segs:
            s.b_start += b0
            s.b_end += b0
            all_segs.append(s)
        if votes.size:
            k = np.argsort(density)[::-1][:3]
            offs = votes_to_offsets(votes, n)
            for i in k:
                if density[i] > 0 and m > 0:
                    top_offsets.append((int(offs[i]) + b0, round(float(density[i]), 3)))
        if b1 >= m:
            break

    segments = _merge_block_segments(_dedupe(all_segs), min_len)

    # ---- 汇总 (与完整矩阵流程一致) ----
    dur_a = n * da
    dur_b = m * db
    covered_a = np.zeros(n, dtype=bool)
    total_b = 0.0
    for s in segments:
        covered_a[max(0, s.a_start) : min(n, s.a_end + 1)] = True
        total_b += (s.b_end - s.b_start + 1) * db
    overlap_a = float(covered_a.sum()) * da
    cov_a = overlap_a / dur_a if dur_a > 0 else 0.0
    cov_b = total_b / dur_b if dur_b > 0 else 0.0

    good = [s for s in segments
            if (s.a_end - s.a_start + 1) * da >= opts.min_overlap_sec - 1e-6]
    confidence = _confidence(good, cov_a, cov_b, None, wc.match_threshold, overlap_a, dur_a, dur_b)
    has_overlap = bool(good) and confidence >= float(opts.min_confidence)
    if not has_overlap:
        segments = []
    top_offsets.sort(key=lambda t: -t[1])
    seen: set = set()
    uniq_top: List[Tuple[int, float]] = []
    for k_, v_ in top_offsets:
        if k_ in seen:
            continue
        seen.add(k_)
        uniq_top.append((k_, v_))
        if len(uniq_top) >= 5:
            break
    return AlignmentResult(
        has_overlap=has_overlap,
        confidence=confidence,
        segments=segments,
        total_overlap_sec_query=overlap_a,
        total_overlap_sec_ref=total_b,
        coverage_query=cov_a,
        coverage_ref=cov_b,
        top_offsets=uniq_top,
        method="blockwise",
    )


def _merge_block_segments(segs: List[Segment], min_len: int) -> List[Segment]:
    """合并来自不同块、并且在 A/B 时间上首尾相接的同一段。"""
    if not segs:
        return []
    segs = sorted(segs, key=lambda s: (s.a_start, s.b_start))
    merged: List[Segment] = []
    for s in segs:
        hit = None
        for t in merged:
            a_touch = s.a_start <= t.a_end + min_len and s.a_end >= t.a_start - min_len
            b_touch = s.b_start <= t.b_end + min_len and s.b_end >= t.b_start - min_len
            same_kind = s.pattern == t.pattern
            if a_touch and b_touch and same_kind:
                hit = t
                break
        if hit is None:
            merged.append(Segment(
                a_start=s.a_start, a_end=s.a_end, b_start=s.b_start, b_end=s.b_end,
                score=s.score, mean_similarity=s.mean_similarity,
                offset=s.offset, pattern=s.pattern,
            ))
        else:
            hit.a_start = min(hit.a_start, s.a_start)
            hit.a_end = max(hit.a_end, s.a_end)
            hit.b_start = min(hit.b_start, s.b_start)
            hit.b_end = max(hit.b_end, s.b_end)
            # 用较长的段衡量质量
            if (s.a_end - s.a_start) > (hit.a_end - hit.a_start) * 0.5:
                hit.mean_similarity = max(hit.mean_similarity, s.mean_similarity)
            hit.score = max(hit.score, s.score)
    return merged