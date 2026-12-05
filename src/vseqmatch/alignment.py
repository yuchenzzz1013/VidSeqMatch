"""时序对齐: 时间偏移投票 → 连续段提取 → LCSS / DTW 精对齐。

记号
----
A 为查询视频(短), B 为待比对的库视频(长/不限)。
da, db 为两个视频的帧间隔(秒), 因此"时间偏移"以 B 的采样帧为单位:
    B.index = A.index + k  (k 为整数偏移)
即 A[i] 对应 B[j], j = i + k, 时间偏移 Δt = k * db (秒)。

为什么用投票
------------
清晰度下降/压缩会让少量帧哈希漂移, 但漂移是随机的; 只要同一偏移上连续
若干帧匹配, 就足以判定重叠。投票天然能抵抗这种噪声, 远好于逐帧硬判。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np



@dataclass
class Segment:
    """A 中 [a_start, a_end] 与 B 中 [b_start, b_end] 的重叠段 (含端点, 帧序号)。"""

    a_start: int
    a_end: int
    b_start: int
    b_end: int
    score: float
    mean_similarity: float
    offset: int  # b - a
    pattern: str  # "normal" | "reversed" | "sped" | "mixed"

    def to_dict(self, da: float, db: float) -> dict:
        return {
            "a_range": [self.a_start, self.a_end],
            "b_range": [self.b_start, self.b_end],
            "a_time": [round(self.a_start * da, 3), round(self.a_end * da, 3)],
            "b_time": [round(self.b_start * db, 3), round(self.b_end * db, 3)],
            "duration_a": round((self.a_end - self.a_start) * da, 3),
            "duration_b": round((self.b_end - self.b_start) * db, 3),
            "score": round(self.score, 4),
            "mean_similarity": round(self.mean_similarity, 4),
            "offset": self.offset,
            "offset_sec": round(self.offset * db, 3),
            "pattern": self.pattern,
        }


@dataclass
class AlignmentResult:
    has_overlap: bool
    confidence: float  # 0..1
    segments: List[Segment] = field(default_factory=list)
    total_overlap_sec_query: float = 0.0  # 以 A 的时长计的重叠秒数
    total_overlap_sec_ref: float = 0.0
    coverage_query: float = 0.0  # 重叠占 A 的比例
    coverage_ref: float = 0.0  # 重叠占 B 的比例
    top_offsets: List[Tuple[int, float]] = field(default_factory=list)
    method: str = "lcss"


# ---------------------------------------------------------------------------
# 1. 时间偏移投票
# ---------------------------------------------------------------------------
def offset_votes(
    sim: np.ndarray,
    qa: np.ndarray,
    qb: np.ndarray,
    match_threshold: float,
) -> np.ndarray:
    """对每个偏移 k 累计匹配帧的权重, 返回 votes (长度 n+m-1, 下标 = (n-1)+k)。

    sim: (n, m) 帧对相似度; qa/qb: 两边的帧质量权重。
    """
    n, m = sim.shape
    if n == 0 or m == 0:
        return np.zeros(max(0, n + m - 1), dtype=np.float64)
    acc = np.zeros(n + m - 1, dtype=np.float64)
    wv = soft_vote_matrix(sim, qa, qb, match_threshold)
    # 每条对角线 j-i=k 累加到同一个偏移上; 用"左移 i"后求和实现
    for i in range(n):
        acc[i : i + m] += wv[i]
    return acc


def soft_vote_matrix(sim: np.ndarray, qa: np.ndarray, qb: np.ndarray,
                     match_threshold: float) -> np.ndarray:
    """软投票权重矩阵。

    匹配帧的权重 = 帧质量权重 × (0.5 + 0.5×超出阈值的比例)。
    - 主要看"是否超过阈值"(0.5 的基础分), 保证真正匹配的帧都能稳定贡献票数;
    - 超出阈值越多, 额外加权最多到 1.0, 用来区分"勉强匹配"和"几乎相同"。

    这比纯硬投票稳定: 清晰度下降时部分帧相似度会从 0.98 掉到 0.75,
    它们仍然全部计入投票(只是权重略低), 而背景噪声帧几乎不贡献。
    """
    qa_c = np.clip(np.asarray(qa, dtype=np.float64), 0.0, 1.0)
    qb_c = np.clip(np.asarray(qb, dtype=np.float64), 0.0, 1.0)
    w = np.sqrt(np.outer(qa_c, qb_c))
    span = max(1e-6, 1.0 - match_threshold)
    s = np.asarray(sim, dtype=np.float64)
    excess = np.clip((s - match_threshold) / span, 0.0, 1.0)
    matched = s >= match_threshold
    vote = np.where(matched, 0.5 + 0.5 * excess, 0.0)
    return vote * w


def peak_significance(acc: np.ndarray) -> float:
    """投票峰值的"尖锐度": 峰值相对次高区的倍数, 1.0 表示没有明显峰。

    用"峰值 / 稳健参考水平"而不是 z 分数, 原因:
      · 画面高度自相似时投票曲线整体偏高, MAD 本身也被抬高, z 分数会失效;
      · 曲线在部分区间恒为 0 时 MAD 为 0, z 分数会爆炸。
    这里用"去掉峰值邻域后的较高分位数"作为参考水平, 只关注局部是否明显突出。
    """
    a = np.asarray(acc, dtype=np.float64)
    if a.size < 4 or not np.isfinite(a).all():
        return 1.0
    top = float(a.max())
    if top <= 0:
        return 1.0
    # 屏蔽峰值邻域后再取参考水平。
    # 邻域要窄: 峰值本身可能只占 1~2 个偏移, 而相邻偏移在"部分重叠/边界抖动"
    # 时也会有相近票数, 屏蔽太宽会把真实信号一起抹掉, 造成漏检。
    k = int(np.argmax(a))
    guard = max(1, min(3, a.size // 40 + 1))
    ref_arr = np.concatenate([a[: max(0, k - guard)], a[k + guard + 1 :]])
    if ref_arr.size == 0:
        return float("inf")
    ref = float(np.quantile(ref_arr, 0.95))
    if ref <= 1e-9:
        return float("inf") if top > 1e-9 else 1.0
    return top / ref


def votes_to_offsets(votes: np.ndarray, n: int) -> np.ndarray:
    """votes 下标 -> 偏移 k。"""
    return np.arange(len(votes)) - (n - 1)


# ---------------------------------------------------------------------------
# 1b. 变速感知: 按倍速比 r 做"斜带投票"
# ---------------------------------------------------------------------------
# 斜率候选: j ≈ slope * i + c, 即"B 的帧号相对 A 前进得多快"。
# slope = 1 是同步播放; slope = 1/r 表示 B 被快放 r 倍(A 的 r 秒内容只占 B 的 1 秒);
# slope = r 表示 B 被慢放。两组合起来覆盖 0.5x~2x 的常见变速。
SPEED_SLOPES = (
    1.0,
    2.0, 1.75, 1.5, 1.25,           # B 慢放
    0.5, 0.5714, 0.6667, 0.8,       # B 快放
)


def speed_votes(
    sim: np.ndarray,
    qa: np.ndarray,
    qb: np.ndarray,
    match_threshold: float,
    slopes: Sequence[float] = SPEED_SLOPES,
) -> List[Tuple[float, np.ndarray, np.ndarray]]:
    """对每个斜率 s 计算斜带投票。

    时间映射: A 的第 i 帧对应 B 的帧号 j ≈ s*i + c。
    返回 [(s, votes_c, c_values)], 其中 votes_c 与 c_values 一一对应,
    c 即"斜带截距"(以 B 的采样帧为单位)。
    """
    n, m = sim.shape
    results: List[Tuple[float, np.ndarray, np.ndarray]] = []
    if n == 0 or m == 0:
        return results
    wv = soft_vote_matrix(sim, qa, qb, match_threshold)
    c_all = np.arange(-(m - 1), n, dtype=np.int64)
    for s in slopes:
        if abs(s - 1.0) < 1e-9:
            votes = offset_votes(sim, qa, qb, match_threshold)
            results.append((1.0, votes, np.arange(-(n - 1), m, dtype=np.int64)))
            continue
        acc = np.zeros(c_all.size, dtype=np.float64)
        pos = s * np.arange(n)
        for i in range(n):
            j = np.rint(pos[i]).astype(np.int64) + c_all
            ok = (j >= 0) & (j < m)
            if ok.any():
                acc[ok] += wv[i, j[ok]]
        results.append((float(s), acc, c_all))
    return results


# 2. 段内最大匹配 & 判定
# ---------------------------------------------------------------------------
def _segment_score(sim: np.ndarray, i0: int, i1: int, j0: int, j1: int,
                   qa: np.ndarray, qb: np.ndarray, match_threshold: float) -> Tuple[float, float]:
    """返回 (段得分, 平均相似度)。段得分 = 匹配超量分 / 期望长度。"""
    block = sim[i0 : i1 + 1, j0 : j1 + 1]
    L = max(1, min(block.shape))
    sub = np.diagonal(block) if block.shape[0] == block.shape[1] else block[:L, :L].diagonal()
    q = np.sqrt(qa[i0 : i0 + L] * qb[j0 : j0 + L])
    excess = np.clip((sub - match_threshold) / (1.0 - match_threshold), 0.0, 1.0)
    score = float(np.sum(excess * q)) / float(max(1, sub.shape[0]))
    return score, float(np.mean(sub)) if sub.size else 0.0


def _runs_from_mask(mask: np.ndarray, merge_gap: int) -> List[Tuple[int, int]]:
    """把布尔序列的 True 段合并(允许间隔 merge_gap 个 False), 返回 (start, end) 列表。"""
    runs: List[Tuple[int, int]] = []
    start: Optional[int] = None
    last_true = -1
    for i, t in enumerate(mask):
        if t:
            if start is None:
                start = i
            last_true = i
        else:
            if start is not None and i - last_true > merge_gap:
                runs.append((start, last_true))
                start = None
    if start is not None:
        runs.append((start, last_true))
    return runs


def _dedupe(segs: List[Segment]) -> List[Segment]:
    segs = sorted(segs, key=lambda s: -s.score)
    kept: List[Segment] = []
    for s in segs:
        dup = False
        for t in kept:
            inter_a = min(s.a_end, t.a_end) - max(s.a_start, t.a_start) + 1
            inter_b = min(s.b_end, t.b_end) - max(s.b_start, t.b_start) + 1
            if inter_a > 0.5 * (s.a_end - s.a_start + 1) and inter_b > 0.5 * (t.b_end - t.b_start + 1):
                dup = True
                break
        if not dup:
            kept.append(s)
    return kept


# ---------------------------------------------------------------------------
# 3. LCSS (对插入/删除/局部抖动有噪声容忍) —— 返回匹配点对
# ---------------------------------------------------------------------------
def lcss_matches(
    sim: np.ndarray,
    qa: np.ndarray,
    qb: np.ndarray,
    region: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """在区域内做带权 LCSS, 返回 (a_idx, b_idx) 的最佳匹配点对数组。"""
    n, m = sim.shape
    if region is None:
        i0, i1, j0, j1 = 0, n - 1, 0, m - 1
    else:
        i0, i1, j0, j1 = region
    sub = sim[i0 : i1 + 1, j0 : j1 + 1]
    w = np.sqrt(np.outer(np.clip(qa[i0 : i1 + 1], 0, 1), np.clip(qb[j0 : j1 + 1], 0, 1)))
    flat = _lcss_dp(sub, w)
    pairs = np.argwhere(flat)
    if pairs.size == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    return pairs[:, 0] + i0, pairs[:, 1] + j0


def _lcss_dp(s: np.ndarray, w: np.ndarray) -> np.ndarray:
    """带权 LCSS, 返回 (n, m) 的布尔匹配位图 (numpy 向量化, 无第三方依赖)。"""
    n, m = s.shape
    if n == 0 or m == 0:
        return np.zeros((0, 0), dtype=bool)
    M = np.zeros((n + 1, m + 1), dtype=np.float64)
    for i in range(1, n + 1):
        prev = M[i - 1]  # 上一行 (已含前缀最大)
        cand = prev[:-1] + (s[i - 1] * w[i - 1])  # 匹配: 对角 + 权重
        up = prev[1:]
        M[i, 1:] = np.maximum(cand, up)
        np.maximum.accumulate(M[i], out=M[i])
    # 回溯
    mask = np.zeros((n, m), dtype=bool)
    i, j = n, m
    while i > 0 and j > 0:
        if M[i, j] == M[i - 1, j]:
            i -= 1
        elif M[i, j] == M[i, j - 1]:
            j -= 1
        else:
            mask[i - 1, j - 1] = True
            i -= 1
            j -= 1
    return mask


def infer_pattern(ai: np.ndarray, bi: np.ndarray) -> str:
    """根据匹配点对判断: 正常/倒放/变速。"""
    if ai.size < 4:
        return "normal"
    da = np.diff(ai.astype(np.float64))
    db = np.diff(bi.astype(np.float64))
    ratio = np.median(np.abs(db / np.where(da == 0, 1e-9, da)))
    # 相关系数判断方向
    if np.std(bi) > 0 and np.std(ai) > 0:
        r = float(np.corrcoef(ai, bi)[0, 1])
    else:
        r = 1.0
    if r < -0.5:
        return "reversed" if abs(ratio - 1.0) < 0.2 else "reversed_sped"
    if abs(ratio - 1.0) > 0.15:
        return "sped"
    return "normal"

def dtw_path(
    sim: np.ndarray,
    band: int = 12,
    region: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """带 Sakoe-Chiba 带宽的 DTW, 返回路径 (a_idx, b_idx)。

    递推:  D[i,j] = (1 - sim[i,j]) + min(D[i-1,j-1], D[i-1,j], D[i,j-1])
    - D[i-1,j-1]+1 : 同步前进
    - D[i-1,j]+1   : A 继续截帧, B 停在当前帧 (A 临时变慢 / B 有重复帧)
    - D[i,j-1]+1   : A 停在当前帧, B 继续截帧 (A 临时变快 / B 有删帧)
    带宽约束:  |(j0+j) - (i0+i)| <= band, 即"一对齐多"的总偏移不超过 band 帧,
               这正是快进/慢放所需的对齐自由度。起终点固定为区域的左下角与右上角。
    """
    n, m = sim.shape
    if region is None:
        i0, i1, j0, j1 = 0, n - 1, 0, m - 1
    else:
        i0, i1, j0, j1 = region
    s = np.asarray(sim[i0 : i1 + 1, j0 : j1 + 1], dtype=np.float64)
    nn, mm = s.shape
    if nn == 0 or mm == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    cost = 1.0 - s
    D = np.full((nn, mm), np.inf, dtype=np.float64)
    D[0, 0] = cost[0, 0]
    band = max(int(band), abs(mm - nn) + 1)
    for i in range(nn):
        d = (j0 - i0) - i
        lo = max(0, d - band)
        hi = min(mm, d + band + 1)
        if hi <= lo:
            continue
        up = np.full(hi - lo, np.inf)
        if i > 0:
            # (i-1, j) 依赖: 上方一行的有效列区间
            prev_d = d + 1
            p_lo = max(0, prev_d - band)
            p_hi = min(mm, prev_d + band + 1)
            a = max(lo, p_lo)
            if p_hi > a:
                up[a - lo : p_hi - lo] = D[i - 1, a:p_hi]
            # (i-1, j-1) 对角依赖: 上方一行的有效列区间左移一列
            a = max(lo + 1, p_lo + 1)
            if p_hi > a:
                seg = D[i - 1, a - 1 : p_hi - 1]
                up[a - lo : p_hi - lo] = np.minimum(up[a - lo : p_hi - lo], seg)
        D[i, lo:hi] = np.minimum(D[i, lo:hi], up)
        acc = np.minimum.accumulate(D[i, lo:hi])   # 行内左移一步是"免费"的
        D[i, lo:hi] = acc + cost[i, lo:hi]
    if not np.isfinite(D[nn - 1, mm - 1]):
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    # 回溯
    path = []
    i, j = nn - 1, mm - 1
    step = 0
    while True:
        path.append((i + i0, j + j0))
        if i == 0 and j == 0:
            break
        cur = D[i, j]
        tol = 1e-7
        if i > 0 and j > 0 and abs(D[i - 1, j - 1] + cost[i, j] - cur) < tol:
            i, j = i - 1, j - 1
        elif i > 0 and abs(D[i - 1, j] + cost[i, j] - cur) < tol:
            i -= 1
        elif j > 0 and abs(D[i, j - 1] + cost[i, j] - cur) < tol:
            j -= 1
        else:  # 数值兜底
            if i > 0:
                i -= 1
            else:
                j -= 1
        step += 1
        if step > nn + mm + 10:
            break
    arr = np.array(path[::-1], dtype=np.int64)
    return arr[:, 0], arr[:, 1]