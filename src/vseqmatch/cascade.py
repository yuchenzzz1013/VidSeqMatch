"""两阶段级联比对: 粗筛 + 精查。

为什么需要粗筛
--------------
查重里绝大多数配对毫无关系。对每对都做完整 O(n·m) 相似度矩阵 + 偏移投票 +
精对齐, 1 小时视频之间要 3~30 秒; 一个 50 文件的文件夹就有 1225 对, 光比对是小时级。

阶段 1 (粗筛, 低帧率 + 单特征矩阵):
    · 低频采样 (默认 1 帧/秒, 是精查的一半);
    · **只算 pHash 一个特征**的汉明相似度矩阵 (稠密 uint8, 内存小、算得快);
    · 判定: 双向"最近邻高分帧"的覆盖率 —— 无关视频也会有零星相似帧,
      但不会出现"大量帧在同一个时间偏移上成段匹配"; 这里用覆盖率做便宜的近似,
      真正的时序校验交给阶段 2。

阶段 2 (精查, 全帧率):
    · 只有粗筛判为候选的配对才进入; 用全部特征做偏移投票 + LCSS/DTW 精定位。

相比"整帧哈希折叠成键"的 LSH 方案, 本方案对**降分辨率/压缩**更稳:
    pHash 的汉明距离对这类劣化是渐变的, 而折叠成键是"全有或全无"。
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from .hashing import FEATURE_BITS, FrameFeatures, hash_similarity

# 粗筛默认参数 —— 依据 E 盘真实视频校准:
#   真重叠配对(同一主播的两段录制): 汉明<=16 时 A 侧覆盖 99.1%, B 侧 74.8%
#   无关配对(最坏情况, 同类型内容): 汉明<=16 时覆盖仅 7.4%; 汉明<=20 时飙到 70.5%
# 因此 16 是"真重叠与无关"的最佳切分点, 20 会大量误放。
DEFAULT_COARSE_FPS = 1.0          # 粗筛采样帧率 (精查的一半)
DEFAULT_COARSE_HAMMING = 16       # pHash 汉明距离 <= 该值视为"相似帧"
DEFAULT_COARSE_COVERAGE = 0.25    # 至少 25% 的帧能找到相似帧才进入精查


def phash_matrix(a: Sequence[FrameFeatures], b: Sequence[FrameFeatures]) -> np.ndarray:
    """只算 pHash 的相似度矩阵 (float32, 值域 [0,1])。"""
    pa = np.fromiter((f.phash for f in a), dtype=np.uint64, count=len(a))
    pb = np.fromiter((f.phash for f in b), dtype=np.uint64, count=len(b))
    return hash_similarity(pa, pb, FEATURE_BITS["phash"])


def coarse_score(
    a: Sequence[FrameFeatures],
    b: Sequence[FrameFeatures],
    hamming_tol: int = DEFAULT_COARSE_HAMMING,
) -> Tuple[float, float, float]:
    """快速估计两个视频的相关性, 返回 (覆盖率, A侧覆盖率, B侧覆盖率)。

    覆盖率 = 存在(至少一帧)相似对应帧的比例。对"短片段 vs 长视频",
    短的一边大部分帧被覆盖即算相关, 所以判定用 max 而不是 min:
    长视频里只要有一小段是拷贝, 它的覆盖率天然很低, 不能因此否定整个配对。
    """
    if not a or not b:
        return 0.0, 0.0, 0.0
    sim = phash_matrix(a, b)
    thr = 1.0 - hamming_tol / float(FEATURE_BITS["phash"])
    cov_a = float((sim.max(axis=1) >= thr).mean())
    cov_b = float((sim.max(axis=0) >= thr).mean())
    return max(cov_a, cov_b), cov_a, cov_b


def passes_coarse(cov_a: float, cov_b: float, min_coverage: float = DEFAULT_COARSE_COVERAGE) -> bool:
    """粗筛判定: 任意一边有足够比例的帧能找到相似帧, 就进入精查。

    这是"宁可放过、不可错杀"的漏检保守策略 —— 粗筛只负责廉价地排除
    明显无关的配对, 最终是否有重叠仍由阶段 2 的时序投票严格判定。
    短片段 / 长视频里的小拷贝, 在粗筛阶段往往只有一边覆盖率高, 因此用 max。
    """
    return max(cov_a, cov_b) >= min_coverage
