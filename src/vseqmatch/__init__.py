"""VidSeqMatch —— 部分视频拷贝检测 (Partial Video Copy Detection, PVCD)。

流水线:
    抽帧采样 → 统一预处理 → 感知哈希指纹 (pHash/dHash/wHash/PDQ/Luma模板)
    → 时间偏移投票 → 精定位 (LCSS / DTW + 质量加权汉明距离) → 判定与报告
"""

__version__ = "1.0.0"
__all__ = ["__version__"]
