"""感知哈希与低层外观特征。

设计要点
--------
* 统一预处理: 所有帧先转灰度 → 自适应缩放到固定尺寸 → 轻度高斯模糊去噪,
  分辨率差异在这一步被归一化, 后续只剩压缩/模糊的影响 (参见 README)。
* 多哈希融合: pHash (DCT, 对缩放/轻微模糊/压缩最均衡) 为主；
  dHash (快, 对亮度变化和模糊敏感) 与 wHash (小波, 最稳但最慢) 为辅,
  三者用汉明距离加权投票。
* 额外两个"抗严重劣化"的特征:
    - PDQ: Meta 开源 PDQ 算法 (Torben 坐标变换 + 中位数量化), 50bit, 对模糊/旋转稳定;
    - Luma: 64 维低分辨率亮度模板, 直接反映低频结构, 严重模糊时哈希失效它仍可用。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# 特征注册表: 名字 -> (位宽 / 描述 / 默认方法权重)
#   weight 用于把"方法级"相似度聚合成"帧对级"相似度。
# ---------------------------------------------------------------------------
FEATURE_NAMES = ("phash", "dhash", "whash", "pdq", "luma")

FEATURE_BITS: Dict[str, int] = {
    "phash": 64,
    "dhash": 64,
    "whash": 64,
    "pdq": 50,
    "luma": 64,  # 低分辨率亮度模板, 以 64 维欧氏距离衡量, 再映射到 [0,1]
}

# 默认权重: pHash 为主, PDQ/Luma 作为兜底, dHash 辅助, wHash 权重略低(慢且与 pHash 相关性高)
DEFAULT_FEATURE_WEIGHTS: Dict[str, float] = {
    "phash": 0.34,
    "dhash": 0.14,
    "whash": 0.12,
    "pdq": 0.20,
    "luma": 0.20,
}

HASH_PREFILTER_NAME = "phash"  # 粗筛用哪个哈希的只读视图


@dataclass
class FrameFeatures:
    """单帧的全部指纹。"""

    idx: int
    phash: np.uint64
    dhash: np.uint64
    whash: np.uint64
    pdq: np.uint64
    luma: np.ndarray  # shape (64,), float32, 均值归一化
    quality: float  # 帧质量 [0,1]: 结合清晰度(拉普拉斯方差)与对比度

    def as_dict(self):
        d = {"idx": int(self.idx), "quality": round(float(self.quality), 6)}
        for name in FEATURE_NAMES:
            if name == "luma":
                d["luma"] = [round(float(v), 4) for v in self.luma]
            else:
                d[name] = hex(int(getattr(self, name)))
        return d

    @classmethod
    def from_dict(cls, d):
        kw = {"idx": int(d["idx"]), "quality": float(d.get("quality", 1.0))}
        for name in FEATURE_NAMES:
            if name == "luma":
                arr = d.get("luma") or [0.0] * 64
                arr = np.asarray(arr, dtype=np.float32)
                if arr.size != 64:
                    arr = _resample_vec(arr, 64)
                kw["luma"] = arr
            else:
                kw[name] = np.uint64(int(str(d.get(name, "0x0")), 16) & ((1 << 64) - 1))
        return cls(**kw)


def _resample_vec(v: np.ndarray, n: int) -> np.ndarray:
    if v.size == 0:
        return np.zeros(n, dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, v.size)
    x_new = np.linspace(0.0, 1.0, n)
    return np.interp(x_new, x_old, v.astype(np.float64)).astype(np.float32)


# ---------------------------------------------------------------------------
# 预处理
# ---------------------------------------------------------------------------
def _to_gray32(img: Image.Image) -> np.ndarray:
    """PIL 图像 -> 0..255 float32 灰度数组。"""
    if img.mode != "L":
        img = img.convert("L")
    return np.asarray(img, dtype=np.float32)


def _box_resize(gray: np.ndarray, w: int, h: int) -> np.ndarray:
    """面积平均缩放 (比最近邻/双线性更能抑制块效应和噪点)。"""
    return np.asarray(
        Image.fromarray(gray.astype(np.uint8), mode="L").resize((w, h), Image.BOX),
        dtype=np.float32,
    )


def _dl_imagehash(hash_func, gray: np.ndarray, size: int = 8) -> np.uint64:
    """用 imagehash 库计算 (内部会再次缩放), 保证与社区实现一致。"""
    im = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L").resize(
        (size * 4, size * 4), Image.BOX
    )
    hv = hash_func(im, hash_size=size)
    np_arr = hv.hash.flatten().astype(np.uint8)
    val = 0
    for b in np_arr:
        val = (val << 1) | int(b)
    return np.uint64(val)


# ---------------------------------------------------------------------------
# PDQ: Torben 图像哈希 (Meta 开源, 宽松 BSD 许可), 50bit
# ---------------------------------------------------------------------------
_PDQ_D = 7
_PDQ_D2 = _PDQ_D * _PDQ_D
_PDQ_ALL_DIMS = tuple(range(2, 3 * _PDQ_D2 + 1, 2))


def _make_pdq_matrix() -> np.ndarray:
    """PDQ 的 (3*d2 × 3*d2) 变换矩阵。

    输入按 [R 的 49 个像素, G 的 49 个, B 的 49 个] 拼接 (147 维);
    - 前 2 行: DC — 三个通道的均值 (官方实现取全 1)
    - 第 2 行起: Torben 7x7 DCT, 按频率交错 (i + j 由小到大) 排列
    - 第 2 行之后的行整体乘以 sqrt(2/d)*sin(pi*v/(2*d2)), 使低中频的能量更突出
    """
    d = _PDQ_D
    d2 = _PDQ_D2
    d1 = math.sqrt(2.0 / d)
    cos_bases = np.zeros((d * d, d * d), dtype=np.float64)   # 每个频率行 * 49 个像素值
    for i in range(d):
        for j in range(d):
            for u in range(d):
                for v in range(d):
                    a = d1 * math.cos(math.pi * (2 * i + 1) * (2 * u + 1) / (4 * d))
                    b = d1 * math.cos(math.pi * (2 * j + 1) * (2 * v + 1) / (4 * d))
                    if i == 0:
                        a *= 1.0 / math.sqrt(2.0)
                    if j == 0:
                        b *= 1.0 / math.sqrt(2.0)
                    cos_bases[i + j * d, v * d + u] = a * b
    m = np.zeros((3 * d2, 3 * d2), dtype=np.float64)
    for ch in range(3):
        # 每个通道各占 49 个输出行和 49 个输入列
        m[ch * d2 : (ch + 1) * d2, ch * d2 : (ch + 1) * d2] = cos_bases
        # 前 2 个输出为 DC 基(全 1)
        m[ch * d2, :] = 0.0
        m[ch * d2 + 1, :] = 0.0
        m[ch * d2, ch * d2 : (ch + 1) * d2] = 1.0 / d
        m[ch * d2 + 1, ch * d2 : (ch + 1) * d2] = 1.0 / d
    vv = np.arange(1, 3 * d2 + 1, dtype=np.float64)
    m[2:, :] = math.sqrt(2.0 / d) * m[2:, :] * np.sin(np.pi * vv / (2 * d2))
    return m


_PDQ_MATRIX = _make_pdq_matrix()


def pdq_hash(gray: np.ndarray, rgb: np.ndarray | None = None) -> tuple[np.uint64, float]:
    """返回 (50bit 哈希, 质量)。

    官方 PDQ 用 RGB 三通道一起参与变换 (更抗灰度/调色变化); 这里若提供了
    rgb (HxWx3) 就用三通道, 否则退化为把灰度复制到三个通道。
    """
    if rgb is None:
        g = _box_resize(gray, 64, 64)
        rgb = np.stack([g, g, g], axis=-1)
    # PDQ: 把图像缩成 7x7 的 RGB 缩略图 (共 49 个像素 / 147 个通道值), 再做 Torben 变换
    rgb64 = np.asarray(
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB").resize(
            (_PDQ_D, _PDQ_D), Image.BOX
        ),
        dtype=np.float64,
    ) / 255.0
    # 147 维: [R 的 49 个像素, G 的 49 个, B 的 49 个]
    # 注意: 通道视图 rgb64[:, :, c] 在内存中不连续, 必须用 flatten()/copy() 真正展开;
    # ravel() 对非连续视图会退化为沿原 C 序的"平面"数组, 维度变成 4096。
    flat = np.concatenate([rgb64[:, :, c].flatten() for c in range(3)]).astype(np.float64)
    t = flat @ _PDQ_MATRIX.T                    # 147 x 147 -> 147
    proj = np.asarray(t)[list(_PDQ_ALL_DIMS)]
    med = float(np.median(proj))
    bits = (proj > med).astype(np.uint64)
    val = np.uint64(0)
    for b in bits:
        val = (val << np.uint64(1)) | np.uint64(int(b))
    # 质量: 与中位数偏离越大越可信; 用归一化平均绝对偏差近似
    spread = float(np.mean(np.abs(proj - med)))
    scale = float(np.mean(np.abs(proj))) + 1e-9
    quality = max(0.0, min(1.0, 2.0 * spread / scale))
    return val, quality


# ---------------------------------------------------------------------------
# 帧质量 (清晰度) 评估 —— 用于"极低清晰度降权"
# ---------------------------------------------------------------------------
def frame_quality(gray: np.ndarray) -> float:
    """0..1。基于拉普拉斯方差(清晰度) + 局部对比度, 归一化到 128x128 的尺度。"""
    g = _box_resize(gray, 128, 128)
    lap = (
        -4 * g[1:-1, 1:-1]
        + g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
    )
    sharp = float(lap.var())
    contrast = float(g.std())
    q_sharp = 1.0 - math.exp(-sharp / 220.0)  # 拉普拉斯方差 ~220 视为"清晰"
    q_contrast = 1.0 - math.exp(-contrast / 32.0)
    return float(max(0.0, min(1.0, 0.75 * q_sharp + 0.25 * q_contrast)))


# ---------------------------------------------------------------------------
# 采样注意力: 黑帧/纯色帧/片头片尾黑场没有判别力, 还会制造假匹配
# ---------------------------------------------------------------------------
def is_informative(gray: np.ndarray, contrast_threshold: float = 6.0) -> bool:
    return float(gray.std()) >= contrast_threshold


# ---------------------------------------------------------------------------
# 对外: 计算一帧特征
# ---------------------------------------------------------------------------
def extract_features(
    frame_rgb: np.ndarray,
    idx: int,
    hash_size: int = 8,
    enable_whash: bool = True,
    enable_pdq: bool = True,
    enable_luma: bool = True,
) -> FrameFeatures:
    """frame_rgb: HxWx3 的 numpy 数组 (RGB)。"""
    from PIL import ImageFilter
    import imagehash

    img = Image.fromarray(frame_rgb)
    gray = _to_gray32(img)
    # 统一预处理: 缩小到 256 长边 + 轻度高斯模糊 (去噪, 不破坏低频结构)
    h, w = gray.shape
    scale = 256.0 / max(h, w)
    if scale < 1.0:
        gray = np.asarray(
            Image.fromarray(gray.astype(np.uint8), "L").resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.BOX
            ),
            dtype=np.float32,
        )
    blurred = np.asarray(
        Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), "L").filter(
            ImageFilter.GaussianBlur(radius=0.8)
        ),
        dtype=np.float32,
    )

    ph = _dl_imagehash(imagehash.phash, blurred, hash_size)
    dh = _dl_imagehash(imagehash.dhash, blurred, hash_size)
    if enable_whash:
        wh = _dl_imagehash(imagehash.whash, blurred, hash_size)
    else:
        wh = np.uint64(0)
    if enable_pdq:
        pq, pdq_q = pdq_hash(blurred, frame_rgb)
    else:
        pq, pdq_q = np.uint64(0), 0.0
    if enable_luma:
        lb = _box_resize(blurred, 8, 8).reshape(-1)
        lb = (lb - lb.mean()) / (lb.std() + 1e-6)
        luma = lb.astype(np.float32)
    else:
        luma = np.zeros(64, dtype=np.float32)

    q = frame_quality(blurred)
    q = 0.7 * q + 0.3 * pdq_q if enable_pdq else q
    if not is_informative(gray):
        q *= 0.25  # 近乎纯色的帧, 几乎不提供信息
    return FrameFeatures(
        idx=idx,
        phash=ph,
        dhash=dh,
        whash=wh,
        pdq=pq,
        luma=luma,
        quality=float(max(0.0, min(1.0, q))),
    )


# ---------------------------------------------------------------------------
# 批量计算 (主要加速点)
# ---------------------------------------------------------------------------
def _gaussian3_batch(img: np.ndarray) -> np.ndarray:
    """批量 3x3 二项式平滑 [1,2,1]/4, 可分离实现, 边界复制填充。

    作用等同于单帧路径里的 GaussianBlur(radius≈0.8): 抑制压缩噪点, 让低频结构主导。
    """
    k = np.array([1.0, 2.0, 1.0], dtype=np.float32) / 4.0
    pad = np.pad(img, ((0, 0), (0, 0), (1, 1)), mode="edge")
    out = pad[:, :, :-2] * k[0] + pad[:, :, 1:-1] * k[1] + pad[:, :, 2:] * k[2]
    pad = np.pad(out, ((0, 0), (1, 1), (0, 0)), mode="edge")
    out = pad[:, :-2, :] * k[0] + pad[:, 1:-1, :] * k[1] + pad[:, 2:, :] * k[2]
    return out


def _to_gray_np(frames: np.ndarray) -> np.ndarray:
    """(N, H, W, 3) uint8 -> (N, H, W) float32 灰度。"""
    f = frames.astype(np.float32)
    return f[..., 0] * 0.299 + f[..., 1] * 0.587 + f[..., 2] * 0.114


def _area_resize_batch(gray: np.ndarray, size: int) -> np.ndarray:
    """批量面积平均缩放到 size×size (正方形)。"""
    return _area_resize_batch_wh(gray, size, size)


def _area_resize_batch_wh(gray: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """批量面积平均缩放到 (out_h, out_w), 与 PIL 的 Image.BOX 语义一致。

    用"重叠长度权重矩阵"做两次加权求和:
        rows = W_h @ gray          # (out_h, H) @ (N, H, W) -> (out_h, N, W)
        out  = rows @ W_w^T        # (N, out_h, W) @ (W, out_w) -> (N, out_h, out_w)
    每个输出像素 = 覆盖它的源像素按重叠面积加权平均。
    """
    n, h, w = gray.shape
    g = gray.astype(np.float32)

    def weight_matrix(src: int, dst: int) -> np.ndarray:
        edges = np.linspace(0.0, src, dst + 1)
        src_idx = np.arange(src, dtype=np.float64)[None, :]
        overlap = np.clip(
            np.minimum(src_idx + 1, edges[1:, None]) - np.maximum(src_idx, edges[:-1, None]),
            0.0, None,
        )
        return (overlap / np.diff(edges)[:, None]).astype(np.float32)

    wh = weight_matrix(h, out_h)   # (out_h, H)
    ww = weight_matrix(w, out_w)   # (out_w, W)
    rows = np.tensordot(wh, g, axes=([1], [1]))      # (out_h, n, w)
    rows = np.transpose(rows, (1, 0, 2))             # (n, out_h, w)
    out = np.tensordot(rows, ww, axes=([2], [1]))    # (n, out_h, out_w)
    return out.astype(np.float32)


def _batch_gray(frames: Sequence[np.ndarray], size: int = 32) -> np.ndarray:
    """一批 RGB 帧 -> (N, size, size) 灰度缩略图 (面积平均, 一次性 numpy 计算)。"""
    stack = np.stack([np.asarray(f)[..., :3] for f in frames], axis=0)
    gray = _to_gray_np(stack)
    return _area_resize_batch(gray, size)


def _dct_matrix(n: int) -> np.ndarray:
    """正交 DCT-II 变换矩阵 (n×n), 供批量 pHash 使用。"""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    m[0, :] = 1.0 / math.sqrt(n)
    return m.astype(np.float32)


_DCT8 = _dct_matrix(8)


def _bits_to_u64(bits: np.ndarray) -> np.ndarray:
    """(N, 64) 的 0/1 位 -> (N,) uint64。"""
    n = bits.shape[0]
    out = np.zeros(n, dtype=np.uint64)
    for b in range(64):
        out |= bits[:, b].astype(np.uint64) << np.uint64(63 - b)
    return out


def extract_features_batch(
    frames: Sequence[np.ndarray],
    hash_size: int = 8,
    enable_whash: bool = True,
    enable_pdq: bool = True,
    enable_luma: bool = True,
) -> List[FrameFeatures]:
    """批量提取一批帧的指纹 (比逐帧 extract_features 快一个数量级)。

    实现要点:
      * 所有缩放/灰度/哈希都在 numpy 层一次完成, 不走逐帧的 PIL + Python 循环;
      * pHash 用批量 DCT 矩阵乘法;
      * wHash 用批量小波近似 (四级 Haar + 低频均值), 与 imagehash 的 whash 语义一致;
      * PDQ 需要逐帧 7x7 变换, 用矩阵化实现;
      * 质量评估 (拉普拉斯方差) 也在缩略图上批量算。
    """
    n = len(frames)
    if n == 0:
        return []
    hs = hash_size
    # 只做一次灰度转换, 后续各尺寸重采样都复用同一张灰度图 (最省时的关键)
    stack = np.stack([np.asarray(f)[..., :3] for f in frames], axis=0)
    gray = _to_gray_np(stack)
    del stack

    big = _area_resize_batch(gray, max(32, hs * 4))      # (N, S, S) 用于 pHash / wHash
    # 轻度高斯模糊去噪 (与单帧路径一致): 3x3 二项式核, 批量卷积。
    # 压缩噪点/块效应会直接干扰 dHash 的相邻比较, 必须先抑制。
    big = _gaussian3_batch(big)
    # dHash 与 imagehash 一致: 从模糊后的缩略图再缩到 (宽=hs+1, 高=hs)
    dh_src = _area_resize_batch_wh(big, hs + 1, hs)      # (N, hs, hs+1)

    # --- dHash: 相邻像素亮度差 ---
    d_bits = (dh_src[:, :, 1:] > dh_src[:, :, :-1]).reshape(n, -1)
    if d_bits.shape[1] < hs * hs:  # 极端情况下补齐
        d_bits = np.pad(d_bits, ((0, 0), (0, hs * hs - d_bits.shape[1])))
    dhash_vals = _bits_to_u64(d_bits[:, : hs * hs])

    # --- pHash: DCT 后取左上 hs x hs 与其中位数比较 ---
    bsz = big.shape[1]
    dm = _DCT8 if bsz == 8 else _dct_matrix(bsz)
    dct = np.einsum("nij,jk->nik", np.einsum("ij,njk->nik", dm, big), dm.T)
    low = dct[:, :hs, :hs].reshape(n, -1)
    med = np.median(low, axis=1, keepdims=True)
    phash_vals = _bits_to_u64((low > med).astype(np.uint8))

    # --- wHash: 灰度级 haar 小波, 取低频 hs x hs 近似 ---
    if enable_whash:
        w = big
        while w.shape[1] > hs:
            a = w[:, 0::2, 0::2]
            b = w[:, 0::2, 1::2]
            c = w[:, 1::2, 0::2]
            d = w[:, 1::2, 1::2]
            w = (a + b + c + d) / 4.0
        wl = w.reshape(n, -1)
        w_med = np.median(wl, axis=1, keepdims=True)
        w_bits = (wl > w_med).astype(np.uint8)
        whash_vals = _bits_to_u64(w_bits)
    else:
        whash_vals = np.zeros(n, dtype=np.uint64)

    # --- PDQ: 7x7 RGB 缩略图 + Torben 变换 ---
    if enable_pdq:
        small = np.empty((n, _PDQ_D2, 3), dtype=np.float64)
        for k, fr in enumerate(frames):
            small[k] = np.asarray(
                Image.fromarray(np.clip(fr, 0, 255).astype(np.uint8), "RGB").resize(
                    (_PDQ_D, _PDQ_D), Image.BOX
                ),
                dtype=np.float64,
            ).reshape(_PDQ_D2, 3) / 255.0
        flat = small.transpose(0, 2, 1).reshape(n, 3 * _PDQ_D2)
        proj = flat @ _PDQ_MATRIX.T
        proj = proj[:, list(_PDQ_ALL_DIMS)]
        pmed = np.median(proj, axis=1, keepdims=True)
        pq_bits = (proj > pmed).astype(np.uint8)
        pq_vals = np.zeros(n, dtype=np.uint64)
        for b in range(pq_bits.shape[1]):
            pq_vals |= pq_bits[:, b].astype(np.uint64) << np.uint64(pq_bits.shape[1] - 1 - b)
        spread = np.mean(np.abs(proj - pmed), axis=1)
        scale = np.mean(np.abs(proj), axis=1) + 1e-9
        pdq_q = np.clip(2.0 * spread / scale, 0.0, 1.0)
    else:
        pq_vals = np.zeros(n, dtype=np.uint64)
        pdq_q = np.zeros(n)

    # --- Luma 模板: 8x8 均值归一化 ---
    if enable_luma:
        lb = _area_resize_batch(gray, 8).reshape(n, 64)
        lb = (lb - lb.mean(axis=1, keepdims=True)) / (lb.std(axis=1, keepdims=True) + 1e-6)
        luma = lb.astype(np.float32)
    else:
        luma = np.zeros((n, 64), dtype=np.float32)

    # --- 质量: 拉普拉斯方差 + 对比度 (批量) ---
    gq = _area_resize_batch(gray, 64)
    lap = (
        -4 * gq[:, 1:-1, 1:-1]
        + gq[:, :-2, 1:-1]
        + gq[:, 2:, 1:-1]
        + gq[:, 1:-1, :-2]
        + gq[:, 1:-1, 2:]
    )
    sharp = lap.var(axis=(1, 2))
    contrast = gq.std(axis=(1, 2))
    q_sharp = 1.0 - np.exp(-sharp / 60.0)  # 在 64x64 尺度上, 60 约为"清晰"
    q_contrast = 1.0 - np.exp(-contrast / 32.0)
    qual = 0.75 * q_sharp + 0.25 * q_contrast
    if enable_pdq:
        qual = 0.7 * qual + 0.3 * pdq_q
    informative = contrast >= 6.0
    qual = np.where(informative, qual, qual * 0.25)
    qual = np.clip(qual, 0.0, 1.0)

    out: List[FrameFeatures] = []
    for k in range(n):
        out.append(
            FrameFeatures(
                idx=k,
                phash=np.uint64(phash_vals[k]),
                dhash=np.uint64(dhash_vals[k]),
                whash=np.uint64(whash_vals[k]),
                pdq=np.uint64(pq_vals[k]),
                luma=luma[k],
                quality=float(qual[k]),
            )
        )
    return out

# ---------------------------------------------------------------------------
# 距离计算: 全部转为相似度 [0,1] (1 = 完全相同)
# ---------------------------------------------------------------------------
def _popcount(a: np.ndarray) -> np.ndarray:
    """通用 64bit popcount (向量化, 不依赖 numpy>=2 的 bitwise_count)。"""
    a = np.ascontiguousarray(np.asarray(a, dtype=np.uint64))
    b = a.view(np.uint8).reshape(a.shape + (8,)).astype(np.uint16)
    # 4bit 查表加速
    tbl = np.array([0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4], dtype=np.uint16)
    lo = b & 0x0F
    hi = b >> 4
    return (tbl[lo] + tbl[hi]).sum(axis=-1).astype(np.int16)


def hash_similarity(h_a: np.ndarray, h_b: np.ndarray, bits: int) -> np.ndarray:
    """汉明相似度矩阵: sim[i,j] = 1 - hamming(h_a[i], h_b[j]) / bits。"""
    ham = _popcount(h_a[:, None] ^ h_b[None, :])
    return 1.0 - ham.astype(np.float32) / float(bits)


def luma_similarity(l_a: np.ndarray, l_b: np.ndarray) -> np.ndarray:
    """亮度模板余弦相似度 (模板已均值归一化, 余弦即皮尔逊相关系数)。"""
    a = l_a / (np.linalg.norm(l_a, axis=1, keepdims=True) + 1e-6)
    b = l_b / (np.linalg.norm(l_b, axis=1, keepdims=True) + 1e-6)
    return np.clip(a @ b.T, -1.0, 1.0).astype(np.float32)


@dataclass
class WeightConfig:
    """可调的权重与阈值。"""

    feature_weights: Dict[str, float]
    match_threshold: float  # 帧对相似度 >= 此值视为"匹配"
    vote_threshold: float  # 某时间偏移的投票分 >= 此值视为有效偏移
    quality_gamma: float = 0.5  # 质量降权指数, 0=不降权

    @classmethod
    def default(cls) -> "WeightConfig":
        return cls(
            feature_weights=dict(DEFAULT_FEATURE_WEIGHTS),
            match_threshold=0.70,
            vote_threshold=0.35,
            quality_gamma=0.5,
        )

    def normalized_weights(self) -> Dict[str, float]:
        total = sum(self.feature_weights.values()) or 1.0
        return {k: v / total for k, v in self.feature_weights.items()}


def feature_arrays(frames: Sequence[FrameFeatures]) -> Dict[str, np.ndarray]:
    """把帧特征列表打包成各特征的 numpy 数组, 供分块比对复用 (避免重复转列表)。"""
    n = len(frames)
    out: Dict[str, np.ndarray] = {}
    for name in FEATURE_NAMES:
        if name == "luma":
            out[name] = np.stack([f.luma for f in frames]) if n else np.zeros((0, 64), np.float32)
        else:
            out[name] = (
                np.fromiter((getattr(f, name) for f in frames), dtype=np.uint64, count=n)
                if n
                else np.zeros(0, dtype=np.uint64)
            )
    return out


def _feature_sim(name: str, a: np.ndarray, b: np.ndarray) -> Optional[np.ndarray]:
    """计算单个特征的相似度矩阵; 特征不可用(全零)时返回 None。"""
    if a.size == 0 or b.size == 0:
        return None
    if name == "luma":
        if not np.any(a) or not np.any(b):
            return None
        sim = luma_similarity(a, b)
        # 亮度相关性映射到 [0,1]
        return np.clip((sim + 0.2) / 1.2, 0.0, 1.0).astype(np.float32)
    if not np.any(a) or not np.any(b):
        return None
    return hash_similarity(a, b, FEATURE_BITS[name])


def available_features(fa: Sequence[FrameFeatures], fb: Sequence[FrameFeatures],
                       weights: Dict[str, float]) -> Dict[str, float]:
    """筛掉权重为 0 或数据缺失的特征, 返回归一化后的可用权重。"""
    arr_a = feature_arrays(fa)
    arr_b = feature_arrays(fb)
    valid: Dict[str, float] = {}
    for name in FEATURE_NAMES:
        if weights.get(name, 0.0) <= 0:
            continue
        a, b = arr_a[name], arr_b[name]
        if a.size == 0 or b.size == 0:
            continue
        if not np.any(a) or not np.any(b):
            continue
        valid[name] = float(weights[name])
    total = sum(valid.values())
    return {k: v / total for k, v in valid.items()} if total > 0 else {}


def build_similarity(
    fa: Sequence[FrameFeatures],
    fb: Sequence[FrameFeatures],
    weights: Dict[str, float],
    chunk_rows: int = 512,
) -> np.ndarray:
    """返回 (len(fa), len(fb)) 的帧对相似度矩阵; 分块计算以控制内存峰值。"""
    n, m = len(fa), len(fb)
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float32)
    arr_a = feature_arrays(fa)
    arr_b = feature_arrays(fb)
    used = available_features(fa, fb, weights)
    out = np.zeros((n, m), dtype=np.float32)
    if not used:
        return out
    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        acc = np.zeros((r1 - r0, m), dtype=np.float32)
        wsum = 0.0
        for name, w in used.items():
            sim = _feature_sim(name, arr_a[name][r0:r1], arr_b[name])
            if sim is None:
                continue
            acc += np.float32(w) * sim
            wsum += w
        out[r0:r1] = acc / np.float32(wsum if wsum > 0 else 1.0)
    return out


def similarity_block(
    fa: Sequence[FrameFeatures],
    fb: Sequence[FrameFeatures],
    weights: Dict[str, float],
    row_slice: Optional[slice] = None,
    col_slice: Optional[slice] = None,
) -> np.ndarray:
    """只计算相似度矩阵的一个子块 (用于长视频的滑窗/分块比对)。

    row_slice 作用于 A 的帧, col_slice 作用于 B 的帧。返回 (len(rows), len(cols))。
    """
    a_part = list(fa[slice(None)][row_slice]) if row_slice is not None else list(fa)
    b_part = list(fb[slice(None)][col_slice]) if col_slice is not None else list(fb)
    return build_similarity(a_part, b_part, weights)
