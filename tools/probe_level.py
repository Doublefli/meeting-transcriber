"""探针：音量差异对声纹可分性的影响（只读）。

假设：这台麦的 AGC/降噪把不同距离的声音压成了「不同音量 + 不同音色」，
低音量段的 embedding 被噪声底噪主导 → 可分性被拖垮。
验证：同一批段，比「原始」和「按峰值归一化后」的可分性；再看按音量分组的差距。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common  # noqa: E402
from diag import load_manifest, read_wav
from mt.config import Config
from mt.speakers import SpeakerTracker, kmeans2, split_stats

folder = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") \
    else _common.rec_session("20261130-144822")
rows = load_manifest(folder)
cfg = Config()
t = SpeakerTracker(cfg, "local")


def norm_peak(a: np.ndarray) -> np.ndarray:
    p = float(np.max(np.abs(a))) or 1.0
    return a / p * 0.9


items = []
for r in rows:
    p = folder / (r.get("file") or "")
    if not p.is_file():
        continue
    a = read_wav(p)
    if a.size < 16000 * 0.4:
        continue
    peak = float(np.max(np.abs(a)))
    rms = float(np.sqrt(np.mean(a ** 2)))
    items.append({"r": r, "a": a, "peak": peak, "rms": rms,
                  "v": t.embed(a), "vn": t.embed(norm_peak(a))})

print(f"{len(items)} 段\n")
print(f"{'#':>2} {'时间':>8} {'时长':>5} {'peak':>6} {'RMS':>6} {'组':>2}  文本")
V = np.stack([i["v"] for i in items])
Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
grp = kmeans2(Vn)
for k, it in enumerate(items):
    print(f"{k+1:>2} {float(it['r']['start']):>8.2f} {float(it['r']['dur']):>5.2f} "
          f"{it['peak']:>6.3f} {it['rms']:>6.3f} {grp[k]:>2}  {str(it['r'].get('text',''))[:36]}")

print("\n=== 可分性对比 ===")
for tag, key in (("原始", "v"), ("峰值归一化", "vn")):
    VV = np.stack([i[key] for i in items])
    gap, na, nb = split_stats(VV)
    print(f"  全部 {len(items)} 段 · {tag}: gap {gap:.3f}（{na}/{nb}）")

for thr in (0.03, 0.05, 0.08):
    keep = [i for i in items if i["peak"] >= thr]
    if len(keep) < 6:
        continue
    for tag, key in (("原始", "v"), ("归一化", "vn")):
        VV = np.stack([i[key] for i in keep])
        gap, na, nb = split_stats(VV)
        print(f"  只取 peak≥{thr} 的 {len(keep)} 段 · {tag}: gap {gap:.3f}（{na}/{nb}）")

# 静音段有多「空」：峰值越低，声纹里噪声占比越高
print("\n=== 音量与本簇质心相似度 ===")
c = t.centroid_of(1)
if c is not None:
    lo = [i for i in items if i["peak"] < 0.05]
    hi = [i for i in items if i["peak"] >= 0.05]
    for tag, group in (("peak<0.05", lo), ("peak≥0.05", hi)):
        if not group:
            continue
        sims = [float(np.dot(i["v"], c)) for i in group]
        print(f"  {tag}: {len(group)} 段，跟质心余弦 中位 {np.median(sims):.2f} "
              f"最低 {min(sims):.2f} 最高 {max(sims):.2f}")
