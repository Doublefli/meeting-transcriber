"""探针：用基频（F0）看这批录音里有没有两个明显不同的音高。

声纹 embedding 在这台麦上塌缩（同人 0.50、不同人 0.25），但它本质上依赖音色的
细粒度频谱包络，被降噪/AGC 毁了。基频是另一条独立线索：不同人嗓子的振动频率
差别往往比音色差别更抗降噪 —— 尤其是男/女、或者成人/小孩。

做法：自相关找周期，带倍频纠正（上一轮踩过：213Hz 误判成 106Hz）。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common  # noqa: E402
from diag import load_manifest, read_wav
from mt.vad import SR

# 默认看 2026-11-30 那批双人录音；用 --rec 或 MT_REC 换
SNAP = _common.rec_session("20261130-144822")


def f0_of(a: np.ndarray, fmin=70.0, fmax=400.0) -> float:
    """整段的中位基频。逐 40ms 帧算，只保留浊音帧。"""
    win, hop = int(0.04 * SR), int(0.02 * SR)
    lo, hi = int(SR / fmax), int(SR / fmin)
    vals = []
    for i in range(0, max(1, a.size - win), hop):
        x = a[i : i + win]
        if x.size < win:
            break
        x = x - x.mean()
        if np.sqrt(np.mean(x ** 2)) < 0.003:
            continue
        r = np.correlate(x, x, "full")[win - 1 :]
        if r[0] <= 0:
            continue
        r = r / r[0]
        seg = r[lo:hi]
        if not seg.size:
            continue
        lag = int(np.argmax(seg)) + lo
        peak = float(r[lag])
        # 倍频纠正：lag 的整数倍如果也有接近的峰，取最短的那个真周期
        for mult in (2, 3):
            m = lag // mult
            if m >= lo and float(r[m]) > 0.85 * peak:
                lag, peak = m, float(r[m])
        if peak < 0.3:      # 清音/噪声
            continue
        vals.append(SR / lag)
    return float(np.median(vals)) if len(vals) >= 3 else 0.0


rows = load_manifest(SNAP)
data = []
for r in rows:
    p = SNAP / (r.get("file") or "")
    if not p.is_file():
        continue
    a = read_wav(p)
    data.append((r, f0_of(a), float(np.sqrt(np.mean(a ** 2)))))

valid = [(r, f, e) for r, f, e in data if f > 0]
print(f"{len(valid)}/{len(data)} 段能测出基频\n")
print(f"{'#':>2} {'时间':>8} {'F0':>6} {'RMS':>6}  文本")
for k, (r, f, e) in enumerate(valid):
    print(f"{k+1:>2} {float(r['start']):>8.2f} {f:>6.0f} {e:>6.3f}  {str(r.get('text',''))[:34]}")

fs = np.array([f for _, f, _ in valid])
print(f"\n基频分布：最低 {fs.min():.0f} 中位 {np.median(fs):.0f} 最高 {fs.max():.0f} Hz")

# 前 8 段只有用户一个人 —— 他的基频范围就是「同一个人」的波动范围
me = np.array([f for r, f, _ in valid if float(r["start"]) < 36.0])
print(f"你的前 8 段：{me.min():.0f}~{me.max():.0f} Hz（中位 {np.median(me):.0f}）")
rest = np.array([f for r, f, _ in valid if float(r["start"]) >= 36.0])
if rest.size:
    print(f"之后 {rest.size} 段：{rest.min():.0f}~{rest.max():.0f} Hz（中位 {np.median(rest):.0f}）")
    print(f"→ 有没有超出你范围的段：{[(f'{float(r["start"]):.0f}s', round(f)) for r, f, _ in valid if float(r["start"]) >= 36 and (f < me.min() - 15 or f > me.max() + 15)]}")
