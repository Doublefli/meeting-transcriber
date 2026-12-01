"""标定：可分性 gap 随时间的走势（单人 vs 双人），用来定 HARD/SOFT 两个门槛。

    python out/calib_gap.py

做法：完全按在线顺序喂段，每段之后用「最近 48 个窗」算一次 gap，画出一条曲线。
单人录音的**最大值**决定门槛下限（不能碰到它），双人录音的**可用区间**决定门槛上限。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common  # noqa: E402
from diag import load_manifest, read_wav
from mt.config import Config
from mt.speakers import SpeakerTracker, split_stats
from mt.vad import SR, build_segmenter

ROOT = _common.ROOT


def feed(t: SpeakerTracker, audio: np.ndarray) -> float:
    vecs = t.vectors_of(audio, audio.size / SR)
    t.observe_many(vecs, audio.size / SR)
    gap, na, nb = split_stats(t.vectors())
    return gap


def from_file(path: Path, cfg: Config, label: str, limit_s: float | None = None):
    audio = read_wav(path)
    if limit_s:
        audio = audio[: int(limit_s * SR)]
    seg = build_segmenter(cfg, SR)
    t = SpeakerTracker(cfg, "local")
    gaps = []
    step = SR // 50
    segs = []
    for i in range(0, max(0, audio.size - step), step):
        segs += seg.feed(audio[i : i + step])
    segs += seg.flush()
    for s in segs:
        gaps.append(feed(t, s.audio))
    return gaps, t


def from_manifest(folder: Path, cfg: Config):
    t = SpeakerTracker(cfg, "local")
    gaps = []
    for r in load_manifest(folder):
        p = folder / (r.get("file") or "")
        if p.is_file():
            gaps.append(feed(t, read_wav(p)))
    return gaps, t


def report(label: str, gaps, t):
    if not gaps:
        print(f"{label}: 没数据")
        return
    a = np.array(gaps)
    # 前 6 段样本太少，从第 7 段起看
    live = a[6:] if len(a) > 6 else a
    print(f"{label}（{len(a)} 段，模型 {t.model}，{t.count()} 簇）")
    print(f"  gap 中位 {np.median(live):.2f} / p90 {np.percentile(live, 90):.2f} / "
          f"最大 {live.max():.2f} / 超过 0.35 的段数 {int((live > 0.35).sum())}")


cfg = Config()
print("混合模型/窗口：", cfg.speaker_model, cfg.diarize_window_ms, "ms\n")

SNAP = Path("out/snap_two")
LEI = _common.ROOT.parent / "interview-copilot/asr_lab/audio/lei_jun.wav"

if LEI.is_file():
    g1, t1 = from_file(LEI, cfg, "单人")
    report("单人 lei_jun.wav（272s，带 BGM）", g1, t1)
else:
    _common.skip(f"干净单人录音 {LEI} 不在（那是另一个项目的样本）")

g2, t2 = from_file(_common.sample("two_speakers.wav"), cfg, "双人")
report("双人 two_speakers.wav（干净）", g2, t2)

g3: list[float] = []
if SNAP.is_dir():
    g3, t3 = from_manifest(SNAP, cfg)
    report("你的录音（笔记本麦，两个人）", g3, t3)

    # 同一批录音的前 8 段是「这台麦 + 只有你一个人」——最好的单人对照
    cfg2 = Config()
    t4 = SpeakerTracker(cfg2, "local")
    g4 = []
    for r in load_manifest(SNAP):
        if float(r.get("start") or 0) >= 36.0:
            continue
        p = SNAP / (r.get("file") or "")
        if p.is_file():
            g4.append(feed(t4, read_wav(p)))
    report("同麦·只有你（前 8 段）", g4, t4)
else:
    _common.skip("没有段快照 out/snap_two（个人录音不进仓库）")

try:
    g5, t5 = from_manifest(_common.rec_session("20261130-143251"), cfg)
    report("同麦·只有你（上一批 6 段）", g5, t5)
except SystemExit as exc:
    _common.skip(str(exc))

if g3:
    print("\n逐段 gap（你的录音）：")
    for i, g in enumerate(g3):
        bar = "#" * int(g * 40)
        print(f"  {i + 1:>2} {g:5.2f} {bar}")
