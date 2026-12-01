"""离线后端自测：真实双人音频上，人数对不对、编号跨窗口稳不稳、重刷有没有变快。"""
import sys, time, wave
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mt.config import Config
from mt.diar_offline import SherpaOfflineDiarizer

def read16(p):
    with wave.open(str(p)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        ch = w.getnchannels()
    return a.reshape(-1, ch).mean(axis=1) if ch > 1 else a

cfg = Config(); cfg.diarize_backend = "offline"
d = SherpaOfflineDiarizer(cfg, "remote"); d.warmup()

for name in ("two_speakers", "lei_jun"):
    p = ROOT / "samples" / f"{name}.wav"
    if not p.exists():
        print(f"跳过 {name}：不在 samples/ 里（真人录音不进仓库，想测就自己放一段）")
        continue
    a = read16(p)
    t0 = time.time(); turns = d.label_track(a, 16000, start_at=0.0); dt = time.time() - t0
    print(f"\n{name}: {a.size/16000:.1f}s → {len(turns)} 段, {d.count()} 人, 用时 {dt:.2f}s (RTF {dt/(a.size/16000):.3f})")
    for t in turns[:14]:
        print(f"  {t.start:6.2f}~{t.end:6.2f}  说话人{t.speaker}")
    print("  人名表:", d.names())
