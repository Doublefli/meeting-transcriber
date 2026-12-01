"""真实录音上跑离线后端，看它在「分不开」的音频上会怎么败 —— 失败模式要是可读的。

    python tools/real_offline.py            # 默认 2026-11-30 那批取证录音
    python tools/real_offline.py --rec D:/rec
"""
import sys, time, wave
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common
from mt.config import Config
from mt.diar_offline import SherpaOfflineDiarizer

def read16(p):
    with wave.open(str(p)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        ch = w.getnchannels()
    return a.reshape(-1, ch).mean(axis=1) if ch > 1 else a

cfg = Config(); cfg.diarize_backend = "offline"
d = SherpaOfflineDiarizer(cfg, "local"); d.warmup()
for p in sorted(_common.rec_dir().glob("*/full_local.wav")):
    a = read16(p)[: 16000 * 180]  # 只取前 3 分钟，够看结论
    t0 = time.time(); turns = d.label_track(a, 16000, start_at=0.0); dt = time.time() - t0
    tot = {}
    for t in turns:
        tot[t.speaker] = tot.get(t.speaker, 0.0) + t.duration
    print(f"\n{p.parent.name}: {a.size/16000:.0f}s → {len(turns)} 轮, {d.count()} 人, {dt:.1f}s")
    print("  " + "，".join(f"说话人{k} {v:.0f}s" for k, v in sorted(tot.items())))
    for t in turns[:8]:
        print(f"    {t.start:6.1f}~{t.end:6.1f} 说话人{t.speaker}")
