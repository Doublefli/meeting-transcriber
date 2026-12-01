"""端到端对照：默认（online）后端回放同一段双人音频。"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mt.config import Config
from mt.session import Session
from mt.settings import Settings

s = Settings.load(); s.save_audio = False
cfg = Config(); cfg.diarize_backend = "online"; cfg.local_single = False
ev = []
ses = Session(cfg, on_event=ev.append, settings=s)
ses.warmup()
t0 = time.time()
ses.start_file(str(ROOT / "samples/two_speakers.wav"))
ses.wait_done(600)
print(f"回放耗时 {time.time()-t0:.1f}s")
for e in ses.transcript.entries:
    print(f"  {e.start:6.2f}~{e.end:6.2f} {e.speaker:10s}{'[?]' if e.uncertain else '   '} {e.text[:30]}")
from collections import Counter
print("发言占比：", Counter(e.speaker for e in ses.transcript.entries))
print("rebuild 次数：", sum(1 for m in ev if m.get('type')=='rebuild'))
