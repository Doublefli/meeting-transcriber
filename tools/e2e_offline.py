"""端到端：用回放走完整链路，验证 offline 后端能把两个人分开并被重刷纠正。"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mt.config import Config
from mt.session import Session
from mt.settings import Settings

s = Settings.load()
s.save_audio = False           # 不留录音
cfg = Config()
cfg.diarize_backend = "offline"
cfg.offline_refresh_s = 6.0    # 40 秒音频，多刷几轮
cfg.offline_window_s = 40.0

ev = []
ses = Session(cfg, on_event=ev.append, settings=s)
ses.warmup()
t0 = time.time()
ses.start_file(str(ROOT / "samples/two_speakers.wav"))
ses.wait_done(600)
print(f"回放耗时 {time.time()-t0:.1f}s")
print("\n稿子：")
for e in ses.transcript.entries:
    print(f"  {e.start:6.2f}~{e.end:6.2f} {e.speaker:8s} {'' if not e.uncertain else '[?]'} {e.text[:40]}")
from collections import Counter
print("\n发言占比：", Counter(e.speaker for e in ses.transcript.entries))
print("日志：", [m.get('text') for m in ev if m.get('type')=='status'][-1:])
print("rebuild 次数：", sum(1 for m in ev if m.get('type')=='rebuild'))
