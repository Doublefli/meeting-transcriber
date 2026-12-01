"""采集层热切换自检：用假设备模拟「拔掉设备 / 设备被静音 / 手动换设备」。

    python selftest_swap.py

为什么不放进 selfcheck.py：这里要起真实线程并 sleep，跑一次 4~5 秒，而 selfcheck
是「改完就立刻跑一遍」的快检。这两件事分开。

不依赖声卡，也不打开任何真实设备 —— 把 mt.audio 里「列设备」「取默认设备」两个
函数换成就地返回假对象，然后看 Capture 在设备消失后会不会自己接上。
"""

from __future__ import annotations

import sys
import threading
import time

import numpy as np

sys.path.insert(0, r"C:\Users\91676\WorkBuddy\2026-11-28-07-51-04\meeting-transcriber")

import mt.audio as A
from mt.config import Config


class FakeRecorder:
    def __init__(self, dev):
        self.dev = dev
        self.entered = 0
        self.exited = 0

    def __enter__(self):
        self.dev.opens += 1
        self.entered += 1
        if self.dev.fail_on_open > 0 and self.dev.opens <= self.dev.fail_on_open:
            raise OSError("device busy")
        return self

    def __exit__(self, *a):
        self.exited += 1
        return False

    def record(self, numframes):
        self.dev.reads += 1
        time.sleep(0.002)
        n = self.dev.die_after
        if n and self.dev.reads > n:
            raise OSError("device unplugged")
        if self.dev.silence:
            return np.zeros((numframes, 1), dtype=np.float32)
        # 有底噪的「说话声」：正弦 + 噪声
        t = np.arange(numframes, dtype=np.float32) / 48000
        x = 0.2 * np.sin(2 * np.pi * 200 * t) + 0.02 * np.random.randn(numframes).astype(np.float32)
        return x.reshape(-1, 1)


class FakeDevice:
    def __init__(self, name, die_after=0, silence=False, fail_on_open=0):
        self.name = name
        self.id = name
        self.die_after = die_after
        self.silence = silence
        self.fail_on_open = fail_on_open
        self.opens = 0
        self.reads = 0

    def recorder(self, **kw):
        return FakeRecorder(self)


def run(name, seconds=2.0):
    print(f"\n=== {name} ===")
    events = []
    notices = []

    cfg = Config()
    cfg.frame_ms = 32
    cfg.stall_sec = 0.3      # 测试里把看门狗调快
    cfg.follow_device = False

    remote = FakeDevice("扬声器A", die_after=20)     # 读 20 帧后拔掉
    local = FakeDevice("麦克风A")                     # 一直正常
    spare = FakeDevice("扬声器B")                     # 「另一个设备」

    A._devices_of = lambda ch: ([remote, spare] if ch == A.REMOTE else [local])
    A._default_of = lambda ch: (spare if ch == A.REMOTE else local)
    A._same = lambda a, b: (a is b) or (getattr(a, "name", None) == getattr(b, "name", None))

    cap = A.Capture(cfg, lambda ch, seg: events.append((ch, round(seg.start, 2), round(seg.end, 2))),
                    on_notice=notices.append)
    cap.sources = [A.Source(A.REMOTE, remote.name, remote), A.Source(A.LOCAL, local.name, local)]
    cap._devices = {A.REMOTE: remote.name, A.LOCAL: local.name}
    cap._baseline = {A.REMOTE: "", A.LOCAL: ""}
    cap._running = True

    ts = [threading.Thread(target=cap._run, args=(s,), daemon=True) for s in cap.sources]
    for t in ts:
        t.start()
    time.sleep(seconds)
    cap._running = False
    for t in ts:
        t.join(timeout=2)

    by_ch = {}
    for ch, *rest in events:
        by_ch.setdefault(ch, []).append(rest)
    print("远端段数:", len(by_ch.get("remote", [])), " 本地段数:", len(by_ch.get("local", [])))
    print("远端开流次数:", remote.opens, " 备用设备开流次数:", spare.opens)
    print("通知:", [n["text"] for n in notices])
    print("远端时间戳(首末):", by_ch.get("remote", [[]])[0], by_ch.get("remote", [[]])[-1])
    print("本地时间戳(首末):", by_ch.get("local", [[]])[0], by_ch.get("local", [[]])[-1])
    return by_ch, notices, remote, spare, local


# 1) 远端设备被拔：应自动重连到「默认设备」（spare），且本地完全不受影响
by_ch, notices, remote, spare, local = run("远端设备中途被拔")
assert local.opens == 1, f"本地不该重连，实际 {local.opens}"
assert local.reads > 30, f"本地停止取音频了（只读了 {local.reads} 帧），被远端拖死"
assert spare.opens >= 1, "没有跟到默认设备重连"
assert any("已切换" in n["text"] for n in notices), "没有发出切换通知"
print("PASS 1")

# 2) 设备持续全零：只重连一次，之后不再反复
print("\n=== 设备持续全零 ===")
events, notices = [], []
cfg = Config(); cfg.frame_ms = 32; cfg.stall_sec = 0.2; cfg.follow_device = False
mute = FakeDevice("被静音的麦克风", silence=True)
A._devices_of = lambda ch: ([mute] if ch == A.LOCAL else [])
A._default_of = lambda ch: mute
cap = A.Capture(cfg, lambda ch, seg: events.append(ch), on_notice=notices.append)
cap.sources = [A.Source(A.LOCAL, mute.name, mute)]
cap._devices = {A.LOCAL: mute.name}
cap._baseline = {A.LOCAL: ""}
cap._running = True
t = threading.Thread(target=cap._run, args=(cap.sources[0],), daemon=True)
t.start()
time.sleep(1.5)
cap._running = False
t.join(timeout=2)
print("开流次数:", mute.opens, "（期望 2：首开 + 一次重连）")
print("通知:", [n["text"][:40] for n in notices])
assert mute.opens == 2, f"重连次数失控：{mute.opens}"
assert notices, "静音没有通知用户"
print("PASS 2")

# 3) 手动换设备
print("\n=== 手动换设备 ===")
events, notices = [], []
cfg = Config(); cfg.frame_ms = 32; cfg.stall_sec = 5; cfg.follow_device = False
m1 = FakeDevice("耳机麦", silence=True)      # 一开始就没声音（比如戴在桌上）
m2 = FakeDevice("桌面麦")                     # 用户在界面上换到它
state = {"cur": m1}
A._devices_of = lambda ch: ([m1, m2] if ch == A.LOCAL else [])
A._default_of = lambda ch: m1
cap = A.Capture(cfg, lambda ch, seg: events.append(ch), on_notice=notices.append)
cap.sources = [A.Source(A.LOCAL, m1.name, m1)]
cap._devices = {A.LOCAL: m1.name}
cap._baseline = {A.LOCAL: ""}
cap._running = True
t = threading.Thread(target=cap._run, args=(cap.sources[0],), daemon=True)
t.start()
time.sleep(0.4)
ok = cap.swap(A.LOCAL, "桌面麦")
print("swap 返回:", ok)
time.sleep(1.0)
cap._running = False
t.join(timeout=2)
print("桌面麦开流次数:", m2.opens, " 通知:", [n["text"] for n in notices])
assert m2.opens >= 1, "手动换设备没生效"
print("PASS 3")

print("\n全部通过")
