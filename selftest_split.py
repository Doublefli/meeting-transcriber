"""用真实录音验收「本地多人自动区分」，不需要麦克风，也不需要开会。

    python selftest_split.py

两个场景，一正一反：

  1. 双人对话（samples/two_speakers.wav）当「一屋子人对着我的麦说话」，
     期望：自动切成多人、两个人的句子不混、前面标成「我」的句子被补回来。
  2. 单人长录音（带背景音乐）当「其实只有我自己」，
     期望：不切、不提示 —— 这条防的是「一个人被拆成两个人」。

走的全是和实时完全相同的 `Session._handle` 分支（真的跑 SenseVoice 和 CAM++），
所以它过了，就说明链路上没有别的地方在丢信息。约 20 秒。
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from mt.asr import SenseVoice  # noqa: E402
from mt.audio import LOCAL, FileReplay  # noqa: E402
from mt.config import Config  # noqa: E402
from mt.session import Session  # noqa: E402
from mt.transcript import Transcript  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []
SKIPS: list[str] = []   # 缺外部样本：不算失败，但要让人看见「这一项没验」


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))


def run(path: Path, cfg: Config, asr: SenseVoice):
    """把一个 wav 当「麦克风收到的声音」灌进去，返回 (会话, 事件)。"""
    events: list[dict] = []
    ses = object.__new__(Session)  # 跳过构造，免得为每个场景重建一份模型
    ses.cfg = cfg
    ses.transcript = Transcript()
    ses._trackers = {}
    ses._last_speaker = {}
    ses.local_single = True           # 从「只有我」开始，看它自己会不会切
    ses._shadow = None
    ses._pending = []
    ses._soft_notified = False
    ses._devices = {}
    ses._notice = ""
    ses.on_event = events.append
    ses.asr = asr
    FileReplay(cfg, str(path), LOCAL).run(ses._handle)
    return ses, events


def main() -> int:
    cfg = Config()
    asr = SenseVoice(cfg)
    asr.warmup()

    # ---------- 场景一：两个人 ----------
    two = ROOT / "samples" / "two_speakers.wav"
    if two.is_file():
        ses, events = run(two, cfg, asr)
        labels = [e.speaker for e in ses.transcript.entries]
        cnt = Counter(labels)
        names = [e["text"] for e in events if e["type"] == "notice"]
        mode = [e for e in events if e["type"] == "mode"]

        check("双人录音：自动切成多人", ses.local_single is False,
              f"local_single={ses.local_single}，{len(labels)} 段")
        check("双人录音：分出两个人且都有戏份", len(cnt) == 2 and min(cnt.values()) >= 3,
              str(dict(cnt)))
        check("双人录音：切模式时通知了前端", bool(mode) and mode[0]["local_single"] is False)
        check("双人录音：前面标成「我」的句子被补回来", "我" not in cnt,
              f"{cnt.get('我', 0)} 句还留在「我」")
        check("双人录音：提示里带可分性数字", bool(names) and "可分性" in names[0],
              names[0] if names else "没发提示")
    else:
        check("双人录音：样本存在", False, f"缺 {two}")

    # ---------- 场景二：一个人（带背景音乐的长录音） ----------
    # 这段是另一个项目的真实录音（272 秒演讲 + BGM），不进仓库：
    # 放 samples/lei_jun.wav 或用 MT_ONE_SAMPLE 指过去就能验，没有就跳过。
    one = Path(os.getenv("MT_ONE_SAMPLE", "") or ROOT / "samples" / "lei_jun.wav")
    alt = ROOT.parent / "interview-copilot" / "asr_lab" / "audio" / "lei_jun.wav"
    if not one.is_file() and alt.is_file():
        one = alt
    if one.is_file():
        ses, events = run(one, cfg, asr)
        cnt = Counter(e.speaker for e in ses.transcript.entries)
        notices = [e["text"] for e in events if e["type"] == "notice"]
        check("单人录音：没有把自己拆成两个人", ses.local_single is True and set(cnt) == {"我"},
              f"local_single={ses.local_single}，{dict(cnt)}")
        check("单人录音：不弹「可能有两个人」", not notices, "；".join(notices[:1]))
    else:
        SKIPS.append(
            "单人录音（272 秒真人 + BGM）：样本不在仓库里。"
            "放一段长单人录音到 samples/lei_jun.wav，或设 MT_ONE_SAMPLE=<路径> 再跑"
        )

    print()
    failed = 0
    for name, ok, detail in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  —  {detail}" if detail else ""))
        failed += 0 if ok else 1
    for what in SKIPS:
        print(f"[SKIP] {what}")
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} 通过" + (f"，跳过 {len(SKIPS)} 项" if SKIPS else ""))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
