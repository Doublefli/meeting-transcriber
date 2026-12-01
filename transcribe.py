"""会议语音转写：实时采集（或回放录音）→ 断句 → 识别 → 说话人 → 稿子。

    python transcribe.py                          # 实时，双通道，边开会边出稿
    python transcribe.py --file 录音.wav           # 离线，跑完出稿（最快）
    python transcribe.py --file 录音.wav --fmt srt
    python transcribe.py --channels loopback      # 只收远端（自己不开麦）
    python probe.py                               # 先看设备有没有声音

结构：采集线程只负责切句，全部丢进一个队列；识别和声纹在一个消费线程里顺序做。
这样做的原因：ASR 和声纹共用 CPU，并发只会互相抢核，而顺序处理不会乱序输出 ——
会议上「每句话按时间顺序出现」比「吞吐高一点」重要得多。
"""

from __future__ import annotations

import argparse
import logging
import os
import queue
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mt.audio import REMOTE, list_devices  # noqa: E402
from mt.config import Config  # noqa: E402
from mt.session import Session  # noqa: E402
from mt.transcript import hms  # noqa: E402

log = logging.getLogger("mt")


def setup_log(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("soundcard", "sherpa_onnx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def printer(event: dict) -> None:
    """CLI 的事件处理：把 Web 面板收到的东西打到终端。"""
    kind = event.get("type")
    if kind == "segment":
        side = "远端" if event["channel"] == REMOTE else "本地"
        mark = " ⚠" if event.get("uncertain") else ""
        print(f"[{hms(event['start'])}] {side} · {event['speaker']}{mark}  {event['text']}", flush=True)
    elif kind == "status":
        log.info(event.get("text", ""))
    elif kind == "error":
        print("错误：" + event.get("text", ""), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="会议语音转写")
    ap.add_argument("--file", help="回放 wav（离线模式，推荐用来验收）")
    ap.add_argument("--channels", default="", choices=["", "dual", "loopback", "mic"], help="采集哪几路")
    ap.add_argument("--out", default="", help="导出路径，留空不落盘")
    ap.add_argument("--fmt", default="", choices=["", "md", "txt", "srt", "jsonl"])
    ap.add_argument("--seconds", type=float, default=0, help="实时模式下录多少秒后自动停")
    ap.add_argument("--realtime", action="store_true", help="回放时按真实速度走（默认全速）")
    ap.add_argument("--no-diarize", action="store_true", help="关掉说话人分离")
    ap.add_argument("--list-devices", action="store_true", help="列出设备后退出")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    setup_log(args.verbose)
    cfg = Config.from_env()
    if args.channels:
        cfg.channels = args.channels
    if args.no_diarize:
        cfg.diarize = False
    if args.out:
        cfg.out = args.out
    if args.fmt:
        cfg.fmt = args.fmt

    if args.list_devices:
        info = list_devices()
        print("默认输入：", info["default_input"])
        print("默认输出：", info["default_output"])
        print("麦克风：")
        for n in info["inputs"]:
            print("  -", n)
        print("回环（远端声音）：")
        for n in info["loopbacks"]:
            print("  -", n)
        return 0

    problems = cfg.check()
    if problems:
        for p in problems:
            print("配置问题：" + p)
        return 2

    ses = Session(cfg, on_event=printer)
    ses.warmup()

    if args.file:
        ses.start_file(args.file, args.realtime)
        ses.wait_done()  # 等消费线程吃完队列，别在识别完成前退出
    else:
        ses.start_live()
        print("开始转写，Ctrl+C 结束。", flush=True)
        deadline = time.time() + args.seconds if args.seconds else None
        try:
            while ses.running:
                if deadline and time.time() >= deadline:
                    break
                time.sleep(0.2)
        except KeyboardInterrupt:
            print("\n收到中断，收尾…", flush=True)
        ses.stop()

    t = ses.transcript

    print()
    stats = t.speakers()
    span = max((e.end for e in t.entries), default=0.0)
    print(f"共 {len(t)} 段，{hms(span)}，{len(stats)} 位说话人")
    for name, sec in stats.items():
        print(f"  {name}  {hms(sec)}")

    if cfg.out:
        meta = {"时间": time.strftime("%Y-%m-%d %H:%M"), "来源": args.file or "实时采集"}
        path = t.export(cfg.out, cfg.fmt, title="会议记录", meta=meta)
        print(f"\n已导出：{path}")
    return 0 if len(t) else 1


if __name__ == "__main__":
    raise SystemExit(main())
