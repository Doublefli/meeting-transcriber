"""设备体检：先确认「哪一路在响」，再谈转写。

    python probe.py           # 每台设备录 1.5 秒，列出电平
    python probe.py -s 3       # 录久一点，适合说话间隙大的人
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mt.audio import list_devices, scan_devices  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--seconds", type=float, default=1.5)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    info = list_devices()
    print("默认输入：", info["default_input"] or "—")
    print("默认输出：", info["default_output"] or "—")
    print(f"\n正在实测每台设备 {args.seconds:.1f} 秒，请像平时一样说话/放会议声音…\n")

    rows = scan_devices(args.seconds)
    if not rows:
        print("没有可测设备。")
        return 1

    print(f"{'电平':>8}  {'峰值':>7}  {'类型':<8} 设备")
    for r in rows:
        print(
            f"{r.get('db', 0):>7.1f}dB  {r.get('peak', 0):>7.3f}  "
            f"{r.get('kind', ''):<8} {r.get('device', '')}"
        )

    loops = [r for r in rows if r.get("kind") == "loopback" and (r.get("peak") or 0) > 0.01]
    mics = [r for r in rows if r.get("kind") == "input" and (r.get("peak") or 0) > 0.005]
    print()
    if loops:
        print(f"远端建议设备：{loops[0]['device']}")
        print(f"  写进 .env → MT_LOOPBACK_DEVICE={loops[0]['device'][:20]}")
    else:
        print("没有任何回环设备在走声音：确认会议软件的输出设备 = Windows 默认输出设备。")
    if mics:
        print(f"本地建议设备：{mics[0]['device']}")
        print(f"  写进 .env → MT_MIC_DEVICE={mics[0]['device'][:20]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
