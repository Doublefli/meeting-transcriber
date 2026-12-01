"""官方分离的阈值扫描：看清「4 个人」是阈值太松，还是音频里真有 4 个。

同时跑两段音频：
  conv  只取 0~160 秒（真正的对话部分，尾部全是底噪）
  full  全段 264 秒

threshold 越大越难判成「同一个人」，人数会上升；越小越容易合并。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common  # noqa: E402
from bench_diar import EMB_MODELS, SR, diarize, fmt, read_wav  # noqa: E402

# 用 --rec 或 MT_REC 指到录音根目录，默认找 2026-11-30 那批
SRC = _common.rec_session("20261130-144822") / "full_local.wav"
OUT = _common.ROOT / "out"


def summarize(segs, emb: str, thr: float, tag: str) -> None:
    spk: dict[int, list] = {}
    for s in segs:
        spk.setdefault(s.speaker, []).append(s)
    total = sum(s.duration for s in segs)
    line = "，".join(
        f"S{k}:{len(v)}段/{sum(x.duration for x in v):.0f}s" for k, v in sorted(spk.items())
    )
    print(f"  {tag:5s} emb={emb:10s} thr={thr:.2f} → {len(spk)} 人 / {len(segs)} 段 / 覆盖 {total:.0f}s  {line}")
    # 每个「说话人」的时长中位数：一个真实的说话人应该是有多有少、分布合理；
    # 如果某个簇只有 1~2 段动辄 20 秒，那基本是底噪被当成了人
    for k, v in sorted(spk.items()):
        durs = sorted(x.duration for x in v)
        print(f"       S{k}: 段长 中位 {np.median(durs):.1f}s 最长 {durs[-1]:.1f}s "
              f"首段 {fmt(v[0].start)}")


def main() -> None:
    full = read_wav(SRC)
    conv = full[: 160 * SR]
    OUT.mkdir(parents=True, exist_ok=True)

    for tag, audio in (("conv", conv), ("full", full)):
        print(f"\n=== {tag}（{audio.size / SR:.0f} 秒）===")
        for emb in ("wespeaker", "campplus"):
            if not EMB_MODELS[emb].is_file():
                print(f"  {emb}: 缺模型")
                continue
            for thr in (0.4, 0.5, 0.6, 0.7):
                try:
                    segs = diarize(audio, emb, -1, thr)
                except Exception as exc:  # noqa: BLE001
                    print(f"  {tag} {emb} thr={thr}: 失败 {exc}")
                    continue
                summarize(segs, emb, thr, tag)


if __name__ == "__main__":
    main()
