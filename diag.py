"""用一场会议的录音文件夹做诊断。

    python diag.py recordings/20261130-142600_周会
    python diag.py recordings/xxx --vad        # 额外重跑断句，看切开的位置对不对

它回答三个问题：

  1. **声纹是不是分错了**：把每段音频重新算一遍声纹，跟当时记下的说话人对一遍。
     一个标签对应多个声纹簇 = 把两个人并成一个人（漏分）；
     一个声纹簇对应多个标签 = 把一个人拆成两个（过切）。
  2. **哪几段最可疑**：按「跟本簇质心的相似度」排序，最低的那几段就是需要人工听的。
  3. **这批音频到底能不能分人**：录音质量 + 可分性（组内余弦 − 组间余弦）。
     这两个数字比「分出了几个人」更关键 —— 录音本身不行的时候，任何聚类结果都是噪声。
  4. **断句是不是切错了**（--vad）：拿整轨重跑 VAD，跟当时切的段数/位置比。

只读，不改任何文件。没有音频（被清理过）时退化成只看清单，也能看出时长和人数。
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mt.config import Config
from mt.speakers import HARD_GAP, SOFT_GAP, kmeans2, split_stats
from mt.vad import SR, NeuralSegmenter, build_segmenter, rms


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        n, ch, sw = w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    if sw != 2:
        return np.zeros(0, dtype=np.float32)
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm


def load_manifest(folder: Path) -> list[dict]:
    p = folder / "manifest.jsonl"
    if not p.is_file():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def fmt(t: float) -> str:
    m, s = divmod(max(0.0, t), 60)
    return f"{int(m):02d}:{s:05.2f}"


def quality_report(V: np.ndarray) -> None:
    """判断「这批音频能不能支撑分人」。

    这个结论比「分出了几个人」更重要：录音本身不行的时候，任何聚类结果都是噪声。
    基准（本机实测，3dspeaker CAM++）：
      干净语音 同一个人 0.83 左右
      真实录音（带背景音乐）同一个人中位 0.69、最低 0.24
      不同人 0.06 量级
    """
    if len(V) < 3:
        print("\n录音质量：段数太少（<3），无法评估")
        return
    total = len(V)
    if len(V) > 60:  # 控制计算量
        idx = np.linspace(0, len(V) - 1, 60).astype(int)
        V = V[idx]
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    C = V @ V.T
    off = C[np.triu_indices(len(V), 1)]
    med, lo, hi = float(np.median(off)), float(off.min()), float(off.max())

    if med >= 0.6:
        tag, hint = "好", ""
    elif med >= 0.5:
        tag, hint = "一般", "音色信息被压掉了一些，人一多就容易分不开"
    else:
        tag = "偏低"
        hint = ("这台麦克风的音频把音色差异摸平了。常见原因：系统「音频增强/降噪/自动增益/"
                "回声消除」、麦克风阵列的波束成形、离得远、或者说话太短。"
                "关掉增强或换耳麦，通常能明显改善")

    print(f"\n录音质量：{tag}（两两余弦 中位 {med:.2f} / 最低 {lo:.2f} / 最高 {hi:.2f}）")
    print(f"  参考：同一个人应当 ≥0.6，不同人 0.06 量级。{hint}")

    gap, na, nb = split_stats(V)
    if na == 0 or nb == 0:
        print("可分性：样本都挤在一处，强行分也分不出两组")
        return
    if gap >= HARD_GAP:
        verdict = "清晰。两个人应该能稳定分开（在线判定会自动切成多人）"
    elif gap >= SOFT_GAP:
        verdict = ("像是有两组，但证据不够硬 —— 这个档位下「真有两个人」和"
                   "「一个人被拆成两个」在数值上还挨着，自动切会错")
    else:
        verdict = "分不干净。任何自动分人都是在猜，建议先按上面的建议改善收音再录一次"
    print(f"可分性：按两类切 组内−组间 = {gap:.2f}（两组 {na}/{nb} 段）→ {verdict}")
    # 直接告诉用户「线上这会儿会怎么做」，省得他拿诊断数字和界面表现反复对不上
    fewest = min(na, nb)
    if total < 8:
        action = f"不判定 —— 只有 {total} 段，门槛是 8 段（段太少，这个指标自己就不稳）"
    elif fewest < 2 or fewest < total * 0.25:
        action = (f"不提示 —— 少数那组只有 {fewest} 段，像是某一句音量太低，"
                  f"而不是真有一个小声说话的人")
    elif gap >= HARD_GAP:
        action = "自动切成「麦克风：多人」，并把前面标成「我」的句子按声纹补回来"
    elif gap >= SOFT_GAP:
        action = "发一条「可能有两个人」的提示，但不改标签（改错比不改烦）"
    else:
        action = "判为一个人，什么都不做"
    print(f"在线判定会怎么做：{action}")
    print(f"  分界：≥{HARD_GAP:.2f} 自动切，{SOFT_GAP:.2f}~{HARD_GAP:.2f} 只提示，"
          f"<{SOFT_GAP:.2f} 判一个人。单人实测上限 0.19、双人下限 0.53，中间这段是空的")



def main() -> int:
    ap = argparse.ArgumentParser(description="诊断一场会议的录音")
    ap.add_argument("folder", help="会议文件夹（含 manifest.jsonl）")
    ap.add_argument("--vad", action="store_true", help="额外重跑断句，检查切分位置")
    ap.add_argument("--top", type=int, default=8, help="列出最可疑的多少段")
    args = ap.parse_args()

    folder = Path(args.folder).expanduser()
    if not folder.is_dir():
        print(f"没有这个目录：{folder}")
        return 2

    rows = load_manifest(folder)
    debug = {}
    dp = folder / "debug.json"
    if dp.is_file():
        try:
            debug = json.loads(dp.read_text(encoding="utf-8"))
        except Exception:
            pass

    print("=" * 66)
    print(f"会议：{folder.name}")
    if debug:
        print(f"开始：{debug.get('开始','?')}   段数：{debug.get('段数','?')}"
              f"   写盘耗时：{debug.get('时长秒','?')} 秒")
        print(f"引擎：{debug.get('识别引擎','?')}   断句：{debug.get('断句','?')}"
              f"   本地模式：{debug.get('本地模式','?')}")
        for ch, d in (debug.get("设备") or {}).items():
            print(f"设备[{ch}]：{d}")
    if not rows:
        print("\n清单是空的（或没有 manifest.jsonl）。")
        return 1

    by_ch: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_ch[r.get("channel", "?")].append(r)

    print("\n各通道：")
    for ch, rs in by_ch.items():
        secs = sum(float(r.get("dur") or 0) for r in rs)
        names = Counter(r.get("speaker", "") for r in rs)
        span = (max(float(r.get("end") or 0) for r in rs) - min(float(r.get("start") or 0) for r in rs))
        print(f"  {ch:7s}  {len(rs):3d} 段 / 说话 {secs:6.1f} 秒 / 覆盖 {fmt(span)}   "
              + "，".join(f"{k}×{v}" for k, v in names.most_common()))

    # ---------- 声纹复算 ----------
    have_audio = any((folder / (r.get("file") or "")).is_file() for r in rows)
    if not have_audio:
        print("\n音频已被清理（或未保存），只能看清单。要排查分人问题请重新开会话并打开录音。")
        return 0

    tracker_mod = None
    try:
        from mt.speakers import SpeakerTracker

        tracker_mod = SpeakerTracker
    except Exception as exc:  # noqa: BLE001
        print(f"\n声纹模型不可用（{exc}），跳过复算")
        return 0

    cfg = Config()
    print("\n声纹复算（同一标签应对应同一个簇，否则就是漏分；同一簇出现多个标签就是过切）")

    for ch, rs in by_ch.items():
        t = tracker_mod(cfg, ch)
        label_of: dict[int, str] = {}
        pairs: list[tuple[dict, int, np.ndarray, np.ndarray]] = []
        skipped = 0
        for r in rs:
            p = folder / (r.get("file") or "")
            if not p.is_file():
                skipped += 1
                continue
            audio = read_wav(p)
            if audio.size < SR * 0.4 or rms(audio) < 1e-5:
                skipped += 1
                continue
            # 和在线完全一致：段内切 1.5 秒不重叠窗，逐窗算向量
            vecs = t.vectors_of(audio, audio.size / SR)
            if not vecs:
                skipped += 1
                continue
            mean = np.mean(vecs, axis=0)
            vec = mean / (np.linalg.norm(mean) + 1e-9)
            hit = t.observe_many(vecs, audio.size / SR)
            if hit is None:
                skipped += 1
                continue
            label_of.setdefault(hit.speaker_id, r.get("speaker", ""))
            pairs.append((r, hit.speaker_id, audio, vec))

        n, sim, fewest = t.split_evidence()
        gap, na, nb = t.gap_stats()
        print(f"\n[{ch}] 复算得到 {n} 个声纹簇"
              f"（簇间最小余弦 {sim:.2f}，最小簇 {fewest} 段）"
              + (f"，{skipped} 段太短/太轻跳过" if skipped else ""))
        if na and nb:
            print(f"       在线判定会用到的可分性：{gap:.2f}（两组 {na}/{nb} 段）"
                  f" → 硬证据≥{HARD_GAP:.2f} / 软证据≥{SOFT_GAP:.2f}")

        # 标签 → 簇 的映射
        lab2ids: dict[str, set] = defaultdict(set)
        id2labs: dict[int, set] = defaultdict(set)
        for sid, lab in label_of.items():
            id2labs[sid].add(lab)
        for sid, labs in id2labs.items():
            for lab in labs:
                lab2ids[lab].add(sid)
        bad = False
        for lab, ids in lab2ids.items():
            if len(ids) > 1:
                bad = True
                print(f"  ⚠ 标签「{lab}」其实对应 {len(ids)} 个不同的声音 → 漏分（两个人被并成一个）")
        for sid, labs in id2labs.items():
            if len(labs) > 1:
                bad = True
                print(f"  ⚠ 同一簇被标成了 {len(labs)} 个名字（{('、'.join(sorted(labs)))}）→ 过切")
        if not bad:
            print("  ✓ 标签和声纹簇一一对应")

        # 用「最终质心」复算相似度。不能用 observe 当时的分数：每个簇的第一段
        # 是拿自己当质心（永远 1.0 或很低），拿它排序没有意义。
        scored = []
        for r, sid, audio, vec in pairs:
            c = t.centroid_of(sid)
            if c is None:
                continue
            scored.append((float(np.dot(vec, c)), r, sid))
        scored.sort(key=lambda x: x[0])
        th = t.same_th  # 实际生效的门限（跟模型走，不是配置里的默认值）
        low = [s for s in scored if s[0] < th]
        if low:
            print(f"  跟自己的簇心最不像的 {min(len(low), args.top)} 段"
                  f"（低于门限 {th:.2f}）：")
            for score, r, sid in low[: args.top]:
                print(f"    {fmt(float(r.get('start', 0)))}  {r.get('speaker','?'):8s}"
                      f" sim={score:.2f}  {str(r.get('text',''))[:28]}")
            print("    → 这些段把 wav 拿出来听，基本就能判断是「本来不是一个人」还是「声纹漂了」")
        elif scored:
            print(f"  ✓ 每段跟自己的簇心都不低于 {th:.2f}"
                  f"（最低 {scored[0][0]:.2f}）")

        if pairs:
            quality_report(np.stack([p[3] for p in pairs]))

        # 段数少的时候把每段摊开是值得的：一眼就能看出「少数那组」到底是
        # 另一个人，还是一句音量特别低的同一人（这类最容易被误当成第二个人）。
        if 2 < len(pairs) <= 12:
            Vs = np.stack([p[3] for p in pairs])
            Vs = Vs / (np.linalg.norm(Vs, axis=1, keepdims=True) + 1e-9)
            grp = kmeans2(Vs)
            print(f"\n  分量表（组=按声纹硬切两堆，看少数那组是不是整批句子）")
            print(f"   {'#':>2} {'时间':>8} {'时长':>6} {'音量':>6} {'跟簇心':>6} {'组':>2}  文本")
            for k, (r, sid, audio, vec) in enumerate(pairs):
                c = t.centroid_of(sid)
                cos = float(np.dot(vec, c)) if c is not None else 0.0
                vol = float(np.sqrt(np.mean(np.asarray(audio) ** 2)))
                print(f"   {k + 1:>2} {fmt(float(r.get('start', 0))):>8} "
                      f"{float(r.get('dur') or 0):>5.2f}s {vol:>6.3f} {cos:>6.2f} {grp[k]:>2}  "
                      f"{str(r.get('text', ''))[:30]}")
            print("   → 音量那一列明显偏低的句子，声纹本身就不可信，别拿它当「另一个人」的证据")


    # ---------- 断句复验 ----------
    if args.vad:
        print("\n断句复验（整轨重跑 VAD，跟当时切出来的段数比）")
        for ch in by_ch:
            p = folder / f"full_{ch}.wav"
            if not p.is_file():
                print(f"  [{ch}] 没有整轨文件，跳过")
                continue
            audio = read_wav(p)
            seg = build_segmenter(cfg, SR)
            outs = []
            step = SR // 100  # 10ms 一喂，跟实时那条路的粒度接近
            for i in range(0, max(0, audio.size - step), step):
                outs += seg.feed(audio[i : i + step])
            outs += seg.flush()
            print(f"  [{ch}] 当时 {len(by_ch[ch])} 段，重跑 {len(outs)} 段"
                  f"（差 {len(outs) - len(by_ch[ch])}）")
            if outs:
                durs = [s.duration for s in outs]
                print(f"       重跑段长：最短 {min(durs):.2f}s / 中位 {np.median(durs):.2f}s / 最长 {max(durs):.2f}s")
            print("       注：重跑按 10ms 喂帧、当时是 32ms，差 1~2 段属正常；差得多才说明断句真有问题")

    print("\n提示：把 folder 里的 manifest.jsonl 和 debug.json 发出来就够了（不含音频），"
          "能看出「谁、多久、什么分数」；要定位具体哪句错了再附上对应的 wav。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
