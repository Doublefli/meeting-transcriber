"""声纹模型能力对照（只读）：三个模型 × 四个测试。

设计要点：用**用户这段录音里自带的对照组**，避免拿别处的干净语料自我安慰。

  A 干净双人（samples/two_speakers.wav，已知严格交替）→ 模型「该会」的能力
  B 你录音的前 8 段（0~35 秒，你一个人读数字）→ 这台麦下的「同一个人能有多像」
  C 你录音全部 37 段（你 + 闫欣）→ 能不能分开
  D 滑窗（1.5s/0.75s 跳）而不是整段 → 减少「一段里两个人」对向量的污染

判据：margin = B 的同人相似度 − C 的组间余弦。
     margin ≥ 0.25 才有稳定分开的可能；< 0.15 就是「信号里没剩多少可分信息」。
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common  # noqa: E402
from diag import load_manifest, read_wav
from mt.speakers import kmeans2, split_stats
from mt.vad import SR

ROOT = _common.ROOT
MODELS = {}
for _label, _key in (("CAM++", "campplus"), ("ERes2Net-L", "eres2net"), ("WeSpeaker", "wespeaker")):
    _p = _common.model(_key)
    if _p is None:
        _common.skip(f"模型 {_label} 不在（models/speaker/ 或 MT_MODELS）")
        continue
    MODELS[_label] = _p
# 快照目录（当年从一场录音里切出来的段）。仓库里不带个人录音，所以没有就跳过这一组
SNAP = Path("out/snap_two")
CLEAN = _common.sample("two_speakers.wav")
PREFIX_SEC = 36.0   # 36 秒之前都是你一个人在读数字（第 9 段开始叫闫欣过来）
WINDOW, HOP = int(1.5 * SR), int(1.5 * SR)   # 不重叠：重叠窗会让相邻窗共享一半音频，
                                             # 组内相似度被自己抬高，margin 虚高


def build(path):
    import sherpa_onnx

    conf = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=4, debug=False)
    return sherpa_onnx.SpeakerEmbeddingExtractor(conf)


def embed(ex, audio):
    if audio.size < int(0.5 * SR):
        return None
    s = ex.create_stream()
    s.accept_waveform(SR, np.ascontiguousarray(audio, dtype=np.float32))
    s.input_finished()
    v = np.asarray(ex.compute(s), dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def cosmat(vs):
    V = np.stack(vs)
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    return V, V @ V.T


def pair_median(V, C):
    return float(np.median(C[np.triu_indices(len(V), 1)])) if len(V) > 2 else 0.0


def within_cross(V, C):
    labels = kmeans2(V)
    w = [C[i, j] for i, j in combinations(range(len(V)), 2) if labels[i] == labels[j]]
    x = [C[i, j] for i, j in combinations(range(len(V)), 2) if labels[i] != labels[j]]
    return labels, (float(np.mean(w)) if w else 0.0), (float(np.mean(x)) if x else 0.0)


def clean_segments(ex):
    """干净的合成双人对话，断句后 11 段，严格交替 A/B/A/B…"""
    from mt.config import Config
    from mt.vad import build_segmenter

    audio = read_wav(CLEAN)
    seg = build_segmenter(Config(), SR)
    outs = []
    step = SR // 50
    for i in range(0, max(0, audio.size - step), step):
        outs += seg.feed(audio[i : i + step])
    outs += seg.flush()
    return [o.audio for o in outs]


def windows(audio, cap_hits):
    if audio.size <= WINDOW:
        return [audio]
    return [audio[i : i + WINDOW] for i in range(0, audio.size - WINDOW + 1, HOP)]


def best_window(audio):
    """段内能量最高的 1.5 秒。整段里常有半截静音/拖音，会把向量往「房间」上拉。"""
    if audio.size <= WINDOW:
        return audio
    step = int(0.25 * SR)
    best, best_rms = 0, -1.0
    for i in range(0, audio.size - WINDOW + 1, step):
        r = float(np.sqrt(np.mean(audio[i : i + WINDOW] ** 2)))
        if r > best_rms:
            best, best_rms = i, r
    return audio[best : best + WINDOW]


def main():
    if SNAP.is_dir():
        rows = load_manifest(SNAP)
    else:
        _common.skip(
            f"没有录音快照 {SNAP}（个人录音不进仓库），只跑 A 组（干净双人）。"
            "B~E 组要一场真实录音的段快照"
        )
        rows = []
    kept = []
    for r in rows:
        p = SNAP / (r.get("file") or "")
        if p.is_file():
            kept.append((r, read_wav(p)))
    pre = [(r, a) for r, a in kept if float(r.get("start") or 0) < PREFIX_SEC]
    if kept:
        print(f"快照 {len(kept)} 段；前 {len(pre)} 段（<{PREFIX_SEC:.0f}s）当作单人对照\n")

    for name, path in MODELS.items():
        if not Path(path).is_file():
            print(f"{name}: 缺模型")
            continue
        ex = build(path)
        print(f"--- {name}（{ex.dim} 维）---")

        # A 干净双人：能不能把两个人分开
        # 真值来自实时跑出来的标签（A B A B A B B A B A B —— 第 7 句是同一个人的连续两句，
        # 不是严格交替，早先按 idx%2 当真是错的，会把 91% 的正确结果算成 55%）
        truth = [0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1]
        segs = clean_segments(ex)
        vs = [v for v in (embed(ex, a) for a in segs) if v is not None]
        V, C = cosmat(vs)
        labels, w, x = within_cross(V, C)
        t = np.array(truth[: len(V)])
        pol = max(np.mean(labels == t), np.mean(labels == 1 - t))
        print(f"  A 干净双人 {len(V)} 段：分对率 {pol * 100:.0f}%（随机 5/11≈45%）"
              f"  组内 {w:.2f} / 组间 {x:.2f}")

        if not kept:
            print()
            continue

        # B 单人前段
        vs1 = [v for v in (embed(ex, a) for _, a in pre) if v is not None]
        V1, C1 = cosmat(vs1)
        within = pair_median(V1, C1)

        # C 全部
        vs2 = [v for v in (embed(ex, a) for _, a in kept) if v is not None]
        V2, C2 = cosmat(vs2)
        gap, na, nb = split_stats(V2)
        labels2, w2, x2 = within_cross(V2, C2)
        print(f"  B 单人 {len(V1)} 段：同人余弦 中位 {within:.2f}（最低 "
              f"{np.min(C1[np.triu_indices(len(V1), 1)]):.2f}）")
        print(f"  C 双人 {len(V2)} 段：两两中位 {pair_median(V2, C2):.2f} · 组内 {w2:.2f} / 组间 {x2:.2f}"
              f" · gap {gap:.3f}（{na}/{nb}）")
        print(f"  → margin = 同人 {within:.2f} − 组间 {x2:.2f} = **{within - x2:+.2f}**")

        # D 滑窗：减少整段混音污染
        wv = []
        for _, a in kept:
            if float(np.max(np.abs(a))) < 0.03:
                continue
            wv += [v for v in (embed(ex, w) for w in windows(a, None)) if v is not None]
        if len(wv) > 160:
            wv = wv[:: max(1, len(wv) // 160)]
        if len(wv) >= 8:
            V3, C3 = cosmat(wv)
            g3, n3a, n3b = split_stats(V3)
            _, w3, x3 = within_cross(V3, C3)
            print(f"  D 滑窗 {len(V3)} 个：组内 {w3:.2f} / 组间 {x3:.2f} · gap {g3:.3f}"
                  f" · margin {w3 - x3:+.2f}（{n3a}/{n3b}）")

        # E 段内能量最高 1.5 秒（不改聚类结构，只换「喂进去的音频」）
        vsb = [v for v in (embed(ex, best_window(a)) for _, a in pre) if v is not None]
        Vb, Cb = cosmat(vsb)
        wb = pair_median(Vb, Cb)
        vb2 = [v for v in (embed(ex, best_window(a)) for _, a in kept) if v is not None]
        Vb2, Cb2 = cosmat(vb2)
        gb, nb1, nb2 = split_stats(Vb2)
        _, wb2, xb2 = within_cross(Vb2, Cb2)
        print(f"  E 能量窗 1.5s：同人 {wb:.2f} · 组内 {wb2:.2f} / 组间 {xb2:.2f}"
              f" · gap {gb:.3f} · margin **{wb - xb2:+.2f}**（{nb1}/{nb2}）")
        print()


if __name__ == "__main__":
    main()
