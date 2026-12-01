"""用 sherpa-onnx 官方的离线说话人分离（pyannote 分割 + 全局聚类）跑同一批音频。

它和我们项目里的做法是**两条不同算法**：
  官方：帧级分割模型找「换人点」→ 对每块算 embedding → 全局聚类（自动估人数）
  我们：VAD 断句 → 每段 embedding → 在线逐句归属（簇心滑动平均）

所以拿它跑同一段音频，能回答两个问题：
  1. 这段音频里到底有几个人（官方的自动估人数）
  2. 如果强行指定 2 个人，它的边界是否落在有意义的地方（还是按音量/底噪切的）

    python out/bench_diar.py samples/two_speakers.wav
    python out/bench_diar.py <full_local.wav> --manifest <录音文件夹>   # 跟我们的分句对齐
"""
from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402

ROOT = _common.ROOT
SEG_MODEL = _common.seg_model()
# 只列「机器上真有」的模型：缺的从 choices 里消失，不会一点就崩
EMB_MODELS = {k: v for k in ("wespeaker", "campplus") if (v := _common.model(k)) is not None}
SR = 16000


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert w.getframerate() == SR, f"需要 16k，实际 {w.getframerate()}"
        raw = w.readframes(w.getnframes())
        ch = w.getnchannels()
    a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a


def diarize(audio: np.ndarray, emb_name: str, num_clusters: int, thresh: float):
    import sherpa_onnx as so

    cfg = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(SEG_MODEL)),
            num_threads=4,
        ),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=str(EMB_MODELS[emb_name]), num_threads=4),
        clustering=so.FastClusteringConfig(num_clusters=num_clusters, threshold=thresh),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    sd = so.OfflineSpeakerDiarization(cfg)
    if sd.sample_rate != SR:
        raise SystemExit(f"模型期望 {sd.sample_rate} Hz")
    return sd.process(audio).sort_by_start_time()


def fmt(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


def show(segs, label: str) -> dict[int, float]:
    tot: dict[int, float] = {}
    for s in segs:
        tot[s.speaker] = tot.get(s.speaker, 0.0) + s.duration
    n = len(tot)
    print(f"\n  [{label}] 判为 {n} 个人，{len(segs)} 段：")
    for s in segs:
        conf = f" conf={s.confidence:.2f}" if hasattr(s, "confidence") else ""
        print(f"    {fmt(s.start)}~{fmt(s.end)}  {s.duration:5.2f}s  说话人{s.speaker}{conf}")
    print("    合计：" + "，".join(f"说话人{k} {v:.1f}s" for k, v in sorted(tot.items())))
    return tot


def cross_tab(segs, folder: Path) -> None:
    """把官方结果映射到我们自己分的句子上，看边界落在哪。"""
    rows = []
    for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    print("\n  交叉对照（我们自己分的句子 → 官方把它归给谁）：")
    print(f"    {'时间':>9} {'时长':>5} {'官方':>6}  我们的文本")
    hits: dict[int, list[str]] = {}
    for r in rows:
        st, en = float(r["start"]), float(r["end"])
        mid = (st + en) / 2
        who = -1
        for s in segs:                     # 取中点所在的官方段
            if s.start <= mid <= s.end:
                who = s.speaker
                break
        if who < 0:                        # 中点落在官方认为「没人说话」的空隙里，取重叠最多的
            best, best_ov = -1, 0.0
            for s in segs:
                ov = min(en, s.end) - max(st, s.start)
                if ov > best_ov:
                    best, best_ov = s.speaker, ov
            who = best
        hits.setdefault(who, []).append(str(r.get("text", ""))[:26])
        print(f"    {fmt(st):>9} {float(r['dur']):>5.2f} {('说话人%d' % who) if who >= 0 else '  —':>6}  "
              f"{str(r.get('text', ''))[:30]}")
    print("\n  按官方说话人分组：")
    for who, texts in sorted(hits.items()):
        print(f"    说话人{who}（{len(texts)} 句）：" + " / ".join(texts[:6]) + ("…" if len(texts) > 6 else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--manifest", default="", help="录音文件夹（含 manifest.jsonl），做交叉对照")
    ap.add_argument("--emb", default="wespeaker", choices=list(EMB_MODELS))
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    if not SEG_MODEL.is_file():
        raise SystemExit(f"缺分割模型：{SEG_MODEL}")
    audio = read_wav(Path(args.wav))
    print(f"音频：{args.wav}  {audio.size / SR:.1f} 秒")
    print(f"分割模型：{SEG_MODEL.parent.name}/model.onnx（pyannote 3.0）")
    print(f"声纹模型：{EMB_MODELS[args.emb].name}   聚类 threshold={args.threshold}")

    print("\n=== 自动估人数（num_clusters=-1）===")
    auto = diarize(audio, args.emb, -1, args.threshold)
    show(auto, "自动")
    if args.manifest:
        cross_tab(auto, Path(args.manifest))

    print("\n=== 强制 2 个人（看它把边界切在哪）===")
    two = diarize(audio, args.emb, 2, args.threshold)
    show(two, "强制2人")
    if args.manifest:
        cross_tab(two, Path(args.manifest))


if __name__ == "__main__":
    main()
