"""自检：不联网、不录音、不加载大模型（声纹用假向量模拟）。

    python selfcheck.py

覆盖的是「改坏了不容易被发现」的地方：重采样、高通、断句状态机、
说话人聚类的判定逻辑、稿子合并与导出格式。
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mt.config import Config  # noqa: E402
from mt.audio import LOCAL, REMOTE  # noqa: E402
from mt.session import Session  # noqa: E402
from mt.speakers import SpeakerTracker  # noqa: E402
from mt.transcript import Entry, Transcript, hms, srt_ts  # noqa: E402
from mt.vad import HighPass, EnergySegmenter, Segment, resample, rms  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))


def test_signal() -> None:
    x = np.ones(4800, dtype=np.float32) * 0.1
    y = resample(x, 48000)
    check("48k→16k 重采样", y.size == 1600 and abs(rms(y) - 0.1) < 0.01, f"{y.size} 点，rms {rms(y):.3f}")

    hp = HighPass(80)
    dc = np.ones(16000 * 2, dtype=np.float32) * 0.5
    out = hp(dc)
    check("高通滤掉直流", abs(rms(out[-1600:])) < 0.01, f"尾部 rms {rms(out[-1600:]):.4f}")

    hp2 = HighPass(80)
    tt = np.arange(16000, dtype=np.float32) / 16000
    tone = 0.3 * np.sin(2 * np.pi * 440 * tt).astype(np.float32)
    check("高通不伤语音频段", rms(hp2(tone)) > 0.15, f"440Hz 后 rms {rms(hp2(tone)):.3f}")


def test_energy_segmenter() -> None:
    cfg = Config()
    cfg.vad_pad_ms = 100
    seg = EnergySegmenter(cfg, 48000)
    rng = np.random.default_rng(0)
    n = 1536  # 32ms @48k

    outs = []
    for i in range(200):  # 6.4 秒纯静音
        outs += seg.feed(rng.normal(0, 0.0005, n).astype(np.float32))
    check("静音不切段", len(outs) == 0, f"{len(outs)} 段")

    seg.reset()
    tt = np.arange(int(48000 * 1.2)) / 48000
    burst = (0.2 * np.sin(2 * np.pi * 220 * tt)).astype(np.float32)
    for i in range(0, burst.size - n, n):
        outs += seg.feed(burst[i : i + n])
    for _ in range(40):
        outs += seg.feed(rng.normal(0, 0.0005, n).astype(np.float32))
    outs += seg.flush()
    check("有人声时切出 1 段", len(outs) == 1, f"{len(outs)} 段")
    if outs:
        check("段时长合理", 1.0 < outs[0].duration < 2.2, f"{outs[0].duration:.2f}s")


def test_speaker_clustering() -> None:
    """用假向量验证判定逻辑，不加载 28MB 模型。"""
    cfg = Config()
    cfg.diarize = True
    cfg.diarize_threshold = 0.5
    cfg.diarize_margin = 0.08
    t = SpeakerTracker(cfg, "remote")
    rng = np.random.default_rng(1)

    def unit(v):
        return (v / np.linalg.norm(v)).astype(np.float32)

    a = unit(rng.normal(0, 1, 192).astype(np.float32))
    b = unit(rng.normal(0, 1, 192).astype(np.float32))
    t.embed = lambda audio: a  # type: ignore[assignment]
    h1 = t.observe(np.zeros(16000 * 2, dtype=np.float32), 2.0)
    check("第一段创建说话人", h1 is not None and h1.is_new, f"id={h1.speaker_id if h1 else '-'}")

    t.embed = lambda audio: unit(a + rng.normal(0, 0.05, 192).astype(np.float32))  # type: ignore[assignment]
    hit = t.observe(np.zeros(16000 * 2, dtype=np.float32), 2.0)
    check("同人归到同一簇", hit is not None and not hit.is_new and hit.speaker_id == h1.speaker_id,
          f"sim {hit.score:.2f}" if hit else "None")

    t.embed = lambda audio: b  # type: ignore[assignment]
    h2 = t.observe(np.zeros(16000 * 2, dtype=np.float32), 2.0)
    check("不同人新开一簇", h2 is not None and h2.is_new and h2.speaker_id != h1.speaker_id,
          f"共 {t.count()} 人")

    t.embed = lambda audio: unit(a * 0.5 + b * 0.5)  # type: ignore[assignment]
    amb = t.observe(np.zeros(16000 * 2, dtype=np.float32), 2.0)
    check("模棱两可时标记不确定", amb is not None and (amb.uncertain or amb.is_new),
          f"sim {amb.score:.2f}" if amb else "None")

    t.embed = lambda audio: a  # type: ignore[assignment]
    short = t.observe(np.zeros(16000, dtype=np.float32), 0.3)
    check("太短的段不判定", short is None, "返回 None，交上层沿用上一人")

    check("改名生效", t.rename(h1.speaker_id, "张三") and t.names()[h1.speaker_id] == "张三",
          str(t.names()))

    # 关掉声纹时观察应直接返回 None
    cfg2 = Config()
    cfg2.diarize = False
    t2 = SpeakerTracker(cfg2)
    check("关掉声纹不参与", t2.observe(np.zeros(16000 * 2, dtype=np.float32), 2.0) is None, "None")


def test_transcript() -> None:
    tr = Transcript()
    tr.add(Entry(0.0, 2.0, "remote", "说话人1", "我们先看一下架构。"))
    tr.add(Entry(2.4, 3.0, "remote", "说话人1", "这里用的是分库分表。"))
    tr.add(Entry(3.2, 5.0, "remote", "说话人2", "好，那我来问一个问题。"))
    merged = tr.merged(1.5)
    check("同人相邻合并", len(merged) == 2, f"{len(merged)} 段")
    check("合并后内容拼接", "分库分表" in merged[0].text and merged[0].end == 3.0, merged[0].text)
    check("不同人不合并", merged[1].speaker == "说话人2", merged[1].speaker)

    md = tr.to_markdown()
    check("markdown 有表格", "| 时间 |" in md and "分库分表" in md, f"{len(md)} 字符")
    srt = tr.to_srt()
    check("srt 格式正确", srt.startswith("1\n00:00:00,000 -->") and "-->" in srt, srt.splitlines()[1])
    lines = tr.to_jsonl().splitlines()
    ok_json = all(json.loads(x) for x in lines)
    check("jsonl 可解析", ok_json and len(lines) == 3, f"{len(lines)} 行")

    check("时间格式", hms(3725) == "01:02:05" and srt_ts(1.5) == "00:00:01,500", f"{hms(3725)} / {srt_ts(1.5)}")

    stats = tr.speakers()
    check("发言占比统计", len(stats) == 2 and abs(sum(stats.values()) - 4.4) < 0.01,
          str({k: round(v, 1) for k, v in stats.items()}))

    with tempfile.TemporaryDirectory() as d:
        p = tr.export(os.path.join(d, "t.md"), "md")
        body = open(p, encoding="utf-8").read()
        check("导出文件可读", "会议记录" in body and "说话人2" in body, f"{len(body)} 字符")


def test_segment() -> None:
    s = Segment(audio=np.zeros(16000, dtype=np.float32), start=1.0, end=2.0)
    check("段时长计算", abs(s.duration - 1.0) < 1e-6, str(s.duration))


def test_reset_keeps_clock() -> None:
    """会议中途换采集设备会调 reset()。VAD 状态要清，但**时间轴不能归零** ——
    归零的话后半场的时间戳全跳回 00:00，导出的 srt 直接错乱。"""
    cfg = Config()
    cfg.vad_pad_ms = 100
    seg = EnergySegmenter(cfg, 48000)
    rng = np.random.default_rng(3)
    n = 1536

    def burst(dur: float) -> np.ndarray:
        tt = np.arange(int(48000 * dur)) / 48000
        return (0.2 * np.sin(2 * np.pi * 220 * tt)).astype(np.float32)

    outs: list[Segment] = []
    b = burst(1.2)
    for i in range(0, b.size - n, n):
        outs += seg.feed(b[i : i + n])
    for _ in range(40):
        outs += seg.feed(rng.normal(0, 0.0005, n).astype(np.float32))
    outs += seg.flush()
    first = outs[-1] if outs else None
    check("reset 前有段", first is not None, f"{len(outs)} 段")

    seg.reset()  # 模拟换设备

    b2 = burst(1.2)
    for i in range(0, b2.size - n, n):
        outs += seg.feed(b2[i : i + n])
    for _ in range(40):
        outs += seg.feed(rng.normal(0, 0.0005, n).astype(np.float32))
    outs += seg.flush()
    second = outs[-1] if len(outs) > (1 if first else 0) else None
    check("reset 后仍有段", second is not None, f"{len(outs)} 段")
    if first is not None and second is not None:
        check("reset 后时间轴接着走", second.start > max(1.5, first.end),
              f"前 {first.start:.2f}~{first.end:.2f}s，后 {second.start:.2f}~{second.end:.2f}s")


def _bare_session(cfg: Config):
    """不进构造函数（那会加载 ASR 模型），只搭出 _handle 需要的那几个字段。"""
    events: list[dict] = []

    class FakeASR:
        name = "fake"

        def transcribe(self, audio) -> str:  # noqa: ARG002
            return "这句话来自麦克风"

    ses = object.__new__(Session)
    ses.cfg = cfg
    ses.transcript = Transcript()
    ses._trackers = {}
    ses._last_speaker = {}
    ses.local_single = True
    ses._shadow = None
    ses._pending = []
    ses._soft_notified = False
    ses.on_event = events.append
    ses._devices = {}
    ses._notice = ""
    ses.asr = FakeASR()
    return ses, events


def test_local_mode() -> None:
    """本地通道两条路径都不能崩。

    曾经踩过：单人分支里 `tracker` 没定义，走到 `if tracker is not None` 就抛
    UnboundLocalError，被消费线程的 except 吞掉 —— 表现是「麦克风有声音，
    但一个字都不出」，而日志里只有一行「处理语音段失败」。
    """
    cfg = Config()
    cfg.diarize = False  # 不加载声纹模型，测的是分支逻辑
    ses, events = _bare_session(cfg)
    seg = Segment(audio=np.zeros(16000, dtype=np.float32), start=1.0, end=2.0)

    err = ""
    try:
        ses._handle(LOCAL, seg)
    except Exception as exc:  # noqa: BLE001
        err = repr(exc)
    check("本地单人模式不抛异常", not err, err or "ok")
    check("本地单人标成「我」",
          [e.speaker for e in ses.transcript.entries] == ["我"],
          str([(e.channel, e.speaker) for e in ses.transcript.entries]))
    check("本地单人也会推参会者列表",
          any(e["type"] == "speakers" and e.get("list") for e in events),
          f"{sum(1 for e in events if e['type'] == 'speakers')} 次")

    # 切成多人：这是「你是主会议设备、一屋子人对着你的麦说话」的场景
    ses.local_single = False
    err = ""
    try:
        ses._handle(LOCAL, seg)
    except Exception as exc:  # noqa: BLE001
        err = repr(exc)
    check("本地多人模式不抛异常", not err, err or "ok")
    check("本地多人不再一律标「我」",
          ses.transcript.entries[-1].speaker != "我",
          ses.transcript.entries[-1].speaker)

    ok = ses.set_local_mode(True)
    check("会议中可以切回单人", ok and ses.local_single, f"local_single={ses.local_single}")


def test_speaker_merge() -> None:
    """换麦克风后声纹会漂，同一个人可能被拆成两个。合并要能真的合上。"""
    cfg = Config()
    cfg.diarize = True
    cfg.diarize_threshold = 0.5
    t = SpeakerTracker(cfg, "remote")
    rng = np.random.default_rng(4)

    def unit(v):
        return (v / np.linalg.norm(v)).astype(np.float32)

    a = unit(rng.normal(0, 1, 192).astype(np.float32))
    b = unit(rng.normal(0, 1, 192).astype(np.float32))
    t.embed = lambda audio: a  # type: ignore[assignment]
    h1 = t.observe(np.zeros(16000 * 2, dtype=np.float32), 2.0)
    t.embed = lambda audio: b  # type: ignore[assignment]
    h2 = t.observe(np.zeros(16000 * 2, dtype=np.float32), 2.0)
    check("两人分成两簇", h1 is not None and h2 is not None and h1.speaker_id != h2.speaker_id,
          f"{h1.speaker_id if h1 else '-'} / {h2.speaker_id if h2 else '-'}")

    err = ""
    try:
        merged = t.merge(h2.speaker_id, h1.speaker_id)  # type: ignore[union-attr]
    except Exception as exc:  # noqa: BLE001
        merged, err = False, repr(exc)
    check("合并两簇（不能因 numpy 比较抛异常）", merged and not err, err or "ok")
    check("合并后只剩一簇", t.count() == 1, f"{t.count()} 簇")
    check("合并自重返回 False", t.merge(h1.speaker_id, h1.speaker_id) is False)  # type: ignore[union-attr]

    # 稿子层面：合并要把历史条目一起改
    cfg2 = Config()
    cfg2.diarize = False
    ses, _ = _bare_session(cfg2)
    ses.transcript.add(Entry(0.0, 1.0, REMOTE, "说话人1", "甲说的话"))
    ses.transcript.add(Entry(1.5, 2.5, REMOTE, "说话人2", "乙说的话"))
    ok = ses.merge("remote|说话人2", "remote|说话人1")
    check("合并历史条目", ok and {e.speaker for e in ses.transcript.entries} == {"说话人1"},
          str([e.speaker for e in ses.transcript.entries]))
    check("跨通道拒绝合并",
          ses.merge("local|说话人1", "remote|说话人1") is False)


def _unit(v) -> np.ndarray:
    return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)


def _at_cos(base: np.ndarray, target: float, rng, dim: int = 192) -> np.ndarray:
    """造一个和 base 余弦正好等于 target 的单位向量。"""
    b = rng.normal(0, 1, dim).astype(np.float32)
    b = b - base * float(np.dot(b, base))  # 正交化
    b = b / (np.linalg.norm(b) + 1e-9)
    v = target * base + np.sqrt(max(0.0, 1.0 - target**2)) * b
    return _unit(v)


def test_new_threshold() -> None:
    """中间地带（0.30~0.50）不建新说话人。

    「一个人被拆成好几个」就是这么来的：换了麦克风、离得远了，同人相似度掉到
    0.4 左右，正好卡在 0.5 门限下面。真正的两个人是 0.06 这个量级。
    """
    cfg = Config()
    cfg.diarize = True
    cfg.diarize_threshold = 0.5
    cfg.diarize_new_threshold = 0.3
    t = SpeakerTracker(cfg, "local")
    rng = np.random.default_rng(5)
    a = _unit(rng.normal(0, 1, 192).astype(np.float32))

    t.embed = lambda audio: a  # type: ignore[assignment]
    h1 = t.observe(np.zeros(16000 * 2, dtype=np.float32), 2.0)

    mid = _at_cos(a, 0.40, rng)
    t.embed = lambda audio: mid  # type: ignore[assignment]
    hit = t.observe(np.zeros(16000 * 2, dtype=np.float32), 2.0)
    check("同人漂移到 0.40 不建新人",
          t.count() == 1 and hit is not None and hit.speaker_id == h1.speaker_id,
          f"{t.count()} 簇，sim {hit.score:.2f}" if hit else "None")
    check("中间地带标记为不确定", bool(hit and hit.uncertain), str(getattr(hit, "uncertain", None)))

    far = _at_cos(a, 0.10, rng)
    t.embed = lambda audio: far  # type: ignore[assignment]
    hit2 = t.observe(np.zeros(16000 * 2, dtype=np.float32), 2.0)
    check("确实不像才建新人", t.count() == 2 and hit2 is not None and hit2.is_new,
          f"{t.count()} 簇")


def test_shadow_promotion() -> None:
    """单模式下影子声纹听出两个人 → 自动切多人，并把前面标成「我」的句子补回来。"""
    cfg = Config()
    cfg.diarize = True
    cfg.diarize_threshold = 0.5
    cfg.diarize_new_threshold = 0.3
    ses, events = _bare_session(cfg)

    fake = SpeakerTracker(cfg, "local")
    rng = np.random.default_rng(6)
    va = _unit(rng.normal(0, 1, 192).astype(np.float32))
    vb = _unit(rng.normal(0, 1, 192).astype(np.float32))
    seq = [va, vb] * 6          # 6 轮交替 = 12 个样本，够 MIN_VECTORS
    fake.embed = lambda audio: seq.pop(0)  # type: ignore[assignment]
    ses._shadow_tracker = lambda: fake  # type: ignore[assignment]

    seg = Segment(audio=np.zeros(16000, dtype=np.float32), start=1.0, end=2.0)
    for _ in range(12):
        ses._handle(LOCAL, seg)

    check("听出两个人后自动切成多人", ses.local_single is False, f"local_single={ses.local_single}")
    labels = [e.speaker for e in ses.transcript.entries]
    check("前面标成「我」的句子被补上", labels == ["说话人1", "说话人2"] * 6, str(labels))
    check("扶正后通知了前端重画", any(e["type"] == "rebuild" for e in events))

    # 切回单人：自动起的名字并回「我」，人工改过的名字保留
    ses.transcript.entries.append(Entry(9.0, 10.0, LOCAL, "张三", "手改的名字"))
    ses.set_local_mode(True)
    check("切回单人时并回「我」",
          [e.speaker for e in ses.transcript.entries[:12]] == ["我"] * 12,
          str([e.speaker for e in ses.transcript.entries[:12]]))
    check("手改的名字不被开关覆盖",
          ses.transcript.entries[-1].speaker == "张三",
          ses.transcript.entries[-1].speaker)


def test_split_gap() -> None:
    """可分性指标 + 三条判定线。

    这个指标是整套分人逻辑的地基，标定错了会连锁出错：
    门槛太松 → 一个人被拆成两个；太紧 → 真有两个也永远不切。
    下面用合成向量把两侧边界钉住（真实录音的标定值见 split_gap 的注释）。
    """
    from mt.speakers import HARD_GAP, SOFT_GAP, split_gap, split_stats

    rng = np.random.default_rng(11)
    base = _unit(rng.normal(0, 1, 192).astype(np.float32))

    # 一个人：同一个人的 8 段，段间余弦 0.65（设备差一点就是这个水平）
    one = [_at_cos(base, 0.65, rng) for _ in range(8)]
    g1 = split_gap(one)
    check("一个人时不给「两组」的证据", g1 < SOFT_GAP, f"可分性 {g1:.2f} < {SOFT_GAP}")

    # 两个人：两组各 3 段，组内 0.58、组间 0.30
    ca = base
    cb = _at_cos(ca, 0.52, rng)
    two = [_at_cos(ca, 0.76, rng) for _ in range(3)] + [_at_cos(cb, 0.76, rng) for _ in range(3)]
    g2, na, nb = split_stats(two)
    check("两个人时证据明显", g2 > g1 and na == 3 and nb == 3, f"可分性 {g2:.2f}，两组 {na}/{nb}")
    check("两人证据落在软/硬区间内", g2 >= SOFT_GAP, f"{g2:.2f} ≥ {SOFT_GAP}")

    # 一个离群点（咳嗽、椅子响）不能冒充「两个人」
    cfg = Config()
    cfg.diarize = True
    t = SpeakerTracker(cfg, "local")
    for v in [_at_cos(base, 0.9, rng) for _ in range(11)] + [_at_cos(base, 0.05, rng)]:
        t.observe_vec(v, 2.0)
    ok, g3 = t.soft_split()
    gap3, na3, nb3 = t.gap_stats()
    check("离群点不算「有两个人」", not ok,
          f"可分性 {gap3:.2f}，两组 {na3}/{nb3}（少数那组只有 1 个，被平衡性检查挡掉）")

    # 样本太少时不能自动切：实测 4 段就能偶然攒出 0.41，正好压在硬证据线上
    t2 = SpeakerTracker(cfg, "local")
    for v in [base, _at_cos(base, 0.05, rng), base, _at_cos(base, 0.05, rng)]:
        t2.observe_vec(v, 2.0)
    check("样本不足 12 个窗不自动切多人", not t2.hard_split(),
          f"gap {t2.gap_stats()[0]:.2f}，{len(t2.vectors())} 个向量")


def test_soft_notice() -> None:
    """证据不够硬时只提示、不改标签。

    用户那批真实录音就卡在这儿：可分性 0.25，介于单人上限 0.19 和双人下限 0.53 之间。
    自动切错的话要一句句手动并回去，比不切烦得多，所以这里只发一条提示。
    """
    cfg = Config()
    cfg.diarize = True
    cfg.diarize_threshold = 0.5
    cfg.diarize_new_threshold = 0.3
    ses, events = _bare_session(cfg)

    rng = np.random.default_rng(12)
    base = _unit(rng.normal(0, 1, 192).astype(np.float32))
    ca = base
    cb = _at_cos(ca, 0.52, rng)
    seq = ([_at_cos(ca, 0.76, rng) for _ in range(6)]
           + [_at_cos(cb, 0.76, rng) for _ in range(6)])

    fake = SpeakerTracker(cfg, "local")
    fake.embed = lambda audio: seq.pop(0)  # type: ignore[assignment]
    ses._shadow_tracker = lambda: fake  # type: ignore[assignment]

    seg = Segment(audio=np.zeros(16000, dtype=np.float32), start=1.0, end=2.0)
    for _ in range(12):
        ses._handle(LOCAL, seg)

    gap, na, nb = fake.gap_stats()
    notices = [e["text"] for e in events if e["type"] == "notice"]
    check("软证据只发一条提示", len(notices) == 1, f"{len(notices)} 条，可分性 {gap:.2f}")
    check("软证据不动标签", ses.local_single is True and {e.speaker for e in ses.transcript.entries} == {"我"},
          f"local_single={ses.local_single}，{sorted({e.speaker for e in ses.transcript.entries})}")
    check("提示里带了数字和下一步",
          bool(notices) and "可分性" in notices[0] and "多人" in notices[0],
          notices[0] if notices else "")


def test_recorder() -> None:
    """录音落盘：关着不建目录、开着建会议文件夹、清单可读、清理只删音频。"""
    from mt import settings as settings_mod
    from mt.recorder import Recorder
    from mt.settings import Settings

    with tempfile.TemporaryDirectory() as td:
        # 关着的时候不能在用户目录里留空文件夹
        off = Recorder(Settings(save_audio=False, record_dir=td))
        off.on_frame(LOCAL, np.zeros(1536, dtype=np.float32), 48000)
        off.on_segment(LOCAL, Segment(audio=np.zeros(16000, dtype=np.float32), start=0, end=1), {})
        off.close()
        check("录音关闭时不留空目录", list(Path(td).iterdir()) == [], str(list(Path(td).iterdir())))

        # 开着：会议文件夹 + 段文件 + 清单
        st = Settings(save_audio=True, record_dir=td, session_prefix="周会/测试", full_audio=True)
        r = Recorder(st)
        for _ in range(20):
            r.on_frame(LOCAL, np.zeros(1536, dtype=np.float32) + 0.01, 48000)
        seg = Segment(audio=np.full(16000 * 2, 0.02, dtype=np.float32), start=12.3, end=15.2, peak=0.02)
        r.on_segment(LOCAL, seg, {"speaker": "我", "text": "测试一句话", "sim": 0.72, "clusters": 2})
        out = r.close({"引擎": "fake"})
        d = Path(out["dir"])
        check("按会议建文件夹", d.is_dir() and d.parent == Path(td), d.name)
        check("文件夹名去掉非法字符", "/" not in d.name and " " not in d.name, d.name)

        files = sorted(p.name for p in d.iterdir())
        check("有清单/说明/调试文件",
              {"manifest.jsonl", "README.txt", "debug.json"} <= set(files), str(files))
        check("整轨 wav 可读", (d / "full_local.wav").stat().st_size > 1000,
              f"{(d / 'full_local.wav').stat().st_size} B")

        segs = sorted((d / "segments").glob("*.wav"))
        check("段音频落盘", len(segs) == 1, str([p.name for p in segs]))
        check("段文件名纯 ASCII 无小数点",
              bool(segs) and segs[0].name.isascii() and segs[0].name.count(".") == 1,
              segs[0].name if segs else "-")

        row = json.loads((d / "manifest.jsonl").read_text(encoding="utf-8").splitlines()[0])
        check("清单记下分数与段文件",
              row.get("text") == "测试一句话" and row.get("sim") == 0.72
              and (d / row["file"]).is_file(), str({k: row[k] for k in ("speaker", "sim", "clusters")}))

        # 自动清理：删音频，留清单
        r2 = Recorder(Settings(save_audio=True, record_dir=td, clean_on_stop=True, session_prefix="清理"))
        r2.on_frame(LOCAL, np.zeros(1536, dtype=np.float32) + 0.01, 48000)
        r2.on_segment(LOCAL, seg, {"speaker": "我", "text": "x"})
        out2 = r2.close()
        d2 = Path(out2["dir"])
        left = sorted(p.name for p in d2.iterdir())
        check("结束后自动清理音频", not list(d2.rglob("*.wav")) and out2["removed"] >= 2,
              f"removed={out2['removed']}, 剩 {left}")
        check("清理后清单还在", "manifest.jsonl" in left, str(left))

        # 设置持久化
        old = settings_mod.FILE
        settings_mod.FILE = Path(td) / "settings.json"
        try:
            s = Settings(save_audio=True, record_dir=td, session_prefix="张三面试")
            s.save()
            back = Settings.load()
            check("设置能存下来", back.save_audio and back.session_prefix == "张三面试",
                  f"{back.save_audio} / {back.session_prefix}")

            back.update({"save_audio": False, "session_prefix": "  周会  ", "不存在的字段": 1})
            check("设置更新生效且忽略未知字段",
                  back.save_audio is False and back.session_prefix == "周会",
                  f"{back.save_audio} / {back.session_prefix!r}")
            check("改了之后落盘", Settings.load().session_prefix == "周会", Settings.load().session_prefix)
        finally:
            settings_mod.FILE = old


def test_providers() -> None:
    """后端注册表：换识别/分离只改环境变量，名字写错要能降级而不是崩。"""
    from mt import providers as P
    from mt.providers import ProviderError, register_asr

    @register_asr("fake-asr")
    class FakeASR:
        def __init__(self, cfg):
            self.cfg = cfg
            self.name = "fake/1"

        def warmup(self):
            pass

        def transcribe(self, audio):
            return "测试"

    try:
        cfg = Config()
        cfg.asr_provider = "fake-asr"
        a = P.build_asr(cfg)
        check("注册的后端能被选中",
              a.name == "fake/1" and a.transcribe(np.zeros(160, dtype=np.float32)) == "测试", a.name)

        bad = Config()
        bad.asr_provider = "不存在的"
        msg = ""
        try:
            P.build_asr(bad)
        except ProviderError as exc:
            msg = str(exc)
        check("名字写错时报出可用清单",
              "sensevoice" in msg and "openai" in msg, msg[:60])

        s = Session(bad)
        check("识别后端配置错时降级回本地",
              s.asr.name.startswith("sensevoice") and "没配" not in s.asr_note,
              f"{s.asr.name} / {s.asr_note[:28]}")

        names = P.diar_names()
        check("内置分离后端都注册上了",
              "online" in names and "offline" in names, str(names))
    finally:
        P.ASR_BUILDERS.pop("fake-asr", None)


def test_rolling_audio() -> None:
    """离线分离的滚动缓冲：时间轴必须对得上，否则标签会整体错位。"""
    from mt.diar_offline import RollingAudio

    r = RollingAudio(max_s=2.0)
    for v in (0.1, 0.2, 0.3):
        r.push(np.ones(16000, dtype=np.float32) * v, 16000)
    check("滚动缓冲按上限丢最旧的",
          abs(r.end - 3.0) < 0.01 and abs(r.start - 1.0) < 0.01,
          f"{r.start:.2f}~{r.end:.2f}")

    a, t0 = r.since(2.0)
    check("按绝对秒取音频，起点跟着对",
          abs(t0 - 2.0) < 0.01 and a.size == 16000 and abs(float(a.mean()) - 0.3) < 0.01,
          f"t0 {t0:.2f}，{a.size} 点，均值 {float(a.mean()):.2f}")

    a2, t02 = r.all()
    check("全量拿到最新的一段", abs(t02 - 1.0) < 0.01 and a2.size == 32000, f"{a2.size} 点")

    r2 = RollingAudio(max_s=10.0)
    r2.push(np.ones(48000, dtype=np.float32) * 0.1, 48000)  # 采集是 48k
    check("48k 送进来按 16k 计时间", abs(r2.end - 1.0) < 0.02, f"{r2.end:.3f}s")


def test_offline_ids() -> None:
    """离线后端最容易出错的地方：聚类编号每次调用都重排，必须换成稳定编号。"""
    from mt.diar_offline import SherpaOfflineDiarizer, Turn, _Centroid

    cfg = Config()
    d = SherpaOfflineDiarizer(cfg, "remote")
    d.same_th = 0.5
    a_vec = np.zeros(192, dtype=np.float32)
    a_vec[0] = 1.0
    b_vec = np.zeros(192, dtype=np.float32)
    b_vec[1] = 1.0
    mixed = a_vec * 0.85 + b_vec * 0.15
    mixed /= np.linalg.norm(mixed)

    i1 = d._assign(a_vec, 3.0)
    i2 = d._assign(b_vec, 3.0)
    i3 = d._assign(mixed, 3.0)
    check("同一个人跨窗口拿到同一编号", i1 == 1 and i3 == 1, f"{i1}/{i2}/{i3}")
    check("不同人拿到新编号", i2 == 2, str(i2))
    check("人数按编号表算", d.count() == 2, str(d.count()))

    # 跨窗口没匹配上 → 同一个人的两个编号，应当自动并掉
    d2 = SherpaOfflineDiarizer(cfg, "remote")
    d2.same_th = 0.5
    keep = d2._assign(a_vec, 3.0)
    look = a_vec * 0.95 + b_vec * 0.05
    look /= np.linalg.norm(look)
    d2._centroids[9] = _Centroid(look, weight=3.0, name="说话人9")
    d2._turns = [Turn(0.0, 1.0, 9), Turn(1.0, 2.0, keep)]
    d2._merge_lookalikes()
    check("长得像的两个编号自动合并",
          d2.count() == 1 and d2.turns()[0].speaker == keep,
          f"{d2.count()} 人，{d2.names()}")

    d3 = SherpaOfflineDiarizer(cfg, "remote")
    d3.same_th = 0.5
    x = d3._assign(a_vec, 3.0)
    y = d3._assign(b_vec, 3.0)
    d3._turns = [Turn(0.0, 2.0, x), Turn(2.0, 4.0, y)]
    check("按重叠取上一轮结果",
          d3.provisional(2.4, 3.6) == "说话人2" and d3.provisional(0.1, 1.0) == "说话人1",
          f"{d3.provisional(2.4, 3.6)} / {d3.provisional(0.1, 1.0)}")
    check("没有结果时返回空串", d3.provisional(9.0, 10.0) == "", repr(d3.provisional(9.0, 10.0)))

    d3.rename(x, "张三")
    check("离线后端也能改名", d3.names()[x] == "张三", d3.names())


def test_offline_relabel() -> None:
    """离线后端接进会话：先出占位标签，重刷之后改对，并让前端重画。"""
    from mt import providers as P
    from mt.diar_offline import RollingAudio, Turn
    from mt.providers import register_diarizer

    class FakeOffline:
        mode = "offline"
        name = "fake-offline"
        model = "fake"

        def __init__(self, cfg, channel="remote"):
            self.cfg = cfg
            self.channel = channel
            self._turns = []
            self._names = {1: "说话人1", 2: "说话人2"}

        def warmup(self):
            pass

        def label_track(self, audio, sample_rate=16000, start_at=0.0):
            return list(self._turns)

        def provisional(self, start, end):
            return ""

        def turns(self):
            return list(self._turns)

        def count(self):
            return len(self._names)

        def names(self):
            return dict(self._names)

        def rename(self, sid, name):
            self._names[int(sid)] = name
            return True

        def merge(self, src, dst):
            return False

    @register_diarizer("fake-offline")
    def _build(cfg, channel="remote"):
        return FakeOffline(cfg, channel)

    try:
        cfg = Config()
        cfg.diarize = True
        cfg.diarize_backend = "fake-offline"
        ev: list[dict] = []
        ses = Session(cfg, on_event=ev.append)
        fake = FakeOffline(cfg, REMOTE)
        ses._trackers[REMOTE] = fake
        ses._roll = {REMOTE: RollingAudio(30.0)}
        ses._offline_on = True
        ses._roll[REMOTE].push(np.zeros(16000 * 3, dtype=np.float32), 16000)

        for i, txt in enumerate(("第一句", "第二句")):
            ses.transcript.add(Entry(float(i), float(i) + 1.0, REMOTE, "说话人1", txt, True))

        fake._turns = [Turn(0.0, 1.0, 1), Turn(1.0, 2.0, 2)]
        changed = ses._refresh_offline()
        labels = [e.speaker for e in ses.transcript.entries]
        check("重刷把标签改过来", changed == 1 and labels == ["说话人1", "说话人2"], str(labels))
        check("重刷后不再是「不确定」",
              all(not e.uncertain for e in ses.transcript.entries))
        check("改了标签要通知前端重画",
              any(m.get("type") == "rebuild" for m in ev))

        changed2 = ses._refresh_offline()
        check("标签没变就不重复重画", changed2 == 0, str(changed2))
    finally:
        P.DIAR_BUILDERS.pop("fake-offline", None)


def test_cloud_wav() -> None:
    """云识别后端：上传前必须转成 16k 单声道 wav，且配置缺失要当场降级。"""
    from mt.asr_openai import to_wav
    import wave as _w
    import io as _io

    data = to_wav(np.zeros(1600, dtype=np.float32))
    with _w.open(_io.BytesIO(data)) as w:
        check("wav 头是 16k 单声道 16bit",
              w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2,
              f"{w.getframerate()}Hz/{w.getnchannels()}ch/{w.getsampwidth() * 8}bit")
        check("wav 帧数对得上", w.getnframes() == 1600, str(w.getnframes()))

    old = {k: os.environ.pop(k, None) for k in ("MT_ASR_API_BASE", "MT_ASR_API_KEY")}
    try:
        from mt.providers import ProviderError, build_asr
        cfg = Config()
        cfg.asr_provider = "openai"
        msg = ""
        try:
            build_asr(cfg)
        except ProviderError as exc:
            msg = str(exc)
        check("云后端缺 key 时明确报错", "MT_ASR_API_KEY" in msg, msg[:50])
        s = Session(cfg)
        check("缺 key 时整条链路仍然跑本地识别", s.asr.name.startswith("sensevoice"), s.asr.name)
    finally:
        for k, v in old.items():
            if v is not None:
                os.environ[k] = v


def main() -> int:
    print("=" * 56)
    print("meeting-transcriber 自检")
    print("=" * 56)
    test_signal()
    test_energy_segmenter()
    test_speaker_clustering()
    test_transcript()
    test_segment()
    test_reset_keeps_clock()
    test_local_mode()
    test_speaker_merge()
    test_new_threshold()
    test_shadow_promotion()
    test_split_gap()
    test_soft_notice()
    test_recorder()
    test_providers()
    test_rolling_audio()
    test_offline_ids()
    test_offline_relabel()
    test_cloud_wav()

    print()
    failed = 0
    for name, ok, detail in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  —  {detail}" if detail else ""))
        if not ok:
            failed += 1
    print()
    print(f"{len(RESULTS) - failed}/{len(RESULTS)} 通过")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
