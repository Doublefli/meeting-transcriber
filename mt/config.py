"""配置：环境变量 + 模型查找。

设计原则：所有路径都能用环境变量改，所有开关都能一键回滚到「最笨但能用」的实现。
会议转写这种东西，出问题时最需要的是「先跑起来」，不是「最优」。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:  # 没装 python-dotenv 也能跑，只是不读 .env
    pass


def _s(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


def _i(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, "").strip() or default)
    except ValueError:
        return default


def _f(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, "").strip() or default)
    except ValueError:
        return default


def _b(key: str, default: bool = True) -> bool:
    v = os.getenv(key, "").strip().lower()
    if not v:
        return default
    return v not in ("0", "false", "no", "off")


def _candidates(*names: str) -> list[Path]:
    """模型可能放的位置，按顺序找。"""
    dirs = [Path(p) for p in (_s("MT_MODELS") or "").split(os.pathsep) if p]
    dirs += [
        ROOT / "models",
        ROOT.parent / "interview-copilot" / "asr_lab" / "models",
        Path.home() / ".cache" / "meeting-transcriber",
    ]
    out = []
    for d in dirs:
        for n in names:
            out.append(d / n)
    return out


def find_file(*names: str) -> Path | None:
    """在候选目录里找一个文件（names 可以是多段相对路径）。"""
    for p in _candidates(*names):
        if p.is_file():
            return p
    return None


def find_dir(rel: str, must: tuple[str, ...]) -> Path | None:
    """找一个目录，要求目录里至少包含 must 里的文件。"""
    for d in _candidates(rel):
        if d.is_dir() and all((d / m).exists() for m in must):
            return d
    return None


@dataclass
class Config:
    # ---------- 采集 ----------
    # dual: 回环(远端) + 麦克风(本地) 两条都收；loopback: 只收远端；mic: 只收本地
    channels: str = "dual"
    frame_ms: int = 32  # 48k 下 1536 点 → 16k 下正好 512 点，和 Silero 的窗长对齐
    capture_rate: int = 48000
    mic_device: str = ""  # 名字片段，留空自动选
    loopback_device: str = ""
    # 中途换设备：系统默认输入/输出变了就跟着换（只在「相对开播时变了」才动手，
    # 否则会和启动时「实测更响的那台」抢设备）。设 0 则完全钉死启动时选的设备。
    follow_device: bool = True
    # 收到多少秒的「纯数字静音」就判定设备已死并重连。真实麦克风永远有底噪，
    # 连 8 秒整整齐齐的 0.0 只可能是端点失效或被系统静音了。
    stall_sec: float = 8.0

    # ---------- 断句 ----------
    vad_provider: str = "silero"  # silero | energy
    vad_threshold: float = 0.5
    vad_min_silence_ms: int = 500
    vad_min_speech_ms: int = 250
    vad_max_speech_ms: int = 20000
    # 段首尾补多少，防 Silero 把句尾轻声切掉（实测会少 0.5 秒）
    vad_pad_ms: int = 200
    highpass_hz: int = 80
    # 能量兜底实现的门限（vad_provider=energy 时用）
    energy_floor: float = 0.0015
    energy_noise_mult: float = 3.0

    # ---------- 后端选择 ----------
    # 一个名字 → 一个实现，见 providers.py。加新模型/云厂商只要注册 + 改这两个值，
    # 会话代码不用动。可用值打印在启动日志里，也可以看 docs/providers.md。
    asr_provider: str = "sensevoice"  # MT_ASR_PROVIDER
    # online（默认，逐句聚类、边开会边出）| offline（整段重算、更准、有延迟）
    diarize_backend: str = "online"  # MT_DIARIZE_BACKEND

    # ---------- 识别 ----------
    asr_threads: int = 6
    asr_language: str = "zh"
    asr_use_itn: bool = True  # 加标点、数字规整
    min_rms: float = 0.0008

    # ---------- 说话人 ----------
    diarize: bool = True
    # 0 = 跟着声纹模型自动取（见 speakers.MODEL_PRESETS）。不同模型的相似度尺度
    # 差得很远（干净双人：CAM++ 不同人 0.14 / WeSpeaker 0.36），写死一个数换模型就废。
    # 需要覆盖时再显式设 MT_DIARIZE_THRESHOLD / MT_DIARIZE_NEW_THRESHOLD。
    diarize_threshold: float = 0.0
    # 只有「明显不像」才建新说话人。中间地带一律归给最像的那位并标「不确定」——
    # 这是「同一个人被拆成好几个」的主要来源（换设备、远近、姿态都会让相似度掉）。
    diarize_new_threshold: float = 0.0
    diarize_margin: float = 0.08
    diarize_min_ms: int = 700
    diarize_max_speakers: int = 6
    diarize_threads: int = 4
    # 声纹模型。实测（同一批笔记本麦克风录音，见 tools/bench_models2.py）：
    #   干净双人对话：三个模型都能 100% 分对，CAM++ 组内/组间 0.77/0.14 最好
    #   笔记本阵列麦：同人相似度 CAM++ 0.38、ERes2Net 0.28、WeSpeaker 0.50
    # 也就是说「分不开」不是模型不会分，而是这台麦把音色信息打掉一半；
    # 但抗损能力差别很大，WeSpeaker 在受损音频上的可分余量是 CAM++ 的 1.7 倍。
    # 会议场景基本全是受损音频，所以默认用 wepspeaker；干净录音源可切回 campplus。
    speaker_model: str = "wespeaker"
    # 段内切窗。整段（常常 3~7 秒、里面还夹着停顿和半句别人）算一个向量，
    # 会把不同人的信息平均掉；切成 1.5 秒不重叠窗分别算，可分余量实测 0.25 → 0.46。
    diarize_window_ms: int = 1500
    # 麦克风通道默认只有一个人（你自己）。开着的时候不做聚类，直接标「我」——
    # 否则真机上会把同一个人拆成 2~3 个说话人（呼吸、远近、姿态变化都会让声纹漂）。
    # 现场多人共用一个麦克风时再关掉。
    local_single: bool = True

    # ---------- 离线分离（MT_DIARIZE_BACKEND=offline 时生效）----------
    # 离线模型要整段音频才能估人数、做全局聚类，所以实时链路里用「滚动窗口重刷」:
    # 每 refresh 秒拿最近 window 秒重跑一次，用新结果纠正这段的标签；散会时再全量跑一次。
    # 实测这台笔记本上离线分离的 RTF 是 0.08~0.13（60 秒音频算 5 秒左右），噪声多、
    # 断句多的长录音到过 0.27；加线程没用，卡在分割模型上。按默认 60 秒窗 /
    # 30 秒刷一次算，长期占 15%~35% 一个核。机器吃不住就调小 window；
    # 想更准就调大（代价是延迟和 CPU）。
    offline_window_s: float = 60.0  # MT_OFFLINE_WINDOW_S
    offline_refresh_s: float = 30.0  # MT_OFFLINE_REFRESH_S
    # 内存里最多留多少秒音频，散会时用它跑最后一次全量。16k 单声道约 64 KB/s，
    # 默认 600 秒 ≈ 38 MB/通道。超过这个长度只算最后 10 分钟 —— 编号早就稳定了，
    # 再往前算只是烧 CPU（离线分离 1 分钟音频要 7 秒）。
    offline_keep_s: float = 600.0  # MT_OFFLINE_KEEP_S
    # 离线模型目录（含 model.onnx 的 pyannote segmentation + 可选的 embedding 模型）
    offline_model: str = "diar/sherpa-onnx-pyannote-segmentation-3-0"  # MT_OFFLINE_MODEL
    offline_threads: int = 4  # MT_OFFLINE_THREADS

    # ---------- 输出 ----------
    out: str = ""
    fmt: str = "md"
    merge_gap_s: float = 1.5  # 同一人相邻两句间隔小于这个就并成一段

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            channels=_s("MT_CHANNELS", "dual").lower(),
            mic_device=_s("MT_MIC_DEVICE"),
            loopback_device=_s("MT_LOOPBACK_DEVICE"),
            follow_device=_b("MT_FOLLOW_DEVICE", True),
            stall_sec=_f("MT_STALL_SEC", 8.0),
            vad_provider=_s("MT_VAD_PROVIDER", "silero").lower(),
            vad_threshold=_f("MT_VAD_THRESHOLD", 0.5),
            vad_min_silence_ms=_i("MT_VAD_MIN_SILENCE_MS", 500),
            vad_max_speech_ms=_i("MT_VAD_MAX_SPEECH_MS", 20000),
            vad_pad_ms=_i("MT_VAD_PAD_MS", 200),
            highpass_hz=_i("MT_HIGHPASS_HZ", 80),
            energy_floor=_f("MT_ENERGY_FLOOR", 0.0015),
            asr_provider=_s("MT_ASR_PROVIDER", "sensevoice").lower() or "sensevoice",
            diarize_backend=_s("MT_DIARIZE_BACKEND", "online").lower() or "online",
            asr_threads=_i("MT_ASR_THREADS", 6),
            asr_language=_s("MT_ASR_LANGUAGE", "zh") or "zh",
            asr_use_itn=_b("MT_ASR_ITN", True),
            diarize=_b("MT_DIARIZE", True),
            diarize_threshold=_f("MT_DIARIZE_THRESHOLD", 0.0),
            diarize_new_threshold=_f("MT_DIARIZE_NEW_THRESHOLD", 0.0),
            diarize_margin=_f("MT_DIARIZE_MARGIN", 0.08),
            diarize_min_ms=_i("MT_DIARIZE_MIN_MS", 700),
            diarize_max_speakers=_i("MT_DIARIZE_MAX_SPEAKERS", 6),
            speaker_model=_s("MT_SPEAKER_MODEL", "wespeaker").lower() or "wespeaker",
            diarize_window_ms=_i("MT_DIARIZE_WINDOW_MS", 1500),
            local_single=_b("MT_LOCAL_SINGLE", True),
            offline_window_s=_f("MT_OFFLINE_WINDOW_S", 60.0),
            offline_refresh_s=_f("MT_OFFLINE_REFRESH_S", 30.0),
            offline_keep_s=_f("MT_OFFLINE_KEEP_S", 600.0),
            offline_model=_s("MT_OFFLINE_MODEL", "diar/sherpa-onnx-pyannote-segmentation-3-0")
            or "diar/sherpa-onnx-pyannote-segmentation-3-0",
            offline_threads=_i("MT_OFFLINE_THREADS", 4),
            out=_s("MT_OUT"),
            fmt=_s("MT_FMT", "md").lower(),
        )

    def check(self) -> list[str]:
        """返回缺什么、错什么。空列表表示可以跑。

        只检查「这次真会用到的」：换了后端就别再拿老后端的模型报错烦人。
        """
        problems: list[str] = []
        if self.asr_provider == "sensevoice":
            if find_dir("sensevoice", ("model.int8.onnx", "tokens.txt")) is None:
                problems.append(
                    "没找到 SenseVoice 模型（sensevoice/model.int8.onnx + tokens.txt）。"
                    "见 README「模型」一节。"
                )
        elif self.asr_provider == "openai":
            if not os.getenv("MT_ASR_API_BASE", "").strip() or not os.getenv("MT_ASR_API_KEY", "").strip():
                problems.append("MT_ASR_PROVIDER=openai 但没配 MT_ASR_API_BASE / MT_ASR_API_KEY")
        if self.vad_provider == "silero" and not find_file("vad/silero_vad_v5.onnx", "vad/silero_vad.onnx"):
            problems.append("MT_VAD_PROVIDER=silero 但没找到 vad/silero_vad_v5.onnx，可改 energy 回退")
        if self.diarize:
            # 三个声纹模型有一个就能跑（speakers.resolve_extractor 会自动退）
            speakers = ("speaker/wespeaker_zh.onnx", "speaker/campplus_zh.onnx", "speaker/eres2net_large.onnx")
            if not any(find_file(p) for p in speakers):
                problems.append(
                    "MT_DIARIZE=1 但没找到任何声纹模型（speaker/wespeaker_zh.onnx 等），"
                    "关掉用 MT_DIARIZE=0"
                )
            if self.diarize_backend == "offline" and find_dir(
                self.offline_model, ("model.onnx",)
            ) is None:
                problems.append(
                    f"MT_DIARIZE_BACKEND=offline 但没找到 {self.offline_model}/model.onnx，"
                    "见 README「模型」；或者改回 online"
                )
        return problems
