"""扩展点：识别（ASR）和说话人分离都可以换，不写死在会话里。

为什么要这一层：会议音频的来源、语言、隐私要求差别很大 —— 本地模型够用时用本地
（不出网、零成本、零延迟），要更准、要方言、要特定行业词时接云厂商。分离同理：
「在线逐句聚类」低延迟但只能往前看，「离线全局聚类」更准但需要整段音频，是两种形状。

所以这里只做一件事：一个名字 → 一个实现的注册表。加新后端三步：

  1. 写一个类，实现下面注释里列的方法（ASR 三个、分离按 mode 二选一）
  2. 用 @register_asr("名字") 或 @register_diarizer("名字") 注册
  3. 设 MT_ASR_PROVIDER=名字 / MT_DIARIZE_BACKEND=名字

落地例子（含云厂商 API 的鉴权、分片、超时和重试）见 docs/providers.md。

---
ASR 后端需要提供：

    name: str                       # 显示在界面上的名字，例如 "sensevoice/int8"
    warmup() -> None                # 提前加载/握手，别等第一句话
    transcribe(audio: np.ndarray) -> str
        # audio 是 16k 单声道 float32，-1..1；返回文本，空串表示这段没内容

---
分离后端按 mode 分两种，构造时用 cfg 与通道名（"remote" / "local"）：

  mode = "online"                   # 逐句归属，边开会边出
    name: str
    warmup() -> None
    observe(audio, duration) -> Hit | None      # Hit 至少有 speaker_id / score
    names() -> dict[int, str]
    rename(speaker_id, name) -> bool
    merge(src_id, dst_id) -> bool
    count() -> int
    split_evidence() -> tuple[int, float, int]
    gap_stats() -> tuple[float, int, int]
    hard_split() -> bool
    soft_split() -> tuple[bool, float]
    vectors() -> list[np.ndarray]

  mode = "offline"                  # 整段重算，滚动窗口重刷 + 结束时全量
    name: str
    warmup() -> None
    label_track(audio, sample_rate, start_at=0.0) -> list[Turn]
        # Turn 有 start / end / speaker（秒、秒、int）；返回整段音频的「谁在什么时候说」。
        # start_at 是这段音频第 0 个样本的绝对秒数，返回的时间要加上它。
        # speaker 必须**跨调用稳定**（每次重算都重新编号的话，整篇稿子会换人名）
    provisional(start, end) -> str      # 上一轮结果里这段是谁，没有结果就返回 ""
    turns() -> list[Turn]               # 最近一次结果，给诊断用
    count() -> int
    names() -> dict[int, str]
    rename(speaker_id, name) -> bool
    merge(src_id, dst_id) -> bool
"""

from __future__ import annotations

import logging
from typing import Any, Callable

log = logging.getLogger(__name__)


class ProviderError(RuntimeError):
    """后端不可用（名字写错、缺模型、缺密钥）。调用方应当降级并告诉用户。"""


ASR_BUILDERS: dict[str, Callable[[Any], Any]] = {}
DIAR_BUILDERS: dict[str, Callable[[Any, str], Any]] = {}

# 内置后端是「导入即注册」，但调用方可能压根没 import 那个模块 ——
# 那样注册表就是空的，报出来是「未知后端」，排查半天才发现是没导入。
# 所以查表前补一次；缺模块（比如没装 openai）就跳过，不影响别的后端。
_BUILTINS_LOADED = False
_BUILTIN_MODULES = (
    "mt.asr",           # sensevoice
    "mt.speakers",      # online
    "mt.diar_offline",  # offline（sherpa-onnx 官方离线分离）
    "mt.asr_openai",    # openai 兼容（云厂商模板）
)


def _load_builtins() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    import importlib

    for mod in _BUILTIN_MODULES:
        try:
            importlib.import_module(mod)
        except Exception as exc:  # noqa: BLE001
            log.debug("内置后端 %s 未加载：%s", mod, exc)


def register_asr(name: str):
    """把工厂函数登记为某个 ASR 后端（大小写不敏感）。"""

    def deco(factory: Callable[[Any], Any]):
        ASR_BUILDERS[name.lower()] = factory
        log.debug("注册 ASR 后端：%s", name)
        return factory

    return deco


def register_diarizer(name: str):
    """把工厂函数登记为某个分离后端。工厂签名 (cfg, channel) -> 后端实例。"""

    def deco(factory: Callable[[Any, str], Any]):
        DIAR_BUILDERS[name.lower()] = factory
        log.debug("注册分离后端：%s", name)
        return factory

    return deco


def asr_names() -> list[str]:
    _load_builtins()
    return sorted(ASR_BUILDERS)


def diar_names() -> list[str]:
    _load_builtins()
    return sorted(DIAR_BUILDERS)


def build_asr(cfg):
    _load_builtins()
    want = (getattr(cfg, "asr_provider", "") or "sensevoice").lower()
    if want not in ASR_BUILDERS:
        raise ProviderError(
            f"未知的识别后端 {want!r}，可用：{', '.join(asr_names()) or '（无）'}"
        )
    return ASR_BUILDERS[want](cfg)


def build_diarizer(cfg, channel: str):
    """按 MT_DIARIZE_BACKEND 造分离后端。返回 None 表示这个通道不做分离。"""
    if not getattr(cfg, "diarize", True):
        return None
    return build_diarizer_for(cfg, channel, getattr(cfg, "diarize_backend", "") or "online")


def build_diarizer_for(cfg, channel: str, name: str):
    """指定名字造分离后端（降级时用，例如离线不可用改走在线）。"""
    _load_builtins()
    want = (name or "online").lower()
    if want not in DIAR_BUILDERS:
        raise ProviderError(
            f"未知的分离后端 {want!r}，可用：{', '.join(diar_names()) or '（无）'}"
        )
    return DIAR_BUILDERS[want](cfg, channel)
