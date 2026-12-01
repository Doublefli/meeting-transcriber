"""音频来源：双通道实时采集，或从 wav 回放。

设备选择这块是踩坑踩出来的，别随手简化：

  - 按名字里的泛词匹配会选错（"Audio" 会命中虚拟声卡），所以先按 id 对，
    再退到名字主体匹配，不许用 Audio/Speaker 这类词。
  - 不能因为「是虚拟设备」就排除。用 UU 远程/向日葵时，你的真麦克风是被
    转发成虚拟声卡进来的，排除虚拟设备会抓到一台没人说话的物理麦克风。
  - 回环设备要先实测哪一路正在响。远控/投屏会把声音转到另一条虚拟声卡上，
    「默认输出」和「真的有声音的那一路」常常不是同一个。
"""

from __future__ import annotations

import logging
import threading
import time
import wave
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import Config
from .vad import Segment, build_segmenter, resample, rms

log = logging.getLogger(__name__)

REMOTE = "remote"
LOCAL = "local"


def _strip_model_suffix(name: str) -> str:
    import re

    return re.sub(r"[\(（].*?[\)）]", " ", name or "").strip()


def _measure(device, seconds: float = 0.6) -> dict:
    """录一小段，返回电平。失败也返回 dict，不抛异常。"""
    rate, frame = 48000, 2400
    chunks: list[np.ndarray] = []
    try:
        with device.recorder(samplerate=rate, channels=1, blocksize=frame) as rec:
            deadline = time.time() + seconds
            while time.time() < deadline:
                data = rec.record(numframes=frame)
                if data is None or len(data) == 0:
                    continue
                mono = data[:, 0] if data.ndim > 1 else data
                chunks.append(np.asarray(mono, dtype=np.float32))
    except Exception as exc:
        return {"device": getattr(device, "name", ""), "error": str(exc)}
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    return {
        "device": getattr(device, "name", ""),
        "rms": round(rms(audio), 5),
        "peak": round(peak, 4),
        "db": round(20 * np.log10(max(rms(audio), 1e-9)), 1),
    }


def _measure_many(devices: list, seconds: float = 0.6) -> list[dict]:
    rows: list[dict] = [{} for _ in devices]

    def worker(i: int, d) -> None:
        rows[i] = _measure(d, seconds)

    ts = [threading.Thread(target=worker, args=(i, d), daemon=True) for i, d in enumerate(devices)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=seconds + 3)
    return [r for r in rows if r]


def list_devices() -> dict:
    import soundcard as sc

    def safe(fn) -> str:
        try:
            return getattr(fn(), "name", "")
        except Exception:
            return ""

    return {
        "inputs": [m.name for m in sc.all_microphones(include_loopback=False)],
        "loopbacks": [m.name for m in sc.all_microphones(include_loopback=True) if getattr(m, "isloopback", False)],
        "default_input": safe(sc.default_microphone),
        "default_output": safe(sc.default_speaker),
    }


def scan_devices(seconds: float = 1.5) -> list[dict]:
    """把每台设备都录一小段，谁在走声音一目了然。"""
    import soundcard as sc

    targets = [(m.name, m, "input") for m in sc.all_microphones(include_loopback=False)]
    targets += [
        (m.name, m, "loopback")
        for m in sc.all_microphones(include_loopback=True)
        if getattr(m, "isloopback", False)
    ]
    rows: list[dict] = [{} for _ in targets]

    def worker(i: int, name: str, d, kind: str) -> None:
        info = _measure(d, seconds)
        info.update(kind=kind, alive=float(info.get("peak") or 0) > 1e-4)
        rows[i] = info

    ts = [
        threading.Thread(target=worker, args=(i, n, d, k), daemon=True)
        for i, (n, d, k) in enumerate(targets)
    ]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=seconds + 5)
    return sorted([r for r in rows if r], key=lambda r: -(r.get("peak") or 0))


def pick_loopback(override: str = ""):
    import soundcard as sc

    loops = [m for m in sc.all_microphones(include_loopback=True) if getattr(m, "isloopback", False)]
    if not loops:
        raise RuntimeError("没有回环录音设备。确认音频驱动正常，或改用 MT_CHANNELS=mic")
    if override:
        for m in loops:
            if override.lower() in (m.name or "").lower():
                log.info("按 MT_LOOPBACK_DEVICE 选中：%s", m.name)
                return m

    # 正在响的那一路最可信
    rows = _measure_many(loops, 0.5)
    if rows:
        best = max(rows, key=lambda r: float(r.get("peak") or 0))
        if float(best.get("peak") or 0) > 0.01:
            for m in loops:
                if m.name == best.get("device"):
                    log.info("实测声音在「%s」（峰值 %.3f）", m.name, best["peak"])
                    return m

    try:
        speaker = sc.default_speaker()
    except Exception:
        speaker = None
    if speaker is not None:
        sid = getattr(speaker, "id", None)
        if sid:
            for m in loops:
                if getattr(m, "id", None) == sid:
                    return m
        core = _strip_model_suffix(speaker.name)
        if core:
            for m in loops:
                if core in (m.name or ""):
                    return m
    log.warning("没能把默认扬声器和回环对上，先用 %s", loops[0].name)
    return loops[0]


def pick_mic(override: str = ""):
    import soundcard as sc

    mics = list(sc.all_microphones(include_loopback=False))
    if override:
        for m in mics:
            if override.lower() in (m.name or "").lower():
                log.info("按 MT_MIC_DEVICE 选中：%s", m.name)
                return m
    try:
        default = sc.default_microphone()
    except Exception:
        default = None
    if not mics:
        return default

    rows = _measure_many(mics, 0.6)
    peaks = {r.get("device"): float(r.get("peak") or 0) for r in rows}
    if not rows or max(peaks.values() or [0]) < 0.01:
        return default or mics[0]  # 没人说话时信系统默认
    best_name = max(peaks, key=peaks.get)
    best_peak = peaks[best_name]
    default_peak = peaks.get(getattr(default, "name", ""), 0.0)
    if default is not None and default_peak >= best_peak * 0.5:
        return default
    for m in mics:
        if m.name == best_name:
            log.warning("默认麦克风只有 %.4f，改用更响的「%s」(%.4f)", default_peak, m.name, best_peak)
            return m
    return default or mics[0]


@dataclass
class Source:
    channel: str
    name: str
    device: object


class _Recover(Exception):
    """采集循环内部用：这条通道需要重连。

    quiet 用于「用户主动换设备」这种正常的重连 —— 它是操作成功，不是故障。
    """

    def __init__(self, reason: str, quiet: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.quiet = quiet


def _devices_of(channel: str) -> list:
    """列出这条通道能用的设备。列举本身也会抛（驱动被拔时），所以包起来。"""
    import soundcard as sc

    try:
        if channel == REMOTE:
            return [m for m in sc.all_microphones(include_loopback=True) if getattr(m, "isloopback", False)]
        return list(sc.all_microphones(include_loopback=False))
    except Exception:
        log.debug("列举设备失败（%s）", channel, exc_info=True)
        return []


def _default_of(channel: str):
    """这条通道的「系统默认设备」：远端跟默认扬声器，本地跟默认麦克风。"""
    import soundcard as sc

    try:
        return sc.default_speaker() if channel == REMOTE else sc.default_microphone()
    except Exception:
        return None


def _same(a, b) -> bool:
    if a is None or b is None:
        return False
    if getattr(a, "id", None) and getattr(b, "id", None):
        return a.id == b.id
    return (getattr(a, "name", "") or "") == (getattr(b, "name", "") or "")


def side_of(channel: str) -> str:
    return "麦克风" if channel == LOCAL else "扬声器"


class Capture:
    """一条通道一个线程：采集 → 断句 → 回调。

    中途换设备是**常态**（耳机拔了、蓝牙断了、Teams/腾讯会议里改了默认设备），
    所以这里不能是「开一次流读到结束」。三条约束，都是踩过的：

      1. **任何一条通道出错只影响它自己**。早先的实现是在整个循环外套一个
         try，异常一来就把全局 `_running` 置 False —— 两条通道一起静音，
         界面上还显示「正在转写」。
      2. **要跟随系统默认设备**。设备是启动时选定的，用户改成别的设备后，
         旧端点仍然「能用」，只是没人说话（一路底噪，不报错也不全零）。
         只看异常永远发现不了，必须主动比对默认设备有没有变。
      3. **纯数字静音要判死**。真实麦克风永远有底噪，连续几秒整整齐齐的
         0.0 只可能是端点失效、被系统静音、或设备已拔。这是唯一能自动
         发现「设备还在但没声音」的信号。
    """

    # 默认设备轮询间隔。2 秒够快（用户感知不到断流），又不至于反复枚举端点
    WATCH_INTERVAL = 2.0

    def __init__(
        self,
        cfg: Config,
        on_segment: Callable[[str, Segment], None],
        on_notice: Callable[[dict], None] | None = None,
        on_frame: Callable[[str, np.ndarray, int], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.on_segment = on_segment
        self.on_notice = on_notice
        # 逐帧回调，给录音用。单独一条通路，不能塞进 on_segment ——
        # 段是「想清楚之后」才有的，整轨要的是原始每一帧（复现断句问题靠它）
        self.on_frame = on_frame
        self._running = False
        self._threads: list[threading.Thread] = []
        self.sources: list[Source] = []
        self._t0 = 0.0
        self._lock = threading.Lock()
        # 外部请求换设备：channel -> 设备名片段（"" 表示「跟随系统默认」）
        self._req: dict[str, str] = {}
        # 开播时各通道的默认设备名。只在「相对开播变了」才跟随 ——
        # 否则会和启动时「实测更响的那台」抢设备，来回横跳。
        self._baseline: dict[str, str] = {}
        self._devices: dict[str, str] = {}
        self._stall_muted: dict[str, bool] = {}

    # ---------- 设备选择 ----------
    def resolve(self) -> list[Source]:
        out: list[Source] = []
        mode = self.cfg.channels
        if mode in ("dual", "loopback"):
            d = pick_loopback(self.cfg.loopback_device)
            out.append(Source(REMOTE, d.name, d))
        if mode in ("dual", "mic"):
            m = pick_mic(self.cfg.mic_device)
            if m is not None:
                out.append(Source(LOCAL, m.name, m))
            else:
                log.warning("没有可用麦克风，只收远端")
        return out

    @property
    def devices(self) -> dict[str, str]:
        """当前实际在用的设备名（换设备后会变，Session 靠它更新界面）。"""
        return dict(self._devices)

    def _locate(self, channel: str, want: str, fallback):
        """找一台设备：显式指定 > 系统默认 > 原来那台 > 重新实测。

        want 为空表示「跟随系统默认」。这时不能让 pick_mic 去实测最响的那台 ——
        会议中有人说话，实测会把远端的声音算进本地麦克风，选错设备。
        """
        devs = _devices_of(channel)
        if want:
            for m in devs:
                if want.lower() in (getattr(m, "name", "") or "").lower():
                    return m
            log.warning("[%s] 找不到含「%s」的设备，改为跟随默认", channel, want)
        default = _default_of(channel)
        if default is not None:
            for m in devs:
                if _same(m, default):
                    return m
            for m in devs:
                if (getattr(default, "name", "") or "") in (getattr(m, "name", "") or ""):
                    return m
        if fallback is not None:
            for m in devs:
                if _same(m, fallback):
                    return m
        # 原来的设备也没了：退回启动时那套实测逻辑（会挑正在响的那台）
        try:
            import soundcard as sc

            if channel == REMOTE:
                return pick_loopback(self.cfg.loopback_device) if devs else None
            return pick_mic(self.cfg.mic_device) if devs else None
        except Exception:
            log.debug("重选设备失败（%s）", channel, exc_info=True)
            return devs[0] if devs else None

    # ---------- 换设备 ----------
    def swap(self, channel: str, want: str = "") -> bool:
        """请求把某条通道换到别的设备（want 留空 = 跟随系统默认）。"""
        if channel not in self._devices:
            return False
        with self._lock:
            self._req[channel] = want
        log.info("[%s] 收到换设备请求：%s", channel, want or "跟随系统默认")
        return True

    def _take_req(self, channel: str) -> tuple[bool, str]:
        with self._lock:
            if channel in self._req:
                return True, self._req.pop(channel)
        return False, ""

    def _req_pending(self, channel: str) -> bool:
        with self._lock:
            return channel in self._req

    def _notify(self, channel: str, text: str, **extra) -> None:
        if self.on_notice is None:
            return
        try:
            self.on_notice({"channel": channel, "text": text, **extra})
        except Exception:
            log.debug("通知回调失败", exc_info=True)

    def _announce(self, src: Source, new, why: str) -> None:
        old_name = getattr(src.device, "name", "") or "?"
        src.device = new
        src.name = getattr(new, "name", "") or "?"
        self._devices[src.channel] = src.name
        self._stall_muted[src.channel] = False
        side = side_of(src.channel)
        log.warning("[%s] %s已切换：%s → %s", src.channel, side, old_name, src.name)
        # 明确告诉用户「声纹库没清」：换设备不该让同一个变成新说话人
        self._notify(src.channel,
                     f"{side}已切换到「{src.name}」（{why}），说话人库保留",
                     device=src.name)

    # ---------- 生命周期 ----------
    def start(self) -> None:
        self.sources = self.resolve()
        if not self.sources:
            raise RuntimeError("没有可用的音频来源")
        self._t0 = time.time()
        self._devices = {s.channel: s.name for s in self.sources}
        self._baseline = {s.channel: (getattr(_default_of(s.channel), "name", "") or "") for s in self.sources}
        self._running = True
        for src in self.sources:
            t = threading.Thread(target=self._run, args=(src,), daemon=True, name=f"mt-{src.channel}")
            t.start()
            self._threads.append(t)
        if self.cfg.follow_device:
            t = threading.Thread(target=self._watch_defaults, daemon=True, name="mt-watch")
            t.start()
            self._threads.append(t)
        log.info("开始采集：%s", self._devices)

    def _watch_defaults(self) -> None:
        """盯着系统默认设备。变了就跟着换 —— 这是「换设备后收不到音」的主因：
        旧端点不会报错，只是一直输出底噪。"""
        step = 0.5
        ticks = max(1, int(self.WATCH_INTERVAL / step))
        while self._running:
            for _ in range(ticks):
                if not self._running:
                    return
                time.sleep(step)
            for ch in list(self._baseline):
                cur = getattr(_default_of(ch), "name", "") or ""
                if not cur or cur == self._baseline[ch]:
                    continue
                log.warning("[%s] 系统默认设备变了：%s → %s，跟随", ch, self._baseline[ch] or "（未知）", cur)
                self._baseline[ch] = cur
                self.swap(ch, "")

    def _run(self, src: Source) -> None:
        rate = self.cfg.capture_rate
        frame_len = int(rate * self.cfg.frame_ms / 1000)
        seg = build_segmenter(self.cfg, rate)
        device = src.device
        need_relocate = False
        fails = 0

        while self._running:
            req, want = self._take_req(src.channel)
            if req or need_relocate:
                new = self._locate(src.channel, want if req else "", device)
                if new is None:
                    fails += 1
                    time.sleep(min(0.5 * fails, 3.0))
                    if fails > 20:
                        log.error("[%s] 找不到可用设备，这条通道放弃（另一条不受影响）", src.channel)
                        return
                    continue
                if not _same(new, device):
                    self._announce(src, new, "换设备" if req else "断流重连")
                elif req:
                    # 手动重选了同一台：重点是清掉「静音止损」标记，让它重新判死一次
                    self._stall_muted[src.channel] = False
                    log.info("[%s] 重新选中同一台设备：%s", src.channel, src.name)
                device = new
                fails = 0

            rec = None
            reason = ""
            try:
                rec = device.recorder(samplerate=rate, channels=1, blocksize=frame_len)
                rec.__enter__()
                self._pump(src, device, rec, seg, frame_len)
            except _Recover as exc:
                reason = exc.reason
                if exc.quiet:
                    log.info("[%s] %s，重连", src.channel, reason)
                else:
                    log.warning("[%s] %s，准备重连", src.channel, reason)
            except Exception as exc:
                log.exception("[%s] 采集异常，准备重连", src.channel)
                reason = f"采集异常：{exc}"
            finally:
                if rec is not None:
                    try:
                        rec.__exit__(None, None, None)
                    except Exception:
                        pass

            if not self._running:
                break
            # 断流：先把缓冲里的话吐出来（那是断之前真实说过的话），再清断句状态。
            # reset 只清 VAD 状态，时间轴会接着走。
            try:
                for out in seg.flush():
                    self._emit(src.channel, out)
            except Exception:
                log.debug("flush 失败", exc_info=True)
            seg.reset()
            need_relocate = True
            log.debug("[%s] 断流原因：%s", src.channel, reason)

    def _pump(self, src: Source, device, rec, seg, frame_len: int) -> None:
        zero_run = 0
        empty = 0
        zero_limit = max(1, int(self.cfg.stall_sec * 1000 / max(1, self.cfg.frame_ms)))
        empty_limit = max(1, int(self.cfg.stall_sec * 1000 / max(1, self.cfg.frame_ms)))
        ch = src.channel

        while self._running:
            if self._req_pending(ch):
                raise _Recover("收到换设备请求", quiet=True)
            data = rec.record(numframes=frame_len)
            if data is None or len(data) == 0:
                empty += 1
                if empty > empty_limit:
                    raise _Recover("读不到音频数据")
                continue
            empty = 0
            mono = np.asarray(data[:, 0] if data.ndim > 1 else data, dtype=np.float32)

            if not np.any(mono):
                zero_run += 1
                # 只对麦克风判死。回环拿到全 0 是**正常**的 —— 会议里没人说话、
                # 或者系统根本没在放声音时，回环就是干干净净的 0.0（实测一整场
                # 全零）。拿它判死会每隔 8 秒重连一次回路，纯属自找麻烦。
                if ch == LOCAL and zero_run > zero_limit and not self._stall_muted.get(ch):
                    self._stall_muted[ch] = True
                    self._notify(ch, f"{side_of(ch)}连续 {self.cfg.stall_sec:g} 秒收不到任何信号"
                                     "（可能被系统静音、设备被禁用，或驱动掉了）。"
                                     "取消静音或换回设备后会自动继续，不需要重启")
                    raise _Recover(f"连续 {int(self.cfg.stall_sec)} 秒纯静音")
            else:
                zero_run = 0
                self._stall_muted[ch] = False

            if self.on_frame is not None:
                try:
                    self.on_frame(ch, mono, self.cfg.capture_rate)
                except Exception:
                    log.debug("整轨回调失败", exc_info=True)

            for out in seg.feed(mono):
                self._emit(ch, out)

    def _emit(self, channel: str, seg: Segment) -> None:
        if seg.audio.size < 16000 * 0.2:
            return
        try:
            self.on_segment(channel, seg)
        except Exception:
            log.exception("处理语音段失败")

    def stop(self) -> None:
        self._running = False
        with self._lock:
            self._req.clear()
        for t in self._threads:
            t.join(timeout=2.5)
        self._threads = []


class FileReplay:
    """从 wav 回放，走和实时完全相同的断句链路。

    用途有二：没有麦克风也能验证；有真实录音时能离线跑出稿子对答案。
    """

    def __init__(self, cfg: Config, path: str, channel: str = REMOTE, realtime: bool = False) -> None:
        self.cfg = cfg
        self.path = path
        self.channel = channel
        self.realtime = realtime

    def run(
        self,
        on_segment: Callable[[str, Segment], None],
        on_frame: Callable[[str, np.ndarray, int], None] | None = None,
    ) -> int:
        with wave.open(self.path) as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            frame_len = max(1, int(sr * self.cfg.frame_ms / 1000))
            seg = build_segmenter(self.cfg, sr)
            count = 0
            log.info("回放 %s（%d Hz / %d 声道）", self.path, sr, ch)
            while True:
                raw = wf.readframes(frame_len)
                if not raw:
                    break
                pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if ch > 1:
                    pcm = pcm.reshape(-1, ch).mean(axis=1)
                if on_frame is not None:
                    # 和实时采集走同一条通路：整轨录音、离线分离的滚动缓冲都要原始帧
                    try:
                        on_frame(self.channel, pcm, sr)
                    except Exception:
                        log.debug("回放逐帧回调失败", exc_info=True)
                for out in seg.feed(pcm):
                    on_segment(self.channel, out)
                    count += 1
                if self.realtime:
                    time.sleep(self.cfg.frame_ms / 1000)
            for out in seg.flush():
                on_segment(self.channel, out)
                count += 1
        return count
