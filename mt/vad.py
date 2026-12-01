"""断句：把连续音频流切成「一句话」。

两种实现，接口一致，`MT_VAD_PROVIDER` 切换：

  NeuralSegmenter  Silero 神经网络（默认）。纯噪声下 0 误报，噪声里也能正确断句；
                   代价是每 32ms 窗 0.15ms，可以忽略。
  EnergySegmenter  能量门限（兜底）。安静房间够用，有底噪时会整段连成一片。

两者都在 16k 域工作：采集用的 48k 帧先降采样成 512 点（正好 32ms），
和 Silero 的窗长对齐，省掉内部再攒缓冲的麻烦。

一个必须知道的副作用：Silero 切出来的段比能量版「紧」，句尾轻声会被切掉
（实测同一句少 0.5 秒）。所以输出前统一在首尾补 `vad_pad_ms`，
补的音频从内部环形缓冲取 —— 不补就会掉尾字，这不是可选优化。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .config import Config, find_file

log = logging.getLogger(__name__)

SR = 16000
HIST_SECONDS = 3.0


@dataclass
class Segment:
    audio: np.ndarray  # float32, 16k
    start: float  # 相对会话开始的秒数
    end: float
    peak: float = 0.0

    @property
    def duration(self) -> float:
        return self.end - self.start


def resample(x: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    if sr_in == sr_out or x.size == 0:
        return np.asarray(x, dtype=np.float32)
    n_out = int(round(x.size * sr_out / sr_in))
    if n_out <= 1:
        return np.zeros(0, dtype=np.float32)
    return np.interp(
        np.linspace(0.0, x.size - 1, n_out),
        np.arange(x.size, dtype=np.float64),
        x,
    ).astype(np.float32)


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


class HighPass:
    """一阶高通，去直流和低频嗡嗡（空调、电源、桌面震动）。

    80Hz 以下几乎不含语音信息，去掉它不会伤识别，但能救掉一批
    「能量很高其实全是低频轰鸣」的误触发。
    """

    def __init__(self, cutoff_hz: float, sample_rate: int = SR) -> None:
        self._a = 1.0 / (1.0 + 2 * np.pi * cutoff_hz / sample_rate)
        self._prev_in = 0.0
        self._prev_out = 0.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self._a >= 0.9999 or x.size == 0:
            return x
        a = self._a
        out = np.empty_like(x, dtype=np.float32)
        pi, po = self._prev_in, self._prev_out
        for i, v in enumerate(x):  # 512 点，纯 Python 循环也只要几微秒
            po = a * (po + float(v) - pi)
            pi = float(v)
            out[i] = po
        self._prev_in, self._prev_out = pi, po
        return out


class _History:
    """最近若干秒的 16k 音频，按绝对样本号索引。补 padding 用。"""

    def __init__(self, seconds: float = HIST_SECONDS) -> None:
        self.limit = int(seconds * SR)
        self.chunks: list[np.ndarray] = []
        self.starts: list[int] = []
        self.total = 0

    def append(self, x: np.ndarray) -> None:
        self.chunks.append(x)
        self.starts.append(self.total)
        self.total += x.size
        while self.chunks and self.total - self.starts[0] > self.limit:
            self.chunks.pop(0)
            self.starts.pop(0)

    def slice(self, a: int, b: int) -> np.ndarray:
        a, b = max(0, a), max(0, b)
        if b <= a:
            return np.zeros(0, dtype=np.float32)
        parts = [c for c, s in zip(self.chunks, self.starts) if s + c.size > a and s < b]
        if not parts:
            return np.zeros(0, dtype=np.float32)
        buf = np.concatenate(parts)
        base = [s for c, s in zip(self.chunks, self.starts) if s + c.size > a and s < b][0]
        lo, hi = a - base, b - base
        return buf[max(0, lo) : max(0, min(hi, buf.size))]


class NeuralSegmenter:
    """Silero VAD 断句。"""

    def __init__(self, cfg: Config, sample_rate: int = 48000) -> None:
        import sherpa_onnx

        path = find_file("vad/silero_vad_v5.onnx", "vad/silero_vad.onnx")
        if path is None:
            raise RuntimeError("找不到 silero_vad_v5.onnx，见 README「模型」")
        self._cfg = cfg
        self._in_rate = sample_rate
        self._hp = HighPass(cfg.highpass_hz)

        vc = sherpa_onnx.VadModelConfig()
        vc.silero_vad.model = str(path)
        vc.silero_vad.threshold = cfg.vad_threshold
        vc.silero_vad.min_silence_duration = cfg.vad_min_silence_ms / 1000.0
        vc.silero_vad.min_speech_duration = cfg.vad_min_speech_ms / 1000.0
        vc.silero_vad.max_speech_duration = cfg.vad_max_speech_ms / 1000.0
        vc.silero_vad.window_size = 512
        vc.sample_rate = SR
        vc.num_threads = 1
        self._vad = sherpa_onnx.VoiceActivityDetector(vc, buffer_size_in_seconds=60)
        self._hist = _History()
        self._pad = int(cfg.vad_pad_ms / 1000 * SR)
        self._frame = 160  # 10ms，找起音点用的粒度
        # 起音点最多能往前找多远。会议里换气间隙一般 200~500ms，取 500 够用
        self._onset_search = int(0.5 * SR)
        self._fed = 0  # 已送进 VAD 的 16k 样本数，用于算绝对时间
        # 中途 reset（换采集设备）时，VAD 内部计数会归零，但会话时间不能归零。
        # 把「reset 前已消费的样本数」记在这里，输出时间戳时加回去。
        self._offset = 0
        log.info("断句：Silero %s（阈值 %.2f，判停 %dms，补 %dms）",
                 path.name, cfg.vad_threshold, cfg.vad_min_silence_ms, cfg.vad_pad_ms)

    def feed(self, frame: np.ndarray) -> list[Segment]:
        pcm = resample(np.asarray(frame, dtype=np.float32).reshape(-1), self._in_rate)
        if pcm.size == 0:
            return []
        pcm = self._hp(pcm)
        self._hist.append(pcm)
        self._vad.accept_waveform(pcm)
        self._fed += pcm.size
        out = []
        while not self._vad.empty():
            seg = self._vad.front
            out.append(self._make(seg))
            self._vad.pop()
        return out

    def flush(self) -> list[Segment]:
        self._vad.flush()
        out = []
        while not self._vad.empty():
            seg = self._vad.front
            out.append(self._make(seg))
            self._vad.pop()
        return out

    def _make(self, seg) -> Segment:
        """把 Silero 的段补上首尾，并校准起音点。

        两个坑，都实测撞过：

        1) **主体必须用 seg.samples，不能从历史缓冲里切**。历史只留 3 秒，
           而 VAD 要等 500ms 静音才收段，等它吐出来时，段的开头已经被挤出缓冲了 ——
           表现就是「院子门口」被切成「至门口」，第一个词凭空消失。
        2) **起点要往前找**。Silero 要攒够 min_speech_duration（250ms）才认「开始了」，
           它给的起点天然偏晚，固定补 200ms 也补不回来（丢的可能正好 300ms）。
           所以往前多取 500ms，用能量找真正的起音点。
        """
        start = int(seg.start)
        length = int(len(seg.samples))
        body = np.asarray(seg.samples, dtype=np.float32).reshape(-1)

        pre = self._hist.slice(max(0, start - self._onset_search), start)
        post = self._hist.slice(start + length, start + length + self._pad)

        raw = np.concatenate([pre, body]) if pre.size else body
        cut = self._onset_index(raw, pre.size)
        audio = raw[cut:]
        if post.size:
            audio = np.concatenate([audio, post])
        return Segment(
            audio=audio,
            start=(self._offset + start - pre.size + cut) / SR,
            end=(self._offset + start + length + post.size) / SR,
            peak=rms(audio),
        )

    def _onset_index(self, raw: np.ndarray, seg_offset: int) -> int:
        """在 raw 里找语音起音点，返回相对 raw 的下标。找不到就返回 0。"""
        if raw.size < self._frame * 3:
            return 0
        seg_offset = max(0, min(seg_offset, raw.size - 1))
        body = raw[seg_offset:]
        if body.size < self._frame:
            return 0
        ref = max(rms(body[i : i + self._frame]) for i in range(0, body.size - self._frame, self._frame))
        if ref <= 0:
            return 0
        thr = ref * 0.12
        for i in range(0, seg_offset):
            if rms(raw[i : i + self._frame]) > thr:
                return max(0, i - self._pad)
        return 0

    def reset(self) -> None:
        """清掉断句状态，但**不重置时间轴**。

        换采集设备时用得上：VAD 的内部计数和历史缓冲必须清（否则前半段的
        音频会被当成 padding 拼到后半段上），但会话时间要继续往上走 ——
        否则换完麦克风，稿子里的时间戳全跳回 00:00，导出的 srt 直接废掉。
        """
        self._offset += self._fed
        self._vad.reset()
        self._hist = _History()
        self._fed = 0


class EnergySegmenter:
    """能量门限断句（兜底）。逻辑沿用面试项目里验证过的那套：
    门限 = max(下限, 噪声底 × 倍数)，只在安静帧上更新噪声底。"""

    def __init__(self, cfg: Config, sample_rate: int = 48000) -> None:
        self._cfg = cfg
        self._in_rate = sample_rate
        self._hp = HighPass(cfg.highpass_hz)
        self._frame = 512
        self._need = max(1, int(cfg.vad_min_silence_ms / 1000 * SR / self._frame))
        self._max = max(1, int(cfg.vad_max_speech_ms / 1000 * SR / self._frame))
        self._noise = 0.001
        self._gate = cfg.energy_floor
        self._buf: list[np.ndarray] = []
        self._pre: list[np.ndarray] = []
        self._start = 0
        self._fed = 0
        self._offset = 0  # 同 NeuralSegmenter：reset 后时间轴接着走
        self._silence = 0
        self._active = False
        self._peak = 0.0
        self._pre_roll = 6
        log.info("断句：能量门限（下限 %.4f，判停 %dms）", cfg.energy_floor, cfg.vad_min_silence_ms)

    @property
    def gate(self) -> float:
        return self._gate

    def feed(self, frame: np.ndarray) -> list[Segment]:
        pcm = self._hp(resample(np.asarray(frame, dtype=np.float32).reshape(-1), self._in_rate))
        out = []
        for i in range(0, pcm.size, self._frame):
            piece = pcm[i : i + self._frame]
            if piece.size < self._frame:
                break
            out += self._feed_frame(piece)
        return out

    def _feed_frame(self, frame: np.ndarray) -> list[Segment]:
        level = rms(frame)
        gate = max(self._cfg.energy_floor, self._noise * self._cfg.energy_noise_mult)
        if not self._active and level < gate * 0.8:
            self._noise = min(self._noise * 0.95 + level * 0.05, 0.05)
            gate = max(self._cfg.energy_floor, self._noise * self._cfg.energy_noise_mult)
        self._gate = gate
        voiced = level > gate
        idx = self._fed
        self._fed += frame.size

        if not self._active:
            self._pre.append(frame)
            if len(self._pre) > self._pre_roll:
                self._pre.pop(0)
            if voiced:
                self._active = True
                self._buf = list(self._pre)
                self._start = idx - (len(self._pre) - 1) * self._frame
                self._pre = []
                self._silence = 0
                self._peak = level
            return []

        self._buf.append(frame)
        if voiced:
            self._silence = 0
            self._peak = max(self._peak, level)
        else:
            self._silence += 1
        if self._silence < self._need and len(self._buf) < self._max:
            return []

        audio = np.concatenate(self._buf) if self._buf else np.zeros(0, dtype=np.float32)
        start, peak = self._start, self._peak
        self._buf, self._pre, self._silence, self._active, self._peak = [], [], 0, False, 0.0
        if audio.size < SR * 0.25 or peak < gate * 1.5:
            return []
        pad = int(self._cfg.vad_pad_ms / 1000 * SR)
        end = min(start + audio.size, idx + pad)
        return [Segment(audio=audio, start=(self._offset + start) / SR,
                        end=(self._offset + end) / SR, peak=peak)]

    def flush(self) -> list[Segment]:
        if not self._active or not self._buf:
            return []
        audio = np.concatenate(self._buf)
        start = self._start
        self._buf, self._active = [], False
        return [Segment(audio=audio, start=(self._offset + start) / SR,
                        end=(self._offset + start + audio.size) / SR, peak=self._peak)]

    def reset(self) -> None:
        self._offset += self._fed
        self._buf, self._pre, self._silence, self._active, self._peak = [], [], 0, False, 0.0
        self._fed = 0


def build_segmenter(cfg: Config, sample_rate: int = 48000):
    if cfg.vad_provider == "energy":
        return EnergySegmenter(cfg, sample_rate)
    try:
        return NeuralSegmenter(cfg, sample_rate)
    except Exception as exc:
        log.warning("Silero 不可用（%s），退回能量门限", exc)
        return EnergySegmenter(cfg, sample_rate)
