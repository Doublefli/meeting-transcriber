"""识别：SenseVoice（sherpa-onnx）。

选它的理由：中文会议场景下 Whisper 的天花板太低（WenetSpeech 会议集 CER ≈19%），
而 SenseVoice 是非自回归的，20 秒音频 0.6 秒解完，短句更快 —— 会议里全是短句，
这一点直接决定「说完多久出字」。实测同一段 VAD 切句：Whisper 11.0s 且错
「地铁杖/海团/邮举/人形道」，SenseVoice 0.61s 只错一处。

代价是它没有 initial_prompt，做不了解码偏置，专有名词只能靠听音 + 后处理。
"""

from __future__ import annotations

import logging
import re
import threading

import numpy as np

from .config import Config, find_dir
from .providers import register_asr
from .vad import rms

log = logging.getLogger(__name__)

_TAG = re.compile(r"<\|[^|]*\|>")
_CJK_SPACE = re.compile(r"(?<=[\u4e00-\u9fa5，。、？！；：」』）])\s+(?=[\u4e00-\u9fa5，。、？！；：」』）])")

# Whisper 时代留下的套话表，SenseVoice 基本不会中招，但留着不花钱
_JUNK = ("请不吝点赞订阅转发打赏", "字幕由amaraorg社区提供", "谢谢观看")


def _tidy(text: str) -> str:
    text = _TAG.sub("", text or "")
    text = _CJK_SPACE.sub("", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    for bad in _JUNK:
        if bad in re.sub(r"[^\w\u4e00-\u9fa5]", "", text):
            return ""
    return text


@register_asr("sensevoice")
class SenseVoice:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.name = "sensevoice/int8"
        self._model = None
        self._lock = threading.Lock()

    def _ensure(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            import sherpa_onnx

            d = find_dir("sensevoice", ("model.int8.onnx", "tokens.txt"))
            if d is None:
                raise RuntimeError("找不到 SenseVoice 模型，见 README「模型」一节")
            log.info("加载 SenseVoice：%s（%d 线程）", d, self.cfg.asr_threads)
            self._model = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(d / "model.int8.onnx"),
                tokens=str(d / "tokens.txt"),
                num_threads=self.cfg.asr_threads,
                language=self.cfg.asr_language,
                use_itn=self.cfg.asr_use_itn,
                debug=False,
            )
        return self._model

    def warmup(self) -> None:
        self._ensure()
        try:
            self.transcribe(np.zeros(16000, dtype=np.float32))
        except Exception:
            log.debug("warmup 失败（不影响使用）", exc_info=True)

    def transcribe(self, audio: np.ndarray) -> str:
        rec = self._ensure()
        if audio is None or audio.size == 0:
            return ""
        if audio.size < 16000 * 0.2 or rms(audio) < self.cfg.min_rms:
            return ""
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        peak = float(np.max(np.abs(audio)))
        if peak > 0.99:  # 削波会让识别断崖变差
            audio = audio / peak * 0.95
        try:
            with self._lock:
                s = rec.create_stream()
                s.accept_waveform(16000, audio)
                rec.decode_stream(s)
                raw = s.result.text
        except Exception:
            log.warning("识别失败，本段丢弃", exc_info=True)
            return ""
        return _tidy(raw)
