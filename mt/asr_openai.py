"""云厂商识别（OpenAI 兼容 /audio/transcriptions）—— 样板后端。

写这个文件的目的不只是「能调云」：它是一个**照着改**的样板，把接第三方识别
真正会踩的坑都摆出来了 —— 鉴权、multipart、超时、重试、失败不刷屏。
换成别家（阿里、火山、智谱、讯飞……）时，通常只要改 URL 和返回体的取值路径。

配置（写在 .env 里，Config 加载 .env 时已经进了环境变量）：

    MT_ASR_PROVIDER=openai
    MT_ASR_API_BASE=https://api.openai.com/v1
    MT_ASR_API_KEY=sk-...
    MT_ASR_API_MODEL=whisper-1
    MT_ASR_API_TIMEOUT=20          # 可选，单次请求超时（秒）
    MT_ASR_API_RETRIES=2           # 可选，超时 / 429 / 5xx 的重试次数

为什么默认不给你打开：会议音频是「说话人自己都未必愿意上传」的东西，
默认走本地模型是隐私上更安全的选择。要准、要方言、要行业词的时候再开。

为什么用标准库而不是 requests：这个文件要能被直接复制成一个新后端，
少一个依赖就少一个装不上的理由。requests 版只是把 _post 换掉而已。
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import urllib.error
import urllib.request
import uuid
import wave

import numpy as np

from .config import Config
from .providers import ProviderError, register_asr

log = logging.getLogger(__name__)

WAV_SR = 16000
_WS = re.compile(r"\s+")


def _num(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, "").strip() or default)
    except ValueError:
        return default


def to_wav(audio: np.ndarray) -> bytes:
    """16k float32 → 单声道 wav 字节。云接口基本都认 wav，也省得依赖 ffmpeg。"""
    pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(WAV_SR)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class _Retry(Exception):
    """可以重试的失败（超时、429、5xx）。"""


@register_asr("openai")
class OpenAICompatibleASR:
    """OpenAI 兼容接口。name 里带模型名，界面上能直接看出走的是云端还是本地。"""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.base = (os.getenv("MT_ASR_API_BASE", "").strip() or "").rstrip("/")
        self.key = os.getenv("MT_ASR_API_KEY", "").strip()
        self.model = os.getenv("MT_ASR_API_MODEL", "").strip() or "whisper-1"
        self.lang = getattr(cfg, "asr_language", "zh") or "zh"
        self.timeout = max(3.0, _num("MT_ASR_API_TIMEOUT", 20.0))
        self.retries = max(0, int(_num("MT_ASR_API_RETRIES", 2)))
        self.name = f"cloud/{self.model}"
        self._fails = 0
        # 配置不全当场抛，好让 session 降级回本地识别 —— 开会到一半才发现没稿子更糟
        if not self.base or not self.key:
            raise ProviderError(
                "MT_ASR_PROVIDER=openai 但没配 MT_ASR_API_BASE / MT_ASR_API_KEY，见 .env.example"
            )

    # ---------- 生命周期 ----------
    def warmup(self) -> None:
        """不做真握手：真握手要传音频，为了一个「能用吗」花一次请求不值得。
        配置错的第一句话就会失败，日志里能看到服务端原话。"""
        log.info("云识别就绪：%s（模型 %s，超时 %.0fs，重试 %d 次）",
                 self.base, self.model, self.timeout, self.retries)

    def transcribe(self, audio: np.ndarray) -> str:
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        if a.size < WAV_SR // 20:  # 50ms 以下没信息，不值得发一次请求
            return ""
        try:
            body = self._post(to_wav(a))
        except Exception as exc:  # noqa: BLE001
            self._complain(exc)
            return ""
        text = (body.get("text") or body.get("result") or "").strip()
        return _WS.sub(" ", text).strip()

    # ---------- 传输 ----------
    def _post(self, wav: bytes) -> dict:
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                return self._once(wav)
            except _Retry as exc:
                last = exc
                if attempt < self.retries:
                    # 简单退避：0.6s、1.2s……会议里第一句慢一点可以等，不能卡住
                    import time as _t

                    _t.sleep(0.6 * (attempt + 1))
        raise RuntimeError(f"重试 {self.retries} 次仍失败：{last}")

    def _once(self, wav: bytes) -> dict:
        boundary = "----mt" + uuid.uuid4().hex
        head: list[bytes] = []

        def field(name: str, value: str) -> None:
            head.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n".encode("utf-8")
            )

        field("model", self.model)
        if self.lang:
            field("language", self.lang)
        field("response_format", "json")
        head.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="seg.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode("utf-8")
            + wav
            + b"\r\n"
        )
        head.append(f"--{boundary}--\r\n".encode("utf-8"))

        req = urllib.request.Request(
            f"{self.base}/audio/transcriptions",
            data=b"".join(head),
            headers={
                "Authorization": f"Bearer {self.key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")[:300]
            except Exception:  # noqa: BLE001
                pass
            if exc.code in (408, 409, 429) or exc.code >= 500:
                raise _Retry(f"HTTP {exc.code} {body}") from exc
            # 401/403/400 重试也没用，把服务端原话带出来（key 错了、模型名错了都在这）
            raise RuntimeError(f"HTTP {exc.code} {body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise _Retry(str(exc)) from exc
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"返回体不是 JSON：{raw[:200]!r}") from exc

    def _complain(self, exc: Exception) -> None:
        """失败别对每一句都打一遍日志 —— 断网时一分钟能刷 20 条，什么都看不见。"""
        self._fails += 1
        if self._fails in (1, 10, 100) or self._fails % 200 == 0:
            log.error("云识别失败（第 %d 次，这一段没有文字）：%s", self._fails, exc)
