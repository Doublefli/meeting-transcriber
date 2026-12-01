"""把会议音频落盘，供事后排查。

解决的问题很具体：识别错了、声纹分不出人，光看稿子永远说不清是「模型不行」
还是「这一段音频本身就烂」（远场、混响、两人抢话、被系统静音）。有音频就能复现。

每次开始转写建一个文件夹：

    recordings/20261130-142600_周会/
        README.txt            这个文件夹里都是什么
        manifest.jsonl        每段一行：谁、什么时候、说了什么、算出来的分数
        debug.json            这次会话的配置、设备、各通道证据
        segments/0001_local_12.30-15.20.wav
        full_local.wav        整轨（可选，体积大，排查断句问题才需要）
        full_remote.wav

三条设计约束：
  - **不能拖慢转写**。写盘在采集/处理线程里，全部 try 掉，出错就关掉录音，
    继续转写 —— 录音是辅助，不是主链路。
  - **懒创建**。没开录音就不建目录，别在用户目录里留一堆空文件夹。
  - **文件名只用 ASCII**。中文名在压缩包、命令行、第三方工具里迟早出事，
    真名放 manifest 里。
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import time
import wave
from pathlib import Path

import numpy as np

from .settings import Settings
from .vad import SR, resample

log = logging.getLogger(__name__)

# 整轨音频的上限。超了就只留段文件 —— 8 小时会议不至于把盘写满
MAX_FULL_BYTES = 6 * 1024 ** 3

_BAD = re.compile(r'[\\/:*?"<>|\s]+')

README = """这个文件夹是一次会议转写留下的现场。

manifest.jsonl   每段一行 JSON：通道、说话人、起止时间、识别文本、声纹分数。
                 排查「某个字识别错了」时，直接按时间找到对应的 wav。
debug.json       这次会话的配置、用的设备、模型、各通道聚类的证据。
segments/*.wav   送到识别模型的那一段音频（已经过断句、首尾补齐、起音点校准），
                 16k 单声道。文件名里的数字是段序号和起止秒数。
full_local.wav   麦克风整轨（原始、未经断句），用来复现「断句切错了」。
full_remote.wav  扬声器回环整轨。

复现方式：
    python diag.py <这个文件夹>

那段音频不适合留（涉密、涉个人信息）时，删掉两个 full_*.wav 和 segments/ 即可，
manifest.jsonl 保留下来仍然能看出「哪句话、多久、谁」。
"""


def _safe(name: str, limit: int = 40) -> str:
    name = _BAD.sub("_", (name or "").strip())
    return name.strip("_")[:limit]


class Recorder:
    def __init__(self, settings: Settings, tag: str = "") -> None:
        self.settings = settings
        self.tag = tag  # 放在文件夹名最后，比如「回放」，方便区分实时和回放
        self.dir: Path | None = None
        self._lock = threading.Lock()
        self._wavs: dict[str, wave.WaveWrite] = {}
        self._manifest = None
        self._seg_no = 0
        self._n_bytes = 0
        self._n_segments = 0
        self._errors = 0
        self._t0 = time.time()
        self._secs: dict[str, float] = {}
        self._dead = False  # 写盘连续失败就整体关掉，别每条都试一次
        self.meta: dict = {}

    # ---------- 生命周期 ----------
    @property
    def enabled(self) -> bool:
        return bool(self.settings.save_audio) and not self._dead

    def folder_name(self) -> str:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        bits = [stamp]
        prefix = _safe(self.settings.session_prefix)
        if prefix:
            bits.append(prefix)
        tag = _safe(self.tag)
        if tag:
            bits.append(tag)
        return "_".join(bits)

    def ensure(self) -> Path | None:
        """第一次真正要写东西时才建目录（没开录音就不该留空文件夹）。"""
        if not self.enabled:
            return None
        with self._lock:
            if self.dir is not None:
                return self.dir
            try:
                base = self.settings.base_dir
                base.mkdir(parents=True, exist_ok=True)
                d = base / self.folder_name()
                (d / "segments").mkdir(parents=True, exist_ok=True)
                (d / "README.txt").write_text(README, encoding="utf-8")
                self._manifest = open(d / "manifest.jsonl", "a", encoding="utf-8")
                self.dir = d
                log.info("录音目录：%s", d)
            except Exception:
                log.warning("录音目录建不了，关掉本次录音", exc_info=True)
                self._dead = True
                return None
            return self.dir

    # ---------- 整轨 ----------
    def on_frame(self, channel: str, mono: np.ndarray, rate: int = 48000) -> None:
        """采集线程逐帧调用。mono 是该通道的原始采样（默认 48k float32）。"""
        if not self.enabled or not self.settings.full_audio:
            return
        if self._n_bytes > MAX_FULL_BYTES:
            return
        d = self.ensure()
        if d is None:
            return
        try:
            pcm = np.asarray(mono, dtype=np.float32).reshape(-1)
            if rate != SR:
                pcm = resample(pcm, rate)
            data = (np.clip(pcm, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        except Exception:
            self._fail("整轨转码失败")
            return
        with self._lock:
            try:
                w = self._wavs.get(channel)
                if w is None:
                    path = d / f"full_{channel}.wav"
                    w = wave.open(str(path), "wb")
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(SR)
                    self._wavs[channel] = w
                    log.info("开始写整轨：%s", path.name)
                w.writeframesraw(data)
            except Exception:
                self._fail("整轨写入失败")
                return
            self._n_bytes += len(data)
            self._secs[channel] = self._secs.get(channel, 0.0) + (len(data) / 2 / SR)

    # ---------- 段 ----------
    def on_segment(self, channel: str, seg, info: dict) -> None:
        """处理线程每段调用。seg 是 vad.Segment，info 里带说话人、文本、分数。"""
        if not self.enabled:
            return
        d = self.ensure()
        if d is None:
            return
        with self._lock:
            self._seg_no += 1
            n = self._seg_no
        dur = max(0.0, seg.end - seg.start)
        # 时间用「厘秒」整数（001230 = 12.30s）：不带小数点，排序稳，任何工具都不会
        # 把文件名里的点当成扩展名分隔符
        cs0, cs1 = int(round(seg.start * 100)), int(round(seg.end * 100))
        name = f"{n:04d}_{channel}_{cs0:07d}-{cs1:07d}.wav"
        path = d / "segments" / name
        try:
            audio = np.clip(np.asarray(seg.audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR)
                w.writeframes((audio * 32767).astype("<i2").tobytes())
        except Exception:
            self._fail("段音频写入失败")
            return

        row = {
            "i": n,
            "channel": channel,
            "speaker": info.get("speaker", ""),
            "start": round(float(seg.start), 2),
            "end": round(float(seg.end), 2),
            "dur": round(dur, 2),
            "uncertain": bool(info.get("uncertain")),
            "text": info.get("text", ""),
            "peak": round(float(getattr(seg, "peak", 0.0)), 4),
            "file": f"segments/{name}",
        }
        # 声纹那边能看到的东西都记下来：事后才知道「当时为什么分了两个人」
        for k in ("sim", "second", "clusters", "local_mode"):
            if k in info:
                row[k] = info[k]
        with self._lock:
            try:
                if self._manifest is not None:
                    self._manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
                    self._manifest.flush()
            except Exception:
                self._fail("清单写入失败")
                return
            self._n_bytes += path.stat().st_size if path.exists() else 0
            self._n_segments += 1

    def _fail(self, why: str) -> None:
        self._errors += 1
        if self._errors >= 3:
            self._dead = True
            log.warning("录音连续失败（%s），本次会话停止录音，转写照常", why)
        else:
            log.warning("录音出错：%s", why, exc_info=True)

    # ---------- 收尾 ----------
    def close(self, debug: dict | None = None) -> dict:
        """关文件、写 debug.json、（可选）清理音频。返回给界面用的摘要。"""
        with self._lock:
            for ch, w in list(self._wavs.items()):
                try:
                    w.close()
                except Exception:
                    pass
                self._wavs.pop(ch, None)
            if self._manifest is not None:
                try:
                    self._manifest.close()
                except Exception:
                    pass
                self._manifest = None

        d = self.dir
        removed = 0
        if d is not None:
            payload = {
                "开始": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self._t0)),
                "时长秒": round(time.time() - self._t0, 1),
                "段数": self._n_segments,
                "各通道整轨秒数": {k: round(v, 1) for k, v in self._secs.items()},
                "写入字节": self._n_bytes,
                "录音错误次数": self._errors,
                **(debug or {}),
            }
            try:
                (d / "debug.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            except Exception:
                log.debug("debug.json 写入失败", exc_info=True)

            if self.settings.clean_on_stop:
                removed = self.clean_audio(d)

        out = {
            "dir": str(d) if d else "",
            "segments": self._n_segments,
            "mb": round(self._n_bytes / 1024 / 1024, 1),
            "removed": removed,
            "errors": self._errors,
        }
        if d is not None:
            out["mb"] = round(self.size_bytes() / 1024 / 1024, 1)
        return out

    def clean_audio(self, d: Path | None = None) -> int:
        """删掉音频，留下清单和 debug。返回删掉的文件数。"""
        d = d or self.dir
        if d is None:
            return 0
        n = 0
        for p in sorted(d.glob("*.wav")):
            try:
                p.unlink()
                n += 1
            except Exception:
                pass
        seg_dir = d / "segments"
        if seg_dir.is_dir():
            for p in sorted(seg_dir.glob("*.wav")):
                try:
                    p.unlink()
                    n += 1
                except Exception:
                    pass
            try:
                shutil.rmtree(seg_dir)  # 空目录也删掉，别留个空壳
            except Exception:
                pass
        try:
            (d / "CLEANED.txt").write_text(
                "音频已在会议结束后按设置清理，manifest.jsonl 和 debug.json 保留。\n",
                encoding="utf-8",
            )
        except Exception:
            pass
        if n:
            log.info("已清理 %d 个录音文件（保留清单）", n)
        return n

    def size_bytes(self) -> int:
        if self.dir is None:
            return 0
        total = 0
        for p in self.dir.rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except Exception:
                pass
        return total

    def summary(self) -> dict:
        d = self.dir
        return {
            "dir": str(d) if d else "",
            "segments": self._n_segments,
            "mb": round(self.size_bytes() / 1024 / 1024, 1),
            "errors": self._errors,
        }
