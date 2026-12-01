"""一次转写会话：把采集、断句、识别、声纹、稿子串起来，对外只暴露事件和快照。

CLI 和 Web 共用这一个类 —— 两边行为必须一致，否则「命令行能跑、网页跑不出来」
这种问题会反复出现。事件用队列往外抛，不直接回调，是因为采集线程和识别线程
并发，回调里做 IO（写 WebSocket）会把整条管线拖住。
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from typing import Callable

from .asr import SenseVoice
from .audio import LOCAL, REMOTE, Capture, FileReplay
from .config import Config
from .providers import ProviderError, build_asr, build_diarizer, build_diarizer_for
from .recorder import Recorder
from .settings import Settings
from .transcript import Entry, Transcript
from .vad import Segment

log = logging.getLogger(__name__)

# 自动起的名字（说话人1、说话人2…）。用户手改过的名字不匹配，不会被开关覆盖
_AUTO_NAME = re.compile(r"说话人\d+")


def _safe_asr(cfg: Config):
    """按配置造识别后端。名字写错时退回默认实现并记下来 ——
    开会中途因为一个环境变量拼错而没有稿子，比「跑着但录音质量差」更糟。"""
    try:
        return build_asr(cfg), ""
    except ProviderError as exc:
        log.error("识别后端不可用，退回 sensevoice：%s", exc)
        return SenseVoice(cfg), str(exc)


def _safe_diarizer(cfg: Config, channel: str):
    """按配置造分离后端。离线模型缺失时退回在线，而不是整段不分离。"""
    try:
        return build_diarizer(cfg, channel)
    except ProviderError as exc:
        log.error("分离后端不可用：%s", exc)
        if (getattr(cfg, "diarize_backend", "online") or "online").lower() != "online":
            log.warning("改用在线分离（%s 通道）", channel)
            try:
                return build_diarizer_for(cfg, channel, "online")
            except Exception as exc2:  # noqa: BLE001
                log.warning("在线分离也不可用：%s", exc2)
        return None


class Session:
    def __init__(
        self,
        cfg: Config,
        on_event: Callable[[dict], None] | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.cfg = cfg
        self.on_event = on_event
        self.settings = settings or Settings.load()
        # 后端都从注册表里拿（见 providers.py）。想换模型/接云厂商只改环境变量，
        # 这个类不需要知道具体是谁。
        self.asr, self.asr_note = _safe_asr(cfg)
        self.transcript = Transcript()
        self._q: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._capture: Capture | None = None
        self._running = False
        self._started_at = 0.0
        self._devices: dict[str, str] = {}
        self._trackers: dict = {}
        self._last_speaker: dict[str, str] = {}
        self._error = ""
        self._source = "实时采集"
        self._lock = threading.Lock()
        # 「收工」和「停止采集」不是一回事：停止采集之后，队列里可能还有几段没识别完。
        # 调用方要等的是这个事件，否则会在消费线程干完活之前就退出 / 取走半截稿子。
        self._finished = threading.Event()
        self._finished.set()
        self._stopping = False
        # 本地通道当前是不是「只有我一个人」。默认值来自配置，但允许会议中随时改 ——
        # 用户在台上当主会议设备时，一个麦克风里就是好几个人在说话，写死会全标成「我」。
        self.local_single = bool(cfg.local_single)
        self._notice = ""
        # 单模式下额外跑一套「影子声纹」：不给句子贴标签，只用来发现
        # 「麦克风里其实有好几个人」。确认之后直接把它扶正，已学到的人不丢。
        self._shadow = None
        # 影子声纹给每句话打的分组：[(稿子里的下标, 说话人编号)]。
        # 扶正时用它们把前面已经标成「我」的句子补回来 —— 不然会议开头几分钟
        # 一直错着，只能靠人工合并。
        self._pending: list[tuple[int, int]] = []
        # 「麦克风里像是有好几个人」这条提示只发一次。反复弹会变成噪音，
        # 而且用户既然没理它，说明要么不在意、要么已经手动切了。
        self._soft_notified = False
        # 软证据的具体数值，跟着快照发给前端 —— 好让顶栏那个开关一直亮着提示，
        # 而不是 12 秒 toast 一闪就没了（开会时人根本来不及看）。
        self._soft_hint: dict | None = None
        # 录音：每次开始转写新建一个会议文件夹，所有音频进这个文件夹
        self.recorder = Recorder(self.settings)
        # 离线分离（MT_DIARIZE_BACKEND=offline）要整段连续音频，所以额外攒一份滚动缓冲：
        # 每隔一会儿拿最近一段重跑全局聚类，回头纠正这段时间的标签。见 _offline_loop。
        self._roll: dict[str, object] = {}
        self._offline_stop = threading.Event()
        self._offline_thread: threading.Thread | None = None
        self._offline_on = False

    # ---------- 生命周期 ----------
    @property
    def running(self) -> bool:
        return self._running

    def warmup(self) -> None:
        self.asr.warmup()
        from .providers import asr_names, diar_names

        # 把「用的是什么、还能换成什么」打出来：换后端只改环境变量，
        # 不打印的话没人知道这个口子是开着的
        log.info(
            "后端：识别 %s（可选 %s）｜分离 %s（可选 %s）",
            self.asr.name, "/".join(asr_names()),
            (self.cfg.diarize_backend or "online").lower() if self.cfg.diarize else "关",
            "/".join(diar_names()),
        )
        for ch in (REMOTE, LOCAL):
            self._tracker(ch)
        self._shadow_tracker()  # 本地单模式下也会用到，别等到第一句话才加载模型

    def display(self, channel: str, speaker: str) -> tuple[str, str]:
        """返回 (key, 显示名)。

        key 必须是「通道|说话人」：两条通道的声纹库各自从说话人1 开始编号，
        只按名字会在面板上撞车 —— 本地说话人1 和远端说话人1 变成同一个颜色。
        """
        side = "本地" if channel == LOCAL else "远端"
        return f"{channel}|{speaker}", f"{side} · {speaker}"

    def _tracker(self, channel: str):
        if not self.cfg.diarize:
            return None
        if channel == LOCAL and self.local_single:
            return None
        if channel not in self._trackers:
            self._trackers[channel] = _safe_diarizer(self.cfg, channel)
        return self._trackers[channel]

    def _shadow_tracker(self):
        """单模式下的影子声纹：只观察、不贴标签。"""
        if not self.cfg.diarize:
            return None
        if not self.local_single:
            return None
        if self._shadow is None:
            # 影子只回答「麦克风里有没有第二个人」，这是逐句聚类的活；
            # 离线后端没有这个接口，所以这里显式要 online，不跟 MT_DIARIZE_BACKEND 走。
            try:
                self._shadow = build_diarizer_for(self.cfg, LOCAL, "online")
            except Exception as exc:  # noqa: BLE001
                log.warning("影子声纹不可用，本地通道不做多人提示：%s", exc)
                self._shadow = None
        return self._shadow

    def _promote_shadow(self, shadow, label: str) -> None:
        """影子声纹确认了「麦克风里不止一个人」：扶正，并明确告知用户（可一键退回）。"""
        self._shadow = None
        self.local_single = False
        self._trackers[LOCAL] = shadow
        n, _, _ = shadow.split_evidence()
        gap, _, _ = shadow.gap_stats()
        self._last_speaker[LOCAL] = label

        names = shadow.names()
        fixed = 0
        for idx, sid in self._pending:
            if not (0 <= idx < len(self.transcript.entries)):
                continue
            e = self.transcript.entries[idx]
            if e.channel == LOCAL and e.speaker == "我" and sid in names:
                e.speaker = names[sid]
                fixed += 1
        self._pending.clear()
        self._soft_notified = True   # 已经切了，别再提示「可能有多人」
        self._soft_hint = None

        text = (f"麦克风里听出 {n} 个人（可分性 {gap:.2f}），已自动切成「麦克风：多人」"
                + (f"，前面 {fixed} 句也按声纹补上了" if fixed else "")
                + "。如果其实只有你自己，点顶栏那个开关切回来")
        log.info(text)
        self._notice = text
        self._emit({"type": "notice", "text": text, "channel": LOCAL, "devices": dict(self._devices)})
        self._emit({"type": "mode", "local_single": False})
        self._emit({"type": "rebuild"})

    # ---------- 离线分离：滚动窗口重刷 ----------
    def _offline_tracker(self, channel: str):
        t = self._trackers.get(channel)
        return t if t is not None and getattr(t, "mode", "online") == "offline" else None

    def _start_offline(self) -> None:
        """离线后端不会在拿到每一句时就给结果，得自己起一个重刷线程。"""
        if not self.cfg.diarize:
            return
        if (self.cfg.diarize_backend or "online").lower() != "offline":
            return
        from .diar_offline import RollingAudio

        keep = max(120.0, float(getattr(self.cfg, "offline_keep_s", 600.0)))
        self._roll = {ch: RollingAudio(keep) for ch in (REMOTE, LOCAL)}
        self._offline_on = True
        self._offline_stop.clear()
        self._offline_thread = threading.Thread(
            target=self._offline_loop, daemon=True, name="mt-offline"
        )
        self._offline_thread.start()

    def _offline_loop(self) -> None:
        refresh = max(5.0, float(self.cfg.offline_refresh_s))
        # 第一轮别等满 30 秒：不跑就等于开场半分钟全标成「说话人1」，
        # 而这几句恰好是「谁先开口」最容易被注意到的地方。
        wait = min(refresh, 8.0)
        while not self._offline_stop.wait(wait):
            if not self._running:
                break
            try:
                n = self._refresh_offline()
                if n:
                    log.info("离线重刷：改了 %d 段的说话人", n)
            except Exception:
                log.exception("离线重刷失败，等下一轮")
            wait = refresh

    def _refresh_offline(self, final: bool = False) -> int:
        """拿最近一段音频重跑，然后按新结果纠正稿子。返回改了几段。"""
        window = max(10.0, float(self.cfg.offline_window_s))
        changed = 0
        for ch in list(self._roll):
            tracker = self._offline_tracker(ch)
            roll = self._roll.get(ch)
            if tracker is None or roll is None:
                continue
            if final:
                audio, t0 = roll.all()
            else:
                audio, t0 = roll.since(roll.end - window)
            if audio.size < 16000 * 2.5:  # 太短，聚类没有意义，等攒够
                continue
            turns = tracker.label_track(audio, 16000, start_at=t0)
            if turns:
                changed += self._apply_turns(ch, tracker, turns)
        return changed

    def _apply_turns(self, channel: str, tracker, turns) -> int:
        """把聚类结果贴回稿子：每句找重叠最多的 Turn。

        为什么要「重叠最多」而不是「取起点所在的 Turn」：一句话可能正好跨在换人点上
        （抢话时常见），取起点会把它判给上一个人，整句都错。取重叠最多至少能让
        主体那部分对。
        """
        names = tracker.names()
        changed = 0
        for e in list(self.transcript.entries):
            if e.channel != channel:
                continue
            best, best_ov = None, 0.0
            for t in turns:
                ov = min(e.end, t.end) - max(e.start, t.start)
                if ov > best_ov:
                    best, best_ov = t, ov
            if best is None or best_ov <= 0.05:
                continue
            name = names.get(best.speaker, "")
            if not name:
                continue
            e.uncertain = False  # 离线结果盖过「不确定」标记
            if name != e.speaker:
                e.speaker = name
                changed += 1
                if self._last_speaker.get(channel) == e.speaker:
                    self._last_speaker[channel] = name
        if changed:
            self._last_speaker[channel] = self._last_speaker.get(channel, "")
            # 整篇重画（前端收到 rebuild 会重新拉快照）。逐条改也行，但稿子已经被
            # 本地渲染过一次，逐条改要维护下标映射，整篇重画更不容易出错。
            self._emit({"type": "rebuild"})
            self._emit_speakers()
        return changed

    def _stop_offline(self) -> None:
        if self._offline_thread is None:
            return
        self._offline_stop.set()
        self._offline_thread.join(timeout=120)
        self._offline_thread = None

    def _maybe_soft_notice(self, shadow) -> None:
        """软证据：声音里像是有两个人，但证据不够硬 —— 只提示，不动标签。

        为什么这次不自动切：用户那批真实录音的可分性是 0.25，而实测单人的上限
        是 0.19、双人的下限是 0.53 —— 它夹在中间，属于「可能有两个，也可能只是
        一个人换了语气」。这时候自动切错，用户得一句句手动并回去，比不切烦得多；
        让他点一下开关，成本低得多。提示里带上数字，也方便他自己判断。
        """
        if self._soft_notified:
            return
        ok, gap = shadow.soft_split()
        if not ok:
            return
        self._soft_notified = True
        self._soft_hint = {"gap": round(gap, 3), "segments": len(shadow.vectors())}
        text = (
            f"麦克风里可能不止你一个人（可分性 {gap:.2f}，偏低）。"
            "如果确实有别人在说话，点顶栏「麦克风 · 只有我」切成「多人」；"
            "如果只有你自己，忽略这条。想分得更准，关掉系统「音频增强/降噪/自动增益」再试"
        )
        log.info(text)
        self._notice = text
        self._emit({"type": "notice", "text": text, "channel": LOCAL,
                    "devices": dict(self._devices), "split_hint": self._soft_hint})

    def reset(self) -> None:
        """开一场新的会：稿子清空，说话人也重新认（模型保持常驻，不重新加载）。

        不清的话，上一场（或上一次回放）的内容会和新内容混在同一份稿子里，
        时间段还会串——实测第一次用就撞上了。
        """
        self.transcript = Transcript()
        self._trackers = {}
        self._shadow = None
        self._last_speaker = {}
        self._error = ""
        self._stop_offline()
        for r in self._roll.values():
            r.clear()
        self._roll = {}
        self._offline_on = False
        # 下标指向 transcript.entries，稿子换了就得一起清，否则会去改上一场/上一段回放的句子
        self._pending.clear()
        self._soft_notified = False
        self._soft_hint = None
        self._emit_speakers()

    def start_live(self) -> None:
        if self._running:
            return
        self.reset()
        self._started_at = time.time()
        self._source = "实时采集"
        self._error = ""
        self._worker = threading.Thread(target=self._consume, daemon=True, name="mt-worker")
        self._worker.start()
        self.recorder = Recorder(self.settings)
        self.recorder.ensure()  # 开了录音就当场建会议文件夹，别等第一句话
        self._capture = Capture(self.cfg, self._on_segment, self._on_notice, self._on_frame)
        self._capture.start()
        self._devices = self._capture.devices
        self._running = True
        self._finished.clear()
        self._start_offline()
        self._emit({"type": "status", "phase": "running", "text": "正在转写，说话即可",
                    "devices": self._devices, "asr": self.asr.name,
                    "recording": self.recorder.summary()})

    def start_file(self, path: str, realtime: bool = False) -> None:
        if self._running:
            return
        self.reset()
        self._started_at = time.time()
        self._source = path
        self._error = ""
        self._worker = threading.Thread(target=self._consume, daemon=True, name="mt-worker")
        self._worker.start()
        self.recorder = Recorder(self.settings, tag="回放")
        self.recorder.ensure()
        self._running = True
        self._finished.clear()
        self._start_offline()

        def run():
            try:
                FileReplay(self.cfg, path, REMOTE, realtime).run(self._on_segment, self._on_frame)
            except Exception as exc:
                self._error = str(exc)
                log.exception("回放失败")
                self._emit({"type": "error", "text": f"回放失败：{exc}"})
            finally:
                self._finish()

        threading.Thread(target=run, daemon=True, name="mt-replay").start()
        self._emit({"type": "status", "phase": "running", "text": f"回放 {path}",
                    "devices": {REMOTE: path}, "asr": self.asr.name})

    def stop(self) -> Transcript:
        if self._capture is not None:
            self._capture.stop()
            self._capture = None
        self._finish()
        self.wait_done(120)
        return self.transcript

    def _finish(self) -> None:
        if self._finished.is_set() or self._stopping:
            return
        self._stopping = True
        worker = self._worker
        if worker is not None:
            self._q.put(None)  # 哨兵排在队尾，前面已入队的段还会被处理掉
            worker.join(timeout=120)
            self._worker = None
        # 离线后端要先跑完最后一次全量，才能说「稿子写完了」—— 放到 _finished 之后
        # 调用方会读到还没纠正的半截标签（实测：所有人都是「说话人1」）。
        self._offline_final()
        # running 要等队列真的吃完再置 False。提前置会让轮询方以为结束了，
        # 拿走半截稿子（实测停在 6/11 段）。
        self._running = False
        self._stopping = False
        self._finished.set()
        rec = self._close_recorder()
        self._emit({"type": "status", "phase": "idle",
                    "text": f"已停止，共 {len(self.transcript)} 段",
                    "recording": rec})
        self._emit_speakers()

    def _offline_final(self) -> None:
        """散会时的最后一次全量：拿缓冲区里剩下的全部音频重跑一遍。

        为什么不读录音文件：整轨 wav 这时还没 flush，读出来是半截；而且关录音的用户
        根本就没有那个文件。缓冲区本来就在内存里，长度够用（默认 10 分钟）。
        """
        if not self._offline_on:
            return
        self._stop_offline()
        try:
            n = self._refresh_offline(final=True)
            log.info("散会全量重刷：改了 %d 段的说话人", n)
        except Exception:
            log.exception("散会全量重刷失败")
        self._offline_on = False

    def _close_recorder(self) -> dict:
        """收尾录音：关文件、写 debug.json、（按设置）清理音频。"""
        try:
            debug = {
                "来源": self._source,
                "设备": dict(self._devices),
                "识别引擎": self.asr.name,
                "断句": f"{self.cfg.vad_provider} · 判停 {self.cfg.vad_min_silence_ms}ms",
                "说话人分离": self._backend_note(),
                "本地模式": "只有我" if self.local_single else "多人",
                "轨迹": self._traces(),
            }
            summary = self.recorder.close(debug)
        except Exception:
            log.exception("录音收尾失败")
            return {}
        if summary.get("dir"):
            tail = f"，已清理 {summary['removed']} 个音频" if summary.get("removed") else ""
            log.info("录音已收尾：%s（%s MB）%s", summary["dir"], summary.get("mb"), tail)
            self._notice = f"录音文件夹：{summary['dir']}" + tail
            self._emit({"type": "recording", "summary": summary})
        return summary

    def _backend_note(self) -> str:
        """写进 debug.json：这次到底用的哪个分离后端、哪个模型。"""
        if not self.cfg.diarize:
            return "关"
        backend = (self.cfg.diarize_backend or "online").lower()
        names = [getattr(t, "name", "") for t in self._trackers.values() if t is not None]
        if getattr(self, "asr_note", ""):
            return f"{backend} · {names[0] if names else '?'}（识别后端降级：{self.asr_note}）"
        return f"{backend} · {names[0]}" if names else backend

    def _traces(self) -> dict:
        """把两条通道的聚类证据记下来 —— 事后才知道「当时为什么分了两个人」。"""
        out: dict = {}
        for ch, tracker in self._trackers.items():
            if tracker is None:
                continue
            if getattr(tracker, "mode", "online") == "offline":
                # 离线后端没有「簇心 / 可分性」这些在线概念，记它能给出的东西
                out[ch] = {
                    "后端": tracker.name,
                    "模型": tracker.model,
                    "说话人": tracker.names(),
                    "轮次": len(tracker.turns()),
                }
                continue
            n, sim, fewest = tracker.split_evidence()
            gap, na, nb = tracker.gap_stats()
            out[ch] = {
                "簇数": n,
                "最小簇间余弦": round(sim, 3),
                "最小簇段数": fewest,
                "可分性": round(gap, 3),
                "两组段数": [na, nb],
                "说话人": tracker.names(),
            }
        if self._shadow is not None:
            n, sim, fewest = self._shadow.split_evidence()
            gap, na, nb = self._shadow.gap_stats()
            out["local_shadow"] = {
                "簇数": n,
                "最小簇间余弦": round(sim, 3),
                "最小簇段数": fewest,
                "可分性": round(gap, 3),
                "两组段数": [na, nb],
                "提示": "硬证据会自动切多人；软证据只提示不改标签",
            }
        return out

    def wait_done(self, timeout: float = 300) -> bool:
        """等消费线程把队列吃完。回放模式用它判断「真的跑完了」。"""
        return self._finished.wait(timeout)

    # ---------- 内部 ----------
    def _emit(self, event: dict) -> None:
        event.setdefault("ts", time.time())
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:
                log.debug("事件回调失败", exc_info=True)

    def _on_segment(self, channel: str, seg: Segment) -> None:
        self._q.put((channel, seg))

    def _on_frame(self, channel: str, mono, rate: int) -> None:
        """采集线程的每一帧都到这里 —— 整轨录音 + 离线分离的滚动缓冲。绝不抛异常回采集线程。"""
        if self._offline_on:
            roll = self._roll.get(channel)
            if roll is not None:
                try:
                    roll.push(mono, rate)
                except Exception:
                    log.debug("滚动缓冲写入失败", exc_info=True)
        try:
            self.recorder.on_frame(channel, mono, rate)
        except Exception:
            log.debug("整轨录音失败", exc_info=True)

    def _on_notice(self, note: dict) -> None:
        """采集层说「设备换了 / 静音了」。刷新设备名并转给界面。"""
        ch = note.get("channel", "")
        if note.get("device") and ch:
            self._devices[ch] = note["device"]
        self._notice = note.get("text", "")
        self._emit({
            "type": "notice",
            "text": self._notice,
            "channel": ch,
            "devices": dict(self._devices),
        })

    def _consume(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                break
            channel, seg = item
            try:
                self._handle(channel, seg)
            except Exception:
                log.exception("处理语音段失败")

    def _handle(self, channel: str, seg: Segment) -> None:
        text = self.asr.transcribe(seg.audio)
        if not text:
            return

        uncertain = False
        tracker = None
        sim = None
        clusters = None
        if channel == LOCAL and self.local_single:
            label = "我"
            # 单模式下也偷偷算声纹：只为了发现「麦克风里其实有好几个人」。
            # 不贴标签，所以就算算错了也不会污染稿子。
            shadow = self._shadow_tracker()
            if shadow is not None:
                hit = shadow.observe(seg.audio, seg.duration)
                if hit is not None:
                    sim = round(float(hit.score), 3)
                    if len(self._pending) > 600:  # 单人开长会时别无限攒
                        del self._pending[:200]
                    self._pending.append((len(self.transcript.entries), hit.speaker_id))
                if shadow.hard_split():
                    name = shadow.names().get(hit.speaker_id, "说话人1") if hit else "说话人1"
                    self._promote_shadow(shadow, name)
                    tracker, label, uncertain = shadow, name, True
                else:
                    self._maybe_soft_notice(shadow)
                clusters = shadow.count()
        else:
            label = ""
            tracker = self._tracker(channel)
            if tracker is not None and getattr(tracker, "mode", "online") == "offline":
                # 离线后端没有「逐句归属」，只能参考上一轮重刷的结果。还没重刷过就
                # 先用上一位说话人兜着并标「不确定」—— 30 秒内重刷会把它改对。
                label = tracker.provisional(seg.start, seg.end)
                clusters = tracker.count()
                if label:
                    self._last_speaker[channel] = label
                else:
                    label = self._last_speaker.get(channel, "")
                    uncertain = True
            elif tracker is not None:
                hit = tracker.observe(seg.audio, seg.duration)
                if hit is None:
                    label = self._last_speaker.get(channel, "")
                else:
                    label = tracker.names().get(hit.speaker_id, f"说话人{hit.speaker_id}")
                    uncertain = hit.uncertain
                    sim = round(float(hit.score), 3)
                    self._last_speaker[channel] = label
                clusters = tracker.count()
            label = label or "说话人1"

        entry = Entry(seg.start, seg.end, channel, label, text, uncertain)
        self.transcript.add(entry)
        # 落盘这段音频：识别错了、分人分错了，事后就靠它复现
        try:
            info = {"speaker": label, "text": text, "uncertain": uncertain,
                    "sim": sim, "clusters": clusters}
            if channel == LOCAL:
                info["local_mode"] = "只有我" if self.local_single else "多人"
            self.recorder.on_segment(channel, seg, info)
        except Exception:
            log.debug("段录音失败", exc_info=True)
        key, name = self.display(channel, label)
        self._emit({
            "type": "segment",
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "channel": channel,
            "speaker": label,
            "key": key,
            "name": name,
            "text": text,
            "uncertain": uncertain,
        })
        # 每条都推一次参会者列表：本地单人模式下没有 tracker，也要让「我」出现在右侧，
        # 否则「我」说了半天，发言占比里还是空的。
        self._emit_speakers()

    def speaker_list(self) -> list[dict]:
        """按 (通道, 说话人) 汇总。

        为什么要带通道：两条通道的 tracker 各自从「说话人1」开始编号，
        同名不同人是常态。前端拿 key 做重命名的定位，name 只用于显示。
        """
        acc: dict[tuple[str, str], float] = {}
        for e in self.transcript.entries:
            k = (e.channel, e.speaker)
            acc[k] = acc.get(k, 0.0) + max(0.0, e.end - e.start)
        total = sum(acc.values()) or 1.0
        out = []
        for (channel, speaker), sec in sorted(acc.items(), key=lambda kv: -kv[1]):
            side = "远端" if channel == REMOTE else "本地"
            out.append({
                "key": f"{channel}|{speaker}",
                "name": f"{side} · {speaker}",
                "speaker": speaker,
                "channel": channel,
                "seconds": round(sec, 1),
                "share": round(sec / total, 3),
            })
        return out

    def _emit_speakers(self) -> None:
        rows = self.speaker_list()
        self._emit({"type": "speakers", "list": rows, "count": len(rows)})

    # ---------- 对外查询 ----------
    def snapshot(self) -> dict:
        return {
            "running": self._running,
            "elapsed": round(time.time() - self._started_at, 1) if self._started_at else 0.0,
            "source": self._source,
            "devices": self._devices,
            "asr": self.asr.name,
            "vad": f"{self.cfg.vad_provider} · 判停 {self.cfg.vad_min_silence_ms}ms",
            "diarize": bool(self.cfg.diarize),
            "diarize_backend": (self.cfg.diarize_backend or "online").lower(),
            "local_single": self.local_single,
            "split_hint": self._soft_hint,
            "notice": self._notice,
            "recording": self.recorder.summary(),
            "settings": self.settings.as_dict(),
            "error": self._error,
            "entries": [
                {
                    "start": round(e.start, 2),
                    "end": round(e.end, 2),
                    "channel": e.channel,
                    "speaker": e.speaker,
                    "key": self.display(e.channel, e.speaker)[0],
                    "name": self.display(e.channel, e.speaker)[1],
                    "text": e.text,
                    "uncertain": e.uncertain,
                }
                for e in self.transcript.entries
            ],
            "speakers": self.speaker_list(),
        }

    def rename(self, key: str, new: str) -> bool:
        """改说话人名字，含已入账的历史条目和声纹库。

        key 形如 "remote|说话人1"。也接受「远端 · 说话人1」这种显示名，
        以及裸名「说话人1」，避免前端传错就整个失效。
        """
        new = (new or "").strip()
        key = (key or "").strip()
        if not new or not key:
            return False
        channel, speaker = self._split_key(key)

        changed = False
        for e in self.transcript.entries:
            if e.speaker == speaker and (not channel or e.channel == channel):
                e.speaker = new
                changed = True
        for ch, tracker in self._trackers.items():
            if tracker is None or (channel and ch != channel):
                continue
            for sid, name in tracker.names().items():
                if name == speaker:
                    tracker.rename(sid, new)
                    changed = True
            if self._last_speaker.get(ch) == speaker:
                self._last_speaker[ch] = new
        if changed:
            self._emit_speakers()
        return changed

    def export(self, path: str, fmt: str = "md") -> str:
        meta = {"时间": time.strftime("%Y-%m-%d %H:%M"), "来源": self._source}
        return self.transcript.export(path, fmt, title="会议记录", meta=meta)

    # ---------- 会议中要能改的三件事 ----------
    def set_local_mode(self, single: bool) -> bool:
        """本地通道「只有我一个人」还是「房间里好几个人」。

        你说自己是主会议设备、一屋子人对着你的麦克风说话时，必须关掉单人模式，
        否则所有人都会被标成「我」。切换会清掉本地那套声纹库重新认人 ——
        但只清本地，远端已经认出的人不受影响。
        """
        single = bool(single)
        if single == self.local_single:
            return True
        self.local_single = single
        self._trackers.pop(LOCAL, None)
        self._shadow = None
        self._last_speaker.pop(LOCAL, None)
        self._pending.clear()
        self._soft_notified = False
        self._soft_hint = None

        merged = 0
        if single:
            # 切回单人就把本地通道静音同步回去：只改自动起的名字（说话人N），
            # 用户自己改过的名字保留 —— 那是人给的信息，不能因为一个开关丢掉。
            for e in self.transcript.entries:
                if e.channel == LOCAL and _AUTO_NAME.fullmatch(e.speaker):
                    e.speaker = "我"
                    merged += 1
        text = (
            f"本地通道已切为「只有我」：{merged} 句已并回「我」" if single
            else "本地通道已切为「多人」：从现在起会区分麦克风里不同的人"
        )
        log.info(text)
        self._notice = text
        self._emit({"type": "notice", "text": text, "channel": LOCAL, "devices": dict(self._devices)})
        self._emit({"type": "mode", "local_single": single})
        if merged:
            self._emit({"type": "rebuild"})
        self._emit_speakers()
        return True

    def swap_device(self, channel: str, device: str = "") -> bool:
        """会议中换采集设备。device 留空 = 跟随系统当前默认设备。"""
        if self._capture is None:
            return False
        ok = self._capture.swap(channel, (device or "").strip())
        if ok:
            side = "麦克风" if channel == LOCAL else "扬声器"
            text = f"正在把{side}切换到「{device}」" if device else f"正在把{side}切回系统默认设备"
            self._notice = text
            self._emit({"type": "notice", "text": text, "channel": channel, "devices": dict(self._devices)})
        return ok

    def merge(self, src_key: str, dst_key: str) -> bool:
        """把一个人的所有发言并入另一个人。

        典型场景有两个：换麦克风后声纹漂了、同一个人被拆成两个人；
        以及你把本地从「单人」改成「多人」时，前面那些「我」要并回来。
        改名解决不了这个 —— 改名是「换标签」，合并是「两个人其实是一个人」。
        """
        src_ch, src_name = self._split_key(src_key)
        dst_ch, dst_name = self._split_key(dst_key)
        if not src_name or not dst_name or src_name == dst_name:
            return False
        if src_ch and dst_ch and src_ch != dst_ch:
            return False  # 跨通道不合并：远端和本地是两套声纹，物理上就是两个人在说话
        channel = src_ch or dst_ch or REMOTE

        changed = False
        for e in self.transcript.entries:
            if e.channel == channel and e.speaker == src_name:
                e.speaker = dst_name
                changed = True

        tracker = self._trackers.get(channel)
        if tracker is not None:
            ids = {n: sid for sid, n in tracker.names().items()}
            a, b = ids.get(src_name), ids.get(dst_name)
            if a is not None and b is not None:
                tracker.merge(a, b)
                changed = True
        if self._last_speaker.get(channel) == src_name:
            self._last_speaker[channel] = dst_name
        if changed:
            text = f"已把「{src_name}」的发言并入「{dst_name}」"
            log.info(text)
            self._notice = text
            self._emit({"type": "notice", "text": text, "channel": channel, "devices": dict(self._devices)})
            self._emit_speakers()
        return changed

    def _split_key(self, key: str) -> tuple[str, str]:
        key = (key or "").strip()
        if not key:
            return "", ""
        if "|" in key:
            ch, sp = key.split("|", 1)
            return ch, sp.strip()
        for side, ch in (("远端 · ", REMOTE), ("本地 · ", LOCAL)):
            if key.startswith(side):
                return ch, key[len(side):].strip()
        return "", key
