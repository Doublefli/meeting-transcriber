"""离线说话人分离：sherpa-onnx 官方 pyannote 分割 + 全局聚类（可选后端）。

和默认的 online 后端是**两种不同算法**，不是同一个东西换了个模型：

  online   断句（Silero VAD）→ 每段算声纹 → 逐句在线归属，簇心滑动平均。
           说完 0.3 秒就出标签，但只往前看：开头分错了，后面很难纠回来。
  offline  帧级分割模型直接找「换人点」→ 每块算声纹 → 全局聚类（自动估人数）。
           更准，尤其抢话、插话、长停顿之后；代价是必须攒够一段音频才能算。

所以接进实时链路的方式是「滚动窗口重刷」：每 refresh 秒拿最近 window 秒重跑一次，
用新结果回头纠正这段时间的标签；散会时再对缓冲区里剩下的全部音频跑一次。
标签会晚 20 秒左右才定下来 —— 这是离线算法的固有代价，不是 bug。

用真实录音对比过的结论（tools/bench_diar.py，144822 那批笔记本麦克风录音）：
官方算法同样分不出两个人的时候，就别再怀疑实现或模型了，是音频里没剩可分信息。
详见 docs/diarization-comparison.md。
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import Config, find_dir
from .providers import ProviderError, register_diarizer
from .speakers import DEFAULT_MODEL, MODEL_PRESETS, embed_audio, resolve_extractor
from .vad import resample

log = logging.getLogger(__name__)

SR = 16000


@dataclass
class Turn:
    """一段「谁在说」——时间轴和稿子用同一套绝对秒数（相对本次采集开始）。"""

    start: float
    end: float
    speaker: int

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class RollingAudio:
    """按通道攒最近的音频，并记住「缓冲区第 0 个样本是第几秒」。

    为什么要攒原始音频而不是复用已经断好的段：离线模型要靠**连续的**波形找换人点，
    把 VAD 切出来的段首尾拼起来，时间轴就乱了（缺口被吃掉），边界全错位。
    所以这里从采集线程逐帧拿，保持时间轴连续。

    为什么要封顶：16k 单声道 float32 是 64 KB/s，一小时就 230 MB —— 开会两小时能把
    内存吃掉一半。默认只留最近 10 分钟（约 38 MB）。超过之后丢最旧的，
    编号靠质心匹配保持稳定，所以丢掉的部分不影响「后面还认得同一个人」。

    为什么按块存而不是一个大数组：push 是采集线程每 32ms 调一次，往 38 MB 的数组上
    做 np.concatenate 等于每 32ms 搬 38 MB 内存（1 GB/s 起），纯粹白烧。按块追加、
    读取时再拼，成本就摊到那 30 秒一次的 label_track 上。
    """

    def __init__(self, max_s: float = 900.0) -> None:
        self.max_s = float(max_s)
        self._chunks: deque[np.ndarray] = deque()
        self._n = 0
        self.end = 0.0  # 已收到的总时长（绝对秒）
        self._lock = threading.Lock()

    @property
    def start(self) -> float:
        with self._lock:
            return self.end - self._n / SR

    def push(self, mono, rate: int) -> None:
        a = np.asarray(mono, dtype=np.float32).reshape(-1)
        if a.size == 0:
            return
        if rate != SR:
            a = resample(a, rate, SR)
        cap = max(SR, int(self.max_s * SR))
        with self._lock:
            self.end += a.size / SR  # 收到多少算多少，和丢不丢旧数据无关
            if a.size > cap:  # 一帧就超上限（正常不会，防御一下）
                a = a[-cap:]
            self._chunks.append(a)
            self._n += a.size
            # 留到「再丢一块就不够 cap」为止，别一次清空
            while self._n - self._chunks[0].size >= cap:
                self._n -= self._chunks.popleft().size

    def _flat(self) -> np.ndarray:
        """拼成连续数组（调用方持锁）。只在读取时做，一次 30 秒。"""
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        if len(self._chunks) == 1:
            return self._chunks[0]
        return np.concatenate(list(self._chunks))

    def since(self, t: float) -> tuple[np.ndarray, float]:
        """拿 t 秒之后到最新的音频，以及这段音频的绝对起点。"""
        with self._lock:
            buf = self._flat()
            start = self.end - buf.size / SR
            i0 = min(buf.size, int(max(0.0, t - start) * SR))
            return buf[i0:].copy(), start + i0 / SR

    def all(self) -> tuple[np.ndarray, float]:
        with self._lock:
            buf = self._flat()
            return buf.copy(), self.end - buf.size / SR

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._n = 0
            self.end = 0.0


@dataclass
class _Centroid:
    vec: np.ndarray
    weight: float = 1.0
    name: str = ""
    history: list = field(default_factory=list)


class SherpaOfflineDiarizer:
    """mode=offline：一次调用返回整段音频的「谁在什么时候说」。"""

    mode = "offline"

    def __init__(self, cfg: Config, channel: str = "remote") -> None:
        self.cfg = cfg
        self.channel = channel
        self.name = "sherpa-offline/pyannote3"
        self.model = ""
        self.same_th = 0.5  # 加载模型后按预设改（见 speakers.MODEL_PRESETS）
        self._sd = None
        self._ex = None
        # RLock：provisional() 持锁时会顺手读 names()，普通 Lock 会自己把自己锁死
        self._lock = threading.RLock()
        self._centroids: dict[int, _Centroid] = {}
        self._next_id = 1
        self._turns: list[Turn] = []
        self._last_audio_s = 0.0

    # ---------- 模型 ----------
    def _ensure(self):
        if self._sd is not None:
            return self._sd
        with self._lock:
            if self._sd is None:
                import sherpa_onnx as so

                rel = getattr(self.cfg, "offline_model", "") or "diar/sherpa-onnx-pyannote-segmentation-3-0"
                d = find_dir(rel, ("model.onnx",))
                if d is None:
                    raise ProviderError(
                        f"没找到离线分离模型（{rel}/model.onnx）。"
                        "下载见 README「模型」一节；或者把 MT_DIARIZE_BACKEND 改回 online"
                    )
                ex, used = resolve_extractor(self.cfg)
                self._ex = ex
                self.model = used
                p = MODEL_PRESETS.get(used, MODEL_PRESETS[DEFAULT_MODEL])
                self.same_th = float(self.cfg.diarize_threshold or p["threshold"])

                conf = so.OfflineSpeakerDiarizationConfig(
                    segmentation=so.OfflineSpeakerSegmentationModelConfig(
                        pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(
                            model=str(d / "model.onnx")
                        ),
                        num_threads=int(getattr(self.cfg, "offline_threads", 4)),
                    ),
                    embedding=so.SpeakerEmbeddingExtractorConfig(
                        model=str(find_dir_rel(used)),  # 和在线后端同一个声纹模型
                        num_threads=int(getattr(self.cfg, "diarize_threads", 4)),
                    ),
                    # num_clusters = -1 → 让它自己估人数。写死人数在会议里必错：
                    # 人数是先验未知的，而且中途会有人进出。
                    clustering=so.FastClusteringConfig(num_clusters=-1, threshold=0.5),
                    # 0.3 秒以下的话不算一轮（喘气、咳嗽、"嗯"），0.5 秒以上的间隙才断开
                    min_duration_on=0.3,
                    min_duration_off=0.5,
                )
                self._sd = so.OfflineSpeakerDiarization(conf)
                if self._sd.sample_rate != SR:
                    raise ProviderError(f"离线分离模型要求 {self._sd.sample_rate} Hz，与链路不符")
                log.info(
                    "[%s] 离线分离就绪：%s + %s（同人门限 %.2f）",
                    self.channel, rel, used, self.same_th,
                )
        return self._sd

    def warmup(self) -> None:
        self._ensure()

    # ---------- 主干 ----------
    def label_track(self, audio, sample_rate: int = SR, start_at: float = 0.0) -> list[Turn]:
        """整段音频 → 一串 Turn。start_at 是这段音频第 0 个样本的绝对秒数。

        返回的 speaker 是**跨调用稳定**的编号：模型的聚类编号只在一次调用内有意义，
        每次重刷都会变（这次是 0/1，下次可能是 1/0），直接拿去贴标签会让整篇稿子
        每隔 20 秒换一轮人名。所以这里按簇心做一次再匹配。
        """
        sd = self._ensure()
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        if a.size < SR * 0.5:
            return []
        if sample_rate != SR:
            a = resample(a, sample_rate, SR)

        raw = sd.process(a).sort_by_start_time()
        groups: dict[int, list] = {}
        for s in raw:
            groups.setdefault(int(s.speaker), []).append(s)

        # 先处理时长最长的一组：它最可能是「主要说话人」，先给它占号，
        # 后面短的那些就容易匹配到已有编号，而不是各自新建一个。
        order = sorted(groups, key=lambda k: -sum(x.duration for x in groups[k]))
        remap: dict[int, int] = {}
        for k in order:
            vec = self._group_vector(a, groups[k])
            if vec is None:
                continue
            remap[k] = self._assign(vec, sum(x.duration for x in groups[k]))

        turns = [
            Turn(start_at + float(s.start), start_at + float(s.end), remap.get(int(s.speaker), 0))
            for s in raw
            if int(s.speaker) in remap
        ]
        self._merge_lookalikes()
        with self._lock:
            self._turns = turns
            self._last_audio_s = a.size / SR
        return turns

    # ---------- 编号稳定 ----------
    def _group_vector(self, audio: np.ndarray, segs) -> np.ndarray | None:
        """一个簇的全部音频 → 一个向量。

        不整段平均：一簇可能有几十秒、跨好几个句子，里面有停顿有换气。
        按 1.5 秒窗分别算再平均，和在线后端（speakers.SpeakerTracker.chunks_of）同一套做法，
        这样两边的门限才有可比性。
        """
        win = int(getattr(self.cfg, "diarize_window_ms", 1500) * SR / 1000) or SR
        vecs: list[np.ndarray] = []
        for s in segs:
            part = audio[max(0, int(s.start * SR)) : int(s.end * SR)]
            if part.size < win // 2:
                continue
            n = part.size // win
            if n <= 2:
                mid = max(0, (part.size - win) // 2)
                picks = [part[mid : mid + win]]
            else:
                picks = [part[k * win : (k + 1) * win] for k in (1, n - 1)]
            vecs.extend(embed_audio(self._ex, w) for w in picks)
            if len(vecs) >= 12:  # 12 窗 ≈ 18 秒就够稳了，再多只是变慢
                break
        if not vecs:
            return None
        v = np.mean(vecs, axis=0)
        return v / (np.linalg.norm(v) + 1e-9)

    def _assign(self, vec: np.ndarray, duration: float) -> int:
        with self._lock:
            best, best_sim = 0, -1.0
            for sid, c in self._centroids.items():
                sim = float(np.dot(vec, c.vec))
                if sim > best_sim:
                    best, best_sim = sid, sim
            if best and best_sim >= self.same_th:
                c = self._centroids[best]
                # 按时长加权滑动平均：长的那次更可信，但别忘掉前面（人声会随状态漂）
                w = c.weight + max(0.5, duration)
                c.vec = (c.vec * c.weight + vec * max(0.5, duration)) / w
                c.vec = c.vec / (np.linalg.norm(c.vec) + 1e-9)
                c.weight = min(w, 300.0)
                return best
            sid = self._next_id
            self._next_id += 1
            self._centroids[sid] = _Centroid(vec, weight=max(0.5, duration), name=f"说话人{sid}")
            return sid

    def _merge_lookalikes(self) -> None:
        """两个编号其实是同一个人（跨窗口匹配漏了）→ 合并。开会时人声会漂，必须收。"""
        with self._lock:
            ids = sorted(self._centroids, key=lambda k: -self._centroids[k].weight)
            for i, a in enumerate(ids):
                if a not in self._centroids:
                    continue
                for b in ids[i + 1 :]:
                    if b not in self._centroids:
                        continue
                    if float(np.dot(self._centroids[a].vec, self._centroids[b].vec)) >= self.same_th:
                        self._fold(b, a)

    def _fold(self, src: int, dst: int) -> None:
        """把 src 并到 dst（调用方持锁）。"""
        c = self._centroids.pop(src, None)
        d = self._centroids.get(dst)
        if c is None or d is None:
            return
        w = c.weight + d.weight
        d.vec = (d.vec * d.weight + c.vec * c.weight) / w if w else d.vec
        d.vec = d.vec / (np.linalg.norm(d.vec) + 1e-9)
        d.weight = min(w, 300.0)
        for t in self._turns:
            if t.speaker == src:
                t.speaker = dst
        log.debug("[%s] 合并说话人 %s → %s", self.channel, src, dst)

    # ---------- 对外接口（和在线后端同名的那几个）----------
    def provisional(self, start: float, end: float) -> str:
        """实时链路用：这段音频落在上一次结果里的哪个 Turn 上。

        第一次重刷之前没有结果，返回空串，让上层用「上一次说的人 / 说话人1」兜底。
        """
        with self._lock:
            turns, names = list(self._turns), self.names()
        best, best_ov = "", 0.0
        for t in turns:
            ov = min(end, t.end) - max(start, t.start)
            if ov > best_ov:
                best_ov, best = ov, names.get(t.speaker, "")
        return best

    def turns(self) -> list[Turn]:
        with self._lock:
            return list(self._turns)

    def count(self) -> int:
        with self._lock:
            return len(self._centroids)

    def names(self) -> dict[int, str]:
        with self._lock:
            return {sid: c.name for sid, c in self._centroids.items()}

    def rename(self, speaker_id: int, name: str) -> bool:
        with self._lock:
            c = self._centroids.get(int(speaker_id))
            if c is None:
                return False
            c.name = name
            return True

    def merge(self, src: int, dst: int) -> bool:
        with self._lock:
            if src == dst or src not in self._centroids or dst not in self._centroids:
                return False
            self._fold(int(src), int(dst))
            return True


def find_dir_rel(model_name: str) -> str:
    """声纹模型文件路径（离线配置里要的是文件，不是目录）。"""
    from .speakers import MODEL_FILES
    from .config import find_file

    p = find_file(MODEL_FILES.get(model_name, ""))
    if p is None:
        raise ProviderError(f"找不到声纹模型 {model_name}，见 README「模型」")
    return str(p)


@register_diarizer("offline")
def _offline_backend(cfg: Config, channel: str = "remote"):
    """可选后端：sherpa-onnx 官方离线分离。会话会用滚动窗口重刷来纠标签。"""
    if not getattr(cfg, "diarize", True):
        return None
    d = SherpaOfflineDiarizer(cfg, channel)
    d.warmup()  # 加载失败当场抛 ProviderError，让上层降级到 online
    return d
