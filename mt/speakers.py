"""说话人分离：声纹向量 + 在线聚类，每个通道一套。

为什么是「在线」而不是把整场音频丢给聚类模型：会议正在进行，稿子要边开边出。
代价是聚类结果会随信息增多而修正，所以要允许人工改名，并以「改名即锁定」收尾。

几条实测约束（数字来自 asr_lab/bench_speaker.py）：
  - 同一人 3 秒段之间余弦 0.83（干净语料）、0.73（带背景音乐的真实录音，最低 0.33）
  - 不同人之间 0.06，质心之间 0.089
  - 但**必须先断句再算声纹**：不做 VAD、按固定 3 秒切块时，
    音乐和掌声混进来会把同人相似度拉到 0.02，聚类直接崩
  - 短于 0.8 秒的段不可靠（同人只有 0.57），所以默认 700ms 以下不参与判定
"""

from __future__ import annotations

import logging
import threading
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .config import Config, find_file
from .providers import register_diarizer

log = logging.getLogger(__name__)

# 声纹模型固定吃 16k 单声道（embed() 里写死的采样率），切窗也按它算样本数
WIN_SR = 16000


@dataclass
class SpeakerHit:
    speaker_id: int
    score: float
    is_new: bool = False
    uncertain: bool = False


@dataclass
class SpeakerStat:
    speaker_id: int
    name: str = ""
    segments: int = 0
    seconds: float = 0.0
    last_seen: float = 0.0

    def label(self) -> str:
        return self.name or f"说话人{self.speaker_id}"


@dataclass(eq=False)
class _Cluster:
    """eq=False：质心是 numpy 数组，默认的 dataclass 相等性会拿数组做 == 比较，
    一进 list.remove() 就抛「truth value of an array is ambiguous」。按身份比。"""

    centroid: np.ndarray
    count: int = 1
    seconds: float = 0.0
    stat: SpeakerStat = field(default=None)  # type: ignore[assignment]


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def kmeans2(V: np.ndarray, iters: int = 12) -> np.ndarray:
    """最简 2 类划分。用最不相似的两个点当初始中心，够稳，也够快。"""
    C = V @ V.T
    i, j = np.unravel_index(int(np.argmin(C)), C.shape)
    cent = [V[i], V[j]]
    labels = np.zeros(len(V), dtype=int)
    for _ in range(iters):
        sims = np.stack([V @ c for c in cent], axis=1)
        labels = np.argmax(sims, axis=1)
        for k in range(2):
            m = labels == k
            if m.sum():
                c = V[m].mean(axis=0)
                cent[k] = c / (np.linalg.norm(c) + 1e-9)
    return labels


# 可分性的三档。数字来自实测标定（WeSpeaker + 段内 1.5 秒窗，见 tools/calib_gap.py）：
#   干净单人（272 秒带 BGM）            gap 中位 0.03 / 最大 0.05
#   干净双人                            gap 0.43~0.44
#   本机笔记本阵列麦 · 只有一个人        gap 中位 0.26 / 最大 0.27   ← 注意这个
#   本机笔记本阵列麦 · 两个人            gap 中位 0.19 / 最大 0.38
# 最后两行**重叠**，这是硬事实：这台麦的音频里，「同一个人的自然波动」比「两个人之间的
# 差距」还大。所以在这类设备上不该自动切 —— 切了就是猜；只提示，人来点一下。
HARD_GAP = 0.40   # 硬证据：确实有好几个人，可以自动切（干净音频能过，烂麦过不了）
SOFT_GAP = 0.20   # 软证据：像是有两个人，但不敢替你改标签，只提示
MIN_VECTORS = 12  # 少于这个样本量不算数：实测 4 段就能偶然凑出 0.41


def split_stats(vectors: list[np.ndarray] | np.ndarray, iters: int = 12) -> tuple[float, int, int]:
    """返回 (可分性, 两组各几段)。可分性 = 组内平均相似度 − 组间平均相似度。

    为什么不用绝对阈值：同一个人和不同人的相似度会随设备、距离、系统音频处理
    **整体塌缩**（这台笔记本麦克风能把同人相似度压到 0.14~0.65），绝对阈值一换
    设备就失效。但塌缩是同步的 —— 组内和组间一起降，差距这个相对量仍然成立。

    为什么还要带组大小：一个离群点也能把差距撑大（组内均值被大组主导，
    组间被这一个点拉高）。调用方拿 na/nb 做平衡性检查，别被单点骗了。
    """
    V = np.asarray(vectors, dtype=np.float32)
    if len(V) < 4:
        return 0.0, 0, 0
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    C = V @ V.T
    labels = kmeans2(V, iters)
    na = int((labels == 0).sum())
    nb = int((labels == 1).sum())
    if not na or not nb:
        return 0.0, na, nb
    within = [C[i, j] for i in range(len(V)) for j in range(i + 1, len(V)) if labels[i] == labels[j]]
    cross = [C[i, j] for i in range(len(V)) for j in range(i + 1, len(V)) if labels[i] != labels[j]]
    if not within or not cross:
        return 0.0, na, nb
    return float(np.mean(within) - np.mean(cross)), na, nb


def split_gap(vectors: list[np.ndarray] | np.ndarray) -> float:
    """只要可分性数字，见 split_stats。"""
    return split_stats(vectors)[0]


# 两个通道各有一个 tracker，但模型只需一份。28MB 的模型加载两次纯属浪费，
# 而且两份实例各占内存。这里按 (路径, 线程数) 共享。
_EX_CACHE: dict[tuple[str, int], object] = {}
_EX_LOCK = threading.Lock()
_LOGGED_MODELS: set[str] = set()

# 可选的声纹模型。文件名对应 README「模型」里的下载命令。
MODEL_FILES = {
    "wespeaker": "speaker/wespeaker_zh.onnx",
    "campplus": "speaker/campplus_zh.onnx",
    "eres2net": "speaker/eres2net_large.onnx",
}
DEFAULT_MODEL = "wespeaker"

# 聚类阈值必须跟着模型走。不同模型的「同人/不同人」相似度尺度完全不同：
#   干净双人对话实测（段内 1.5 秒窗）—— 同人 / 不同人：
#     CAM++      0.77 / 0.14
#     WeSpeaker  0.82 / 0.36
# 拿 CAM++ 的 0.30 当「新说话人」界线喂给 WeSpeaker，两个不同的人（0.36）会被
# 判成同一个人 —— 换模型时最容易踩的坑，实测就是这么把两个人并成一个的。
MODEL_PRESETS = {
    # threshold：低于它才算「明显不像同一个」；new：低于它才建新说话人。
    # 两者之间是中间地带（归给最像的那位并标不确定），专门接「同一个人换了设备/离远了」。
    "wespeaker": {"threshold": 0.55, "new": 0.45},
    "campplus": {"threshold": 0.50, "new": 0.30},
    "eres2net": {"threshold": 0.50, "new": 0.35},
}


def _shared_extractor(path, threads: int):
    key = (str(path), int(threads))
    with _EX_LOCK:
        if key not in _EX_CACHE:
            import sherpa_onnx

            conf = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(path), num_threads=int(threads), debug=False
            )
            _EX_CACHE[key] = sherpa_onnx.SpeakerEmbeddingExtractor(conf)
        return _EX_CACHE[key]


def embed_audio(ex, audio: np.ndarray) -> np.ndarray:
    """一段 16k 单声道音频 → 单位长度的声纹向量。在线、离线两个后端共用。"""
    s = ex.create_stream()
    s.accept_waveform(WIN_SR, np.ascontiguousarray(audio, dtype=np.float32))
    s.input_finished()
    v = np.asarray(ex.compute(s), dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def resolve_extractor(cfg: Config):
    """按 MT_SPEAKER_MODEL 加载声纹模型，缺了就退到别的。返回 (extractor, 实际模型名)。

    抽出来是因为离线后端也要用同一套：两个后端挑到不同模型，门限就跟着两套走，
    「换后端以后结果对不上」会很难查。加载器本身按 (路径, 线程数) 缓存，不会加载两遍。
    """
    want = getattr(cfg, "speaker_model", DEFAULT_MODEL) or DEFAULT_MODEL
    # 缺模型不报错退出，退到 campplus 再退到任何能找到的 ——
    # 老用户的 models/ 里只有 campplus，不能因为换个默认值就用不了。
    order = [want] + [m for m in MODEL_FILES if m != want]
    path = None
    used = ""
    for name in order:
        path = find_file(MODEL_FILES[name])
        if path is not None:
            used = name
            break
    if path is None:
        raise RuntimeError(
            "找不到声纹模型，见 README「模型」。想要 " + "、".join(MODEL_FILES.values())
        )
    if used != want:
        log.warning("想要的声纹模型 %s 不在，改用 %s（%s）", want, used, path.name)
    ex = _shared_extractor(path, getattr(cfg, "diarize_threads", 4))
    if used not in _LOGGED_MODELS:  # 两条通道各建一个 tracker，别打两遍同样的日志
        _LOGGED_MODELS.add(used)
        log.info("声纹模型就绪：%s（%d 维）", path.name, ex.dim)
    return ex, used


class SpeakerTracker:
    # 形状标记：会话靠它区分「逐句归属」和「整段重算」两种后端（见 providers.py）
    mode = "online"

    def __init__(self, cfg: Config, channel: str = "remote") -> None:
        self.cfg = cfg
        self.channel = channel
        self._ex = None
        self.model = ""   # 实际加载到的模型名（缺模型时会退到别的）
        self._lock = threading.Lock()
        self._clusters: list[_Cluster] = []
        self._next_id = 1
        # 最近若干段的原始声纹向量，只用来算「可分性」——质心会随滑动平均被拉平，
        # 塌陷掉的证据在质心上就看不出来了。48 段 ≈ 一场会最近几分钟，够判断当前状态。
        self._vecs: list[np.ndarray] = []
        # 真正的门限要等模型加载后才知道（见 _apply_preset）
        p = MODEL_PRESETS[DEFAULT_MODEL]
        self.same_th = float(cfg.diarize_threshold or p["threshold"])
        self.new_th = float(cfg.diarize_new_threshold or p["new"])

    # ---------- 模型 ----------
    def _extractor(self):
        if self._ex is not None:
            return self._ex
        with self._lock:
            if self._ex is None:
                self._ex, used = resolve_extractor(self.cfg)
                self.model = used
                self._apply_preset(used)
        return self._ex

    def _apply_preset(self, model: str) -> None:
        """按实际加载到的模型定聚类门限。显式配了就用配的（方便现场调）。"""
        p = MODEL_PRESETS.get(model, MODEL_PRESETS["campplus"])
        self.same_th = float(self.cfg.diarize_threshold or p["threshold"])
        self.new_th = float(self.cfg.diarize_new_threshold or p["new"])
        log.debug("[%s] 门限：同人 %.2f / 新建 %.2f（%s）", self.channel, self.same_th, self.new_th, model)

    def embed(self, audio: np.ndarray) -> np.ndarray:
        return embed_audio(self._extractor(), audio)

    # ---------- 聚类 ----------
    def observe(self, audio: np.ndarray, duration: float) -> SpeakerHit | None:
        """返回这段音频属于谁。太短（不可靠）返回 None，交上层决定。"""
        if not self.cfg.diarize or duration * 1000 < self.cfg.diarize_min_ms:
            return None
        return self.observe_many(self.vectors_of(audio, duration), duration)

    def vectors_of(self, audio: np.ndarray, duration: float) -> list[np.ndarray]:
        """一段音频 → 一个或多个声纹向量（按段内切窗）。在线和诊断共用这一份。"""
        return [self.embed(w) for w in self.chunks_of(audio, duration)]

    def chunks_of(self, audio: np.ndarray, duration: float) -> list[np.ndarray]:
        """把一段切成要喂模型的音频窗（注意：返回的是**音频**，不是向量）。

        为什么不整段算一个向量：会议里的「段」常常 3~7 秒，里面有停顿、有换气，
        甚至有半句是别人插的话。整段平均下来，一个人的音色特征被稀释，另一个人的
        特征被混进来，谁都认不准。切成 1.5 秒不重叠窗分别算，实测同一批真实录音的
        可分余量从 0.25 升到 0.46（见 tools/bench_models2.py）。

        不重叠是刻意的：重叠窗相邻两窗共享一半音频，向量天然相似，
        会把「组内相似度」算虚高，阈值就失效了。
        """
        a = np.asarray(audio, dtype=np.float32)
        n = int(self.cfg.diarize_window_ms * WIN_SR / 1000)
        if n <= 0 or a.size <= n:
            return [a]
        wins = [a[i : i + n] for i in range(0, a.size - n + 1, n)]
        floor = max(1e-4, float(getattr(self.cfg, "energy_floor", 0.0015)))
        loud = [w for w in wins if float(np.sqrt(np.mean(w ** 2))) >= floor]
        return loud or wins[:1]  # 全都很轻也别丢，交上层按不确定处理

    def observe_many(self, vecs: list[np.ndarray], duration: float) -> SpeakerHit | None:
        """多个窗的向量 → 段级结论。多数票决定是谁，票数不一致就标不确定。

        这里顺便把「一段里其实有两个人」暴露出来：VAD 只在静音 500ms 后才断句，
        抢话时两个人的话会被连成一段。窗级投票不一致就是这种情况 —— 以前整段算
        一个向量，这种段永远看不出来。
        """
        if not vecs:
            return None
        per = duration / len(vecs)
        hits = [h for h in (self.observe_vec(v, per) for v in vecs) if h is not None]
        if not hits:
            return None
        counts = Counter(h.speaker_id for h in hits)
        sid, _ = counts.most_common(1)[0]
        same = [h for h in hits if h.speaker_id == sid]
        return SpeakerHit(
            sid,
            float(np.mean([h.score for h in same])),
            is_new=any(h.is_new for h in same),
            uncertain=len(counts) > 1 or any(h.uncertain for h in same),
        )

    def observe_vec(self, vec: np.ndarray, duration: float) -> SpeakerHit | None:
        """同 observe，但传入已经算好的向量 —— 离线复算时省掉重复算一次。"""
        if not self.cfg.diarize or duration * 1000 < self.cfg.diarize_min_ms:
            return None
        with self._lock:
            self._vecs.append(np.asarray(vec, dtype=np.float32).copy())
            if len(self._vecs) > 48:
                del self._vecs[:8]
            if not self._clusters:
                return self._create(vec, duration, score=1.0)
            sims = [_cos(vec, c.centroid) for c in self._clusters]
            order = np.argsort(sims)[::-1]
            best_i = int(order[0])
            best = float(sims[best_i])
            second = float(sims[order[1]]) if len(order) > 1 else 0.0

            if best < self.same_th:
                # 中间地带（new_threshold ~ threshold）不建新人，归给最像的那位。
                # 不这么分的话，「同一个人换了麦克风」就会被拆成两个人：实测换设备
                # 后同人余弦只有 0.3~0.5，正好落在门限下方。
                if best >= self.new_th:
                    self._update(best_i, vec, duration)
                    return SpeakerHit(self._clusters[best_i].stat.speaker_id, best, uncertain=True)
                if len(self._clusters) < self.cfg.diarize_max_speakers:
                    return self._create(vec, duration, score=best)
                # 人已经满了，只能归给最像的，并标记不确定
                self._update(best_i, vec, duration)
                return SpeakerHit(self._clusters[best_i].stat.speaker_id, best, uncertain=True)

            self._update(best_i, vec, duration)
            uncertain = (best - second) < self.cfg.diarize_margin
            return SpeakerHit(self._clusters[best_i].stat.speaker_id, best, uncertain=uncertain)

    def _create(self, vec: np.ndarray, duration: float, score: float) -> SpeakerHit:
        sid = self._next_id
        self._next_id += 1
        cl = _Cluster(centroid=vec.copy())
        cl.seconds = duration
        cl.stat = SpeakerStat(speaker_id=sid, segments=1, seconds=duration)
        self._clusters.append(cl)
        log.info("[%s] 说话人%d 首次出现", self.channel, sid)
        return SpeakerHit(sid, score, is_new=True)

    def _update(self, i: int, vec: np.ndarray, duration: float) -> None:
        cl = self._clusters[i]
        cl.count += 1
        cl.seconds += duration
        cl.stat.segments = cl.count
        cl.stat.seconds = cl.seconds
        # 滑动均值：老样本权重略降，说话人换了麦克风/环境时能慢慢跟上
        c = cl.centroid * (cl.count - 1) + vec
        cl.centroid = c / (np.linalg.norm(c) + 1e-9)

    # ---------- 人工纠正 ----------
    def rename(self, speaker_id: int, name: str) -> bool:
        for cl in self._clusters:
            if cl.stat.speaker_id == speaker_id:
                cl.stat.name = name.strip()
                return True
        return False

    def merge(self, src_id: int, dst_id: int) -> bool:
        """把 src 并进 dst：质心按样本数加权，然后丢掉 src。

        换麦克风后声纹会漂（近场耳机 → 远场桌面麦，同一个人的余弦相似度可能掉到
        0.4 以下），在线聚类就会把同一人拆成两个。这里不猜、不自动合并 ——
        由人来点一下，合并后的质心是两个的平均，后续还能接上。
        """
        src = dst = None
        for c in self._clusters:
            if c.stat.speaker_id == src_id:
                src = c
            elif c.stat.speaker_id == dst_id:
                dst = c
        if src is None or dst is None or src is dst:
            return False
        w_src, w_dst = max(1, src.count), max(1, dst.count)
        c = dst.centroid * w_dst + src.centroid * w_src
        dst.centroid = c / (np.linalg.norm(c) + 1e-9)
        dst.count = src.count + dst.count
        dst.seconds += src.seconds
        dst.stat.segments = dst.count
        dst.stat.seconds = dst.seconds
        self._clusters.remove(src)
        log.info("[%s] 说话人%d 并入 说话人%d（合并后 %d 段 / %.1fs）",
                 self.channel, src_id, dst_id, dst.count, dst.seconds)
        return True

    def stats(self) -> list[SpeakerStat]:
        return sorted((c.stat for c in self._clusters), key=lambda s: -s.seconds)

    def names(self) -> dict[int, str]:
        return {c.stat.speaker_id: c.stat.label() for c in self._clusters}

    def centroid_of(self, speaker_id: int) -> np.ndarray | None:
        """取某个说话人的质心。离线复算「这段跟自己的簇心到底像不像」要用。"""
        for c in self._clusters:
            if c.stat.speaker_id == speaker_id:
                return c.centroid
        return None

    def count(self) -> int:
        return len(self._clusters)

    def split_evidence(self) -> tuple[int, float, int]:
        """「这里确实有好几个人」的证据有多硬。

        返回 (簇数, 两两质心的最小余弦, 最小的那簇有几段)。
        同一个人被拆开时簇间余弦通常在 0.35~0.60（换设备、远近、姿态都会让声纹漂）；
        真正的两个人是 0.06 这个量级。所以「像不像」可以拿来区分
        「一个人被拆了」和「真的有好几个人」。
        """
        n = len(self._clusters)
        if n == 0:
            return 0, 1.0, 0
        if n == 1:
            return 1, 1.0, self._clusters[0].count
        sims = [
            _cos(self._clusters[i].centroid, self._clusters[j].centroid)
            for i in range(n)
            for j in range(i + 1, n)
        ]
        return n, float(min(sims)), min(c.count for c in self._clusters)

    def confident_split(self, max_sim: float = 0.25, min_segments: int = 2) -> bool:
        """簇之间足够不像、而且每簇都有足够的样本 —— 才认「确实不止一个人」。

        门槛故意定得保守：自动改标签比不改更烦人，宁可晚一步让人手动点。
        """
        n, sim, fewest = self.split_evidence()
        return n >= 2 and sim < max_sim and fewest >= min_segments

    def gap_stats(self) -> tuple[float, int, int]:
        """最近这些段的可分性（组内余弦 − 组间余弦，两组各几段）。

        和 split_evidence 的区别：那个看**簇心**之间的距离，这个看**原始向量**
        能不能被切成两堆。簇心会被滑动平均抹平 —— 一个人被反复当成同一个人
        收进同一簇之后，簇心就只有一个，`split_evidence` 会一直报「1 个人」，
        但原始向量里两组人的痕迹还在。所以两个都要看。
        """
        return split_stats(self._vecs)

    def soft_split(
        self, min_vectors: int = MIN_VECTORS, min_minority: int = 2, soft_gap: float = SOFT_GAP
    ) -> tuple[bool, float]:
        """软证据：声音里像是有两个人，但证据不够硬，不敢自动改标签。

        返回 (是否像有两人, 可分性)。三个条件都得满足：

        - 至少 MIN_VECTORS（12）个窗，约 6~8 句。少于此，这个指标本身不稳 ——
          实测 4 段就能偶然凑出 0.41，正好压在自动切的线上。
        - 两组都不少于 2 段，且少数那组至少占四分之一 —— 防止一个离群点
          （咳嗽、椅子响、离麦远了一句）把差距撑起来。
        - 可分性达到 SOFT_GAP。
        """
        k = len(self._vecs)
        if k < min_vectors:
            return False, 0.0
        gap, na, nb = split_stats(self._vecs)
        if gap <= 0.0:
            return False, 0.0
        fewest = min(na, nb)
        if fewest < min_minority or fewest < k * 0.25:
            return False, gap
        return gap >= soft_gap, gap

    def hard_split(self, min_segments: int = 2, min_vectors: int = MIN_VECTORS) -> bool:
        """硬证据：分成了两个簇，而且**原始向量**确实能被切成两堆（可分性够大）。

        只靠簇心不够：一个人被反复收进同一簇之后，簇心就只剩一个，
        split_evidence 会一直说「1 个人」，但原始向量里两组人的痕迹还在。
        只靠可分性也不够：样本少的时候能偶然凑出很高的差距 —— 实测 4 段就出过 0.41，
        正好压过门槛。所以样本量下限是必须的，不是保守。

        不再用「簇间余弦 < 某个绝对值」当门槛：那个绝对值随模型变化
        （干净双人：CAM++ 0.14 / WeSpeaker 0.36），换模型就得重标。可分性是相对量。
        """
        if len(self._vecs) < min_vectors:
            return False
        n, _, fewest = self.split_evidence()
        if n < 2 or fewest < min_segments:
            return False
        gap, _, _ = split_stats(self._vecs)
        return gap >= HARD_GAP

    def vectors(self) -> list[np.ndarray]:
        return list(self._vecs)

    # ---------- 段内换人检测 ----------
    def split_half_score(self, audio: np.ndarray) -> float:
        """把一段切前后两半各算声纹，比余弦。

        同一人 0.45~0.70；一段里先 A 后 B 是 0.19~0.30 —— 明显更低，
        可以用来发现「两个候选人的话被断句器连成了一段」。
        注意：两人**同时**说话（混音）是 0.627，这个方法检测不出来，
        因为回环拿到的本来就是混好的单声道，信号里没有可分离的信息。
        """
        if audio.size < 16000 * 0.8:
            return 1.0
        h = audio.size // 2
        try:
            return _cos(self.embed(audio[:h]), self.embed(audio[h:]))
        except Exception:
            return 1.0


def build_tracker(cfg: Config, channel: str = "remote") -> SpeakerTracker | None:
    if not cfg.diarize:
        return None
    try:
        t = SpeakerTracker(cfg, channel)
        t._extractor()  # 提前加载，别在第一个句子上等
        return t
    except Exception as exc:
        log.warning("声纹不可用，退化为单说话人：%s", exc)
        return None


@register_diarizer("online")
def _online_backend(cfg: Config, channel: str = "remote") -> SpeakerTracker | None:
    """默认后端：逐句算声纹 + 在线聚类。低延迟，但只往前看。"""
    return build_tracker(cfg, channel)
