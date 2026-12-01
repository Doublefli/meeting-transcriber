# 换识别模型、换分离算法、接云厂商

会话代码里没有写死任何一种模型。识别和说话人分离都走同一张注册表
（`mt/providers.py`），换个后端只需要改一个环境变量。

## 已内置的后端

| 名字 | 类型 | 说明 | 默认 |
|---|---|---|---|
| `sensevoice` | 识别 | sherpa-onnx SenseVoice-Small int8。本地、不出网、中文短句 0.6 秒出字 | ✅ |
| `openai` | 识别 | 任何 OpenAI 兼容的 `/audio/transcriptions`（OpenAI、Groq、阿里百炼兼容模式、火山、智谱、硅基流动…） | |
| `online` | 分离 | VAD 断句 + 逐句声纹 + 在线聚类。说完就有标签，但只往前看 | ✅ |
| `offline` | 分离 | sherpa-onnx 官方离线分离（pyannote 分割 + 全局聚类，自动估人数）。更准，但标签会晚 30 秒定下来 | |

```bash
# 用本地模型 + 官方离线分离
MT_DIARIZE_BACKEND=offline python transcribe.py

# 用云识别 + 在线分离
MT_ASR_PROVIDER=openai MT_ASR_API_BASE=https://api.openai.com/v1 \
MT_ASR_API_KEY=sk-... MT_ASR_API_MODEL=whisper-1 python transcribe.py
```

名字写错不会崩：启动时打一条 error，然后退回默认后端，并把这件事写进
`debug.json` 的「说话人分离」一栏和快照的 `asr`。

## 加一个新后端（三步）

1. 写一个类，实现下面的接口
2. 用 `@register_asr("名字")` 或 `@register_diarizer("名字")` 注册
3. `MT_ASR_PROVIDER=名字` / `MT_DIARIZE_BACKEND=名字`

内置后端是「导入即注册」，`providers.py` 会在查表前把
`mt.asr` / `mt.speakers` / `mt.diar_offline` / `mt.asr_openai` 补导入一遍；
你自己的模块加进 `_BUILTIN_MODULES`，或者在 `mt/__init__.py` 里 import 一次。

### 识别后端

```python
@register_asr("myasr")
class MyASR:
    name = "myasr/v1"                  # 显示在界面顶栏
    def warmup(self) -> None: ...       # 提前加载/握手，别等第一句话
    def transcribe(self, audio: np.ndarray) -> str:
        """audio: 16k 单声道 float32，-1..1。返回文本，空串表示这段没内容。"""
```

`transcribe` 抛异常只会丢掉这一段（`_consume` 会记日志继续跑），但**别让它抛**：
自己 catch 住、打一条限流的日志、返回空串，比每句都抛好查。

`mt/asr_openai.py` 就是照这个接口写的云厂商样板，连 multipart、超时、重试、
失败不刷屏都写好了，换成别家通常只要改 URL 和返回体的取值路径。

### 分离后端（两种形状）

实时会议和「整段音频丢给模型」是两回事，所以接口分两种，靠类属性 `mode` 区分。

`mode = "online"` —— 逐句归属，边开会边出。`mt/speakers.py` 是参考实现。

```python
observe(audio, duration) -> Hit | None   # Hit 至少有 speaker_id / score
names() -> dict[int, str];  rename(sid, name) -> bool;  merge(src, dst) -> bool
count() -> int
split_evidence() -> tuple[int, float, int]   # 簇数、最小簇间余弦、最小簇段数
gap_stats() -> tuple[float, int, int]        # 可分性、两组段数
hard_split() -> bool                          # 证据够硬 → 自动切成多人
soft_split() -> tuple[bool, float]            # 证据偏软 → 只提示不动标签
vectors() -> list[np.ndarray]
```

`mode = "offline"` —— 一次调用返回整段的「谁在什么时候说」。`mt/diar_offline.py` 是参考实现。

```python
label_track(audio, sample_rate, start_at=0.0) -> list[Turn]
    # Turn(start, end, speaker)。start_at 是这段音频第 0 个样本的绝对秒数，
    # 返回的时间要加上它。speaker 必须**跨调用稳定** —— 每次重算都重新编号的话，
    # 整篇稿子每 30 秒换一轮人名（离线模型的聚类编号只在一次调用内有效，
    # 官方实现是每次从 0 开始）。
provisional(start, end) -> str       # 上一轮结果里这段是谁；没结果返回 ""
turns() -> list[Turn]
count() -> int;  names();  rename(sid, name);  merge(src, dst)
```

## 离线后端为什么是「滚动窗口重刷」

离线模型要**连续**的音频才能找换人点，所以实时链路里给它一份滚动缓冲
（默认留最近 600 秒），每 30 秒拿最近 60 秒重跑一次，然后回头纠正这段时间的标签；
散会时拿缓冲区里剩下的全部音频再跑一次。前端收到 `rebuild` 事件整体重画。

代价是标签晚 30 秒左右定下来：`provisional()` 拿不到结果时先用上一位说话人兜着，
并把这条标成「⚠ 不确定」，重刷会改对。想让标签更早定下来，把
`MT_OFFLINE_REFRESH_S` 调小 —— 但 CPU 是线性涨的。

实测开销（8 核笔记本；`tools/test_offline.py`、`tools/real_offline.py`）：

| 音频 | 窗口 | 单次耗时 | RTF | 30 秒刷一次占 |
|---|---|---|---|---|
| 干净双人 | 30s | 3.8s | 0.125 | 13% 一个核 |
| 干净双人 | 60s | 4.9s | 0.081 | 16% |
| 真实会议录音 | 30s | 1.8s | 0.060 | 6% |
| 真实会议录音 | 60s | 5.1s | 0.086 | 17% |

（`offline_threads` 2/4/8 分别是 5.31/4.88/5.04 秒 —— 加线程没用，卡在分割模型上。
噪声多、断句密的长录音 RTF 到过 0.27，属最坏情况。）

对照：在线后端每段声纹 10~20ms，基本可以忽略。所以**默认是在线**，
离线留给「事后要更准」或者机器很闲的场景。

## 效果对得上吗

同一批真实录音上，两个后端的结论是一致的（这也是选它做可选项的前提）：

| 音频 | 在线（本项目） | 离线（官方） |
|---|---|---|
| `samples/two_speakers.wav` 干净双人 40s | 11/11 句交替正确 | 12 轮，边界一致 |
| 真人单人 272s（lei_jun） | 不误判，1 人 | 1 人 67 段 |
| `full_local.wav` 笔记本阵列麦双人 | 分不开，只提示 | 3~11 人，0.4~0.7 阈值都不收敛到 2 |

最后一行是重点：**两个算法在同一段音频上同样失败**，说明问题不在实现、
不在模型，是那台麦克风把音色信息打掉了一半。详见
[diarization-comparison.md](diarization-comparison.md)。

## 复现命令

```bash
python tools/test_offline.py        # 离线后端在真实音频上的段数/人数/耗时
python tools/e2e_offline.py         # 走完整会话链路（回放 → 重刷 → 纠正标签）
python tools/bench_diar.py samples/two_speakers.wav   # 官方的原始结果
python tools/bench_models2.py       # 三个声纹模型的对照
python selfcheck.py               # 不依赖模型文件的回归（67 项）
```
