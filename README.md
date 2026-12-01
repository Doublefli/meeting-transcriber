# meeting-transcriber

会议语音转写：**双通道采集 → 神经网络断句 → SenseVoice 识别 → 说话人分离 → 带时间戳的稿子**。

只做一件事：把会议里谁在什么时候说了什么，变成一份能直接读的稿子。
没有面试逻辑、没有大模型调用、不联网。

```
腾讯会议播放的远端声音 ──┐
                        ├─→ Silero 断句 → SenseVoice → 声纹聚类 → 稿子（md/srt/jsonl/txt）
本机麦克风（本地声音） ──┘
```

两路物理隔离：回环通道里是**远端所有人**，麦克风通道里是**你（和现场的人）**。
说话人分离解决「远端有好几个人」，且**每个通道各跑一套**，互不干扰。

---

## 30 秒上手

```bash
python -m pip install -r requirements.txt
python probe.py                       # 先看哪一路在响，会给出设备名建议
python server.py                      # 打开面板 http://127.0.0.1:8850
```

面板里点「开始转写」即可，稿子边开边滚：左边是发言流（说话人有颜色区分、
不确定的归属标 ⚠），右边是参会者列表（**点一下能改名**，历史条目一起改）和状态。
「停止并导出」会落一份 markdown 到项目里的 `out/`（不进版本库），也支持 srt / txt / jsonl。

发言流的颜色按「通道|说话人」分配，不是按名字 —— 两条通道的声纹库各自从
「说话人1」开始编号，只按名字上色会让本地和远端的说话人1 撞成一个颜色。
颜色按出现顺序轮转（6 个色，前 6 位说话人两两不同），改名不会换色。

### 会议中要改的三件事

| 场景 | 怎么做 |
| --- | --- |
| 一屋子人对着这台电脑说话 | **会自动切到「多人」**；也可以点顶栏「麦克风：只有我 / 多人」手动切 |
| 中途换了麦克风/耳机 | 点右侧状态里的设备名直接换；系统默认设备变了也会自动跟 |
| 同一个人被拆成两个 | 参会者那行点 `⇥`，把多的那个并进去（改名做不到这件事） |

麦克风默认**先**按「只有你一个人」处理（直接标「我」）——否则呼吸、远近、姿态
变化会把你自己拆成 2~3 个说话人。但同时会跑一套**影子声纹**：它不给句子贴标签，
只负责判断「这里到底有几个人」。判定分两级：

| 证据 | 条件 | 动作 |
| --- | --- | --- |
| 硬 | 可分性 ≥ 0.40、≥12 个样本、簇分得开 | **自动**切成多人，前面标成「我」的句子按声纹补回来 |
| 软 | 可分性 ≥ 0.20（且两组都不太小） | 提示条 + **「切成多人」按钮**，顶栏开关挂常亮小灯，**不动标签** |
| — | 更低、或样本不足 12、或少数那组只有 1 句 | 判为一个人，什么都不做 |

**可分性 = 组内平均余弦 − 组间平均余弦**（把最近若干段的声纹硬切两堆来比）。
它比「相似度低于 0.5 就算不同人」稳，因为这个绝对值会随模型、设备、距离、
系统音频处理**整体塌缩**——塌缩是同步的，组内组间的差距仍然成立。

实测标定（WeSpeaker + 段内 1.5 秒不重叠窗，`tools/calib_gap.py`）：

| 场景 | gap 中位 | gap 最大 |
| --- | --- | --- |
| 干净单人（272 秒带 BGM） | 0.03 | 0.05 |
| 干净双人对话 | 0.43 | 0.44 |
| **本机笔记本阵列麦** · 只有一个人 | **0.26** | **0.27** |
| **本机笔记本阵列麦** · 两个人 | **0.19** | **0.38** |

最后两行**是重叠的**，这是硬事实：这台麦上「同一个人的自然波动」比「两个人之间的
差距」还大。所以在这类设备上不该自动切（切了就是猜），只提示、由人点一下。
「切成多人」按钮就是为这个场景准备的。

软证据为什么不自动切：自动切错要一句句手动并回去，比不切烦得多。


判定「建不建新说话人」另有**中间地带**：真正的两个人相似度在 0.06 量级，而同一个
人的声纹漂移（换设备、离得远）会落在 0.3~0.6。所以只有低于
`MT_DIARIZE_NEW_THRESHOLD`（默认 0.30）才建新说话人，中间地带一律归给最像的那位
并标 ⚠︎。这一条同时治好了「一个人被拆成好几个」。


换设备**不会清声纹库**：同一个人的编号和名字都保留。但麦克风从近场耳机换成
远场桌面麦，声纹向量本身会漂，在线聚类仍可能把他当成新人。这时用 `⇥` 合并 ——
不自动猜，因为「两个人声音像」和「一个人换了设备」从信号上没法区分，宁可让
用户点一下。

> 采集层有三条硬约束，改代码前请先看 `mt/audio.py` 的类注释：通道之间故障隔离、
> 跟随系统默认设备、纯数字静音判死。早先的实现是「开一次流读到结束」，用户
> 中途换设备就会整条链路静音，而界面还显示「正在转写」。

---

## 目录结构

```
meeting-transcriber/
├── server.py / transcribe.py    入口：Web 面板 / 命令行
├── probe.py                     设备探测（先跑这个，确认哪一路在响）
├── diag.py                      事后复算一场录音（重跑断句、看聚类证据）
├── selfcheck.py                 离线回归（90 项，不加载大模型）
├── selftest_split.py            真实双人/单人录音，验收「本地多人自动区分」
├── selftest_swap.py             假设备模拟拔设备/静音/手动换设备
├── mt/                          核心包
│   ├── config.py                部署参数（环境变量）+ 模型查找
│   ├── audio.py                 双通道采集、换设备、断流自愈
│   ├── vad.py                   Silero / 能量断句
│   ├── asr.py                   SenseVoice 识别后端
│   ├── asr_openai.py            云识别样板（OpenAI 兼容接口）
│   ├── speakers.py              在线分离：逐句声纹 + 聚类
│   ├── diar_offline.py          离线分离：官方 pyannote + 滚动窗口重刷
│   ├── providers.py             后端注册表（换模型/换云只改环境变量）
│   ├── session.py               会话（面板与命令行的唯一入口，两边行为一致）
│   ├── recorder.py              录音落盘（会议文件夹 + 清单 + 段音频）
│   ├── settings.py              运行时可改偏好（settings.json）
│   └── transcript.py            稿子与导出（md/srt/jsonl/txt）
├── web/index.html               面板（单文件，无构建步骤）
├── docs/
│   ├── providers.md             换识别/换分离/接云厂商
│   └── diarization-comparison.md 为什么「分不开」—— 三方对照实验
├── tools/                       复现文档里那些数字的脚本（见 tools/README.md）
├── samples/                     自带样例音频（干净双人对话，测试用）
├── models/                      模型权重（.gitignore，按上面「模型」一节下载）
├── out/                         导出的稿子（.gitignore）
└── recordings/                  录音（.gitignore，涉密/涉个人信息，别提交）
```

---

## 录音与排查（设置里的开关）

点右上角 ⚙ 打开设置。默认**不录音** —— 转写他人发言本身敏感，录音得你主动开。

| 设置 | 说明 |
| --- | --- |
| 保存录音 | 关（默认）。打开后，每次开始转写自动建一个会议文件夹 |
| 保存位置 | 留空 = 项目下的 `recordings/`，可以指到别的盘 |
| 会议名称 | 可选，加在文件夹名前，方便事后找（`周会` → `20261130-142600_周会`） |
| 保存整轨音频 | 开（默认）。16k 单声道约 115MB/小时/路，关掉只留每段音频 |
| 结束后自动清理 | 关（默认）。打开时只删 wav，清单和稿子保留 |

一次会议留下这些东西：

```
recordings/20261130-142600_周会/
    README.txt            这个文件夹里都是什么
    manifest.jsonl        每段一行：通道、说话人、起止、文本、声纹分数、段文件名
    debug.json            本次会话的配置、设备、各通道聚类证据
    segments/0001_local_0001230-0001520.wav
    full_local.wav        麦克风整轨（复现断句问题用）
    full_remote.wav       扬声器回环整轨
```

出了问题先跑诊断，它会告诉你「是声纹分错了，还是这段音频本身就不行」：

```bash
python diag.py recordings/20261130-142600_周会
python diag.py recordings/xxx --vad      # 再重跑一遍断句，检查切开的位置
```

输出示例（每一段都拿保存下来的音频重新算一遍声纹）：

```
[local] 复算得到 1 个声纹簇（簇间最小余弦 1.00，最小簇 6 段）
       在线判定会用到的可分性：0.25（两组 5/1 段） → 硬证据≥0.40 / 软证据≥0.22
  ✓ 标签和声纹簇一一对应
  ✓ 每段跟自己的簇心都不低于 0.5（最低 0.53）

录音质量：偏低（两两余弦 中位 0.48 / 最低 0.14 / 最高 0.65）
可分性：按两类切 组内−组间 = 0.25（两组 5/1 段）→ 像是有两组，但证据不够硬
在线判定会怎么做：不判定 —— 只有 6 段，门槛是 8 段

  分量表（组=按声纹硬切两堆，看少数那组是不是整批句子）
    #       时间     时长     音量    跟簇心  组  文本
    1 00:00.78  1.48s  0.107   0.73  0  你好你好。
    ...
    4 00:13.39  1.77s  0.022   0.53  1  123467。
```

「录音质量」和「可分性」这两行比「分出了几个人」更关键 —— 录音本身不行的时候，
任何聚类结果都是噪声。「在线判定会怎么做」直接告诉你线上这会儿会怎么处置，
省得拿诊断数字和界面表现反复对不上。段数 ≤12 时还会把每段摊开，音量那一列明显
偏低的句子，声纹本身就不可信，**别拿它当「另一个人」的证据**（上面那个例子里，
第 4 句音量只有别人的 1/5，就是唯一的「离群点」，其实是同一个人）。

对不上时它会直说，比如「标签「张三」其实对应 2 个不同的声音 → 漏分」，
并按相似度从低到高列出最可疑的几段，附时间点和文本，直接拿去听。

> 只需要发 `manifest.jsonl` + `debug.json`（不含音频）就能定位大部分问题；
> 要判断某一句到底听清楚了没有，再附上对应的那个 wav。

不想开浏览器就用命令行：

```bash
python transcribe.py                  # 实时转写，Ctrl+C 结束
python transcribe.py --out 会.md       # 顺便导出
```

没有麦克风、或者想先验收效果，用回放模式（全速跑完一段录音）：

```bash
python transcribe.py --file 录音.wav --out 稿子.md
```

## 模型

四个模型，都走 ONNX Runtime，不需要 torch。本仓库的 `models/` 里已经放好了运行必需的
四个（约 264MB）；`.gitignore` 忽略这一坨，所以拷代码、推 GitHub 都不会带上它。
换机器时按下面的地址重新下，或者用 `MT_MODELS` 指向已有的模型目录
（支持多个目录，用 `;` 分隔，比如 `MT_MODELS=D:/models;./models`）。

| 用途 | 文件 | 体积 | 下载 |
| --- | --- | --- | --- |
| 识别 | `sensevoice/model.int8.onnx` + `tokens.txt` | 239MB | [sherpa-onnx-sense-voice-zh-en-ja-ko-yue](https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17) |
| 断句 | `vad/silero_vad_v5.onnx` | 2.3MB | [csukuangfj/vad](https://hf-mirror.com/csukuangfj/vad) |
| 声纹（默认） | `speaker/wespeaker_zh.onnx` | 26MB | [WeSpeaker zh-cn](https://hf-mirror.com/csukuangfj/speaker-embedding-models) |
| 声纹（可选） | `speaker/campplus_zh.onnx` | 28MB | [3dspeaker · CAM++ zh-cn](https://hf-mirror.com/csukuangfj/speaker-embedding-models) |
| 声纹（可选） | `speaker/eres2net_large.onnx` | 116MB | [3dspeaker · ERes2Net](https://hf-mirror.com/csukuangfj/speaker-embedding-models) |
| 离线分离（可选） | `diar/sherpa-onnx-pyannote-segmentation-3-0/model.onnx` | 6MB | [sherpa-onnx speaker-segmentation](https://hf-mirror.com/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0) |

离线分离模型只在 `MT_DIARIZE_BACKEND=offline` 时需要，声纹模型两个后端共用。

三个声纹模型的差别（`MT_SPEAKER_MODEL` 切换）。**干净双人对话三个都能 100% 分对**，
区别全在受损音频上——同一批笔记本麦克风录音，同一个人的两段之间能有多像：

| 模型 | 干净双人 组内/组间 | 本机麦 同人 | 本机麦 可分余量 |
| --- | --- | --- | --- |
| CAM++ | 0.77 / 0.14 | 0.38 | +0.15 |
| ERes2Net-L | 0.77 / 0.19 | 0.28 | +0.13 |
| **WeSpeaker** | 0.82 / 0.36 | **0.50** | **+0.25** |

所以默认 WeSpeaker：会议场景基本都是受损音频。注意换模型要连聚类阈值一起换
（`MODEL_PRESETS`），「不同人」的相似度 CAM++ 是 0.14、WeSpeaker 是 0.36，沿用旧阈值
会把两个人并成一个。

放到下面任一位置即可，按顺序查找：

1. `MT_MODELS` 环境变量指定的目录
2. 本项目的 `models/`
3. `../interview-copilot/asr_lab/models/`
4. `~/.cache/meeting-transcriber/`

```bash
mkdir -p models/sensevoice models/vad models/speaker
curl -L -o models/vad/silero_vad_v5.onnx \
  https://hf-mirror.com/csukuangfj/vad/resolve/main/silero_vad_v5.onnx
curl -L -o models/speaker/wespeaker_zh.onnx \
  https://hf-mirror.com/csukuangfj/speaker-embedding-models/resolve/main/wespeaker_zh_cnceleb_resnet34.onnx
# 想用另外两个：
#   .../3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx  → speaker/campplus_zh.onnx
#   .../3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx → speaker/eres2net_large.onnx
# SenseVoice 239MB，建议用 curl -C - 续传
# 想试官方离线分离（MT_DIARIZE_BACKEND=offline）：
#   mkdir -p models/diar && curl -L -o models/diar/model.onnx \
#   https://hf-mirror.com/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/main/model.onnx
```

不想装声纹？`MT_DIARIZE=0`，全部标「说话人1」，其余功能照常。

---

## 换识别模型 / 换分离算法 / 接云厂商

会话里没有写死任何一种模型，两张注册表（`mt/providers.py`）管着：

| 名字 | 类型 | 说明 | 默认 |
| --- | --- | --- | --- |
| `sensevoice` | 识别 | 本地，中文短句 0.6 秒出字，不出网 | ✅ |
| `openai` | 识别 | 任何 OpenAI 兼容的 `/audio/transcriptions`（OpenAI、Groq、阿里百炼兼容模式、火山、智谱…） | |
| `online` | 分离 | 逐句声纹 + 在线聚类，说完就有标签 | ✅ |
| `offline` | 分离 | sherpa-onnx 官方离线分离（pyannote 分割 + 全局聚类），更准但标签晚 30 秒 | |

```bash
# 官方离线分离（更准，慢一些）
MT_DIARIZE_BACKEND=offline python transcribe.py

# 云端识别
MT_ASR_PROVIDER=openai MT_ASR_API_BASE=https://api.openai.com/v1 \
MT_ASR_API_KEY=sk-... MT_ASR_API_MODEL=whisper-1 python transcribe.py
```

配置写错不会崩：打一条 error，退回默认后端，并写进 `debug.json`。
想接自己的模型，实现两三个方法 + 一行 `@register_asr("名字")` 就行 ——
接口、两种分离形状、实测开销和踩过的坑都在 **[docs/providers.md](docs/providers.md)**。

为什么默认还是本地 + 在线：会议音频是「说话人自己都未必愿意上传」的东西，
而且离线分离实测 RTF 0.12（60 秒音频算 7 秒，1/4 个核），换来的准确率提升
在能分开的音频上并不明显 —— 分不开的那些，换算法也分不开
（[对照实验](docs/diarization-comparison.md)）。

---

## 输出

终端是边开边出：

```
[00:00] 远端 · 说话人1  院子门口不远处就是一个地铁站。
[00:03] 远端 · 说话人2  前三次呢，因为疫情的原因。
[00:08] 远端 · 说话人1  这是一个美丽而神奇的景象。
```

导出（`--fmt md|srt|jsonl|txt`）是合并过碎片的稿子：

| 时间 | 来源 | 说话人 | 内容 |
| --- | --- | --- | --- |
| 00:00 | 远端 | 说话人1 | 院子门口不远处就是一个地铁站。 |
| 00:03 | 远端 | 说话人2 | 前三次呢，因为疫情的原因。 |

末尾附发言占比。`srt` 可以直接拖进剪辑软件按说话人切字幕，`jsonl` 每行一条带
`start/end/channel/speaker/text/uncertain`，方便接后续处理。

不确定的归属会标 `⚠︎`：短句或两个声音很像时会出现，宁可标出来，也不假装确定。

---

## 参数

全在 `.env`（参考 `.env.example`），也可以直接用环境变量。

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `MT_CHANNELS` | `dual` | `dual` 远端+本地 / `loopback` 只收远端 / `mic` 只收本地 |
| `MT_LOOPBACK_DEVICE` | 自动 | 设备名片段。`probe.py` 会给建议值 |
| `MT_MIC_DEVICE` | 自动 | 同上 |
| `MT_FOLLOW_DEVICE` | `1` | 系统默认设备变了是否跟着换 |
| `MT_STALL_SEC` | `8` | 多少秒纯数字静音判定设备已死并重连 |
| `MT_VAD_PROVIDER` | `silero` | `energy` 退回能量门限 |
| `MT_VAD_THRESHOLD` | `0.5` | 噪声大调到 0.55~0.6 |
| `MT_VAD_MIN_SILENCE_MS` | `500` | 判停 |
| `MT_VAD_PAD_MS` | `200` | 段首尾补齐，**别设 0**（Silero 边界偏紧会掉尾字） |
| `MT_HIGHPASS_HZ` | `80` | 去低频嗡嗡 |
| `MT_ASR_PROVIDER` | `sensevoice` | `sensevoice` / `openai`（云） |
| `MT_ASR_THREADS` | `6` | 识别线程 |
| `MT_DIARIZE` | `1` | 开关说话人分离 |
| `MT_DIARIZE_BACKEND` | `online` | `online`（逐句，快） / `offline`（官方离线分离，准但慢） |
| `MT_LOCAL_SINGLE` | `1` | 麦克风先当一个人（听出多人会自动切） |
| `MT_DIARIZE_THRESHOLD` | `0` | 同人判定阈值。**0 = 跟声纹模型走**（见 `MODEL_PRESETS`） |
| `MT_DIARIZE_NEW_THRESHOLD` | `0` | 低于它才建新说话人，中间地带不拆人。0 = 跟模型走 |
| `MT_SPEAKER_MODEL` | `wespeaker` | `wespeaker` / `campplus` / `eres2net` |
| `MT_DIARIZE_WINDOW_MS` | `1500` | 段内切窗长度（不重叠） |
| `MT_DIARIZE_MIN_MS` | `700` | 短于此长度不判定（0.8 秒时同人只有 0.57，不可靠） |
| `MT_OFFLINE_WINDOW_S` | `60` | 离线后端每次重跑多长的音频 |
| `MT_OFFLINE_REFRESH_S` | `30` | 离线后端多久重刷一次 |
| `MT_OFFLINE_KEEP_S` | `600` | 内存里留多少秒音频（散会时全量重跑用，约 64 KB/s） |
| `MT_ASR_API_BASE` / `_KEY` / `_MODEL` | 空 | 云识别配置，缺了会退回本地 |
| `MT_OUT` / `MT_FMT` | 空 / `md` | 导出路径与格式 |

---

## 为什么这么设计

**为什么非要双通道。** 回环（系统播放）= 远端所有人，麦克风 = 本地。这两类声音物理隔离，
不需要模型就能分开；声纹只需要解决「远端里有几个人」。只用一个通道的话，
你和远端参会者的声音会混在一条流里，分离难度陡增。

**为什么断句用 Silero 而不是能量门限。** 实测（`cn_sample.wav` 20 秒，按 SNR 混噪）：

| 场景 | Silero | 能量门限 |
| --- | --- | --- |
| 纯键盘声（无人说话） | **0 段** | 1 段误报 |
| 空调/电流底噪 | **0 段** | 1 段误报 |
| 白噪 5~20 dB | 5 段 | **塌成 1 段**（停顿断不开） |
| 键盘声 5~15 dB | 5 段 | **塌成 1 段** |

代价只有每 32ms 窗 0.15ms（20 秒音频 94ms）。噪声里切不开句，等于后面的识别全废。

**为什么声纹必须排在断句之后。** 同一人同一批音频：先断句再算声纹，相似度 0.73；
不做断句、按固定 3 秒切块，**崩到 0.02** —— 音乐、掌声、静音混进声纹，向量就废了。

**为什么段音频用 VAD 自己的 `seg.samples`，不从历史缓冲取。** 这个坑踩得很实：
VAD 要等 500ms 静音才收段，等它吐出来时，段的开头早被 3 秒环形缓冲挤掉了。
表现是「院子门口不远」被切成「至门口不远」，第一个词凭空消失。历史只该用来补首尾。

**为什么还要往前找起音点。** Silero 要攒够 250ms 才认「开始了」，起点天然偏晚，
固定补 200ms padding 补不回来（丢的可能正好 300ms）。所以往前多取 500ms，
用能量找真正的起音点再切。

---

## 识别质量（本机实测）

同一段 20 秒中文、同一台机器、6 线程 CPU：

| 引擎 | 整段耗时 | RTF | 结果 |
| --- | --- | --- | --- |
| faster-whisper small beam3 | 4.14s | 0.21 | 邮**举**门前的人**形**道 |
| **SenseVoice int8** | **0.76s** | **0.038** | 邮**局**门前的人**行**道 |

短句差距更大：按 4 秒切句时 Whisper 单句 1.97s 且两段返回空，SenseVoice 单句 0.15s 全出。
会议里全是短句，所以这个差距直接决定「说完多久出字」。

---

## 已知限制

1. **两人同时说话分不开。** 回环拿到的是会议软件混好的单声道，信号里没有可分离的信息。
   段内「先 A 后 B」能检测（前后半段声纹相似度 0.19~0.30，同人是 0.45~0.70），
   但真正的重叠（两个声音叠一起）检测不出来（0.627，和单人无异）。这类只会标不确定。
2. **专有名词没有解码偏置。** SenseVoice 是非自回归的，没有 `initial_prompt`。
   内部系统名、生僻学名会按音猜错，需后续用词表做同音词替换。
3. **背景音乐/掌声会拖累声纹。** 真实演讲录音里同人相似度最低掉到 0.33（干净语料是 0.83），
   所以阈值只敢取 0.5，并且允许人工改名。
4. **8k 窄带源会掉字。** 腾讯会议在弱网下会降到 8k，识别质量明显下降。
5. **笔记本内置麦收一屋子人，分人不可靠（这台机器实测）。** 英特尔智音阵列麦的输出
   把同人两两余弦从 0.82 压到 0.50，而两个人的差距只有 0.25 —— 「同一个人自己的波动
   0.26」已经赶上「两个人之间的差距 0.19~0.38」。这不是模型不行（三个模型在干净双人
   上都 100% 分对），是信号里没剩下多少可分信息，所以这种情况不会自动切，只给提示和
   一键按钮。想真正分人：耳麦/近场麦、关掉系统「音频增强/降噪/自动增益/回声消除」，
   或者每人一个麦（远端走回环、本地走麦克风，两路各自聚人）。
   改完再录一次，对比 `diag.py` 里「录音质量 / 可分性」两行就知道有没有变好。
6. **离线分离后端（`offline`）的标签会晚 30 秒定下来，并且吃 CPU。** 它要整段音频才能
   做全局聚类，接进实时链路只能「滚动窗口重刷」：先出占位标签（标 ⚠ 不确定），
   每 30 秒拿最近 60 秒重跑一次再回头纠正。实测 60 秒窗一次算 5 秒左右（RTF 0.08~0.13，
   加线程无效），30 秒刷一次长期占 15%~35% 一个核；散会时的全量重跑只覆盖缓冲区里的音频
   （默认最近 600 秒）。
   要更快把 `MT_OFFLINE_REFRESH_S` 调小，要更准把 `MT_OFFLINE_WINDOW_S` 调大，代价都是 CPU。

## 和 interview-copilot 的关系

这是从 `interview-copilot` 里抽出来的独立项目：只保留「听清谁说了什么」，
不含面试评估与出题。那边后续要接的多人/噪声优化，先在这里跑稳再搬过去。

三个自检，都是离线的：

```bash
python selfcheck.py        # 90 项：信号、断句、聚类、中间地带、可分性、影子声纹、录音、后端、离线重刷、稿子、导出
python selftest_split.py   # 真实双人/单人录音，验收「本地多人自动区分」（约 20 秒）
python selftest_swap.py    # 假设备模拟拔设备/静音/手动换设备（要起线程，约 5 秒）
```

面板和命令行共用 `mt/session.py` 这一个会话类 —— 两边行为必须一致，
否则「命令行能跑、网页跑不出来」这类问题会反复出现。

## 合规

转写他人发言属于处理敏感个人信息。实际使用请：会前明确告知；稿子按需留存、及时清理；
候选人/参会者要求删除时连同导出文件一起删。声纹只在本进程内存里，不落盘。
