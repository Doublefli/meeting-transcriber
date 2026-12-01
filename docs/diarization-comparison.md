# 说话人分离：方案选型与实测对照

目的：确认「本地多人分不开」是**我们这套实现的问题**，还是**音频本身的问题**。
方法：在同一批音频上跑第三方权威实现，比对结论。

本机：Windows / Intel Core Ultra 5 125H（纯 CPU）/ Python 3.13.14 / 已装 sherpa-onnx 2.0.3。

---

## 一、候选与淘汰理由

| 项目 | 实时 | 多人区分 | 能否在本机跑 | 结论 |
| --- | --- | --- | --- | --- |
| **sherpa-onnx `OfflineSpeakerDiarization`**（k2-fsa/sherpa-onnx） | ✗ 离线 | ✓ pyannote 分割 + 全局聚类，自动估人数 | 能，且零安装：API 就在已装的 2.0.3 里，只需 6.9MB 分割模型 | **采用** |
| WhisperLiveKit（QuentinFuxa，11.3k★，Apache-2.0） | ✓ 流式 | ✓ Streaming Sortformer / Diart | 部分：`requires_python<3.14` 通过；**Diart 明确只支持 <3.13**；Sortformer 需 `nemo-toolkit[asr]`，Windows 非官方支持，装下来 3~4GB | 待定，见「下一步」 |
| pyannote.audio 3.1 | ✗ 离线 | ✓✓ 业界标杆 | 模型 gated，需 HF 接受条款 + token；torch 全量 | 需用户授权才可跑 |
| Diart | ✓ | ✓ | ✗ 硬性 `python<3.13`（依赖 numpy<2） | 排除 |
| NeMo 原生 | ✓ | ✓ | Windows 支持差、依赖数 GB | 排除 |
| VibeVoice-ASR-BitNet（微软，51k★） | ✓ CPU RTF<1 | 单次输出 who/when/what | 1.58GB + transformers，中文多人标签未验证 | 备选 |
| Wisp（Windows 全局字幕） | ✓ | 只分 You/Them + 远端 Speaker N | 内核就是 sherpa-onnx + 双通道，与本项目同构 | 无新增信息 |
| whisper.cpp `--tdrz` | ✓ | 只能判「换人」 | 只有 `small.en-tdrz`，英文 | 排除 |

选 sherpa-onnx 官方实现的理由：零安装风险、5 分钟出结果，而且它和我们**是两条不同算法**——
它用 pyannote 帧级分割模型找换人点，再做**全局**聚类并自动估人数；我们是 VAD 断句 + 每段
embedding + **在线**逐句归属。所以它能独立检验我们的结论。

---

## 二、实测结果

模型：`sherpa-onnx-pyannote-segmentation-3-0/model.onnx`（6.9MB，pyannote 3.0）
声纹：WeSpeaker zh（256 维）/ CAM++ zh（192 维）
聚类：`FastClusteringConfig(num_clusters=-1)`，阈值 0.4 / 0.5 / 0.6 / 0.7

| 音频 | 官方实现 | 本项目 |
| --- | --- | --- |
| `samples/two_speakers.wav`（干净双人 40.5s） | **2 人 / 12 段**，边界与已知交替完全一致 | 2 人，标签正确（`selftest_split.py` 7/7） |
| `lei_jun.wav`（干净单人 272s 带 BGM） | **1 人 / 67 段**，两个声纹模型 × 两个阈值全部一致 | 1 人，不误判 |
| `20261130-144822/full_local.wav`（笔记本麦，真人 264.7s） | **3~11 人**，无任何阈值收敛到 2 | 1 簇 + 提示；强制多人后同样按音量分组 |

笔记本麦那批的细节（默认阈值 0.5、WeSpeaker）：

```
说话人0（20 句）：hello hello. / 1234567。 / 再来一次。 / 还是没分出来啊… / 哎，你过来你过来。 / 模型肯定是垃圾的…
说话人1（ 4 句）：12345。 / 但试一试。 / 12345。 / 或者你叫闫欣试试。
说话人2（ 1 句）：一个整你反正说候一下我最知要的感觉可。
说话人3（12 句）：不一样哦，你看一下是不是AR啊 / 。 / 。 / 。（尾部底噪，单段最长 26 秒）
```

「说话人1」全是**同一个人的轻声读数字**，「说话人3」是尾部底噪 + 远离麦克风的几句。
也就是说：官方实现也在**按音量/距离/信噪比分组**，不是按人。阈值调高人数不降反升（0.4→7 人，
0.7→3 人），说明簇结构本身不稳定。

---

## 三、结论

1. 工具没问题：同一套官方实现在干净双人和干净单人上分别给出 2 人和 1 人，边界正确。
2. 本项目没问题：同一批音频上我们的行为与官方一致（都分不开）。
3. 模型没问题：三个声纹模型（CAM++ / ERes2Net / WeSpeaker）在干净双人上都能 100% 分对。
4. **问题在这台笔记本阵列麦的音频**：同一个人的两段之间只有 0.50 相似度（干净音频 0.82），
   两个人的差距只有 0.25，而同一个人的自然波动就有 0.26 —— 两个分布在数值上重叠。

## 四、下一步

- 唯一还没试过的是 **Streaming Sortformer**（NVIDIA，端到端神经分离，不依赖 embedding 的
  音色相似度）。它可能在「音量/距离差异大」的音频上更稳。要试需装 WhisperLiveKit +
  NeMo（3~4GB，Windows 上不保证装上）。
- 更实际的方向：改善收音（耳麦/近场/关阵列麦的增强），或每人一个麦。
- 验收方法：两人靠近麦克风、各说 5 句固定内容，录 30 秒。用 `tools/bench_diar.py` 与
  `tools/calib_gap.py` 各跑一次，就能判断是「麦的问题」还是「距离的问题」。

## 复现命令

```bash
# 官方离线分离：自动估人数 + 强制 2 人 + 与我们分句交叉对照
python tools/bench_diar.py samples/two_speakers.wav
python tools/bench_diar.py D:/work/meeting-transcriber/recordings/20261130-144822/full_local.wav \
       --manifest D:/work/meeting-transcriber/recordings/20261130-144822

# 阈值 × 声纹模型扫描
python tools/sweep_diar.py

# 自己这套的 gap 走势（单人 vs 双人）
python tools/calib_gap.py
```

## 结论落地到哪儿了

官方的这套离线算法（pyannote 分割 + 全局聚类）已经作为一个可选后端接进项目：
`MT_DIARIZE_BACKEND=offline`。它和默认的在线后端**并存**，两种形状都留在
`mt/providers.py` 的注册表里 —— 因为它们的取舍不同：在线低延迟但只往前看，
离线更准但要攒够音频（实时链路里靠滚动窗口重刷，标签晚 30 秒）。

接法、开销实测、加新后端的步骤见 [providers.md](providers.md)。

一句话总结这份对比的意义：**它证明了「分不开」不是实现问题**。独立算法、独立模型、
同样的失败模式 —— 那就只剩收音这一环了，别在代码里继续找。
