# tools —— 复现文档里那些数字用的脚本

不是主流程的一部分，随时可以删。但 `README.md` 和 `docs/` 里每个「实测」结论都出自
这里的某个脚本，留着是为了「以后换了麦克风/换了模型，能自己再测一遍」。

## 不用准备就能跑的（只用仓库里的 `samples/` 和 `models/`）

| 脚本 | 干什么 | 耗时 |
|---|---|---|
| `test_offline.py` | 离线分离后端在干净双人音频上的段数/人数/耗时 | ~5s |
| `e2e_online.py` | 走完整会话链路（回放 → 断句 → 识别 → 在线聚类） | ~3s |
| `e2e_offline.py` | 同上，但用离线后端 + 滚动重刷，看标签被纠正的过程 | ~7s |
| `bench_diar.py samples/two_speakers.wav` | sherpa-onnx 官方离线分离的原始结果（自动估人数/强制 2 人） | ~5s |
| `bench_models2.py` | 三个声纹模型的能力对照（A 组：干净双人能不能分对） | ~10s |

```bash
python tools/test_offline.py
python tools/bench_diar.py samples/two_speakers.wav
python tools/bench_models2.py
```

## 要一场真实录音才能跑的

这些是本机取证脚本，录音不进仓库（涉密/涉个人）。用 `--rec <录音根目录>` 或
`MT_REC=...` 指过去，目录下应该是 `<时间戳>_<前缀>/` 这种会议文件夹
（里面要有 `manifest.jsonl`、`segments/` 或 `full_local.wav`）。

| 脚本 | 回答什么问题 |
|---|---|
| `bench_models2.py` | 三模型 × 五组对照：同人有多像、不同人差多少、margin 够不够（B~E 组要录音） |
| `calib_gap.py` | 可分性 `gap` 随时间怎么走 → `HARD_GAP`/`SOFT_GAP` 两个门槛凭什么这么定 |
| `probe_level.py` | 音量差异对可分性的影响（AGC/降噪是不是把音色压平了） |
| `probe_f0.py` | 换一条独立线索：基频能不能分出两个人 |
| `sweep_diar.py` | 官方分离 × 两个声纹模型 × 四个阈值，看「N 个人」是阈值问题还是音频问题 |
| `real_offline.py` | 离线后端在分不开的音频上怎么败（失败模式是否可读） |

```bash
python tools/calib_gap.py --rec D:/work/meeting-transcriber/recordings
python tools/real_offline.py --rec D:/work/meeting-transcriber/recordings
```

## 约定

- 路径统一从 `_common.py` 取：模型按主程序的查找顺序（`models/` → `MT_MODELS` → `~/.cache`），
  缺哪个模型就跳过哪个模型，不整体崩。
- 这些脚本**只读**，不写配置、不动 `settings.json`。
- 结论都写进了 `docs/diarization-comparison.md` 和 `docs/providers.md`；
  只想知道「为什么分不开」看那两份就够，不用跑脚本。
