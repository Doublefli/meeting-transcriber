"""tools/ 共用：模型、样例音频、录音目录怎么找。

这些脚本最早是在个人目录里一次性写着用的，模型和录音路径全是写死的绝对路径，
搬进仓库后没法跑。统一从这里取：

  - 模型：和主程序同一套查找顺序（models/ → MT_MODELS → ~/.cache），
    所以主程序能跑，这些脚本就能跑；缺哪个模型就跳过哪个模型，不整体崩。
  - 样例：samples/ 里自带的（two_speakers.wav 等），进仓库的，谁都能跑。
  - 录音：`--rec <录音根目录>` 或 `MT_REC=...`，默认去找 2026-11-30 那批取证录音。

用法示例：
    python tools/bench_models2.py --rec D:/work/meeting-transcriber/recordings
    MT_REC=D:/rec python tools/calib_gap.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 2026-11-30 那批取证录音（笔记本阵列麦，本人 + 闫欣）。机器上没有就要求显式指定
DEFAULT_REC = Path("D:/work/meeting-transcriber/recordings")


def _ensure_path() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


def model(name: str) -> Path | None:
    """声纹模型文件。找不到返回 None —— 调用方跳过这个模型，别让整个脚本崩。"""
    _ensure_path()
    from mt.config import find_file
    from mt.speakers import MODEL_FILES

    rel = MODEL_FILES.get(name)
    return find_file(rel) if rel else None


def seg_model() -> Path:
    """离线分离的 pyannote 分割模型（MT_DIARIZE_BACKEND=offline 用）。"""
    _ensure_path()
    from mt.config import find_file

    p = find_file("diar/sherpa-onnx-pyannote-segmentation-3-0/model.onnx")
    if p is None:
        raise SystemExit(
            "缺离线分离模型：models/diar/sherpa-onnx-pyannote-segmentation-3-0/model.onnx\n"
            "下载命令见 README「模型」一节"
        )
    return p


def sample(name: str) -> Path:
    p = ROOT / "samples" / name
    if not p.is_file():
        raise SystemExit(f"缺样例音频：{p}")
    return p


def rec_dir() -> Path:
    """录音根目录：--rec <目录> > 环境变量 MT_REC > 2026-11-30 那批。"""
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--rec" and i + 1 < len(args):
            return Path(args[i + 1])
        if a.startswith("--rec="):
            return Path(a.split("=", 1)[1])
    env = os.getenv("MT_REC", "").strip()
    if env:
        return Path(env)
    if DEFAULT_REC.is_dir():
        return DEFAULT_REC
    raise SystemExit(
        "这个脚本要一场真实录音才能跑。用 --rec <录音根目录>（或 MT_REC=...）指定；\n"
        "目录下应该有 <时间戳>_<前缀>/ 这样的会议文件夹（里面有 manifest.jsonl、segments/）。"
    )


def rec_session(name: str) -> Path:
    p = rec_dir() / name
    if not p.is_dir():
        raise SystemExit(f"没找到录音文件夹：{p}")
    return p


def skip(what: str) -> None:
    print(f"  [跳过] {what}")


if __name__ == "__main__":  # 自查：把解析结果打出来
    print("项目根：", ROOT)
    for k in ("wespeaker", "campplus", "eres2net"):
        print(f"  模型 {k}:", model(k) or "（不在）")
    print("  分割模型：", seg_model())
    print("  样例：", sample("two_speakers.wav"))
    print("  录音目录：", rec_dir())
