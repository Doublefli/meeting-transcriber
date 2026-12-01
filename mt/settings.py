"""运行时可改的设置：存 `settings.json`，面板上改了立刻生效，重启还在。

为什么不和 `Config` 放一起：`Config` 是「部署参数」（模型路径、断句门限、线程数），
改了要重启；这里是「用户偏好」（存不存录音、存哪、要不要清理），必须能当场改。
两件事混在一个文件里，早晚会出现「改了个开关结果要重启」的困惑。
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .config import ROOT

log = logging.getLogger(__name__)

FILE = ROOT / "settings.json"
DEFAULT_DIR = "recordings"


@dataclass
class Settings:
    # 存不存录音。默认关 —— 转写他人发言本身敏感，录音得用户主动开
    save_audio: bool = False
    # 空 = <项目目录>/recordings
    record_dir: str = ""
    # 会议结束后删掉 wav，只留清单和稿子。默认关（排查问题就是要那批 wav）
    clean_on_stop: bool = False
    # 加在会议文件夹名前面，方便认（比如「周会」「面试」）
    session_prefix: str = ""
    # 整轨音频额外占多少磁盘：16k 单声道 32KB/s，一路一小时约 115MB。超过就只写段文件
    full_audio: bool = True

    # ---------- 路径 ----------
    @property
    def base_dir(self) -> Path:
        if self.record_dir.strip():
            return Path(self.record_dir).expanduser().resolve()
        return ROOT / DEFAULT_DIR

    def as_dict(self) -> dict:
        d = asdict(self)
        d["base_dir"] = str(self.base_dir)
        return d

    # ---------- 持久化 ----------
    @classmethod
    def load(cls) -> "Settings":
        if not FILE.is_file():
            return cls()
        try:
            raw = json.loads(FILE.read_text(encoding="utf-8"))
        except Exception:
            log.warning("settings.json 读不动，用默认值", exc_info=True)
            return cls()
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def save(self) -> bool:
        try:
            FILE.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
            return True
        except Exception:
            log.warning("settings.json 写不进去：%s", FILE, exc_info=True)
            return False

    def update(self, patch: dict) -> "Settings":
        """就地改若干字段，返回 self。非法值一律忽略，不抛 —— 别让一个手抖的
        输入框把整场会议搞崩。"""
        for f in fields(self):
            if f.name not in patch:
                continue
            v = patch[f.name]
            cur = getattr(self, f.name)
            if isinstance(cur, bool):
                setattr(self, f.name, bool(v))
            elif isinstance(cur, str):
                setattr(self, f.name, "" if v is None else str(v).strip())
        self.save()
        return self
