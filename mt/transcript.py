"""稿子：存条目、合并相邻同人发言、导出 markdown / srt / jsonl / txt。

合并这一步不是美化，是必需：断句器按停顿切，一句话常被切成两三段，
原样导出会得到一堆碎片，人看着累，机器（后续摘要）也不好读。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .audio import LOCAL, REMOTE


def hms(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def srt_ts(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


@dataclass
class Entry:
    start: float
    end: float
    channel: str
    speaker: str
    text: str
    uncertain: bool = False

    @property
    def side(self) -> str:
        return "远端" if self.channel == REMOTE else "本地"

    def label(self) -> str:
        return f"{self.side} · {self.speaker}" if self.speaker else self.side

    def as_dict(self) -> dict:
        return {
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "channel": self.channel,
            "speaker": self.speaker,
            "text": self.text,
            "uncertain": self.uncertain,
        }


@dataclass
class Transcript:
    entries: list[Entry] = field(default_factory=list)

    def add(self, entry: Entry) -> None:
        self.entries.append(entry)

    def __len__(self) -> int:
        return len(self.entries)

    def merged(self, gap_s: float = 1.5) -> list[Entry]:
        """同一人、间隔小于 gap 的相邻条目并成一段。"""
        out: list[Entry] = []
        for e in sorted(self.entries, key=lambda x: x.start):
            if (
                out
                and out[-1].speaker == e.speaker
                and out[-1].channel == e.channel
                and e.start - out[-1].end <= gap_s
            ):
                prev = out[-1]
                prev.text = f"{prev.text}{'' if prev.text.endswith(('。', '？', '！', '，')) else '，'}{e.text}"
                prev.end = max(prev.end, e.end)
                prev.uncertain = prev.uncertain or e.uncertain
            else:
                out.append(
                    Entry(e.start, e.end, e.channel, e.speaker, e.text, e.uncertain)
                )
        return out

    def speakers(self) -> dict[str, float]:
        """每个人的发言时长，按长到短。"""
        acc: dict[str, float] = {}
        for e in self.entries:
            acc[e.label()] = acc.get(e.label(), 0.0) + max(0.0, e.end - e.start)
        return dict(sorted(acc.items(), key=lambda kv: -kv[1]))

    def to_markdown(self, title: str = "会议记录", meta: dict | None = None, gap_s: float = 1.5) -> str:
        rows = self.merged(gap_s)
        lines = [f"# {title}", ""]
        if meta:
            lines += [f"- {k}：{v}" for k, v in meta.items()]
            lines.append("")
        if not rows:
            lines.append("（没有识别到语音）")
        span = 0.0
        for e in rows:
            span = max(span, e.end)
        lines.append(f"时长 {hms(span)}，{len(rows)} 段发言，{len(self.speakers())} 位说话人")
        lines.append("")
        lines.append("| 时间 | 来源 | 说话人 | 内容 |")
        lines.append("| --- | --- | --- | --- |")
        for e in rows:
            flag = " ⚠︎" if e.uncertain else ""
            text = e.text.replace("|", "／")
            lines.append(f"| {hms(e.start)} | {e.side} | {e.speaker or '—'}{flag} | {text} |")
        lines.append("")
        stats = self.speakers()
        if stats:
            lines.append("## 发言占比")
            total = sum(stats.values()) or 1.0
            for name, sec in stats.items():
                lines.append(f"- {name}：{hms(sec)}（{sec / total:.0%}）")
        return "\n".join(lines)

    def to_text(self, gap_s: float = 1.5) -> str:
        return "\n".join(f"[{hms(e.start)}] {e.label()}：{e.text}" for e in self.merged(gap_s))

    def to_srt(self) -> str:
        blocks = []
        for i, e in enumerate(self.merged(0.8), 1):
            blocks.append(
                f"{i}\n{srt_ts(e.start)} --> {srt_ts(e.end)}\n{e.label()}：{e.text}\n"
            )
        return "\n".join(blocks)

    def to_jsonl(self) -> str:
        return "\n".join(json.dumps(e.as_dict(), ensure_ascii=False) for e in self.entries)

    def export(self, path: str, fmt: str = "md", title: str = "会议记录", meta: dict | None = None) -> str:
        fmt = (fmt or "md").lower()
        if fmt in ("md", "markdown"):
            body = self.to_markdown(title, meta)
        elif fmt == "srt":
            body = self.to_srt()
        elif fmt == "jsonl":
            body = self.to_jsonl()
        else:
            body = self.to_text()
        with open(path, "w", encoding="utf-8") as f:
            f.write(body + ("\n" if not body.endswith("\n") else ""))
        return path
