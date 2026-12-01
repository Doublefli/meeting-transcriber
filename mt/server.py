"""Web 面板：浏览器里实时看稿子。

两个必须守住的点（都是面试项目那边踩过的）：

  - **广播要并发 + 超时**。半死不活的 WebSocket 会让 send_json 永不返回，
    串行广播就会把整条管线一起卡死，表现是「有声音但一个字都不出」。
  - **事件从工作线程来**，必须 call_soon_threadsafe 回到事件循环，
    直接在识别线程里 await 是不行的。
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from .audio import list_devices
from .config import ROOT, Config
from .session import Session
from .settings import Settings

log = logging.getLogger(__name__)
WEB = ROOT / "web"
OUT_DIR = ROOT / "out"

CFG = Config.from_env()
SETTINGS = Settings.load()
SESSION: Session | None = None
LOOP: asyncio.AbstractEventLoop | None = None
EVENTS: asyncio.Queue = asyncio.Queue()


class Hub:
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()

    async def add(self, ws: WebSocket) -> None:
        await ws.accept()
        self.clients.add(ws)

    def drop(self, ws: WebSocket) -> None:
        self.clients.discard(ws)

    async def send(self, ws: WebSocket, payload: dict, timeout: float = 1.0) -> bool:
        try:
            await asyncio.wait_for(ws.send_json(payload), timeout)
            return True
        except Exception:
            self.drop(ws)
            try:
                await ws.close()
            except Exception:
                pass
            return False

    async def broadcast(self, payload: dict) -> None:
        if not self.clients:
            return
        await asyncio.gather(*(self.send(ws, payload) for ws in list(self.clients)))


HUB = Hub()


def _push(event: dict) -> None:
    """工作线程 → 事件循环。"""
    if LOOP is None:
        return
    try:
        LOOP.call_soon_threadsafe(EVENTS.put_nowait, event)
    except RuntimeError:
        pass


async def _pump() -> None:
    while True:
        event = await EVENTS.get()
        await HUB.broadcast(event)


app = FastAPI(title="meeting-transcriber")


@app.on_event("startup")
async def _startup() -> None:
    global SESSION, LOOP
    LOOP = asyncio.get_running_loop()
    SESSION = Session(CFG, on_event=_push, settings=SETTINGS)
    asyncio.create_task(_pump())
    asyncio.create_task(asyncio.to_thread(SESSION.warmup))


class StartReq(BaseModel):
    file: str = ""
    realtime: bool = False


class RenameReq(BaseModel):
    old: str
    new: str


class MatchReq(BaseModel):
    src: str  # 要并走的那位（key 或显示名）
    dst: str  # 并到哪位


class RebindReq(BaseModel):
    channel: str = "local"  # local | remote
    device: str = ""  # 留空 = 跟随系统当前默认设备


class LocalModeReq(BaseModel):
    single: bool = True


class ExportReq(BaseModel):
    fmt: str = "md"


class OpenReq(BaseModel):
    path: str = ""


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    p = WEB / "index.html"
    if not p.exists():
        return HTMLResponse("<h1>web/index.html 不存在</h1>", status_code=500)
    return HTMLResponse(p.read_text(encoding="utf-8"))


@app.get("/api/state")
async def state() -> dict:
    if SESSION is None:
        return {"running": False}
    return SESSION.snapshot()


@app.get("/api/devices")
async def devices() -> dict:
    try:
        return list_devices()
    except Exception as exc:
        return {"error": str(exc)}


# ---------- 设置 ----------
@app.get("/api/settings")
async def get_settings() -> dict:
    return SETTINGS.as_dict()


@app.post("/api/settings")
async def set_settings(patch: dict) -> dict:
    """改设置立刻生效：Settings 是同一个对象，Session 直接读它。

    录音开关中途打开也行 —— 从打开那一刻起开始写，前面的补不回来（没有缓冲）。
    """
    SETTINGS.update(patch or {})
    if SESSION is not None:
        SESSION.recorder.settings = SETTINGS
        if SETTINGS.save_audio:
            SESSION.recorder.ensure()
    return SETTINGS.as_dict()


@app.post("/api/open-folder")
async def open_folder(req: OpenReq) -> dict:
    """在资源管理器里打开会议文件夹（只允许打开录音目录下面的路径）。"""
    base = SETTINGS.base_dir.resolve()
    target = Path(req.path).resolve() if req.path else base
    try:
        target.relative_to(base)
    except ValueError:
        return JSONResponse({"ok": False, "error": "不在录音目录下"}, status_code=400)
    if not target.exists():
        return JSONResponse({"ok": False, "error": "目录还不存在（还没开始录音）"}, status_code=404)
    try:
        import os

        os.startfile(str(target))  # noqa: S606  Windows
        return {"ok": True, "path": str(target)}
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


@app.post("/api/clean-audio")
async def clean_audio() -> dict:
    """立刻清掉音频，保留清单和稿子（不想等会议结束用）。"""
    if SESSION is None or SESSION.recorder.dir is None:
        return {"ok": False, "error": "还没有录音"}
    n = SESSION.recorder.clean_audio()
    return {"ok": True, "removed": n}


@app.post("/api/start")
async def start(req: StartReq) -> dict:
    if SESSION is None:
        return JSONResponse({"ok": False, "error": "服务未就绪"}, status_code=503)
    if SESSION.running:
        return {"ok": True, "already": True}
    try:
        if req.file:
            SESSION.start_file(req.file, req.realtime)
        else:
            SESSION.start_live()
    except Exception as exc:
        log.exception("启动失败")
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
    return {"ok": True}


@app.post("/api/stop")
async def stop() -> dict:
    if SESSION is None:
        return {"ok": False}
    await asyncio.to_thread(SESSION.stop)
    return {"ok": True, "entries": len(SESSION.transcript)}


@app.post("/api/rename")
async def rename(req: RenameReq) -> dict:
    if SESSION is None:
        return {"ok": False}
    ok = SESSION.rename(req.old, req.new)
    return {"ok": ok}


@app.post("/api/merge")
async def merge(req: MatchReq) -> dict:
    if SESSION is None:
        return JSONResponse({"ok": False, "error": "服务未就绪"}, status_code=503)
    ok = SESSION.merge(req.src, req.dst)
    return {"ok": ok, "error": "" if ok else "合并失败（是不是跨了远端/本地，或者名字没对上）"}


@app.post("/api/rebind")
async def rebind(req: RebindReq) -> dict:
    """会议中换采集设备。device 留空 = 跟随系统当前默认设备。"""
    if SESSION is None:
        return JSONResponse({"ok": False, "error": "服务未就绪"}, status_code=503)
    ok = SESSION.swap_device(req.channel, req.device)
    return {"ok": ok, "error": "" if ok else "当前没有在采集，先开始转写"}


@app.post("/api/local-mode")
async def local_mode(req: LocalModeReq) -> dict:
    """本地通道一个人还是多个人。会议中随时可切，不用重启。"""
    if SESSION is None:
        return JSONResponse({"ok": False, "error": "服务未就绪"}, status_code=503)
    ok = SESSION.set_local_mode(req.single)
    return {"ok": ok, "local_single": SESSION.local_single}


@app.post("/api/export")
async def export(req: ExportReq) -> dict:
    if SESSION is None:
        return {"ok": False}
    if not len(SESSION.transcript):
        return JSONResponse({"ok": False, "error": "还没有内容"}, status_code=400)
    OUT_DIR.mkdir(exist_ok=True)
    fmt = (req.fmt or "md").lower()
    name = f"会议记录-{time.strftime('%Y%m%d-%H%M%S')}.{fmt if fmt != 'markdown' else 'md'}"
    path = await asyncio.to_thread(SESSION.export, str(OUT_DIR / name), fmt)
    return {"ok": True, "path": path, "name": name}


@app.get("/api/download")
async def download(name: str) -> FileResponse:
    p = (OUT_DIR / name).resolve()
    if not str(p).startswith(str(OUT_DIR.resolve())) or not p.exists():
        return JSONResponse({"ok": False, "error": "文件不存在"}, status_code=404)
    return FileResponse(p, filename=name)


@app.websocket("/ws")
async def ws(ws: WebSocket) -> None:
    await HUB.add(ws)
    try:
        if SESSION is not None:
            await ws.send_json({"type": "snapshot", **SESSION.snapshot()})
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        HUB.drop(ws)
    except Exception:
        HUB.drop(ws)
