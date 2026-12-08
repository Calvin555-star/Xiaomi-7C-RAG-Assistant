"""FastAPI 入口：/health、/chat（一次性）、/chat/stream（SSE 流式）。

启动：uvicorn api.main:app --reload --port 8000
文档：http://127.0.0.1:8000/docs
"""
import json
import logging
import time
from logging.handlers import RotatingFileHandler
from typing import List, Literal, Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from api import config, rag_core

# ---------- 日志：同时写文件和控制台 ----------
handler = RotatingFileHandler(config.LOG_DIR / "app.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    handlers=[handler, logging.StreamHandler()],
)
logger = logging.getLogger("api")

app = FastAPI(title="小米7C RAG API", version="2.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="用户问题")
    history: Optional[List[Message]] = Field(default=None, description="历史对话，可为空")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.time()
    response = await call_next(request)
    logger.info("%s %s -> %s %dms", request.method, request.url.path,
                response.status_code, int((time.time() - t0) * 1000))
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("未处理异常: %s", exc)
    return JSONResponse(status_code=500, content={"code": 500, "message": "服务内部错误，请稍后重试"})


@app.get("/health")
def health():
    return {"status": "ok", "collection": config.COLLECTION_NAME, "threshold": config.SIM_THRESHOLD}


@app.post("/chat")
def chat(req: ChatRequest):
    history = [m.model_dump() for m in req.history] if req.history else None
    return rag_core.answer(req.question, history)


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    history = [m.model_dump() for m in req.history] if req.history else None

    def event_generator():
        try:
            for event in rag_core.answer_stream(req.question, history):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:
            logger.exception("流式失败: %s", exc)
            yield f"data: {json.dumps({'type': 'error', 'message': '生成失败'}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )