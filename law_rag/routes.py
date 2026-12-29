from typing import Optional
from pydantic import BaseModel
from fastapi.responses import FileResponse
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool
import os
import random
import uuid

from base import config, logger
from main_plus import QASystem

# 启动时实例化（加载模型、连接数据库，耗时较长）
qa_system = QASystem()

router = APIRouter()

project_root = os.path.dirname(__file__)

# 首页
@router.get("/")
def index():
    return FileResponse(os.path.join(project_root, "static", "index.html"))


@router.get("/health")
def health():
    return {"status": "healthy"}


# 会话列表
@router.get("/api/sessions")
def get_sessions():
    return {"sessions": qa_system.get_sessions()}


# 某会话的历史对话
@router.get("/api/history/{session_id}")
def get_history(session_id):
    history = qa_system.get_session_history(session_id)
    return {"session_id": session_id, "history": history}


# 删除会话历史
@router.delete("/api/history/{session_id}")
def delete_history(session_id):
    qa_system.delete_session_history(session_id)
    return {"session_id": session_id, "history": []}


class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    source_filter: Optional[str] = None


GREETINGS = [
    "你好", "您好", "hi", "hello",
    "你是谁", "您是谁", "你叫什么", "你的名字", "who are you",
    "在吗", "在不在", "有人吗",
    "干嘛呢", "你在干嘛", "做什么",
]

GREETING_RESPONSES = [
    "你好！我是法律智能助手，专注于解答法律咨询问题，很高兴为你服务！",
    "我是法律智能助手，你可以向我咨询婚姻、合同、劳动、刑事等方面的法律问题！",
    "我在！请描述你遇到的法律问题，我会尽力为你解答！",
    "我正在待命，随时为你提供法律常识与维权思路参考！",
]


def check_greeting(query):
    query = query.strip().lower().rstrip("!?,;:.，。！？；：")
    if query in GREETINGS:
        return random.choice(GREETING_RESPONSES)
    return None


# 非流式查询：BM25 命中直接返回；未命中引导前端走 WebSocket 流式 RAG
@router.post("/api/query")
def query(request: QueryRequest):
    query = request.query
    # 兜底：没有 session_id 时后端补一个，避免 NOT NULL 写入失败
    session_id = request.session_id or str(uuid.uuid4())
    source_filter = request.source_filter

    greeting = check_greeting(query)
    if greeting:
        return {"answer": greeting, "is_streaming": False, "session_id": session_id}

    answer, need_rag = qa_system.bm25_search.search(query)
    if answer and not need_rag:
        return {"answer": answer, "is_streaming": False, "session_id": session_id}
    return {"answer": "未命中bm25检索，需要rag检索", "is_streaming": True, "session_id": session_id}


_STREAM_END = object()


def _next_or_end(generator):
    try:
        return next(generator)
    except StopIteration:
        return _STREAM_END


# 流式回答：start -> token... -> end / error
@router.websocket("/api/stream")
async def query_stream(websocket: WebSocket):
    await websocket.accept()
    generator = None
    try:
        request = await websocket.receive_json()
        query = request.get("query")
        session_id = request.get("session_id") or str(uuid.uuid4())
        source_filter = request.get("source_filter")

        await websocket.send_json({"type": "start", "session_id": session_id})

        generator = qa_system.query_stream(
            query, session_id=session_id, source_filter=source_filter
        )
        while True:
            token = await run_in_threadpool(_next_or_end, generator)
            if token is _STREAM_END:
                break
            await websocket.send_json({"type": "token", "token": token})

        await websocket.send_json({"type": "end"})
    except WebSocketDisconnect:
        logger.info("客户端断开连接，停止流式生成")
    except Exception as e:
        logger.error(f"流式回答失败: {e}")
        try:
            await websocket.send_json({"type": "error", "error": str(e)})
        except Exception:
            pass
    finally:
        if generator is not None:
            generator.close()


# 律法分类（来自 law_faq 表）
@router.get("/api/sources")
def get_sources():
    try:
        return {"sources": qa_system.get_categories()}
    except Exception as e:
        logger.error(f"获取分类失败: {e}")
        return {"sources": []}


@router.post("/api/create_session")
def create_session():
    return {"session_id": str(uuid.uuid4())}
