"""RAG 核心逻辑：从你原来的 3_chat_rag.py 抽出来，去掉 print，改成可复用的函数。

关键改动（这几点就是面试要讲的）：
1. 检索结果带相似度，低于阈值直接走兜底，不调用大模型 —— 防幻觉从"提示词喊话"变成机制。
2. 支持多轮：history 会真正传给大模型（你原来的 web_app 存了历史但没用）。
3. 返回 token 用量和耗时，便于统计成本。
"""
import logging
import time
from functools import lru_cache
from typing import Any, Dict, Iterator, List, Optional

import chromadb
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from api import config

logger = logging.getLogger("rag")

FALLBACK = "抱歉，目前的用户评价中暂未提及该问题。"

SYSTEM_PROMPT = (
    "你是小米7C扫地机器人的客服，只能依据【参考资料】回答。"
    "资料里没有的信息，直接说资料未提及，绝不推测、绝不编造。"
    "回答简洁，提炼真实用户体验，不要长篇大论。"
)


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    logger.info("加载向量模型: %s", config.MODEL_PATH)
    return SentenceTransformer(str(config.MODEL_PATH), local_files_only=True)


@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=str(config.DB_PATH))
    return client.get_collection(name=config.COLLECTION_NAME)


@lru_cache(maxsize=1)
def get_llm() -> OpenAI:
    if not config.DEEPSEEK_API_KEY:
        raise RuntimeError("DEEPSEEK_API_KEY 未配置，请检查项目根目录的 .env")
    return OpenAI(api_key=config.DEEPSEEK_API_KEY, base_url=config.DEEPSEEK_BASE_URL)


def retrieve(question: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
    """向量检索 + 相似度过滤。

    注意：建库时用的是默认 l2 距离，且向量做了归一化，
    所以 余弦相似度 = 1 - l2距离/2。若你以后重建库时指定 cosine，改成 1 - distance。
    """
    top_k = top_k or config.TOP_K
    emb = get_model().encode([question], normalize_embeddings=True).tolist()
    res = get_collection().query(
        query_embeddings=emb,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    hits: List[Dict[str, Any]] = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        sim = 1 - dist / 2
        if sim < config.SIM_THRESHOLD:
            continue
        hits.append(
            {"text": doc, "source": (meta or {}).get("source", "未知来源"), "similarity": round(sim, 4)}
        )
    logger.info("检索: question=%r 命中=%d 阈值=%.2f", question, len(hits), config.SIM_THRESHOLD)
    return hits


def build_messages(question: str, hits: List[Dict[str, Any]], history: Optional[List[dict]] = None):
    context = "\n".join(f"资料{i + 1}: {h['text']}" for i, h in enumerate(hits))
    user_prompt = f"【参考资料】\n{context}\n\n【用户问题】\n{question}"
    messages: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history[-config.MAX_HISTORY:])
    messages.append({"role": "user", "content": user_prompt})
    return messages


def _usage_dict(usage) -> Dict[str, Any]:
    if not usage:
        return {}
    cost = None
    if config.PRICE_IN_PER_1K or config.PRICE_OUT_PER_1K:
        cost = round(
            usage.prompt_tokens / 1000 * config.PRICE_IN_PER_1K
            + usage.completion_tokens / 1000 * config.PRICE_OUT_PER_1K,
            6,
        )
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "cost_cny": cost,
    }


def answer(question: str, history: Optional[List[dict]] = None) -> Dict[str, Any]:
    t0 = time.time()
    hits = retrieve(question)
    if not hits:
        return {"answer": FALLBACK, "sources": [], "hits": [], "usage": {},
                "latency_ms": int((time.time() - t0) * 1000), "fallback": True}

    resp = get_llm().chat.completions.create(
        model=config.LLM_MODEL,
        messages=build_messages(question, hits, history),
        temperature=0.3,
    )
    usage = _usage_dict(resp.usage)
    result = {
        "answer": resp.choices[0].message.content,
        "sources": sorted({h["source"] for h in hits}),
        "hits": hits,
        "usage": usage,
        "latency_ms": int((time.time() - t0) * 1000),
        "fallback": False,
    }
    logger.info("问答完成 latency=%dms usage=%s", result["latency_ms"], usage)
    return result


def answer_stream(question: str, history: Optional[List[dict]] = None) -> Iterator[Dict[str, Any]]:
    """流式：依次产出 sources / delta / done 三类事件。"""
    t0 = time.time()
    hits = retrieve(question)
    yield {"type": "sources", "sources": sorted({h["source"] for h in hits}), "hits": hits}
    if not hits:
        yield {"type": "delta", "content": FALLBACK}
        yield {"type": "done", "fallback": True, "latency_ms": int((time.time() - t0) * 1000)}
        return

    messages = build_messages(question, hits, history)
    llm = get_llm()
    try:
        stream = llm.chat.completions.create(
            model=config.LLM_MODEL, messages=messages, temperature=0.3,
            stream=True, stream_options={"include_usage": True},
        )
    except Exception:  # 个别兼容服务不支持 stream_options，降级重试
        stream = llm.chat.completions.create(
            model=config.LLM_MODEL, messages=messages, temperature=0.3, stream=True
        )

    usage: Dict[str, Any] = {}
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
            yield {"type": "delta", "content": chunk.choices[0].delta.content}
        if getattr(chunk, "usage", None):
            usage = _usage_dict(chunk.usage)
    latency = int((time.time() - t0) * 1000)
    logger.info("流式完成 latency=%dms usage=%s", latency, usage)
    yield {"type": "done", "usage": usage, "fallback": False, "latency_ms": latency}