# -*- coding: utf-8 -*-
"""
RAG 核心公共逻辑：统一的提示词与系统指令。
web_app.py 和 3_chat_rag.py 共用本模块，保证两个入口的回答风格一致、测试可比。
"""
import json

# 系统指令：两个入口都用同一句，避免模型行为漂移
SYSTEM_PROMPT = "你是一个严格遵循资料回答问题的AI助手，绝不瞎编。"
RECALL_N = 8   # 向量召回多少条候选
KEEP_N = 3     # 重排后保留多少条喂给生成

def llm_rerank(question, candidates, client_llm, model, keep=KEEP_N):
    """
    让大模型对候选 chunk 逐条打分(0~10)，按分数降序返回前 keep 条。
    candidates: list[str]，向量召回得到的候选文本
    返回: (kept_texts, kept_indices)  —— kept_indices 用于同步重排 metadatas，避免溯源错位
    """
    # 1. 把候选拼成带编号的清单，让模型按编号打分
    numbered = "\n".join([f"[{i + 1}] {text}" for i, text in enumerate(candidates)])
    
    rerank_prompt = f"""
    你是一个严谨的资料筛选助手。请判断下面每一条候选资料，对回答用户问题的相关程度，
    打 0~10 的整数分（10 = 完全相关、能直接回答；0 = 完全无关）。
    只输出 JSON，不要任何解释，格式：{{{{"scores": [{{{{"id": 1, "score": 8}}}}, ...]}}}}，id 对应候选编号。

    用户问题：{question}

    候选资料：
    {numbered}
    """
    response = client_llm.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": rerank_prompt}],
        temperature=0.0,   # 打分要稳定，温度必须设 0
    )
    raw = response.choices[0].message.content.strip()

    # 2. 解析 JSON。模型偶尔会用 ```json ... ``` 包裹，先剥掉
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1]
        raw = raw.rsplit("```", 1)[0]
    try:
        data = json.loads(raw)
        scores = {int(item["id"]): int(item["score"]) for item in data["scores"]}
    except Exception:
        print("  ⚠️ 重排结果解析失败，降级为不重排")
        return candidates[:keep], list(range(keep))   # 降级：直接用前 keep 条
    
    # 3. 按分数降序，取前 keep 条
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    kept_indices = [idx - 1 for idx, _ in ranked[:keep] if 1<= idx <= len(candidates)]
    kept_texts = [candidates[i] for i in kept_indices]
    return kept_texts, kept_indices

def build_rag_prompt(question, context):
    """根据用户问题和检索到的参考资料，拼装生成回答用的提示词。"""
    return f"""
        你是一个扫地机器人的专业导购助手，在回答用户问题时，你要热心、亲切、温柔，体现热情。请**严格根据**以下我提供的参考资料，回答用户的问题。
        如果参考资料涉及不同品牌或型号，请分别说明，不要把某个型号的用户反馈套用到其他型号上。

        【重要警告】：
        1. 如果参考资料中没有提到相关信息，请直接回答“抱歉，目前的用户评价中暂未提及该问题”，绝对不要自己编造或去互联网上搜索！
        2. 回答要简洁明了，提炼总结用户真实的使用体验，不要长篇大论。
        3. 回答要口语化，避免出现与用户有关的文字，比如‘用户表示’、‘大部分用户说’等。
        4. 如果检索到了相关资料，请在回答末尾加上一句：以上回答仅供参考，请您仔细斟酌。

        【参考资料】：
        {context}

        【用户问题】：
        {question}
    """


# ================= 评估指标（公共，web / 命令行 / 评估脚本共用）=================
SIM_THRESHOLD = 0.45   # 检索命中率阈值：相似度 >= 此值算"命中相关"


def retrieval_similarities(question, texts, embed_model):
    """返回每条候选文本与问题的余弦相似度（embed_model 需支持 encode 且归一化）。"""
    import numpy as np
    if not texts:
        return []
    q_vec = embed_model.encode([question], normalize_embeddings=True,
                               show_progress_bar=False)[0]
    cand_vecs = embed_model.encode(texts, normalize_embeddings=True,
                                   show_progress_bar=False)
    return [float(np.dot(q_vec, v)) for v in cand_vecs]


def summarize_retrieval(sims, threshold=SIM_THRESHOLD):
    """汇总检索相似度：返回均值与命中率。"""
    if not sims:
        return {"avg": 0.0, "hit_rate": 0.0}
    return {
        "avg": float(sum(sims) / len(sims)),
        "hit_rate": float(sum(1 for s in sims if s >= threshold) / len(sims)),
    }


def _parse_json(raw):
    """兼容模型用 ```json 包裹的情况，解析失败返回 None。"""
    if raw is None:
        return None
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1]
        raw = raw.rsplit("```", 1)[0]
    try:
        return json.loads(raw)
    except Exception:
        return None


def judge_faithfulness(answer, context, client_llm, model):
    """
    LLM 评委：把回答拆成事实陈述，逐条核对能否在 context 找到依据。
    返回 (faithfulness 0~1, claims)；失败返回 (None, [])。
    """
    prompt = f"""你是一个严谨的评估员。请判断【AI回答】中的每一条事实陈述，是否都能在【参考资料】中找到依据。

步骤：
1. 把 AI 回答拆成若干条独立的事实陈述（claim）；客套话、免责声明不算。
2. 逐条核对：能在参考资料中找到依据 → supported=true；找不到 → supported=false。
3. 只输出 JSON，不要解释。格式：
{{"claims":[{{"text":"...","supported":true}},...],"faithfulness":0.0}}
faithfulness = supported 数量 / 总 claim 数量（保留两位小数）。若没有任何事实陈述，faithfulness 记 1。

【参考资料】：
{context}

【AI回答】：
{answer}"""
    try:
        resp = client_llm.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}],
            temperature=0.0)
        data = _parse_json(resp.choices[0].message.content)
        if data and "faithfulness" in data:
            return float(data["faithfulness"]), data.get("claims", [])
    except Exception:
        pass
    return None, []


def judge_relevance(question, answer, client_llm, model):
    """LLM 评委：回答是否切题、解决了用户问题。返回 0~1，失败返回 None。"""
    prompt = f"""请判断【AI回答】是否切题、是否真正解决了【用户问题】。
只输出 JSON：{{"relevance":0.0,"reason":"一句话"}}，relevance 取 0~1（1=完全切题且解决，0=答非所问）。

【用户问题】：{question}
【AI回答】：{answer}"""
    try:
        resp = client_llm.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}],
            temperature=0.0)
        data = _parse_json(resp.choices[0].message.content)
        if data and "relevance" in data:
            return float(data["relevance"])
    except Exception:
        pass
    return None
