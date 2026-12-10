# -*- coding: utf-8 -*-
"""
RAG 系统评估脚本：批量跑测试题集，量化衡量「检索质量」与「生成质量」。

指标体系：
  【检索质量】（无需标准答案，用 BGE 余弦相似度）
    - recall_sim_avg   : 向量召回的 RECALL_N 条与问题的平均相似度
    - keep_sim_avg     : 重排后保留的 KEEP_N 条与问题的平均相似度
    - rerank_gain      : 重排提升率 = (keep - recall) / recall   （>0 说明重排把更相关的顶上来了）
    - hit_rate         : 召回结果中相似度 > 阈值 的占比（近似 Top-K 命中率）
    - t_retrieve / t_rerank : 检索 / 重排耗时(ms)
  【生成质量】（LLM-as-judge 当评委）
    - faithfulness     : 忠实度 0~1，回答事实能否在检索资料中找到依据
    - hallucination    : 幻觉率 = 1 - faithfulness
    - relevance        : 相关性 0~1，回答是否切题、解决问题
    - t_gen            : 生成耗时(ms)
  【准确度】（可选有监督，需在 TEST_SET 里标注 expected_keywords）
    - keyword_coverage : 期望要点在回答中的覆盖率 0~1

运行：在 RAG步骤 目录下  python 4_evaluate_rag.py
报告：终端打印汇总表 + 导出 data/rag_evaluation_report.xlsx
"""
import os
import sys
import json
import time
import statistics

# 把本文件所在目录加入搜索路径，保证 import rag_core 成功
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path

from rag_core import (build_rag_prompt, SYSTEM_PROMPT,
                      llm_rerank, RECALL_N, KEEP_N,
                      retrieval_similarities, summarize_retrieval,
                      judge_faithfulness, judge_relevance, SIM_THRESHOLD)

# ================= 配置 =================
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(CURRENT_DIR)   # Chroma 中文路径兼容

COLLECTION_NAME = 'robot_vacuum_knowledge'

# 测试题集：expected_keywords 为【可选】期望要点，留空则不算覆盖率。
# 想评估"准不准"时，可手动填入你认为答案里应该出现的关键词/要点。
TEST_SET = [
    {"question": "云鲸 J5 实际用下来怎么样？有什么明显缺点？", "expected_keywords": []},
    {"question": "科沃斯 X9 Pro 用几个月后容易出什么问题？售后靠谱吗？", "expected_keywords": []},
    {"question": "追觅 S40 增强版漏扫严重吗？阳台门槛能过去吗？", "expected_keywords": []},
    {"question": "石头 G30 卖四千多值不值？和两千元档比清洁力强多少？", "expected_keywords": []},
    {"question": "小米 M30S 手动换水麻烦吗？清水箱和污水箱怎么区分？", "expected_keywords": []},
    {"question": "云鲸 J5 的集尘袋要自己买吗？有没有尘盒？", "expected_keywords": []},
    {"question": "石头 G30 和科沃斯 X9 Pro 哪个更值得买？", "expected_keywords": []},
    {"question": "家里有短毛地毯，扫地机会不会把地毯越拖越脏？追觅和云鲸分别怎么处理的？", "expected_keywords": []},
    {"question": "扫地机器人普遍有哪些通病？各品牌被吐槽最多的分别是什么？", "expected_keywords": []},
    {"question": "家里养了猫，会缠毛发吗？", "expected_keywords": []},
    # 防幻觉测试：库里大概率没有的
    {"question": "这台机器人的电池寿命是几年？", "expected_keywords": []},
    {"question": "戴森 V12 吸尘器续航多久？", "expected_keywords": []},
]


# ================= 模型与数据库加载 =================
print("🔄 加载 BGE 模型 ...")
model = SentenceTransformer('./local_bge_model')
print("🔄 连接向量数据库 ...")
client_db = chromadb.PersistentClient(path='./my_rag_db')
client_llm = OpenAI(api_key=API_KEY, base_url=DEEPSEEK_BASE_URL)


# ================= 工具函数 =================
def retrieve(question):
    """向量召回 RECALL_N 条，返回 texts/sources/sims + 耗时。
    相似度计算复用 rag_core.retrieval_similarities，与 web_app / 3_chat_rag 同一套算法。"""
    t0 = time.time()
    q_vec = model.encode([question], normalize_embeddings=True,
                         show_progress_bar=False)[0]
    collection = client_db.get_collection(name=COLLECTION_NAME)
    results = collection.query(
        query_embeddings=[q_vec.tolist()], n_results=RECALL_N)
    texts = results['documents'][0]
    sources = results['metadatas'][0]
    sims = retrieval_similarities(question, texts, model)
    t_retrieve = (time.time() - t0) * 1000
    return texts, sources, sims, t_retrieve


def generate_answer(question, context):
    """生成 RAG 回答，返回 answer + 耗时。"""
    t0 = time.time()
    prompt = build_rag_prompt(question, context)
    resp = client_llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
    )
    answer = resp.choices[0].message.content
    t_gen = (time.time() - t0) * 1000
    return answer, t_gen


# 忠实度 / 相关性评委已统一到 rag_core.judge_faithfulness / judge_relevance


def keyword_coverage(answer, keywords):
    """期望要点在回答中的覆盖率。"""
    if not keywords:
        return None
    hit = sum(1 for kw in keywords if kw and kw in answer)
    return hit / len(keywords)


# ================= 单题评估 =================
def evaluate_one(item):
    q = item["question"]
    expected = item.get("expected_keywords", [])
    print(f"\n{'='*60}\n❓ {q}")

    # 1. 检索
    texts, sources, sims, t_retrieve = retrieve(q)
    recall_sim_avg = statistics.mean(sims) if sims else 0.0
    hit_rate = sum(1 for s in sims if s >= SIM_THRESHOLD) / len(sims) if sims else 0.0
    print(f"  召回{RECALL_N}条 | 相似度均值={recall_sim_avg:.3f} | 命中率={hit_rate:.0%} | {t_retrieve:.0f}ms")

    # 2. 重排
    t0 = time.time()
    kept_texts, kept_idx = llm_rerank(q, texts, client_llm, LLM_MODEL)
    t_rerank = (time.time() - t0) * 1000
    kept_sims = [sims[i] for i in kept_idx]
    keep_sim_avg = statistics.mean(kept_sims) if kept_sims else 0.0
    rerank_gain = ((keep_sim_avg - recall_sim_avg) / recall_sim_avg
                   if recall_sim_avg > 0 else 0.0)
    print(f"  重排保留{KEEP_N}条 | 相似度均值={keep_sim_avg:.3f} | "
          f"重排提升={rerank_gain:+.1%} | {t_rerank:.0f}ms")

    # 3. 生成
    context = '\n'.join([f"资料{i+1}: {t}" for i, t in enumerate(kept_texts)])
    answer, t_gen = generate_answer(q, context)
    print(f"  生成完成 | {t_gen:.0f}ms")

    # 4. 生成质量评估（LLM 评委，复用 rag_core 公共函数）
    faithfulness, claims = judge_faithfulness(
        answer, context, client_llm, LLM_MODEL)
    relevance = judge_relevance(q, answer, client_llm, LLM_MODEL)
    hallucination = (1 - faithfulness) if faithfulness is not None else None

    # 5. 要点覆盖率
    cov = keyword_coverage(answer, expected)

    row = {
        "question": q,
        "answer": answer,
        "recall_sim_avg": round(recall_sim_avg, 4),
        "keep_sim_avg": round(keep_sim_avg, 4),
        "rerank_gain": round(rerank_gain, 4),
        "hit_rate": round(hit_rate, 4),
        "t_retrieve_ms": round(t_retrieve, 1),
        "t_rerank_ms": round(t_rerank, 1),
        "t_gen_ms": round(t_gen, 1),
        "faithfulness": faithfulness,
        "hallucination": hallucination,
        "relevance": relevance,
        "keyword_coverage": cov,
        "sources": " | ".join(sorted(set(m['source'] for m in sources))),
    }
    print(f"  📊 忠实度={fmt(faithfulness)} | 幻觉率={fmt(hallucination)} | "
          f"相关性={fmt(relevance)} | 要点覆盖={fmt(cov)}")
    return row


def fmt(v):
    return f"{v:.2f}" if isinstance(v, (int, float)) else "N/A"


# ================= 汇总与导出 =================
def aggregate(rows):
    def avg(key):
        vals = [r[key] for r in rows if isinstance(r[key], (int, float))]
        return statistics.mean(vals) if vals else None

    return {
        "题数": len(rows),
        "召回相似度均值": avg("recall_sim_avg"),
        "重排后相似度均值": avg("keep_sim_avg"),
        "重排提升率": avg("rerank_gain"),
        f"命中率(>={SIM_THRESHOLD})": avg("hit_rate"),
        "忠实度均值": avg("faithfulness"),
        "幻觉率均值": avg("hallucination"),
        "相关性均值": avg("relevance"),
        "要点覆盖率均值": avg("keyword_coverage"),
        "平均检索ms": avg("t_retrieve_ms"),
        "平均重排ms": avg("t_rerank_ms"),
        "平均生成ms": avg("t_gen_ms"),
    }


def print_report(summary):
    print("\n" + "=" * 60)
    print("📈 RAG 评估汇总报告")
    print("=" * 60)
    for k, v in summary.items():
        if isinstance(v, float):
            if k in ("重排提升率", f"命中率(>={SIM_THRESHOLD})", "幻觉率均值",
                     "要点覆盖率均值"):
                print(f"  {k:<18}: {v:+.1%}" if k == "重排提升率" else f"  {k:<18}: {v:.1%}")
            elif "ms" in k:
                print(f"  {k:<18}: {v:.0f}")
            else:
                print(f"  {k:<18}: {v:.3f}")
        else:
            print(f"  {k:<18}: {v}")
    print("=" * 60)


def export_excel(rows, summary):
    out_dir = Path(CURRENT_DIR).parent / "data"
    out_path = out_dir / "rag_evaluation_report.xlsx"
    try:
        import pandas as pd
        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            pd.DataFrame(rows).to_excel(writer, sheet_name="逐题明细", index=False)
            pd.DataFrame([summary]).to_excel(writer, sheet_name="汇总", index=False)
        print(f"✅ 报告已导出: {out_path}")
    except Exception as e:
        print(f"⚠️ Excel 导出失败({e})，降级为 CSV")
        import csv
        csv_path = out_dir / "rag_evaluation_report.csv"
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(f"✅ 报告已导出(CSV): {csv_path}")


# ================= 主入口 =================
if __name__ == "__main__":
    print(f"评估配置: RECALL_N={RECALL_N} KEEP_N={KEEP_N} "
          f"模型={LLM_MODEL} 相似度阈值={SIM_THRESHOLD}")
    rows = []
    for item in TEST_SET:
        try:
            rows.append(evaluate_one(item))
        except Exception as e:
            print(f"  ❌ 本题评估出错: {e}")
    if not rows:
        print("没有任何成功评估的题目，退出。")
        sys.exit(1)
    summary = aggregate(rows)
    print_report(summary)
    export_excel(rows, summary)
    print("\n💡 提示：在 TEST_SET 里给题目填 expected_keywords（期望要点），"
          "即可获得有监督的『要点覆盖率』指标，更直接衡量回答准不准。")
