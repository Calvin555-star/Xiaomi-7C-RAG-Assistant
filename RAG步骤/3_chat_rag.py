import os
import sys
import time
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from pathlib import Path
from dotenv import load_dotenv

# 把本文件所在目录加入搜索路径，保证无论从哪个目录启动都能 import 到 rag_core
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_core import (build_rag_prompt, SYSTEM_PROMPT, llm_rerank, RECALL_N,
                      retrieval_similarities, summarize_retrieval,
                      judge_faithfulness, judge_relevance)

# ===== 功能开关（与 web_app.py 对齐）=====
COMPARE_MODE = False   # True: 每道题同时输出 纯大模型 vs RAG 两路回答对比
SHOW_METRICS = True    # True: 打印检索/生成质量指标（轻量，几乎不耗时）
DEEP_EVAL = False      # True: 额外跑 LLM 评委（忠实度/相关性），约 +5s/题


# ================= 1. 初始化配置 =================
# ⚠️ 填入你的 DeepSeek API Key
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")

client_llm = OpenAI(api_key=API_KEY,base_url=DEEPSEEK_BASE_URL)

print("🔄 正在加载 BGE 模型...")
# 加载本地模型（和建库时用的必须是同一个模型！）
model = SentenceTransformer('./local_bge_model')

print("🔄 正在连接向量数据库...")
client_db = chromadb.PersistentClient(path='./my_rag_db')


def get_llm_only_response(question):
    """纯大模型直接回答（不检索知识库），用于对比模式。与 web_app.py 行为一致。"""
    response = client_llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system",
             "content": "你是一个扫地机器人导购助手，请根据你的知识回答用户的问题。"},
            {"role": "user", "content": question}
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content


def print_metrics(metrics):
    """打印本次回答的质量指标（与 web_app 展示的指标对齐）。"""
    print("\n📊 [质量指标]")
    print(f"  召回相似度均值={metrics['recall_avg']:.3f} | "
          f"重排后={metrics['keep_avg']:.3f} | "
          f"重排提升={metrics['rerank_gain']:+.1%} | "
          f"命中率={metrics['hit_rate']:.0%}")
    print(f"  耗时: 检索={metrics['t_retrieve_ms']:.0f}ms "
          f"重排={metrics['t_rerank_ms']:.0f}ms "
          f"生成={metrics['t_gen_ms']:.0f}ms "
          f"总计={metrics['t_total_ms']:.0f}ms")
    if metrics.get('faithfulness') is not None:
        rel = metrics.get('relevance')
        rel_str = f"{rel:.2f}" if rel is not None else "N/A"
        print(f"  🔬 忠实度={metrics['faithfulness']:.2f} | "
              f"幻觉率={1 - metrics['faithfulness']:.0%} | "
              f"相关性={rel_str}")


def ask_rag(question, model, client_db):
    # 1.1 把用户提问转成向量
    t0 = time.time()
    question_embedding = model.encode(inputs=[question], normalize_embeddings=True,
                                      show_progress_bar=True).tolist()
    collection = client_db.get_collection(name='robot_vacuum_knowledge')
    results = collection.query(query_embeddings=question_embedding, n_results=RECALL_N)
    retrieved_texts = results['documents'][0]
    retrieved_sources = results['metadatas'][0]
    t_retrieve = (time.time() - t0) * 1000

    # 检索相似度（轻量指标，与 web_app 共用同一套算法）
    recall_sims = retrieval_similarities(question, retrieved_texts, model)
    recall_summary = summarize_retrieval(recall_sims)

    # 1.3 打印结果，把documents和metadatas按顺序打印
    for meta, data in zip(retrieved_sources, retrieved_texts):
        print(f'来源：{meta['source']}，资料：{data}')

    # ===== LLM 重排（与 web_app.py 共用同一套逻辑，保证两个入口行为一致）=====
    print("\n🔁 正在调用 LLM 重排...")
    t1 = time.time()
    retrieved_texts, kept_idx = llm_rerank(
        question, retrieved_texts, client_llm, LLM_MODEL)
    retrieved_sources = [retrieved_sources[i] for i in kept_idx]
    t_rerank = (time.time() - t1) * 1000
    keep_sims = [recall_sims[i] for i in kept_idx]
    keep_summary = summarize_retrieval(keep_sims)
    rerank_gain = ((keep_summary["avg"] - recall_summary["avg"])
                   / recall_summary["avg"] if recall_summary["avg"] > 0 else 0.0)
    print("重排后保留的来源:", [m['source'] for m in retrieved_sources])

    # 1.4 把检索到的资料合并为一段字符串
    context = '\n'.join([f"资料{i + 1}: {text}"
                         for i, text in enumerate(retrieved_texts)])
    prompt = build_rag_prompt(question, context)

    print("\n🤖 正在思考并生成回答...")
    t2 = time.time()
    response = client_llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )
    t_gen = (time.time() - t2) * 1000
    answer = response.choices[0].message.content

    # 汇总指标
    metrics = {
        "recall_avg": recall_summary["avg"],
        "keep_avg": keep_summary["avg"],
        "rerank_gain": rerank_gain,
        "hit_rate": recall_summary["hit_rate"],
        "t_retrieve_ms": t_retrieve,
        "t_rerank_ms": t_rerank,
        "t_gen_ms": t_gen,
        "t_total_ms": t_retrieve + t_rerank + t_gen,
        "faithfulness": None,
        "relevance": None,
    }
    if DEEP_EVAL:
        metrics["faithfulness"], _ = judge_faithfulness(
            answer, context, client_llm, LLM_MODEL)
        metrics["relevance"] = judge_relevance(
            question, answer, client_llm, LLM_MODEL)

    print(f'\n用户提问：{question}')

    # 对比模式：并排展示 纯大模型 vs RAG
    if COMPARE_MODE:
        llm_only = get_llm_only_response(question)
        print("\n" + "=" * 30 + " 对比模式 " + "=" * 30)
        print("🧠 [纯大模型回答]（未检索知识库，可能编造）")
        print(llm_only)
        print("-" * 50)
        print("📚 [RAG 检索增强回答]（基于真实用户评价）")
        print(answer)
        print("=" * 70)
    else:
        print(f"\n✨ [大模型最终回答]\n{answer}")

    # 打印溯源信息
    print("\n📚 [参考来源]：")
    for source in set([meta['source'] for meta in retrieved_sources]):
        print(f" - 来自原贴：《{source}》")

    if SHOW_METRICS:
        print_metrics(metrics)

if __name__ == '__main__':
    # 测试 1：库里肯定有的（用户真实反馈）
    ask_rag("云鲸 J5 实际用下来怎么样？有什么明显缺点？", model, client_db)
    ask_rag("科沃斯 X9 Pro 用几个月后容易出什么问题？售后靠谱吗？", model, client_db)
    ask_rag("追觅 S40 增强版漏扫严重吗？阳台门槛能过去吗？", model, client_db)
    ask_rag("石头 G30 卖四千多值不值？和两千元档比清洁力强多少？", model, client_db)
    ask_rag("小米 M30S 手动换水麻烦吗？清水箱和污水箱怎么区分？", model, client_db)
    ask_rag("云鲸 J5 的集尘袋要自己买吗？有没有尘盒？", model, client_db)
    ask_rag("石头 G30 和科沃斯 X9 Pro 哪个更值得买？", model, client_db)
    ask_rag("家里有短毛地毯，扫地机会不会把地毯越拖越脏？追觅和云鲸分别怎么处理的？", model, client_db)
    ask_rag("扫地机器人普遍有哪些通病？各品牌被吐槽最多的分别是什么？", model, client_db)
    ask_rag("家里养了猫，会缠毛发吗？", model, client_db)

    print("\n" + "=" * 50)

    # 测试 2：库里大概率没有的（考察防幻觉能力）
    ask_rag("这台机器人的电池寿命是几年？", model, client_db)
    ask_rag("戴森 V12 吸尘器续航多久？", model, client_db)