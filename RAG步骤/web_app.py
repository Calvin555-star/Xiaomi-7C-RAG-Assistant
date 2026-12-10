import streamlit as st
import os
import sys
import time
import json
import chromadb
from concurrent.futures import ThreadPoolExecutor
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path

# 把本文件所在目录加入搜索路径，保证无论从哪个目录启动都能 import 到 rag_core
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_core import (build_rag_prompt, SYSTEM_PROMPT,
                      llm_rerank, RECALL_N, KEEP_N,
                      retrieval_similarities, summarize_retrieval,
                      judge_faithfulness, judge_relevance)

# 强制 Python 使用 UTF-8 编码，解决 Windows 下的 ascii 报错
os.environ["PYTHONUTF8"] = "1"

# ================= 配置区 =================
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")

# 设置页面标题和图标
st.set_page_config(page_title="扫地机器人智能导购助手",
                   page_icon="🤖")
st.title("🤖 扫地机器人 - 真实口碑问答助手")
st.caption("基于小红书真实用户评价构建 (RAG 架构)")

# 对比模式开关：开启后同一问题并排展示「纯大模型」与「RAG 检索增强」两路回答，
# 直观体现 RAG 在「有真实依据、不编造」上的优势
compare_mode = st.toggle(
    "🔬 对比模式：RAG vs 纯大模型",
    value=False,
    help="开启后，同一问题会同时调用两路回答：左侧为不接知识库的纯大模型回答（可能编造），"
         "右侧为基于真实用户评价检索增强的回答（附溯源）。")

show_metrics = st.toggle(
    "📊 显示回答质量指标",
    value=True,
    help="展示本次回答的检索相似度、命中率、重排提升、各阶段耗时等轻量指标（额外耗时 <0.2s）。")

deep_eval = st.toggle(
    "🔬 深度评估：忠实度 / 相关性（约 +5 秒）",
    value=False,
    help="开启后额外调用 LLM 当评委，评估回答忠实度（事实有无依据）和相关性（是否切题），"
         "会增加约 5 秒等待与额外 token 消耗。")


# ================= 问题库（快捷提问）=================
# 持久化到 data/question_bank.json，重启不丢失；首次启动用内置测试题初始化
QB_PATH = Path(__file__).resolve().parent.parent / "data" / "question_bank.json"

DEFAULT_QUESTIONS = [
    "云鲸 J5 实际用下来怎么样？有什么明显缺点？",
    "科沃斯 X9 Pro 用几个月后容易出什么问题？售后靠谱吗？",
    "追觅 S40 增强版漏扫严重吗？阳台门槛能过去吗？",
    "石头 G30 卖四千多值不值？和两千元档比清洁力强多少？",
    "小米 M30S 手动换水麻烦吗？清水箱和污水箱怎么区分？",
    "云鲸 J5 的集尘袋要自己买吗？有没有尘盒？",
    "石头 G30 和科沃斯 X9 Pro 哪个更值得买？",
    "家里有短毛地毯，扫地机会不会把地毯越拖越脏？追觅和云鲸分别怎么处理的？",
    "扫地机器人普遍有哪些通病？各品牌被吐槽最多的分别是什么？",
    "家里养了猫，会缠毛发吗？",
    "这台机器人的电池寿命是几年？",
    "戴森 V12 吸尘器续航多久？",
]


def load_question_bank():
    if QB_PATH.exists():
        try:
            with open(QB_PATH, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list) and data:
                return [str(x) for x in data]
        except Exception:
            pass
    return list(DEFAULT_QUESTIONS)


def save_question_bank(questions):
    try:
        QB_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(QB_PATH, "w", encoding="utf-8") as f:
            json.dump(questions, f, ensure_ascii=False, indent=2)
    except Exception as e:
        st.warning(f"问题库保存失败: {e}")


def _rerun():
    try:
        st.rerun()
    except AttributeError:
        st.experimental_rerun()


# ================= 加载模型和数据库 =================
# 使用 @st.cache_resource 缓存模型，防止每次点击网页都重新加载，极大提升速度
@st.cache_resource
def load_resources():
    # 获取当前 web_app.py 所在的绝对目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 拼接处模型的绝对路径
    model_path = os.path.join(current_dir, 'local_bge_model')
    model = SentenceTransformer(model_path, local_files_only=True)

    # 注意：Chroma 在 Windows 下用含中文的绝对路径（如 RAG步骤）会报
    # Error loading hnsw index，所以先切到本文件目录，再用纯英文相对路径打开，
    # 与 3_chat_rag.py 的写法保持一致，且不受启动目录影响
    os.chdir(current_dir)
    client_db = chromadb.PersistentClient(path='./my_rag_db')
    client_llm = OpenAI(api_key=API_KEY,base_url=DEEPSEEK_BASE_URL)
    return model, client_db, client_llm


model, client_db, client_llm = load_resources()

# ================= 侧边栏：问题库快捷提问 =================
if "question_bank" not in st.session_state:
    st.session_state.question_bank = load_question_bank()

with st.sidebar:
    st.markdown("### 📋 快捷提问 / 问题库")
    st.caption("点击问题一键提问，可自行添加 / 删除（自动保存）")
    st.markdown(f"当前共 **{len(st.session_state.question_bank)}** 个问题")

    for i, q in enumerate(st.session_state.question_bank):
        c1, c2 = st.columns([6, 1])
        if c1.button(q, key=f"qb_ask_{i}", use_container_width=True):
            st.session_state.quick_ask = q
        if c2.button("🗑️", key=f"qb_del_{i}", help="删除该问题"):
            st.session_state.question_bank.pop(i)
            save_question_bank(st.session_state.question_bank)
            _rerun()

    st.markdown("---")
    new_q = st.text_input(
        "添加新问题", key="qb_new_input",
        placeholder="输入问题后点击下方按钮添加")
    if st.button("➕ 添加到问题库", key="qb_add", use_container_width=True):
        q = new_q.strip()
        if not q:
            st.warning("问题不能为空")
        elif q in st.session_state.question_bank:
            st.warning("该问题已存在")
        else:
            st.session_state.question_bank.append(q)
            save_question_bank(st.session_state.question_bank)
            _rerun()

# ================= 聊天记录状态管理 =================
if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示历史聊天记录
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ================= 核心问答逻辑 =================
def get_rag_response(question, deep_eval=False):
    # 1. 检索
    t0 = time.time()
    question_embedding = model.encode([question],
                                      normalize_embeddings=True).tolist()
    collection = client_db.get_collection(
        name='robot_vacuum_knowledge')
    results = collection.query(
        query_embeddings=question_embedding, n_results=RECALL_N)

    retrieved_texts = results['documents'][0]
    retrieved_sources = results['metadatas'][0]
    t_retrieve = (time.time() - t0) * 1000

    # 检索相似度（轻量：仅多一次候选编码，<0.2s）
    recall_sims = retrieval_similarities(question, retrieved_texts, model)
    recall_summary = summarize_retrieval(recall_sims)

    # ===== LLM 重排 =====
    t1 = time.time()
    retrieved_texts, kept_idx = llm_rerank(
        question, retrieved_texts, client_llm, LLM_MODEL)
    retrieved_sources = [retrieved_sources[i] for i in kept_idx]
    t_rerank = (time.time() - t1) * 1000
    # 重排后的相似度直接从召回相似度里按下标取，避免重复编码
    keep_sims = [recall_sims[i] for i in kept_idx]
    keep_summary = summarize_retrieval(keep_sims)
    rerank_gain = ((keep_summary["avg"] - recall_summary["avg"])
                   / recall_summary["avg"] if recall_summary["avg"] > 0 else 0.0)
    print("重排后保留的来源:", [m['source'] for m in retrieved_sources])

    context = '\n'.join(
        [f"资料{i + 1}: {text}" for i, text in
         enumerate(retrieved_texts)])

    # 2. 生成（提示词与 3_chat_rag.py 共用同一套，并补上 system 指令，保证两个入口行为一致）
    prompt = build_rag_prompt(question, context)
    t2 = time.time()
    response = client_llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )
    answer = response.choices[0].message.content
    t_gen = (time.time() - t2) * 1000

    sources = set(
        [meta['source'] for meta in retrieved_sources])

    # 3. 汇总指标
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
    # 深度评估：额外 2 次 LLM 调用（仅在开关开启时）
    if deep_eval:
        metrics["faithfulness"], _ = judge_faithfulness(
            answer, context, client_llm, LLM_MODEL)
        metrics["relevance"] = judge_relevance(
            question, answer, client_llm, LLM_MODEL)

    return answer, sources, retrieved_texts, metrics


def get_llm_only_response(question):
    """纯大模型直接回答（不检索知识库、不加『只基于资料』的约束）。
    故意不加检索，让模型凭自身知识自由发挥，用于和 RAG 回答做对比，
    暴露『泛泛而谈 / 编造具体参数』等问题，凸显 RAG 的价值。"""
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


def render_metrics(metrics):
    """把本次回答的质量指标渲染成卡片（轻量指标必显，深度评估仅在开启时显示）。"""
    with st.expander("📊 本次回答质量指标", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("检索相似度", f"{metrics['recall_avg']:.3f}")
        c2.metric("重排后相似度", f"{metrics['keep_avg']:.3f}",
                  delta=f"{metrics['rerank_gain']:+.1%}")
        c3.metric("命中率", f"{metrics['hit_rate']:.0%}")
        c4.metric("总耗时", f"{metrics['t_total_ms']:.0f} ms")
        c5, c6, c7 = st.columns(3)
        c5.metric("检索耗时", f"{metrics['t_retrieve_ms']:.0f} ms")
        c6.metric("重排耗时", f"{metrics['t_rerank_ms']:.0f} ms")
        c7.metric("生成耗时", f"{metrics['t_gen_ms']:.0f} ms")
        if metrics.get("faithfulness") is not None:
            st.markdown("---")
            st.caption("🔬 深度评估（LLM 评委）")
            d1, d2, d3 = st.columns(3)
            d1.metric("忠实度", f"{metrics['faithfulness']:.2f}")
            d2.metric("幻觉率", f"{1 - metrics['faithfulness']:.0%}")
            rel = metrics.get("relevance")
            d3.metric("相关性", f"{rel:.2f}" if rel is not None else "N/A")


# ================= 核心：提交一个问题并渲染回答 =================
def submit_question(question):
    """把问题作为用户消息提交，生成并渲染回答。
    聊天输入框和侧边栏快捷提问都走这里，保证行为一致。"""
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("正在生成回答..."):
            if compare_mode:
                # 对比模式：两路并行调用（纯大模型 + RAG），等待时间不翻倍
                with ThreadPoolExecutor(max_workers=2) as ex:
                    fut_rag = ex.submit(get_rag_response, question, deep_eval)
                    fut_llm = ex.submit(get_llm_only_response, question)
                    answer, sources, raw_texts, metrics = fut_rag.result()
                    llm_only_answer = fut_llm.result()

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("### 🧠 纯大模型回答")
                    st.caption("⚠️ 未检索真实用户评价，内容可能包含未经证实的信息")
                    st.markdown(llm_only_answer)
                with col2:
                    st.markdown("### 📚 RAG 检索增强回答")
                    st.caption("✅ 基于小红书真实用户评价，附溯源")
                    st.markdown(answer)
                    with st.expander(
                            "🔍 查看检索来源 (防AI幻觉证明)"):
                        st.write("**参考原贴：**")
                        for s in sources:
                            st.write(f"- 《{s}》")
                        st.write("**参考原话：**")
                        for t in raw_texts:
                            st.info(t)
                    if show_metrics:
                        render_metrics(metrics)
            else:
                answer, sources, raw_texts, metrics = get_rag_response(
                    question, deep_eval)
                st.markdown(answer)
                with st.expander(
                        "🔍 查看知识库检索来源 (防AI幻觉证明)"):
                    st.write("**参考原贴：**")
                    for s in sources:
                        st.write(f"- 《{s}》")
                    st.write("**参考原话：**")
                    for t in raw_texts:
                        st.info(t)
                if show_metrics:
                    render_metrics(metrics)

    st.session_state.messages.append({"role": "assistant", "content": answer})


# ================= 接收用户输入 =================
# 先处理侧边栏的快捷提问（点击问题按钮后在此触发）
if st.session_state.get("quick_ask"):
    submit_question(st.session_state.pop("quick_ask"))

if prompt := st.chat_input("请问你想了解哪款扫地机器人？"):
    submit_question(prompt)