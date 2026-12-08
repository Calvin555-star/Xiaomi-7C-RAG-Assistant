import streamlit as st
import os
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path

# 强制 Python 使用 UTF-8 编码，解决 Windows 下的 ascii 报错
os.environ["PYTHONUTF8"] = "1"

# ================= 配置区 =================
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
API_KEY = os.getenv("DEEPSEEK_API_KEY", "")

# 设置页面标题和图标
st.set_page_config(page_title="小米7C智能导购助手",
                   page_icon="🤖")
st.title("🤖 小米7C扫地机器人 - 真实口碑问答助手")
st.caption("基于 490 条小红书真实用户评价构建 (RAG 架构)")


# ================= 加载模型和数据库 =================
# 使用 @st.cache_resource 缓存模型，防止每次点击网页都重新加载，极大提升速度
@st.cache_resource
def load_resources():
    # 获取当前 web_app.py 所在的绝对目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 拼接处模型的绝对路径
    model_path = os.path.join(current_dir, 'local_bge_model')
    model = SentenceTransformer(model_path, local_files_only=True)

    # 数据库的绝对路径
    db_path = os.path.join(current_dir, 'my_rag_db')
    client_db = chromadb.PersistentClient(path=db_path)
    client_llm = OpenAI(api_key=API_KEY,base_url="https://api.deepseek.com")
    return model, client_db, client_llm


model, client_db, client_llm = load_resources()

# ================= 聊天记录状态管理 =================
if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示历史聊天记录
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ================= 核心问答逻辑 =================
def get_rag_response(question):
    # 1. 检索
    question_embedding = model.encode([question],
                                      normalize_embeddings=True).tolist()
    collection = client_db.get_collection(
        name='xiaomi_7c_knowledge')
    results = collection.query(
        query_embeddings=question_embedding, n_results=3)

    retrieved_texts = results['documents'][0]
    retrieved_sources = results['metadatas'][0]

    context = '\n'.join(
        [f"资料{i + 1}: {text}" for i, text in
         enumerate(retrieved_texts)])

    # 2. 生成
    prompt = f"""
        你是一个小米7C扫地机器人的专业客服，在回答用户问题时，你要热心、亲切、温柔，体现热情。请**严格根据**以下我提供的参考资料，回答用户的问题。

        【重要警告】：
        1. 如果参考资料中没有提到相关信息，请直接回答“抱歉，目前的用户评价中暂未提及该问题，并补充其他关于此产品的信息”，绝对不要自己编造或去互联网上搜索！
        2. 回答要简洁明了，提炼总结用户真实的使用体验，不要长篇大论。
        3. 回答要口语化，避免出现与用户有关的文字，比如‘用户表示’,'大部分用户说'等

        【参考资料】：
        {context}

        【用户问题】：
        {question}
    """

    response = client_llm.chat.completions.create(
        model="deepseek-flash",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )

    answer = response.choices[0].message.content
    sources = set(
        [meta['source'] for meta in retrieved_sources])

    return answer, sources, retrieved_texts


# ================= 接收用户输入 =================
if prompt := st.chat_input("请问关于小米7C，你想了解什么？"):
    # 把用户的话显示到界面上
    st.session_state.messages.append(
        {"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 调用大模型生成回答
    with st.chat_message("assistant"):
        with st.spinner("正在查阅小红书真实评价..."):
            answer, sources, raw_texts = get_rag_response(
                prompt)

            # 显示大模型回答
            st.markdown(answer)

            # 使用折叠面板显示溯源信息
            with st.expander(
                    "🔍 查看知识库检索来源 (防AI幻觉证明)"):
                st.write("**参考原贴：**")
                for s in sources:
                    st.write(f"- 《{s}》")
                st.write("**参考原话：**")
                for t in raw_texts:
                    st.info(t)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer})