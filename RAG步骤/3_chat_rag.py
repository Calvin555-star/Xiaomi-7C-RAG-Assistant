import os
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from pathlib import Path
from dotenv import load_dotenv


# ================= 1. 初始化配置 =================
# ⚠️ 填入你的 DeepSeek API Key
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
client_llm = OpenAI(api_key=API_KEY,base_url="https://api.deepseek.com")

print("🔄 正在加载 BGE 模型...")
# 加载本地模型（和建库时用的必须是同一个模型！）
model = SentenceTransformer('./local_bge_model')

print("🔄 正在连接向量数据库...")
client_db = chromadb.PersistentClient(path='./my_rag_db')


def ask_rag(question, model, client_db):
    # 1.1 把用户提问转成向量
    question_embedding = model.encode(inputs=[question], normalize_embeddings=True,
                                      show_progress_bar=True).tolist()

    # 1.2 从资料中检索最相似的3个数据
    # 获取表对象
    collection = client_db.get_collection(name='xiaomi_7c_knowledge')
    results = collection.query(query_embeddings=question_embedding,n_results=3)

    # 1.3 打印结果，把documents和metadatas按顺序打印
    retrieved_texts = results['documents'][0]
    retrieved_sources = results['metadatas'][0]
    for meta, data in zip(retrieved_sources, retrieved_texts):
        print(f'来源：{meta['source']}，资料：{data}')

    # 1.4 把检索到的资料合并为一段字符串
    context = '\n'.join([f"资料{i + 1}: {text}"
                         for i, text in enumerate(retrieved_texts)])

    # 2.1 构建提示词，要包含检索到的资料context和用户提问question
    prompt = f"""
        你是一个小米7C扫地机器人的专业客服。请**严格根据**以下我提供的参考资料，回答用户的问题。

        【重要警告】：
        1. 如果参考资料中没有提到相关信息，请直接回答“抱歉，目前的用户评价中暂未提及该问题”，绝对不要自己编造或去互联网上搜索！
        2. 回答要简洁明了，提炼总结用户真实的使用体验，不要长篇大论，如果检索到了相关资料，请在最后告诉用户以上回答仅供参考，请您仔细斟酌

        【参考资料】：
        {context}

        【用户问题】：
        {question}
    """

    print("\n🤖 正在思考并生成回答...")
    # 2.2 发送给大模型
    response = client_llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system",
             "content": "你是一个严格遵循资料回答问题的AI助手，绝不瞎编。"},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3  # 温度调低，降低幻觉
    )

    print(f'\n用户提问：{question}')
    answer = response.choices[0].message.content
    print(f"\n✨ [大模型最终回答]\n{answer}")

    # 打印溯源信息
    print("\n📚 [参考来源]：")
    for source in set([meta['source'] for meta in retrieved_sources]):
        print(f" - 来自原贴：《{source}》")

    pass

if __name__ == '__main__':
    # 测试 1：库里肯定有的（用户真实反馈）
    ask_rag("家里养了猫，会缠毛发吗？", model, client_db)

    print("\n" + "=" * 50)

    # 测试 2：库里大概率没有的（考察防幻觉能力）
    ask_rag("这台机器人的电池寿命是几年？", model, client_db)