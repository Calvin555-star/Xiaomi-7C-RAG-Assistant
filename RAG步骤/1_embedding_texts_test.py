import os
# 在导入任何相关库之前，设置镜像环境变量
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 导包
import pandas as pd
import chromadb
# 导入RAG的向量化工具
from sentence_transformers import SentenceTransformer


# 1.1 读数据
# df = pd.read_excel('../data/4、final_no_title_rag_data.xlsx')
# print(df.info())
# texts = df['rag_chunk'].tolist()
texts = [
    "【帖子：小米7c使用感受】用户评论：基站漏水严重，换了一台。",
    "【帖子：小米7c使用感受】用户评论：没有漏水，扫得很干净。",
    "【帖子：小米7c分享】用户提问：家里有两只猫，可以扫干净吗？ 用户回答：机器人扫得很干净，不缠毛发，放心买"
]

# 1.2 批量生成向量
model_path = './local_bge_model'

model = SentenceTransformer(model_path)
embeddings = model.encode(inputs=texts, batch_size=32, normalize_embeddings=True)
# print(embeddings, type(embeddings))   # <class 'numpy.ndarray'>

# 2.1 初始化本地数据库文件，自动创建文件夹
client = chromadb.PersistentClient(path='./my_rag_db')

# 2.2 创建一个集合（类似给数据库创建表）
collection = client.get_or_create_collection(name='xiaomi_7c_knowledge')

# 2.3 把向量数据存进去
collection.add(
    documents=texts,                                                    # 原始文本
    embeddings=embeddings.tolist(),                                     # 上面生成的512维向量
    ids=[str(i) for i in range(len(texts))],                            # 给每条数据编个号
    # metadatas=[{"source": title} for title in df['note_title']]       # 附带原贴标题等元素，方便以后溯源
)

# 3.1 模拟用户提问
query = "家里有猫，扫把馋毛发吗？"

# 3.2 把提问也变成向量
query_embedding = model.encode(inputs=[query], normalize_embeddings=True).tolist()

# 3.3 去Chroma库里搜索最相似的 2 条干货
results = collection.query(
    query_embeddings=query_embedding,    # 输入要搜索的向量
    n_results=2                          # 返回最相似的3个结果
)
# 3.4 打印看结果
print(type(results), results, sep='\n')     # dict
print("大模型检索到的相关知识：")
for i in range(2):
    print(f'第{i}条：{results["documents"][0][i]}')
