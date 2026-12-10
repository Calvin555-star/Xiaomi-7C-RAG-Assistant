import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import pandas as pd
# 嵌入式向量数据库，免安装
import chromadb
'''
    # 创建连接对象
    client = chromadb.PersistentClient(path=db_path)    # path是数据库的位置
    # 创建表
    collection = client.get_or_create_collection(name=col_name)     # name是表的名字，这个api既可以获得表对象也可以创建表
    # 向表添加数据
    collection.add(
        documents = texts,                      # 添加的原始文本
        embeddings = embeddings,                # documents对应的向量数据
        ids = ['0', '1', '2',...],              # 设置id
        metadatas = metadatas                   # 附带原贴标题等元素，方便以后溯源
    )
'''
# RAG的向量化模块
from sentence_transformers import SentenceTransformer
'''
    model = SentenceTransformer(model_path)
    embeddings = model.encode(
        inputs=texts,                   # 原始文本，只能是列表、ndarray、str，tensor等
        batch_size=32,                  # 每次输入32条数据
        normalize_embeddings=True,      # 是否对输入数据进行标准化
        show_progress_bar=True          # 是否展示进度条
    )
'''


# 1.1 读数据
data_path = '../data/4、final_no_title_rag_data.xlsx'
df = pd.read_excel(data_path)
print(df.columns)
# 1.2 获取note_title和rag_chunk
titles = df['note_title'].tolist()
texts = df['rag_chunk'].tolist()
print(f"✅ 成功读取 {len(texts)} 条干货数据！")


print("⏳ 正在批量生成向量（CPU跑，大概需要几秒到十几秒）...")
# 2.1 文本转向量化
model_path = './local_bge_model'
model = SentenceTransformer(model_path)

embeddings = model.encode(
    inputs=texts,
    batch_size=32,
    normalize_embeddings=True,
    show_progress_bar=True
)
print("✅ 所有数据向量化完毕！")

# 3.1 连接chromadb向量数据库
client = chromadb.PersistentClient(path='./my_rag_db')

# 创建表
collections = client.get_or_create_collection(name='robot_vacuum_knowledge')

# 添加内容
metadatas = [{'source': title} for title in titles]

collections.add(
    documents=texts,
    embeddings=embeddings,
    ids = [str(i) for i in range(len(texts))],
    metadatas=metadatas
)

print(f"\n🎉 大功告成！知识库构建完成！")
print(f"📊 当前数据库内共有 {collections.count()} 条向量数据！")