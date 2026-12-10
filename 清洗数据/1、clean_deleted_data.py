import pandas as pd
import re
import json

# 1. 读取数据
with open('../data/xhs_batch_data.json', 'r', encoding='utf-8') as f:
    data = json.load(f)
df = pd.DataFrame(data)

# ================= 核心逻辑：连根拔起删除“孤儿回复” =================

# 第一步：找出所有内容是“原评论已删除”（或类似提示）的一级评论的 comment_id
# 这里用 contains 模糊匹配，因为有时候提示语可能是“该评论已删除”等
deleted_parent_ids = df[
    (df['level'] == 1) &
    (df['content'].str.contains('原评论已删除|该评论已删除|已删除', na=False))
]['comment_id'].tolist()

# 第二步：只要 parent_id 在这个黑名单里的二级评论，全部标记为要删除
# 同时，把那些本身内容就是“原评论已删除”的也标记为要删除
rows_to_drop = df[
    (df['parent_id'].isin(deleted_parent_ids)) |
    (df['content'].str.contains('原评论已删除|该评论已删除|已删除', na=False))
].index

# 第三步：执行删除
df = df.drop(rows_to_drop)

print(f"连带删除了 {len(rows_to_drop)} 条“已删除评论”及其无用的子回复。")
# ======================================================================

# 4. 继续你原来的深度清洗（去除表情、过滤极短等）
def deep_clean(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r'\[.*?R\]', '', text) # 去掉小红书表情代码
    text = re.sub(r'[\r\n\t]', ' ', text) # 去掉换行
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['content'] = df['content'].apply(deep_clean)
df = df[df['content'].str.len() >= 8] # 过滤短文本

# 5. 保存
df.to_excel('../data/1、clean_data.xlsx', index=False)