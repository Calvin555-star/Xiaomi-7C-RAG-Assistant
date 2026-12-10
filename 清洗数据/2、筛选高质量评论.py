import pandas as pd
import re, random, os
from openai import OpenAI
import re
import time
from tqdm import tqdm  # 用于显示进度条
from dotenv import load_dotenv
from pathlib import Path

# ================= 配置区域 =================
# 1. 填入你的 DeepSeek API Key
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
# 2. DeepSeek 的官方 API URL
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
# 3. 你的文件路径
FILE_1 = '../data/1、clean_data.xlsx'
FILE_2 = '../data/2、high_quality_rag_data.xlsx'
File_3 = '../data/3、high_quality_DropNaN_rag_data.xlsx'
FILE_4 = '../data/4、final_no_title_rag_data.xlsx'
# ============================================

# pandaas简单筛选数据，合并视频标题和评论，标题和简介
def concat_data():
    # 1. 读取你刚刚清洗完的数据
    df = pd.read_excel('../data/1、clean_data.xlsx')

    print(f"原始数据总量：{len(df)} 条")

    # ================= 步骤一：提取并组装“视频简介”作为宏观知识 =================
    # 因为一个帖子有几十条评论，所以我们要对帖子去重，每个帖子只保留一条简介
    note_df = df.drop_duplicates(subset=['note_title'])[
        ['note_title', 'note_desc']].copy()

    # 过滤掉没有简介的帖子
    note_df = note_df[note_df['note_desc'].astype(str).str.len() > 20]

    # 【过滤 1：直接干掉无标题的图文贴】
    df = df[df['note_title'] != '无标题']
    df = df[df['note_title'].notna()]

    # 【过滤 2：干掉只有提问没有回答的“孤儿评论”】
    # 先找出所有有一级评论的 ID 集合
    parent_ids_with_replies = set(df[df['level'] == 2]['parent_id'].dropna())

    # 判断是不是纯提问
    def is_pure_question(text):
        if pd.isna(text): return False
        # 包含问号，或者包含“吗、怎么、多少、多久”等疑问词
        return bool(re.search(r'[？?]|吗|怎么|多少|多久|什么',str(text)))

    # 找出要删除的行：等级为1，是纯提问，且没有对应的子回复
    rows_to_drop = []
    for index, row in df.iterrows():
        if row['level'] == 1 and is_pure_question(row['content']):
            if row[
                'comment_id'] not in parent_ids_with_replies:
                rows_to_drop.append(index)

    df = df.drop(rows_to_drop)
    # ... 继续后续的父子拼接和保存 ...


    # 组装简介的 RAG 文本
    note_df['rag_chunk'] = "【视频标题：" + note_df[
        'note_title'].astype(
        str) + "】博主的使用心得和简介：" + note_df[
                               'note_desc'].astype(str)

    # ================= 步骤二：组装“评论”作为微观知识 =================

    # 过滤掉极短的废话评论（少于10个字）
    df = df[df['content'].astype(str).str.len() >= 10]

    # 黑名单：剔除纯社交废话、无意义提问
    blacklist = [
        '在哪里买', '怎么买', '多少钱买的', '求推荐', '蹲',
        '好滴', '谢谢',
        '我也想知道', '报个价', '留个脚印', '怎么弄',
        '求教程', '哪家店',
        '我也觉得', '哈哈哈哈', '是吗', '真的吗'
    ]

    def is_spam(text):
        for word in blacklist:
            if word in text: return True
        return False

    df = df[~df['content'].apply(is_spam)]

    # 处理二级评论的上下文（父子合并）
    parent_content_dict = dict(
        zip(df['comment_id'], df['content']))

    def build_context(row):
        if pd.notna(row['parent_id']) and row[
            'parent_id'] in parent_content_dict:
            parent_text = parent_content_dict[
                row['parent_id']]
            return f"【视频标题：{row['note_title']}】用户提问：{parent_text}。用户回复：{row['content']}"
        else:
            return f"【视频标题：{row['note_title']}】用户评论：{row['content']}"

    df['rag_chunk'] = df.apply(build_context, axis=1)
    comment_df = df[['note_title', 'rag_chunk']]

    # ================= 步骤三：将两者合并，组成最终的 RAG 知识库 =================

    # 把简介的块和评论的块上下拼接在一起
    final_rag_df = pd.concat([note_df[['note_title', 'rag_chunk']], comment_df],
        ignore_index=True)

    # 打乱顺序，保存
    final_rag_df = final_rag_df.sample(frac=1).reset_index(
        drop=True)
    final_rag_df.to_excel('../data/2、high_quality_rag_data.xlsx', index=False)

    print(f"✅ 筛选完成！")
    print(f"📌 提取出高质量简介（宏观知识）：{len(note_df)} 条")
    print(f"📌 提取出高质量评论（微观问答）：{len(comment_df)} 条")
    print(f"🎉 总计 RAG 语料：{len(final_rag_df)} 条，已保存至 2、high_quality_rag_data.xlsx")

# 删除没有标题的数据
def delete_no_title():
    df = pd.read_excel(FILE_2)
    df = df[df['note_title'] != '无标题']
    df.to_excel(File_3,index=False)
    print(f"✅ 删除完成！")
    print(f"🎉 总计 RAG 语料：{len(df)} 条，已保存至 3、high_quality_DropNaN_rag_data.xlsx")


# 调用大模型进行语义筛选数据
def is_high_quality(text, client):
    """
    调用大模型判断评论质量。
    返回 True (高质量) 或 False (低质量)
    """
    if pd.isna(text) or len(str(text)) < 5:
        return False

    prompt = f"""
    你是一个专业的数据清洗员。请判断下面这条关于扫地机器人的评论，是否包含具体的【使用体验、场景描述、优缺点分析、或实质性结论】。

    【判断标准】：
    - 包含具体的痛点、细节、场景（例如：家里有猫、续航怎样、漏水情况），算作高质量，回复 1。
    - 纯粹的比价（如“1288买的”）、毫无意义的社交废话（如“好滴”、“蹲一个”）、没有回答的纯提问（如“请问多少钱？”），算作低质量，回复 0。

    只能回复数字 1 或 0，绝对不要回复其他任何文字。

    评论内容：
    "{text}"
    """

    try:
        # 调用大模型，为了保证判断准确，temperature 设置为 0
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system",
                 "content": "你是一个只输出 0 或 1 的数据过滤器。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            max_tokens=5
        )

        result = response.choices[
            0].message.content.strip()

        # 用正则提取数字，防止大模型废话（比如返回“判断结果：1”）
        match = re.search(r'[01]', result)
        if match:
            return match.group() == '1'
        return False

    except Exception as e:
        print(f"\n❌ API 调用出错: {e}")
        time.sleep(2)  # 如果报错（比如限流），稍微等一下
        return False  # 保守起见，出错的当低质量丢掉


if __name__ == '__main__':
    # 1、运行concat_data()  4236条
    # concat_data()
    # 2、运行delete_no_title()删除没有标题的数据    4235条
    # delete_no_title()
    # 调用大模型进行语义筛选数据
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    print("📂 正在加载数据...")
    df = pd.read_excel(File_3)
    print(f"📊 初始数据量: {len(df)} 条")

    # 为了加快速度，我们可以只传 rag_chunk 列的内容去让大模型判断
    # 如果你有几千条数据，这里可能需要跑几十分钟，请耐心等待
    keep_mask = []

    print("🤖 开始调用 DeepSeek 进行语义级质检（带进度条）...")
    for text in tqdm(df['rag_chunk'], desc="Filtering"):
        # 判断结果，保留 True 的
        keep_mask.append(is_high_quality(text, client))
        # ⚠️ 非常重要：免费/低额度的 API 有并发限制，每次请求停顿 0.5 秒防封
        time.sleep(0.5)

    # 根据大模型的判断结果过滤 DataFrame
    df['is_high_quality'] = keep_mask
    final_df = df[df['is_high_quality'] == True]

    # 删掉辅助列，保存最终数据
    final_df = final_df.drop(columns=['is_high_quality'])

    print(f"\n🎉 质检完成！")
    print(f"🗑️ 删除了 {len(df) - len(final_df)} 条废话/低质量评论")
    print(f"✅ 最终保留了 {len(final_df)} 条优质干货！")

    final_df.to_excel(FILE_4, index=False)
    print(f"💾 完美数据已保存至: {FILE_4}")
    '''
    删除了 1263 条废话/低质量评论
    最终保留了 2972 条优质干货！
    '''

    ...