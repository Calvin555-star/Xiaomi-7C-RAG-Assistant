# 小米7C扫地机器人 - 真实口碑 RAG 问答助手

基于大模型（LLM）与检索增强生成（RAG）架构的垂直领域智能问答系统。从零实现数据爬取、清洗、向量化建库到前端交互的全栈闭环。

## 📸 演示效果
<img width="2555" height="1403" alt="image" src="https://github.com/user-attachments/assets/729d3240-5a30-4923-890f-b13a40ef4e1c" />


## 🛠️ 技术栈
- **数据获取**：DrissionPage (爬虫), Pandas (数据清洗)
- **数据质检**：DeepSeek API (LLM 语义级别过滤)
- **向量化模型**：BAAI/bge-small-zh-v1.5 (离线部署)
- **向量数据库**：ChromaDB
- **大模型生成**：DeepSeek API
- **前端展示**：Streamlit

## 🚀 快速启动
1. 克隆仓库：
   `git clone 你的仓库地址`
2. 安装依赖：
   `pip install -r requirements.txt`
3. 将本地 BGE 模型下载至 `./local_bge_model` 目录（可使用 ModelScope 下载）。
4. 运行建库脚本（需准备数据）：
   `python 2_build_ebdDB.py`
5. 运行前端应用：
   `streamlit run web_app.py`

## 🧠 核心亮点
1. **双层数据清洗 Pipeline**：结合 Pandas 物理规则与 LLM 语义审查，将6000+数据量，提纯 3000 条高质量干货，解决 RAG 幻觉问题，包含5个品牌的扫地机器人。
2. **防幻觉与溯源机制**：严格约束 Prompt，并在前端实现“回答-原帖-原话”的溯源展示，提升 AI 可信度。
