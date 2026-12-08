"""配置：全部从 .env 读，代码里不出现任何密钥。"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

# 模型和向量库的位置：默认指向你原来的 RAG步骤 目录，可用 .env 覆盖
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(ROOT / "RAG步骤" / "local_bge_model")))
DB_PATH = Path(os.getenv("DB_PATH", str(ROOT / "RAG步骤" / "my_rag_db")))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "xiaomi_7c_knowledge")

TOP_K = int(os.getenv("TOP_K", "5"))                       # 先召回 5 条
SIM_THRESHOLD = float(os.getenv("SIM_THRESHOLD", "0.35"))  # 低于此相似度视为没查到
MAX_HISTORY = int(os.getenv("MAX_HISTORY", "6"))           # 最多带 6 条历史（3 轮）

# 成本统计：单价填官网当期价格（元/千 token）；不填就只记 token 数，不算钱
PRICE_IN_PER_1K = float(os.getenv("PRICE_IN_PER_1K", "0"))
PRICE_OUT_PER_1K = float(os.getenv("PRICE_OUT_PER_1K", "0"))

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)