FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# 先装 CPU 版 torch，避免拉几个 G 的 CUDA 包
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY api/requirements.txt /app/api/requirements.txt
RUN pip install -r /app/api/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

COPY api /app/api

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
