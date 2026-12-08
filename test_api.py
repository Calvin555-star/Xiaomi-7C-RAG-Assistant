"""三个最小测试：pytest -q 即可跑。不需要真实 API Key 的那两条会跳过。"""
import os
import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_empty_question_rejected():
    r = client.post("/chat", json={"question": ""})
    assert r.status_code == 422  # Pydantic 校验拦住了


@pytest.mark.skipif(not os.getenv("DEEPSEEK_API_KEY"), reason="需要真实 key")
def test_fallback_when_not_in_kb():
    r = client.post("/chat", json={"question": "这台机器的电池寿命是几年？"})
    assert r.status_code == 200
    assert r.json()["fallback"] is True
