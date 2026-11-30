"""Flask API 端到端测试。"""

import json


def test_full_api_flow(client):
    # 创建两个共享前缀的分支
    resp = client.post("/api/branches", json={"prompt_ids": [1, 2, 3, 4, 5], "count": 2})
    assert resp.status_code == 201
    data = resp.get_json()
    assert len(data["created"]) == 2
    assert data["state"]["cache"]["used_pages"] == 2

    # 分支 1 追加
    resp = client.post("/api/branches/1/append", json={"token_ids": [6, 7]})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["branch"]["tokens"] == [1, 2, 3, 4, 5, 6, 7]
    assert "next_token_id" in body["branch"]["prediction"]

    # 等价性校验
    resp = client.post("/api/branches/1/verify")
    assert resp.status_code == 200
    assert resp.get_json()["consistent"] is True

    # 状态查询
    state = client.get("/api/state").get_json()
    assert state["config"]["page_size"] == 4
    assert len(state["cache"]["frames"]) == state["config"]["max_pages"]

    # 关闭分支
    resp = client.delete("/api/branches/1")
    assert resp.status_code == 200
    assert resp.get_json()["result"]["closed_branch"] == 1

    # 重置
    resp = client.post("/api/reset")
    assert resp.status_code == 200
    assert resp.get_json()["state"]["cache"]["used_pages"] == 0


def test_api_insufficient_pages_returns_409_and_preserves_branch(app, client):
    # 用独立的小缓存引擎重建应用
    from app.config import AppConfig
    from app.engine import InferenceEngine
    from app.web import create_app
    from app.model import TinyConfig

    cfg = TinyConfig(vocab_size=32, dim=24, n_layers=2, n_heads=2,
                     mlp_hidden=32, max_pos=128, seed=777)
    small_app = create_app(engine=InferenceEngine(cfg, page_size=4, max_pages=3))
    c = small_app.test_client()

    assert c.post("/api/branches", json={"prompt_ids": [1, 2, 3, 4, 5]}).status_code == 201
    resp = c.post("/api/branches/1/append", json={"token_ids": list(range(6, 14))})
    assert resp.status_code == 409
    err = resp.get_json()
    assert err["error"] == "insufficient_pages"
    assert err["required"] > err["available"]

    state = c.get("/api/state").get_json()
    b = state["branches"][0]
    assert b["tokens"] == [1, 2, 3, 4, 5]
    assert b["last_refused"] is not None


def test_api_validation_errors(app, client):
    resp = client.post("/api/branches", json={"prompt_ids": [], "count": 1})
    assert resp.status_code == 400
    assert resp.get_json()["error"] == "bad_request"

    resp = client.post("/api/branches", json={"prompt_ids": [999], "count": 1})
    assert resp.status_code == 400

    resp = client.delete("/api/branches/42")
    assert resp.status_code == 404


def test_index_page_renders(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "分页 KV".encode() in resp.data
