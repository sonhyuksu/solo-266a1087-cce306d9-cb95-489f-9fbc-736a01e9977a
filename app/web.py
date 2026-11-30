"""Flask 本地推理页面与 JSON API。"""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from .config import AppConfig
from .engine import BranchNotFound, EngineError, InferenceEngine
from .paged_cache import CacheFullError


def create_app(config: AppConfig | None = None,
               engine: InferenceEngine | None = None) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    cfg = config or AppConfig()
    app.extensions["inference_engine"] = engine or InferenceEngine(
        config=cfg.model, page_size=cfg.page_size, max_pages=cfg.max_pages)
    engine = app.extensions["inference_engine"]

    @app.errorhandler(EngineError)
    def _engine_error(exc):
        return jsonify({"error": "bad_request", "message": str(exc)}), 400

    @app.errorhandler(CacheFullError)
    def _cache_full(exc: CacheFullError):
        return jsonify({
            "error": "insufficient_pages",
            "message": str(exc),
            "required": exc.required,
            "available": exc.available,
        }), 409

    @app.errorhandler(BranchNotFound)
    def _not_found(exc):
        return jsonify({"error": "not_found", "message": str(exc)}), 404

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/state")
    def state():
        return jsonify(engine.snapshot())

    @app.post("/api/branches")
    def create_branches():
        body = request.get_json(silent=True) or {}
        count = body.get("count", 1)
        created = engine.create_branches(body.get("prompt_ids"), count)
        return jsonify({"created": created, "state": engine.snapshot()}), 201

    @app.post("/api/branches/<int:branch_id>/append")
    def append(branch_id: int):
        body = request.get_json(silent=True) or {}
        view = engine.append_tokens(branch_id, body.get("token_ids"))
        return jsonify({"branch": view, "state": engine.snapshot()})

    @app.post("/api/branches/<int:branch_id>/verify")
    def verify(branch_id: int):
        return jsonify(engine.verify_branch(branch_id))

    @app.delete("/api/branches/<int:branch_id>")
    def close_branch(branch_id: int):
        result = engine.close_branch(branch_id)
        return jsonify({"result": result, "state": engine.snapshot()})

    @app.post("/api/reset")
    def reset():
        return jsonify({"result": engine.reset(), "state": engine.snapshot()})

    return app
