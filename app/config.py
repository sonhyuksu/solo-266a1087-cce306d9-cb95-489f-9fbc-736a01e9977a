"""环境变量配置。"""

from __future__ import annotations

import os

from .model import TinyConfig


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise RuntimeError(f"环境变量 {name} 必须是整数，收到 {raw!r}")


class AppConfig:
    def __init__(self):
        self.model = TinyConfig(
            vocab_size=_int_env("MODEL_VOCAB_SIZE", 64),
            dim=_int_env("MODEL_DIM", 32),
            n_layers=_int_env("MODEL_N_LAYERS", 2),
            n_heads=_int_env("MODEL_N_HEADS", 2),
            mlp_hidden=_int_env("MODEL_MLP_HIDDEN", 64),
            max_pos=_int_env("MODEL_MAX_POS", 128),
            seed=_int_env("MODEL_SEED", 1234),
        )
        self.page_size = _int_env("CACHE_PAGE_SIZE", 4)
        self.max_pages = _int_env("CACHE_MAX_PAGES", 16)
