"""增量解码必须与从头推理逐位置一致（模型核心正确性）。"""

import numpy as np

from app.model import TinyCausalLM, TinyConfig


def test_prefill_logits_match_full_forward():
    model = TinyCausalLM(TinyConfig(seed=42))
    ids = [3, 7, 1, 9, 12, 5]
    full = model.forward_full(ids)
    prefill, kv = model.prefill(ids)
    assert np.allclose(full, prefill, atol=1e-6)


def test_incremental_decode_matches_full_forward_at_every_position():
    model = TinyCausalLM(TinyConfig(seed=42))
    ids = [3, 7, 1, 9, 12, 5, 2, 15, 0, 11]

    full = model.forward_full(ids)

    # 从长度 1 的 prefill 开始，逐个 token 增量解码
    _, past = model.prefill(ids[:1])
    for step in range(1, len(ids)):
        logits, new_kv = model.decode_step(ids[step], step, past)
        assert np.allclose(logits, full[step], atol=1e-5), (
            f"位置 {step} 增量结果与从头推理不一致")
        assert int(np.argmax(logits)) == int(np.argmax(full[step]))
        # 把新 KV 追加进工作缓存
        past = [
            (np.concatenate([k, nk[None]], axis=0),
             np.concatenate([v, nv[None]], axis=0))
            for (k, v), (nk, nv) in zip(past, new_kv)
        ]


def test_weights_are_deterministic():
    m1 = TinyCausalLM(TinyConfig(seed=2024))
    m2 = TinyCausalLM(TinyConfig(seed=2024))
    for key in m1.w:
        assert np.array_equal(m1.w[key], m2.w[key])


def test_token_id_validation(model_cfg):
    model = TinyCausalLM(model_cfg)
    import pytest
    with pytest.raises(ValueError):
        model.decode_step(model_cfg.vocab_size, 0,
                          [(np.zeros((1, model_cfg.n_heads, model_cfg.head_dim)),
                            np.zeros((1, model_cfg.n_heads, model_cfg.head_dim)))
                           for _ in range(model_cfg.n_layers)])
