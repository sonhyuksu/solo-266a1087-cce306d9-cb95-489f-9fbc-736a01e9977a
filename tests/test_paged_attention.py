"""流式分页注意力优化的专项测试。

覆盖需求：
1. 历史 KV 直接从分支的 KV 页读取（零拷贝视图，不拼大数组）；
2. 历史 KV 副本与注意力分数临时数组空间不随历史页数增长；
3. 一次追加多个 token 时，每个位置都按本分支各页有效槽位 + 截至该位置的
   新 token 计算注意力，未满共享末页按实际填充读取；
4. 追加成功后末位 logits 与从头推理的最大绝对误差 <= 1e-5；
5. 解码中途报错时，分支序列、预测与页池占用保持原样。
"""

import numpy as np
import pytest

from app.engine import InferenceEngine
from app.model import TinyCausalLM
from app.paged_cache import CacheFullError


PROMPT = [1, 2, 3, 4, 5]


# --------------------------------------------------------------------------- #
# LayerKVReader：零拷贝、按有效槽位读取、与 gather 内容一致
# --------------------------------------------------------------------------- #
def test_layer_reader_yields_views_with_valid_fill_only(engine):
    engine.create_branches(PROMPT, count=1)
    cache = engine.cache
    table = engine._branches[1].page_table

    reader = cache.layer_reader(table, layer=0)
    total = 0
    frame_sizes = []
    for k, v in reader:
        # 视图直接指向帧池：与底层数组共享内存（零拷贝）
        fid = table[len(frame_sizes)]
        assert np.shares_memory(k, cache.k_store)
        assert np.shares_memory(v, cache.v_store)
        assert k.shape[0] == int(cache.fill[fid])  # 末页只暴露实际填充槽位
        frame_sizes.append(k.shape[0])
        total += k.shape[0]
    assert frame_sizes == [cache.page_size, 1]  # 5 token、页大小 4
    assert total == 5
    assert reader.n_valid == 5

    # 与旧 gather 路径内容逐元素一致
    gk, gv = cache.gather(table)[0]
    rk, rv = reader.materialize()
    np.testing.assert_array_equal(rk, gk)
    np.testing.assert_array_equal(rv, gv)


def test_reader_never_materializes_history_during_append(engine, monkeypatch):
    """生产追加路径不允许调用会复制整段历史的 gather/concatenate。"""
    engine.create_branches(PROMPT, count=2)

    def forbid_gather(*_a, **_kw):
        raise AssertionError("追加路径不得 gather 历史 KV（会随页数线性复制）")

    def forbid_concat(*_a, **_kw):
        raise AssertionError("追加路径不得 concatenate 历史 KV 大数组")

    monkeypatch.setattr(engine.cache, "gather", forbid_gather)
    monkeypatch.setattr(np, "concatenate", forbid_concat)

    view = engine.append_tokens(1, [6, 7, 8, 9, 10])
    assert view["length"] == 10
    assert engine.verify_branch(1)["consistent"]


# --------------------------------------------------------------------------- #
# 流式注意力与一次性注意力数学等价（模型级，随机 KV、多页分块）
# --------------------------------------------------------------------------- #
def test_streaming_attention_matches_one_shot_attention(model_cfg):
    model = TinyCausalLM(model_cfg)
    rng = np.random.default_rng(0)
    H, Dh = model_cfg.n_heads, model_cfg.head_dim

    # 137 个历史 token，按页大小 3 切块，末页未满（137 = 45*3 + 2）
    T = 137
    page = 3
    K = rng.standard_normal((T, H, Dh)).astype(np.float32)
    V = rng.standard_normal((T, H, Dh)).astype(np.float32)
    q = rng.standard_normal((1, H, Dh)).astype(np.float32)
    chunks = [(K[i:i + page], V[i:i + page]) for i in range(0, T, page)]
    assert chunks[-1][0].shape[0] == 2  # 末块仅 2 个有效槽位

    got = model._streaming_attention(q, lambda: iter(chunks))

    scale = 1.0 / np.sqrt(Dh)
    scores = np.einsum("qhd,khd->hqk", q.astype(np.float64),
                       K.astype(np.float64)) * scale
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    ref = np.einsum("hqk,khd->qhd", weights, V.astype(np.float64))

    assert got.shape == (1, H, Dh)
    assert np.max(np.abs(got - ref.astype(np.float32))) <= 1e-5


def test_streaming_attention_temp_space_is_bounded_by_page_size(model_cfg):
    """历史页数翻倍时，流式注意力产生的临时数组尺寸不得随之增长。"""
    model = TinyCausalLM(model_cfg)
    rng = np.random.default_rng(1)
    H, Dh = model_cfg.n_heads, model_cfg.head_dim
    page = model_cfg.head_dim // 2 or 2
    q = rng.standard_normal((1, H, Dh)).astype(np.float32)

    seen_score_sizes = []

    real_einsum = np.einsum

    def spying_einsum(sub, *args, **kwargs):
        out = real_einsum(sub, *args, **kwargs)
        if sub == "qhd,khd->hqk":  # 注意力分数临时数组
            seen_score_sizes.append(out.shape[-1])
        return out

    np.einsum = spying_einsum
    try:
        for n_pages in (4, 16, 64):
            seen_score_sizes.clear()
            T = n_pages * page
            K = rng.standard_normal((T, H, Dh)).astype(np.float32)
            V = rng.standard_normal((T, H, Dh)).astype(np.float32)
            chunks = [(K[i:i + page], V[i:i + page])
                      for i in range(0, T, page)]
            model._streaming_attention(q, lambda: iter(chunks))
            # 每块的分数宽度都不超过单页槽位数，与总页数无关
            assert seen_score_sizes
            assert max(seen_score_sizes) <= page
    finally:
        np.einsum = real_einsum


# --------------------------------------------------------------------------- #
# 引擎级：长分支多轮追加、多 token 追加，末位 logits 与从头推理一致
# --------------------------------------------------------------------------- #
def test_long_branch_repeated_appends_stay_consistent(model_cfg):
    eng = InferenceEngine(config=model_cfg, page_size=3, max_pages=80)
    eng.create_branches([2, 4, 6], count=1)
    rng = np.random.default_rng(11)
    # 多轮、每轮多 token，最终长度远超单次 prefill，横跨大量物理页
    for _ in range(12):
        chunk = rng.integers(0, model_cfg.vocab_size,
                             size=int(rng.integers(1, 6))).tolist()
        eng.append_tokens(1, chunk)
    verdict = eng.verify_branch(1, atol=1e-5)
    assert verdict["consistent"], verdict
    assert verdict["max_abs_diff"] <= 1e-5


def test_multi_token_append_each_position_uses_only_present_tokens(model_cfg):
    """一次追加 5 个 token：每个位置只能看到本分支历史页 + 截至该位置的新 token。"""
    eng = InferenceEngine(config=model_cfg, page_size=4, max_pages=40)
    eng.create_branches(PROMPT, count=1)
    new_ids = [6, 7, 8, 9, 10]
    eng.append_tokens(1, new_ids)

    # 逐位置与从头推理对比（forward_full 自带严格因果掩码）
    full = eng.model.forward_full(PROMPT + new_ids)
    # last_logits 对应末位
    assert np.max(np.abs(full[-1] - eng._branches[1].last_logits)) <= 1e-5
    assert eng.verify_branch(1)["consistent"]

    # 反事实：把追加序列改成不同 token，结果必须随之改变，
    # 证明注意力确实读到了本次追加的逐位置新 KV，而非固定历史
    eng2 = InferenceEngine(config=model_cfg, page_size=4, max_pages=40)
    eng2.create_branches(PROMPT, count=1)
    other = (model_cfg.vocab_size - 1)
    eng2.append_tokens(1, [other] * 5)
    assert not np.allclose(eng2._branches[1].last_logits,
                           eng._branches[1].last_logits)


def test_partial_shared_last_page_read_by_actual_fill(model_cfg):
    """共享的未满末页：COW 前后两支都必须与从头推理一致。"""
    eng = InferenceEngine(config=model_cfg, page_size=4, max_pages=30)
    eng.create_branches(PROMPT, count=3)  # 末帧 fill=1，被 3 支共享
    eng.append_tokens(1, [20, 21, 22])
    eng.append_tokens(2, [30])
    # 第三支完全不追加，仍指向原始共享末帧
    s = eng.snapshot()
    b3 = next(b for b in s["branches"] if b["branch_id"] == 3)
    assert b3["length"] == len(PROMPT)
    for bid in (1, 2, 3):
        assert eng.verify_branch(bid)["consistent"]


# --------------------------------------------------------------------------- #
# 原子性：页数不足 / 解码中途报错，序列、预测、页池占用全部保持原样
# --------------------------------------------------------------------------- #
def test_mid_decode_error_leaves_branch_and_pool_untouched(engine, monkeypatch):
    engine.create_branches(PROMPT, count=1)
    b = engine._branches[1]
    tokens_before = list(b.tokens)
    logits_before = b.last_logits.copy()
    table_before = list(b.page_table)
    used_before = engine.cache.used_pages
    fill_before = engine.cache.fill.copy()

    call = {"n": 0}
    real = engine.model._paged_transformer_block

    def flaky(x, layer, reader):
        call["n"] += 1
        if call["n"] == 3:  # 第二层第二个解码位置中途抛错
            raise RuntimeError("模拟解码中途故障")
        return real(x, layer, reader)

    monkeypatch.setattr(engine.model, "_paged_transformer_block", flaky)

    with pytest.raises(RuntimeError):
        engine.append_tokens(1, [6, 7, 8])

    assert b.tokens == tokens_before
    assert b.length == len(tokens_before)
    assert b.page_table == table_before
    np.testing.assert_array_equal(b.last_logits, logits_before)
    assert engine.cache.used_pages == used_before
    np.testing.assert_array_equal(engine.cache.fill, fill_before)

    # 故障后引擎仍可正常追加（暂存缓冲与页池都没有被污染）
    monkeypatch.undo()
    view = engine.append_tokens(1, [6, 7])
    assert view["tokens"] == tokens_before + [6, 7]
    assert engine.verify_branch(1)["consistent"]


def test_insufficient_pages_keeps_prediction_unchanged(model_cfg):
    eng = InferenceEngine(config=model_cfg, page_size=4, max_pages=3)
    eng.create_branches(PROMPT, count=1)  # 2 帧，剩 1
    b = eng._branches[1]
    logits_before = b.last_logits.copy()
    with pytest.raises(CacheFullError):
        eng.append_tokens(1, list(range(6, 14)))
    # 预测、序列、页池占用全部原样
    np.testing.assert_array_equal(b.last_logits, logits_before)
    assert b.tokens == PROMPT
    assert eng.cache.used_pages == 2
