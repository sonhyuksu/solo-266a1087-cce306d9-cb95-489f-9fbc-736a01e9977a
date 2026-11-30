"""引擎层：多分支共享、增量等价、页数不足原子性、关闭回收。"""

import numpy as np
import pytest

from app.engine import BranchNotFound, EngineError, InferenceEngine
from app.paged_cache import CacheFullError


PROMPT = [1, 2, 3, 4, 5]


def test_create_branches_share_prefix_frames(engine):
    views = engine.create_branches(PROMPT, count=3)
    assert len(views) == 3
    state = engine.snapshot()
    # 5 个 token、页大小 4 -> 2 个物理帧，3 个分支共享同一份
    assert state["cache"]["used_pages"] == 2
    tables = {tuple(b["page_table"]) for b in state["branches"]}
    assert len(tables) == 1
    frames = [f for f in state["cache"]["frames"] if f["in_use"]]
    assert all(f["refs"] == 3 for f in frames)
    # 所有分支对下一 token 的预测一致（同提示词、同权重）
    preds = {b["prediction"]["next_token_id"] for b in state["branches"]}
    assert len(preds) == 1


def test_append_uses_cache_and_matches_full_forward(engine):
    engine.create_branches(PROMPT, count=2)
    view = engine.append_tokens(1, [6, 7, 8])
    assert view["tokens"] == PROMPT + [6, 7, 8]

    verdict = engine.verify_branch(1)
    assert verdict["consistent"] is True
    assert verdict["max_abs_diff"] <= 1e-5

    # 未追加的分支保持原长度，追加分支独立演进
    state = engine.snapshot()
    by_id = {b["branch_id"]: b for b in state["branches"]}
    assert by_id[2]["length"] == 5
    assert by_id[1]["length"] == 8


def test_divergent_branches_both_stay_consistent_after_cow(engine):
    engine.create_branches(PROMPT, count=2)  # 末页（第 5 槽）共享
    engine.append_tokens(1, [10])
    engine.append_tokens(2, [20, 21])
    engine.append_tokens(1, [11, 12, 13, 14])
    assert engine.verify_branch(1)["consistent"]
    assert engine.verify_branch(2)["consistent"]

    state = engine.snapshot()
    t1 = next(b for b in state["branches"] if b["branch_id"] == 1)
    t2 = next(b for b in state["branches"] if b["branch_id"] == 2)
    # COW 后两分支末帧指向不同物理帧
    assert t1["page_table"][-1] != t2["page_table"][-1]
    # 前缀首帧仍共享
    assert t1["page_table"][0] == t2["page_table"][0]


def test_append_insufficient_pages_is_refused_without_progress_change(engine):
    engine.create_branches(PROMPT, count=1)  # 占用 2 / 20 帧
    # 人为缩小可用空间：再创建若干分支直到接近上限
    # 直接构造容量紧张场景——把 max_pages 调小的引擎
    small = InferenceEngine(config=engine.cfg, page_size=4, max_pages=3)
    small.create_branches(PROMPT, count=1)  # 2 帧，剩 1 帧
    before = small.snapshot()
    with pytest.raises(CacheFullError):
        small.append_tokens(1, list(range(6, 14)))  # 需要 COW+多帧，放不下
    after = small.snapshot()
    b = after["branches"][0]
    assert b["tokens"] == PROMPT
    assert b["length"] == 5
    assert after["cache"]["used_pages"] == before["cache"]["used_pages"]
    assert b["last_refused"] is not None

    # 放得下的追加仍然成功，证明缓存未被失败操作污染
    view = small.append_tokens(1, [6])
    assert view["tokens"] == PROMPT + [6]
    assert small.verify_branch(1)["consistent"]


def test_close_branch_reclaims_only_unshared_frames(engine):
    engine.create_branches(PROMPT, count=2)
    engine.append_tokens(1, [9, 9, 9, 9])
    used_before = engine.snapshot()["cache"]["used_pages"]

    result = engine.close_branch(1)
    state = engine.snapshot()
    # 共享前缀帧仍被分支 2 引用，不能回收；只回收分支 1 独占的帧
    assert result["reclaimed_pages"] >= 1
    assert state["cache"]["used_pages"] < used_before
    frames = [f for f in state["cache"]["frames"] if f["in_use"]]
    assert all(f["refs"] == 1 for f in frames)  # 只剩分支 2 一个持有者

    result = engine.close_branch(2)
    assert engine.snapshot()["cache"]["used_pages"] == 0


def test_reclaimed_pages_enable_further_appends(engine):
    # max_pages=4：提示词 5 token 占 2 帧（末页未满）
    tight = InferenceEngine(config=engine.cfg, page_size=4, max_pages=4)
    tight.create_branches(PROMPT, count=1)          # 2 帧，剩 2
    tight.create_branches([7, 7, 7, 7], count=1)    # 1 帧，剩 1
    # 分支 1 末页共享情况不存在（各自独立提示词），末帧 fill=1 独占：
    # 追加 8 个 token 需要 ceil((8-3)/4)+0 = 2 个新帧，只剩 1 -> 拒绝
    with pytest.raises(CacheFullError):
        tight.append_tokens(1, [1, 2, 3, 4, 5, 6, 7, 8])
    result = tight.close_branch(2)                  # 回收 1 帧
    assert result["reclaimed_pages"] == 1
    # 释放后追加 4 个：末帧补 3 槽 + 新帧 1 槽，共需 1 新帧，可行
    view = tight.append_tokens(1, [1, 2, 3, 4])
    assert tight.verify_branch(1)["consistent"]
    assert view["length"] == 9


def test_close_missing_branch_and_bad_inputs(engine):
    engine.create_branches(PROMPT, count=1)
    with pytest.raises(BranchNotFound):
        engine.close_branch(99)
    with pytest.raises(BranchNotFound):
        engine.append_tokens(99, [1])
    with pytest.raises(EngineError):
        engine.create_branches([], count=1)
    with pytest.raises(EngineError):
        engine.create_branches(PROMPT, count=0)
    with pytest.raises(EngineError):
        engine.append_tokens(1, [engine.cfg.vocab_size])
    with pytest.raises(EngineError):
        engine.create_branches([1, "x"])


def test_reset_returns_all_frames(engine):
    engine.create_branches(PROMPT, count=3)
    result = engine.reset()
    assert result["closed_branches"] == 3
    assert engine.snapshot()["cache"]["used_pages"] == 0
    # id 从 1 重新开始
    created = engine.create_branches([1], count=1)
    assert created[0]["branch_id"] == 1


def test_actual_page_count_matches_dedup_semantics(engine):
    # 提示词长度 5 -> ceil(5/4)=2 物理帧；4 个分支共享，实际占用仍为 2
    engine.create_branches(PROMPT, count=4)
    s = engine.snapshot()
    assert s["cache"]["used_pages"] == 2
    total_logical = sum(b["logical_pages"] for b in s["branches"])
    assert total_logical == 8  # 逻辑页总和是 8，但物理上只存 2 份
