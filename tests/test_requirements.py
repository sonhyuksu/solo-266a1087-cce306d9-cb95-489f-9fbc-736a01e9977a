"""面向需求的端到端语义：共享一份末页、实际页数、COW、回收复用。"""

from app.engine import InferenceEngine
from app.paged_cache import CacheFullError


def test_requirement_shared_prefix_and_single_partial_last_page(model_cfg):
    # 提示词 6 个 token、页大小 4 -> 2 帧，末页仅填 2 格
    eng = InferenceEngine(config=model_cfg, page_size=4, max_pages=10)
    eng.create_branches([10, 11, 12, 13, 14, 15], count=4)
    s = eng.snapshot()

    # 实际占用的缓存总页数（物理、去重）只有 2，未填满末页也仅一份
    assert s["cache"]["used_pages"] == 2
    partial = [f for f in s["cache"]["frames"] if f["in_use"] and f["fill"] < 4]
    assert len(partial) == 1 and partial[0]["refs"] == 4

    # 各支逻辑页表都指向相同的物理帧
    tables = {tuple(b["page_table"]) for b in s["branches"]}
    assert len(tables) == 1


def test_requirement_cow_divergence_then_reclaim_and_reuse(model_cfg):
    eng = InferenceEngine(config=model_cfg, page_size=4, max_pages=5)
    eng.create_branches([1, 2, 3, 4, 5], count=2)  # 2 帧，末帧 fill=1 共享
    assert eng.snapshot()["cache"]["used_pages"] == 2

    # 两支分别追加，触发末页 COW
    eng.append_tokens(1, [30])
    eng.append_tokens(2, [31])
    s = eng.snapshot()
    t1, t2 = s["branches"]
    assert t1["page_table"][0] == t2["page_table"][0]      # 满的首页继续共享
    assert t1["page_table"][-1] != t2["page_table"][-1]    # 末页各有私有副本
    assert eng.verify_branch(1)["consistent"]
    assert eng.verify_branch(2)["consistent"]

    # 缓存接近占满时，整次追加放不下 -> 409 语义，进度不变
    used = s["cache"]["used_pages"]
    try:
        eng.append_tokens(1, [1] * 20)
        assert False, "应当抛出 CacheFullError"
    except CacheFullError:
        pass
    assert eng.snapshot()["cache"]["used_pages"] == used

    # 关闭分支 2：共享帧不回收，独占帧回收并可被分支 1 复用
    result = eng.close_branch(2)
    assert result["reclaimed_pages"] >= 1
    before = eng.snapshot()["cache"]["used_pages"]
    eng.append_tokens(1, [5, 6, 7, 8])
    after = eng.snapshot()
    assert after["cache"]["used_pages"] >= before
    assert eng.verify_branch(1)["consistent"]


def test_requirement_incremental_matches_from_scratch_long_branch(model_cfg):
    eng = InferenceEngine(config=model_cfg, page_size=3, max_pages=40)
    eng.create_branches([2, 4, 6], count=1)
    chunks = [[8, 9], [10], [11, 12, 13, 14], [15, 16], [17, 18, 19]]
    for chunk in chunks:
        eng.append_tokens(1, chunk)
    verdict = eng.verify_branch(1, atol=1e-5)
    assert verdict["consistent"], verdict
    assert verdict["length"] == 3 + sum(len(c) for c in chunks)
