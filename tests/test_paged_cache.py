"""分页 KV 缓存：共享、写时复制、容量原子性、回收。"""

import math

import numpy as np
import pytest

from app.paged_cache import CacheFullError, PagedKVCache


def make_cache(max_pages=20, page_size=4, n_layers=2, n_heads=2, head_dim=12):
    return PagedKVCache(n_layers, n_heads, head_dim, page_size, max_pages)


def make_kv(t, cache, fill_value=1.0):
    shape = (t, cache.n_heads, cache.head_dim)
    return [(np.full(shape, fill_value, np.float32),
             np.full(shape, fill_value, np.float32))
            for _ in range(cache.n_layers)]


def test_prefill_partial_last_page_uses_single_copy():
    cache = make_cache()
    table = cache.allocate_prefill(make_kv(5, cache))
    # 5 个槽位 -> 2 个物理页，末页只填 1 格，且只有一份副本
    assert table == [0, 1]
    assert cache.used_pages == 2
    assert cache.fill[0] == 4 and cache.fill[1] == 1
    assert cache.refs.tolist() == [1, 1] + [0] * 18


def test_forked_branches_share_all_physical_frames():
    cache = make_cache()
    base = cache.allocate_prefill(make_kv(5, cache))
    t2 = cache.fork(base)
    t3 = cache.fork(base)
    assert t2 == base and t3 == base
    assert cache.used_pages == 2  # 没有产生任何新帧
    assert all(cache.refs[f] == 3 for f in base)


def test_gather_reconstructs_full_sequence_in_order():
    cache = make_cache()
    kv = make_kv(9, cache)
    for layer in range(cache.n_layers):
        # 用可区分位置的数据
        kv[layer] = (np.arange(9)[:, None, None].astype(np.float32)
                     + np.zeros((1, cache.n_heads, cache.head_dim), np.float32),
                     np.arange(9)[:, None, None].astype(np.float32)
                     + np.zeros((1, cache.n_heads, cache.head_dim), np.float32))
    table = cache.allocate_prefill(kv)
    gathered = cache.gather(table)
    for k, v in gathered:
        assert k.shape[0] == 9
        np.testing.assert_array_equal(k[:, 0, 0], np.arange(9))
        np.testing.assert_array_equal(v[:, 0, 0], np.arange(9))


def test_cow_on_shared_partial_frame_keeps_other_branch_intact():
    cache = make_cache()
    base = cache.allocate_prefill(make_kv(5, cache, fill_value=1.0))
    t_a = cache.fork(base)
    t_b = cache.fork(base)

    extra = make_kv(2, cache, fill_value=7.0)
    cache.append(t_a, extra)

    # B 的页表完全不变，旧帧仍在；持有者为 base 与 B（共 2 个）
    assert t_b == [0, 1]
    assert cache.refs[1] == 2  # A 已切到新帧，旧末帧不再被 A 引用
    # A 的末帧是新私有帧（id=2），包含复制的 1 格 + 新写入 2 格
    assert t_a[0] == 0 and t_a[0] == t_b[0]
    assert t_a[1] != t_b[1]
    new_fid = t_a[1]
    assert cache.fill[new_fid] == 3
    assert cache.refs[new_fid] == 1

    # A 拼出 7 个槽位，前 5 个是旧数据，后 2 个是新数据
    k_a = cache.gather(t_a)[0][0]
    assert k_a.shape[0] == 7
    np.testing.assert_array_equal(k_a[:5, 0, 0], np.ones(5))
    np.testing.assert_array_equal(k_a[5:, 0, 0], np.full(2, 7.0))
    # B 仍是 5 个槽位的原始数据
    k_b = cache.gather(t_b)[0][0]
    assert k_b.shape[0] == 5
    np.testing.assert_array_equal(k_b[:, 0, 0], np.ones(5))


def test_full_shared_frame_is_not_copied_on_append():
    cache = make_cache()
    base = cache.allocate_prefill(make_kv(4, cache))  # 恰好填满 1 页
    t_a = cache.fork(base)
    cache.append(t_a, make_kv(4, cache))
    # 旧的满帧保持共享（refs=2），只新分配 1 个帧
    assert cache.refs[0] == 2
    assert t_a == [0, 1]
    assert cache.used_pages == 2


def test_append_requirement_accounts_for_cow_and_multiple_pages():
    cache = make_cache(max_pages=10)
    base = cache.allocate_prefill(make_kv(5, cache))
    t = cache.fork(base)  # 末页共享且未满 -> 追加必触发 COW
    # COW 1 帧；末页剩 3 槽，追加 6 个 -> 还需 ceil(3/4)=1 帧，共 2
    need, cow = cache._append_requirements(t, 6)
    assert cow is True and need == 2
    # 追加 3 个刚好装进复制后的末页，只需 COW 的 1 帧
    need, cow = cache._append_requirements(t, 3)
    assert cow is True and need == 1


def test_cache_full_is_atomic_and_branch_progress_unchanged():
    cache = make_cache(max_pages=4)
    base = cache.allocate_prefill(make_kv(5, cache))  # 占用 2 帧
    t = cache.fork(base)
    assert cache.used_pages == 2

    snapshot_before = list(t)
    fill_before = cache.fill.copy()
    with pytest.raises(CacheFullError) as ei:
        cache.append(t, make_kv(20, cache))  # 需要远超剩余 2 帧
    assert ei.value.required > ei.value.available
    # 失败后状态原样保留
    assert t == snapshot_before
    assert cache.used_pages == 2
    np.testing.assert_array_equal(cache.fill, fill_before)
    assert cache.gather(t)[0][0].shape[0] == 5

    # 小到放不下整次的追加也必须拒绝（不能写一半）
    with pytest.raises(CacheFullError):
        cache.append(t, make_kv(13, cache))
    assert t == snapshot_before


def test_reclaim_only_drops_frames_with_no_remaining_user():
    cache = make_cache()
    base = cache.allocate_prefill(make_kv(5, cache))
    t_a = cache.fork(base)
    t_b = cache.fork(base)

    cache.release(t_a)
    # B 仍持有全部帧，一帧都不能回收；持有者剩 base 与 B（共 2 个）
    assert cache.used_pages == 2
    assert all(cache.refs[f] == 2 for f in base)

    cache.release(t_b)
    assert cache.used_pages == 2  # base 页表仍持有，帧不能回收
    cache.release(base)
    assert cache.used_pages == 0
    assert cache.free_pages == cache.max_pages


def test_freed_pages_are_reused_for_later_append():
    cache = make_cache(max_pages=3)
    t1 = cache.allocate_prefill(make_kv(4, cache))
    t2 = cache.allocate_prefill(make_kv(4, cache))
    assert cache.used_pages == 2
    cache.release(t1)
    assert cache.free_pages == 2
    # 再追加需要 2 帧（1 帧填满 + 1 新帧），回收帧可直接复用
    cache.append(t2, make_kv(4, cache))
    assert cache.gather(t2)[0][0].shape[0] == 8


def test_prefill_rejected_when_pool_too_small():
    cache = make_cache(max_pages=2, page_size=4)
    with pytest.raises(CacheFullError):
        cache.allocate_prefill(make_kv(9, cache))
    assert cache.used_pages == 0
