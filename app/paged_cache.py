"""定长页分页 KV 缓存。

物理内存被切成固定数量、固定槽位数的 *帧（frame，即物理页）*，由帧池统一管理：

* 每个分支持有一张 *页表*：逻辑页 -> 物理帧 id 的映射；
* 多个分支的页表可指向同一物理帧，帧上带引用计数，实现初始前缀共享；
* 未填满的末页也只有一份物理副本；
* 向共享的未满末页追加时触发 *写时复制（COW）*：先复制出私有帧再写入，
  其他分支看到的旧帧保持不变；
* 整页（已填满）被共享时无需复制——追加只会写入新分配的帧。

缓存本身不做加锁，由上层引擎串行化访问。
"""

from __future__ import annotations

import math

import numpy as np


class CacheFullError(RuntimeError):
    """剩余物理帧不足以容纳本次操作。"""

    def __init__(self, required: int, available: int):
        super().__init__(
            f"缓存页数不足：本次需要 {required} 个空闲页，当前仅剩 {available} 个")
        self.required = required
        self.available = available


class LayerKVReader:
    """按页表逐帧零拷贝读取某一层历史 K/V 的可迭代对象。

    每次迭代产出 ``(k_view, v_view)``，形状分别为
    ``(f, n_heads, head_dim)``，``f`` 为该物理帧当前的有效填充槽位数
    （末帧可能小于 ``page_size``）。视图是帧池数组的切片视图而非副本，
    因此无论分支历史有多少页，读历史都不会产生随页数增长的临时 KV 数组。
    """

    __slots__ = ("cache", "page_table", "layer")

    def __init__(self, cache: "PagedKVCache", page_table, layer: int):
        self.cache = cache
        self.page_table = page_table
        self.layer = layer

    @property
    def n_valid(self) -> int:
        """页表覆盖的有效历史槽位总数（只计各帧实际填充量）。"""
        return int(sum(self.cache.fill[fid] for fid in self.page_table))

    def __iter__(self):
        layer = self.layer
        store_k = self.cache.k_store
        store_v = self.cache.v_store
        fill = self.cache.fill
        for fid in self.page_table:
            f = int(fill[fid])  # 未满共享末页只暴露实际填充的槽位
            yield store_k[fid, layer, :f], store_v[fid, layer, :f]

    def materialize(self):
        """复制并拼出完整 (K, V)，仅供测试/校验使用（空间随历史增长）。"""
        ks, vs = [], []
        for k, v in self:
            ks.append(k)
            vs.append(v)
        return np.concatenate(ks, axis=0), np.concatenate(vs, axis=0)


class PagedKVCache:
    def __init__(self, n_layers: int, n_heads: int, head_dim: int,
                 page_size: int, max_pages: int):
        if page_size <= 0 or max_pages <= 0:
            raise ValueError("page_size 和 max_pages 必须为正整数")
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.max_pages = max_pages

        # 物理帧内按层独立存储，层维度不可省略，否则各层 KV 会互相覆盖
        shape = (max_pages, n_layers, page_size, n_heads, head_dim)
        self.k_store = np.zeros(shape, dtype=np.float32)
        self.v_store = np.zeros(shape, dtype=np.float32)
        # 每帧当前已写入的槽位数（仅对页表末帧可能 < page_size）
        self.fill = np.zeros(max_pages, dtype=np.int64)
        # 物理帧引用计数：被多少张页表引用
        self.refs = np.zeros(max_pages, dtype=np.int64)
        self._free = list(range(max_pages))
        self._free.reverse()  # pop() 时从 id=0 开始分配，便于观察

    # ------------------------------------------------------------------ #
    # 帧池基础操作
    # ------------------------------------------------------------------ #
    @property
    def used_pages(self) -> int:
        return self.max_pages - len(self._free)

    @property
    def free_pages(self) -> int:
        return len(self._free)

    def _alloc_frame(self) -> int:
        if not self._free:
            raise CacheFullError(1, 0)
        fid = self._free.pop()
        self.fill[fid] = 0
        self.refs[fid] = 1
        return fid

    def _release_frame(self, fid: int) -> None:
        self.refs[fid] -= 1
        if self.refs[fid] < 0:
            raise AssertionError(f"帧 {fid} 引用计数变为负数")
        if self.refs[fid] == 0:
            self.fill[fid] = 0
            self._free.append(fid)

    # ------------------------------------------------------------------ #
    # 页表操作
    # ------------------------------------------------------------------ #
    def fork(self, page_table):
        """复制页表（共享全部物理帧），新页表的帧引用计数加一。"""
        for fid in page_table:
            self.refs[fid] += 1
        return list(page_table)

    def release(self, page_table) -> None:
        """放弃一张页表：只回收引用计数归零（无人再用）的帧。"""
        for fid in page_table:
            self._release_frame(fid)

    def allocate_prefill(self, kv_per_layer):
        """为 prefill 产生的 KV 分配帧并拷贝数据。

        kv_per_layer: 每层 (K, V)，形状均为 (T, H, Dh)。
        返回新页表。所有分支的同一段提示词由引擎保证只调用一次、再 fork 共享。
        """
        t = kv_per_layer[0][0].shape[0]
        if t <= 0:
            raise ValueError("prefill KV 为空")
        n_frames = math.ceil(t / self.page_size)
        if n_frames > self.free_pages:
            raise CacheFullError(n_frames, self.free_pages)

        table: list[int] = []
        written = 0
        while written < t:
            fid = self._alloc_frame()
            table.append(fid)
            take = min(self.page_size, t - written)
            sl = slice(written, written + take)
            for layer, (lk, lv) in enumerate(kv_per_layer):
                self.k_store[fid, layer, :take, :, :] = lk[sl]
                self.v_store[fid, layer, :take, :, :] = lv[sl]
            self.fill[fid] = take
            written += take
        return table

    def _append_requirements(self, page_table, n_tokens):
        """计算追加 n 个 token 需要的额外空闲帧数，以及是否触发 COW。"""
        if n_tokens == 0:
            return 0, False
        if not page_table:
            return math.ceil(n_tokens / self.page_size), False

        last = page_table[-1]
        last_fill = int(self.fill[last])
        shared = self.refs[last] > 1
        cow = shared and last_fill < self.page_size
        need = 1 if cow else 0

        if cow:
            # COW 后得到 fill=last_fill 的私有末帧
            room = self.page_size - last_fill
        else:
            room = self.page_size - last_fill
        overflow = max(0, n_tokens - room)
        need += math.ceil(overflow / self.page_size)
        return need, cow

    def can_append(self, page_table, n_tokens: int) -> bool:
        need, _ = self._append_requirements(page_table, n_tokens)
        return need <= self.free_pages

    def append(self, page_table, new_kv_per_layer):
        """向分支页表追加 n 个新 token 的 KV（原地修改页表）。

        空间不足时抛 CacheFullError，且不改动任何现有状态（容量先于写入检查）。
        """
        n = new_kv_per_layer[0][0].shape[0]
        if n == 0:
            return page_table
        need, cow = self._append_requirements(page_table, n)
        if need > self.free_pages:
            raise CacheFullError(need, self.free_pages)

        if cow:
            old = page_table[-1]
            new = self._alloc_frame()
            old_fill = int(self.fill[old])
            self.k_store[new, :, :old_fill] = self.k_store[old, :, :old_fill]
            self.v_store[new, :, :old_fill] = self.v_store[old, :, :old_fill]
            self.fill[new] = old_fill
            page_table[-1] = new
            self._release_frame(old)  # 旧帧若无其他引用则回收
        elif not page_table:
            # 防御性分支：空页表追加时先分配首帧（正常路径由 prefill 保证非空）
            page_table.append(self._alloc_frame())

        written = 0
        while written < n:
            last = page_table[-1]
            if self.fill[last] == self.page_size:
                last = self._alloc_frame()
                page_table.append(last)
            room = self.page_size - int(self.fill[last])
            take = min(room, n - written)
            base = int(self.fill[last])
            sl_in = slice(written, written + take)
            for layer, (nk, nv) in enumerate(new_kv_per_layer):
                self.k_store[last, layer, base:base + take] = nk[sl_in]
                self.v_store[last, layer, base:base + take] = nv[sl_in]
            self.fill[last] = base + take
            written += take
        return page_table

    def layer_reader(self, page_table, layer: int) -> "LayerKVReader":
        """返回该页表在指定层上的 *零拷贝* KV 读取器。

        读取器逐物理帧产出 ``(k_view, v_view)`` 视图，视图直接指向帧池内存，
        不拼接、不复制历史 KV；每帧只按 ``fill`` 暴露有效槽位，因此未填满的
        共享末页也严格按实际填充量读取。临时空间只与单个物理页大小有关，
        与分支历史页数无关。
        """
        return LayerKVReader(self, page_table, layer)

    def gather(self, page_table):
        """按页表逻辑顺序拼出每层完整的 (K, V)。

        历史实现，仅保留给测试与校验使用：它会复制整段历史 KV，空间随历史
        页数线性增长，**追加续写的生产路径不得调用**，生产路径使用
        :meth:`layer_reader` 做流式分页注意力。
        """
        k_parts = [[] for _ in range(self.n_layers)]
        v_parts = [[] for _ in range(self.n_layers)]
        for fid in page_table:
            f = int(self.fill[fid])
            for layer in range(self.n_layers):
                k_parts[layer].append(self.k_store[fid, layer, :f])
                v_parts[layer].append(self.v_store[fid, layer, :f])
        return [
            (np.concatenate(k_parts[layer], axis=0),
             np.concatenate(v_parts[layer], axis=0))
            for layer in range(self.n_layers)
        ]

    # ------------------------------------------------------------------ #
    # 观测
    # ------------------------------------------------------------------ #
    def frame_snapshot(self):
        """返回全部物理帧的占用情况（供页面展示实际缓存页数）。"""
        return [
            {
                "frame": fid,
                "fill": int(self.fill[fid]),
                "refs": int(self.refs[fid]),
                "in_use": bool(self.refs[fid] > 0),
            }
            for fid in range(self.max_pages)
        ]
