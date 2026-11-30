"""多分支推理引擎。

引擎把固定权重模型与分页 KV 缓存结合起来：

* 同一提示词一次 prefill，产生的物理帧在所有新分支间共享；
* 分支追加 token 时复用已有缓存做增量解码；
* 整次追加先做容量预检，物理页放不下则整次拒绝（CacheFullError），分支进度不变；
* 关闭分支仅回收引用计数归零的物理帧，可立即被其他分支的追加使用。

所有公开方法内部持有同一把锁，适配 Flask 多线程部署。
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

import numpy as np

from .model import TinyCausalLM, TinyConfig
from .paged_cache import CacheFullError, PagedKVCache


class EngineError(ValueError):
    """请求参数类错误（对应 HTTP 400）。"""


class BranchNotFound(KeyError):
    """分支不存在（对应 HTTP 404）。"""


@dataclass
class Branch:
    branch_id: int
    prompt: list[int]
    tokens: list[int]
    page_table: list[int]
    length: int
    last_logits: np.ndarray  # 预测“下一 token”用的 logits
    created_from: int | None = None
    append_count: int = 0
    last_refused: str | None = None
    history: list[dict] = field(default_factory=list)


class InferenceEngine:
    def __init__(self, config: TinyConfig | None = None,
                 page_size: int = 4, max_pages: int = 16):
        self.cfg = config or TinyConfig()
        self.model = TinyCausalLM(self.cfg)
        self.cache = PagedKVCache(
            n_layers=self.cfg.n_layers,
            n_heads=self.cfg.n_heads,
            head_dim=self.cfg.head_dim,
            page_size=page_size,
            max_pages=max_pages,
        )
        self._lock = threading.RLock()
        self._branches: dict[int, Branch] = {}
        self._next_id = 1

    # ------------------------------------------------------------------ #
    # 工具
    # ------------------------------------------------------------------ #
    def _validate_ids(self, ids, name: str) -> list[int]:
        if not isinstance(ids, (list, tuple)):
            raise EngineError(f"{name} 必须是 token ID 列表")
        out: list[int] = []
        for tid in ids:
            if isinstance(tid, bool) or not isinstance(tid, int):
                raise EngineError(f"{name} 中的 token ID 必须是整数，收到 {tid!r}")
            if not (0 <= tid < self.cfg.vocab_size):
                raise EngineError(
                    f"{name} 中的 token ID {tid} 超出词表范围 [0, {self.cfg.vocab_size - 1}]")
            out.append(tid)
        return out

    @staticmethod
    def _top5(logits: np.ndarray) -> list[dict]:
        order = np.argsort(logits)[::-1][:5]
        return [{"token_id": int(i), "logit": float(logits[i])} for i in order]

    def _branch_view(self, b: Branch) -> dict:
        return {
            "branch_id": b.branch_id,
            "prompt": list(b.prompt),
            "tokens": list(b.tokens),
            "length": b.length,
            "logical_pages": len(b.page_table),
            "page_table": list(b.page_table),
            "append_count": b.append_count,
            "last_refused": b.last_refused,
            "prediction": {
                "next_token_id": int(np.argmax(b.last_logits)),
                "top5": self._top5(b.last_logits),
            },
            "history": list(b.history),
        }

    # ------------------------------------------------------------------ #
    # 创建分支：同一提示词只 prefill 一次，物理帧跨分支共享
    # ------------------------------------------------------------------ #
    def create_branches(self, prompt_ids, count: int = 1) -> list[dict]:
        ids = self._validate_ids(prompt_ids, "prompt")
        if not ids:
            raise EngineError("提示词不能为空")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise EngineError("分支数量必须是正整数")
        if len(ids) >= self.cfg.max_pos:
            raise EngineError(f"提示词长度达到 max_pos={self.cfg.max_pos}，无法续写")

        with self._lock:
            need = math.ceil(len(ids) / self.cache.page_size)
            if need > self.cache.free_pages:
                raise CacheFullError(need, self.cache.free_pages)

            logits, kv = self.model.prefill(ids)
            base_table = self.cache.allocate_prefill(kv)

            created: list[dict] = []
            for i in range(count):
                bid = self._next_id
                self._next_id += 1
                table = base_table if i == 0 else self.cache.fork(base_table)
                b = Branch(
                    branch_id=bid,
                    prompt=list(ids),
                    tokens=list(ids),
                    page_table=table,
                    length=len(ids),
                    last_logits=logits[-1].copy(),
                )
                self._branches[bid] = b
                created.append(self._branch_view(b))
            return created

    # ------------------------------------------------------------------ #
    # 追加续写：复用缓存做增量解码，整次容量预检，失败则进度不变
    # ------------------------------------------------------------------ #
    def append_tokens(self, branch_id: int, new_ids) -> dict:
        ids = self._validate_ids(new_ids, "tokens")
        with self._lock:
            b = self._branches.get(branch_id)
            if b is None:
                raise BranchNotFound(f"分支 {branch_id} 不存在")
            if not ids:
                b.last_refused = None
                return self._branch_view(b)
            if b.length + len(ids) > self.cfg.max_pos:
                raise EngineError(
                    f"追加后长度 {b.length + len(ids)} 超过 max_pos={self.cfg.max_pos}")

            # 容量预检：不够则整次拒绝，不改动任何状态
            if not self.cache.can_append(b.page_table, len(ids)):
                need, _ = self.cache._append_requirements(b.page_table, len(ids))
                b.last_refused = (
                    f"页数不足：本次追加需要 {need} 个空闲页，"
                    f"当前仅剩 {self.cache.free_pages} 个")
                raise CacheFullError(need, self.cache.free_pages)

            # 逐 token 增量解码，先收集结果，全部成功后再写入分页缓存
            staged: list[tuple[int, np.ndarray, list]] = []
            past_kv = self.cache.gather(b.page_table)
            for tid in ids:
                position = b.length + len(staged)
                logits, new_kv = self.model.decode_step(tid, position, past_kv)
                # 把本 token 的 KV 拼到工作副本上，供后续 token 注意力使用
                past_kv = [
                    (np.concatenate([k, nk[None]], axis=0),
                     np.concatenate([v, nv[None]], axis=0))
                    for (k, v), (nk, nv) in zip(past_kv, new_kv)
                ]
                staged.append((tid, logits, new_kv))

            kv_arrays = [
                (np.stack([s[2][layer][0] for s in staged], axis=0),
                 np.stack([s[2][layer][1] for s in staged], axis=0))
                for layer in range(self.cfg.n_layers)
            ]
            self.cache.append(b.page_table, kv_arrays)

            b.tokens.extend(ids)
            b.length += len(ids)
            b.append_count += 1
            b.last_logits = staged[-1][1].copy()
            b.last_refused = None
            b.history.append({
                "seq": b.append_count,
                "appended": list(ids),
                "next_token_id": int(np.argmax(b.last_logits)),
            })
            return self._branch_view(b)

    # ------------------------------------------------------------------ #
    # 关闭/重置：只回收无人再用的页
    # ------------------------------------------------------------------ #
    def close_branch(self, branch_id: int) -> dict:
        with self._lock:
            b = self._branches.pop(branch_id, None)
            if b is None:
                raise BranchNotFound(f"分支 {branch_id} 不存在")
            before = self.cache.used_pages
            self.cache.release(b.page_table)
            return {
                "closed_branch": branch_id,
                "reclaimed_pages": before - self.cache.used_pages,
                "used_pages": self.cache.used_pages,
            }

    def reset(self) -> dict:
        with self._lock:
            n = len(self._branches)
            for b in self._branches.values():
                self.cache.release(b.page_table)
            self._branches.clear()
            self._next_id = 1
            return {"closed_branches": n, "used_pages": self.cache.used_pages}

    # ------------------------------------------------------------------ #
    # 等价性校验：增量结果必须与从头推理一致
    # ------------------------------------------------------------------ #
    def verify_branch(self, branch_id: int, atol: float = 1e-5) -> dict:
        with self._lock:
            b = self._branches.get(branch_id)
            if b is None:
                raise BranchNotFound(f"分支 {branch_id} 不存在")
            full = self.model.forward_full(b.tokens)
            ref = full[-1]
            max_diff = float(np.max(np.abs(ref - b.last_logits)))
            return {
                "branch_id": branch_id,
                "length": b.length,
                "max_abs_diff": max_diff,
                "atol": atol,
                "consistent": bool(max_diff <= atol),
                "full_next_token_id": int(np.argmax(ref)),
                "incremental_next_token_id": int(np.argmax(b.last_logits)),
            }

    # ------------------------------------------------------------------ #
    # 总览快照
    # ------------------------------------------------------------------ #
    def snapshot(self) -> dict:
        with self._lock:
            return {
                "config": {
                    "vocab_size": self.cfg.vocab_size,
                    "dim": self.cfg.dim,
                    "n_layers": self.cfg.n_layers,
                    "n_heads": self.cfg.n_heads,
                    "head_dim": self.cfg.head_dim,
                    "max_pos": self.cfg.max_pos,
                    "seed": self.cfg.seed,
                    "page_size": self.cache.page_size,
                    "max_pages": self.cache.max_pages,
                },
                "cache": {
                    "max_pages": self.cache.max_pages,
                    "used_pages": self.cache.used_pages,
                    "free_pages": self.cache.free_pages,
                    "page_size": self.cache.page_size,
                    "frames": self.cache.frame_snapshot(),
                },
                "branches": [self._branch_view(b)
                             for b in sorted(self._branches.values(),
                                             key=lambda x: x.branch_id)],
            }
