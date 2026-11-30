"""固定权重的微型因果注意力语言模型（纯 NumPy 实现）。

结构：token/位置嵌入 -> N 层 Pre-LN Transformer（因果多头注意力 + MLP）
-> 最终 LayerNorm -> 线性输出头。权重在构造时由固定随机种子生成，之后永不更新。

模型同时提供两条推理路径：
* ``prefill`` / ``decode_step``：增量推理，KV 由外部分页缓存提供；
* ``forward_full``：给定完整序列从头推理，仅用于校验两者结果一致。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TinyConfig:
    vocab_size: int = 64
    dim: int = 32
    n_layers: int = 2
    n_heads: int = 2
    mlp_hidden: int = 64
    max_pos: int = 128
    seed: int = 1234

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads


def _layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray,
                eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


def _softmax(x: np.ndarray, axis: int) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(x)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _gelu(x: np.ndarray) -> np.ndarray:
    # tanh 近似 GELU，避免依赖 scipy.special.erf
    return 0.5 * x * (1.0 + np.tanh(
        math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


class TinyCausalLM:
    """固定权重的微型因果 LM，所有计算均为 float32 NumPy 运算。"""

    def __init__(self, config: TinyConfig | None = None):
        self.cfg = config or TinyConfig()
        c = self.cfg
        rng = np.random.default_rng(c.seed)

        def glorot(shape: tuple[int, ...]) -> np.ndarray:
            fan_in, fan_out = shape[-2], shape[-1]
            scale = math.sqrt(2.0 / (fan_in + fan_out))
            return (rng.standard_normal(shape) * scale).astype(np.float32)

        self.w: dict[str, np.ndarray] = {}
        self.w["tok_emb"] = (rng.standard_normal((c.vocab_size, c.dim))
                             * math.sqrt(1.0 / c.dim)).astype(np.float32)
        self.w["pos_emb"] = (rng.standard_normal((c.max_pos, c.dim))
                             * 0.05).astype(np.float32)

        for layer in range(c.n_layers):
            p = f"l{layer}_"
            self.w[p + "Wq"] = glorot((c.dim, c.dim))
            self.w[p + "Wk"] = glorot((c.dim, c.dim))
            self.w[p + "Wv"] = glorot((c.dim, c.dim))
            self.w[p + "Wo"] = glorot((c.dim, c.dim))
            self.w[p + "W1"] = glorot((c.dim, c.mlp_hidden))
            self.w[p + "b1"] = np.zeros(c.mlp_hidden, dtype=np.float32)
            self.w[p + "W2"] = glorot((c.mlp_hidden, c.dim))
            self.w[p + "b2"] = np.zeros(c.dim, dtype=np.float32)
            self.w[p + "ln1_g"] = np.ones(c.dim, dtype=np.float32)
            self.w[p + "ln1_b"] = np.zeros(c.dim, dtype=np.float32)
            self.w[p + "ln2_g"] = np.ones(c.dim, dtype=np.float32)
            self.w[p + "ln2_b"] = np.zeros(c.dim, dtype=np.float32)

        self.w["lnf_g"] = np.ones(c.dim, dtype=np.float32)
        self.w["lnf_b"] = np.zeros(c.dim, dtype=np.float32)
        self.w["Wout"] = glorot((c.dim, c.vocab_size))
        self.w["bout"] = np.zeros(c.vocab_size, dtype=np.float32)

    # ------------------------------------------------------------------ #
    # 基础组件
    # ------------------------------------------------------------------ #
    def _embed(self, ids: np.ndarray, positions: np.ndarray) -> np.ndarray:
        return (self.w["tok_emb"][ids] + self.w["pos_emb"][positions]).astype(np.float32)

    def _split_heads(self, x: np.ndarray) -> np.ndarray:
        t = x.shape[0]
        return x.reshape(t, self.cfg.n_heads, self.cfg.head_dim)

    def _attention(self, q: np.ndarray, k: np.ndarray, v: np.ndarray,
                   q_positions: np.ndarray, kv_positions: np.ndarray) -> np.ndarray:
        """因果多头注意力。

        q: (Q, H, Dh)，k/v: (K, H, Dh)，位置参数分别给出 query/key 的序列位置。
        返回 (Q, H, Dh)。
        """
        dh = self.cfg.head_dim
        scores = np.einsum("qhd,khd->hqk", q, k) / math.sqrt(dh)  # (H,Q,K)
        # 因果掩码：只允许 key 位置 <= query 位置
        allowed = kv_positions[None, None, :] <= q_positions[None, :, None]
        scores = np.where(allowed, scores, np.finfo(scores.dtype).min)
        weights = _softmax(scores, axis=-1)
        out = np.einsum("hqk,khd->qhd", weights, v)
        return out.astype(np.float32)

    def _transformer_block(self, x: np.ndarray, q_positions: np.ndarray,
                           kv_positions: np.ndarray, layer: int,
                           past_k: np.ndarray | None,
                           past_v: np.ndarray | None):
        """运行一层 Transformer，返回 (输出, 本层新 K, 本层新 V)。"""
        c = self.cfg
        p = f"l{layer}_"
        h = _layer_norm(x, self.w[p + "ln1_g"], self.w[p + "ln1_b"])
        q = self._split_heads(h @ self.w[p + "Wq"])
        k = self._split_heads(h @ self.w[p + "Wk"])
        v = self._split_heads(h @ self.w[p + "Wv"])

        if past_k is not None:
            k_all = np.concatenate([past_k, k], axis=0)
            v_all = np.concatenate([past_v, v], axis=0)
        else:
            k_all, v_all = k, v

        attn = self._attention(q, k_all, v_all, q_positions, kv_positions)
        attn = attn.reshape(attn.shape[0], c.dim) @ self.w[p + "Wo"]
        x = x + attn

        h2 = _layer_norm(x, self.w[p + "ln2_g"], self.w[p + "ln2_b"])
        mlp = _gelu(h2 @ self.w[p + "W1"] + self.w[p + "b1"])
        mlp = mlp @ self.w[p + "W2"] + self.w[p + "b2"]
        x = x + mlp
        return x, k, v

    def _head(self, x: np.ndarray) -> np.ndarray:
        x = _layer_norm(x, self.w["lnf_g"], self.w["lnf_b"])
        return x @ self.w["Wout"] + self.w["bout"]

    # ------------------------------------------------------------------ #
    # 推理路径
    # ------------------------------------------------------------------ #
    def prefill(self, token_ids):
        """对整段提示词做首次推理。

        返回 ``(logits, kv)``，logits 形状 (T, V)；
        kv 为每层 ``(K, V)`` 的列表，K/V 形状 (T, H, Dh)，交给分页缓存保管。
        """
        ids = np.asarray(token_ids, dtype=np.int64)
        t = ids.shape[0]
        if t == 0:
            raise ValueError("prefill 收到空序列")
        if t > self.cfg.max_pos:
            raise ValueError("序列超过 max_pos")
        positions = np.arange(t, dtype=np.int64)
        x = self._embed(ids, positions)
        kv: list[tuple[np.ndarray, np.ndarray]] = []
        for layer in range(self.cfg.n_layers):
            x, k, v = self._transformer_block(
                x, positions, positions, layer, None, None)
            kv.append((k, v))
        return self._head(x), kv

    def decode_step(self, token_id: int, position: int, past_kv):
        """基于缓存推理单个新 token。

        ``past_kv`` 为每层 ``(K, V)``，形状 (T, H, Dh)，包含该位置之前的全部 KV。
        返回 ``(logits (V,), new_kv)``，new_kv 为每层 (k, v)，形状 (H, Dh)。
        """
        if not (0 <= int(token_id) < self.cfg.vocab_size):
            raise ValueError(f"token id 越界: {token_id}")
        if position >= self.cfg.max_pos:
            raise ValueError("序列超过 max_pos")
        ids = np.array([token_id], dtype=np.int64)
        q_pos = np.array([position], dtype=np.int64)
        x = self._embed(ids, q_pos)
        new_kv: list[tuple[np.ndarray, np.ndarray]] = []
        for layer in range(self.cfg.n_layers):
            past_k, past_v = past_kv[layer]
            t = past_k.shape[0]
            kv_pos = np.arange(t + 1, dtype=np.int64)
            x, k, v = self._transformer_block(
                x, q_pos, kv_pos, layer, past_k, past_v)
            new_kv.append((k[0], v[0]))
        return self._head(x)[0], new_kv

    def forward_full(self, token_ids) -> np.ndarray:
        """忽略任何缓存，对完整序列从头推理，返回 (T, V) logits。"""
        logits, _ = self.prefill(token_ids)
        return logits
