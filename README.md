# 微型因果模型 · 分页 KV 缓存多分支推理演示

用 **Flask + NumPy** 实现的本地推理页：内置一个固定权重的微型因果注意力模型，
在同一提示词上一次创建多个续写分支，通过**定长页（paged）KV 缓存**在分支间共享前缀，
并实时展示每个分支的序列、下一 token 预测与**实际占用的物理缓存总页数**。

## 需求对照

| 需求 | 实现 |
| --- | --- |
| Flask + NumPy 本地推理页，内置固定权重微型因果注意力模型 | `app/model.py`（2 层 Pre-LN 多头因果 Transformer，权重由固定种子生成且不更新）、`app/web.py` |
| docker compose 启动 | `docker-compose.yml` + `Dockerfile` |
| 输入提示词 token ID，一次创建多个分支 | `POST /api/branches`，页面对应“创建分支”表单 |
| 每支可追加一串 token | `POST /api/branches/<id>/append` |
| 查看各支序列、下一 token 预测、实际缓存总页数 | 页面分支卡片 + 物理帧面板；`GET /api/state` |
| KV 缓存定长页，分支共用初始前缀 | `app/paged_cache.py`：页表 + 物理帧引用计数，fork 只复制页表 |
| 未填满的末页也只存一份 | 末帧同样带引用计数共享，直到某分支写入才写时复制（COW） |
| 追加时复用已有缓存，且与从头推理一致 | 引擎分页流式增量解码（在线 softmax，不拼历史大数组）；`POST /api/branches/<id>/verify` 与 `model.forward_full` 对比（测试保证误差 ≤ 1e-5） |
| 历史 KV 直接从分支的 KV 页读取，临时空间不随历史页数增长 | `LayerKVReader` 零拷贝逐帧视图 + `model._streaming_attention` 两遍在线 softmax；历史 KV 副本与注意力分数临时数组只取决于单页槽位数 |
| 多 token 追加逐位置按有效槽位计算注意力 | 每个解码位置读取本分支各帧 `fill` 内有效槽位 + 截至该位置的新 token，未满共享末页按实际填充读取 |
| 页数上限可配 | 环境变量 `CACHE_MAX_PAGES` / `CACHE_PAGE_SIZE` |
| 放不下整次追加或解码中途报错则状态不变 | 追加前整次容量预检（含 COW 帧），不足返回 HTTP 409；解码结果先暂存有界缓冲、全部成功后才写页池，任何中途异常都不修改分支与页池 |
| 关闭分支只回收无人再用的页 | 引用计数归零才回收到空闲池，立即可被其他分支追加复用 |

## 目录结构

```
app/
  model.py        # 固定权重微型因果 LM（prefill / decode_step_paged 流式分页解码 / forward_full）
  paged_cache.py  # 定长页 KV 缓存：帧池、页表、引用计数、COW
  engine.py       # 多分支推理引擎、容量预检、等价性校验、线程锁
  config.py       # 环境变量配置
  web.py          # Flask 路由与错误映射
  wsgi.py         # gunicorn / 开发服务器入口
  templates/ static/  # 单页前端（原生 JS）
tests/            # pytest：模型等价性、分页缓存、引擎、API、需求端到端
Dockerfile, docker-compose.yml, requirements.txt
```

## 启动方式

### docker compose（推荐）

```bash
docker compose up --build
# 打开 http://localhost:8000
```

### 本地直接运行

```bash
python3 -m virtualenv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/gunicorn --bind 0.0.0.0:8000 --workers 1 --threads 4 app.wsgi:app
# 或开发模式：.venv/bin/python -m app.wsgi
```

> gunicorn 必须保持单 worker（多线程即可）：分页缓存是进程内状态，
> 多 worker 会各自持有独立缓存。

## 可配置环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CACHE_PAGE_SIZE` | 4 | 每个物理页可容纳的 token KV 槽位数 |
| `CACHE_MAX_PAGES` | 16 | 物理页总数上限（超出即触发页数不足） |
| `MODEL_VOCAB_SIZE` | 64 | 词表大小，合法 token ID 范围 `[0, vocab-1]` |
| `MODEL_DIM` / `MODEL_N_LAYERS` / `MODEL_N_HEADS` / `MODEL_MLP_HIDDEN` | 32/2/2/64 | 模型结构 |
| `MODEL_MAX_POS` | 128 | 最大序列长度 |
| `MODEL_SEED` | 1234 | 固定权重随机种子（同种子权重逐位一致） |

## HTTP API 摘要

```bash
# 一次创建 3 个共享前缀的分支
curl -X POST localhost:8000/api/branches \
  -H 'Content-Type: application/json' \
  -d '{"prompt_ids": [1,2,3,4,5], "count": 3}'

# 向分支 1 追加一串 token
curl -X POST localhost:8000/api/branches/1/append \
  -H 'Content-Type: application/json' -d '{"token_ids": [6,7,8]}'

# 校验增量缓存推理与从头推理是否一致
curl -X POST localhost:8000/api/branches/1/verify

# 关闭分支（仅回收引用计数归零的页）
curl -X DELETE localhost:8000/api/branches/1

# 全量状态：模型配置、物理帧占用（含引用数/填充度）、各分支页表与预测
curl localhost:8000/api/state
```

错误约定：参数非法返回 `400`；分支不存在返回 `404`；
缓存页数不足以容纳**整次**追加时返回 `409`，响应体包含
`required`（本次需要的空闲页数）与 `available`（当前空闲页数），分支进度保持不变。

## 分页缓存语义

- 物理内存预分配为 `max_pages` 个定长帧，每帧按层保存 K/V：
  形状 `(max_pages, n_layers, page_size, n_heads, head_dim)`。
- 每个分支持有页表（逻辑页 → 物理帧 id）。同提示词只 prefill 一次，
  其余分支 `fork` 页表，物理帧引用计数加一，**包括未填满的末页**。
- 向共享的**未满末帧**追加时触发 COW：复制出私有帧再写入，其他分支不受影响；
  已填满的帧不可变，追加只会分配新帧，无需复制。
- **追加续写不再拼接历史大数组**：`LayerKVReader` 按页表逐帧产出 K/V 视图
  （直接指向帧池、零拷贝），模型用两遍在线 softmax（FlashAttention 风格）
  分块计算注意力。历史 KV 副本与注意力分数临时数组的规模只取决于单页
  槽位数与本次新增 token 数，**与历史页数无关**；累加器用 float64，
  末位 logits 与从头推理的最大绝对误差 ≤ 1e-5。
- 一次追加多个 token 时，每个解码位置只能看到本分支各帧 `fill` 内的有效
  槽位与截至该位置已算出的新 token；未满的共享末页严格按实际填充读取。
- 新 token 的 KV 先写入有界暂存缓冲（大小仅与本次追加量有关），整次解码
  全部成功后才统一写入页池（含 COW）；解码中途抛错不会留下半成品。
- 整次追加先做容量预检（COW 帧 + 新帧数一起算），放不下则整次拒绝，
  不会出现写一半的中间状态。
- 关闭分支时逐帧递减引用计数，只有归零的帧回到空闲池；
  空闲池中的帧会被后续追加重新分配。

## 测试

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest -q
```

关键断言：

1. 逐位置增量解码 logits 与完整序列从头推理一致（`atol=1e-5`），长分支多轮、
   一次多 token 追加同样成立（流式在线 softmax，float64 累加）；
2. 4 个分支共享 6-token 前缀时物理上只占 `ceil(6/4)=2` 帧，末页仅一份；
3. COW 后两支末帧分离、首帧仍共享，且双方都与从头推理一致；
4. 追加路径不调用 `gather`/`concatenate` 历史大数组，注意力分数临时数组宽度
   不超过单页槽位数，历史页数增长时临时空间保持有界；
5. 页数不足时抛 `CacheFullError`（API 409），页表、填充度、序列长度、预测均不变；
6. 解码中途注入异常时分支序列、预测、页表与页池占用全部保持原样，之后仍可正常追加；
7. 关闭分支只回收无引用帧，回收后的帧可立即被其他分支追加复用。
