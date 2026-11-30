"use strict";

const $ = (sel) => document.querySelector(sel);

function parseIds(text) {
  return text.split(/[\s,]+/).filter((s) => s.length > 0).map((s) => {
    if (!/^-?\d+$/.test(s)) throw new Error(`非法 token ID：${s}`);
    return Number(s);
  });
}

function showToast(message, kind = "info") {
  const el = $("#toast");
  el.textContent = message;
  el.className = `toast ${kind}`;
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), 4200);
}

async function callApi(method, url, body) {
  const resp = await fetch(url, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const err = new Error(data.message || `请求失败（${resp.status}）`);
    err.status = resp.status;
    err.data = data;
    throw err;
  }
  return data;
}

function renderConfig(state) {
  const c = state.config;
  $("#config-info").innerHTML = [
    `词表 <b>${c.vocab_size}</b>`,
    `隐藏维度 <b>${c.dim}</b>`,
    `层数 <b>${c.n_layers}</b>`,
    `注意力头 <b>${c.n_heads}</b>（head_dim=<b>${c.head_dim}</b>）`,
    `最大序列 <b>${c.max_pos}</b>`,
    `权重种子 <b>${c.seed}</b>`,
    `页大小 <b>${c.page_size}</b> 槽位/页`,
    `物理页上限 <b>${c.max_pages}</b> 页`,
  ].join("");
}

function renderCache(state) {
  const c = state.cache;
  $("#cache-summary").innerHTML =
    `实际占用物理页（去重后）：<b>${c.used_pages}</b> / ${c.max_pages} 页` +
    `　·　空闲：${c.free_pages} 页` +
    `　·　页大小：${c.page_size} 个 token 槽位`;

  $("#frames").innerHTML = c.frames.map((f) => {
    const cls = !f.in_use ? "free" : f.refs > 1 ? "shared" : "used";
    const label = !f.in_use ? "空闲" : f.refs > 1 ? `共享 ×${f.refs}` : "独占";
    return `<div class="frame ${cls}">
      <div class="fid">物理页 #${f.frame}</div>
      <div class="meta">填充 ${f.fill}/${c.page_size}</div>
      <div class="meta">${label}</div>
    </div>`;
  }).join("");
}

function seqHtml(branch) {
  const p = branch.prompt.length;
  const prompt = branch.tokens.slice(0, p).map((t) => `<span class="prompt-tok">${t}</span>`).join(" ");
  const extra = branch.tokens.slice(p).map((t) => `<span class="new-tok">${t}</span>`).join(" ");
  return `<div class="seq">${prompt}${extra ? `<span class="sep">|</span>${extra}` : ""}</div>`;
}

function renderBranches(state) {
  if (!state.branches.length) {
    $("#branches").innerHTML = `<p class="tag">暂无分支，请先在上方创建。</p>`;
    return;
  }
  $("#branches").innerHTML = state.branches.map((b) => `
    <div class="branch" data-id="${b.branch_id}">
      <div class="branch-head">
        <span class="bid">分支 #${b.branch_id}</span>
        <span class="tag pages">逻辑页 ${b.logical_pages}（页表 ${b.page_table.join(" → ") || "空"}）</span>
        <span class="tag">序列长度 ${b.length}</span>
        <span class="tag">已追加 ${b.append_count} 次</span>
        ${b.last_refused ? `<span class="tag refused">${b.last_refused}</span>` : ""}
      </div>
      ${seqHtml(b)}
      <div class="pred">下一 token 预测：<b>#${b.prediction.next_token_id}</b>
        <span class="top5">top5：${b.prediction.top5
          .map((t) => `${t.token_id}(${t.logit.toFixed(3)})`).join("，")}</span>
      </div>
      <div class="append-row">
        <input type="text" class="append-input" placeholder="追加 token ID，如 4, 5" />
        <button type="button" class="append-btn">追加续写</button>
        <button type="button" class="ghost verify-btn">校验：与从头推理对比</button>
        <button type="button" class="danger close-btn">关闭分支并回收</button>
        <span class="verify-out"></span>
      </div>
      ${b.history.length ? `<div class="history">追加记录：${b.history
        .map((h) => `#${h.seq} 追加 [${h.appended.join(", ")}] → 预测 ${h.next_token_id}`)
        .join("；")}</div>` : ""}
    </div>
  `).join("");

  document.querySelectorAll(".branch").forEach((card) => {
    const id = Number(card.dataset.id);
    card.querySelector(".append-btn").addEventListener("click", () => doAppend(id, card));
    card.querySelector(".close-btn").addEventListener("click", () => doClose(id));
    card.querySelector(".verify-btn").addEventListener("click", () => doVerify(id, card));
    card.querySelector(".append-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") doAppend(id, card);
    });
  });
}

async function refresh() {
  const state = await callApi("GET", "/api/state");
  renderConfig(state);
  renderCache(state);
  renderBranches(state);
}

async function onCreate(e) {
  e.preventDefault();
  let ids;
  try {
    ids = parseIds($("#prompt-input").value);
  } catch (err) {
    showToast(err.message, "error");
    return;
  }
  const count = Number($("#branch-count").value);
  try {
    const data = await callApi("POST", "/api/branches", { prompt_ids: ids, count });
    showToast(`已创建 ${data.created.length} 个分支，前缀物理帧全部共享`, "success");
    renderConfig(data.state);
    renderCache(data.state);
    renderBranches(data.state);
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function doAppend(id, card) {
  const input = card.querySelector(".append-input");
  let ids;
  try {
    ids = parseIds(input.value);
  } catch (err) {
    showToast(err.message, "error");
    return;
  }
  try {
    const data = await callApi("POST", `/api/branches/${id}/append`, { token_ids: ids });
    showToast(`分支 #${id} 追加成功，当前长度 ${data.branch.length}`, "success");
    // 连续续写：清空输入并保留焦点，避免每次手动清空
    input.value = "";
    input.focus();
    renderCache(data.state);
    renderBranches(data.state);
  } catch (err) {
    if (err.status === 409) {
      showToast(`分支 #${id}：${err.message}（本次追加已拒绝，分支进度不变）`, "error");
    } else {
      showToast(err.message, "error");
    }
    refresh();
  }
}

async function doClose(id) {
  try {
    const data = await callApi("DELETE", `/api/branches/${id}`);
    showToast(`分支 #${id} 已关闭，回收 ${data.result.reclaimed_pages} 个无人引用的物理页`, "success");
    renderCache(data.state);
    renderBranches(data.state);
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function doVerify(id, card) {
  try {
    const r = await callApi("POST", `/api/branches/${id}/verify`);
    const out = card.querySelector(".verify-out");
    out.className = "verify-out " + (r.consistent ? "verify-ok" : "verify-bad");
    out.textContent = r.consistent
      ? `✓ 一致（最大绝对误差 ${r.max_diff.toExponential(2)}）`
      : `✗ 不一致（误差 ${r.max_diff.toExponential(2)}）`;
  } catch (err) {
    showToast(err.message, "error");
  }
}

$("#create-form").addEventListener("submit", onCreate);
$("#refresh-btn").addEventListener("click", refresh);
$("#reset-btn").addEventListener("click", async () => {
  if (!confirm("确认关闭全部分支并回收所有物理页？")) return;
  const data = await callApi("POST", "/api/reset");
  showToast(`已重置，关闭 ${data.result.closed_branches} 个分支`, "info");
  renderCache(data.state);
  renderBranches(data.state);
});

refresh().catch((err) => showToast(`初始化失败：${err.message}`, "error"));
