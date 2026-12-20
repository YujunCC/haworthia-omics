import base64
import html
import json
import os
import time

import pandas as pd
import requests
import streamlit as st

from ui_taxon_comparison import render_taxon_comparison

API_BASE_URL = os.getenv(
    "HAWORTHIA_API_URL", "http://127.0.0.1:8000/api"
).rstrip("/")
SEGMENTATION_MODES = {
    "自动宽容": "adaptive",
    "双模型宽松": "lenient",
    "IS-Net严格": "strict",
}


st.set_page_config(page_title="Haworthia OMICS", layout="wide")
st.markdown(
    """
    <style>
      .main .block-container {
        max-width: 1220px;
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
      }
      h1 {
        font-size: 1.55rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.01em;
      }
      h2 {
        font-size: 1.24rem !important;
        font-weight: 600 !important;
      }
      h3 {
        font-size: 1.06rem !important;
        font-weight: 600 !important;
      }
      div[data-testid="stMetricValue"] {
        font-size: 1.22rem !important;
        font-weight: 600 !important;
        line-height: 1.32 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: anywhere !important;
      }
      div[data-testid="stMetricLabel"] {
        font-size: 0.82rem !important;
      }
      div[data-testid="stMetricDelta"] {
        font-size: 0.76rem !important;
        white-space: normal !important;
      }
      .om-card {
        border: 1px solid #dfe3e8;
        border-radius: 6px;
        padding: 10px 13px;
        background: #fbfcfd;
        min-height: 84px;
      }
      .om-card-label {
        font-size: 0.79rem;
        color: #57606a;
        margin-bottom: 4px;
      }
      .om-card-value {
        font-size: 0.96rem;
        font-weight: 600;
        color: #1f2328;
        line-height: 1.38;
        word-break: break-word;
      }
      .om-card-sub {
        font-size: 0.77rem;
        color: #4b5563;
        margin-top: 5px;
        line-height: 1.35;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_result_card(container, label: str, value: str, subtext: str = ""):
    sub_html = (
        f"<div class='om-card-sub'>{html.escape(str(subtext))}</div>"
        if subtext
        else ""
    )
    container.markdown(
        f"<div class='om-card'>"
        f"<div class='om-card-label'>{html.escape(str(label))}</div>"
        f"<div class='om-card-value'>{html.escape(str(value))}</div>"
        f"{sub_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def alphabetize_taxa(records):
    return sorted(
        records,
        key=lambda row: (
            row.get("species", "").casefold(),
            row.get("variant", "").casefold(),
            row.get("id", row.get("tax_id", 0)),
        ),
    )


def api_get_json(endpoint, timeout=10, attempts=2):
    url = (
        endpoint
        if endpoint.startswith("http")
        else f"{API_BASE_URL}/{endpoint.lstrip('/')}"
    )
    last_error = None
    for attempt in range(max(1, attempts)):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except (requests.exceptions.RequestException, ValueError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(0.25)
    raise last_error


def render_standardized_phenotype_atlas(report):
    board = report.get("prototype_board", [])
    if not board:
        st.info("当前类群没有可生成模式图谱的图像。")
        return

    taxon_info = report.get("taxon", {})
    tax_id_val = taxon_info.get("id", 0)
    for mode_item in board:
        mode_number = mode_item.get("prototype", 1)
        st.markdown(f"#### 表型模式{mode_number}")
        syn_b64 = mode_item.get("synthesized_preview_base64")
        syn_rgba_b64 = mode_item.get("synthesized_rgba_png_base64")
        syn_stats = mode_item.get("synthesis_stats", {})
        standardized = (
            mode_item.get("standardized_preview_base64")
            or mode_item.get("segmented_preview_base64")
        )
        display_eligible = mode_item.get("display_candidate_eligible", True)
        sdf_b64 = (
            mode_item.get("sdf_contour_preview_base64")
            or mode_item.get("silhouette_preview_base64")
        )

        if syn_b64:
            syn_col, image_column, outline_column = st.columns([1.05, 1.05, 1.05])
            k_fused = syn_stats.get("core_fused_count", 1)
            n_sdf = syn_stats.get("sdf_population_count", 1)
            syn_col.image(
                base64.b64decode(syn_b64),
                caption=f"相位锁定合成典型株（{k_fused}株核心融合 / {n_sdf}株SDF骨架）",
                width=255,
            )
            if syn_rgba_b64:
                syn_col.download_button(
                    "下载合成典型株透明PNG",
                    base64.b64decode(syn_rgba_b64),
                    file_name=f"typical_taxon_{tax_id_val}_mode_{mode_number}.png",
                    mime="image/png",
                    key=f"dl_typ_syn_{tax_id_val}_{mode_number}",
                    width="stretch",
                )
        else:
            image_column, outline_column, _ = st.columns([1.0, 1.0, 0.45])

        image_column.image(
            base64.b64decode(standardized),
            caption=(
                f"真实核心代表株 · 图像#{mode_item.get('image_id')}"
                if display_eligible
                else f"低完整度候选 · 图像#{mode_item.get('image_id')}"
            ),
            width=255,
        )
        if sdf_b64:
            outline_column.image(
                base64.b64decode(sdf_b64),
                caption=(
                    "SDF中值轮廓（深线中值 / 浅绿P20-P80变异包络）"
                    if mode_item.get("sdf_contour_preview_base64")
                    else "平均轮廓概率（深线为高一致区域）"
                ),
                width=255,
            )

        stats = mode_item.get("silhouette_stats", {})
        metrics = st.columns(4)
        metrics[0].metric(
            "模式样本数",
            f"{mode_item.get('assigned_image_count', 0)}张",
            f"{mode_item.get('support_fraction', 0.0) * 100:.1f}%",
        )
        metrics[1].metric("模式内聚度", f"{mode_item.get('cohesion_mean', 0.0):.3f}")
        metrics[2].metric(
            "局部相位锁定度" if syn_stats else "展示完整度评分",
            (
                f"{syn_stats.get('mean_phase_coherence', 1.0):.3f}"
                if syn_stats
                else f"{mode_item.get('display_suitability_score', 0.0):.2f}"
            ),
        )
        metrics[3].metric(
            "轮廓一致区占比",
            f"{stats.get('occupancy_80', 0.0) * 100:.1f}%",
        )

        flags = mode_item.get("display_flags", [])
        if not display_eligible:
            st.warning(
                "该模式缺少通过完整度与纯度检查的代表图，当前图像仅供核查，"
                "请结合中值轮廓与辅助样本综合判断。"
            )
        if flags:
            st.caption("图像核查标记：" + "、".join(flags))

        support = mode_item.get("support_images", [])
        if support:
            st.markdown("**同模式辅助真实样本**")
            support_columns = st.columns(max(3, len(support)))
            for index, item in enumerate(support):
                support_columns[index].image(
                    base64.b64decode(item["standardized_preview_base64"]),
                    caption=(
                        f"图像#{item['image_id']} · "
                        f"评分{item.get('display_suitability_score', 0.0):.2f}"
                    ),
                    width=200,
                )

        with st.expander("查看代表株原图、分割掩膜与直接像素平均对照", expanded=False):
            source_columns = st.columns(3)
            source_columns[0].image(
                base64.b64decode(mode_item["original_preview_base64"]),
                caption="代表株原图",
                width=220,
            )
            source_columns[1].image(
                base64.b64decode(mode_item["segmented_preview_base64"]),
                caption="代表株分割预览",
                width=220,
            )
            naive_b64 = mode_item.get("naive_average_preview_base64")
            if naive_b64:
                source_columns[2].image(
                    base64.b64decode(naive_b64),
                    caption="传统直接像素平均（叶序相位抵消对照）",
                    width=220,
                )
        st.divider()


@st.fragment(run_every=2.0)
def render_appearance_live_status():
    try:
        status = api_get_json("appearance/status", timeout=5, attempts=1)
        st.session_state["appearance_last_status"] = status
    except (requests.exceptions.RequestException, ValueError):
        status = st.session_state.get("appearance_last_status", {})
        if not status:
            st.caption("暂时无法读取生成器状态。")
            return
    current = int(status.get("current_epoch", 0))
    total = int(status.get("total_epochs", 0))
    preparing_current = int(status.get("mode_preparation_current", 0))
    preparing_total = int(status.get("mode_preparation_total", 0))
    if current > 0 and total > 0:
        st.progress(min(current / total, 1.0), text=f"第{current}/{total}轮")
    elif preparing_total > 0:
        st.progress(
            min(preparing_current / preparing_total, 1.0),
            text=f"模式划分进度{preparing_current}/{preparing_total}",
        )
    st.caption(status.get("message", ""))
    if current > 0:
        metrics = st.columns(4)
        metrics[0].metric("总损失", f"{status.get('loss', 0.0):.4f}")
        metrics[1].metric("轮廓损失", f"{status.get('alpha_loss', 0.0):.4f}")
        metrics[2].metric("细节损失", f"{status.get('detail_loss', 0.0):.4f}")
        metrics[3].metric("学习率", f"{status.get('learning_rate', 0.0):.2e}")
    if status.get("status") == "failed":
        st.error(status.get("message", "生成器训练失败。"))
    elif status.get("status") == "completed":
        st.success(status.get("message", "生成器训练完成。"))


@st.fragment(run_every=2.0)
def render_ssl_live_status():
    try:
        status = api_get_json("ssl/status", timeout=5, attempts=1)
        st.session_state["ssl_last_status"] = status
    except (requests.exceptions.RequestException, ValueError):
        status = st.session_state.get("ssl_last_status", {})
        if not status:
            st.caption("暂时无法读取无监督任务状态。")
            return
    current = int(status.get("current_epoch", 0))
    total = int(status.get("total_epochs", 0))
    index_current = int(status.get("index_current", 0))
    index_total = int(status.get("index_total", 0))
    if status.get("is_training") and total > 0:
        st.progress(
            min(current / total, 1.0),
            text=f"无监督训练第{current}/{total}轮",
        )
    elif status.get("is_indexing") and index_total > 0:
        st.progress(
            min(index_current / index_total, 1.0),
            text=f"建立图库索引{index_current}/{index_total}",
        )
    st.caption(status.get("message", ""))
    if current > 0 and status.get("is_training"):
        metrics = st.columns(5)
        metrics[0].metric("总损失", f"{status.get('loss', 0.0):.4f}")
        metrics[1].metric("全局不变性", f"{status.get('invariance_loss', 0.0):.4f}")
        metrics[2].metric("局部一致性", f"{status.get('patch_loss', 0.0):.4f}")
        metrics[3].metric(
            "局部方差项", f"{status.get('patch_variance_loss', 0.0):.4f}"
        )
        metrics[4].metric("前景重建项", f"{status.get('mask_loss', 0.0):.4f}")
    if status.get("status") == "failed":
        st.error(status.get("message", "无监督任务失败。"))
    elif status.get("status") == "completed":
        st.success(status.get("message", "无监督编码器与索引已就绪。"))


def render_interactive_network(network_data, height=640):
    payload = {
        "nodes": network_data.get("nodes", []),
        "edges": network_data.get("edges", []),
        "relationships": network_data.get("relationships", []),
    }
    encoded = base64.b64encode(
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
    ).decode("ascii")
    html_doc = r"""
<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, "Microsoft YaHei", sans-serif; color: #24292f; background: #fff; }
  .shell { border: 1px solid #d8dee4; border-radius: 6px; overflow: hidden; background: #fff; }
  .toolbar { height: 46px; display: flex; align-items: center; gap: 12px; padding: 8px 12px; border-bottom: 1px solid #e7ebef; background: #f7f8fa; }
  .toolbar input[type="search"] { flex: 1; min-width: 160px; height: 30px; border: 1px solid #c8d0d8; border-radius: 4px; padding: 0 10px; font-size: 12.5px; }
  .toolbar label { display: flex; align-items: center; gap: 5px; white-space: nowrap; font-size: 12px; }
  .toolbar button { padding: 0 10px; height: 30px; border: 1px solid #c8d0d8; border-radius: 4px; background: #fff; cursor: pointer; font-size: 12px; }
  .workspace { display: grid; grid-template-columns: minmax(0, 1fr) 250px; height: 575px; }
  .canvas-wrap { position: relative; min-width: 0; background: #fbfcfd; }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; touch-action: none; }
  canvas.dragging { cursor: grabbing; }
  .tooltip { position: absolute; display: none; pointer-events: none; max-width: 280px; padding: 7px 9px; border-radius: 4px; background: rgba(24, 29, 34, .94); color: white; font-size: 12px; line-height: 1.45; box-shadow: 0 4px 14px rgba(0,0,0,.18); }
  .details { border-left: 1px solid #e7ebef; padding: 13px; overflow: auto; background: #fff; }
  .details h3 { margin: 0 0 6px; font-size: 14px; line-height: 1.35; }
  .meta { color: #66707a; font-size: 12px; margin-bottom: 10px; }
  .neighbor { width: 100%; border: 0; border-top: 1px solid #edf0f2; background: transparent; padding: 7px 0; text-align: left; cursor: pointer; }
  .neighbor strong { display: block; font-size: 12px; font-weight: 600; color: #24292f; }
  .neighbor span { display: block; color: #68737d; font-size: 11px; margin-top: 2px; }
  .legend { position: absolute; left: 12px; bottom: 10px; padding: 5px 9px; border: 1px solid #d8dee4; border-radius: 4px; background: rgba(255,255,255,.92); font-size: 11px; color: #5a646e; }
  .line-key { display: inline-block; width: 18px; border-top: 2px solid #aab2bd; margin: 0 4px 3px 6px; }
  .line-key.cross { border-color: #d9573f; }
  @media (max-width: 720px) {
    .workspace { grid-template-columns: 1fr; height: 630px; grid-template-rows: 440px 190px; }
    .details { border-left: 0; border-top: 1px solid #e7ebef; }
  }
</style>
</head>
<body>
<div class="shell">
  <div class="toolbar">
    <input id="search" type="search" list="taxa" placeholder="搜索物种或变种名称">
    <datalist id="taxa"></datalist>
    <label><input id="labels" type="checkbox" checked>显示名称</label>
    <button id="reset" title="重置视图">重置视图</button>
  </div>
  <div class="workspace">
    <div class="canvas-wrap" id="canvasWrap">
      <canvas id="network"></canvas>
      <div id="tooltip" class="tooltip"></div>
      <div class="legend"><span class="line-key"></span>同物种近邻<span class="line-key cross"></span>跨物种近邻</div>
    </div>
    <aside class="details">
      <h3 id="detailName">未选择类群</h3>
      <div id="detailMeta" class="meta">点击节点查看相似关系</div>
      <div id="neighborList"></div>
    </aside>
  </div>
</div>
<script>
const raw = "__DATA__";
const bytes = Uint8Array.from(atob(raw), c => c.charCodeAt(0));
const data = JSON.parse(new TextDecoder().decode(bytes));
const canvas = document.getElementById("network");
const wrap = document.getElementById("canvasWrap");
const ctx = canvas.getContext("2d");
const tooltip = document.getElementById("tooltip");
const labelsToggle = document.getElementById("labels");
const search = document.getElementById("search");
const dataList = document.getElementById("taxa");
const nodeById = new Map(data.nodes.map(node => [node.tax_id, node]));
const relationsBySource = new Map();
for (const relation of data.relationships) {
  if (!relationsBySource.has(relation.source_tax_id)) relationsBySource.set(relation.source_tax_id, []);
  relationsBySource.get(relation.source_tax_id).push(relation);
}
for (const node of data.nodes) {
  const option = document.createElement("option");
  option.value = node.label;
  dataList.appendChild(option);
}

let view = { scale: 1, tx: 0, ty: 0 };
let selected = null;
let hovered = null;
let dragging = false;
let moved = false;
let last = { x: 0, y: 0 };

function colorFor(node) {
  const hue = (node.species_index * 137.508) % 360;
  return `hsl(${hue}, 65%, 42%)`;
}

function viewport() {
  const rect = canvas.getBoundingClientRect();
  return { width: rect.width, height: rect.height };
}

function basePoint(node) {
  const { width, height } = viewport();
  const pad = 56;
  return {
    x: pad + node.x * Math.max(1, width - pad * 2),
    y: pad + node.y * Math.max(1, height - pad * 2),
  };
}

function project(node) {
  const { width, height } = viewport();
  const base = basePoint(node);
  return {
    x: (base.x - width / 2) * view.scale + width / 2 + view.tx,
    y: (base.y - height / 2) * view.scale + height / 2 + view.ty,
  };
}

function focusNode(node, minimumScale=1.8) {
  const { width, height } = viewport();
  const base = basePoint(node);
  view.scale = Math.max(view.scale, minimumScale);
  view.tx = -(base.x - width / 2) * view.scale;
  view.ty = -(base.y - height / 2) * view.scale;
}

function radius(node) {
  return 4.0 + Math.min(4.0, Math.sqrt(Math.max(1, node.image_count)) * 0.32);
}

function focusedIds() {
  if (selected === null) return null;
  const ids = new Set([selected]);
  for (const edge of data.edges) {
    if (edge.source === selected) ids.add(edge.target);
    if (edge.target === selected) ids.add(edge.source);
  }
  return ids;
}

function overlaps(rect, occupied) {
  return occupied.some(other => !(
    rect.right < other.left || rect.left > other.right ||
    rect.bottom < other.top || rect.top > other.bottom
  ));
}

function draw() {
  const { width, height } = viewport();
  ctx.clearRect(0, 0, width, height);
  const focus = focusedIds();
  for (const edge of data.edges) {
    const source = nodeById.get(edge.source);
    const target = nodeById.get(edge.target);
    if (!source || !target) continue;
    const a = project(source), b = project(target);
    const active = selected === null || edge.source === selected || edge.target === selected;
    ctx.globalAlpha = selected === null ? (edge.cross_species ? .58 : .24) : (active ? .9 : .05);
    ctx.strokeStyle = edge.cross_species ? "#d9573f" : "#9aa4ad";
    ctx.lineWidth = active && selected !== null ? 2.1 : (edge.mutual_neighbor ? 1.3 : .8);
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
  }
  ctx.globalAlpha = 1;
  for (const node of data.nodes) {
    const p = project(node);
    const isSelected = node.tax_id === selected;
    const isHovered = node.tax_id === hovered;
    ctx.globalAlpha = focus && !focus.has(node.tax_id) ? .16 : 1;
    ctx.fillStyle = colorFor(node);
    ctx.strokeStyle = isSelected ? "#111827" : "#ffffff";
    ctx.lineWidth = isSelected ? 2.8 : 1.1;
    ctx.beginPath(); ctx.arc(p.x, p.y, radius(node) + (isSelected || isHovered ? 2 : 0), 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  }
  ctx.globalAlpha = 1;
  if (labelsToggle.checked) {
    const occupied = [];
    const candidates = [...data.nodes].sort((a, b) => {
      if (a.tax_id === selected || a.tax_id === hovered) return -1;
      if (b.tax_id === selected || b.tax_id === hovered) return 1;
      return (b.degree + b.cross_species_degree) - (a.degree + a.cross_species_degree);
    });
    ctx.font = `${view.scale > 1.5 ? 11.5 : 10}px system-ui, sans-serif`;
    ctx.textBaseline = "middle";
    for (const node of candidates) {
      const p = project(node);
      if (p.x < -100 || p.x > width + 100 || p.y < -20 || p.y > height + 20) continue;
      const text = node.short_label;
      const textWidth = ctx.measureText(text).width;
      const rect = { left: p.x + 8, right: p.x + 12 + textWidth, top: p.y - 8, bottom: p.y + 8 };
      const forced = node.tax_id === selected || node.tax_id === hovered;
      if (!forced && overlaps(rect, occupied)) continue;
      if (!forced && view.scale < .85 && node.degree < 3) continue;
      occupied.push(rect);
      ctx.globalAlpha = focus && !focus.has(node.tax_id) ? .12 : .92;
      ctx.fillStyle = "rgba(255,255,255,.86)";
      ctx.fillRect(rect.left - 2, rect.top, textWidth + 6, 15);
      ctx.fillStyle = "#20262d";
      ctx.fillText(text, p.x + 9, p.y);
    }
  }
  ctx.globalAlpha = 1;
}

function hitTest(x, y) {
  let best = null, bestDistance = 15;
  for (const node of data.nodes) {
    const p = project(node);
    const distance = Math.hypot(p.x - x, p.y - y);
    if (distance < bestDistance) { best = node; bestDistance = distance; }
  }
  return best;
}

function showDetails(node) {
  document.getElementById("detailName").textContent = node.label;
  document.getElementById("detailMeta").textContent =
    `ID#${node.tax_id} · ${node.image_count}张图 · ${node.degree}条边 · ${node.cross_species_degree}条跨物种边`;
  const list = document.getElementById("neighborList");
  list.replaceChildren();
  for (const relation of relationsBySource.get(node.tax_id) || []) {
    const button = document.createElement("button");
    button.className = "neighbor";
    const name = document.createElement("strong");
    name.textContent = `${relation.rank}. ${relation.target_label}`;
    const meta = document.createElement("span");
    meta.textContent = `${relation.relationship} · 余弦${relation.similarity.toFixed(4)}${relation.mutual_neighbor ? " · 互为近邻" : ""}`;
    button.append(name, meta);
    button.addEventListener("click", () => {
      selected = relation.target_tax_id;
      const selectedNode = nodeById.get(selected);
      focusNode(selectedNode);
      showDetails(selectedNode);
      draw();
    });
    list.appendChild(button);
  }
}

function pointerPosition(event) {
  const rect = canvas.getBoundingClientRect();
  return { x: event.clientX - rect.left, y: event.clientY - rect.top };
}

canvas.addEventListener("pointerdown", event => {
  dragging = true; moved = false; last = pointerPosition(event);
  canvas.setPointerCapture(event.pointerId); canvas.classList.add("dragging");
});
canvas.addEventListener("pointermove", event => {
  const p = pointerPosition(event);
  if (dragging) {
    const dx = p.x - last.x, dy = p.y - last.y;
    if (Math.abs(dx) + Math.abs(dy) > 2) moved = true;
    view.tx += dx; view.ty += dy; last = p; draw(); return;
  }
  const node = hitTest(p.x, p.y);
  hovered = node ? node.tax_id : null;
  if (node) {
    tooltip.style.display = "block";
    tooltip.style.left = `${Math.min(p.x + 12, wrap.clientWidth - 285)}px`;
    tooltip.style.top = `${Math.max(4, p.y - 8)}px`;
    tooltip.textContent = `${node.label} · ${node.image_count}张图 · ${node.cross_species_degree}条跨物种边`;
  } else tooltip.style.display = "none";
  draw();
});
canvas.addEventListener("pointerup", event => {
  const p = pointerPosition(event);
  if (!moved) {
    const node = hitTest(p.x, p.y);
    if (node) { selected = node.tax_id; showDetails(node); }
  }
  dragging = false; canvas.classList.remove("dragging"); draw();
});
canvas.addEventListener("pointerleave", () => { hovered = null; tooltip.style.display = "none"; draw(); });
canvas.addEventListener("wheel", event => {
  event.preventDefault();
  const p = pointerPosition(event);
  const oldScale = view.scale;
  const factor = event.deltaY < 0 ? 1.13 : .885;
  view.scale = Math.max(.55, Math.min(5, view.scale * factor));
  view.tx = p.x - (p.x - view.tx) * (view.scale / oldScale);
  view.ty = p.y - (p.y - view.ty) * (view.scale / oldScale);
  draw();
}, { passive: false });
labelsToggle.addEventListener("change", draw);
document.getElementById("reset").addEventListener("click", () => {
  view = { scale: 1, tx: 0, ty: 0 }; selected = null; draw();
});
function selectFromSearch() {
  const query = search.value.trim().toLowerCase();
  if (!query) return;
  const node = data.nodes.find(item => item.label.toLowerCase() === query)
    || data.nodes.find(item => item.label.toLowerCase().includes(query));
  if (node) { selected = node.tax_id; focusNode(node); showDetails(node); draw(); }
}
search.addEventListener("change", selectFromSearch);
search.addEventListener("keydown", event => { if (event.key === "Enter") selectFromSearch(); });

function resize() {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}
new ResizeObserver(resize).observe(wrap);
resize();
</script>
</body>
</html>
""".replace("__DATA__", encoded)
    st.iframe(html_doc, width="stretch", height=height)


# ==========================================
# 侧边栏导航（6个模块）
# ==========================================
st.sidebar.title("Haworthia OMICS")
st.sidebar.caption("瓦苇表型分析系统 · 作者：雨筠")
mode = st.sidebar.radio(
    "功能导航",
    [
        "图库与系统维护",
        "图像导入与分割",
        "表型模型训练",
        "单株检索与归因",
        "类群模式与流形结构",
        "附加实验模块",
    ],
)


# ==========================================
# 1. 图库与系统维护
# ==========================================
if mode == "图库与系统维护":
    st.header("图库与系统维护")
    tab_overview, tab_maint = st.tabs(["图库与模型总览", "备份与原型维护"])

    with tab_overview:
        st.caption("展示当前图库样本规模、分割掩膜状态、模型权重与类群原型覆盖情况。")

        model_import_feedback = st.session_state.pop("model_import_feedback", None)
        if model_import_feedback:
            st.success(model_import_feedback["message"])
            st.caption(f"导入前自动备份路径：{model_import_feedback['backup_path']}")

        overview = None
        try:
            overview = api_get_json("overview", timeout=10, attempts=2)
            st.session_state["last_database_overview"] = overview
        except (requests.exceptions.RequestException, ValueError) as exc:
            overview = st.session_state.get("last_database_overview")
            if overview is None:
                st.error(f"无法连接后端服务：{exc}")
            else:
                st.warning("后端暂时未响应，当前显示最近一次读取的总览数据。")

        if overview is not None:
            metric_row_1 = st.columns(4)
            metric_row_1[0].metric("类群记录数", overview.get("taxonomy_count", 0))
            metric_row_1[1].metric("物种数", overview.get("species_count", 0))
            metric_row_1[2].metric("图像总数", overview.get("image_count", 0))
            metric_row_1[3].metric("待建原型类群", overview.get("taxa_without_prototypes", 0))

            metric_row_2 = st.columns(4)
            metric_row_2[0].metric("每类群平均图像", overview.get("image_mean_per_taxon", 0))
            metric_row_2[1].metric("最少图像数", overview.get("image_min_per_taxon", 0))
            metric_row_2[2].metric("最多图像数", overview.get("image_max_per_taxon", 0))
            metric_row_2[3].metric("缺失文件数", overview.get("missing_files", 0))

            st.subheader("模型与运行状态")
            model_info = overview.get("model", {})
            model_row = st.columns(4)
            model_row[0].metric("计算设备", model_info.get("device", "未知"))
            model_row[1].metric("主模型权重", "已加载" if model_info.get("loaded") else "未加载")
            model_row[2].metric("已建原型类群", overview.get("prototype_count", 0))
            model_row[3].metric("原型覆盖率", f"{model_info.get('prototype_coverage', 0):.1f}%")

            if not model_info.get("loaded"):
                st.warning("当前尚未加载训练完成的表型模型，请先导入图像并运行训练，或导入已有模型包。")

            segmentation_info = overview.get("segmentation", {})
            if not segmentation_info.get("available", False):
                st.warning(
                    "背景分割模型尚未就绪。请运行`python scripts/download_segmentation_models.py`"
                    "下载并校验isnet-general-use.onnx与u2net.onnx。"
                )

            base_info = model_info.get("base", {})
            checkpoint_info = model_info.get("checkpoint", {})
            model_table = pd.DataFrame([
                {
                    "权重文件": "当前主模型",
                    "状态": "可用" if base_info.get("exists") else "缺失",
                    "大小(MB)": base_info.get("size_mb"),
                    "更新时间": base_info.get("modified", "-"),
                },
                {
                    "权重文件": "最近训练断点",
                    "状态": "可用" if checkpoint_info.get("exists") else "缺失",
                    "大小(MB)": checkpoint_info.get("size_mb"),
                    "更新时间": checkpoint_info.get("modified", "-"),
                },
            ])
            st.dataframe(model_table, width="stretch", hide_index=True)

            training_info = overview.get("training", {})
            maintenance_info = overview.get("maintenance", {})
            import_info = overview.get("model_import", {})

            with st.expander(
                "导入模型包" if not model_info.get("loaded") else "替换当前模型包",
                expanded=not model_info.get("loaded"),
            ):
                if "model_package_widget_version" not in st.session_state:
                    st.session_state["model_package_widget_version"] = 0
                model_package_file = st.file_uploader(
                    "选择模型包ZIP文件",
                    type=["zip"],
                    key=f"model_package_{st.session_state['model_package_widget_version']}",
                )
                model_package_sha256 = st.text_input(
                    "整包SHA-256校验值",
                    max_chars=64,
                    placeholder="导出模型包时生成的64位十六进制校验值",
                ).strip()
                model_rights_confirmed = st.checkbox(
                    "我确认有权使用该模型包，并对模型及其训练数据来源负责",
                    value=False,
                )
                st.caption("导入将更新主模型权重与同名类群数值原型，本地已有图像与额外类群保持不变，旧状态自动备份。")
                import_disabled = (
                    model_package_file is None
                    or len(model_package_sha256) != 64
                    or not model_rights_confirmed
                    or training_info.get("is_training", False)
                    or maintenance_info.get("is_running", False)
                    or not import_info.get("session_token")
                )
                if st.button(
                    "校验并导入模型包",
                    width="stretch",
                    disabled=import_disabled,
                ):
                    with st.spinner("正在校验整包哈希、参数结构与类群原型..."):
                        try:
                            import_res = requests.post(
                                f"{API_BASE_URL}/maintenance/import-model-package",
                                files={
                                    "file": (
                                        model_package_file.name,
                                        model_package_file.getvalue(),
                                        "application/zip",
                                    )
                                },
                                data={
                                    "package_sha256": model_package_sha256,
                                    "import_token": import_info.get("session_token", ""),
                                },
                                timeout=300,
                            )
                        except requests.exceptions.RequestException as exc:
                            st.error(f"模型包导入请求失败：{exc}")
                        else:
                            if import_res.status_code == 200:
                                imported = import_res.json()
                                st.session_state["model_import_feedback"] = {
                                    "message": imported.get("message", "模型包导入完成。"),
                                    "backup_path": imported.get("backup_path", "-"),
                                }
                                st.session_state.pop("model_export", None)
                                st.session_state["model_package_widget_version"] += 1
                                st.rerun()
                            else:
                                try:
                                    detail = import_res.json().get("detail", "模型包导入失败。")
                                except ValueError:
                                    detail = import_res.text or "模型包导入失败。"
                                st.error(detail)

            if model_info.get("loaded"):
                with st.expander("导出当前模型包", expanded=False):
                    st.caption("导出主模型权重、类群名录与数值原型，不包含任何本地图像文件或训练断点。")
                    export_confirmed = st.checkbox(
                        "我了解模型包的使用与分发权限由导出者负责",
                        value=False,
                        key="model_export_rights_confirmation",
                    )
                    export_disabled = (
                        not export_confirmed
                        or overview.get("prototype_count", 0) == 0
                        or training_info.get("is_training", False)
                        or maintenance_info.get("is_running", False)
                        or not import_info.get("session_token")
                    )
                    if st.button(
                        "生成模型包",
                        width="stretch",
                        disabled=export_disabled,
                    ):
                        with st.spinner("正在打包模型权重与数值原型目录..."):
                            try:
                                export_res = requests.post(
                                    f"{API_BASE_URL}/maintenance/export-model-package",
                                    data={"export_token": import_info.get("session_token", "")},
                                    timeout=300,
                                )
                            except requests.exceptions.RequestException as exc:
                                st.error(f"模型包导出请求失败：{exc}")
                            else:
                                if export_res.status_code == 200:
                                    filename = export_res.headers.get(
                                        "X-Package-Filename", "haworthia-model.zip"
                                    )
                                    package_sha256 = export_res.headers.get("X-Package-SHA256", "")
                                    st.session_state["model_export"] = {
                                        "filename": filename,
                                        "payload": export_res.content,
                                        "sha256": package_sha256,
                                    }
                                else:
                                    try:
                                        detail = export_res.json().get("detail", "模型包导出失败。")
                                    except ValueError:
                                        detail = export_res.text or "模型包导出失败。"
                                    st.error(detail)

                    model_export = st.session_state.get("model_export")
                    if model_export:
                        st.code(model_export["sha256"], language=None)
                        download_col_1, download_col_2 = st.columns(2)
                        download_col_1.download_button(
                            "下载模型包ZIP",
                            data=model_export["payload"],
                            file_name=model_export["filename"],
                            mime="application/zip",
                            width="stretch",
                        )
                        download_col_2.download_button(
                            "下载SHA-256校验文件",
                            data=(
                                f"{model_export['sha256']}  {model_export['filename']}\n"
                            ).encode("ascii"),
                            file_name=f"{model_export['filename']}.sha256",
                            mime="text/plain",
                            width="stretch",
                        )

            state_col_1, state_col_2 = st.columns(2)
            render_result_card(
                state_col_1,
                "训练任务状态",
                training_info.get("status", "idle"),
                f"进度：第{training_info.get('current_epoch', 0)}/{training_info.get('total_epochs', 0)}轮",
            )
            render_result_card(
                state_col_2,
                "维护任务状态",
                maintenance_info.get("status", "idle"),
                maintenance_info.get("message", "") or "当前无运行中的维护任务",
            )

            distribution = overview.get("distribution", [])
            if distribution:
                st.subheader("各类群样本分布")
                distribution_df = pd.DataFrame(distribution).rename(columns={
                    "id": "ID",
                    "species": "物种",
                    "variant": "变种或品种名",
                    "image_count": "图像数",
                })
                st.dataframe(
                    distribution_df[["ID", "物种", "变种或品种名", "图像数"]],
                    width="stretch",
                    hide_index=True,
                )

    with tab_maint:
        maintenance = None
        try:
            maintenance = requests.get(f"{API_BASE_URL}/maintenance/status", timeout=5).json()
        except requests.exceptions.RequestException:
            st.error("无法连接后端服务。")

        if maintenance is not None:
            is_maintaining = maintenance.get("is_running", False)
            if is_maintaining:
                st.info(maintenance.get("message", "维护任务运行中..."))
                time.sleep(2)
                st.rerun()
            elif maintenance.get("status") == "completed":
                st.success(maintenance.get("message", "维护任务已完成。"))
            elif maintenance.get("status") == "failed":
                st.error(maintenance.get("message", "维护任务失败。"))

            st.subheader("数据库与模型快照")
            include_images = st.checkbox("同时复制全部原图与分割掩膜文件", value=False)
            if st.button("创建时间戳备份快照", width="stretch", disabled=is_maintaining):
                with st.spinner("正在写入快照文件..."):
                    snapshot_res = requests.post(
                        f"{API_BASE_URL}/maintenance/snapshot",
                        json={"include_images": include_images},
                    )
                if snapshot_res.status_code == 200:
                    snapshot = snapshot_res.json()
                    st.success(snapshot.get("message"))
                    st.code(snapshot.get("path", ""))
                else:
                    st.error(snapshot_res.json().get("detail", "快照创建失败。"))

            st.divider()
            st.subheader("类群多原型重建")
            st.caption(
                "在不重新训练主模型的前提下更新数据库原型。设为0时按类群紧凑度自动决定1至10个子原型："
                "紧凑单态类群保留1个原型，高多态类群自动扩展更多子原型。"
            )
            rebuild_count = st.number_input(
                "每类群子原型数（0表示自适应1至10个）", min_value=0, max_value=12, value=0
            )
            if st.button("使用当前模型重建原型", width="stretch", disabled=is_maintaining):
                rebuild_res = requests.post(
                    f"{API_BASE_URL}/maintenance/rebuild-prototypes",
                    json={"prototypes_per_taxon": rebuild_count},
                )
                if rebuild_res.status_code == 200:
                    st.info(rebuild_res.json().get("message"))
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error(rebuild_res.json().get("detail", "任务启动失败。"))

            st.divider()
            st.subheader("四头注意力覆盖率检查")
            diagnostic_samples = st.number_input(
                "抽样检查图像数", min_value=16, max_value=512, value=128, step=16
            )
            if st.button("运行注意力检查", width="stretch", disabled=is_maintaining):
                with st.spinner("正在统计前景掩膜覆盖率与各头重叠度..."):
                    diagnostic_res = requests.get(
                        f"{API_BASE_URL}/maintenance/attention-diagnostics",
                        params={"sample_limit": diagnostic_samples},
                    )
                if diagnostic_res.status_code == 200:
                    st.session_state["attention_diagnostics"] = diagnostic_res.json()
                else:
                    st.error(diagnostic_res.json().get("detail", "检查失败。"))

            diagnostics = st.session_state.get("attention_diagnostics")
            if diagnostics:
                col_samples, col_grid, col_overlap = st.columns(3)
                col_samples.metric("抽样图像数", diagnostics.get("sample_count", 0))
                col_grid.metric("特征网格分辨率", diagnostics.get("attention_grid", "20x20"))
                col_overlap.metric("头间平均余弦重叠", f"{diagnostics.get('mean_head_overlap', 0.0):.4f}")
                diagnostic_df = pd.DataFrame(diagnostics.get("heads", []))
                diagnostic_df.columns = ["注意力头", "前景能量占比", "归一化熵覆盖率", "有效网格数", "平均门控权重"]
                st.dataframe(
                    diagnostic_df.style.format({
                        "前景能量占比": "{:.4f}",
                        "归一化熵覆盖率": "{:.4f}",
                        "有效网格数": "{:.2f}",
                        "平均门控权重": "{:.4f}",
                    }),
                    width="stretch",
                    hide_index=True,
                )


# ==========================================
# 2. 图像导入与分割
# ==========================================
elif mode == "图像导入与分割":
    st.header("图像导入与背景分割")
    tab_import, tab_manage = st.tabs(["批量导入图像", "图库浏览与重分割"])

    with tab_import:
        if "upload_widget_version" not in st.session_state:
            st.session_state["upload_widget_version"] = 0
        upload_feedback = st.session_state.pop("upload_feedback", None)
        if upload_feedback:
            st.success(f"已导入{upload_feedback['successful']}张图像。")
            if upload_feedback["suspicious"]:
                st.warning(f"其中{upload_feedback['suspicious']}张分割掩膜质量偏低，可在“图库浏览与重分割”中复查。")
            if upload_feedback["failed"]:
                st.error(f"有{upload_feedback['failed']}张图像导入失败。")

        col1, col2 = st.columns([1.2, 1.0])
        with col1:
            species = st.text_input("物种学名", "Haworthia")
            variant = st.text_input("变种或品种名")
            uploaded_files = st.file_uploader(
                "批量选择植株图像",
                accept_multiple_files=True,
                type=["png", "jpg", "jpeg"],
                key=f"batch_upload_{st.session_state['upload_widget_version']}",
            )
        with col2:
            upload_segmentation_label = st.selectbox(
                "入库分割模式", list(SEGMENTATION_MODES), index=0
            )
            upload_sensitivity = st.slider("入库分割灵敏度", 0, 100, 70)
            st.caption("上传后自动压缩至最长边512px并生成前景透明掩膜。")
            if st.button("导入并执行背景分割", width="stretch", type="primary"):
                if not uploaded_files:
                    st.error("请先选择图像文件。")
                else:
                    progress_bar = st.progress(0)
                    failed_uploads = 0
                    suspicious_uploads = 0
                    for idx, f in enumerate(uploaded_files):
                        payload = {
                            "species": species,
                            "variant": variant,
                            "segmentation_mode": SEGMENTATION_MODES[upload_segmentation_label],
                            "segmentation_sensitivity": upload_sensitivity,
                        }
                        files = {"file": (f.name, f.getvalue(), "image/jpeg")}
                        upload_res = requests.post(
                            f"{API_BASE_URL}/taxonomy/upload", data=payload, files=files
                        )
                        if upload_res.status_code != 200:
                            failed_uploads += 1
                        elif upload_res.json().get("segmentation", {}).get("suspicious", False):
                            suspicious_uploads += 1
                        progress_bar.progress((idx + 1) / len(uploaded_files))
                    successful_uploads = len(uploaded_files) - failed_uploads
                    st.session_state["upload_feedback"] = {
                        "successful": successful_uploads,
                        "suspicious": suspicious_uploads,
                        "failed": failed_uploads,
                    }
                    st.session_state["upload_widget_version"] += 1
                    st.rerun()

    with tab_manage:
        try:
            recent_res = requests.get(
                f"{API_BASE_URL}/taxonomy/operations/recent",
                params={"limit": 20},
                timeout=5,
            )
            recent_operations = recent_res.json() if recent_res.status_code == 200 else []
        except requests.exceptions.RequestException:
            recent_operations = []

        with st.expander("最近图库操作记录", expanded=False):
            if recent_operations:
                recent_rows = []
                for operation in recent_operations:
                    taxon_name = " - ".join(
                        part for part in (
                            operation.get("species", ""),
                            operation.get("variant", ""),
                        ) if part
                    )
                    recent_rows.append({
                        "时间": operation.get("created_at", "").replace("T", " "),
                        "操作": operation.get("action_label", operation.get("action", "")),
                        "类群": taxon_name or "全库",
                        "图像ID": operation.get("image_id") or "-",
                        "数量": operation.get("item_count", 0),
                        "详情": operation.get("details", ""),
                    })
                st.dataframe(
                    pd.DataFrame(recent_rows),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("暂无已记录的图库操作。")

        try:
            records_res = requests.get(f"{API_BASE_URL}/taxonomy/records", timeout=10)
            records = records_res.json() if records_res.status_code == 200 else []
        except requests.exceptions.RequestException:
            records = []

        records = alphabetize_taxa(records)
        if records:
            record_by_label = {
                f"#{r['id']} · {r['species']} - {r['variant']} · {r['image_count']}张": r
                for r in records
            }
            selected_label = st.selectbox(
                "选择要查看或管理的类群",
                list(record_by_label),
                key="taxon_selector",
            )
            selected_record = record_by_label[selected_label]
            action_col_1, action_col_2 = st.columns(2)
            with action_col_1:
                if st.button("展开图像与分割结果", key="open_selected_taxon", width="stretch"):
                    st.session_state["selected_taxon"] = selected_record
                    st.session_state["taxon_image_page"] = 1
                    st.session_state[f"taxon_page_{selected_record['id']}"] = 1
                    st.rerun()
            with action_col_2:
                if st.button("删除所选类群", key="delete_selected_taxon", width="stretch"):
                    st.session_state["pending_delete_taxon"] = selected_record["id"]
                    st.rerun()
            if st.session_state.get("pending_delete_taxon") == selected_record["id"]:
                st.warning("删除操作将移除该类群的数据库记录并将关联图像移入归档备份。")
                confirm_col, cancel_col = st.columns(2)
                if confirm_col.button("确认删除类群", key="confirm_selected_taxon_delete"):
                    res = requests.delete(f"{API_BASE_URL}/taxonomy/delete/{selected_record['id']}")
                    if res.status_code == 200:
                        st.session_state.pop("pending_delete_taxon", None)
                        if st.session_state.get("selected_taxon", {}).get("id") == selected_record["id"]:
                            st.session_state.pop("selected_taxon", None)
                        st.success("已删除该类群及其关联图像。")
                        st.rerun()
                    else:
                        st.error(res.json().get("detail", "删除失败。"))
                if cancel_col.button("取消", key="cancel_selected_taxon_delete"):
                    st.session_state.pop("pending_delete_taxon", None)
                    st.rerun()
        else:
            st.info("图库中尚无已录入的类群记录。")

        selected_taxon = st.session_state.get("selected_taxon")
        if selected_taxon:
            st.divider()
            detail_title, detail_close = st.columns([5, 1])
            detail_title.subheader(
                f"{selected_taxon['species']} - {selected_taxon['variant']}"
            )
            if detail_close.button("收起列表", width="stretch"):
                st.session_state.pop("selected_taxon", None)
                st.session_state.pop("pending_delete_image", None)
                st.rerun()

            image_action_feedback = st.session_state.pop("image_action_feedback", None)
            if image_action_feedback:
                st.success(image_action_feedback)

            image_mode_col, image_sensitivity_col = st.columns(2)
            with image_mode_col:
                individual_mode_label = st.selectbox(
                    "单图重分割模式",
                    list(SEGMENTATION_MODES),
                    index=0,
                    key=f"individual_mode_{selected_taxon['id']}",
                )
            with image_sensitivity_col:
                individual_sensitivity = st.slider(
                    "单图重分割灵敏度",
                    0,
                    100,
                    70,
                    key=f"individual_sensitivity_{selected_taxon['id']}",
                )

            page_size = 8
            page_widget_key = f"taxon_page_{selected_taxon['id']}"
            requested_page = int(st.session_state.get(page_widget_key, 1))
            image_res = requests.get(
                f"{API_BASE_URL}/taxonomy/{selected_taxon['id']}/images",
                params={
                    "sensitivity": individual_sensitivity,
                    "page": requested_page,
                    "page_size": page_size,
                },
                timeout=30,
            )
            image_payload = image_res.json() if image_res.status_code == 200 else {}
            taxon_images = image_payload.get("items", [])
            total_images = image_payload.get("total", 0)
            total_pages = image_payload.get("total_pages", 1)
            current_page = image_payload.get("page", 1)
            if st.session_state.get(page_widget_key, 1) != current_page:
                st.session_state[page_widget_key] = current_page
            st.caption(f"共{total_images}张图像 · 第{current_page}/{total_pages}页")
            if total_pages > 1:
                if st.session_state.get(page_widget_key, 1) > total_pages:
                    st.session_state[page_widget_key] = total_pages
                st.number_input(
                    "图像页码",
                    min_value=1,
                    max_value=total_pages,
                    key=page_widget_key,
                )

            for image_record in taxon_images:
                image_id = image_record["id"]
                original_col, segmented_col, image_action_col = st.columns([1.4, 1.4, 1.1])
                original_col.image(
                    base64.b64decode(image_record["original_preview_base64"]),
                    caption=f"原图#{image_id}",
                    width=210,
                )
                segmented_col.image(
                    base64.b64decode(image_record["segmented_preview_base64"]),
                    caption="当前分割掩膜",
                    width=210,
                )
                metrics = image_record.get("metrics", {})
                image_action_col.metric(
                    "前景占比", f"{metrics.get('foreground_ratio', 0) * 100:.1f}%"
                )
                if metrics.get("suspicious"):
                    image_action_col.warning("疑似分割异常")

                if image_action_col.button(
                    "重新分割", key=f"single_resegment_{image_id}", width="stretch"
                ):
                    with st.spinner(f"正在重分割图像#{image_id}..."):
                        single_res = requests.post(
                            f"{API_BASE_URL}/taxonomy/images/{image_id}/resegment",
                            json={
                                "mode": SEGMENTATION_MODES[individual_mode_label],
                                "sensitivity": individual_sensitivity,
                            },
                        )
                    if single_res.status_code == 200:
                        st.session_state["image_action_feedback"] = (
                            f"图像#{image_id}已重新分割，原掩膜已备份。"
                        )
                        st.rerun()
                    else:
                        image_action_col.error(single_res.json().get("detail", "重分割失败。"))

                if image_action_col.button(
                    "删除图像", key=f"request_delete_image_{image_id}", width="stretch"
                ):
                    st.session_state["pending_delete_image"] = image_id
                    st.rerun()

                if st.session_state.get("pending_delete_image") == image_id:
                    confirm_col, cancel_col = image_action_col.columns(2)
                    if confirm_col.button("确认", key=f"confirm_delete_image_{image_id}"):
                        delete_res = requests.delete(
                            f"{API_BASE_URL}/taxonomy/images/{image_id}"
                        )
                        if delete_res.status_code == 200:
                            st.session_state.pop("pending_delete_image", None)
                            st.session_state["image_action_feedback"] = (
                                f"图像#{image_id}已删除并归档。"
                            )
                            st.rerun()
                        else:
                            image_action_col.error(delete_res.json().get("detail", "删除失败。"))
                    if cancel_col.button("取消", key=f"cancel_delete_image_{image_id}"):
                        st.session_state.pop("pending_delete_image", None)
                        st.rerun()

                st.divider()

        st.divider()
        st.subheader("分割参数预览与批量重分割")
        col_mode, col_scope = st.columns(2)
        with col_mode:
            resegmentation_label = st.selectbox(
                "批量重分割模式", list(SEGMENTATION_MODES), index=0, key="resegmentation_mode"
            )
            resegmentation_sensitivity = st.slider(
                "批量重分割灵敏度", 0, 100, 70, key="resegmentation_sensitivity"
            )
        with col_scope:
            scope_label = st.selectbox(
                "处理范围", ["仅修复疑似异常图像", "全库图像重新分割"], index=0
            )
            backup_existing = st.checkbox("执行前自动备份原分割掩膜", value=True)

        preview_file = st.file_uploader(
            "上传测试图像预览分割效果", type=["png", "jpg", "jpeg"], key="segmentation_preview"
        )
        if preview_file and st.button("预览当前分割参数", width="stretch"):
            with st.spinner("正在生成分割预览..."):
                preview_res = requests.post(
                    f"{API_BASE_URL}/taxonomy/segment-preview",
                    data={
                        "segmentation_mode": SEGMENTATION_MODES[resegmentation_label],
                        "segmentation_sensitivity": resegmentation_sensitivity,
                    },
                    files={
                        "file": (
                            preview_file.name,
                            preview_file.getvalue(),
                            "image/jpeg",
                        )
                    },
                )
            if preview_res.status_code == 200:
                preview = preview_res.json()
                preview_col_original, preview_col_mask, _ = st.columns([1.0, 1.0, 0.5])
                preview_col_original.image(preview_file, caption="原图", width=240)
                preview_col_mask.image(
                    base64.b64decode(preview["preview_base64"]),
                    caption="棋盘背景分割预览",
                    width=240,
                )
                metrics = preview.get("metrics", {})
                metric_col1, metric_col2, metric_col3 = st.columns(3)
                metric_col1.metric("前景占比", f"{metrics.get('foreground_ratio', 0) * 100:.2f}%")
                metric_col2.metric(
                    "中心前景占比", f"{metrics.get('center_foreground_ratio', 0) * 100:.2f}%"
                )
                metric_col3.metric("触发宽容恢复", "是" if metrics.get("recovery_used") else "否")
                if metrics.get("suspicious"):
                    st.warning("当前参数下分割结果仍被标记为疑似异常。")
            else:
                st.error(preview_res.json().get("detail", "预览失败。"))

        try:
            segmentation_status = requests.get(
                f"{API_BASE_URL}/taxonomy/resegment/status", timeout=5
            ).json()
        except requests.exceptions.RequestException:
            segmentation_status = {"is_running": False, "status": "unavailable"}

        segmentation_running = segmentation_status.get("is_running", False)
        ckpt_available = bool(segmentation_status.get("checkpoint_available", False))
        ckpt_info = segmentation_status.get("checkpoint_info") or {}

        if segmentation_running:
            current = segmentation_status.get("current", 0)
            total = segmentation_status.get("total", 0)
            st.progress(
                min(1.0, current / max(total, 1)),
                text=f"进度{current}/{total}",
            )
            st.info(segmentation_status.get("message", "重分割任务运行中..."))
            if st.button("停止重分割并保存断点", width="stretch"):
                stop_res = requests.post(f"{API_BASE_URL}/taxonomy/resegment/stop")
                if stop_res.status_code == 200:
                    st.warning(stop_res.json().get("message", "已发送停止信号。"))
                    time.sleep(1)
                    st.rerun()
                elif stop_res.status_code == 404:
                    st.warning(
                        "当前运行中的后端仍是更新前的旧进程。请直接在启动终端按Ctrl+C重启服务；"
                        "已分割完成的图像均已保存在磁盘，重启后可点击“从上次断点继续重分割”直接跳过已完成部分并提速运行。"
                    )
                else:
                    st.error(stop_res.text)
            time.sleep(2)
            st.rerun()
        elif segmentation_status.get("status") == "stopped":
            st.warning(segmentation_status.get("message", "重分割已暂停并保存断点。"))
        elif segmentation_status.get("status") == "completed":
            st.success(segmentation_status.get("message"))
            if segmentation_status.get("backup_path"):
                st.code(segmentation_status["backup_path"])
                confirm_restore = st.checkbox("确认恢复本次重分割前的备份掩膜")
                if st.button(
                    "恢复备份分割掩膜",
                    width="stretch",
                    disabled=not confirm_restore,
                ):
                    restore_res = requests.post(
                        f"{API_BASE_URL}/taxonomy/resegment/restore",
                        json={"backup_path": segmentation_status["backup_path"]},
                    )
                    if restore_res.status_code == 200:
                        st.success(restore_res.json().get("message"))
                    else:
                        st.error(restore_res.json().get("detail", "恢复失败。"))
        elif segmentation_status.get("status") == "failed":
            st.error(segmentation_status.get("message", "重分割失败。"))

        if (not segmentation_running) and ckpt_available:
            done_n = ckpt_info.get("completed_count", 0)
            tot_n = ckpt_info.get("total_count", 0)
            rem_n = ckpt_info.get("remaining_count", 0)
            st.info(
                f"检测到未完成的重分割进度：已完成{done_n}/{tot_n}张，剩余{rem_n}张待处理。"
                "继续重分割将自动跳过已完成图像并沿用原备份目录。"
            )
            if ckpt_info.get("backup_path"):
                st.caption(f"关联备份目录：{ckpt_info['backup_path']}")
            resume_col, fresh_col = st.columns(2)
            if resume_col.button(
                "从上次断点继续重分割",
                width="stretch",
                type="primary",
            ):
                resegmentation_res = requests.post(
                    f"{API_BASE_URL}/taxonomy/resegment",
                    json={
                        "mode": SEGMENTATION_MODES[resegmentation_label],
                        "sensitivity": resegmentation_sensitivity,
                        "scope": "suspicious" if scope_label == "仅修复疑似异常图像" else "all",
                        "backup_existing": backup_existing,
                        "resume": True,
                    },
                )
                if resegmentation_res.status_code == 200:
                    st.info(resegmentation_res.json().get("message"))
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error(resegmentation_res.json().get("detail", "断点恢复启动失败。"))
            if fresh_col.button(
                "从头重新开始批量重分割",
                width="stretch",
            ):
                resegmentation_res = requests.post(
                    f"{API_BASE_URL}/taxonomy/resegment",
                    json={
                        "mode": SEGMENTATION_MODES[resegmentation_label],
                        "sensitivity": resegmentation_sensitivity,
                        "scope": "suspicious" if scope_label == "仅修复疑似异常图像" else "all",
                        "backup_existing": backup_existing,
                        "resume": False,
                    },
                )
                if resegmentation_res.status_code == 200:
                    st.info(resegmentation_res.json().get("message"))
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error(resegmentation_res.json().get("detail", "任务启动失败。"))
        elif not segmentation_running:
            if st.button(
                "启动批量重分割",
                width="stretch",
                type="primary",
            ):
                resegmentation_res = requests.post(
                    f"{API_BASE_URL}/taxonomy/resegment",
                    json={
                        "mode": SEGMENTATION_MODES[resegmentation_label],
                        "sensitivity": resegmentation_sensitivity,
                        "scope": "suspicious" if scope_label == "仅修复疑似异常图像" else "all",
                        "backup_existing": backup_existing,
                        "resume": False,
                    },
                )
                if resegmentation_res.status_code == 200:
                    st.info(resegmentation_res.json().get("message"))
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error(resegmentation_res.json().get("detail", "任务启动失败。"))


# ==========================================
# 3. 表型模型训练
# ==========================================
elif mode == "表型模型训练":
    st.header("对比表型模型训练")
    st.caption("采用392px前景裁剪、DINOv2自监督主干与步幅4/8微距卷积旁路，联合训练192维三段式表型嵌入。")

    try:
        status_res = requests.get(f"{API_BASE_URL}/train/status", timeout=5).json()
    except requests.exceptions.RequestException:
        st.error("无法连接后端服务，请检查后端是否已启动。")
        st.stop()

    is_running = status_res.get("is_training", False)
    model_weights_loaded = status_res.get("model_weights_loaded", False)
    checkpoint_available = status_res.get("checkpoint_available", False)
    if (not is_running) and (not model_weights_loaded) and status_res.get("message"):
        st.info(status_res["message"])

    with st.expander("训练参数设置", expanded=True):
        col_ep, col_st = st.columns(2)
        with col_ep:
            target_epochs = st.number_input(
                "训练总轮数",
                min_value=1,
                max_value=1000,
                value=120,
                help="DINOv2前8层冻结微调收敛较快，通常100至150轮即可充分收敛；轮数过高反而容易在小样本类群上过拟合。",
                disabled=is_running,
            )
            p_classes = st.number_input(
                "每批次抽样类群数(P)", min_value=2, max_value=128, value=16, disabled=is_running
            )
            k_instances = st.number_input(
                "每类群抽样图像数(K)", min_value=2, max_value=16, value=4, disabled=is_running
            )
        with col_st:
            alpha = st.slider(
                "同物种异变种负样本松弛系数(α)",
                0.0,
                0.5,
                0.0,
                step=0.01,
                help=(
                    "设为0.0时不引入物种级分类先验，仅按变种标签执行对比学习，保留物种内部的非凸分布结构；"
                    "大于0时适度降低同物种不同变种间的负样本排斥权重。"
                ),
                disabled=is_running,
            )
            if model_weights_loaded:
                training_start_options = [
                    "从头重新训练（自动备份原模型与数据库）",
                    "基于当前权重继续微调",
                ]
                if checkpoint_available:
                    training_start_options.append("从最近断点续训")
            elif checkpoint_available:
                training_start_options = [
                    "从最近断点续训",
                    "从预训练骨干初始化训练",
                ]
            else:
                training_start_options = ["从预训练骨干初始化训练"]
            training_start = st.radio(
                "训练起点",
                training_start_options,
                horizontal=True,
                disabled=is_running,
            )
            resume_ckpt = training_start == "从最近断点续训"
            reset_model = training_start == "从头重新训练（自动备份原模型与数据库）"
            quality_aware = st.checkbox(
                "启用类群内分割质量加权", value=True, disabled=is_running
            )
            st.caption(f"双视角合并后的单步前向批次大小：{p_classes * k_instances * 2}")

        col_poly1, col_poly2 = st.columns(2)
        with col_poly1:
            polymorphic_tau = st.slider(
                "变种内多态松弛温度(τ_poly)",
                0.0,
                0.40,
                0.15,
                step=0.01,
                help=(
                    "大于0时不预设固定模态数，仅拉近同变种内的局部近邻同型植株，避免把多态变种强压为单点；"
                    "紧凑单态类群仍会自动聚成单簇。设为0.0则退回传统的同变种均匀拉近。"
                ),
                disabled=is_running,
            )
        with col_poly2:
            neighbor_fraction = st.slider(
                "批次内近邻难例类群占比",
                0.0,
                0.50,
                0.35,
                step=0.05,
                help=(
                    "默认保留65%全库均匀随机类群维持全局几何稳定，其余35%配入易混近邻类群温和提升区分度。"
                ),
                disabled=is_running,
            )

        col_attn, col_proto = st.columns(2)
        with col_attn:
            lambda_orth = st.slider(
                "注意力头正交约束权重", 0.0, 0.10, 0.02, step=0.005, disabled=is_running
            )
            lambda_entropy = st.slider(
                "注意力面积熵约束权重", 0.0, 0.20, 0.05, step=0.01, disabled=is_running
            )
        with col_proto:
            target_attention_entropy = st.slider(
                "目标注意力前景覆盖比例", 0.20, 0.90, 0.55, step=0.05, disabled=is_running
            )
            prototypes_per_taxon = st.number_input(
                "每类群子原型数（0表示自适应1至10个）",
                min_value=0,
                max_value=12,
                value=0,
                disabled=is_running,
            )

    col_start, col_stop = st.columns(2)
    with col_start:
        if st.button("开始训练", width="stretch", type="primary", disabled=is_running):
            payload = {
                "epochs": target_epochs,
                "alpha": alpha,
                "p_classes": p_classes,
                "k_instances": k_instances,
                "resume": resume_ckpt,
                "reset_model": reset_model,
                "max_lambda_orth": lambda_orth,
                "lambda_tv": 0.05,
                "lambda_entropy": lambda_entropy,
                "target_attention_entropy": target_attention_entropy,
                "prototypes_per_taxon": prototypes_per_taxon,
                "quality_aware": quality_aware,
                "polymorphic_tau": polymorphic_tau,
                "neighbor_fraction": neighbor_fraction,
            }
            res = requests.post(f"{API_BASE_URL}/train/start", json=payload)
            if res.status_code == 200:
                st.success("训练任务已启动。")
                time.sleep(1)
                st.rerun()
            else:
                st.error(res.json().get("detail", "启动失败。"))

    with col_stop:
        if st.button("停止当前训练", width="stretch", disabled=not is_running):
            res = requests.post(f"{API_BASE_URL}/train/stop")
            st.warning(res.json().get("message"))
            time.sleep(1)
            st.rerun()

    st.divider()
    if status_res["status"] == "running":
        current = status_res["current_epoch"]
        total = status_res["total_epochs"]
        loss = status_res["loss"]

        st.progress(current / max(1, total), text=f"第{current}/{total}轮")
        st.caption(status_res.get("message", "模型训练进行中..."))
        component_col0, component_col1, component_col2, component_col3 = st.columns(4)
        component_col0.metric("总损失", f"{loss:.4f}")
        component_col1.metric("对比度量损失", f"{status_res.get('metric_loss', loss):.4f}")
        component_col2.metric("当前α", f"{status_res.get('alpha', 0.0):.4f}")
        component_col3.metric("平均质量权重", f"{status_res.get('mean_quality_weight', 1.0):.3f}")
        quality_summary = status_res.get("quality_summary", {})
        if quality_summary.get("enabled"):
            st.caption(
                f"分割质量加权已启用：疑似异常{quality_summary.get('suspicious_count', 0)}张，"
                f"平均质量评分{quality_summary.get('mean_score', 0.0):.3f}"
            )
        time.sleep(2)
        st.rerun()
    elif status_res["status"] == "completed":
        st.success("模型训练已完成，类群多原型已更新。")
    elif status_res["status"] == "failed":
        st.error(f"训练异常终止：{status_res.get('message', '未知错误')}")
    elif status_res["status"] == "queued":
        st.info(status_res.get("message", "训练任务准备中..."))
        time.sleep(1)
        st.rerun()
    elif status_res["status"] == "stopped":
        st.warning(status_res.get("message", "训练已停止并保存断点。"))


# ==========================================
# 4. 单株检索与归因
# ==========================================
elif mode == "单株检索与归因":
    st.header("单株表型检索与对比归因")
    st.caption("上传单株图像后，可执行原型相似度检索、对比差分与流形截面投影，或查看四头注意力响应。")

    up_col, param_col = st.columns([1.25, 1.0])
    with up_col:
        query_file = st.file_uploader(
            "上传待分析植株图像",
            type=["jpg", "png", "jpeg"],
            key="unified_single_plant_upload",
        )
    with param_col:
        single_seg_label = st.selectbox(
            "背景分割模式", list(SEGMENTATION_MODES), index=0, key="unified_seg_mode"
        )
        single_seg_sens = st.slider(
            "背景分割灵敏度", 0, 100, 70, key="unified_seg_sens"
        )

    if query_file is not None:
        query_sig = f"{query_file.name}:{len(query_file.getvalue())}:{single_seg_label}:{single_seg_sens}"
        if st.session_state.get("last_query_sig") != query_sig:
            st.session_state["last_query_sig"] = query_sig
            st.session_state.pop("last_open_set_pred", None)
            st.session_state.pop("last_manifold_explain", None)
            st.session_state.pop("last_legacy_decode_png", None)

    try:
        decode_taxa_res = requests.get(f"{API_BASE_URL}/taxonomy/list", timeout=10)
        decode_taxa = (
            alphabetize_taxa(decode_taxa_res.json())
            if decode_taxa_res.status_code == 200
            else []
        )
    except requests.exceptions.RequestException:
        decode_taxa = []

    tab_search, tab_explain, tab_attn = st.tabs([
        "相似度检索",
        "对比归因与流形投影",
        "四头注意力分布",
    ])

    with tab_search:
        rejection_threshold = st.slider(
            "未知类群余弦拒绝阈值", -1.0, 1.0, 0.55, step=0.01
        )
        if query_file is None:
            st.info("请先在上方上传待分析的植株图像。")
        else:
            if st.button("运行相似度检索", width="stretch", type="primary"):
                files = {"file": (query_file.name, query_file.getvalue(), "image/jpeg")}
                with st.spinner("正在执行背景分割与子原型余弦比对..."):
                    try:
                        res = requests.post(
                            f"{API_BASE_URL}/inference/predict",
                            files=files,
                            data={
                                "rejection_threshold": rejection_threshold,
                                "segmentation_mode": SEGMENTATION_MODES[single_seg_label],
                                "segmentation_sensitivity": single_seg_sens,
                            },
                            timeout=60,
                        )
                    except requests.exceptions.RequestException as exc:
                        st.error(f"后端服务未响应：{exc}")
                    else:
                        if res.status_code == 200:
                            st.session_state["last_open_set_pred"] = res.json()
                        elif res.status_code == 503:
                            st.warning("GPU正在执行训练或重分割任务，请稍后再试。")
                        elif res.status_code == 404:
                            st.error("数据库中尚无可用类群原型，请先完成模型训练。")
                        else:
                            st.error(f"检索请求失败：{res.text}")

            pred_data = st.session_state.get("last_open_set_pred")
            if pred_data is None:
                st.image(query_file, caption="待分析原图", width=220)
            else:
                img_c1, img_c2, _ = st.columns([1.0, 1.0, 1.4])
                img_c1.image(query_file, caption="待分析原图", width=220)
                seg_b64 = pred_data.get("segmented_image_base64", "")
                if seg_b64:
                    img_c2.image(
                        base64.b64decode(seg_b64),
                        caption="去背景前景图",
                        width=220,
                    )

                if pred_data.get("is_unknown", False):
                    st.warning(
                        f"最高余弦相似度{pred_data.get('top_similarity', 0.0):.4f}"
                        f"低于设定阈值{pred_data.get('rejection_threshold', rejection_threshold):.2f}，"
                        "当前图库中可能未收录对应类群。"
                    )

                if pred_data.get("component_conflict") and pred_data.get("component_conflict_note"):
                    st.info(pred_data["component_conflict_note"])

                predictions = pred_data.get("predictions", [])
                if predictions:
                    st.subheader("前5位近邻类群")
                    if "gestalt_cosine" in predictions[0]:
                        df_pred = pd.DataFrame(predictions)[[
                            "label",
                            "confidence",
                            "gestalt_cosine",
                            "micro_cosine",
                            "outer_cosine",
                            "prototype",
                        ]]
                        df_pred.index = df_pred.index + 1
                        df_pred.columns = [
                            "候选类群",
                            "综合复核得分",
                            "整体株型",
                            "叶缘与窗纹",
                            "外圈成熟叶",
                            "匹配子原型编号",
                        ]
                        st.dataframe(
                            df_pred.style.format({
                                "综合复核得分": "{:.4f}",
                                "整体株型": "{:.4f}",
                                "叶缘与窗纹": "{:.4f}",
                                "外圈成熟叶": "{:.4f}",
                            }),
                            width="stretch",
                        )
                    else:
                        df_pred = pd.DataFrame(predictions)[["label", "confidence", "prototype"]]
                        df_pred.index = df_pred.index + 1
                        df_pred.columns = ["候选类群", "余弦相似度", "匹配子原型编号"]
                        st.dataframe(
                            df_pred.style.format({"余弦相似度": "{:.4f}"}),
                            width="stretch",
                        )

    with tab_explain:
        cmp_options = [(-1, "自动对比次选近邻类群")] + [
            (int(t["id"]), f"{t['species']} ({t['variant'] or '原变种'})")
            for t in decode_taxa
        ]
        selected_cmp = st.selectbox(
            "选择对比参照类群B",
            cmp_options,
            format_func=lambda item: item[1],
            index=0,
        )
        if query_file is None:
            st.info("请先在上方上传待分析的植株图像。")
        else:
            if st.session_state.get("last_manifold_explain") is None:
                st.image(query_file, caption="待分析原图", width=210)
            if st.button("运行对比归因与流形投影", width="stretch", type="primary"):
                files = {"file": (query_file.name, query_file.getvalue(), "image/jpeg")}
                with st.spinner("正在计算28x28与49x49双路反事实归因、代表株局部比对与流形截面投影..."):
                    try:
                        exp_res = requests.post(
                            f"{API_BASE_URL}/inference/manifold_explain",
                            files=files,
                            data={
                                "segmentation_mode": SEGMENTATION_MODES[single_seg_label],
                                "segmentation_sensitivity": single_seg_sens,
                                "compare_tax_id": selected_cmp[0],
                            },
                            timeout=180,
                        )
                    except requests.exceptions.RequestException as exc:
                        st.error(f"请求失败：{exc}")
                    else:
                        if exp_res.status_code == 200:
                            st.session_state["last_manifold_explain"] = exp_res.json()
                        else:
                            try:
                                detail = exp_res.json().get("detail", exp_res.text)
                            except ValueError:
                                detail = exp_res.text
                            st.error(f"归因计算失败（若刚更新后端代码请重启服务）：{detail}")

            rep = st.session_state.get("last_manifold_explain")
            if rep:
                gallery_pos = rep.get("gallery_position", "图库相对几何定位")
                gallery_pct = rep.get(
                    "gallery_density_percentile",
                    rep.get("wild_density_percentile", 0.0),
                )
                chord_pair = rep.get("best_chord_pair", ["", ""])
                chord_ratio = rep.get("best_chord_mix_ratio", 0.5)
                chord_gain = rep.get("best_chord_gain", 0.0)

                c1, c2, c3, c4 = st.columns(4)
                if "top1_gestalt_cosine" in rep:
                    top1_subtext = (
                        f"综合得分{rep['top1_cosine']:.3f}（株型{rep['top1_gestalt_cosine']:.3f} / "
                        f"叶缘窗纹{rep['top1_micro_cosine']:.3f} / 外圈老叶{rep['top1_outer_cosine']:.3f}）· "
                        f"类内距离{rep['intra_taxon_distance']:.3f}"
                    )
                else:
                    top1_subtext = (
                        f"余弦相似度{rep['top1_cosine']:.3f} · 类内距离{rep['intra_taxon_distance']:.3f}"
                        f"（P90半径{rep['taxon_p90_radius']:.3f}）"
                    )
                render_result_card(
                    c1,
                    "首选匹配类群",
                    rep["top1_label"],
                    top1_subtext,
                )
                render_result_card(
                    c2,
                    "对比参照类群",
                    rep["compare_label"],
                    f"余弦相似度{rep['compare_cosine']:.3f} · 关键局部相似度{rep['patch_match_cosine']:.3f}",
                )
                chord_note = (
                    f"图库密度分位{gallery_pct:.1f}% · 双原型弦增益{chord_gain:+.3f}"
                )
                render_result_card(
                    c3,
                    "图库几何位置",
                    gallery_pos,
                    chord_note,
                )
                render_result_card(
                    c4,
                    "整体形态耦合残差",
                    f"{rep['holistic_gestalt_residual_pct']:.1f}%",
                    f"6项单项指标线性解释{rep['explicit_traits_explained_pct']:.1f}%",
                )

                if rep.get("component_conflict") and rep.get("component_conflict_note"):
                    st.info(rep["component_conflict_note"])

                if chord_pair[0] and chord_pair[1] and chord_gain > 0.01:
                    w1 = round((1.0 - chord_ratio) * 100)
                    w2 = 100 - w1
                    st.caption(
                        f"最近双原型球面弦：{chord_pair[0]}（{w1}%）与{chord_pair[1]}（{w2}%），"
                        f"弦拟合较单原型的余弦增益为{chord_gain:+.3f}。"
                    )

                st.caption(
                    "说明：图库几何位置与密度分位仅反映待测图像与当前图库已收录照片的相对距离。"
                    "既有图库受限于采集产地、栽培环境与拍摄偏好，难以覆盖野外居群的全部个体变异，"
                    "因此落入包络外侧或双原型弦区间不能作为判定野生原始株或园艺选育杂交株的依据。"
                )

                fig_bytes = base64.b64decode(rep["figure_png_b64"])
                st.image(
                    fig_bytes,
                    caption="单株四联归因图：1.对比差分归因 · 2.关键局部比对 · 3.二维流形截面投影 · 4.单项形态指标对照",
                    width="stretch",
                )

                col_cand, col_trait = st.columns([1.0, 1.35])
                with col_cand:
                    st.markdown("**前5位近邻候选原型**")
                    top5_cands = rep["top5_candidates"]
                    if top5_cands and "gestalt_cosine" in top5_cands[0]:
                        cand_df = pd.DataFrame(top5_cands)[[
                            "label",
                            "cosine",
                            "gestalt_cosine",
                            "micro_cosine",
                            "outer_cosine",
                        ]]
                        cand_df.columns = ["候选类群", "综合得分", "整体株型", "叶缘与窗纹", "外圈老叶"]
                        st.dataframe(
                            cand_df.style.format({
                                "综合得分": "{:.4f}",
                                "整体株型": "{:.4f}",
                                "叶缘与窗纹": "{:.4f}",
                                "外圈老叶": "{:.4f}",
                            }),
                            width="stretch",
                            hide_index=True,
                        )
                    else:
                        cand_df = pd.DataFrame(top5_cands)[["label", "cosine"]]
                        cand_df.columns = ["候选类群", "余弦相似度"]
                        st.dataframe(
                            cand_df.style.format({"余弦相似度": "{:.4f}"}),
                            width="stretch",
                            hide_index=True,
                        )
                with col_trait:
                    st.markdown("**6项单项形态指标对照（图库标准化Z值）**")
                    t_df = pd.DataFrame(rep["trait_breakdown"])
                    t_df["首选类群四分位区间"] = t_df["top1_iqr"].apply(
                        lambda x: f"[{x[0]:+.2f}, {x[1]:+.2f}]"
                    )
                    t_df = t_df[["trait", "plant_z", "首选类群四分位区间", "compare_median_z"]]
                    t_df.columns = [
                        "形态指标",
                        "待测样本Z值",
                        "首选类群四分位区间",
                        "对比类群中位数Z值",
                    ]
                    st.dataframe(t_df, width="stretch", hide_index=True)

    with tab_attn:
        st.caption("展示模型内部4个门控空间注意力头在去背景前景上的权重响应及各自门控系数。")
        if query_file is None:
            st.info("请先在上方上传待分析的植株图像。")
        else:
            if st.session_state.get("last_legacy_decode_png") is None:
                st.image(query_file, caption="待分析原图", width=210)
            if st.button("生成四头门控注意力图", width="stretch"):
                files = {"file": (query_file.name, query_file.getvalue(), "image/jpeg")}
                with st.spinner("正在提取四头空间注意力掩膜..."):
                    dec_res = requests.post(
                        f"{API_BASE_URL}/inference/decode",
                        files=files,
                        data={
                            "segmentation_mode": SEGMENTATION_MODES[single_seg_label],
                            "segmentation_sensitivity": single_seg_sens,
                        },
                        timeout=60,
                    )
                if dec_res.status_code == 200:
                    st.session_state["last_legacy_decode_png"] = dec_res.content
                else:
                    st.error(dec_res.json().get("detail", "生成失败。"))

            attn_png = st.session_state.get("last_legacy_decode_png")
            if attn_png:
                st.image(
                    attn_png,
                    caption="四头门控空间注意力分布（数值为各头Sigmoid门控权重）",
                    width="stretch",
                )


# ==========================================
# 5. 类群模式与流形结构
# ==========================================
elif mode == "类群模式与流形结构":
    st.header("类群表型模式与流形结构")
    st.caption("基于当前模型与图库检验类群间表型相似网络、物种内部非凸弦空洞及变种多模式分布。表型距离不等同于系统发育亲缘关系。")

    try:
        taxon_records_res = requests.get(f"{API_BASE_URL}/taxonomy/records", timeout=10)
        taxon_records = (
            alphabetize_taxa(taxon_records_res.json())
            if taxon_records_res.status_code == 200
            else []
        )
    except requests.exceptions.RequestException as exc:
        st.error(f"无法读取类群目录：{exc}")
        taxon_records = []

    tab_net, tab_nonconvex, tab_modes = st.tabs([
        "相似网络与聚类树",
        "物种非凸性与测地路径",
        "单类群模式与双类群比较",
    ])

    with tab_net:
        if not taxon_records:
            st.info("请先导入类群与图像。")
        else:
            relationship_view = st.radio(
                "视图选择",
                ["表型相似网络", "层次聚类树"],
                horizontal=True,
                key="phenotype_relationship_view",
            )
            if relationship_view == "层次聚类树":
                dendro_modes = {
                    "主干宏观特征树（推荐，保留大类群形态层次）": "backbone",
                    "流形测地距离树（按局部近邻过渡链累加距离）": "geodesic",
                    "判别投影余弦树（192维末端正交展开空间）": "projector",
                }
                mode_col, btn_col = st.columns([2.2, 1.0])
                with mode_col:
                    selected_dendro_label = st.selectbox(
                        "聚类度量空间",
                        list(dendro_modes),
                        index=0,
                        key="dendrogram_metric_selector",
                    )
                selected_dendro_metric = dendro_modes[selected_dendro_label]
                cache_key = f"phenotype_dendrogram_{selected_dendro_metric}"
                with btn_col:
                    st.write("")
                    refresh_tree = st.button("生成或刷新层次聚类树", width="stretch")

                if refresh_tree or cache_key not in st.session_state:
                    spinner_msg = (
                        "正在提取DINOv2与微距主干宏观特征并构建聚类树（首次约需50秒，后续自动缓存）..."
                        if selected_dendro_metric == "backbone"
                        else "正在计算类群距离矩阵并构建平均连接层次聚类树..."
                    )
                    with st.spinner(spinner_msg):
                        try:
                            dendrogram_res = requests.get(
                                f"{API_BASE_URL}/evolution/dendrogram",
                                params={"metric": selected_dendro_metric},
                                timeout=240,
                            )
                        except requests.exceptions.RequestException as exc:
                            st.error(f"聚类树请求失败：{exc}")
                        else:
                            if dendrogram_res.status_code == 200:
                                actual_metric = dendrogram_res.headers.get("X-Dendrogram-Metric", "")
                                if not actual_metric and selected_dendro_metric != "projector":
                                    st.warning(
                                        "当前运行中的后端服务尚未加载新版聚类树接口，仍返回旧版192维投影树；"
                                        "请在终端按Ctrl+C重启一次run_haworthia.py后再点击右侧按钮刷新。"
                                    )
                                else:
                                    st.session_state[cache_key] = dendrogram_res.content
                            else:
                                try:
                                    detail = dendrogram_res.json().get("detail", "聚类树生成失败。")
                                except ValueError:
                                    detail = "聚类树生成失败。"
                                st.warning(detail)
                if st.session_state.get(cache_key):
                    st.image(
                        st.session_state[cache_key],
                        caption=f"层次聚类树 · {selected_dendro_label}",
                        width="stretch",
                    )
                    st.caption(
                        "注：主干宏观特征树反映进入判别投影头之前的整体视觉层次；流形测地距离树反映局部近邻过渡链；"
                        "判别投影余弦树反映等角正交展开后的细粒度分类空间。三者均表征表型相似度，不等同于系统发育演化树。"
                    )
            else:
                network_col, network_action_col = st.columns([2, 1])
                with network_col:
                    network_k = st.slider(
                        "每节点保留近邻边数(k)", 1, 5, 2, key="phenotype_network_k"
                    )
                with network_action_col:
                    refresh_network = st.button("生成或刷新网络", width="stretch")
                if (
                    refresh_network
                    or "phenotype_network" not in st.session_state
                    or not st.session_state.get("phenotype_network", {}).get("nodes")
                ):
                    with st.spinner("正在根据类群原型相似度计算二维网络布局..."):
                        network_res = requests.get(
                            f"{API_BASE_URL}/evolution/network",
                            params={"k": network_k},
                            timeout=180,
                        )
                    if network_res.status_code == 200:
                        st.session_state["phenotype_network"] = network_res.json()
                    else:
                        st.error(network_res.json().get("detail", "网络生成失败。"))

                network_data = st.session_state.get("phenotype_network")
                if network_data:
                    network_metrics = st.columns(3)
                    network_metrics[0].metric("类群节点数", network_data.get("node_count", 0))
                    network_metrics[1].metric("近邻边总数", network_data.get("edge_count", 0))
                    network_metrics[2].metric(
                        "跨物种近邻边",
                        sum(edge.get("cross_species", False) for edge in network_data.get("edges", [])),
                    )
                    render_interactive_network(network_data)
                    st.caption(network_data.get("interpretation", "网络连线仅表示表型余弦近邻关系。"))
                    if network_data.get("k") != network_k:
                        st.info(f"当前网络图按每节点{network_data.get('k')}条近邻边绘制，点击“生成或刷新网络”应用新参数。")

                    with st.expander("查看静态网络导出图", expanded=False):
                        st.image(
                            base64.b64decode(network_data["image_base64"]),
                            caption=f"{network_data['node_count']}个节点，{network_data['edge_count']}条近邻边",
                            width="stretch",
                        )

                    st.markdown("**单类群近邻列表**")
                    network_nodes = sorted(
                        network_data.get("nodes", []),
                        key=lambda row: row["label"].casefold(),
                    )
                    if network_nodes:
                        node_by_label = {node["label"]: node for node in network_nodes}
                        relationship_label = st.selectbox(
                            "选择类群查看近邻对象",
                            list(node_by_label),
                            key="network_relationship_taxon",
                        )
                        relationship_node = node_by_label[relationship_label]
                        relation_filter_col, relation_count_col = st.columns(2)
                        with relation_filter_col:
                            relationship_scope = st.radio(
                                "筛选范围",
                                ["全部", "仅跨物种", "仅同物种"],
                                horizontal=True,
                                key="network_relationship_scope",
                            )
                        with relation_count_col:
                            relationship_count = st.slider(
                                "显示条数", 3, 12, 8, key="network_relationship_count"
                            )

                        selected_relationships = [
                            row for row in network_data.get("relationships", [])
                            if row["source_tax_id"] == relationship_node["tax_id"]
                        ]
                        if relationship_scope == "仅跨物种":
                            selected_relationships = [
                                row for row in selected_relationships if not row["same_species"]
                            ]
                        elif relationship_scope == "仅同物种":
                            selected_relationships = [
                                row for row in selected_relationships if row["same_species"]
                            ]
                        selected_relationships = selected_relationships[:relationship_count]

                        if selected_relationships:
                            selected_df = pd.DataFrame(selected_relationships).rename(columns={
                                "rank": "排名",
                                "target_tax_id": "近邻ID",
                                "target_label": "近邻类群",
                                "relationship": "关系类型",
                                "similarity": "余弦相似度",
                                "mutual_neighbor": "互为近邻",
                                "edge_in_network": "在图中连边",
                                "target_image_count": "对方图像数",
                            })
                            st.dataframe(
                                selected_df[[
                                    "排名", "近邻ID", "近邻类群", "关系类型", "余弦相似度",
                                    "互为近邻", "在图中连边", "对方图像数",
                                ]].style.format({"余弦相似度": "{:.4f}"}),
                                width="stretch",
                                hide_index=True,
                            )
                        else:
                            st.info("当前筛选范围内没有近邻记录。")

                    with st.expander("查看全库近邻关系总表", expanded=False):
                        full_relation_scope = st.radio(
                            "总表筛选",
                            ["全部关系", "跨物种关系", "互为近邻"],
                            horizontal=True,
                            key="full_relationship_scope",
                        )
                        full_relationships = network_data.get("relationships", [])
                        if full_relation_scope == "跨物种关系":
                            full_relationships = [
                                row for row in full_relationships if not row["same_species"]
                            ]
                        elif full_relation_scope == "互为近邻":
                            full_relationships = [
                                row for row in full_relationships if row["mutual_neighbor"]
                            ]
                        full_df = pd.DataFrame(full_relationships).rename(columns={
                            "source_tax_id": "来源ID",
                            "source_label": "来源类群",
                            "rank": "近邻排名",
                            "target_tax_id": "目标ID",
                            "target_label": "目标类群",
                            "relationship": "关系类型",
                            "similarity": "余弦相似度",
                            "mutual_neighbor": "互为近邻",
                            "target_image_count": "目标图像数",
                        })
                        if not full_df.empty:
                            st.dataframe(
                                full_df[[
                                    "来源ID", "来源类群", "近邻排名", "目标ID", "目标类群",
                                    "关系类型", "余弦相似度", "互为近邻", "目标图像数",
                                ]].style.format({"余弦相似度": "{:.4f}"}),
                                width="stretch",
                                hide_index=True,
                                height=380,
                            )

                    bridge_rows = network_data.get("bridges", [])
                    if bridge_rows:
                        with st.expander("跨物种表型桥接类群汇总", expanded=False):
                            bridge_df = pd.DataFrame(bridge_rows).rename(columns={
                                "tax_id": "ID",
                                "label": "类群",
                                "image_count": "图像数",
                                "degree": "总连边数",
                                "cross_species_degree": "跨物种连边数",
                                "strongest_cross_similarity": "最高跨物种余弦",
                                "strongest_cross_neighbor": "最近跨物种类群",
                            })
                            st.dataframe(
                                bridge_df[[
                                    "ID", "类群", "最近跨物种类群", "最高跨物种余弦",
                                    "总连边数", "跨物种连边数", "图像数",
                                ]].style.format({"最高跨物种余弦": "{:.4f}"}),
                                width="stretch",
                                hide_index=True,
                            )

    with tab_nonconvex:
        st.caption(
            "在零物种先验表型空间中检验多变种物种内部两两变种球面弦中点是否被其他物种占据，"
            "并对比图库k-NN流形上的测地过渡路径与球面弦插值剖面。"
        )
        if st.button("统计全库种内球面弦外种占据率", width="stretch"):
            with st.spinner("正在扫描全库多变种物种的球面弦中点与流形邻接图..."):
                nc_res = requests.get(f"{API_BASE_URL}/manifold/nonconvex_summary", timeout=180)
            if nc_res.status_code == 200:
                st.session_state["nonconvex_summary"] = nc_res.json()
            else:
                st.error(f"统计请求失败（若刚更新后端代码请重启服务）：{nc_res.text}")

        nc_data = st.session_state.get("nonconvex_summary")
        if nc_data:
            s1, s2, s3 = st.columns(3)
            s1.metric("含2个以上变种的物种数", nc_data["total_multi_variety_species"])
            s2.metric(
                "种内弦中点最近邻为外物种比例",
                f"{nc_data['overall_intrusion_rate']:.1f}%",
                f"{nc_data['intruded_chords']}/{nc_data['total_chords']}条种内弦",
            )
            s3.metric(
                "严格外种占据弦数",
                nc_data["strict_hole_chords"],
                "外物种较两端变种本身更贴近弦中点",
            )

            sp_df = pd.DataFrame(nc_data["species_table"])
            sp_df.columns = [
                "物种",
                "收录变种数",
                "种内弦总数",
                "外种占据弦数",
                "严格外种占据弦数",
                "外种占据比例(%)",
            ]
            st.dataframe(sp_df, width="stretch", hide_index=True, height=250)

            if nc_data.get("top_intrusions"):
                st.markdown("**代表性种内非凸弦实例**")
                ex_df = pd.DataFrame(nc_data["top_intrusions"][:20])[
                    ["species", "tax_a", "tax_b", "pair_cosine", "intruder", "midpoint_cosine", "strict_hole"]
                ]
                ex_df.columns = [
                    "所属物种",
                    "端点变种A",
                    "端点变种B",
                    "两端余弦",
                    "弦中点最近外物种",
                    "中点余弦",
                    "严格占据",
                ]
                st.dataframe(ex_df, width="stretch", hide_index=True, height=240)

        st.divider()
        st.subheader("k-NN流形测地路径与球面弦密度对照")
        valid_geo_taxa = [row for row in taxon_records if row.get("image_count", 0) > 0]
        if len(valid_geo_taxa) >= 2:
            tax_choices = [
                (int(t["id"]), f"{t['species']} ({t['variant'] or '原变种'})")
                for t in valid_geo_taxa
            ]
            ca_col, cb_col = st.columns(2)
            with ca_col:
                sel_a = st.selectbox(
                    "起点类群A", tax_choices, index=0, format_func=lambda x: x[1], key="geo_a"
                )
            with cb_col:
                sel_b = st.selectbox(
                    "终点类群B",
                    tax_choices,
                    index=min(1, len(tax_choices) - 1),
                    format_func=lambda x: x[1],
                    key="geo_b",
                )

            if st.button("生成测地路径与球面弦对照图", width="stretch", type="primary"):
                with st.spinner("正在搜索类群k-NN流形最短路径并计算球面弦密度剖面..."):
                    geo_res = requests.get(
                        f"{API_BASE_URL}/manifold/geodesic_vs_chord",
                        params={"tax_a_id": sel_a[0], "tax_b_id": sel_b[0]},
                        timeout=120,
                    )
                if geo_res.status_code == 200:
                    st.session_state["last_geo_vs_chord"] = geo_res.json()
                else:
                    try:
                        detail = geo_res.json().get("detail", geo_res.text)
                    except ValueError:
                        detail = geo_res.text
                    st.error(f"生成失败：{detail}")

            geo_rep = st.session_state.get("last_geo_vs_chord")
            if geo_rep:
                g1, g2, g3, g4 = st.columns(4)
                render_result_card(
                    g1,
                    "两端余弦相似度",
                    f"{geo_rep['pair_cosine']:.3f}",
                    "同一物种" if geo_rep.get("same_species") else "跨物种对照",
                )
                render_result_card(
                    g2,
                    "流形测地绕行比",
                    f"{geo_rep['detour_ratio']}x" if geo_rep["detour_ratio"] else "未连通",
                    "经外物种过渡" if geo_rep.get("foreign_species_detour") else "未借道外物种",
                )
                render_result_card(
                    g3,
                    "弦中点图库密度分位",
                    f"{geo_rep['chord_midpoint_density_pct']:.1f}%",
                    f"弦中段最低密度分位{geo_rep['chord_min_density_pct']:.1f}%",
                )
                render_result_card(
                    g4,
                    "弦中点最近类群",
                    geo_rep["midpoint_nearest_taxon"],
                    f"余弦{geo_rep['midpoint_nearest_cosine']:.3f} · "
                    + ("外物种占据" if geo_rep["intruded_by_foreign_species"] else "同种内部"),
                )
                st.image(
                    base64.b64decode(geo_rep["figure_png_b64"]),
                    caption="上排：当前图库k-NN流形最短过渡路径（红框节点表示经外物种过渡）；下排：球面弦样本密度剖面与弦中点最近类群代表株",
                    width="stretch",
                )
        else:
            st.info("图库中至少需要两个包含图像的类群。")

    with tab_modes:
        typical_records = [
            row for row in taxon_records if row.get("image_count", 0) > 0
        ]
        if not typical_records:
            st.info("图库中尚无包含图像的类群。")
        else:
            phenotype_analysis_view = st.segmented_control(
                "分析功能",
                ["单类群模式与典型样貌", "双类群比较"],
                default="单类群模式与典型样貌",
                key="phenotype_mode_analysis_view",
            )
            if phenotype_analysis_view == "双类群比较":
                render_taxon_comparison(
                    st, requests, pd, base64, API_BASE_URL, typical_records
                )
            else:
                st.caption(
                    "在当前表型嵌入空间内为单个变种自动划分1至3个稳定模式，按有符号距离场中值轮廓、"
                    "CIELAB共识肌色与多尺度相位锁定拉普拉斯融合合成典型样貌，并对照真实核心代表株。"
                )
                typical_by_label = {
                    f"{row['species']} - {row['variant']} · {row['image_count']}张": row
                    for row in typical_records
                }
                selector_col, sensitivity_col = st.columns([2, 1])
                with selector_col:
                    typical_label = st.selectbox(
                        "选择物种与变种",
                        list(typical_by_label),
                        key="typical_appearance_taxon",
                    )
                with sensitivity_col:
                    typical_sensitivity = st.slider(
                        "分割质量灵敏度", 0, 100, 70, key="typical_appearance_sensitivity"
                    )
                selected_typical = typical_by_label[typical_label]
                typical_request_key = f"{selected_typical['id']}:{typical_sensitivity}"
                if st.session_state.get("typical_appearance_request_key") != typical_request_key:
                    st.session_state.pop("typical_appearance_report", None)

                if st.button("分析模式并合成典型样貌", width="stretch", type="primary"):
                    with st.spinner("正在划分表型模式、计算SDF中值轮廓并合成相位锁定典型样貌..."):
                        try:
                            typical_res = requests.get(
                                f"{API_BASE_URL}/typical-appearance/{selected_typical['id']}",
                                params={"sensitivity": typical_sensitivity},
                                timeout=300,
                            )
                        except requests.exceptions.RequestException as exc:
                            st.error(f"模式分析失败：{exc}")
                        else:
                            if typical_res.status_code == 200:
                                st.session_state["typical_appearance_report"] = typical_res.json()
                                st.session_state["typical_appearance_request_key"] = typical_request_key
                            else:
                                try:
                                    detail = typical_res.json().get("detail", "模式分析失败。")
                                except ValueError:
                                    detail = "模式分析失败。"
                                st.error(detail)

                typical_report = st.session_state.get("typical_appearance_report")
                if typical_report:
                    report_taxon = typical_report.get("taxon", {})
                    mode_selection = typical_report.get("mode_selection", {})
                    silhouette = mode_selection.get("silhouette")
                    metric_columns = st.columns(4)
                    metric_columns[0].metric("可用图像数", typical_report.get("image_count", 0))
                    metric_columns[1].metric("稳定模式数", typical_report.get("mode_count", 1))
                    metric_columns[2].metric(
                        "轮廓系数", f"{silhouette:.3f}" if silhouette is not None else "单模式"
                    )
                    metric_columns[3].metric(
                        "疑似分割异常", typical_report.get("suspicious_count", 0)
                    )
                    st.markdown(
                        f"**{report_taxon.get('species', '')} - {report_taxon.get('variant', '')}**"
                    )
                    st.caption(typical_report.get("interpretation_scope", ""))

                    appearance_tab, evidence_tab, samples_tab = st.tabs(
                        ["典型样貌与代表株", "图像统计摘要", "各模式样本"]
                    )
                    with appearance_tab:
                        if typical_report.get("atlas_version"):
                            render_standardized_phenotype_atlas(typical_report)
                        else:
                            board = typical_report.get("prototype_board", [])
                            board_columns = st.columns(max(1, min(3, len(board))))
                            for index, appearance_mode in enumerate(board):
                                column = board_columns[index % len(board_columns)]
                                column.markdown(
                                    f"**模式{appearance_mode['prototype']} · "
                                    f"图像#{appearance_mode['image_id']}**"
                                )
                                column.image(
                                    base64.b64decode(appearance_mode["segmented_preview_base64"]),
                                    caption="分割外观",
                                    width=220,
                                )
                                column.caption(
                                    f"样本{appearance_mode['assigned_image_count']}张"
                                    f"（{appearance_mode.get('support_fraction', 0.0) * 100:.1f}%） · "
                                    f"内聚度{appearance_mode.get('cohesion_mean', 0.0):.3f}"
                                )
                        st.caption(
                            "注：类内数据模式受拍摄视角、株龄、栽培状态与表型差异共同影响，不对应正式分类学等级。"
                        )
                        with st.expander("查看候选模式数检验表", expanded=False):
                            candidate_rows = mode_selection.get("candidate_scores", [])
                            if candidate_rows:
                                candidate_df = pd.DataFrame(candidate_rows)
                                candidate_df["status"] = candidate_df["status"].map({
                                    "selected": "已采用",
                                    "eligible": "满足阈值",
                                    "rejected": "未通过",
                                }).fillna(candidate_df["status"])
                                candidate_df["reason"] = candidate_df["reason"].map({
                                    "selected": "稳定性规则选中",
                                    "eligible": "满足最小簇规模与分离度",
                                    "insufficient_samples": "样本数不足",
                                    "small_cluster": "存在过小簇",
                                    "centers_too_close": "簇中心过近",
                                }).fillna(candidate_df["reason"])
                                st.dataframe(
                                    candidate_df.rename(columns={
                                        "k": "候选模式数",
                                        "status": "检验结果",
                                        "silhouette": "轮廓系数",
                                        "cluster_sizes": "各簇图像数",
                                        "minimum_center_distance": "最小簇间距离",
                                        "reason": "原因说明",
                                    }),
                                    width="stretch",
                                    hide_index=True,
                                )

                    with evidence_tab:
                        observation_df = pd.DataFrame(typical_report.get("observations", []))
                        if not observation_df.empty:
                            st.dataframe(
                                observation_df.rename(columns={
                                    "label": "统计项目",
                                    "text": "当前图库图像分布描述",
                                    "basis": "计算依据",
                                }),
                                width="stretch",
                                hide_index=True,
                            )

                    with samples_tab:
                        evidence_images = typical_report.get("evidence_images", [])
                        for mode_number in range(1, typical_report.get("mode_count", 1) + 1):
                            mode_images = [
                                row for row in evidence_images
                                if row.get("best_prototype") == mode_number
                            ]
                            st.markdown(f"**模式{mode_number}**")
                            sample_columns = st.columns(4)
                            for index, evidence_image in enumerate(mode_images):
                                column = sample_columns[index % 4]
                                column.image(
                                    base64.b64decode(
                                        evidence_image.get("standardized_preview_base64")
                                        or evidence_image["segmented_preview_base64"]
                                    ),
                                    caption=f"图像#{evidence_image['image_id']}",
                                    width=190,
                                )
                                column.caption(
                                    f"余弦{evidence_image.get('similarity', 0.0):.3f} · "
                                    f"质量{evidence_image.get('metrics', {}).get('quality_score', 0.0):.2f}"
                                )


# ==========================================
# 6. 附加实验模块
# ==========================================
elif mode == "附加实验模块":
    st.header("附加实验模块")
    st.caption("包含零标签前景自监督局部特征提取与条件变分自编码合成两项独立实验功能，不影响主表型模型。")

    tab_ssl, tab_vae = st.tabs(["无监督局部共性", "条件生成实验"])

    with tab_ssl:
        st.caption(
            "编码器仅使用图像与前景掩膜从头执行自监督训练，任何物种或变种标签均不参与特征学习；"
            "训练完成后按全库前景构图状态平衡汇总各类群的重复局部纹理块。"
        )
        ssl_status = None
        try:
            ssl_status = api_get_json("ssl/status", timeout=10, attempts=2)
            st.session_state["ssl_last_status"] = ssl_status
        except (requests.exceptions.RequestException, ValueError) as exc:
            ssl_status = st.session_state.get("ssl_last_status")
            if ssl_status is None:
                st.error(f"无法读取无监督模型状态：{exc}")

        if ssl_status is not None:
            ssl_running = ssl_status.get("is_running", False)
            ssl_training = ssl_status.get("is_training", False)
            ssl_loaded = ssl_status.get("model_loaded", False)
            ssl_index_loaded = ssl_status.get("index_loaded", False)
            status_columns = st.columns(4)
            status_columns[0].metric("自监督编码器", "已训练" if ssl_loaded else "未训练")
            status_columns[1].metric(
                "已索引图像",
                ssl_status.get("indexed_count", 0),
                f"当前图库{ssl_status.get('current_image_count', 0)}张",
            )
            status_columns[2].metric(
                "构图观察状态数", ssl_status.get("observation_state_count", 0)
            )
            status_columns[3].metric(
                "已完成轮数",
                ssl_status.get("metadata", {}).get(
                    "trained_epochs", ssl_status.get("current_epoch", 0)
                ),
            )
            if ssl_status.get("index_stale"):
                st.warning("图库图像数量已变动，请点击“刷新无监督索引”更新检索特征。")

            with st.expander("无监督编码器训练参数", expanded=not ssl_loaded):
                training_col_1, training_col_2 = st.columns(2)
                with training_col_1:
                    ssl_epochs = st.number_input(
                        "训练轮数", 1, 500, 120, disabled=ssl_running
                    )
                    ssl_batch_size = st.selectbox(
                        "批次大小",
                        [16, 24, 32, 48, 64],
                        index=2,
                        disabled=ssl_running,
                        key="ssl_batch_size",
                    )
                with training_col_2:
                    ssl_learning_rate = st.selectbox(
                        "学习率",
                        [0.0001, 0.0002, 0.0003, 0.0005],
                        index=2,
                        format_func=lambda value: f"{value:.4g}",
                        disabled=ssl_running,
                        key="ssl_learning_rate",
                    )
                    st.text_input("输入分辨率", "224x224", disabled=True)
                ssl_start_options = ["从头训练"]
                if ssl_status.get("checkpoint_available"):
                    ssl_start_options.append("从最近断点续训")
                ssl_start_mode = st.radio(
                    "训练起点",
                    ssl_start_options,
                    horizontal=True,
                    disabled=ssl_running,
                    key="ssl_start_mode",
                )
                start_column, stop_column = st.columns(2)
                if start_column.button(
                    "开始无监督训练",
                    type="primary",
                    width="stretch",
                    disabled=ssl_running,
                ):
                    try:
                        response = requests.post(
                            f"{API_BASE_URL}/ssl/train/start",
                            json={
                                "epochs": int(ssl_epochs),
                                "batch_size": int(ssl_batch_size),
                                "learning_rate": float(ssl_learning_rate),
                                "resolution": 224,
                                "resume": ssl_start_mode == "从最近断点续训",
                            },
                            timeout=30,
                        )
                    except requests.exceptions.RequestException as exc:
                        st.error(f"无监督训练启动失败：{exc}")
                    else:
                        if response.status_code == 200:
                            st.info(response.json().get("message", "训练已启动。"))
                            time.sleep(0.5)
                            st.rerun()
                        else:
                            st.error(response.json().get("detail", "训练启动失败。"))
                if stop_column.button(
                    "停止训练",
                    width="stretch",
                    disabled=not ssl_training,
                ):
                    response = requests.post(
                        f"{API_BASE_URL}/ssl/train/stop", timeout=10
                    )
                    st.warning(response.json().get("message", "停止信号已发送。"))
                    time.sleep(0.5)
                    st.rerun()
                render_ssl_live_status()

            index_columns = st.columns([2, 1])
            index_columns[0].caption("图库增删图像后仅需刷新索引，无需重新训练自监督编码器。")
            if index_columns[1].button(
                "刷新无监督索引",
                width="stretch",
                disabled=ssl_running or not ssl_loaded,
            ):
                response = requests.post(
                    f"{API_BASE_URL}/ssl/index/rebuild",
                    json={"batch_size": int(ssl_batch_size)},
                    timeout=30,
                )
                if response.status_code == 200:
                    st.info(response.json().get("message", "索引刷新已启动。"))
                    time.sleep(0.5)
                    st.rerun()
                else:
                    st.error(response.json().get("detail", "索引刷新启动失败。"))

            st.divider()
            st.subheader("单类群无监督局部共性报告")
            if not ssl_index_loaded:
                st.info("完成无监督训练并建立索引后可在此生成报告。")
            else:
                try:
                    ssl_catalog = alphabetize_taxa(
                        api_get_json("ssl/catalog", timeout=10, attempts=2)
                    )
                except (requests.exceptions.RequestException, ValueError) as exc:
                    st.error(f"无法读取无监督索引目录：{exc}")
                    ssl_catalog = []

                if not ssl_catalog:
                    st.info("当前无监督索引中没有可用类群。")
                else:
                    ssl_catalog_by_label = {
                        f"{row['species']} - {row['variant']} · {row.get('image_count', 0)}张": row
                        for row in ssl_catalog
                    }
                    selector_column, part_column = st.columns([2, 1])
                    with selector_column:
                        ssl_taxon_label = st.selectbox(
                            "选择物种与变种",
                            list(ssl_catalog_by_label),
                            key="ssl_taxon_selector",
                        )
                    with part_column:
                        ssl_max_parts = st.slider(
                            "最多展示局部块数", 3, 12, 8, key="ssl_max_parts"
                        )
                    selected_ssl_taxon = ssl_catalog_by_label[ssl_taxon_label]
                    ssl_report_key = (selected_ssl_taxon["tax_id"], ssl_max_parts)
                    if st.session_state.get("ssl_report_key") != ssl_report_key:
                        st.session_state.pop("ssl_report", None)
                    if st.button("生成局部共性报告", type="primary", width="stretch"):
                        with st.spinner("正在汇总跨观察状态的代表图像与高频局部特征块..."):
                            try:
                                report_response = requests.get(
                                    f"{API_BASE_URL}/ssl/report/{selected_ssl_taxon['tax_id']}",
                                    params={"max_parts": ssl_max_parts},
                                    timeout=300,
                                )
                            except requests.exceptions.RequestException as exc:
                                st.error(f"报告生成失败：{exc}")
                            else:
                                if report_response.status_code == 200:
                                    st.session_state["ssl_report"] = report_response.json()
                                    st.session_state["ssl_report_key"] = ssl_report_key
                                else:
                                    st.error(
                                        report_response.json().get("detail", "报告生成失败。")
                                    )

                    ssl_report = st.session_state.get("ssl_report")
                    if ssl_report:
                        report_taxon = ssl_report.get("taxon", {})
                        st.markdown(
                            f"**{report_taxon.get('species', '')} - {report_taxon.get('variant', '')}**"
                        )
                        report_metrics = st.columns(4)
                        report_metrics[0].metric("索引图像数", ssl_report.get("image_count", 0))
                        report_metrics[1].metric(
                            "覆盖构图状态数", ssl_report.get("taxon_observation_state_count", 0)
                        )
                        report_metrics[2].metric(
                            "高频局部块数", len(ssl_report.get("recurring_parts", []))
                        )
                        report_metrics[3].metric(
                            "类内一致性得分", f"{ssl_report.get('commonality_score', 0.0):.3f}"
                        )
                        overview_sub, parts_sub, neighbors_sub = st.tabs(
                            ["跨状态代表株", "高频局部图像块", "构图平衡近邻"]
                        )
                        with overview_sub:
                            overlay_column, explanation_column = st.columns([1.0, 1.2])
                            overlay_column.image(
                                base64.b64decode(ssl_report["consensus_overlay_png_base64"]),
                                caption=f"共识代表株#{ssl_report.get('consensus_image_id')}（绿区为高频局部特征区域）",
                                width=260,
                            )
                            explanation_column.caption(
                                "观察状态仅由全库前景掩膜几何轮廓无监督聚类获得，用于平衡俯拍、侧拍与构图差异。"
                            )
                            states = ssl_report.get("observation_states", [])
                            state_columns = st.columns(max(1, min(3, len(states))))
                            for index, state in enumerate(states):
                                column = state_columns[index % len(state_columns)]
                                column.image(
                                    base64.b64decode(state["preview_png_base64"]),
                                    caption=f"状态{state['state']} · 图像#{state['image_id']}",
                                    width=200,
                                )
                                column.caption(
                                    f"{state['image_count']}张（{state.get('support_fraction', 0) * 100:.1f}%） · "
                                    f"内聚度{state.get('cohesion', 0):.3f}"
                                )
                        with parts_sub:
                            parts = ssl_report.get("recurring_parts", [])
                            part_columns = st.columns(4)
                            for index, part in enumerate(parts):
                                column = part_columns[index % 4]
                                column.image(
                                    base64.b64decode(part["patch_png_base64"]),
                                    caption=f"局部块{index + 1} · 图像#{part.get('representative_image_id')}",
                                    width=150,
                                )
                                column.caption(
                                    f"图像覆盖{part.get('image_support', 0) * 100:.0f}% · "
                                    f"状态覆盖{part.get('observation_support', 0) * 100:.0f}%"
                                )
                        with neighbors_sub:
                            neighbor_df = pd.DataFrame(ssl_report.get("nearest_taxa", []))
                            if not neighbor_df.empty:
                                neighbor_df["类群"] = (
                                    neighbor_df["species"].fillna("")
                                    + " - "
                                    + neighbor_df["variant"].fillna("")
                                )
                                st.dataframe(
                                    neighbor_df[["类群", "similarity"]].rename(
                                        columns={"similarity": "构图平衡余弦相似度"}
                                    ).style.format({"构图平衡余弦相似度": "{:.4f}"}),
                                    width="stretch",
                                    hide_index=True,
                                )

    with tab_vae:
        st.caption(
            "变种多模式条件变分自编码器(cVAE)实验：由于植株三维莲座在二维像素空间存在旋转与叶片相位差，"
            "像素级生成图像仅反映大致轮廓与色调趋势，不可作为分类学标本依据。"
        )
        appearance_status = None
        try:
            appearance_status = api_get_json("appearance/status", timeout=10, attempts=2)
            st.session_state["appearance_last_status"] = appearance_status
        except (requests.exceptions.RequestException, ValueError) as exc:
            appearance_status = st.session_state.get("appearance_last_status")
            if appearance_status is None:
                st.error(f"无法读取条件生成器状态：{exc}")

        if appearance_status is not None:
            appearance_running = appearance_status.get("is_training", False)
            appearance_loaded = appearance_status.get("model_loaded", False)
            appearance_metadata = appearance_status.get("metadata", {})
            status_row = st.columns(4)
            status_row[0].metric("条件生成器", "已训练" if appearance_loaded else "未训练")
            status_row[1].metric(
                "训练样本数",
                appearance_metadata.get("sample_count", appearance_status.get("sample_count", 0)),
            )
            status_row[2].metric(
                "覆盖类群数",
                appearance_metadata.get("taxon_count", appearance_status.get("taxon_count", 0)),
            )
            status_row[3].metric(
                "条件模式总数",
                appearance_metadata.get("mode_count", appearance_status.get("mode_count", 0)),
            )

            with st.expander("训练条件生成器", expanded=not appearance_loaded):
                train_col_1, train_col_2 = st.columns(2)
                with train_col_1:
                    appearance_epochs = st.number_input(
                        "训练轮数", 1, 500, 160, disabled=appearance_running, key="vae_epochs"
                    )
                    appearance_batch_size = st.selectbox(
                        "批次大小",
                        [16, 24, 32, 48, 64],
                        index=2,
                        disabled=appearance_running,
                        key="vae_bs",
                    )
                with train_col_2:
                    appearance_learning_rate = st.selectbox(
                        "学习率",
                        [0.0001, 0.0002, 0.0003],
                        index=1,
                        format_func=lambda value: f"{value:.4g}",
                        disabled=appearance_running,
                        key="vae_lr",
                    )
                    appearance_beta = st.selectbox(
                        "KL散度权重",
                        [0.0005, 0.001, 0.002, 0.004],
                        index=1,
                        format_func=lambda value: f"{value:.4f}",
                        disabled=appearance_running,
                        key="vae_beta",
                    )
                start_options = ["从头训练"]
                if appearance_status.get("checkpoint_available"):
                    start_options.append("从最近断点续训")
                appearance_start_mode = st.radio(
                    "训练起点",
                    start_options,
                    horizontal=True,
                    disabled=appearance_running,
                    key="vae_start_mode",
                )
                start_col, stop_col = st.columns(2)
                if start_col.button(
                    "开始训练生成器",
                    width="stretch",
                    type="primary",
                    disabled=appearance_running,
                ):
                    try:
                        start_res = requests.post(
                            f"{API_BASE_URL}/appearance/train/start",
                            json={
                                "epochs": int(appearance_epochs),
                                "batch_size": int(appearance_batch_size),
                                "learning_rate": float(appearance_learning_rate),
                                "beta": float(appearance_beta),
                                "resolution": 128,
                                "latent_dim": 64,
                                "resume": appearance_start_mode == "从最近断点续训",
                            },
                            timeout=30,
                        )
                    except requests.exceptions.RequestException as exc:
                        st.error(f"训练启动失败：{exc}")
                    else:
                        if start_res.status_code == 200:
                            st.info(start_res.json().get("message", "训练已启动。"))
                            time.sleep(0.5)
                            st.rerun()
                        else:
                            st.error(start_res.json().get("detail", "训练启动失败。"))
                if stop_col.button(
                    "停止生成器训练",
                    width="stretch",
                    disabled=not appearance_running,
                ):
                    stop_res = requests.post(
                        f"{API_BASE_URL}/appearance/train/stop", timeout=10
                    )
                    st.warning(stop_res.json().get("message", "停止信号已发送。"))
                    time.sleep(0.5)
                    st.rerun()
                render_appearance_live_status()

            st.divider()
            st.subheader("按模式解码合成图像")
            if not appearance_loaded:
                st.info("完成条件生成器训练后可在此按变种模式解码图像。")
            else:
                try:
                    appearance_catalog = alphabetize_taxa(
                        api_get_json("appearance/catalog", timeout=10, attempts=2)
                    )
                except (requests.exceptions.RequestException, ValueError):
                    appearance_catalog = []
                if not appearance_catalog:
                    st.warning("当前条件生成器无可用类群目录。")
                else:
                    appearance_by_label = {
                        f"{row['species']} - {row['variant']} · {row.get('image_count', 0)}张": row
                        for row in appearance_catalog
                    }
                    selected_label = st.selectbox(
                        "选择物种与变种",
                        list(appearance_by_label),
                        key="appearance_taxon_selector",
                    )
                    selected_appearance = appearance_by_label[selected_label]
                    generation_col_1, generation_col_2 = st.columns(2)
                    with generation_col_1:
                        appearance_variations = st.slider("每模式邻域扰动采样数", 0, 4, 2)
                    with generation_col_2:
                        appearance_variation_scale = st.slider(
                            "潜空间扰动幅度", 0.05, 0.45, 0.20, step=0.05
                        )
                    generation_key = (
                        selected_appearance["tax_id"],
                        appearance_variations,
                        appearance_variation_scale,
                    )
                    if st.session_state.get("appearance_generation_key") != generation_key:
                        st.session_state.pop("appearance_generation", None)
                    if st.button("解码当前类群各模式中心图像", width="stretch", type="primary"):
                        with st.spinner("正在解码各条件模式潜空间中心..."):
                            generation_res = requests.get(
                                f"{API_BASE_URL}/appearance/generate/{selected_appearance['tax_id']}",
                                params={
                                    "variation_count": appearance_variations,
                                    "variation_scale": appearance_variation_scale,
                                },
                                timeout=60,
                            )
                        if generation_res.status_code == 200:
                            st.session_state["appearance_generation"] = generation_res.json()
                            st.session_state["appearance_generation_key"] = generation_key
                        else:
                            st.error(generation_res.json().get("detail", "解码失败。"))

                    generated = st.session_state.get("appearance_generation")
                    if generated:
                        st.caption(generated.get("scope", ""))
                        for mode_result in generated.get("modes", []):
                            mode_number = mode_result.get("mode", 1)
                            st.markdown(f"#### 条件模式{mode_number}")
                            center_col, summary_col, _ = st.columns([1.0, 1.0, 0.8])
                            center_bytes = base64.b64decode(
                                mode_result["center_png_base64"]
                            )
                            center_col.image(
                                center_bytes,
                                caption=f"模式{mode_number}潜空间中心合成图",
                                width=200,
                            )
                            summary_col.metric(
                                "模式样本数", f"{mode_result.get('sample_count', 0)}张"
                            )
                            summary_col.metric(
                                "图库占比", f"{mode_result.get('support_fraction', 0.0) * 100:.1f}%"
                            )
                            summary_col.metric(
                                "模式内聚度", f"{mode_result.get('cohesion_mean', 0.0):.3f}"
                            )
                            summary_col.download_button(
                                "下载合成图PNG",
                                center_bytes,
                                file_name=(
                                    f"generated_taxon_{selected_appearance['tax_id']}"
                                    f"_mode_{mode_number}.png"
                                ),
                                mime="image/png",
                                width="stretch",
                            )
                            variations = mode_result.get("variation_png_base64", [])
                            if variations:
                                st.markdown("**潜空间中心邻域采样**")
                                variation_columns = st.columns(max(3, len(variations)))
                                for index, payload in enumerate(variations, 1):
                                    variation_columns[index - 1].image(
                                        base64.b64decode(payload),
                                        caption=f"扰动采样{index}",
                                        width=160,
                                    )
                            st.divider()
