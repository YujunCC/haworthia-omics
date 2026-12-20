"""Streamlit renderer for evidence-based comparison between two taxa."""

import html


def _format_trait_value(row, value):
    if row.get("display") == "percent":
        return f"{value * 100:.1f}%"
    return f"{value:.3f}"


def render_taxon_comparison(st, requests, pd, base64, api_base_url, taxon_records):
    """Render two-taxon comparison across embeddings, observable traits, and sub-prototypes."""
    comparison_records = [
        row for row in taxon_records if row.get("image_count", 0) > 0
    ]
    if len(comparison_records) < 2:
        st.info("至少需要两个包含图像的类群才能进行比较。")
        return

    comparison_by_label = {
        f"#{row['id']} · {row['species']} - {row['variant']} · "
        f"{row['image_count']}张"
        f"{' · 已有原型' if row.get('has_prototype') else ''}": row
        for row in comparison_records
    }
    comparison_labels = list(comparison_by_label)
    selector_a, selector_b = st.columns(2)
    with selector_a:
        selected_a_label = st.selectbox(
            "类群A", comparison_labels, index=0, key="comparison_taxon_a"
        )
    with selector_b:
        selected_b_label = st.selectbox(
            "类群B", comparison_labels, index=1, key="comparison_taxon_b"
        )
    selected_a = comparison_by_label[selected_a_label]
    selected_b = comparison_by_label[selected_b_label]
    comparison_sensitivity = st.slider(
        "分割质量灵敏度", 0, 100, 70, key="comparison_sensitivity"
    )
    comparison_key = (
        f"{selected_a['id']}:{selected_b['id']}:{comparison_sensitivity}"
    )
    if st.session_state.get("taxon_comparison_request_key") != comparison_key:
        st.session_state.pop("taxon_comparison", None)

    same_taxon = selected_a["id"] == selected_b["id"]
    if same_taxon:
        st.warning("请选择两个不同的类群。")
    if st.button(
        "生成双类群比较报告",
        width="stretch",
        type="primary",
        disabled=same_taxon,
    ):
        with st.spinner("正在计算两组表型嵌入、图像统计量与子原型相似度..."):
            try:
                comparison_res = requests.get(
                    f"{api_base_url}/evidence/compare",
                    params={
                        "tax_id_a": selected_a["id"],
                        "tax_id_b": selected_b["id"],
                        "sensitivity": comparison_sensitivity,
                    },
                    timeout=300,
                )
            except requests.exceptions.RequestException as exc:
                st.error(f"比较请求失败：{exc}")
            else:
                if comparison_res.status_code == 200:
                    st.session_state["taxon_comparison"] = comparison_res.json()
                    st.session_state["taxon_comparison_request_key"] = comparison_key
                else:
                    try:
                        detail = comparison_res.json().get(
                            "detail", "比较报告生成失败。"
                        )
                    except ValueError:
                        detail = "比较报告生成失败。"
                    st.error(detail)

    comparison = st.session_state.get("taxon_comparison")
    if not comparison:
        st.caption(
            "报告汇总当前图库中的表型嵌入分离度、轮廓色彩统计量、子原型相似度矩阵与边界样本。"
        )
        return

    taxon_a = comparison.get("taxon_a", {})
    taxon_b = comparison.get("taxon_b", {})
    name_a = f"{taxon_a.get('species', '')} - {taxon_a.get('variant', '')}"
    name_b = f"{taxon_b.get('species', '')} - {taxon_b.get('variant', '')}"
    st.markdown(
        f"<div class='om-card' style='margin-bottom:10px;'>"
        f"<div class='om-card-label'>比较类群对</div>"
        f"<div class='om-card-value'>{html.escape(name_a)} 与 {html.escape(name_b)}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.caption(comparison.get("scope", "仅比较当前图库与模型结果。"))

    embedding = comparison.get("embedding", {})
    embedding_a = embedding.get("a", {})
    embedding_b = embedding.get("b", {})
    metric_columns = st.columns(5)
    metric_columns[0].metric(
        "中心余弦相似度", f"{embedding.get('centroid_cosine_similarity', 0.0):.4f}"
    )
    metric_columns[1].metric(
        "A类群分离率", f"{embedding_a.get('gallery_separation_rate', 0.0) * 100:.1f}%"
    )
    metric_columns[2].metric(
        "B类群分离率", f"{embedding_b.get('gallery_separation_rate', 0.0) * 100:.1f}%"
    )
    metric_columns[3].metric(
        "A类内紧凑度", f"{embedding_a.get('within_class_compactness', 0.0):.4f}"
    )
    metric_columns[4].metric(
        "B类内紧凑度", f"{embedding_b.get('within_class_compactness', 0.0):.4f}"
    )

    overview_tab, image_tab, prototype_tab = st.tabs(
        ["比较摘要", "图像统计与样本", "子原型对应"]
    )
    with overview_tab:
        margin_columns = st.columns(2)
        margin_columns[0].metric(
            "A中位边界差值", f"{embedding_a.get('median_margin', 0.0):.4f}"
        )
        margin_columns[1].metric(
            "B中位边界差值", f"{embedding_b.get('median_margin', 0.0):.4f}"
        )
        st.caption(embedding.get("scope", "图库内统计不代表留出测试集准确率。"))
        for item in comparison.get("summary", []):
            st.markdown(f"**{item.get('title', '')}：** {item.get('text', '')}")
        for warning in comparison.get("warnings", []):
            st.warning(warning)

    with image_tab:
        trait_table = []
        for row in comparison.get("traits", []):
            trait_table.append({
                "统计维度": row["label"],
                "A中位数": _format_trait_value(row, row["a_median"]),
                "A第10-90百分位": (
                    f"{_format_trait_value(row, row['a_p10'])}至"
                    f"{_format_trait_value(row, row['a_p90'])}"
                ),
                "B中位数": _format_trait_value(row, row["b_median"]),
                "B第10-90百分位": (
                    f"{_format_trait_value(row, row['b_p10'])}至"
                    f"{_format_trait_value(row, row['b_p90'])}"
                ),
                "中位数差(A-B)": _format_trait_value(
                    row, row["median_difference_a_minus_b"]
                ),
                "差值95%区间": (
                    f"{_format_trait_value(row, row['difference_ci95_low'])}至"
                    f"{_format_trait_value(row, row['difference_ci95_high'])}"
                ),
                "效应量(Cliff's δ)": (
                    f"{row['effect_magnitude']}（{row['cliffs_delta']:.3f}）"
                ),
            })
        if trait_table:
            st.dataframe(pd.DataFrame(trait_table), width="stretch", hide_index=True)
            st.caption(
                "正差值表示当前图库中A类群数值总体较高；质量与半透明比例反映分割掩膜状态。"
            )

        st.markdown("**各类群代表样本**")
        representative_images = comparison.get("representative_images", {})
        for group_key, group_name in (("a", name_a), ("b", name_b)):
            st.markdown(f"**{group_key.upper()} · {group_name}**")
            images = representative_images.get(group_key, [])
            image_columns = st.columns(max(1, min(4, max(3, len(images)))))
            for image_index, evidence_image in enumerate(images):
                column = image_columns[image_index % len(image_columns)]
                column.image(
                    base64.b64decode(evidence_image["segmented_preview_base64"]),
                    caption=f"图像#{evidence_image['image_id']} · 当前分割",
                    width=210,
                )
                with column.expander("查看原图", expanded=False):
                    st.image(
                        base64.b64decode(evidence_image["original_preview_base64"]),
                        width=210,
                    )
                column.caption(
                    f"类内相似度{evidence_image['own_similarity']:.4f} · "
                    f"边界差值{evidence_image['margin']:.4f}"
                )

        st.markdown("**最接近比较边界的样本**")
        boundary_images = comparison.get("boundary_images", {})
        boundary_columns = st.columns(2)
        for column, group_key, group_name in zip(
            boundary_columns, ("a", "b"), (name_a, name_b)
        ):
            boundary = boundary_images.get(group_key)
            if not boundary:
                continue
            column.markdown(f"**{group_key.upper()} · {group_name}**")
            column.image(
                base64.b64decode(boundary["segmented_preview_base64"]),
                caption=f"边界图像#{boundary['image_id']}",
                width=220,
            )
            column.caption(
                f"本类中心{boundary['own_similarity']:.4f} · "
                f"对方中心{boundary['other_similarity']:.4f} · "
                f"边界差值{boundary['margin']:.4f}"
            )

    with prototype_tab:
        sub_prototypes = comparison.get("sub_prototypes", {})
        if sub_prototypes.get("status") != "available":
            st.info("至少一个类群尚无当前模型子原型，可先参考嵌入与图像统计结果。")
        else:
            a_counts = sub_prototypes.get("a_sample_counts", [])
            b_counts = sub_prototypes.get("b_sample_counts", [])
            matrix = pd.DataFrame(
                sub_prototypes.get("matrix", []),
                index=[
                    f"A子原型{index + 1}（{count}张）"
                    for index, count in enumerate(a_counts)
                ],
                columns=[
                    f"B子原型{index + 1}（{count}张）"
                    for index, count in enumerate(b_counts)
                ],
            )
            st.dataframe(matrix.style.format("{:.4f}"), width="stretch")
            strongest = sub_prototypes.get("strongest_match", {})
            least_a = sub_prototypes.get("least_shared_a", {})
            least_b = sub_prototypes.get("least_shared_b", {})
            st.caption(
                f"最高相似配对：A子原型{strongest.get('a_prototype')}与"
                f"B子原型{strongest.get('b_prototype')}，余弦相似度"
                f"{strongest.get('similarity', 0.0):.4f}。"
                f"相对分化较大：A子原型{least_a.get('prototype')}、"
                f"B子原型{least_b.get('prototype')}。"
            )
