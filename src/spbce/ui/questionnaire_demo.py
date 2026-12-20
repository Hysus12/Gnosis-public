from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from spbce.ui.questionnaire_summary_service import (
    build_questionnaire_summary,
    get_question_detail,
    list_pack_scenarios,
    list_supported_packs,
)

PAGE_SUMMARY = "問卷模擬總覽"
PAGE_DETAIL = "單題詳情"
PAGE_LABELS = [PAGE_SUMMARY, PAGE_DETAIL]
APP_TITLE = "Priora 問卷模擬摘要 Demo"
CURRENT_PAGE_KEY = "demo_page_v1"


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem;}
        .demo-kicker {font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.12em; color: #66665f;}
        .summary-panel {padding: 1rem 0 1.2rem 0; border-top: 1px solid rgba(20,20,20,0.12);}
        .question-card {padding: 1rem 1rem 1.1rem 1rem; border: 1px solid rgba(20,20,20,0.10); border-radius: 14px; margin-bottom: 1rem; background: #fff;}
        .muted {color: #6a6a63; font-size: 0.92rem;}
        .badge {display: inline-block; padding: 0.15rem 0.5rem; border: 1px solid rgba(20,20,20,0.18); border-radius: 999px; font-size: 0.75rem; margin-left: 0.4rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_help_hints() -> None:
    with st.expander("名詞說明 / Help hints", expanded=False):
        st.markdown(
            """
            - `模擬回答分佈`：模型對該題各選項比例的估計結果。
            - `真實回答分佈`：資料中實際觀測到的加權回答比例。
            - `加權樣本數`：套用 survey weights 後的有效樣本總量，比 raw n 更接近正式統計口徑。
            - `差異度`：用來衡量模擬分佈與真實分佈差多少，數值越小代表越接近。
            - `Survey family`：問卷家族，例如 GSS、ANES、ESS。
            - `Research only`：僅限研究展示，不應直接包裝成可商業部署能力。
            """
        )


def _chart_dataframe(question: dict[str, object]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for option_row in question["option_rows"]:
        rows.append({"選項": option_row["option"], "比例": option_row["simulated_pct"], "來源": "模擬分佈"})
        rows.append({"選項": option_row["option"], "比例": option_row["observed_pct"], "來源": "真實分佈"})
    return pd.DataFrame(rows)


def _distribution_chart(question: dict[str, object]) -> alt.Chart:
    dataframe = _chart_dataframe(question)
    option_count = max(1, len(dataframe["選項"].unique()))
    return (
        alt.Chart(dataframe)
        .mark_bar()
        .encode(
            x=alt.X("比例:Q", title="比例 (%)"),
            y=alt.Y("選項:N", sort="-x", title=None),
            color=alt.Color("來源:N", title=None),
            yOffset="來源:N",
            tooltip=["選項:N", "來源:N", alt.Tooltip("比例:Q", format=".1f")],
        )
        .properties(height=max(180, 36 * option_count), width="container")
    )


def _summary_quality_note(summary: dict[str, object]) -> str:
    match_quality = str(summary["match_quality_label"])
    if bool(summary["research_only"]):
        return (
            f"{match_quality}。這個 pack 目前標記為 research only，"
            "本頁只展示 within-pack 的 observed vs simulated 對照，不延伸成商業部署宣稱。"
        )
    return (
        f"{match_quality}。這頁顯示的是 observed vs simulated 問卷摘要，"
        "用來快速查看整份問卷哪些題目貼近真實、哪些題目仍有偏差。"
    )


def _question_option_table(question: dict[str, object]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "選項": row["option"],
                "模擬 %": round(float(row["simulated_pct"]), 1),
                "真實 %": round(float(row["observed_pct"]), 1),
                "差值 %": round(float(row["gap_pct"]), 1),
            }
            for row in question["option_rows"]
        ]
    )


def _set_detail_target(pack_id: str, scenario_id: str, record_id: str) -> None:
    st.session_state[CURRENT_PAGE_KEY] = PAGE_DETAIL
    st.session_state["detail_pack_id"] = pack_id
    st.session_state["detail_scenario_id"] = scenario_id
    st.session_state["detail_record_id"] = record_id


def _render_question_card(summary: dict[str, object], question: dict[str, object], index: int) -> None:
    st.markdown('<div class="question-card">', unsafe_allow_html=True)
    st.markdown(f"**第 {index} 題**")
    st.write(question["question_text"])
    st.altair_chart(_distribution_chart(question), width="stretch")
    st.dataframe(_question_option_table(question), width="stretch", hide_index=True)
    st.markdown(f"**摘要**：{question['summary']}")
    if st.button(
        "查看單題詳情",
        key=f"detail_{summary['scenario_id']}_{question['record_id']}",
        width="stretch",
        help="查看這一題的模擬分佈、真實分佈與差異細節。",
    ):
        _set_detail_target(str(summary["pack_id"]), str(summary["scenario_id"]), str(question["record_id"]))
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def _run_summary_action(selected_pack_id: str, selected_scenario_id: str) -> dict[str, object]:
    summary = build_questionnaire_summary(selected_pack_id, selected_scenario_id)
    st.session_state["summary_pack_id"] = selected_pack_id
    st.session_state["summary_scenario_id"] = selected_scenario_id
    st.session_state["questionnaire_summary_payload"] = summary
    return summary


def render_questionnaire_summary_page() -> None:
    st.subheader(PAGE_SUMMARY)
    packs = list_supported_packs()
    pack_options = {pack["name"]: pack for pack in packs}
    selected_pack_name = st.selectbox(
        "選擇 pack / 問卷家族",
        list(pack_options),
        help="先選擇要展示的問卷家族。這版只支援 within-pack 的問卷摘要對照。",
    )
    selected_pack = pack_options[selected_pack_name]
    scenarios = list_pack_scenarios(str(selected_pack["pack_id"]))
    scenario_options = {scenario["label"]: scenario for scenario in scenarios}
    selected_scenario_label = st.selectbox(
        "選擇問卷 / 情境",
        list(scenario_options),
        help="目前採用 preset questionnaire scenarios，不是假裝完全自由輸入的新問卷。",
    )
    selected_scenario = scenario_options[selected_scenario_label]

    run_clicked = st.button(
        "執行模擬",
        type="primary",
        width="stretch",
        help="對這份問卷逐題產生 simulated distribution，並與 observed distribution 對照。",
    )
    summary = st.session_state.get("questionnaire_summary_payload")
    if summary and (
        summary.get("pack_id") != selected_pack["pack_id"]
        or summary.get("scenario_id") != selected_scenario["scenario_id"]
    ):
        summary = None
    if run_clicked:
        with st.spinner("正在執行模擬並整理問卷摘要對照..."):
            summary = _run_summary_action(str(selected_pack["pack_id"]), str(selected_scenario["scenario_id"]))

    if not summary:
        st.info("請先選擇 pack 與情境，然後按下「執行模擬」。")
        return

    badge = '<span class="badge">研究預覽 / research only</span>' if bool(summary["research_only"]) else ""
    st.markdown(f"## {summary['scenario_label']} {badge}", unsafe_allow_html=True)
    st.markdown(
        (
            f"<div class='muted'>{summary['pack_name']} | {summary['survey_family']} | "
            f"wave {summary['survey_wave']} | {summary['country']}</div>"
        ),
        unsafe_allow_html=True,
    )
    st.caption(str(summary["narrative_hint"]))

    top_cols = st.columns(4)
    top_cols[0].metric("題目數", int(summary["question_count"]))
    top_cols[1].metric("真實樣本 raw n", int(summary["raw_n"]))
    top_cols[2].metric("加權樣本 weighted n", f"{float(summary['weighted_n']):,.1f}")
    top_cols[3].metric(
        "平均差異度",
        f"{float(summary['mean_js']):.4f}",
        help="這是用來衡量整份問卷的模擬分佈與真實分佈差多少；數值越小代表越接近。",
    )

    st.markdown('<div class="summary-panel">', unsafe_allow_html=True)
    summary_cols = st.columns(3)
    summary_cols[0].metric("模擬覆蓋題數", int(summary["supported_question_count"]))
    summary_cols[1].metric("可對照真實題數", int(summary["has_observed_comparison_count"]))
    summary_cols[2].metric("整體 match quality", str(summary["match_quality_label"]))
    st.write(_summary_quality_note(summary))
    closest = ", ".join(item["question_text"] for item in summary["closest_questions"]) or "無"
    farthest = ", ".join(item["question_text"] for item in summary["farthest_questions"]) or "無"
    st.markdown(f"**最接近真實的題目**：{closest}")
    st.markdown(f"**差距最大的題目**：{farthest}")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### 各題摘要卡")
    for index, question in enumerate(summary["questions"], start=1):
        _render_question_card(summary, question, index)


def render_question_detail_page() -> None:
    pack_id = st.session_state.get("detail_pack_id")
    scenario_id = st.session_state.get("detail_scenario_id")
    record_id = st.session_state.get("detail_record_id")
    if not pack_id or not scenario_id or not record_id:
        st.info("請先從問卷模擬總覽中選一題，再進入單題詳情。")
        return
    question = get_question_detail(str(pack_id), str(scenario_id), str(record_id))
    summary = build_questionnaire_summary(str(pack_id), str(scenario_id))
    st.subheader(PAGE_DETAIL)
    if st.button("返回問卷模擬總覽", width="stretch"):
        st.session_state[CURRENT_PAGE_KEY] = PAGE_SUMMARY
        st.rerun()
    st.markdown(f"## {question['question_text']}")
    st.markdown(
        f"<div class='muted'>{summary['scenario_label']} | {summary['pack_name']} | {summary['survey_family']}</div>",
        unsafe_allow_html=True,
    )
    if bool(summary["research_only"]):
        st.warning("這個 pack 目前是 research only。本頁只展示 within-pack 的 simulated vs observed 對照。")
    st.altair_chart(_distribution_chart(question), width="stretch")
    st.dataframe(_question_option_table(question), width="stretch", hide_index=True)
    metric_cols = st.columns(3)
    metric_cols[0].metric("真實樣本 raw n", int(question["raw_n"]))
    metric_cols[1].metric("加權樣本 weighted n", f"{float(question['weighted_n']):,.1f}")
    metric_cols[2].metric(
        "差異度 divergence",
        f"{float(question['divergence']):.4f}",
        help="這個數值用來衡量單題的模擬分佈與真實分佈差多少，越小越接近。",
    )
    st.markdown(f"**題目摘要**：{question['summary']}")
    st.markdown("**原始選項**")
    st.write(", ".join(question["options"]))


def render_questionnaire_demo() -> None:
    _inject_styles()
    if CURRENT_PAGE_KEY not in st.session_state:
        st.session_state[CURRENT_PAGE_KEY] = PAGE_SUMMARY

    st.markdown(
        '<div class="demo-kicker">Questionnaire summary | observed vs simulated | 中文 Demo</div>',
        unsafe_allow_html=True,
    )
    st.title(APP_TITLE)
    st.caption("這是對外展示用的 Demo UI，主軸是整份問卷的 simulated vs observed 對照，不是研究診斷控制台。")
    _render_help_hints()
    st.sidebar.markdown("### 導覽")
    if st.sidebar.button(PAGE_SUMMARY, width="stretch"):
        st.session_state[CURRENT_PAGE_KEY] = PAGE_SUMMARY
        st.rerun()
    detail_enabled = bool(
        st.session_state.get("detail_pack_id")
        and st.session_state.get("detail_scenario_id")
        and st.session_state.get("detail_record_id")
    )
    if st.sidebar.button(PAGE_DETAIL, width="stretch", disabled=not detail_enabled):
        st.session_state[CURRENT_PAGE_KEY] = PAGE_DETAIL
        st.rerun()
    st.sidebar.caption("v1 只包含問卷總覽與單題詳情兩頁。")

    page = str(st.session_state.get(CURRENT_PAGE_KEY, PAGE_SUMMARY))
    if page == PAGE_SUMMARY:
        render_questionnaire_summary_page()
    else:
        render_question_detail_page()
