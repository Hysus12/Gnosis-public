from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st
import yaml

from spbce.inference.mvp import MvpInferenceEngine
from spbce.operator.deliverables import assess_delivery_readiness, summarize_problem_questions
from spbce.operator.workflow import (
    build_project_input_from_operator_form,
    dump_project_input_yaml,
    project_input_to_operator_state,
)
from spbce.schema.project import ProjectInput, ProjectOutput
from spbce.ui.questionnaire_demo import APP_TITLE, render_questionnaire_demo

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "reports" / "operator_console_runs"
SAMPLE_PROJECTS = {
    "Pilot MVP sample": REPO_ROOT / "configs" / "pilot_mvp_sample.yaml",
    "English Pew sample": REPO_ROOT / "configs" / "samples" / "sample_en_pew_policy_topline.yaml",
    "Chinese TEDS sample": REPO_ROOT / "configs" / "samples" / "sample_zh_teds2018_se01.yaml",
}


def _default_question_rows() -> list[dict[str, Any]]:
    return [
        {
            "question_id": f"q{i}",
            "question_text": "",
            "question_type": "single_choice",
            "options": "",
            "tags": "",
            "theme": "",
            "scoring_direction": "positive_high",
            "decision_weight": 1.0,
        }
        for i in range(1, 8)
    ]


def _default_segment_rows() -> list[dict[str, Any]]:
    return [
        {
            "segment_id": f"segment_{i}",
            "segment_name": "",
            "demographic_description": "",
            "psychographic_description": "",
            "behavioral_description": "",
            "estimated_weight": None,
            "region": "",
            "ideology": "",
        }
        for i in range(1, 3)
    ]


def _default_variant_rows() -> list[dict[str, Any]]:
    return [
        {
            "variant_id": "variant_1",
            "variant_name": "",
            "variant_description": "",
            "price": None,
            "message": "",
            "feature": "",
        }
    ]


def _ensure_state() -> None:
    defaults = {
        "client_name": "",
        "project_name": "",
        "product_name": "",
        "product_brief": "",
        "category": "",
        "category_hints": "",
        "questions": _default_question_rows(),
        "segments": _default_segment_rows(),
        "variants": _default_variant_rows(),
        "synthetic_respondent_count": 500,
        "random_seed": 42,
        "latent_profile_strength": 0.85,
        "max_retry_attempts": 1,
        "fallback_min_confidence": None,
        "operator_notes": "",
        "last_valid_project_yaml": "",
        "last_output_dir": str(DEFAULT_OUTPUT_ROOT),
        "last_run_manifest": {},
        "last_run_output": None,
        "env_file": "",
        "disable_remote_llm": False,
        "llm_num_samples": 4,
        "request_timeout_seconds": 30.0,
        "loaded_sample_key": "",
        "loaded_upload_name": "",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _load_project_into_state(project_path: Path) -> None:
    project = ProjectInput.model_validate(yaml.safe_load(project_path.read_text(encoding="utf-8")))
    state = project_input_to_operator_state(project)
    for key, value in state.items():
        st.session_state[key] = value


def _load_uploaded_project(uploaded_file: Any) -> None:
    text = uploaded_file.getvalue().decode("utf-8")
    if uploaded_file.name.lower().endswith(".json"):
        payload = json.loads(text)
    else:
        payload = yaml.safe_load(text)
    state = project_input_to_operator_state(ProjectInput.model_validate(payload))
    for key, value in state.items():
        st.session_state[key] = value


def _rows_from_editor(value: Any) -> list[dict[str, Any]]:
    if hasattr(value, "to_dict"):
        return list(value.to_dict(orient="records"))
    return list(value)


def _build_project_from_state() -> tuple[Any | None, str | None]:
    try:
        project = build_project_input_from_operator_form(
            client_name=st.session_state.client_name,
            project_name=st.session_state.project_name,
            product_name=st.session_state.product_name,
            product_brief=st.session_state.product_brief,
            category=st.session_state.category,
            category_hints=st.session_state.category_hints,
            questions=_rows_from_editor(st.session_state.questions),
            segments=_rows_from_editor(st.session_state.segments),
            variants=_rows_from_editor(st.session_state.variants),
            synthetic_respondent_count=int(st.session_state.synthetic_respondent_count),
            random_seed=int(st.session_state.random_seed),
            latent_profile_strength=float(st.session_state.latent_profile_strength),
            max_retry_attempts=int(st.session_state.max_retry_attempts),
            fallback_min_confidence=(
                float(st.session_state.fallback_min_confidence)
                if st.session_state.fallback_min_confidence not in (None, "", "null")
                else None
            ),
            operator_notes=st.session_state.operator_notes,
        )
    except Exception as exc:  # pragma: no cover
        return None, str(exc)
    return project, None


def _render_sidebar() -> None:
    st.sidebar.header("Project Intake")
    selected_sample = st.sidebar.selectbox(
        "Load existing sample",
        options=[""] + list(SAMPLE_PROJECTS),
        index=0,
    )
    if st.sidebar.button("Load selected sample") and selected_sample:
        _load_project_into_state(SAMPLE_PROJECTS[selected_sample])
        st.session_state.loaded_sample_key = selected_sample
        st.sidebar.success(f"Loaded {selected_sample}.")

    uploaded_file = st.sidebar.file_uploader(
        "Import YAML / JSON project spec",
        type=["yaml", "yml", "json"],
    )
    if st.sidebar.button("Import uploaded spec") and uploaded_file is not None:
        _load_uploaded_project(uploaded_file)
        st.session_state.loaded_upload_name = uploaded_file.name
        st.sidebar.success(f"Imported {uploaded_file.name}.")

    st.sidebar.header("Run Settings")
    st.session_state.env_file = st.sidebar.text_input(
        "Optional env file",
        value=st.session_state.env_file,
        help="Leave blank to use the repo default runtime env discovery.",
    )
    st.session_state.last_output_dir = st.sidebar.text_input(
        "Output directory",
        value=st.session_state.last_output_dir,
        help="執行後的 artifact 會寫到這個目錄下。",
    )
    st.session_state.llm_num_samples = st.sidebar.slider(
        "LLM samples per prompt template",
        min_value=1,
        max_value=6,
        value=int(st.session_state.llm_num_samples),
        help="同一個 prompt template 會抽樣幾次。數量越高通常越穩，但速度較慢。",
    )
    st.session_state.request_timeout_seconds = st.sidebar.slider(
        "Request timeout (seconds)",
        min_value=10,
        max_value=120,
        value=int(float(st.session_state.request_timeout_seconds)),
        help="單次遠端請求等待多久才視為 timeout。",
    )
    st.session_state.disable_remote_llm = st.sidebar.checkbox(
        "Disable remote LLM",
        value=bool(st.session_state.disable_remote_llm),
        help="僅用於 dry run 或本地 fallback 測試；正式執行時通常保持未勾選。",
    )


def _render_project_form() -> None:
    st.subheader("1. Project Setup")
    col1, col2 = st.columns(2)
    with col1:
        st.session_state.client_name = st.text_input(
            "Client name",
            st.session_state.client_name,
            help="客戶或委託單位名稱，用於報告標頭與輸出檔案識別。",
        )
        st.session_state.project_name = st.text_input(
            "Project name",
            st.session_state.project_name,
            help="這次研究或模擬任務的名稱。建議填一個簡短、可辨識的專案名。",
        )
        st.session_state.product_name = st.text_input(
            "Product / service name",
            st.session_state.product_name,
            help="要被評估、測試或描述的產品 / 服務名稱。",
        )
        st.session_state.category = st.text_input(
            "Category",
            st.session_state.category,
            help="產品所屬的大類別，例如金融服務、消費電子、電商平台。",
        )
    with col2:
        st.session_state.category_hints = st.text_input(
            "Category hints (comma separated)",
            st.session_state.category_hints,
            help="補充分類線索，用逗號分隔。可填競品、子品類、使用情境等關鍵詞。",
        )
        st.session_state.synthetic_respondent_count = st.number_input(
            "Synthetic respondent count",
            min_value=100,
            max_value=5000,
            value=int(st.session_state.synthetic_respondent_count),
            step=100,
            help="要產生多少模擬受訪者。數量越大通常越穩定，但執行時間也會增加。",
        )
        st.session_state.random_seed = st.number_input(
            "Random seed",
            min_value=1,
            max_value=999999,
            value=int(st.session_state.random_seed),
            help="固定隨機種子可讓結果更容易重現。",
        )
        st.session_state.latent_profile_strength = st.slider(
            "Latent profile strength",
            min_value=0.1,
            max_value=3.0,
            value=float(st.session_state.latent_profile_strength),
            help="控制潛在人群輪廓的差異強度。越高代表模擬族群差異越明顯。",
        )
    st.session_state.product_brief = st.text_area(
        "Product / service brief",
        st.session_state.product_brief,
        height=120,
        help="用 3-8 句描述產品、目標使用者、使用場景與主要賣點。",
    )
    st.session_state.operator_notes = st.text_area(
        "Internal operator notes",
        st.session_state.operator_notes,
        height=100,
        help="內部備註欄位，不會改變外部問卷內容，但可保留操作上的上下文。",
    )
    if st.button(
        "Demo setup",
        type="secondary",
        help="載入一組完整 demo project，會自動填入 Project Setup、Survey Builder、Segment Builder、Variant Builder。",
    ):
        _load_project_into_state(SAMPLE_PROJECTS["Pilot MVP sample"])
        st.session_state.loaded_sample_key = "Pilot MVP sample"
        st.success("Demo setup loaded from Pilot MVP sample.")
        st.rerun()


def _render_survey_builder() -> None:
    st.subheader("2. Survey Builder")
    st.caption("Support: 7-15 closed-ended questions. Options and tags are comma separated.")
    st.session_state.questions = st.data_editor(
        st.session_state.questions,
        num_rows="dynamic",
        use_container_width=True,
        key="questions_editor",
        column_config={
            "question_type": st.column_config.SelectboxColumn(
                "question_type",
                options=["single_choice", "likert", "ordinal"],
            ),
            "scoring_direction": st.column_config.SelectboxColumn(
                "scoring_direction",
                options=["positive_high", "positive_low", "neutral"],
            ),
            "decision_weight": st.column_config.NumberColumn(
                "decision_weight",
                min_value=0.1,
                max_value=10.0,
                step=0.1,
            ),
        },
    )


def _render_segment_builder() -> None:
    st.subheader("3. Segment Builder")
    st.caption("Define 1-3 target segments. Region and ideology feed the structured population context.")
    st.session_state.segments = st.data_editor(
        st.session_state.segments,
        num_rows="dynamic",
        use_container_width=True,
        key="segments_editor",
        column_config={
            "segment_id": st.column_config.TextColumn(
                "segment_id",
                help="內部識別碼，用來穩定引用這個 segment。",
            ),
            "segment_name": st.column_config.TextColumn(
                "segment_name",
                help="這群人的簡短名稱，例如價格敏感新手投資者。",
            ),
            "demographic_description": st.column_config.TextColumn(
                "demographic_description",
                help="人口特徵描述，例如年齡、性別、教育、收入、家庭階段。",
            ),
            "psychographic_description": st.column_config.TextColumn(
                "psychographic_description",
                help="心理與態度特徵，例如保守、重視品牌、願意冒險。",
            ),
            "behavioral_description": st.column_config.TextColumn(
                "behavioral_description",
                help="行為習慣描述，例如常用手機下單、每週比價、偏好訂閱制。",
            ),
            "estimated_weight": st.column_config.NumberColumn(
                "estimated_weight",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                help="你估計這群人在整體目標市場中的占比，例如 0.35 代表 35%。",
            ),
            "region": st.column_config.TextColumn(
                "region",
                help="這群人主要所在地區，例如 Taiwan、US urban、Western Europe。",
            ),
            "ideology": st.column_config.TextColumn(
                "ideology",
                help="若產品或議題與價值觀相關，可填 moderate、conservative、progressive 等。",
            ),
        },
    )


def _render_variant_builder() -> None:
    st.subheader("4. Variant Builder")
    st.caption("Optional. Leave rows blank if the project has no variants.")
    st.session_state.variants = st.data_editor(
        st.session_state.variants,
        num_rows="dynamic",
        use_container_width=True,
        key="variants_editor",
        column_config={
            "variant_id": st.column_config.TextColumn(
                "variant_id",
                help="版本的內部識別碼，用來在輸出中穩定引用。",
            ),
            "variant_name": st.column_config.TextColumn(
                "variant_name",
                help="版本名稱，例如免費版、高階方案、A 版文案。",
            ),
            "variant_description": st.column_config.TextColumn(
                "variant_description",
                help="用一句到幾句話描述這個版本是什麼。",
            ),
            "price": st.column_config.NumberColumn(
                "price",
                help="這個版本的價格。若 sample 中是數字，這裡會以數值欄位顯示。",
            ),
            "message": st.column_config.TextColumn(
                "message",
                help="對外主訊息或主文案，例如主打省時、更安全、透明度更高。",
            ),
            "feature": st.column_config.TextColumn(
                "feature",
                help="這個版本最重要的功能或差異點，例如免運、專人顧問、即時通知。",
            ),
        },
    )
    col1, col2 = st.columns(2)
    with col1:
        st.session_state.max_retry_attempts = st.number_input(
            "Max retry attempts",
            min_value=0,
            max_value=5,
            value=int(st.session_state.max_retry_attempts),
            help="單題失敗時最多重試幾次。",
        )
    with col2:
        fallback_value = (
            "" if st.session_state.fallback_min_confidence is None else st.session_state.fallback_min_confidence
        )
        st.session_state.fallback_min_confidence = st.text_input(
            "Fallback min confidence (optional 0-1)",
            value=fallback_value,
            help="低於這個信心門檻時，可切換到 fallback 邏輯。留白代表不強制設定。",
        )


def _render_validation_and_run() -> None:
    st.subheader("5. Validate And Run")
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("Validate project", type="secondary"):
            project, error = _build_project_from_state()
            if error:
                st.error(error)
            else:
                st.session_state.last_valid_project_yaml = dump_project_input_yaml(project)
                st.success("Project spec is valid.")
    with col2:
        if st.button("Run project", type="primary"):
            project, error = _build_project_from_state()
            if error:
                st.error(error)
            else:
                output_dir = Path(st.session_state.last_output_dir) / project.project_id
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "project_input.yaml").write_text(
                    dump_project_input_yaml(project),
                    encoding="utf-8",
                )
                with st.spinner("Running project orchestration and exporting artifacts..."):
                    engine = MvpInferenceEngine(
                        env_file=st.session_state.env_file or None,
                        disable_remote_llm=bool(st.session_state.disable_remote_llm),
                        llm_num_samples=int(st.session_state.llm_num_samples),
                        request_timeout_seconds=float(st.session_state.request_timeout_seconds),
                    )
                    run_result = engine.run_project_to_directory(
                        project_input=project,
                        output_dir=output_dir,
                    )
                st.session_state.last_valid_project_yaml = dump_project_input_yaml(project)
                st.session_state.last_run_manifest = run_result.export_manifest
                st.session_state.last_run_output = run_result.project_output.model_dump(mode="json")
                st.success(f"Run completed. Artifacts exported to {output_dir}")

    if st.session_state.last_valid_project_yaml:
        st.download_button(
            "Download validated project YAML",
            data=st.session_state.last_valid_project_yaml,
            file_name="project_input.yaml",
            mime="text/yaml",
        )
        with st.expander("Validated YAML preview"):
            st.code(st.session_state.last_valid_project_yaml, language="yaml")


def _render_run_review() -> None:
    if not st.session_state.last_run_output:
        return
    output = ProjectOutput.model_validate(st.session_state.last_run_output)
    readiness = assess_delivery_readiness(output)
    problem_questions = summarize_problem_questions(output)
    quality = output.diagnostics.output_quality
    api_usage = output.diagnostics.api_usage
    latency = output.diagnostics.latency

    st.subheader("6. QA / Diagnostics Review")
    status_color = {
        "deliverable": "green",
        "needs_review": "orange",
        "not_recommended": "red",
    }[readiness["status"]]
    st.markdown(f"**Delivery status:** :{status_color}[{readiness['label']}]")
    metric_cols = st.columns(6)
    metric_cols[0].metric("Fallback rate", f"{quality.fallback_rate:.1%}")
    metric_cols[1].metric("Invalid rate", f"{quality.invalid_output_rate:.1%}")
    metric_cols[2].metric("Final text rate", f"{quality.final_text_present_rate:.1%}")
    metric_cols[3].metric("Schema compliance", f"{quality.response_schema_compliance:.1%}")
    metric_cols[4].metric("Estimated cost", f"${api_usage.estimated_api_cost_usd:.4f}")
    metric_cols[5].metric("Runtime", f"{latency.total_runtime_seconds:.1f}s")

    if readiness["block_reasons"]:
        st.error("\n".join(readiness["block_reasons"]))
    if readiness["review_reasons"]:
        st.warning("\n".join(readiness["review_reasons"]))

    qa_cols = st.columns(2)
    with qa_cols[0]:
        st.markdown("**Fallback events**")
        if quality.fallback_events:
            st.dataframe(quality.fallback_events, use_container_width=True)
        else:
            st.caption("No fallbacks recorded.")
        st.markdown("**Low-stability or problematic questions**")
        if problem_questions:
            st.dataframe(problem_questions, use_container_width=True)
        else:
            st.caption("No flagged questions.")
    with qa_cols[1]:
        st.markdown("**Slowest requests**")
        st.dataframe(latency.slowest_requests, use_container_width=True)
        st.markdown("**Artifact manifest**")
        st.json(st.session_state.last_run_manifest)


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    app_mode = st.sidebar.radio(
        "模式 App mode",
        ["問卷模擬 Demo UI v1", "Legacy Ops Console"],
        index=0,
        help="預設進入對外展示用的問卷模擬 Demo；另一個模式是內部用的 legacy ops console。",
    )
    if app_mode == "問卷模擬 Demo UI v1":
        render_questionnaire_demo()
        return

    _ensure_state()
    _render_sidebar()
    st.title("Priora Internal Survey Ops Console")
    st.caption("Internal operator tool for project intake, segment setup, model runs, QA review, and deliverable export.")
    st.info(
        "最短操作流程：1. 填 Project Setup。2. 在 Survey Builder 至少填 7 題封閉式題目。"
        " 3. Segment Builder 至少填 1 個 segment。4. 先按 Validate project，再按 Run project。"
    )
    _render_project_form()
    _render_survey_builder()
    _render_segment_builder()
    _render_variant_builder()
    _render_validation_and_run()
    _render_run_review()


if __name__ == "__main__":
    main()
