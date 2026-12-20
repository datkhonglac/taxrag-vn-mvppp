"""Tra cứu cho doanh nghiệp. Chỉ nối thông tin khi người dùng chủ động chọn."""
import uuid

import streamlit as st

from taxrag.config import TAX_CATEGORIES
from taxrag.pipeline import PipelineConfig, answer_question
from taxrag.providers import LABELS, modes
from taxrag.query import join_followup
from taxrag.services import get_reranker, get_settings, log_query, set_feedback, workspace
from taxrag.temporal import vietnam_today
from taxrag.ui import hero, render_answer, render_user, sample_notice

EXAMPLES = [
    ("Thuế GTGT", "Hàng xuất khẩu cần điều kiện gì để áp dụng thuế suất 0%?", "percent"),
    ("Hóa đơn điện tử", "Công ty cung cấp dịch vụ thì khi nào cần lập hóa đơn?", "receipt_long"),
    ("Khai và nộp thuế", "Hạn nộp hồ sơ khai thuế theo quý là ngày nào?", "calendar_month"),
]
state = st.session_state
settings = get_settings()
kb, demo = workspace()
choices = modes(settings, demo)
current = state.get("current")
if current and current["demo"] != demo:
    for key in ("history", "current", "followup"):
        state.pop(key, None)
    current = None


def reset():
    for key in ("current", "followup", "draft", "qa_day", "qa_topics", "qa_ref", "qa_unknown"):
        state.pop(key, None)


def fill(idx):
    state["draft"] = EXAMPLES[idx][1]
    state["qa_topics"] = []


def edit_question():
    state["draft"] = state.current["question"]
    state.pop("followup", None)
    state.pop("current", None)


def feedback(key):
    value = state.get(key)
    if value is not None:
        set_feedback(state.current.get("log_id"), int(value))


if state.pop("clear_draft", False):
    state["draft"] = ""
if not current:
    hero()
else:
    with st.container(key="newquery"):
        st.button("Câu hỏi mới", icon=":material/add:", on_click=reset)
    render_user(current["question"])
    sample_notice(demo)
    render_answer(current["result"], feedback_key=current["key"] if current.get("log_id") else None,
                  on_feedback=feedback)
    if not demo:
        st.caption("Kết quả để tham khảo. Hãy đối chiếu văn bản gốc trước khi áp dụng.")
    if not state.get("followup"):
        with st.container(horizontal=True):
            st.button("Sửa câu hỏi", icon=":material/edit:", on_click=edit_question)
            if st.button("Bổ sung cho câu hỏi này", icon=":material/short_text:"):
                state.followup = current["question"]
                st.rerun()

followup = bool(state.get("followup"))
if followup:
    st.info("Dữ kiện bạn nhập sẽ được ghép với câu hỏi trên. Chọn Câu hỏi mới để bắt đầu lại.")

with st.container(key="composer"), st.form("question_form", border=False):
    draft = st.text_area("Câu hỏi về thuế", key="draft", height=98, label_visibility="collapsed",
                 placeholder="Nhập thêm dữ kiện…" if followup else
                 "Ví dụ, công ty tôi vừa thành lập, có được khai thuế GTGT theo quý không?")
    provider = "search"
    if len(choices) > 1:
        with st.container(key="modelchoice"):
            provider = st.radio("Chế độ trả lời", choices, format_func=LABELS.get,
                                horizontal=True, key="qa_provider", label_visibility="collapsed")
    with st.container(key="controls"):
        left, middle, right = st.columns([1.4, 1.4, 1], gap="small")
        with left.popover("Chủ đề",
                          icon=":material/tune:", use_container_width=True):
            cats = st.multiselect("Chủ đề", TAX_CATEGORIES, key="qa_topics",
                                  placeholder="Tất cả chủ đề")
            include_ref = st.toggle("Thêm công văn, hỏi đáp tham khảo", key="qa_ref")
            unknown = st.toggle("Thêm văn bản chưa rõ hiệu lực", key="qa_unknown")
            log = False
            if not demo:
                log = st.toggle("Cho phép lưu câu hỏi và kết quả để nhóm nghiên cứu đánh giá",
                                key="qa_log")
        with middle.popover("Ngày áp dụng",
                            icon=":material/calendar_today:", use_container_width=True):
            st.caption("Để trống để dùng mốc trong câu hỏi, hoặc hôm nay nếu bạn không nêu ngày.")
            as_of = st.date_input("Ưu tiên ngày này", value=None, format="DD/MM/YYYY",
                                  min_value=vietnam_today().replace(year=1992, month=1, day=1),
                                  key="qa_day")
        with right:
            submitted = st.form_submit_button("Tra cứu", type="primary", icon=":material/arrow_upward:",
                                              use_container_width=True)
if cats or as_of:
    st.caption("Bộ lọc đã áp dụng · " + " · ".join([*(cats or []), *([as_of.strftime("%d/%m/%Y")] if as_of else [])]))
if submitted and not draft.strip():
    st.warning("Bạn hãy nhập câu hỏi hoặc chọn một gợi ý bên dưới.")
elif submitted:
    question = join_followup(state.followup, draft) if followup else draft.strip()
    if len(question) > 2000:
        st.warning("Hãy rút gọn câu hỏi và phần bổ sung xuống dưới 2.000 ký tự.")
        st.stop()
    state["clear_draft"] = True
    state.pop("followup", None)
    use_ai = provider != "search"
    cfg = PipelineConfig(provider=provider,
        method=settings.retrieval_method if kb.has_dense else "bm25",
        use_reranker=settings.use_reranker and provider in {"gemini", "hybrid"},
        candidate_k=settings.candidate_k, final_k=settings.final_k if use_ai else 3,
        tax_categories=list(cats) or None, as_of=as_of,
        include_reference=include_ref, include_unknown=unknown, generate=use_ai,
    )
    with st.spinner("Đang tìm và đối chiếu các điều khoản…"):
        result = answer_question(kb, question, settings, cfg,
                                 reranker=get_reranker() if cfg.use_reranker else None).to_dict()
    log_id = None
    if not demo and log:
        log_id = log_query({
            "session_id": state.setdefault("session_id", str(uuid.uuid4())), "question": question,
            "as_of_label": result["query_time"].get("label"), "status": result["answer"]["status"],
            "answer": result["answer"], "config": result["config"],
            "sources": [{"n": s["n"], "document_number": s["document"].get("document_number"),
                         "path": s["chunk"].get("path"), "chunk_id": s["chunk"].get("id"),
                         "candidate": s["candidate"]} for s in result["sources"]],
            "latency_ms": int(result["timings"]["total_ms"]),
        })
    state.current = {"question": question, "result": result, "demo": demo,
                     "key": f"fb_{uuid.uuid4().hex}", "log_id": log_id}
    state.history = [state.current] + state.get("history", [])[:4]
    st.rerun()

if not current:
    sample_notice(demo)
if "hybrid" in choices and settings.qwen_extractive:
    st.caption("Hybrid dùng Qwen để chọn nguồn, Gemini để đọc toàn bộ ngữ cảnh và soạn câu trả lời. "
               "Chọn Qwen nếu bạn chỉ muốn xem trích đoạn trên máy chủ Qwen.")
elif "hybrid" in choices:
    st.caption("Hybrid dùng Gemini để xếp hạng nguồn và Qwen để soạn câu trả lời. "
               "Gemini trả lời thay nếu Qwen gặp lỗi kỹ thuật. Chọn một mô hình để chỉ gửi dữ liệu cho mô hình đó.")
elif "qwen" in choices:
    role = "Chọn đoạn nguyên văn." if settings.qwen_extractive else "Tìm nguồn theo từ khóa."
    st.caption(f"Qwen · {settings.qwen_model} · {role}")
elif "gemini" in choices:
    st.caption("Gemini nhận câu hỏi và đoạn trích. Không nhập thông tin nhận diện khách hàng.")
if not current:
    st.markdown('<div class="examples-title">Thử một tình huống</div>', unsafe_allow_html=True)
    for idx, (topic, example, icon) in enumerate(EXAMPLES):
        with st.container(key=f"example{idx}"):
            st.button(f"**{topic}**  \n{example}", key=f"choose_{idx}", icon=f":material/{icon}:",
                      on_click=fill, args=(idx,), use_container_width=True)
