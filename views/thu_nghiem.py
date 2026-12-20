"""So sánh truy xuất trên cùng câu hỏi, dữ liệu và mốc thời gian."""
import json

import streamlit as st

from taxrag.pipeline import PipelineConfig, answer_question, compare_generators
from taxrag.providers import modes, probe_qwen, ProviderFailure
from taxrag.services import get_reranker, get_settings, workspace
from taxrag.ui import render_answer, sample_notice

if not st.session_state.get("is_admin"):
    st.stop()
kb, demo = workspace()
settings = get_settings()
st.title("Phòng thực nghiệm")
sample_notice(demo)
st.write("So sánh các cách tìm căn cứ trên cùng một câu hỏi. Mỗi lượt giữ nguyên kho văn bản và số đoạn trả về.")
options = {
    "BM25 gốc": dict(method="bm25", expand_query=False),
    "BM25 mở rộng": dict(method="bm25"),
    "Bỏ lọc hiệu lực": dict(method="bm25", temporal_filter=False),
}
available = modes(settings, demo)
can_run_ai = "gemini" in available and st.session_state.is_admin
with st.expander("Gemini và Qwen · Kết nối và so sánh"):
    st.write("Gemini · " + (settings.gemini_model if "gemini" in available else "Chưa bật cho kho này"))
    st.write("Qwen · " + (settings.qwen_model if "qwen" in available else "Chưa bật cho kho này"))
    if "qwen" in available:
        if st.button("Kiểm tra kết nối Qwen"):
            try:
                if probe_qwen(settings):
                    st.success("Máy chủ nhận đúng tên mô hình.")
                else:
                    st.warning("Tên QWEN_MODEL không có trong danh sách mô hình.")
            except ProviderFailure:
                st.warning("Không kết nối được. Kiểm tra phiên Kaggle, URL và khóa truy cập.")
    st.caption("Hai mô hình nhận cùng các đoạn trích sau một lần truy xuất. Không tự chuyển mô hình khi lỗi.")
    if settings.qwen_extractive:
        st.caption("Qwen đang chọn đoạn nguyên văn. Để so sánh khả năng sinh câu trả lời, hãy dùng Qwen 7B và tắt QWEN_EXTRACTIVE.")
    if can_run_ai and "hybrid" in available:
        with st.form("generator_pair"):
            question = st.text_input("Câu hỏi cho cả hai mô hình", max_chars=2000)
            pair = st.form_submit_button("Chạy cả hai mô hình", type="primary")
        if pair and question.strip():
            cfg = PipelineConfig(method="hybrid" if kb.has_dense else "bm25",
                                 use_reranker=True, include_reference=False, include_unknown=False)
            with st.spinner("Đang đối chiếu hai mô hình…"):
                results = compare_generators(kb, question.strip(), settings, cfg, reranker=get_reranker())
            st.session_state.experiment = (demo, {k.capitalize(): v.to_dict() for k, v in results.items()},
                                           st.session_state.is_admin)
    else:
        st.caption("Để chạy so sánh, hãy cấu hình cả hai mô hình và đăng nhập quản trị.")
if kb.has_dense and can_run_ai:
    options["Dense"] = dict(method="dense")
    options["Hybrid · RRF"] = dict(method="hybrid")
    options["Hybrid + xếp hạng lại"] = dict(method="hybrid", use_reranker=True)
elif not kb.has_dense:
    st.caption("Kho hiện tại chưa có tìm kiếm ngữ nghĩa. So sánh Dense và Hybrid cần kho có embedding và khóa Gemini.")
else:
    st.caption("Muốn so sánh Dense và Hybrid, hãy đăng nhập quản trị và dùng kho có embedding cùng khóa Gemini.")
with st.form("compare", border=False):
    q = st.text_input("Câu hỏi thử nghiệm", "Khi cung cấp dịch vụ, DN cần lập HĐĐT khi nào?", max_chars=2000)
    modes = st.multiselect("Chọn từ 2 đến 4 cấu hình", list(options), default=list(options)[:2],
                           max_selections=4)
    k = st.slider("Số đoạn mỗi cấu hình", 1, 8, 3)
    parent = st.checkbox("Dùng toàn Điều khi có đoạn cha chứa phần tìm được")
    generate = st.checkbox("Dùng Gemini soạn câu trả lời để so sánh (có phí API)", disabled=not can_run_ai)
    run = st.form_submit_button("So sánh", type="primary", icon=":material/compare_arrows:")
if run:
    if not q.strip() or len(modes) < 2:
        st.warning("Nhập câu hỏi và chọn ít nhất hai cấu hình.")
        st.stop()
    if generate and "Bỏ lọc hiệu lực" in modes:
        st.warning("Chế độ bỏ lọc chỉ dùng để kiểm tra truy xuất. Hãy tắt sinh câu trả lời.")
        st.stop()
    records, vector = {}, None
    with st.spinner("Đang chạy từng cấu hình…"):
        if any(options[m]["method"] != "bm25" for m in modes):
            from taxrag.llm import embed_query
            try:
                vector = embed_query(settings, q)
            except Exception:
                st.error("Không tạo được vector câu hỏi. Hãy kiểm tra cấu hình hoặc thử BM25.")
                st.stop()
        for mode in modes:
            params = {"use_reranker": False, **options[mode]}
            cfg = PipelineConfig(**params, generate=generate and can_run_ai, final_k=k,
                                 context_mode="parent" if parent else "leaf",
                                 include_reference=False, include_unknown=False)
            records[mode] = answer_question(
                kb, q, settings, cfg, query_vector=vector,
                reranker=get_reranker() if cfg.use_reranker else None).to_dict()
    st.session_state.experiment = (demo, records, st.session_state.is_admin)
saved = st.session_state.get("experiment")
if saved and saved[0] == demo and (not saved[2] or st.session_state.is_admin):
    results = saved[1]
    st.divider()
    st.write("**Lần chạy gần nhất**")
    st.write(next(iter(results.values()))["question"])
    if next(iter(results.values()))["config"].get("comparison"):
        st.caption("Cùng nguồn, không dùng mô hình dự phòng. Thời gian sinh được tính riêng.")
    else:
        st.caption("Thời gian mỗi lượt không tính bước tạo vector câu hỏi dùng chung. Điểm của các thuật toán khác thang đo.")
    for i, (mode, res) in enumerate(results.items()):
        if i % 2 == 0:
            columns = st.columns(2, gap="medium")
        with columns[i % 2]:
            st.subheader(mode, anchor=False)
            if not res["config"]["temporal_filter"]:
                st.warning("Đối chứng có thể chứa văn bản hết hiệu lực.")
            st.caption(f'{res["allowed_documents"]} văn bản sau lọc · {res["timings"]["total_ms"]:.1f} ms')
            if res["config"].get("comparison"):
                st.caption(f'Sinh câu trả lời · {res["timings"].get("generate_ms", 0)/1000:.2f} giây')
            render_answer(res, research=True)
    st.download_button("Tải kết quả JSON", json.dumps(results, ensure_ascii=False, indent=2, default=str),
                       "taxrag-comparison.json", mime="application/json")
