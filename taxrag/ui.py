"""Thành phần giao diện dùng chung: CSS, huy hiệu, thẻ căn cứ pháp lý, câu trả lời."""

from __future__ import annotations

import html
from base64 import b64encode
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import streamlit as st

from .generation import STATUSES

ASSETS = Path(__file__).resolve().parents[1] / "assets"


@lru_cache
def art():
    return b64encode((ASSETS / "pho.svg").read_bytes()).decode("ascii")


STATUS_STYLE = {
    "answered": "b-ok", "partial": "b-warn", "need_more_info": "b-warn",
    "insufficient_evidence": "b-muted", "conflicting_sources": "b-bad",
    "out_of_scope": "b-muted", "declined": "b-bad", "error": "b-bad",
}
VALIDITY_LABEL = {
    "in_force": ("Còn hiệu lực", "b-ok"),
    "unknown": ("Chưa rõ hiệu lực", "b-warn"),
    "expired": ("Hết hiệu lực", "b-bad"),
    "not_yet": ("Chưa có hiệu lực", "b-warn"),
}

e = html.escape


def inject_css() -> None:
    css = "".join((ASSETS / f).read_text(encoding="utf-8") for f in ("answer.css", "theme.css"))
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def brand():
    st.markdown("""<div class="tr-brand"><svg width="39" height="39" viewBox="0 0 40 40">
<rect width="40" height="40" rx="12" fill="#135643"/>
<path d="M7 11q6-1 12 4v16q-5-5-12-4zM33 11q-6-1-12 4v16q6-5 12-4z" fill="#fffae9"/>
<path d="M12 7q5 0 8 5q3-5 8-5" stroke="#e9ad65" stroke-width="3" fill="none"/></svg>
<div>TaxRAG <i>VN</i></div></div>""", unsafe_allow_html=True)


def hero(*, waiting: bool = False):
    intro = ("Tra cứu thuế GTGT, hóa đơn điện tử và thủ tục khai, nộp thuế theo văn bản của bạn."
             if waiting else "Hãy kể tình huống của bạn. TaxRAG sẽ tìm các điều khoản liên quan để bạn đối chiếu.")
    st.markdown(f'<div class="welcome"><div><div class="eyebrow">Trợ lý thuế cho doanh nghiệp nhỏ và vừa</div>'
                '<h1>Bạn cần hỏi gì <em>về thuế?</em></h1>'
                f'<p>{intro}</p>'
                f'</div><img alt="" src="data:image/svg+xml;base64,{art()}"></div>', unsafe_allow_html=True)


def empty_workspace(*, configured, offline, admin, reload):
    hero(waiting=True)
    with st.container(key="firstuse"):
        st.markdown('<div class="eyebrow">Tra cứu ngay</div>', unsafe_allow_html=True)
        st.subheader("Bạn đã có văn bản?", anchor=False)
        st.write("Tải tệp lên để tìm điều khoản hoặc đặt câu hỏi. Tài liệu chỉ dùng trong phiên này, "
                 "tách biệt với thư viện chung.")
        if st.button("Mở tài liệu riêng", icon=":material/upload_file:", type="primary"):
            st.switch_page("views/tai_lieu_rieng.py")
        st.caption("PDF · HTML · TXT  ·  Tối đa 5 tệp, tổng 30 MB")
    with st.container(key="waitlibrary"):
        if offline and configured:
            title = "Thư viện chung tạm thời chưa kết nối được"
            detail = "Bạn có thể thử lại sau hoặc dùng tài liệu riêng trong lúc chờ."
        else:
            title = "Thư viện chung chưa có văn bản"
            detail = "Khi nhóm quản trị nạp văn bản, bạn có thể đặt câu hỏi tại đây."
        st.markdown(f"**{title}**")
        st.caption(detail)
        if admin:
            st.page_link("views/quan_tri.py", label="Mở quản trị dữ liệu", icon=":material/library_add:")
        else:
            st.caption("Nếu bạn phụ trách dữ liệu, hãy mở Quản trị ở thanh bên để đăng nhập.")
        st.button("Tải lại thư viện", icon=":material/refresh:", on_click=reload)


def sample_notice(demo: bool):
    if demo:
        st.markdown('<div class="demo"><b>Bản dùng thử</b> Văn bản giả lập để kiểm thử. '
                    'Không dùng để kê khai thuế.</div>', unsafe_allow_html=True)


def badge(text: str, style: str = "b-info") -> str:
    return f'<span class="tr-badge {style}">{e(text)}</span>'


def _fmt_date(v: Any) -> str:
    if not v:
        return ""
    s = str(v)[:10]
    try:
        y, m, d = s.split("-")
        return f"{d}/{m}/{y}"
    except ValueError:
        return s


def citation_cards(sources: list[dict[str, Any]], cited: list[int] | None = None) -> None:
    if not sources:
        return
    cited_set = set(cited or [])
    cards = []
    for s in sources:
        if cited_set and s["n"] not in cited_set:
            continue
        doc, ch = s["document"], s["chunk"]
        label, style = VALIDITY_LABEL.get(s.get("validity_status", "unknown"), ("Chưa rõ", "b-warn"))
        title = f'{doc.get("document_type", "")} {doc.get("document_number", "")}'.strip()
        url = doc.get("source_url")
        link = ""
        if url and url.lower().startswith(("https://", "http://")):
            link = f'<a href="{e(url)}" target="_blank" rel="noopener noreferrer">Văn bản gốc ↗</a>'
        prov = " › ".join(x for x in [
            f'Điều {ch["article"]}' if ch.get("article") else "",
            f'Khoản {ch["clause"]}' if ch.get("clause") else "",
            f'Điểm {ch["point"]}' if ch.get("point") else "",
        ] if x) or ch.get("heading") or "Đoạn văn bản"
        page = f' · tr. {ch["page_start"]}' if ch.get("page_start") else ""
        meta = [badge(label, style)]
        if doc.get("reference_only"):
            meta.append(badge("Chỉ tham khảo", "b-muted"))
        eff = _fmt_date(doc.get("effective_date"))
        if eff:
            meta.append(f"từ {eff}")
        cards.append(
            f'<div class="tr-card"><div class="t"><span>[{s["n"]}] {e(title)}</span>{link}</div>'
            f'<div class="p">{e(prov)}{e(page)}</div><div class="m">{"".join(meta)}</div></div>')
    if cards:
        st.markdown(f'<div class="tr-cards">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_user(text: str) -> None:
    st.markdown(f'<div class="tr-user">{e(text)}</div>', unsafe_allow_html=True)


def render_answer(
    result: dict[str, Any],
    *,
    research: bool = False,
    feedback_key: str | None = None,
    on_feedback: Callable[[str], None] | None = None,
) -> None:
    ans = result.get("answer", {})
    status = ans.get("status", "answered")
    qt = result.get("query_time", {})
    badges = [badge(STATUSES.get(status, status), STATUS_STYLE.get(status, "b-info"))]
    cfg = result.get("config", {})
    if cfg.get("actual_rerank") and (cfg.get("provider") == "hybrid" or cfg.get("comparison")):
        badges.append(badge("Gemini đã xếp hạng nguồn", "b-info"))
    if cfg.get("selected_source") and cfg.get("actual_provider") == "gemini":
        badges.append(badge(f'Qwen gợi ý nguồn [{cfg["selected_source"]}]', "b-info"))
    if cfg.get("actual_model"):
        badges.append(badge(cfg["actual_model"], "b-muted"))
    if cfg.get("qwen_strategy") == "extractive" and cfg.get("actual_provider") == "qwen":
        badges.append(badge("Chọn đoạn nguyên văn", "b-info"))
    if cfg.get("fallback_reason") and cfg.get("actual_provider") == "gemini":
        badges.append(badge("Gemini dự phòng", "b-warn"))
    if qt.get("label") and not result.get("config", {}).get("private_mode"):
        badges.append(badge(f"Mốc tra cứu · {qt['label']}", "b-info"))
    if research and result.get("timings", {}).get("total_ms"):
        badges.append(badge(f'{result["timings"]["total_ms"] / 1000:.1f} giây', "b-muted"))
    st.markdown(f'<div class="tr-badges">{"".join(badges)}</div>', unsafe_allow_html=True)

    if status == "retrieved":
        st.caption("Chỉ tìm kiếm trong văn bản. Chưa sử dụng AI để kết luận.")
    elif ans.get("markdown"):
        st.markdown(ans["markdown"])

    for w in (ans.get("warnings") or []) + (result.get("warnings") or []):
        st.markdown(f'<div class="tr-callout">{e(w)}</div>', unsafe_allow_html=True)

    sources = result.get("sources") or []
    if status == "retrieved":
        for source in sources:
            citation_cards([source])
            ch = source["chunk"]
            if ch.get("context"):
                st.caption(ch["context"])
            st.markdown(f'<div class="tr-src">{e(ch.get("content", ""))}</div>', unsafe_allow_html=True)
        if research:
            render_research_panel(result)
        return
    if status not in ("out_of_scope", "declined", "insufficient_evidence"):
        citation_cards(sources, ans.get("cited_sources"))
        for source in sources:
            if source.get("verified_quote"):
                st.markdown(f'<div class="tr-src">[{source["n"]}] “{e(source["verified_quote"])}”</div>',
                            unsafe_allow_html=True)

                if cfg.get("qwen_strategy") == "extractive" and cfg["actual_provider"] == "qwen":
                    with st.expander("Đọc đầy đủ phần có câu được chọn", expanded=True):
                        if source["chunk"].get("context"):
                            st.caption(source["chunk"]["context"])
                        st.text(source["chunk"]["content"])
    if sources:
        with st.expander(f"Xem {len(sources)} đoạn văn bản được dùng làm ngữ cảnh"):
            for s in sources:
                doc, ch = s["document"], s["chunk"]
                st.markdown(f'**[{s["n"]}] {doc.get("document_number", "")} — {ch.get("path", "")}**')
                notes = s.get("validity_notes") or []
                if notes:
                    st.caption(" · ".join(notes))
                if ch.get("context"):
                    st.caption(f"Ngữ cảnh: {ch['context']}")
                st.markdown(f'<div class="tr-src">{e(ch.get("content", ""))}</div>',
                            unsafe_allow_html=True)

    if research:
        render_research_panel(result)

    if feedback_key:
        cols = st.columns([1, 6])
        with cols[0]:
            st.feedback("thumbs", key=feedback_key,
                        on_change=(lambda: on_feedback(feedback_key)) if on_feedback else None)
        with cols[1]:
            st.markdown('<div class="tr-disclaimer">Kết quả chỉ để tham khảo, không thay thế '
                        'ý kiến chính thức của cơ quan thuế.</div>', unsafe_allow_html=True)


def render_research_panel(result: dict[str, Any]) -> None:
    with st.expander("Chi tiết truy hồi (chế độ nghiên cứu)"):
        cfg = result.get("config", {})
        for attempt in cfg.get("attempts", []):
            st.caption(f'{attempt["model"]} · {attempt["status"]}')
        st.caption(
            f"Phương pháp: {cfg.get('actual_method', cfg.get('method'))} · Reranker: {'bật' if cfg.get('actual_rerank') else 'tắt'}"
            f" · Ngữ cảnh: {cfg.get('context_mode')} · Văn bản hợp lệ: {result.get('allowed_documents')}"
        )
        cands = result.get("candidates") or []
        if cfg.get("expanded_terms"):
            st.caption("Thuật ngữ bổ sung · " + ", ".join(cfg["expanded_terms"]))
        if cands:
            rows = [{
                "#": i + 1,
                "Văn bản": c.get("document_number"),
                "Vị trí": c.get("path"),
                "Hạng BM25": c.get("bm25_rank"),
                "Hạng dense": c.get("dense_rank"),
                "Cosine": None if c.get("dense_score") is None else round(c["dense_score"], 3),
                "Điểm hợp nhất": round(c.get("score", 0), 4),
                "Rerank (0-10)": c.get("rerank_score"),
                "Lý do rerank": c.get("rerank_reason"),
            } for i, c in enumerate(cands)]
            st.dataframe(rows, hide_index=True, use_container_width=True)
        excluded = result.get("excluded_documents") or []
        if excluded:
            st.caption("Văn bản bị lọc · " + " · ".join(
                f'{x["document_number"]} ({", ".join(x.get("notes") or [x["status"]])})' for x in excluded))
        t = result.get("timings") or {}
        if t:
            st.caption(" · ".join(f"{k.replace('_ms', '')}: {v:.0f} ms" for k, v in t.items()))
