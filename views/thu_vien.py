"""Browse source text with explicit date and status."""
import streamlit as st

from taxrag.config import TAX_CATEGORIES
from taxrag.query import fold
from taxrag.services import workspace
from taxrag.temporal import assess_document, make_query_time, relation_notes, vietnam_today
from taxrag.ui import VALIDITY_LABEL, e, sample_notice

kb, demo = workspace()
st.title("Thư viện văn bản")
sample_notice(demo)
q = fold(st.text_input("Tìm văn bản theo tên hoặc số hiệu", placeholder="Nhập từ khóa, có thể gõ không dấu…"))
left, right = st.columns([2, 1])
topic = left.selectbox("Phạm vi", ["Tất cả chủ đề", *TAX_CATEGORIES])
day = right.date_input("Ngày tra cứu", vietnam_today(), min_value=vietnam_today().replace(year=1992, month=1, day=1),
                       format="DD/MM/YYYY")
qt = make_query_time(day)
active = st.checkbox("Chỉ hiện văn bản có hiệu lực theo dữ liệu đã nhập")
matches = []
for doc in kb.documents.values():
    if topic in TAX_CATEGORIES and topic not in doc["tax_categories"]:
        continue
    if q not in fold(f'{doc.get("document_number")} {doc["document_title"]}'):
        continue
    decision = assess_document(doc, qt)
    if active and decision.status != "in_force":
        continue
    matches.append((doc, decision))
matches.sort(key=lambda pair: (pair[1].status != "in_force", pair[0].get("document_number", "")))
if not matches:
    st.info("Không tìm thấy văn bản. Hãy thử bỏ bớt bộ lọc hoặc dùng số hiệu.")
    st.stop()
idx = st.selectbox(f"{len(matches)} văn bản phù hợp", range(len(matches)),
                   format_func=lambda i: matches[i][0]["document_number"] + " · " + matches[i][0]["document_title"])
doc, decision = matches[idx]
st.subheader(doc["document_title"], anchor=False)
st.caption("  ·  ".join(x for x in [doc.get("document_number"), doc.get("issuing_authority"),
                                    VALIDITY_LABEL[decision.status][0]] if x))
if doc.get("reference_only"):
    st.warning("Nguồn này chỉ có giá trị tham khảo.")
for note in decision.notes + relation_notes(doc, kb.relations, kb.by_number, qt):
    st.warning(note)
url = doc.get("source_url") or ""
if url.lower().startswith(("https://", "http://")):
    st.link_button("Mở văn bản gốc", url)
needle = fold(st.text_input("Tìm trong văn bản đã chọn", placeholder="Điều, khoản hoặc cụm từ…"))
chunks = [c for c in kb.chunks if c["document_id"] == doc["id"] and c.get("is_leaf", True)
          and needle in fold(" ".join(c.get(k) or "" for k in ("path", "context", "content")))]
st.caption(f"{len(chunks)} đoạn trích từ kho. Vui lòng đối chiếu bản gốc để xem toàn văn.")
p = st.selectbox("Trang kết quả", range(1, (len(chunks)+9)//10 + 1)) if len(chunks) > 10 else 1
for ch in chunks[(p-1)*10:p*10]:
    st.markdown(f"**{ch.get('path') or ch.get('heading') or 'Trích đoạn'}**")
    if ch.get("context"):
        st.caption(ch["context"])
    st.markdown(f'<div class="tr-src">{e(ch["content"])}</div>', unsafe_allow_html=True)
