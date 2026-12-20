"""Trang quản trị dữ liệu (chỉ hiện khi đã đăng nhập quản trị) – mục 23 định hướng GVHD."""

import csv
import html
import io
import json
import statistics
from hashlib import sha256

import requests
from datetime import date, datetime
from pathlib import Path

import streamlit as st

from taxrag.admin_ops import (
    catalog_template,
    embed_chunks,
    parse_catalog,
    prepare_document,
    structure_stats,
    validate_metadata,
)
from taxrag.config import (
    DOCUMENT_TYPES,
    ISSUING_AUTHORITIES,
    LEGAL_STATUSES,
    RELATION_TYPES,
    TAX_CATEGORIES,
)
from taxrag.db import SupabaseError
from taxrag.text import normalize_doc_number
from taxrag.providers import valid_qwen
from taxrag.temporal import vietnam_today
from taxrag.generation import REFUSAL_STATUSES, STATUSES
from taxrag.ingest import SUPPORTED_TYPES
from taxrag.services import get_settings, get_store, invalidate_knowledge_base, load_knowledge_base

if not st.session_state.get("is_admin"):
    st.error("Bạn cần đăng nhập quản trị.")
    st.stop()

settings = get_settings()
store = get_store()
st.title("Quản trị dữ liệu")
if store is None:
    st.info("Kết nối kho chung để lưu văn bản lâu dài. Bạn vẫn có thể dùng Tài liệu riêng trong phiên.")
    st.markdown("1. Mở Supabase SQL Editor và chạy tệp supabase/schema.sql.\n"
                "2. Điền SUPABASE_URL (URL gốc dự án) và SUPABASE_KEY (khóa máy chủ) vào Streamlit Secrets.\n"
                "3. Khởi động lại ứng dụng rồi mở lại Quản trị dữ liệu.")
    st.stop()

try:
    documents = store.list_documents(include_processing=True)
except (SupabaseError, requests.RequestException) as exc:
    st.error(str(exc) if isinstance(exc, SupabaseError) else "Không kết nối được Supabase.")
    st.caption("Kiểm tra URL, khóa máy chủ và cấu trúc bảng trong supabase/schema.sql.")
    st.button("Thử kết nối lại")
    st.stop()

admin_name = st.session_state.setdefault("admin_name", "")


def _date(v):
    if not v:
        return None
    try:
        return date.fromisoformat(str(v)[:10])
    except ValueError:
        return None


def _iso(v):
    if v is None:
        return None
    try:
        import pandas as pd

        if pd.isna(v):
            return None
    except (ImportError, TypeError, ValueError):
        pass
    if isinstance(v, datetime):
        return v.date().isoformat()
    if isinstance(v, date):
        return v.isoformat()
    return v or None


def _save(filename: str, data: bytes, meta: dict, uploaded_by: str, cached=None,
          progress=None, create_vectors=True, allow_replace=False):
    ext, chunks = cached or prepare_document(filename, data)
    if not chunks or not any(c.get("is_leaf", True) for c in chunks):
        raise ValueError("Không trích xuất được chữ từ tệp.")
    vectors = None
    vector_issue = False
    if create_vectors and settings.gemini_api_key:
        try:
            vectors = embed_chunks(settings, chunks, meta, progress=progress)
        except Exception:
            vector_issue = True
    clean = {k: _iso(v) if k.endswith("_date") else v for k, v in meta.items()}
    clean["filename"] = filename
    store.save_document(clean, chunks, page_count=ext.page_count, uploaded_by=uploaded_by,
                        embeddings=vectors, content_hash=ext.content_hash, allow_replace=allow_replace)
    invalidate_knowledge_base()
    return ext, chunks, vector_issue


def upload_error(exc):
    if isinstance(exc, SupabaseError):
        return str(exc)
    if isinstance(exc, requests.RequestException):
        return "Mất kết nối với kho. Kiểm tra Danh mục văn bản trước khi thử lại."
    return "Không đọc hoặc lưu được tệp. Hãy kiểm tra định dạng, mật khẩu PDF và nội dung văn bản."


def embed_option(key):
    if not settings.gemini_api_key:
        st.caption("Tìm theo từ khóa. Có thể bổ sung embedding từ mục Bảo trì khi đã cấu hình Gemini.")
        return False
    return st.checkbox("Tạo embedding bằng Gemini để tìm theo ngữ nghĩa", value=True, key=key,
                       help="Gửi nội dung văn bản tới Gemini. Bỏ chọn để lưu trước và tạo embedding sau.")


numbers = sorted({d["document_number"] for d in documents})
number_keys = {normalize_doc_number(n) for n in numbers}
ready = [d for d in documents if d.get("ingest_status", "ready") == "ready"]
sections = ["Tổng quan", "Nạp văn bản", "Nạp hàng loạt", "Danh mục văn bản",
            "Quan hệ văn bản", "Kiểm tra đoạn", "Lịch sử câu hỏi", "Bảo trì"]
if "admin_section" not in st.session_state:
    st.session_state.admin_section = sections[0 if ready else 1]
selected = st.selectbox("Công việc", sections, key="admin_section")
if notice := st.session_state.pop("ad_notice", None):
    st.success(notice[0])
    if notice[1]:
        st.warning("Đã lưu phần chữ. Gemini chưa tạo được embedding. Bạn có thể tìm theo từ khóa "
                   "và thử tạo lại ở mục Bảo trì.")
    st.page_link("views/thu_vien.py", label="Kiểm tra trong thư viện", icon=":material/local_library:")

# ------------------------------------------------------------------ 1. Tổng quan
if selected == sections[0]:
    kb, load_error = load_knowledge_base()
    if load_error:
        st.error("Không đọc được đầy đủ kho. Kiểm tra các bảng và quyền truy cập theo supabase/schema.sql.")
    st.caption("Supabase đã kết nối  ·  Gemini " + ("đã cấu hình" if settings.gemini_api_key else "chưa cấu hình")
               + "  ·  Qwen " + ("đã cấu hình" if valid_qwen(settings) else "chưa cấu hình"))
    if kb and kb.chunks and not kb.has_dense:
        st.info("Kho đang tìm theo từ khóa. Để bật tìm ngữ nghĩa, cấu hình Gemini và tạo embedding ở Bảo trì.")
    c = st.columns(4)
    c[0].metric("Văn bản", len(ready))
    c[1].metric("Đoạn (lá)", sum(1 for x in kb.chunks if x.get("is_leaf", True)) if kb else 0)
    c[2].metric("Còn hiệu lực", sum(1 for d in ready if d.get("legal_status") == "Còn hiệu lực"))
    c[3].metric("Chưa xác minh", sum(1 for d in ready if d.get("legal_status") == "Chưa xác minh"))

    issues = []
    no_eff = [d["document_number"] for d in ready if not d.get("effective_date")]
    if no_eff:
        issues.append(f"{len(no_eff)} văn bản chưa có ngày hiệu lực: {', '.join(no_eff[:8])}")
    no_url = [d["document_number"] for d in ready if not d.get("source_url")]
    if no_url:
        issues.append(f"{len(no_url)} văn bản chưa có URL nguồn.")
    stuck = [d["document_number"] for d in documents if d.get("ingest_status") == "processing"]
    if stuck:
        issues.append(f"{len(stuck)} văn bản đang ở trạng thái nạp dở (có thể do lỗi): {', '.join(stuck)}")
    if kb:
        legacy = sum(1 for x in kb.chunks if x.get("level") == "legacy")
        if legacy:
            issues.append(f"{legacy} đoạn còn chia theo trang kiểu v2 – hãy nạp lại văn bản để chia "
                          "theo Điều–Khoản–Điểm.")
    st.markdown("##### Cần xử lý")
    if issues:
        for i in issues:
            st.warning(i)
    elif not ready:
        st.info("Chọn Nạp văn bản để thêm tài liệu đầu tiên.")
    elif not load_error:
        st.success("Không phát hiện vấn đề về dữ liệu.")

    st.markdown("##### Phân bố theo loại thuế")
    rows = []
    for cat in TAX_CATEGORIES:
        sub = [d for d in ready if cat in (d.get("tax_categories") or [])]
        rows.append({"Loại thuế": cat, "Số văn bản": len(sub),
                     **{s: sum(1 for d in sub if d.get("legal_status") == s) for s in LEGAL_STATUSES}})
    st.dataframe(rows, hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ 2. Nạp văn bản
if selected == sections[1]:
    if not ready:
        st.info("Thêm văn bản đầu tiên. Nhập đúng ngày hiệu lực, chọn chủ đề rồi xem trước nội dung trước khi lưu.")
    st.caption("PDF, HTML hoặc TXT · Tối đa 50 MB. Thư viện chung sẽ hiển thị văn bản cho mọi người dùng.")
    seq = st.session_state.setdefault("ad_seq", 0)
    up = st.file_uploader("Tệp văn bản", type=SUPPORTED_TYPES, key=f"ad_file_{seq}")
    if not up:
        st.session_state.pop("ad_preview", None)
        st.stop()
    file_id = sha256(up.getvalue()).hexdigest()
    with st.form(f"ad_meta_{seq}_{file_id}"):
        c1, c2 = st.columns([2, 1])
        number = c1.text_input("Số hiệu văn bản *", placeholder="48/2024/QH15")
        doc_type = c2.selectbox("Loại văn bản *", DOCUMENT_TYPES)
        title = st.text_input("Tên văn bản *", value=Path(up.name).stem if up else "")
        c1, c2 = st.columns(2)
        authority = c1.selectbox("Cơ quan ban hành", ISSUING_AUTHORITIES)
        status = c2.selectbox("Tình trạng hiệu lực", LEGAL_STATUSES)
        date_range = {"min_value": date(1945, 1, 1), "max_value": date(2100, 12, 31)}
        c1, c2, c3 = st.columns(3)
        issued = c1.date_input("Ngày ban hành", value=None, format="DD/MM/YYYY", **date_range)
        effective = c2.date_input("Ngày có hiệu lực", value=None, format="DD/MM/YYYY", **date_range,
                                  help="Nếu để trống, tài liệu chỉ được tìm khi bật nguồn chưa rõ hiệu lực.")
        expiry = c3.date_input("Ngày hết hiệu lực", value=None, format="DD/MM/YYYY", **date_range)
        cats = st.multiselect("Loại thuế liên quan *", TAX_CATEGORIES)
        subjects = st.text_input("Đối tượng áp dụng", placeholder="Doanh nghiệp nhỏ và vừa, hộ kinh doanh…")
        url = st.text_input("URL nguồn chính thức", placeholder="https://vbpl.vn/…")
        notes = st.text_area("Ghi chú", height=70)
        uploader_name = st.text_input("Người nạp", value=admin_name)
        create_vectors = embed_option("ad_embed")
        replace_old = st.checkbox("Cho phép thay bản cũ nếu trùng số hiệu", value=False) if numbers else False
        b1, b2 = st.columns(2)
        do_preview = b1.form_submit_button("Xem trước phân đoạn", use_container_width=True)
        do_save = b2.form_submit_button("Lưu vào kho", type="primary", use_container_width=True)

    meta = {
        "document_number": number.strip(), "document_title": title.strip(), "document_type": doc_type,
        "issuing_authority": authority, "issued_date": issued, "effective_date": effective,
        "expiry_date": expiry, "legal_status": status, "tax_categories": cats,
        "applicable_subjects": subjects.strip() or None, "source_url": url.strip() or None,
        "notes": notes.strip() or None, "retrieval_date": vietnam_today(),
    }
    if do_preview or do_save:
        st.session_state.admin_name = uploader_name
        errors, warns = validate_metadata(meta)
        for w in warns:
            st.warning(w)
        data = up.getvalue()
        cache_key = (up.name, file_id)
        cached = st.session_state.get("ad_preview")
        if not cached or cached[0] != cache_key:
            try:
                with st.spinner("Đang trích xuất và phân đoạn…"):
                    cached = (cache_key, prepare_document(up.name, data))
            except Exception as exc:
                st.error(upload_error(exc))
                st.stop()
            st.session_state.ad_preview = cached
        ext, chunks = cached[1]
        if not chunks:
            st.error("Tệp chưa có phần văn bản đọc được. Hãy kiểm tra bản quét hoặc dùng bản TXT.")
            st.stop()
        dup = [d["document_number"] for d in documents
               if d.get("content_hash") == ext.content_hash and d["document_number"] != meta["document_number"]]
        if dup:
            st.warning(f"Nội dung tệp trùng với văn bản đã có: {', '.join(dup)}")
        if normalize_doc_number(meta["document_number"]) in number_keys:
            if not replace_old:
                errors.append("Trùng số hiệu. Kiểm tra bản hiện có, rồi chọn cho phép thay bản cũ nếu phù hợp.")
            else:
                st.warning("Bạn đã cho phép thay thế bản có cùng số hiệu.")
        for w in ext.warnings:
            st.warning(w)

        stats = structure_stats(chunks)
        m = st.columns(5)
        m[0].metric("Trang", ext.page_count)
        m[1].metric("Số Điều", stats["articles"])
        m[2].metric("Đoạn lá", stats["leaves"])
        m[3].metric("Đoạn khoản / điểm", f'{stats["clauses"]} / {stats["points"]}')
        m[4].metric("Đoạn dài nhất (từ)", stats["max_words"])
        if stats["articles"] == 0:
            st.warning("Không nhận diện được “Điều …” – văn bản sẽ được chia theo độ dài cố định. "
                       "Kiểm tra lại nếu đây là luật, nghị định hoặc thông tư.")
        st.dataframe(
            [{"#": i, "Cấp": c["level"], "Vị trí": c["path"], "Số từ": len(c["content"].split()),
              "Trang": c.get("page_start"), "Lá": c.get("is_leaf", True)} for i, c in enumerate(chunks)],
            hide_index=True, use_container_width=True, height=260,
        )
        if do_preview:
            first = next((c for c in chunks if c.get("is_leaf", True)), chunks[0])
            st.caption("Nội dung đoạn đầu tiên")
            st.text(first.get("content", "")[:1200])
        if errors:
            for message in errors:
                st.error(message)
        elif do_save:
            bar = st.progress(0.0, text="Đang lưu văn bản…")
            try:
                _, _, issue = _save(up.name, data, meta, uploader_name or "Admin",
                                    cached=(ext, chunks), create_vectors=create_vectors, allow_replace=replace_old,
                                    progress=lambda p: bar.progress(p, text="Đang tạo embedding…"))
            except Exception as exc:
                st.error(upload_error(exc))
            else:
                note = f"Đã lưu {meta['document_number']} với {stats['leaves']} đoạn."
                if not effective or status == "Chưa xác minh":
                    note += " Hãy xác minh hiệu lực ở Danh mục văn bản để dùng trong hỏi đáp mặc định."
                st.session_state.ad_notice = (note, issue)
                st.session_state.ad_seq += 1
                st.session_state.pop("ad_preview", None)
                st.rerun()
            finally:
                bar.empty()

# ------------------------------------------------------------------ 3. Nạp hàng loạt
if selected == sections[2]:
    st.caption("Nạp nhiều văn bản theo một tệp danh mục CSV (mỗi dòng một văn bản). "
               "Danh mục này cũng chính là bảng “Lập danh mục văn bản” của đề tài.")
    st.download_button("Tải mẫu danh mục CSV", catalog_template().encode("utf-8-sig"),
                       "danh_muc_van_ban.csv", "text/csv")
    cat_file = st.file_uploader("Danh mục (CSV, UTF-8)", type=["csv"], key="ad_catalog")
    files = st.file_uploader("Các tệp văn bản", type=SUPPORTED_TYPES, accept_multiple_files=True,
                             key="ad_batch_files")
    if cat_file and files:
        try:
            rows, problems = parse_catalog(cat_file.getvalue())
        except csv.Error:
            st.error("Không đọc được danh mục. Dùng mẫu CSV và lưu ở định dạng UTF-8.")
            st.stop()
        if len({f.name for f in files}) != len(files):
            problems.append("Có tệp trùng tên. Hãy đổi tên và cập nhật danh mục.")
        for p in problems:
            st.warning(p)
        by_name = {f.name: f for f in files}
        plan = [{"Dòng": r["line"], "Tệp": r["file"], "Số hiệu": r["meta"]["document_number"],
                 "Có tệp": r["file"] in by_name,
                 "Lỗi": " · ".join(validate_metadata(r["meta"])[0]),
                 "Lưu ý": " · ".join(validate_metadata(r["meta"])[1])} for r in rows]
        st.dataframe(plan, hide_index=True, use_container_width=True)
        runnable = [r for r in rows if r["file"] in by_name and not validate_metadata(r["meta"])[0]]
        clash = [r["meta"]["document_number"] for r in runnable
                 if normalize_doc_number(r["meta"]["document_number"]) in number_keys]
        approve = not clash or st.checkbox("Cho phép thay các bản trùng số hiệu " + ", ".join(clash))
        create_vectors = embed_option("batch_embed")
        if st.button(f"Nạp {len(runnable)} văn bản hợp lệ", type="primary",
                     disabled=not runnable or bool(problems) or not approve):
            bar = st.progress(0.0)
            results = []
            for i, r in enumerate(runnable, start=1):
                bar.progress((i - 1) / len(runnable), text=f"{i}/{len(runnable)}: {r['file']}")
                f = by_name[r["file"]]
                try:
                    ext, chunks, issue = _save(f.name, f.getvalue(), r["meta"], admin_name or "Admin",
                                                create_vectors=create_vectors,
                                                allow_replace=approve and r["meta"]["document_number"] in clash)
                    note = " · Chưa tạo được embedding, thử lại ở Bảo trì" if issue else ""
                    results.append({"Tệp": f.name, "Kết quả": f"Đã lưu {len(chunks)} đoạn{note}",
                                    "Lưu ý": " · ".join(ext.warnings)})
                except Exception as exc:
                    results.append({"Tệp": f.name, "Kết quả": upload_error(exc)})
            bar.empty()
            invalidate_knowledge_base()
            st.dataframe(results, hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ 4. Danh mục
if selected == sections[3]:
    if not documents:
        st.info("Kho chưa có văn bản.")
    else:
        editable = [{
            "id": d["id"], "Số hiệu": d["document_number"], "Tên văn bản": d.get("document_title") or d.get("document_name"),
            "Loại": d.get("document_type"), "Cơ quan": d.get("issuing_authority"),
            "Ban hành": _date(d.get("issued_date")), "Hiệu lực từ": _date(d.get("effective_date")),
            "Hết hiệu lực": _date(d.get("expiry_date")), "Tình trạng": d.get("legal_status"),
            "Loại thuế": ", ".join(d.get("tax_categories") or []), "URL": d.get("source_url"),
            "Số đoạn": d.get("chunk_count"), "Nạp": d.get("ingest_status"),
        } for d in documents]
        edited = st.data_editor(
            editable, hide_index=True, use_container_width=True, key="doc_editor",
            disabled=["id", "Số hiệu", "Loại thuế", "Số đoạn", "Nạp"],
            column_config={
                "id": None,
                "Loại": st.column_config.SelectboxColumn(options=DOCUMENT_TYPES),
                "Cơ quan": st.column_config.SelectboxColumn(options=ISSUING_AUTHORITIES),
                "Tình trạng": st.column_config.SelectboxColumn(options=LEGAL_STATUSES),
                "Ban hành": st.column_config.DateColumn(format="DD/MM/YYYY"),
                "Hiệu lực từ": st.column_config.DateColumn(format="DD/MM/YYYY"),
                "Hết hiệu lực": st.column_config.DateColumn(format="DD/MM/YYYY"),
                "URL": st.column_config.LinkColumn(),
            },
        )
        field_map = {"Tên văn bản": "document_title", "Loại": "document_type", "Cơ quan": "issuing_authority",
                     "Ban hành": "issued_date", "Hiệu lực từ": "effective_date",
                     "Hết hiệu lực": "expiry_date", "Tình trạng": "legal_status", "URL": "source_url"}
        if st.button("Lưu thay đổi metadata", type="primary"):
            orig = {r["id"]: r for r in editable}
            rows = edited.to_dict("records") if hasattr(edited, "to_dict") else edited
            changed = 0
            for r in rows:
                o = orig.get(r["id"])
                diff = {field_map[k]: _iso(r[k]) for k in field_map if o and r[k] != o[k]}
                if diff:
                    original = next(d for d in documents if d["id"] == r["id"])
                    problems, _ = validate_metadata({**original, **diff})
                    if problems:
                        st.error(f"{o['Số hiệu']} · " + " ".join(problems))
                        continue
                    if "document_title" in diff:
                        diff["document_name"] = diff["document_title"]
                    store.update_document(r["id"], diff)
                    changed += 1
            invalidate_knowledge_base()
            st.success(f"Đã cập nhật {changed} văn bản.") if changed else st.info("Không có thay đổi.")

        st.divider()
        st.markdown("##### Xóa văn bản")
        to_delete = st.multiselect("Chọn văn bản", [f'{d["document_number"]} — {d.get("document_title") or ""}'
                                                    for d in documents], key="del_docs")
        confirm = st.checkbox("Tôi xác nhận xóa văn bản đã chọn và toàn bộ đoạn của chúng")
        if st.button("Xóa", disabled=not (to_delete and confirm)):
            labels = {f'{d["document_number"]} — {d.get("document_title") or ""}': d["id"] for d in documents}
            for lab in to_delete:
                store.delete_document(labels[lab])
            invalidate_knowledge_base()
            st.success(f"Đã xóa {len(to_delete)} văn bản.")
            st.rerun()

# ------------------------------------------------------------------ 5. Quan hệ văn bản
if selected == sections[4]:
    st.caption("Khai báo văn bản sửa đổi, thay thế, hướng dẫn để hệ thống cảnh báo đúng khi trả lời theo thời điểm.")
    with st.form("rel_form"):
        c1, c2, c3 = st.columns([2, 1, 2])
        src = c1.selectbox("Văn bản (mới)", numbers, index=None, placeholder="Chọn số hiệu")
        rtype = c2.selectbox("Quan hệ", list(RELATION_TYPES), format_func=RELATION_TYPES.get)
        tgt = c3.selectbox("Văn bản (bị tác động)", numbers, index=None, placeholder="Chọn số hiệu")
        note = st.text_input("Ghi chú", placeholder="Vd: sửa đổi khoản 2 Điều 5")
        auto_expire = st.checkbox("Với quan hệ “thay thế”: đặt ngày hết hiệu lực của văn bản bị thay thế "
                                  "bằng ngày có hiệu lực của văn bản mới", value=True)
        if st.form_submit_button("Thêm quan hệ", type="primary"):
            if not src or not tgt or src == tgt:
                st.error("Chọn hai văn bản khác nhau.")
            else:
                store.add_relation(src, tgt, rtype, note)
                if rtype == "replaces" and auto_expire:
                    new = next(d for d in documents if d["document_number"] == src)
                    old = next(d for d in documents if d["document_number"] == tgt)
                    if new.get("effective_date"):
                        store.update_document(old["id"], {"expiry_date": new["effective_date"],
                                                          "legal_status": "Hết hiệu lực"})
                invalidate_knowledge_base()
                st.success("Đã thêm quan hệ.")
    relations = store.list_relations()
    if relations:
        st.dataframe([{"Văn bản": r["source_number"], "Quan hệ": RELATION_TYPES.get(r["relation_type"]),
                       "Văn bản bị tác động": r["target_number"], "Ghi chú": r.get("note")}
                      for r in relations], hide_index=True, use_container_width=True)
        rid = st.selectbox("Xóa quan hệ", relations, index=None, format_func=lambda r:
                           f'{r["source_number"]} {RELATION_TYPES.get(r["relation_type"])} {r["target_number"]}')
        if rid and st.button("Xóa quan hệ đã chọn"):
            store.delete_relation(rid["id"])
            invalidate_knowledge_base()
            st.rerun()

# ------------------------------------------------------------------ 6. Kiểm tra đoạn
if selected == sections[5]:
    doc = st.selectbox("Văn bản", documents, index=None, placeholder="Chọn văn bản để kiểm tra",
                       format_func=lambda d: f'{d["document_number"]} — {d.get("document_title") or ""}')
    if doc:
        rows = store.load_chunks([doc["id"]])
        if not rows:
            st.info("Văn bản chưa có đoạn nào.")
        else:
            long_ = [r for r in rows if len((r.get("content") or "").split()) > 600 and r.get("is_leaf", True)]
            if long_:
                st.warning(f"{len(long_)} đoạn dài hơn 600 từ – nên kiểm tra nhận diện Khoản/Điểm.")
            st.dataframe([{"#": r.get("chunk_index"), "Cấp": r.get("level"), "Lá": r.get("is_leaf"),
                           "Vị trí": r.get("path"), "Số từ": len((r.get("content") or "").split()),
                           "Trang": r.get("page_number")} for r in rows],
                         hide_index=True, use_container_width=True, height=300)
            pick = st.number_input("Xem nội dung đoạn số", 0, len(rows) - 1, 0)
            r = rows[int(pick)]
            st.markdown(f"**{r.get('path') or ''}**")
            if r.get("context"):
                st.caption(f"Ngữ cảnh: {r['context']}")
            st.markdown(f'<div class="tr-src">{html.escape(r.get("content") or "")}</div>',
                        unsafe_allow_html=True)

# ------------------------------------------------------------------ 7. Lịch sử câu hỏi
if selected == sections[6]:
    try:
        logs = store.list_query_logs(limit=1000)
    except Exception:
        logs = []
        st.error("Chưa đọc được lịch sử. Kiểm tra bảng query_logs trong supabase/schema.sql.")
    if logs:
        rated = [lg for lg in logs if lg.get("feedback") is not None]
        refused = [lg for lg in logs if lg.get("status") in REFUSAL_STATUSES]
        lat = [lg["latency_ms"] for lg in logs if lg.get("latency_ms")]
        c = st.columns(4)
        c[0].metric("Câu hỏi", len(logs))
        c[1].metric("Tỷ lệ từ chối / chưa đủ căn cứ", f"{len(refused) / len(logs):.0%}")
        c[2].metric("Đánh giá hữu ích", f"{sum(1 for x in rated if x['feedback'] == 1) / len(rated):.0%}"
                    if rated else "—")
        c[3].metric("Thời gian trung vị", f"{statistics.median(lat) / 1000:.1f} giây" if lat else "—")
        only_bad = st.toggle("Chỉ hiện câu bị đánh giá không hữu ích")
        view = [lg for lg in logs if not only_bad or lg.get("feedback") == 0]
        st.dataframe([{
            "Thời gian": lg["created_at"][:16].replace("T", " "), "Câu hỏi": lg["question"],
            "Trạng thái": STATUSES.get(lg.get("status"), lg.get("status")),
            "Thời điểm áp dụng": lg.get("as_of_label"),
            "Đánh giá": {1: "Hữu ích", 0: "Không hữu ích"}.get(lg.get("feedback"), ""),
            "ms": lg.get("latency_ms"),
        } for lg in view], hide_index=True, use_container_width=True)

        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["created_at", "question", "status", "as_of", "feedback", "latency_ms", "answer"])
        for lg in logs:
            w.writerow([lg["created_at"], lg["question"], lg.get("status"), lg.get("as_of_label"),
                        lg.get("feedback"), lg.get("latency_ms"),
                        (lg.get("answer") or {}).get("markdown", "")])
        jsonl = "\n".join(json.dumps({
            "id": f"log-{lg['id'][:8]}", "question": lg["question"], "tax_category": "",
            "difficulty": None, "intent": "", "as_of": None, "should_refuse": None,
            "gold": [], "reference_answer": "", "source": "query_logs",
        }, ensure_ascii=False) for lg in logs)
        c1, c2 = st.columns(2)
        c1.download_button("Tải lịch sử (CSV)", buf.getvalue().encode("utf-8-sig"), "lich_su_cau_hoi.csv",
                           "text/csv", use_container_width=True)
        c2.download_button("Xuất khung tập câu hỏi đánh giá (JSONL)", jsonl.encode("utf-8"),
                           "cau_hoi_tu_log.jsonl", use_container_width=True,
                           help="Dùng câu hỏi thật của người dùng làm đầu vào cho eval/; "
                                "cần gắn nhãn căn cứ (gold) thủ công.")
    elif not logs:
        st.info("Chưa có câu hỏi nào được ghi nhận.")

# ------------------------------------------------------------------ 8. Bảo trì
if selected == sections[7]:
    st.markdown("##### Tạo embedding cho đoạn còn thiếu")
    if not settings.gemini_api_key:
        st.info("Chưa cấu hình GEMINI_API_KEY.")
    elif st.button("Kiểm tra và tạo embedding"):
        missing = [r for r in store.chunks_missing_embedding() if r.get("is_leaf") is not False]
        if not missing:
            st.success("Mọi đoạn đều đã có embedding.")
        else:
            from taxrag.chunking import index_text
            from taxrag.llm import embed_texts

            docs = {d["id"]: d for d in documents}
            bar = st.progress(0.0)
            for start in range(0, len(missing), 50):
                part = missing[start:start + 50]
                try:
                    vecs = embed_texts(settings, [index_text(r, docs.get(r["document_id"], {})) for r in part])
                    store.set_embeddings([r["id"] for r in part], vecs)
                except Exception:
                    invalidate_knowledge_base()
                    st.error("Chưa tạo xong embedding. Kiểm tra mô hình, hạn mức, số chiều và kết nối. "
                             "Lần sau hệ thống chỉ làm tiếp các đoạn còn thiếu.")
                    st.stop()
                bar.progress(min(1.0, (start + 50) / len(missing)), text=f"{start + len(part)}/{len(missing)}")
            invalidate_knowledge_base()
            st.success(f"Đã tạo embedding cho {len(missing)} đoạn.")

    st.markdown("##### Bộ nhớ đệm")
    if st.button("Làm mới kho dữ liệu trong bộ nhớ"):
        invalidate_knowledge_base()
        st.success("Đã làm mới. Lần hỏi tiếp theo sẽ nạp lại kho từ Supabase.")

    st.markdown("##### Xóa toàn bộ kho dùng chung")
    typed = st.text_input("Gõ XÓA TOÀN BỘ để xác nhận")
    if st.button("Xóa toàn bộ văn bản", disabled=typed.strip() != "XÓA TOÀN BỘ"):
        store.delete_all_documents()
        invalidate_knowledge_base()
        st.success("Đã xóa toàn bộ văn bản và đoạn.")
