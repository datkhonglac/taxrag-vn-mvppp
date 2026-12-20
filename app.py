"""TaxRAG VN • Streamlit entrypoint."""
import hmac

import streamlit as st

from taxrag.services import get_settings
from taxrag.ui import brand, inject_css

st.set_page_config(page_title="TaxRAG VN • Hỏi đáp thuế", page_icon="📖",
                   layout="wide", initial_sidebar_state="auto")
inject_css()
settings = get_settings()
st.session_state.setdefault("is_admin", False)
pages = [
    st.Page("views/hoi_dap.py", title="Hỏi đáp thuế", icon=":material/chat_bubble_outline:", default=True),
    st.Page("views/thu_vien.py", title="Thư viện văn bản", icon=":material/local_library:"),
    st.Page("views/tai_lieu_rieng.py", title="Tài liệu riêng", icon=":material/description:"),
    st.Page("views/huong_dan.py", title="Hướng dẫn", icon=":material/help_outline:"),
]
if st.session_state.is_admin:
    pages.append(st.Page("views/quan_tri.py", title="Quản trị dữ liệu", icon=":material/admin_panel_settings:"))
    pages.append(st.Page("views/thu_nghiem.py", title="Phòng thực nghiệm", icon=":material/science:"))
nav = st.navigation(pages, position="hidden")

with st.sidebar:
    brand()
    with st.container(key="navlinks"):
        for index, page in enumerate(pages):
            with st.container(key="navcurrent" if nav.url_path == page.url_path else f"nav_{index}"):
                st.page_link(page, icon=page.icon, use_container_width=True)
    history = st.session_state.get("history", [])
    if history:
        st.markdown('<div class="eyebrow side">Gần đây trong phiên</div>', unsafe_allow_html=True)
        with st.container(key="recent"):
            for idx, entry in enumerate(history):
                if st.button(entry["question"], key=f"recent_{idx}", use_container_width=True):
                    st.session_state.current = entry
                    st.session_state.pop("followup", None)
                    st.switch_page(pages[0])
            if st.button("Xóa lịch sử phiên", icon=":material/delete_outline:"):
                for key in ("current", "history", "followup"):
                    st.session_state.pop(key, None)
                st.rerun()
    st.divider()
    if st.session_state.is_admin:
        if st.button("Đăng xuất quản trị", use_container_width=True):
            st.session_state.is_admin = False
            for name in ("experiment", "ad_preview", "ad_notice", "admin_name"):
                st.session_state.pop(name, None)
            st.switch_page(pages[0])
    else:
        with st.popover("Quản trị", icon=":material/settings:", use_container_width=True):
            if not settings.admin_password:
                st.caption("Chưa cấu hình ADMIN_PASSWORD trong Streamlit Secrets.")
            else:
                with st.form("admin_login", border=False, clear_on_submit=True):
                    pw = st.text_input("Mật khẩu", type="password")
                    if st.form_submit_button("Đăng nhập", use_container_width=True):
                        if hmac.compare_digest(pw.encode(), settings.admin_password.encode()):
                            st.session_state.is_admin = True
                            st.session_state.open_admin = True
                            st.rerun()
                        else:
                            st.error("Mật khẩu không đúng.")
    st.markdown('<div class="credit">TaxRAG VN &nbsp; / &nbsp; MVP 1.0<br>Học viện Tài chính</div>', unsafe_allow_html=True)

if st.session_state.pop("open_admin", False) and st.session_state.is_admin:
    st.switch_page("views/quan_tri.py")
nav.run()
