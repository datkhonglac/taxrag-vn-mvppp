"""Gợi ý thao tác và giới hạn rõ ràng cho người mới."""
import streamlit as st

st.title("Bắt đầu với TaxRAG")
st.write("Dành cho chủ doanh nghiệp và kế toán cần tra cứu thuế GTGT, hóa đơn điện tử và thủ tục khai, nộp thuế.")
st.write("Nếu thư viện chung chưa có văn bản, hãy mở **Tài liệu riêng**, chọn tệp rồi bấm **Đọc tài liệu**. "
         "Bạn có thể tìm theo từ khóa hoặc chọn AI và cho phép gửi nội dung trước khi đọc.")
st.subheader("Đặt câu hỏi đầu tiên", anchor=False)
st.markdown("""
1. Ở **Hỏi đáp thuế**, chọn một tình huống để điền vào ô hỏi. Bạn có thể sửa lại theo thực tế.
2. Nêu nghiệp vụ, ngày phát sinh và điều bạn muốn biết. Nếu có nhiều mốc, hãy chọn ngày tra cứu cụ thể.
3. Nhấn **Tra cứu**. Mở từng nguồn để xem nội dung, số hiệu và thời gian áp dụng.
4. Chọn **Bổ sung cho câu hỏi này** để thêm dữ kiện. Nếu chuyển sang việc khác, chọn **Câu hỏi mới**.
""")
st.info("Ví dụ · Công ty tôi cung cấp dịch vụ, đã hoàn thành ngày 15/10/2025 và chưa thu tiền. Khi nào cần lập hóa đơn điện tử?")
with st.expander("Đọc kết quả và kiểm tra nguồn", expanded=True):
    st.write("Ký hiệu [1] dẫn tới thẻ văn bản cùng số. Mở phần trích đoạn để đối chiếu. Nếu cần thêm thông tin, chỉ bổ sung dữ kiện liên quan.")
    st.write("Ngày tự động ưu tiên mốc trong câu hỏi, sau đó mới dùng ngày hiện tại ở Việt Nam. Ngày chọn thủ công được ưu tiên cao nhất.")
    st.write("Hiệu lực dựa trên dữ liệu quản trị viên nhập. Văn bản thay đổi trong kỳ hoặc bị sửa một phần cần kiểm tra thêm. Kết quả AI hay OCR đều có thể sai.")
with st.expander("Dữ liệu nào được lưu?"):
    st.write("Năm câu hỏi gần đây được giữ trong phiên. Mặc định ứng dụng không ghi câu hỏi vào nhật ký Supabase. Bạn có thể bật tùy chọn này trong bộ lọc chủ đề. Xóa lịch sử phiên không xóa nhật ký đã gửi.")
    st.write("Hybrid có thể gửi nội dung đến Gemini và máy chủ Qwen. Chọn Gemini hoặc Qwen để chỉ dùng một nhà cung cấp. Tài liệu riêng mặc định chỉ tìm từ khóa và cần bạn đồng ý trước khi gửi đến AI. Hãy che thông tin nhạy cảm trước khi tải lên.")
with st.expander("Khi nào chỉ có kết quả tìm kiếm?"):
    st.write("Nếu chưa cấu hình mô hình hoặc chọn Chỉ tra cứu, hệ thống trả về các đoạn trích. "
             "Văn bản thiếu ngày hiệu lực hoặc chưa xác minh bị loại khỏi chế độ mặc định.")
with st.expander("Gemini và Qwen phối hợp thế nào?"):
    st.write("Với Qwen nhỏ, Hybrid dùng Qwen chọn nguồn và Gemini đọc các đoạn đầy đủ để soạn câu trả lời. Với Qwen 7B ở chế độ sinh, Gemini xếp hạng nguồn, Qwen soạn câu trả lời.")
    st.write("Khi có kho vector tương thích, Hybrid kết hợp tìm kiếm từ khóa và ngữ nghĩa. Nếu Qwen mất kết nối hoặc trả dữ liệu sai định dạng, Gemini có thể trả lời thay. Hệ thống không đổi mô hình để vượt qua một lời từ chối hay lỗi trích dẫn.")
    st.write("Chế độ Qwen riêng tìm nguồn bằng từ khóa. Bản nhỏ có thể được cấu hình để chỉ chọn trích đoạn. Xem tên mô hình ở đầu kết quả để biết mô hình nào thực sự hoạt động.")
if st.session_state.get("is_admin"):
    with st.expander("Dành cho nhóm nghiên cứu", expanded=True):
        st.write("Trong Quản trị dữ liệu, chọn Nạp văn bản hoặc Nạp hàng loạt. Kiểm tra ngày hiệu lực, "
                 "tình trạng, chủ đề và nguồn trước khi lưu. Mở thư viện để đối chiếu nội dung đã nạp.")
        st.write("Vào Phòng thực nghiệm để so sánh thứ tự nguồn và tải JSON. "
                 "Kết quả một câu không đại diện cho chất lượng chung.")
st.caption("Hệ thống hỗ trợ tra cứu. Trước khi kê khai, hãy đối chiếu văn bản gốc và hỏi cơ quan thuế nếu còn vướng mắc.")
