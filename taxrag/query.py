"""Chuẩn hóa cho BM25. Giữ nguyên câu hỏi của người dùng cho LLM, embedding và kiểm tra ngày."""
from __future__ import annotations

import re
import unicodedata

from .text import normalize_text


def fold(text: str) -> str:
    raw = unicodedata.normalize("NFD", text.casefold().replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in raw if not unicodedata.combining(c))


# Chỉ thêm từ đồng nghĩa có phạm vi hẹp. Không sửa các điều kiện, phủ định hay số.
TERMS = {
    "gtgt": "giá trị gia tăng", "vat": "thuế giá trị gia tăng",
    "hddt": "hóa đơn điện tử", "mst": "mã số thuế", "dnnvv": "doanh nghiệp nhỏ và vừa",
    "nnt": "người nộp thuế", "cqt": "cơ quan thuế", "hkd": "hộ kinh doanh",
    "dn": "doanh nghiệp", "cty": "công ty", "ke khai": "khai thuế",
    "hoa don": "hóa đơn", "dau vao": "đầu vào", "dau ra": "đầu ra",
    "khau tru": "khấu trừ", "thue suat": "thuế suất", "nop thue": "nộp thuế",
    "thoi han": "thời hạn", "han chot": "thời hạn", "xuat hoa don": "lập hóa đơn",
    "to khai": "tờ khai", "xuat khau": "xuất khẩu", "dich vu": "dịch vụ",
    "theo quy": "theo quý", "theo thang": "theo tháng", "dien tu": "điện tử",
    "hoan thue": "hoàn thuế", "nop ho so": "nộp hồ sơ", "sai sot": "sai sót",
    "dieu chinh": "điều chỉnh", "thay the": "thay thế", "khai thue": "khai thuế",
}
_PATTERN = re.compile(r"(?<![\w/-])(?:" + "|".join(sorted(TERMS, key=len, reverse=True)) + r")(?![\w/-])")


def expansions(question: str) -> list[str]:
    q = normalize_text(question)
    phrases = dict.fromkeys(TERMS[m.group()] for m in _PATTERN.finditer(fold(q)))
    return [p for p in phrases if p not in q.lower()]


def lexical_query(question: str) -> str:
    return " ".join([normalize_text(question), *expansions(question)])


def join_followup(original: str, detail: str) -> str:
    """Chỉ ghép dữ kiện do người dùng cung cấp khi họ chủ động chọn bổ sung."""
    return f"{original.strip()}\nThông tin bổ sung: {detail.strip()}"


def legal_locator(question: str) -> tuple[set[str], str | None]:
    """Số hiệu phải có cả chữ và số. Không nhầm ngày tháng với số văn bản."""
    q = normalize_text(question).lower().replace("–", "-").replace("—", "-")
    codes = {s for s in re.findall(r"\w+(?:[/.-]\w+)+", q)
             if "/" in s and any(c.isalpha() for c in s) and any(c.isdigit() for c in s)}
    articles = set(re.findall(r"\bđiều\s+(\d+[a-zđ]?)\b", q))
    clauses = set(re.findall(r"\bkhoản\s+(\d+[a-zđ]?)\b", q))
    if len(articles) != 1 or len(clauses) > 1:
        return codes, None
    unit = articles.pop()
    return codes, f"{unit}.{clauses.pop()}" if clauses else unit
