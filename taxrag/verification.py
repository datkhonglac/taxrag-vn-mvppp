"""Kiểm tra tất định trên chính bằng chứng đưa vào prompt, không suy đoán pháp lý."""
from __future__ import annotations

import re
from decimal import Decimal

from .generation import Answer

_RATE = re.compile(r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*%")
_LOCATION = {
    "article": re.compile(r"\bđiều\s+(\d+[a-zđ]?)\b", re.I),
    "clause": re.compile(r"\bkhoản\s+(\d+[a-zđ]?)\b", re.I),
    "point": re.compile(r"\bđiểm\s+([a-zđ])\b", re.I),
}


def _rates(text):
    return {Decimal(s.replace(",", ".")) for s in _RATE.findall(text)}


def verify_answer(answer: Answer, sources: list[dict], private: bool = False) -> None:
    """Giữ cảnh báo để đánh giá, không hiển thị kết luận khi trích dẫn mâu thuẫn."""
    if answer.status not in ("answered", "partial"):
        return
    by_n = {s["n"]: s for s in sources}
    cited = [by_n[n] for n in answer.cited_sources if n in by_n]
    issues = []
    if not answer.conclusion or not cited or answer.invalid_citations:
        issues.append("Thiếu kết luận hoặc có trích dẫn không xác định được nguồn.")
    if not private and cited and all(s["document"].get("reference_only") for s in cited):
        issues.append("Chỉ tìm thấy nguồn tham khảo, chưa có văn bản quy phạm làm căn cứ.")
    for basis in answer.legal_basis:
        quote = " ".join(str(basis.pop("quote", "") or "").split())
        num = str(basis.get("source", ""))
        if not num.isdecimal() or int(num) not in by_n:
            issues.append("Có căn cứ chưa gắn đúng số nguồn.")
            continue
        source = by_n[int(num)]
        chunk = source["chunk"]
        if quote:
            if 20 <= len(quote) <= 300 and any(
                    quote in " ".join((chunk.get(field) or "").split())
                    for field in ("content", "context")):
                # SourceView thuộc lượt hỏi, không sửa chunk dùng chung giữa các phiên.
                source["verified_quote"] = quote
            else:
                issues.append(f"Không tìm thấy phần trích nguyên văn hợp lệ trong nguồn [{num}].")
        provision = str(basis.get("provision", ""))
        labels = {k: [label.lower() for label in pattern.findall(provision)]
                  for k, pattern in _LOCATION.items()}
        covers = {str(x).lower() for x in chunk.get("covers") or []}
        if covers:
            articles = labels["article"] or [str(chunk.get("article") or "").lower()]
            if any(a and a not in covers for a in articles) or any(
                    not any(f"{a}.{cl}" in covers for a in articles) for cl in labels["clause"]):
                issues.append(f"Điều hoặc khoản được nêu nằm ngoài phạm vi nguồn [{num}].")
                continue
        for key in _LOCATION:
            if key == "article" and covers:
                continue
            if source.get("used_parent") and key != "article":
                continue
            value = chunk.get(key)
            if value and any(label != str(value).lower() for label in labels[key]):
                issues.append(f"Vị trí điều khoản không khớp với nguồn [{num}].")
                break

    # Không dùng con số từ đoạn khác để hợp thức hóa một trích dẫn cùng câu.
    evidence = {}
    for s in cited:
        c = s["chunk"]
        evidence[s["n"]] = _rates(" ".join(str(c.get(k) or "") for k in ("heading", "context", "content")))
    for field in [answer.conclusion, answer.conditions, answer.steps, answer.notes, answer.effective_note]:
        for sentence in re.split(r"\n|(?<=[.!?])\s+(?!\[)", field):
            rates = _rates(sentence)
            if not rates:
                continue
            nums = {int(n) for n in re.findall(r"\[(\d+)\]", sentence)}
            supported = set().union(*(evidence.get(n, set()) for n in nums))
            if rates - supported:
                issues.append("Có tỷ lệ phần trăm thiếu nguồn cùng câu hoặc không khớp đoạn trích.")
    if issues:
        for source in cited:
            source.pop("verified_quote", None)
        answer.warnings.extend(dict.fromkeys(issues))
        answer.status = "insufficient_evidence"
        answer.conclusion = "Chưa thể xác nhận câu trả lời. Bạn có thể đối chiếu các đoạn tìm được bên dưới."
        answer.conditions = answer.steps = answer.effective_note = answer.notes = ""
        answer.legal_basis = []
        answer.missing_info = []
    else:
        if any(not s.get("verified_quote") for s in cited):
            answer.status = "partial"
            answer.warnings.append("Thiếu trích đoạn nguyên văn cho một số nguồn. Hãy kiểm tra phần văn bản bên dưới.")
        if not private and any(s["validity_status"] != "in_force" or s["validity_notes"] for s in cited):
            answer.status = "partial"
            answer.warnings.append("Có nguồn cần kiểm tra thêm về hiệu lực hoặc quan hệ với văn bản khác.")
