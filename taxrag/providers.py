"""Per-request model selection. No keys, endpoints or provider response bodies in traces."""
from __future__ import annotations

from time import perf_counter
from urllib.parse import urlsplit

import requests

from . import llm
from .config import Settings

LABELS = {"hybrid": "Hybrid · Gemini + Qwen", "gemini": "Gemini",
          "qwen": "Qwen", "search": "Chỉ tra cứu"}
ALLOWED = {"answered", "partial", "need_more_info", "insufficient_evidence",
           "conflicting_sources", "out_of_scope", "declined"}


class ProviderFailure(RuntimeError):
    """Only technical failures qualify for fallback."""


def valid_qwen(settings: Settings) -> bool:
    try:
        url = urlsplit(settings.qwen_base_url)
        return bool(settings.qwen_api_key and settings.qwen_model and url.hostname
                    and not (url.query or url.fragment or url.username or url.password)
                    and (url.scheme == "https" or (url.scheme == "http"
                         and url.hostname in {"localhost", "127.0.0.1", "::1"})))
    except ValueError:
        return False


def modes(settings: Settings, demo: bool = False) -> list[str]:
    if demo and not settings.demo_ai:
        return ["search"]
    ready = valid_qwen(settings)
    options = []
    if settings.gemini_api_key and ready:
        options.append("hybrid")
    if settings.gemini_api_key:
        options.append("gemini")
    if ready:
        options.append("qwen")
    return options + ["search"]


def _request(settings: Settings, path: str, payload=None):
    if not valid_qwen(settings):
        raise ProviderFailure("configuration")
    try:
        # Do not follow an expired tunnel's redirects with the question and evidence.
        response = requests.request(
            "POST" if payload is not None else "GET",
            settings.qwen_base_url.rstrip("/") + path,
            headers={"Authorization": "Bearer " + settings.qwen_api_key},
            json=payload, timeout=(5, max(1, min(settings.qwen_timeout, 180))),
            allow_redirects=False,
        )
        if response.status_code != 200:
            raise ProviderFailure(f"http_{response.status_code}")
        data = response.json()
        if not isinstance(data, dict):
            raise ProviderFailure("format")
        return data
    except requests.Timeout:
        raise ProviderFailure("timeout") from None
    except (requests.RequestException, ValueError):
        raise ProviderFailure("connection") from None


def probe_qwen(settings: Settings) -> bool:
    listing = _request(settings, "/models")
    if not isinstance(listing.get("data"), list):
        raise ProviderFailure("format")
    return any(isinstance(row, dict) and row.get("id") == settings.qwen_model
               for row in listing["data"])


def _object(fields: dict):
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


_STRING = {"type": "string"}
ANSWER_SCHEMA = _object({
    "status": {"type": "string", "enum": sorted(ALLOWED)},
    "conclusion": _STRING, "conditions": _STRING, "steps": _STRING,
    "legal_basis": {"type": "array", "items": _object({
        "source": {"type": "integer"}, "provision": _STRING, "quote": _STRING})},
    "effective_note": _STRING, "notes": _STRING,
    "missing_info": {"type": "array", "items": _STRING},
})


def qwen_json(settings: Settings, prompt: str, system: str, schema=None) -> dict:
    data = _request(settings, "/chat/completions", {
        "model": settings.qwen_model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "max_tokens": 1200 if schema is None else 360, "temperature": 0.0 if schema else 0.1, "stream": False,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "tax_answer", "strict": True, "schema": schema or ANSWER_SCHEMA}},
    })
    try:
        choice = data["choices"][0]
        if choice.get("finish_reason") == "content_filter" or choice["message"].get("refusal"):
            return {"status": "declined", "conclusion": "Mô hình từ chối trả lời yêu cầu này."}
        if choice.get("finish_reason") != "stop":
            raise ProviderFailure("incomplete")
        if data.get("model") and data["model"] != settings.qwen_model:
            raise ProviderFailure("model_mismatch")
        return llm.parse_json(choice["message"]["content"])
    except (TypeError, ValueError, AttributeError, KeyError, IndexError):
        raise ProviderFailure("format") from None


def extract_answer(settings: Settings, question: str, sources: list[dict]) -> dict:
    """Small local models select evidence rather than rewriting Vietnamese legal provisions."""
    from .retrieval import BM25Index, top_indices
    from .query import expansions

    candidates = []
    for s in sources:
        chunk = s["chunk"]
        text = chunk.get("content") or ""
        for line in text.splitlines():
            line = " ".join(line.split())
            if not 20 <= len(line) <= 300 or line.lower().startswith(("điều ", "chương ")):
                continue
            candidates.append((s, line))
    if not candidates:
        return {"status": "insufficient_evidence", "conclusion": "Không có trích đoạn ngắn phù hợp."}
    # Rescore individual lines to disambiguate multiple clauses within one short article.
    scores = BM25Index([line for _, line in candidates]).scores(question, expansions(question))
    options = {}
    for j in top_indices(scores, 5):
        source, line = candidates[j]
        if scores[j] > 0:
            options.setdefault(line, source)
    if not options:
        return {"status": "insufficient_evidence", "conclusion": "Không có đoạn trùng khớp."}
    lines = "\n".join(options)
    prompt = f"Chọn câu trả lời từ danh sách sau:\n{lines}\nCâu hỏi: {question}\nTrả lời nguyên văn bằng tiếng Việt. JSON:"
    abstain = "Chưa đủ thông tin."
    selection = qwen_json(settings, prompt, "Bạn là trợ lý tra cứu. Chép nguyên văn câu trả lời đúng nhất.",
                          _object({"answer": {"type": "string", "enum": [*options, abstain]}}))
    if selection.get("status") == "declined":
        return selection
    quote = selection.get("answer")
    if quote == abstain:
        return {"status": "insufficient_evidence", "conclusion": "Không tìm thấy đoạn trả lời trực tiếp."}
    if quote not in options:
        raise ProviderFailure("selection")
    source = options[quote]
    n = source["n"]
    return {"status": "partial", "conclusion": f"Đoạn Qwen chọn để bạn đối chiếu [{n}]",
            "notes": "Mở toàn bộ đoạn trích để xem các điều kiện đi kèm. Đây chỉ là kết quả chọn đoạn.",
            "legal_basis": [{"source": n, "quote": quote,
                             "provision": source["chunk"].get("path") or "Đoạn văn bản"}]}


def routed_json(settings: Settings, prompt: str, system: str, provider: str,
                trace: dict, timings: dict, question: str = "", sources: list | None = None) -> dict:
    if provider not in ("qwen", "gemini", "hybrid"):
        raise ProviderFailure("unknown_provider")
    order = ["qwen", "gemini"] if provider == "hybrid" else [provider]
    trace.update(requested_provider=provider, actual_provider=None, attempts=[])
    selection = None
    for name in order:
        started = perf_counter()
        attempt = {"provider": name, "model": settings.qwen_model if name == "qwen" else settings.gemini_model}
        trace["attempts"].append(attempt)
        try:
            if name == "qwen" and settings.qwen_extractive:
                trace["qwen_strategy"] = "extractive"
                data = extract_answer(settings, question, sources or [])
            elif name == "qwen":
                trace["qwen_strategy"] = "generative"
                data = qwen_json(settings, prompt, system)
            else:
                data = llm.generate_json(settings, prompt, system=system, temperature=0.1)
            if not isinstance(data, dict) or data.get("status") not in ALLOWED:
                raise ProviderFailure("format")
            if data["status"] in {"answered", "partial"} and not str(data.get("conclusion") or "").strip():
                raise ProviderFailure("empty")
            if not isinstance(data.get("legal_basis") or [], list):
                raise ProviderFailure("format")
            attempt["status"] = "ok"
            if (provider == "hybrid" and name == "qwen" and settings.qwen_extractive
                    and data["status"] == "partial"):
                # Pass a source number, never extra model-written text. The generator still
                # sees the complete evidence, including adjacent conditions and exceptions.
                selection = data
                n = selection["legal_basis"][0]["source"]
                trace["selected_source"] = n
                prompt = (f"Nguồn [{n}] được đánh dấu để đọc trước. Kiểm tra độc lập tất cả nguồn, "
                          "đọc đủ điều kiện và ngoại lệ. Bỏ qua gợi ý này nếu không phù hợp.\n\n" + prompt)
                continue
            trace.update(actual_provider=name, actual_model=attempt["model"])
            return data
        except Exception as exc:
            attempt["status"] = str(exc) if isinstance(exc, ProviderFailure) else type(exc).__name__
            if selection is not None and name == "gemini":
                trace.update(actual_provider="qwen", actual_model=settings.qwen_model,
                             synthesis_error=attempt["status"])
                return selection
            if name == order[-1]:
                raise ProviderFailure("unavailable") from None
            if not isinstance(exc, (ProviderFailure, requests.RequestException)):
                raise
            trace["fallback_reason"] = attempt["status"]
        finally:
            timings[f"{name}_ms"] = (perf_counter() - started) * 1000
    raise ProviderFailure("unavailable")
