# extract_and_visualize.py
import os
import sys
import re
import json
import textwrap
from typing import List, Dict, Any

import requests
from dotenv import load_dotenv
import langextract as lx

# Gemini SDK
import google.generativeai as genai
# Fallback markdown -> plain text
import markdown2
from bs4 import BeautifulSoup

# ================= Cấu hình chung =================

REWRITE_MODEL_ID = "gemini-2.5-flash"
REWRITE_CHARS_PER_CHUNK = 10000
GEN_TEMPERATURE = 0.2

# Bảng giải thích cho function
FUNCTION_EXPLAIN = {
    "NP": "NP (Noun Phrase – Cụm danh từ)",
    "VP": "VP (Verb Phrase – Cụm động từ)",
    "PP": "PP (Prepositional Phrase – Cụm giới từ)",
    "clause": "Clause (Mệnh đề)",
    "Clause": "Clause (Mệnh đề)",
    "discourse": "Discourse (Cảm thán/liên kết)",
    "Discourse": "Discourse (Cảm thán/liên kết)",
    "participial": "Participial (Cụm phân từ)",
    "Participial": "Participial (Cụm phân từ)",
    "idiom": "Idiom (Thành ngữ)",
    "Idiom": "Idiom (Thành ngữ)",
    "phrasal_verb": "Phrasal Verb (Cụm động từ)",
    "Phrasal Verb": "Phrasal Verb (Cụm động từ)",
    "other": "Other (Khác)"
}

# Bảng giải thích cho head theo function
HEAD_HINT_BY_FUNCTION = {
    "PP": "giới từ mở đầu cụm",
    "NP": "danh từ trung tâm",
    "VP": "động từ chính",
    "clause": "động từ chính trong mệnh đề",
    "Clause": "động từ chính trong mệnh đề",
    "discourse": "từ cảm thán/liên kết",
    "Discourse": "từ cảm thán/liên kết",
    "participial": "phân từ (V-ing/V-ed)",
    "Participial": "phân từ (V-ing/V-ed)",
    "idiom": "từ khóa chính của thành ngữ",
    "Idiom": "từ khóa chính của thành ngữ",
    "phrasal_verb": "động từ chính trong cụm động từ",
    "Phrasal Verb": "động từ chính trong cụm động từ",
    "other": "từ trung tâm"
}

# ================ Helpers môi trường & I/O ================

def load_env_or_fail():
    load_dotenv()
    gemini_key = os.getenv("LANGEXTRACT_API_KEY")
    firecrawl_key = os.getenv("FIRECRAWL_API_KEY")
    if not gemini_key:
        raise RuntimeError("Thiếu LANGEXTRACT_API_KEY trong .env")
    if not firecrawl_key:
        raise RuntimeError("Thiếu FIRECRAWL_API_KEY trong .env")
    return gemini_key, firecrawl_key

def get_url_from_cli() -> str:
    if len(sys.argv) >= 2:
        return sys.argv[1].strip()
    return input("Nhập URL cần trích nội dung: ").strip()

def fetch_markdown_via_firecrawl(url: str, firecrawl_key: str, timeout: int = 60) -> str:
    resp = requests.post(
        "https://api.firecrawl.dev/v2/scrape",
        headers={
            "Authorization": f"Bearer {firecrawl_key}",
            "Content-Type": "application/json",
        },
        json={
            "url": url,
            "formats": ["markdown"],
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    markdown_text = (
        data.get("markdown")
        or (data.get("content") or {}).get("markdown")
        or (data.get("data") or {}).get("markdown")
        or ""
    ).strip()
    if not markdown_text:
        raise RuntimeError(f"Không nhận được markdown từ Firecrawl. Keys: {list(data.keys())}")
    return markdown_text

# ================ Làm sạch nội dung ================

def markdown_to_plain_text(md: str) -> str:
    html = markdown2.markdown(md)
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text("\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def _resp_to_text(resp) -> str:
    if hasattr(resp, "text") and isinstance(resp.text, str) and resp.text.strip():
        return resp.text.strip()
    out = []
    for cand in getattr(resp, "candidates", []) or []:
        content = getattr(cand, "content", None)
        if not content:
            continue
        for part in getattr(content, "parts", []) or []:
            t = getattr(part, "text", None)
            if isinstance(t, str) and t.strip():
                out.append(t.strip())
    return "\n".join(out).strip()

def rewrite_with_gemini(markdown_text: str, gemini_key: str) -> str:
    genai.configure(api_key=gemini_key)

    sys_inst = textwrap.dedent("""
      You are a precise content cleaner.
      Task: Rewrite the input ARTICLE into clean PLAIN TEXT paragraphs (no markdown, no links, no headings).
      Keep only the main content. Remove navigation, login/subscribe/share prompts, cookie notices,
      comment widgets, related posts, boilerplate, footers/headers, and tracking junk.

      STRICT RULES:
      - Output must be plain text only (no markdown).
      - Preserve meaning; do NOT invent content.
      - Keep natural paragraphs and line breaks for readability.
      - Remove inline links and citations; keep their visible text if meaningful.
      - Remove image captions if non-essential. Skip code blocks unless explanatory prose.
      - Avoid repeating titles/subtitles; integrate only if essential to meaning.
    """)

    model = genai.GenerativeModel(model_name=REWRITE_MODEL_ID, system_instruction=sys_inst)

    chunks = [
        markdown_text[i:i + REWRITE_CHARS_PER_CHUNK]
        for i in range(0, len(markdown_text), REWRITE_CHARS_PER_CHUNK)
    ] or [""]

    cleaned_parts = []
    for idx, chunk in enumerate(chunks, 1):
        prompt = f"Rewrite this piece (part {idx}/{len(chunks)}) as clean plain text:\n---\n{chunk}"
        try:
            resp = model.generate_content(
                prompt,
                generation_config={"temperature": GEN_TEMPERATURE, "response_mime_type": "text/plain"},
            )
            cleaned = _resp_to_text(resp)
        except Exception:
            cleaned = ""

        if not cleaned:
            print(f"[rewrite] chunk {idx} rỗng/blocked → dùng fallback markdown_to_plain_text")
            cleaned = markdown_to_plain_text(chunk)

        cleaned_parts.append(cleaned)

    merged = "\n\n".join(p for p in cleaned_parts if p)
    merged = "\n\n".join(blk.strip() for blk in merged.split("\n\n") if blk.strip())
    return merged.strip()

# ================ Prompt & Few-shot cho chunking ================

def build_chunking_prompt() -> str:
    return textwrap.dedent("""
      You are an English reading tutor. Split the input into NON-OVERLAPPING phrase chunks
      (e.g., discourse marker/interjection, clause, noun phrase, verb phrase, prepositional phrase,
      participial phrase, idiom/collocation, phrasal verb). Use the EXACT substrings from the source
      (do not paraphrase or normalize case), and preserve the original order.

      For each chunk, output:
        - extraction_class: "chunk"
        - extraction_text: the exact substring from the source text
        - attributes:
            function: one of {discourse, clause, NP, VP, PP, participial, idiom, phrasal_verb, other}
            head: the head word(s) or main token(s)
            keywords: up to 3 salient tokens for vocabulary (base form if helpful)
            gloss_vi: concise Vietnamese gloss (<= 20 words), plain text (no quotes)

      Rules:
        - Do not overlap chunks.
        - Do not drop punctuation; if a standalone discourse marker (e.g., "Excellent!"), keep it as a chunk.
        - Prefer phrase-level boundaries that match natural reading units for chunking/phrase reading.
        - Never invent text not present in the source. Return spans that map exactly to the source.
    """).strip()

def fewshot_examples() -> list:
    return [
        lx.data.ExampleData(
            text=("Excellent! The logs show our RBAC system is running successfully "
                  "with all authentication flows working correctly."),
            extractions=[
                lx.data.Extraction(
                    extraction_class="chunk",
                    extraction_text="Excellent!",
                    attributes={"function": "discourse", "head": "Excellent",
                                "keywords": ["excellent"], "gloss_vi": "Tuyệt vời!"}
                ),
                lx.data.Extraction(
                    extraction_class="chunk",
                    extraction_text="The logs show",
                    attributes={"function": "clause", "head": "show",
                                "keywords": ["log", "show"], "gloss_vi": "Nhật ký cho thấy"}
                ),
                lx.data.Extraction(
                    extraction_class="chunk",
                    extraction_text="our RBAC system",
                    attributes={"function": "NP", "head": "system",
                                "keywords": ["RBAC", "system"], "gloss_vi": "hệ thống RBAC của chúng tôi"}
                ),
                lx.data.Extraction(
                    extraction_class="chunk",
                    extraction_text="is running successfully",
                    attributes={"function": "VP", "head": "running",
                                "keywords": ["run", "successfully"], "gloss_vi": "đang chạy thành công"}
                ),
                lx.data.Extraction(
                    extraction_class="chunk",
                    extraction_text="with all authentication flows",
                    attributes={"function": "PP", "head": "with",
                                "keywords": ["authentication", "flow"], "gloss_vi": "với tất cả luồng xác thực"}
                ),
                lx.data.Extraction(
                    extraction_class="chunk",
                    extraction_text="working correctly",
                    attributes={"function": "participial", "head": "working",
                                "keywords": ["work", "correctly"], "gloss_vi": "hoạt động đúng"}
                ),
            ],
        )
    ]

# ================ Hậu xử lý: Việt hoá function & head ================

def _decorate_function_label(raw_func: str) -> str:
    """
    Chuyển 'PP' -> 'PP (Prepositional Phrase – Cụm giới từ)', v.v.
    Nếu không map được, giữ nguyên.
    """
    if not raw_func:
        return raw_func
    # thử key chuẩn trước, nếu không có thì trả nguyên
    return FUNCTION_EXPLAIN.get(raw_func, FUNCTION_EXPLAIN.get(raw_func.strip(), raw_func))

def _decorate_head_label(raw_head: str, raw_func: str) -> str:
    """
    Thêm giải thích tiếng Việt cho head theo function:
    ví dụ: head='with', function='PP' -> 'with (giới từ mở đầu cụm)'
    """
    if not raw_head:
        return raw_head
    hint = HEAD_HINT_BY_FUNCTION.get(raw_func, HEAD_HINT_BY_FUNCTION.get(raw_func.strip(), None))
    if hint:
        return f"{raw_head} ({hint})"
    return raw_head

def _decorate_extractions_in_obj(obj: Dict[str, Any]) -> Dict[str, Any]:
    """
    Duyệt qua cấu trúc JSON (đã dump từ LangExtract) và
    trang điểm lại attributes.function & attributes.head.
    """
    def decorate_one_extraction(ex: Dict[str, Any]) -> None:
        attrs = ex.get("attributes") or {}
        raw_func = attrs.get("function")
        raw_head = attrs.get("head")

        # Chuẩn hoá function
        attrs["function"] = _decorate_function_label(raw_func) if raw_func else raw_func
        # Chuẩn hoá head theo function gốc (chưa trang điểm)
        base_func_key = raw_func if raw_func else ""
        attrs["head"] = _decorate_head_label(raw_head, base_func_key) if raw_head else raw_head

        ex["attributes"] = attrs

    # Trường hợp phổ biến: obj có key 'extractions'
    if "extractions" in obj and isinstance(obj["extractions"], list):
        for ex in obj["extractions"]:
            if isinstance(ex, dict):
                decorate_one_extraction(ex)

    # Nếu tài liệu lồng sâu (documents/items...), ta duyệt đệ quy
    for k, v in obj.items():
        if isinstance(v, dict):
            _decorate_extractions_in_obj(v)
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, dict):
                    _decorate_extractions_in_obj(item)

    return obj

# ================ Quy trình chính ================

def main():
    gemini_key, firecrawl_key = load_env_or_fail()
    url = get_url_from_cli()
    assert url.startswith("http"), "URL phải bắt đầu bằng http(s)://"

    print("[1/5] Gọi Firecrawl để lấy markdown…")
    markdown_text = fetch_markdown_via_firecrawl(url, firecrawl_key)

    print("[2/5] Dùng Gemini 2.5 Flash rewrite → plain TEXT…")
    cleaned_text = rewrite_with_gemini(markdown_text, gemini_key)

    print("[3/5] Chunking bằng LangExtract…")
    prompt = build_chunking_prompt()
    examples = fewshot_examples()

    result = lx.extract(
        text_or_documents=cleaned_text,
        prompt_description=prompt,
        examples=examples,
        model_id="gemini-2.5-flash",
    )

    # Lưu raw trước khi trang điểm
    raw_jsonl = "extraction_results.jsonl"
    lx.io.save_annotated_documents([result], output_name="extraction_results.jsonl", output_dir=".")

    # Đọc lại JSONL, trang điểm function/head, ghi sang file mới
    print("[4/5] Việt hoá function/head…")
    decorated_jsonl = "extraction_results_decorated.jsonl"
    with open(raw_jsonl, "r", encoding="utf-8") as fin, open(decorated_jsonl, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj = _decorate_extractions_in_obj(obj)
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print("[5/5] Xuất HTML…")
    html_obj = lx.visualize(decorated_jsonl)
    html_str = getattr(html_obj, "data", str(html_obj))
    with open("visualization.html", "w", encoding="utf-8") as f:
        f.write(html_str)

    print(f"\nĐã lấy & làm sạch nội dung từ: {url}")
    print("✅ Xong! Mở file visualization.html để xem, các chunk đã có giải thích sẵn cho function/head.")


if __name__ == "__main__":
    main()
