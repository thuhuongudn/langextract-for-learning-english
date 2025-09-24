# extract_and_visualize.py
import os
import sys
import re
import json
import time
import textwrap
from typing import List, Dict, Any

import requests
from dotenv import load_dotenv
import langextract as lx
from langextract.core.exceptions import InferenceRuntimeError

# OpenAI SDK dùng với OpenRouter endpoint
from openai import OpenAI

# Fallback markdown -> plain text
import markdown2
from bs4 import BeautifulSoup


# =============== Cấu hình chung ===============
# Model qua OpenRouter
OR_MODEL_REWRITE  = "google/gemini-2.5-flash"
OR_MODEL_SUMMARY  = "google/gemini-2.5-flash"
# Model cho LangExtract (provider OpenAI-compatible; tên phải khớp pattern '^gpt-4')
LX_MODEL_EXTRACT  = "gpt-4o-mini"

REWRITE_CHARS_PER_CHUNK = 10000
GEN_TEMPERATURE = 0.2
MAX_INPUT_CHARS_FOR_EXTRACT = 15000  # cắt bớt input cho LangExtract để giảm số call nội bộ

# Giải thích nhãn function (để Việt hoá trực tiếp)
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
# Gợi ý hiển thị head theo function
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


# =============== Helpers: env & client & IO ===============
def load_env_relaxed():
    """
    Nới lỏng: TEXT mode không cần FIRECRAWL_API_KEY. Vẫn cần OpenRouter token.
    """
    load_dotenv()
    firecrawl_key = os.getenv("FIRECRAWL_API_KEY")
    or_api_key = os.getenv("OPENAI_API_KEY")
    or_base_url = os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    if not or_api_key:
        raise RuntimeError("Thiếu OPENAI_API_KEY (OpenRouter token) trong .env")
    return firecrawl_key, or_api_key, or_base_url


def get_cli_mode_or_none():
    """
    Nếu có đối số dòng lệnh:
      --text "..."  => ('text', string)
      http(s)://..  => ('url', string)
      khác           => ('text', join argv)
    Không có => None
    """
    if len(sys.argv) >= 2:
        if sys.argv[1] == "--text":
            joined = " ".join(sys.argv[2:]).strip()
            return ("text", joined)
        arg1 = " ".join(sys.argv[1:]).strip()
        if arg1.startswith("http://") or arg1.startswith("https://"):
            return ("url", arg1)
        return ("text", arg1)
    return None


def ask_input_interactive() -> tuple[str, str]:
    """Hỏi người dùng chọn URL hay TEXT (dán nhiều dòng bằng Ctrl+D để kết thúc)."""
    print("\nChọn nguồn đầu vào:")
    print("  1) URL (tự động crawl nội dung)")
    print("  2) TEXT (dán trực tiếp đoạn tiếng Anh để học)")
    choice = input("Nhập 1 hoặc 2: ").strip()
    if choice == "2":
        print("\nDán/Víết TEXT (Ctrl+D để kết thúc nhập nhiều dòng):")
        print("---------------------------------------------------")
        try:
            text = sys.stdin.read().strip()
        except Exception:
            text = input().strip()
        if not text:
            text = input("(Hoặc nhập 1 dòng TEXT): ").strip()
        return ("text", text)
    else:
        url = input("Nhập URL: ").strip()
        return ("url", url)


def make_openrouter_client(or_api_key: str, or_base_url: str) -> OpenAI:
    return OpenAI(api_key=or_api_key, base_url=or_base_url)


def fetch_markdown_via_firecrawl(url: str, firecrawl_key: str, timeout: int = 60) -> str:
    """Gọi Firecrawl v2 /scrape để lấy markdown phần nội dung chính."""
    resp = requests.post(
        "https://api.firecrawl.dev/v2/scrape",
        headers={
            "Authorization": f"Bearer {firecrawl_key}",
            "Content-Type": "application/json",
        },
        json={"url": url, "formats": ["markdown"]},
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


# =============== Làm sạch nội dung (fallback) ===============
def markdown_to_plain_text(md: str) -> str:
    """Fallback: markdown -> HTML -> plain text (giữ xuống dòng, bỏ heading/link)."""
    html = markdown2.markdown(md)
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text("\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# =============== OpenRouter chat helper ===============
def or_chat_complete(client: OpenAI, model: str, system: str, user: str, temperature: float = 0.2) -> str:
    """Gọi OpenRouter qua OpenAI SDK (chat.completions) và trả text an toàn."""
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


# =============== Rewrite bằng OpenRouter (Gemini 2.5 Flash) ===============
def rewrite_with_openrouter(markdown_text: str, client: OpenAI) -> str:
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
    """).strip()

    chunks = [
        markdown_text[i:i + REWRITE_CHARS_PER_CHUNK]
        for i in range(0, len(markdown_text), REWRITE_CHARS_PER_CHUNK)
    ] or [""]

    cleaned_parts = []
    for idx, chunk in enumerate(chunks, 1):
        prompt = f"Rewrite this piece (part {idx}/{len(chunks)}) as clean plain text:\n---\n{chunk}"
        try:
            cleaned = or_chat_complete(client, OR_MODEL_REWRITE, sys_inst, prompt, temperature=GEN_TEMPERATURE)
        except Exception:
            cleaned = ""
        if not cleaned:
            print(f"[rewrite] chunk {idx} rỗng/lỗi → dùng fallback markdown_to_plain_text")
            cleaned = markdown_to_plain_text(chunk)
        cleaned_parts.append(cleaned)

    merged = "\n\n".join(p for p in cleaned_parts if p)
    merged = "\n\n".join(blk.strip() for blk in merged.split("\n\n") if blk.strip())
    return merged.strip()


# =============== Prompt & Few-shot cho chunking (short-chunk) ===============
def build_chunking_prompt() -> str:
    return textwrap.dedent("""
      You are an English reading tutor. Split the input into NON-OVERLAPPING, SHORT phrase chunks.
      Keep EXACT substrings from the source (no paraphrasing, preserve order & casing).

      Target chunk length:
        - Typical chunk: 2–7 words.
        - Clauses: ≤ 12 words (split long clauses into smaller phrase units).
        - If a span exceeds the limit, split at natural boundaries (comma, semicolon,
          coordinating conjunctions: and/but/or, prepositional starts, infinitives, participials).
        - Do NOT merge multiple phrases into one long chunk.

      Allowed chunk types (use the most specific you can):
        {discourse, clause, NP, VP, PP, participial, idiom, phrasal_verb, other}

      For each chunk, output:
        - extraction_class: "chunk"
        - extraction_text: exact substring from the source (exclude trailing punctuation unless discourse)
        - attributes:
            function: one of the above
            head: head word(s) of the phrase (NP→noun head; VP→main verb; PP→preposition)
            keywords: up to 3 useful vocabulary lemmas
            gloss_vi: concise Vietnamese gloss (≤ 12 words), no quotes

      Rules:
        - No overlapping chunks.
        - Keep punctuation with the nearest preceding phrase if it’s a standalone discourse marker; otherwise exclude trailing punctuation (. , ; : ! ?).
        - Prefer phrase-level units (NP/VP/PP/participial/idiom) over full long clauses.
        - Never invent text not in source.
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


# =============== Việt hoá function & head ===============
def _decorate_function_label(raw_func: str) -> str:
    if not raw_func:
        return raw_func
    return FUNCTION_EXPLAIN.get(raw_func, FUNCTION_EXPLAIN.get(raw_func.strip(), raw_func))


def _decorate_head_label(raw_head: str, raw_func: str) -> str:
    if not raw_head:
        return raw_head
    hint = HEAD_HINT_BY_FUNCTION.get(raw_func, HEAD_HINT_BY_FUNCTION.get(raw_func.strip(), None))
    if hint:
        return f"{raw_head} ({hint})"
    return raw_head


def _decorate_extractions_in_obj(obj: Dict[str, Any]) -> Dict[str, Any]:
    def decorate_one_extraction(ex: Dict[str, Any]) -> None:
        attrs = ex.get("attributes") or {}
        raw_func = attrs.get("function")
        raw_head = attrs.get("head")
        attrs["function"] = _decorate_function_label(raw_func) if raw_func else raw_func
        base_func_key = raw_func if raw_func else ""
        attrs["head"] = _decorate_head_label(raw_head, base_func_key) if raw_head else raw_head
        ex["attributes"] = attrs

    if "extractions" in obj and isinstance(obj["extractions"], list):
        for ex in obj["extractions"]:
            if isinstance(ex, dict):
                decorate_one_extraction(ex)

    # duyệt đệ quy nếu lồng sâu
    for k, v in obj.items():
        if isinstance(v, dict):
            _decorate_extractions_in_obj(v)
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, dict):
                    _decorate_extractions_in_obj(item)
    return obj


# =============== Tóm tắt tiếng Việt (F1) qua OpenRouter ===============
def summarize_vi_with_openrouter(text: str, client: OpenAI, target_ratio: float = 0.5) -> str:
    orig_len = len(text)
    target_chars = max(800, int(orig_len * target_ratio))
    min_chars = int(target_chars * 0.9)
    max_chars = int(target_chars * 1.1)

    sys_inst = textwrap.dedent(f"""
      You are a careful summarizer in Vietnamese.
      Task: Summarize the article into Vietnamese with {target_ratio:.0%} of the original length (±10%).
      Constraints:
      - Output purely in Vietnamese, clear paragraphs.
      - Length target: between {min_chars} and {max_chars} characters.
      - Preserve key ideas; do not invent new facts.
      - No headings, no bullets; just clean paragraphs.
    """).strip()

    try:
        summary = or_chat_complete(
            client,
            model=OR_MODEL_SUMMARY,
            system=sys_inst,
            user=f"Summarize this into Vietnamese clean paragraphs only:\n---\n{text}",
            temperature=0.2,
        )
    except Exception:
        summary = ""
    return (summary or "").strip()


# =============== HTML helpers (summary + inline voice) ===============
def _inject_before_body_end(html_str: str, inject_html: str) -> str:
    lower = html_str.lower()
    idx = lower.rfind("</body>")
    if idx == -1:
        return html_str + inject_html
    return html_str[:idx] + inject_html + html_str[idx:]


def _render_vi_summary_section(vi_summary: str) -> str:
    import html as _html
    paragraphs = "\n".join(
        f"<p>{_html.escape(p.strip())}</p>"
        for p in vi_summary.split("\n\n") if p.strip()
    )
    return f"""
    <section id="vi-summary" style="margin:2rem 0;padding:1rem;border:1px solid #e5e7eb;border-radius:12px;">
      <h2 style="margin:0 0 .5rem 0;font-size:1.25rem;">Tóm tắt tiếng Việt (~50%)</h2>
      {paragraphs}
    </section>
    """


def _inject_inline_chunk_voice_controls(html_str: str) -> str:
    """Chèn JS/CSS: gắn nút 🔊 vào từng span 'chunk' ngay trong highlight (sanitize text)."""
    snippet = r"""
<style>
  .lx-inline-voice-btn{
    position:absolute; right:-18px; top:-10px;
    font-size:12px; line-height:1; padding:2px 6px;
    border:1px solid #d1d5db; border-radius:8px; background:#f9fafb;
    cursor:pointer; opacity:0; transition:opacity .12s ease;
  }
  .lx-chunk-voice-wrap{ position:relative; }
  .lx-chunk-voice-wrap:hover .lx-inline-voice-btn{ opacity:1; }
</style>
<script>
(function(){
  function speak(text){
    if(!window.speechSynthesis){ alert("Trình duyệt không hỗ trợ Speech Synthesis."); return; }
    window.speechSynthesis.cancel();
    const u=new SpeechSynthesisUtterance(text);
    u.lang="en-US"; u.rate=1.0; u.pitch=1.0;
    window.speechSynthesis.speak(u);
  }

  function isLikelyChunk(el){
    const cls=(el.className||"").toString().toLowerCase();
    if(/chunk|entity|highlight/.test(cls)) return true;
    const cs=getComputedStyle(el);
    const bg=cs.backgroundColor||"";
    const hasBg = bg && bg!=="rgba(0, 0, 0, 0)" && bg!=="transparent";
    const br = parseFloat((cs.borderRadius||"0").replace("px","")) || 0;
    return hasBg && br>=3;
  }

  function sanitizeText(t){
    if(!t) return t;
    t = t.replace(/\s+/g, ' ').trim();
    // bỏ dấu câu đầu/cuối (.,;:!? và dấu phẩy)
    t = t.replace(/^[\s,.;:!?]+|[\s,.;:!?]+$/g, '');
    return t;
  }

  function attach(el){
    if(el.dataset.voiceAttached==="1") return;
    const raw=(el.innerText||"");
    const text=sanitizeText(raw);
    if(!text || text.length<2 || text.length>400) return;

    const wrap=document.createElement("span");
    wrap.className="lx-chunk-voice-wrap";
    el.parentNode.insertBefore(wrap, el);
    wrap.appendChild(el);

    const btn=document.createElement("button");
    btn.className="lx-inline-voice-btn";
    btn.title="Nghe chunk này";
    btn.textContent="🔊";
    btn.addEventListener("click", function(ev){
      ev.stopPropagation(); ev.preventDefault();
      speak(text);
    });
    wrap.appendChild(btn);

    el.dataset.voiceAttached="1";
  }

  function scanAndAttach(){
    const candidates = document.querySelectorAll("span, mark, .entity, .highlight, .chunk");
    candidates.forEach(function(el){
      try{ if(isLikelyChunk(el)) attach(el); }catch(e){}
    });
  }

  if(document.readyState==="loading"){
    document.addEventListener("DOMContentLoaded", scanAndAttach);
  }else{
    scanAndAttach();
  }

  document.body.addEventListener("click", function(e){
    const t=e.target; if(!t) return;
    const txt=(t.textContent||"").toLowerCase();
    if(/next|previous|play/.test(txt)){ setTimeout(scanAndAttach, 60); }
  }, true);
})();
</script>
"""
    return _inject_before_body_end(html_str, snippet)


# =============== Extract an toàn (retry/backoff) ===============
def safe_extract_with_retry(text: str, prompt: str, examples: list, model_id: str,
                            retries: int = 1, backoff_sec: int = 10):
    last_err = None
    for attempt in range(retries + 1):
        try:
            return lx.extract(
                text_or_documents=text,
                prompt_description=prompt,
                examples=examples,
                model_id=model_id,
            )
        except InferenceRuntimeError as e:
            last_err = e
            msg = str(e)
            print(f"[extract] lỗi: {msg}")
            if attempt < retries:
                print(f"[extract] thử lại sau {backoff_sec}s…")
                time.sleep(backoff_sec)
                continue
            else:
                raise last_err


# =============== Quy trình chính ===============
def main():
    firecrawl_key, or_api_key, or_base_url = load_env_relaxed()

    # Ưu tiên CLI; nếu không có thì hỏi tương tác
    cli = get_cli_mode_or_none()
    if cli is None:
        mode, value = ask_input_interactive()
    else:
        mode, value = cli

    # OpenRouter client
    or_client = make_openrouter_client(or_api_key, or_base_url)

    if mode == "url":
        url = value
        assert url.startswith("http"), "URL phải bắt đầu bằng http(s)://"
        if not firecrawl_key:
            raise RuntimeError("Bạn chọn URL nhưng thiếu FIRECRAWL_API_KEY trong .env")
        print("[1/5] Gọi Firecrawl để lấy markdown…")
        markdown_text = fetch_markdown_via_firecrawl(url, firecrawl_key)
        source_label = f"URL: {url}"
    else:
        print("[1/5] Nhận TEXT từ người dùng…")
        markdown_text = value  # có thể là plain text hoặc markdown
        source_label = "TEXT (user input)"

    print("[2/5] Dùng OpenRouter(Gemini 2.5 Flash) rewrite → plain TEXT…")
    cleaned_text = rewrite_with_openrouter(markdown_text, or_client)

    print("[3/5] Chunking bằng LangExtract qua OpenRouter (short chunks)…")
    prompt = build_chunking_prompt()
    examples = fewshot_examples()

    text_for_extract = cleaned_text[:MAX_INPUT_CHARS_FOR_EXTRACT]
    result = safe_extract_with_retry(
        text=text_for_extract,
        prompt=prompt,
        examples=examples,
        model_id=LX_MODEL_EXTRACT,   # gpt-4o-mini (qua OpenRouter OpenAI-compat)
        retries=1,
        backoff_sec=10,
    )

    # Lưu bản raw trước
    raw_jsonl = "extraction_results.jsonl"
    lx.io.save_annotated_documents([result], output_name=raw_jsonl, output_dir=".")

    # Việt hoá function/head + tóm tắt & xuất HTML
    print("[4/5] Việt hoá function/head + tóm tắt & xuất HTML…")
    decorated_jsonl = "extraction_results_decorated.jsonl"
    with open(raw_jsonl, "r", encoding="utf-8") as fin, open(decorated_jsonl, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj = _decorate_extractions_in_obj(obj)
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

    vi_summary = summarize_vi_with_openrouter(cleaned_text, or_client, target_ratio=0.5)

    html_obj = lx.visualize(decorated_jsonl)
    html_str = getattr(html_obj, "data", str(html_obj))

    if vi_summary:
        html_str = _inject_before_body_end(html_str, _render_vi_summary_section(vi_summary))

    html_str = _inject_inline_chunk_voice_controls(html_str)

    with open("visualization.html", "w", encoding="utf-8") as f:
        f.write(html_str)

    print(f"\nNguồn đầu vào: {source_label}")
    print("✅ Xong! Mở file visualization.html để xem (tóm tắt tiếng Việt + nút 🔊 ngay trên chunk).")


if __name__ == "__main__":
    main()
