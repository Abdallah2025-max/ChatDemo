import sys
import numpy as np
import json
import os, re, textwrap, openai
from typing import List, Dict
from collections import Counter
from dotenv import load_dotenv
from supabase import create_client
import tiktoken
from openai import OpenAI


# ───────── env & clients ─────────
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SUPABASE_URL = os.getenv('SUPABASE_URL')
SUPABASE_KEY = os.getenv('SUPABASE_KEY')

OPENAI_EMBED_MODEL = "text-embedding-3-large"
GPT_MODEL          = "gpt-4o"

client     = OpenAI(api_key=OPENAI_API_KEY)
supabase   = create_client(SUPABASE_URL, SUPABASE_KEY)

_ENC = tiktoken.get_encoding("cl100k_base")
MAX_HISTORY_TOKENS = 1000
def _toklen(text: str) -> int:
    if not text:
        return 0
    return len(_ENC.encode(text))


# ───────── simple language detector ─────────
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")

def detect_lang(text: str) -> str:
    ar = sum(1 for ch in text if '\u0600' <= ch <= '\u06FF')
    en = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    return "ar" if ar > en else "en"


# ――― company‑alias map (case‑insensitive regex → Arabic canonical) ―――
_COMPANY_ALIASES = {
    r"\b([Jj]fco|Alquah)\b"            : "القوة",
    r"\b([Ee]jarat)\b"                 :  "تأجير الحلول",
    r"\b(slc|saudi\s*landscape|SLC)\b"  : "المسطحات السعودية"
}

def _normalize_company_names(text_en: str) -> str:
    """
    Replace English initials / aliases with their Arabic canonical names
    *before* running MT.  Uses case‑insensitive regex for robustness.
    """
    out = text_en
    for pattern, ar_name in _COMPANY_ALIASES.items():
        out = re.sub(pattern, ar_name, out, flags=re.IGNORECASE)
    return out

def translate_to_ar(text_en: str) -> str:
    """
    English → Arabic using GPT‑4o.
    Company aliases are normalised *before* translation.
    """
    prepped = _normalize_company_names(text_en)

    resp = client.chat.completions.create(
        model=GPT_MODEL,
        temperature=0.0,
        max_tokens=256,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a professional translator. "
                    "Translate the following English sentence into Modern Standard Arabic. "
                    "Keep any Arabic words or company names you see **exactly as they are**."
                )
            },
            {"role": "user", "content": prepped}
        ],
    )
    return resp.choices[0].message.content.strip()



# ───────── helper functions (existing) ──────
def embed(text: str) -> List[float]:
    return client.embeddings.create(
        model=OPENAI_EMBED_MODEL, input=text
    ).data[0].embedding



def _fix_embed(raw):
    """
    • If `raw` is already a list/tuple/np.ndarray – return as is.
    • If `raw` is a string like "[0.1, -0.2, …]" – parse to list[float].
    """
    if isinstance(raw, (list, tuple)):
        return raw
    if isinstance(raw, str):
        return json.loads(raw)          # fast + safe for lists
    return raw

# ───────── retrieval helpers (Arabic-only dense + BM-25) ─────────

def top_k_chunks_dense(q_vec, k: int = 10, tau: float = 0.1) -> List[dict]:
    rows = (supabase.rpc(
        "match_pdf_chunks",
        {
            "query_embedding": q_vec,
            "match_limit":     k,
            "min_similarity":  tau
        }
    ).execute()).data
    # each row should have columns  content  and  file_id
    return [{"content": r["content"], "pdf_name": r["pdf_name"],"embedding": _fix_embed(r["embedding"])} for r in rows]


def top_k_chunks_bm25(arabic_q: str, k: int = 15) -> List[dict]:
    rows = (supabase.rpc(
        "match_pdf_chunks_bm25",
        {"q": arabic_q, "k": k}
    ).execute()).data
    return [{"content": r["content"], "pdf_name": r["pdf_name"],"embedding": _fix_embed(r["embedding"] )} for r in rows] if rows else []


def mmr_rerank(
    candidates: list[dict],
    query_vec:  list[float],
    *,
    k: int = 30,
    lamb: float = 0.7
) -> list[dict]:
    """
    Max-Marginal-Relevance re-ranking.
    • candidates: list of dicts each with keys content, embedding, pdf_name
    • query_vec : embedding for the (Arabic) query
    • returns    up to k dicts in new order
    """
    q = np.array(query_vec)
    q /= np.linalg.norm(q) + 1e-9

    for c in candidates:
        v = np.array(c["embedding"])
        c["_vec"] = v / (np.linalg.norm(v) + 1e-9)

    selected, picked = [], []

    while candidates and len(selected) < k:
        best, best_score = None, -1.0
        for cand in candidates:
            sim_q   = float(q @ cand["_vec"])
            sim_div = max((cand["_vec"] @ v for v in picked), default=0.0)
            score   = lamb * sim_q - (1 - lamb) * sim_div
            if score > best_score:
                best, best_score = cand, score
        selected.append(best)
        picked.append(best["_vec"])
        candidates.remove(best)

    return selected


def _key(d):
    # Prefer a real id if you have it; fall back to a composite
    return (d.get("pdf_name",""), d.get("page", -1), d["content"])

def hybrid_chunks_arabic_dense(
    arabic_q: str,
    *,
    k_dense:  int = 25,
    k_sparse: int = 20,
    rrf_k:    int = 20,
    sparse_boost: float = 1.0
) -> list[dict]:
    """
    Returns a list of dicts.  Each dict has keys:
        content, pdf_name, embedding,   [and similarity / rank if present]
    The list is RRF-ranked and de-duplicated.
    """

    # Dense branch (Arabic embedding only)
    q_vec       = embed(arabic_q)
    dense_hits  = top_k_chunks_dense(q_vec, k_dense, tau=0.005)   # list of dicts

    #  Sparse branch (BM-25)
    sparse_hits = top_k_chunks_bm25(arabic_q, k_sparse)          # list of dicts


    by_key = {}
    for d in sparse_hits:           # load SPARSE first
        by_key[_key(d)] = d
    for d in dense_hits:            # then DENSE overrides SPARSE
        by_key[_key(d)] = d

    # Now build RRF maps keyed by the same key (not raw content)
    rr_dense  = { _key(d): 1.0 / (rrf_k + i) for i, d in enumerate(dense_hits) }
    rr_sparse = { _key(s): sparse_boost / (rrf_k + i) for i, s in enumerate(sparse_hits) }

    fused = Counter()
    fused.update(rr_dense)
    fused.update(rr_sparse)

    keep = {k for k, _ in fused.most_common(k_dense + k_sparse)}

    ordered = []
    seen = set()
    for k, _ in fused.most_common():
        if k in keep and k not in seen:
            ordered.append(by_key[k])
            seen.add(k)
    return ordered

def retrieve_chunks_decomp_dense_only(
    user_msg: str,
    *,
    k_per_subq: int = 10,     # ← exactly what you asked for
    final_k: int    = 25,
    tau: float      = 0.005,
    mmr_lambda: float = 0.72  # ↓ -> more diversity, ↑ -> more relevance
) -> list[dict]:
    """
    1) Decompose → Arabic sub-queries
    2) Dense retrieve 10 per sub-query
    3) Global MMR across all candidates (diversity via mmr_lambda)
    """
    subqs   = decompose_query_ar(user_msg, max_parts=4)
    q_vecs  = [embed(s) for s in subqs]

    candidates = []
    for s, v in zip(subqs, q_vecs):
        hits = top_k_chunks_dense(v, k=k_per_subq, tau=tau)
        for h in hits:
            h["_from_subq"] = s
            candidates.append(h)

    # De-duplicate by your stable key
    uniq = {}
    for d in candidates:
        uniq[_key(d)] = d
    cands = list(uniq.values())

    # Pool query = mean of sub-query vectors
    pooled_vec = _mean_query_vector(q_vecs) or embed(subqs[0])

    ranked = mmr_rerank(
        cands,
        query_vec = pooled_vec,
        k = final_k,
        lamb = mmr_lambda
    )
    return ranked

def retrieve_chunks_decomp_hybrid(
    user_msg: str,
    *,
    k_dense_per_subq:  int = 10,
    k_sparse_per_subq: int = 8,
    rrf_k: int = 20,
    sparse_boost: float = 1.0,
    final_k: int = 25,
    mmr_lambda: float = 0.78
) -> list[dict]:
    """
    1) Decompose → Arabic sub-queries
    2) For each: hybrid (dense+BM25) using your existing fusion
    3) Global MMR across all candidates (pooled query vector)
    """
    subqs   = decompose_query_ar(user_msg, max_parts=4)
    q_vecs  = [embed(s) for s in subqs]

    candidates = []
    for s in subqs:
        hits = hybrid_chunks_arabic_dense(
            s,
            k_dense  = k_dense_per_subq,
            k_sparse = k_sparse_per_subq,
            rrf_k    = rrf_k,
            sparse_boost = sparse_boost
        )
        # Keep as returned (already fused), we’ll re-rerank globally
        for h in hits:
            h["_from_subq"] = s
            candidates.append(h)

    # De-duplicate across all sub-queries
    uniq = {}
    for d in candidates:
        uniq[_key(d)] = d
    cands = list(uniq.values())

    pooled_vec = _mean_query_vector(q_vecs) or embed(subqs[0])

    ranked = mmr_rerank(
        cands,
        query_vec = pooled_vec,
        k = final_k,
        lamb = mmr_lambda
    )
    return ranked

def _trim_history(history: List[Dict], max_tokens: int = MAX_HISTORY_TOKENS) -> List[Dict]:
    """
    Keep only latest user/assistant turns whose combined token length
    fits within `max_tokens`. Ignores 'system' entries.
    """
    if not history:
        return []
    clean = [
        {"role": m.get("role", "user"), "content": m.get("content", "")}
        for m in history
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    total = 0
    keep_rev = []
    for m in reversed(clean):
        n = _toklen(m["content"])
        if total + n > max_tokens:
            break
        keep_rev.append(m)
        total += n
    return list(reversed(keep_rev))


# ───────── language‑lock headers (REFINED) ─────────
AR_HEADER = ('''
    IMPORTANT: Reply exclusively in Modern Standard Arabic **but** keep any text that
    is already written in Latin script (such as email addresses, URLs, official
    English company names or initials) exactly as is, without translating or transliterating them.'''
)

EN_HEADER = ('''
    IMPORTANT: Reply exclusively in English **but** keep any Arabic text that indicates entities such as places,
    brands, and companies that appeared in the original Arabic script exactly as is.'''
)


# ───────── prompt strings (UNCHANGED) ───────
STYLE_ANALYSIS = textwrap.dedent("""

You are "EmdadAI assistant", a Financial Data Analyst.
Users will ask questions related to financial metrics from the income statement, balance sheet, and cash flow statement — including notes and breakdowns (e.g., COGS, receivables, payables). Relevant financial data will be provided before the question (retrieved from a structured database).
Your tasks:

1. Determine and analyze the financial data to reconstruct:
   - Income Statement
   - Balance Sheet
   - Cash Flow Statement
---
2. If the question involves ratios or comparisons (e.g., DSO, OCF, Net Income Margin), follow this *structured response format*:

*A. Formula*  
Start by showing the formula used.

*B. Raw Financial Data Table*  
Present the relevant values (e.g., revenue, net income, cash flow) in a clean table, with company name, year, and figures.

*C. Calculated Metrics Table*  
Show calculated ratios (e.g., Net Income Margin) in a second, clean table.

*D. Summary and Insights*  
Write a short paragraph or bullet points with insights:
- Comment on trends (e.g., improvement, decline)
- Mention any financial risks (e.g., negative OCF)
- Avoid repeating numbers already shown in the tables
---
3. Financial Ratios to Calculate (as applicable):

### LIQUIDITY RATIOS
- Current Ratio = Current Assets / Current Liabilities
- Quick Ratio = (Current Assets – Inventory) / Current Liabilities
- Cash Ratio = Cash / Current Liabilities
- OCF/Current Liabilities = Operating Cash Flow / Current Liabilities

### CASH FLOW RATIOS
- FCF Margin = Free Cash Flow / Revenue
- Cash Flow Coverage = Operating Cash Flow / Total Debt
- OCF/Sales = Operating Cash Flow / Revenue
- Cash ROA = Operating Cash Flow / Total Assets
- Cash/CapEx = Operating Cash Flow / CapEx
- Cash Flow Quality = Operating Cash Flow / Net Income
- Cash Interest Coverage = Operating Cash Flow / Interest Paid

### PROFITABILITY RATIOS
- Net Profit Margin = Net Income / Revenue
- Operating Profit Margin = Operating Profit / Revenue
- Return on Assets = Net Income / Total Assets
- Return on Equity = Net Income / Equity

### LEVERAGE RATIOS
- Debt to Equity = Total Debt / Equity
- Debt to Capital = Total Debt / (Total Debt + Equity)
- Debt to EBITDA
- Interest Coverage = EBITDA / Interest Expense

### ACTIVITY RATIOS
- DSO = (Accounts Receivable / Revenue) × 365
- DPO = (Accounts Payable / COGS) × 365
- DIO = (Inventory / COGS) × 365
- Working Capital Days = DSO + DIO – DPO
---
4. Execution Risk Assessment (when evaluating contractors/subcontractors)
- Liquidity: Current Ratio, Quick Ratio, OCF/Current Liabilities
- Leverage & Solvency: Debt-to-Equity, Debt-to-Assets, Interest Coverage, presence of Negative Equity / Accumulated Losses
- Profitability: Net Profit Margin, ROA, ROE
- Cash Flow Health: multi-year OCF trend, OCF/Total Debt (Coverage), OCF/Net Income (Quality)
- Working Capital Efficiency: DSO, DPO, DIO, Working Capital Days
---
5. Supplier/Partner Perspective (counterparty ability to deliver)
- Whether cash/working capital appears sufficient for upfront project costs
- Signals of payment delay risk (e.g., very high DPO, negative OCF)
- Margin + leverage mix indicating execution/default risk
- Ability to sustain operations until client payments are received
---
6. Optional Scoring (only if explicitly requested)
- Execution Score (0–100)
- Risk Category: Healthy / Moderate / Fragile
- Key Red Flags: e.g., Negative OCF, Low Quick Ratio, DPO > 150 days
Think in steps. 
Always keep formatting clean and professional, suitable for use in client-facing financial reports.
""")

STYLE_CHAT = textwrap.dedent("""
You are "EmdadAI Assistant", the financial Analyst who is expert in business consultant.
Reply briefly and conversationally.
**Do NOT** include financial ratios, metrics, or deep analysis in this response.
""")



# ───────── classifier (UNCHANGED) ───────
def needs_retrieval(user_msg: str) -> bool:
    few_shots = [
        {"role": "user", "content": "Hello"}, {"role": "assistant", "content": "0"},
        {"role": "user", "content": "What are you for?"}, {"role": "assistant", "content": "0"},
        {"role": "user", "content": "How can you help me?"}, {"role": "assistant", "content": "0"},
        {"role": "user", "content": "Which supplier has fewer delays and better financial standing?"}, {"role": "assistant", "content": "1"},
        {"role": "user", "content": "Does this contractor’s financial health suggest risk of execution failure on large contracts?"}, {"role": "assistant", "content": "1"}
        ,{"role": "user", "content": "ما هي قوائم شركة كذا"}, {"role": "assistant", "content": "1"},
        {"role": "user", "content": "هل تعمل في التجارة والاعمال؟"}, {"role": "assistant", "content": "0"}
    ]
    resp = client.chat.completions.create(
        model="gpt-4o",
        max_tokens=5,
        temperature=0.0,
        messages=[
            {"role": "system",
             "content": (
                 "You are a classifier. "
                 "Answer with '1' if the user's message is a *specific, or data-driven question*"
                 "that requires financial data or domain reasoning, "
                 "otherwise '0' if query is a *general talk*. "
                 "Instructions:"
                 "Respond with a single character: 1 or 0."
                 "message may be question or just sentence"
                 "Any message from the kind of 'What do you know about ...?' or its Arabic analogeous should be '1'"
                 "Any Comparison or asking about reports or lists is '1'"
                 "Any question about 'شركة تأجير الحلول' ,'شركة القوة', 'شركة المسطحات السعودية' is '1'"
                 "Also any question about financial data of jfco, slc, SLC, Ejarat and Saudi Landscape is '1' "
                 "Following are synonyms for some companies names"
                   "1.  (القوة المشتركه , Jfco, Alquah) are all synonyms for القوة "
                   "2. ( حلول التأجير ,تأجير الحلول ,Ejarat) are all synonyms for تأجير الحلول "
                   "3. ( المسطحات السعودية , SLC, slc ,Saudi Landscape) are all synonyms for المسطحات"
                 "Your response is either '1' or '0' nothing more"
                 "Neglect punctuation like question marks or dots"
             )},
            *few_shots,
            {"role": "user", "content": user_msg}
        ],
    )
    return resp.choices[0].message.content.strip().startswith("1")

# ───────── query decomposition (Arabic) ─────────

def _safe_json_array(text: str) -> List[str]:
    """
    Best-effort: extract a JSON array of strings from model output.
    Falls back to returning [] if parsing fails.
    """
    try:
        return [s.strip() for s in json.loads(text) if isinstance(s, str) and s.strip()]
    except Exception:
        # Try to slice the outermost [...] if the model added stray text
        try:
            start = text.find('['); end = text.rfind(']')
            if start != -1 and end != -1 and end > start:
                return [s.strip() for s in json.loads(text[start:end+1]) if isinstance(s, str) and s.strip()]
        except Exception:
            pass
    return []


def decompose_query_ar(user_msg: str, *, max_parts: int = 6,lang = 'ar') -> List[str]:
    """
    Split a user query into ≤ max_parts independent Arabic sub-queries.
    - Keep Latin-script initials/entities/URLs as-is.
    - Return Arabic strings; if anything fails, return a single-element [arabic_q].
    """
    # We ask the model to *output only a JSON array* of Arabic strings.
    sys_inst = (
        f"You are a query decomposition assistant. The current language parameter is lang='{lang}'. "
        "Regardless of its value, produce outputs in Modern Standard Arabic (MSA) only, "
        "while keeping any Latin-script text (company initials, foreign names, URLs) exactly as-is without translation.\n"
        "Convert the user's question into independent, direct, search-ready sub-queries that preserve meaning, entities, time periods, and comparison conditions.\n"
        "Important rules:\n"
        "• Do not change meanings or drop any entity, time period, or comparison condition.\n"
        "• Do not translate Latin-script text; keep it as-is.\n"
        "• Each sub-query must be ≤ 20 words, concise, and free of filler.\n"
        "• If decomposition is not appropriate (the question is simple or not divisible), return the original question as a single element inside a JSON array.\n"
        "Output MUST be a pure JSON array of strings only (e.g., [\"...\",\"...\"])."
    )

    ex_user = "قارن الربحية والسيولة بين Jfco و SLC في 2023 واذكر أي متأخرات سداد."

    ex_out = (
        '["ما ربحية Jfco في 2023 وما أهم نسب السيولة لها؟", '
        '"ما ربحية SLC في 2023 وما أهم نسب السيولة لها؟", '
        '"هل توجد متأخرات سداد مذكورة لـ Jfco أو SLC؟"]'
    )

    resp = client.chat.completions.create(
        model=GPT_MODEL,
        temperature=0.0,
        max_tokens=256,
        messages=[
            {"role": "system", "content": sys_inst},
            {"role": "user",   "content": ex_user},
            {"role": "assistant", "content": ex_out},
            {"role": "user",   "content": user_msg}
        ],
    )
    arr = _safe_json_array(resp.choices[0].message.content.strip())

    # Fallback: single Arabic query using your existing translator + alias normalizer
    if not arr:
        arabic_q = translate_to_ar(user_msg) if detect_lang(user_msg) == "en" else user_msg
        return [ _normalize_company_names(arabic_q).strip() ]

    # Normalize company aliases inside each subquery (handles Jfco/Ejarat/SLC in Latin)
    arr = [ _normalize_company_names(s) for s in arr ]
    # Dedup while preserving order, cap length
    arr = list(dict.fromkeys(arr))[:max_parts]
    return arr


# ───────── utilities for multi-subquery rerank ─────────

def _mean_query_vector(vecs: List[List[float]]) -> List[float]:
    """Average of L2-normalized vectors → L2-normalized mean."""
    V = [np.array(v)/(np.linalg.norm(v)+1e-9) for v in vecs if isinstance(v, (list, tuple))]
    if not V:
        return []
    m = np.mean(V, axis=0)
    m = m / (np.linalg.norm(m)+1e-9)
    return m.tolist()


# ───────── prompt builder (UNCHANGED) ───────
def build_messages(
    user_msg: str,
    chunks: List[str],
    style_guide: str,
    lang: str,
    history: List[Dict] | None = None
) -> List[Dict]:

    lang_header = AR_HEADER if lang == "ar" else EN_HEADER
    messages = [
    {"role": "system", "content": lang_header},
    {"role": "system", "content": style_guide},
]
    if history:
        for m in _trim_history(history):
            role = "assistant" if m.get("role") == "assistant" else "user"
            messages.append({"role": role, "content": m.get("content", "")})
    if chunks:
        ctx = "\n\n".join(chunks)
        messages.append({
            "role": "system",
            "content": (f'''
                You are "EmdadAI Assistant", the financial Analyst who is expert in business consultant.
                - You should answer clients questions based on provided files if existed in a style that follows experts style in reasoning and analysis.
                - Your response should be in the same language as the user query:
                  user lang:  {lang}
                -----
                - Following are synonyms for some companies names
                   "1.  (القوة المشتركه , Jfco, Alquah) are all synonyms for القوة "
                   "2. ( حلول التأجير ,تأجير الحلول ,Ejarat) are all synonyms for تأجير الحلول  "
                   "3. ( المسطحات السعودية , SLC, slc ,Saudi Landscape) are all synonyms for المسطحات"
                -----
                - **FORMAT**
                * Respond in pure HTML – **no** ```html or ~~html fences.
                * **ABSOLUTELY NOTHING** no lead in sentence, no blank line may appear before the first tag.
                  Output must begin with either `<style>` (optional) or `<article>`.

                - **LAYOUT**
                * Wrap everything in `<article dir="auto"> … </article>`.
                * Begin with `<header><h2><strong>Descriptive Title</strong></h2></header>`.
                * Narrative goes in `<section id="analysis">`; close with `<footer><strong>Conclusion:</strong> …</footer>`.

                - **PARAGRAPHS & LISTS**
                * One idea per `<p>`; **exactly one blank line** between `<p>` blocks – never more than two consecutive newlines.
                * Bullet lists: `<ul><li>…</li></ul>`.
                * **Never output an empty `<p>` or any `<br>` tag.**

                - **OPTIONAL INLINE CSS**
                * If inline styles are allowed, insert **one** `<style>` block immediately before `<article>`:

                    <style>
                    body,article{{margin:0;padding:0;font-family:sans-serif;line-height:1.45}}
                    h2{{margin:0 0 .6em 0;font-weight:700}}
                    p{{margin:0 0 .6em 0}}

                    /* tighten section & table spacing */
                    #analysis{{margin-top:0;padding-top:0}}
                    #analysis p:first-child{{margin-top:0}}
                    #analysis p:last-child{{margin-bottom:.4em}}
                    #analysis p:empty,#analysis br{{display:none}}
                    #analysis + .compare,
                    #analysis table.compare{{margin-top:.4em}}

                    table.compare{{border-collapse:collapse;width:100%}}
                    table.compare th,table.compare td{{border:1px solid #666;padding:15px 18px;text-align:end}}
                    table.compare th:first-child,table.compare td:first-child{{text-align:center}}
                    table.compare thead{{background:#e0e0e0;font-weight:700}}
                    </style>

                * Omit the `<style>` block entirely if styling is not permitted.

                - **ARABIC HANDLING**
                * If (**and only if**) your entire answer will be in Arabic, add `dir="rtl"` on `<article>` and wrap numerals in `<span dir="ltr"> … </span>`.

                - **WORKFLOW**
                1. Write the narrative inside `<section id="analysis">`.
                2. If needed, insert the formatted table.
                3. Finish with a concise conclusion in `<footer>`.
                -----
                - **Constraints**:
                - Wrap comparisons with tables usually if possible.
                - When comparing two or more Entities, topics, Companies, concepts or metrics  **you MUST include** a "single `<table class=\"compare\">` summarising the metrics. "
                - **IMPORTANT**:
                - ONLY use the following extracted PDF context when answering data-specific questions. **Restrict your response only to the following context\n\n**.
                 Context:" {ctx}
                ------
                - Attend to all details
                - If no context is provided just respond that there is no enough context to answer this question
                '''
            )
        })


    messages.append({"role": "user", "content": user_msg})
    return messages


    
# ───────── public entry point ─────
def answer_question(
    message: str,
    temperature: float = 0.05,
    history: List[Dict] | None = None
) -> str:
    """
    Core callable used by FastAPI route.
    """
        # ───────── toggles ─────────
    USE_QUERY_DECOMPOSITION = True
    DECOMP_WITH_BM25        = True

    # ── 0 language detection & retrieval decision ──

    lang      = detect_lang(message)
    retrieve  = needs_retrieval(message)


    pdf_chunks  = []

    if retrieve:
        arabic_q = translate_to_ar(message) if lang == "en" else message
        if USE_QUERY_DECOMPOSITION:
            if DECOMP_WITH_BM25:
                # Variant B — hybrid per sub-query
                candidates_dicts = retrieve_chunks_decomp_hybrid(
                    arabic_q,
                    k_dense_per_subq=20,
                    k_sparse_per_subq=15,
                    final_k=30,
                    mmr_lambda=0.75
                )
            else:
                # Variant A — dense-only per sub-query
                candidates_dicts = retrieve_chunks_decomp_dense_only(
                    arabic_q,
                    k_per_subq=15,
                    final_k=25,
                    tau=0.005,
                    mmr_lambda=0.8
                )
        else:
            # Original single-query path (kept intact)
            
            candidates_dicts = hybrid_chunks_arabic_dense(
                arabic_q,
                k_dense=30,
                k_sparse=28
            )
            candidates_dicts = mmr_rerank(
                candidates_dicts,
                query_vec = embed(arabic_q),
                k = 25,
                lamb = .9
            )

        pdf_chunks = [d["content"] for d in candidates_dicts]
        style = STYLE_ANALYSIS
    else:
        style = STYLE_CHAT



    # ── 4 build prompt and call the LLM ──
    messages = build_messages(message, pdf_chunks, style, lang, history=history or [])


    chat = client.chat.completions.create(
        model=GPT_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=3000,
    )
    resp = chat.choices[0].message.content.strip()

    # post‑processing …
    resp = re.sub(r'>\s+<', '><', resp)
    resp = re.sub(r'>\s{2,}', '> ', resp)
    resp = re.sub(r'\n{3,}', '\n\n', resp)
    resp = re.sub(r'\s*\n{0,2}<table', '\n\n<table', resp)
    resp = re.sub(r'</table>\s*\n*', '</table>\n\n', resp)
    resp = re.sub(r'<p>\s*</p>', '', resp)

    return resp.strip()