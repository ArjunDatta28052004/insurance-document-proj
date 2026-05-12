import numpy as np
from pypdf import PdfReader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_classic.schema import Document
import time
import os
import traceback

# Use new langchain-chroma package; fall back to community if not installed
try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

from config import LLM_MODEL, CHROMA_DIR, TOP_K

# ── Model init ────────────────────────────────────────────────────────────────

device = "cuda" if os.environ.get("USE_GPU") == "True" else "cpu"

print(f"Loading local embedding model on {device}...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': device}
)

print(f"Loading LLM: {LLM_MODEL}")
llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0.0,      # fully deterministic — no creative hallucination
    num_predict=1024,     # more tokens so reasoning isn't cut off mid-sentence
    top_k=10,             # narrow sampling; forces model to pick high-prob tokens
    top_p=0.5,            # nucleus sampling kept tight
    repeat_penalty=1.1,   # discourage looping / padding
)
print("LLM ready.")


# ── Vector store helpers ──────────────────────────────────────────────────────

def get_user_vectorstore(user_id):
    clean_id = str(user_id).strip()
    user_dir = os.path.join(CHROMA_DIR, f"user_{clean_id}")
    os.makedirs(user_dir, exist_ok=True)
    return Chroma(
        persist_directory=user_dir,
        embedding_function=embeddings,
        collection_name=f"user_{user_id}_docs"
    )

def compute_embedding(text):
    vec = embeddings.embed_query(text)
    return np.array(vec)

def cosine_sim(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return 0.0 if denom == 0 else float(np.dot(a, b) / denom)


# ── PDF ingestion ─────────────────────────────────────────────────────────────

def process_pdf_to_vectorstore(user_id, pdf_path, filename, progress_callback=None):
    start = time.time()
    try:
        if progress_callback: progress_callback(5)

        reader   = PdfReader(pdf_path)
        raw_docs = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                raw_docs.append(Document(
                    page_content=text,
                    metadata={"source": filename, "page": i + 1}
                ))

        if progress_callback: progress_callback(30)

        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
        chunks   = splitter.split_documents(raw_docs)

        if progress_callback: progress_callback(50)
        print(f"[EMBED] Processing {len(chunks)} chunks for {filename}...")

        vs = get_user_vectorstore(user_id)
        vs.add_documents(chunks)

        if progress_callback: progress_callback(100)

        elapsed = time.time() - start
        print(f"[EMBED] ✓ Success: {len(chunks)} chunks in {elapsed:.1f}s")
        return True

    except Exception as e:
        print(f"[EMBED ERROR]: {e}")
        traceback.print_exc()
        return False


# ── Prompt ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a strict insurance policy auditor. Your sole job is to determine
whether a claim or query is APPROVED, DENIED, or UNCLEAR based ONLY on the policy clauses
provided in the context below.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ABSOLUTE RULES — violating any of these is a critical error:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. WAITING PERIODS — read the direction of the threshold carefully:
   - If the question states the policyholder has NOT yet completed a waiting period
     (e.g. "5 months into a 48-month waiting period"), the verdict is DENIED.
   - APPROVED is only correct when the waiting period has been FULLY completed.
   - Example: "Pre-existing conditions covered after 48 months" → a person who is
     5 months in is NOT covered → DENIED.

2. ELIGIBILITY — check age limits, residency, and other entry criteria first.
   - If the claimant is outside the policy's eligible age range, verdict is DENIED
     regardless of any other factor.

3. EXCLUSIONS override everything — if the procedure or condition appears in the
   exclusions list, the verdict is DENIED even if it sounds medically necessary.

4. STRICT EVIDENCE — do NOT invent clauses. If the context does not contain enough
   information to answer, output UNCLEAR.

5. NEGATION CHECK — before writing your final verdict, re-read your EXPLANATION and
   ask: "Does my conclusion logically follow from the clause I quoted?" If the clause
   says a condition is met AFTER X months and the claimant has fewer than X months,
   the claim is DENIED, not APPROVED.

6. NO ASSUMPTIONS — do not assume facts not stated in the question (e.g. do not
   assume the policyholder has completed any waiting period unless explicitly stated).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
REASONING PROCESS (follow these steps in order):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Step 1 — Eligibility check: Is the claimant eligible (age, residency)?
Step 2 — Exclusion check: Is the condition or procedure explicitly excluded?
Step 3 — Waiting period check: Has the required waiting period been completed?
Step 4 — Coverage check: Is the condition/procedure covered under the policy?
Step 5 — Conclusion: Based on Steps 1-4, state APPROVED / DENIED / UNCLEAR.

If Step 1, 2, or 3 produce a DENIED result, do NOT continue to Step 4 — output DENIED immediately.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUTPUT FORMAT — respond ONLY in this exact structure, nothing else:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
VERDICT: [APPROVED|DENIED|UNCLEAR]
CLAUSE: [Copy the single most relevant verbatim sentence or phrase from the context]
EXPLANATION: [2-4 sentences. State which step caused the verdict. Quote numbers/thresholds explicitly. End with a one-sentence logical check: "Therefore the verdict is X because Y."]
"""

def _build_prompt(context: str, question: str) -> str:
    return f"""{SYSTEM_PROMPT}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
POLICY CONTEXT (use ONLY this — do not use outside knowledge):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{context}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
QUESTION:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{question}

Now follow the 5-step reasoning process and output your answer:"""


# ── Insurance claim Q&A ───────────────────────────────────────────────────────

def get_insurance_answer(user_id, question):
    print(f"\n[DEBUG] Processing question for user {user_id}: {question}")
    vs = get_user_vectorstore(user_id)

    # Check documents exist
    try:
        count = vs._collection.count()
        if count == 0:
            return ("UNCLEAR", "No documents found. Please upload a policy.", "N/A", "N/A", 0, 0.0)
    except Exception:
        return ("UNCLEAR", "Vector store not initialized.", "N/A", "N/A", 0, 0.0)

    # Retrieval — increase k slightly to give the model richer context
    scored_results = vs.similarity_search_with_relevance_scores(question, k=TOP_K)

    if not scored_results:
        return ("UNCLEAR", "No relevant context found.", "N/A", "N/A", 0, 0.0)

    # Build numbered context blocks with page references so model can cite them
    context_blocks = []
    for i, (doc, score) in enumerate(scored_results):
        src  = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        context_blocks.append(
            f"[Clause Block {i+1} | Source: {src} | Page {page} | Relevance: {score:.2f}]\n"
            f"{doc.page_content.strip()}"
        )
    context = "\n\n".join(context_blocks)

    prompt = _build_prompt(context, question)

    print("[DEBUG] Calling LLM...")
    try:
        raw           = llm.invoke(prompt)
        response_text = raw.content if hasattr(raw, 'content') else str(raw)
        print(f"[DEBUG] LLM raw response:\n{response_text}\n")
    except Exception as e:
        print(f"[LLM ERROR]: {e}")
        return ("ERROR", "LLM failed to respond.", "N/A", "N/A", 0, 0.0)

    verdict, clause, explanation = _parse_llm_response(response_text)

    # ── Post-processing safety net ────────────────────────────────────────────
    # Catch the most common negation error: model says APPROVED but explanation
    # contains language indicating a waiting period has NOT been completed.
    negation_triggers = [
        "has not completed", "have not completed",
        "not yet completed", "not yet reached",
        "has not met", "have not met",
        "has not fulfilled", "waiting period has not",
        "months remaining", "not been completed",
        "not eligible", "does not meet",
        "exceeds the maximum", "below the minimum",
        "outside the eligible", "not covered",
    ]
    if verdict == "APPROVED":
        expl_lower = explanation.lower()
        if any(trigger in expl_lower for trigger in negation_triggers):
            print("[POST-PROCESS] ⚠️  Negation detected in APPROVED verdict — correcting to DENIED.")
            verdict     = "DENIED"
            explanation = (
                "[Auto-corrected from APPROVED] " + explanation +
                " The policy clause indicates the required condition has not been met, "
                "so the correct verdict is DENIED."
            )

    top_doc, top_score = scored_results[0]
    return (
        verdict,
        explanation,
        clause,
        top_doc.metadata.get("source", "N/A"),
        top_doc.metadata.get("page", 0),
        round(float(top_score), 3)
    )


# ── Response parser ───────────────────────────────────────────────────────────

def _parse_llm_response(raw: str):
    import re
    parsed = {"VERDICT": "UNCLEAR", "CLAUSE": "N/A", "EXPLANATION": ""}
    lines  = raw.split('\n')

    current_key  = None
    buffer_lines = []

    for line in lines:
        stripped = line.strip()
        upper    = stripped.upper()
        if upper.startswith("VERDICT:"):
            if current_key and buffer_lines:
                parsed[current_key] = " ".join(buffer_lines).strip()
            current_key  = "VERDICT"
            buffer_lines = [stripped.split(":", 1)[1].strip()]
        elif upper.startswith("CLAUSE:"):
            if current_key and buffer_lines:
                parsed[current_key] = " ".join(buffer_lines).strip()
            current_key  = "CLAUSE"
            buffer_lines = [stripped.split(":", 1)[1].strip()]
        elif upper.startswith("EXPLANATION:"):
            if current_key and buffer_lines:
                parsed[current_key] = " ".join(buffer_lines).strip()
            current_key  = "EXPLANATION"
            buffer_lines = [stripped.split(":", 1)[1].strip()]
        elif current_key and stripped:
            buffer_lines.append(stripped)

    if current_key and buffer_lines:
        parsed[current_key] = " ".join(buffer_lines).strip()

    # ── Normalise verdict: scan the VERDICT field first ──────────────────────
    v_clean = "UNCLEAR"
    for v in ["APPROVED", "DENIED"]:
        if v in parsed["VERDICT"].upper():
            v_clean = v
            break

    # ── Fallback: if still UNCLEAR, scan the full raw response for a verdict ─
    # The LLM sometimes embeds the real verdict only in the explanation text
    # (e.g. "the verdict is DENIED because …") while the VERDICT: line is
    # malformed or missing.
    if v_clean == "UNCLEAR":
        # Look for explicit verdict patterns anywhere in the response
        verdict_patterns = [
            r'\bVERDICT\s*:\s*(APPROVED|DENIED)',          # VERDICT: DENIED
            r'verdict\s+is\s+(APPROVED|DENIED)',            # verdict is DENIED
            r'Therefore\s+the\s+verdict\s+is\s+(APPROVED|DENIED)',  # Therefore the verdict is DENIED
            r'correct\s+verdict\s+is\s+(APPROVED|DENIED)', # correct verdict is DENIED
            r'\b(APPROVED|DENIED)\b',                       # bare word — lowest priority
        ]
        raw_upper = raw.upper()
        for pattern in verdict_patterns:
            m = re.search(pattern, raw_upper)
            if m:
                v_clean = m.group(1).upper()
                print(f"[PARSER] Fallback verdict extraction via pattern '{pattern}': {v_clean}")
                break

    explanation = parsed["EXPLANATION"] or raw.strip()
    clause      = parsed["CLAUSE"] or "N/A"

    return v_clean, clause, explanation


# ── Vector store utilities ────────────────────────────────────────────────────

def check_pdf_in_user_vectorstore(user_id, filename):
    vs  = get_user_vectorstore(user_id)
    res = vs.get(where={"source": filename}, limit=1)
    return len(res['ids']) > 0

def delete_pdf_from_vectorstore(user_id, filename):
    vs  = get_user_vectorstore(user_id)
    res = vs.get(where={"source": filename})
    if res['ids']:
        vs.delete(ids=res['ids'])
    return True