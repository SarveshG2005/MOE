"""Streamlit interface for the Medical-Finance MoE.
   Router runs live on CPU. Experts run live on a Kaggle T4 backend when
   BACKEND_URL is set in Streamlit secrets; otherwise answers come from cache.
"""

import json
import requests
import torch
import torch.nn.functional as F
import streamlit as st
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from html import escape

# ── Config ────────────────────────────────────────────────────────────────────
LABELS      = {0: "medical", 1: "finance"}
ROUTER_PATH = "router/final"
CACHE_PATH  = "answer_cache.json"

MEDICAL_KEYWORDS = [
    "symptom", "disease", "treatment", "drug", "diagnosis", "patient",
    "clinical", "therapy", "medicine", "hospital", "dose", "infection",
    "surgery", "physician", "health condition", "prescription"
]
FINANCE_KEYWORDS = [
    "stock", "market", "investment", "portfolio", "revenue", "profit",
    "equity", "bond", "dividend", "valuation", "hedge", "derivative",
    "interest rate", "inflation", "fiscal", "monetary", "earnings"
]

# ── Load router ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_router():
    tokenizer = AutoTokenizer.from_pretrained(ROUTER_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(
        ROUTER_PATH, num_labels=2
    )
    model.eval()
    return tokenizer, model

# ── Load cache ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_cache():
    with open(CACHE_PATH, "r") as f:
        return json.load(f)

# ── Routing ───────────────────────────────────────────────────────────────────
def route(query, tokenizer, model):
    inputs = tokenizer(query, return_tensors="pt", truncation=True, max_length=512)
    with torch.inference_mode():
        logits = model(**inputs).logits
    probs    = F.softmax(logits, dim=-1)[0]
    label_id = torch.argmax(probs).item()
    domain   = LABELS[label_id]
    scores   = {LABELS[i]: round(float(probs[i]), 4) for i in range(len(LABELS))}
    return domain, round(float(probs[label_id]), 4), scores

def get_explanation(query, domain, confidence, scores):
    q = query.lower()
    if domain == "medical":
        matched = [k for k in MEDICAL_KEYWORDS if k in q]
        other_score = scores["finance"]
    else:
        matched = [k for k in FINANCE_KEYWORDS if k in q]
        other_score = scores["medical"]

    if matched:
        keyword_line = f"Keyword hints: <b>{', '.join(matched[:3])}</b>."
    else:
        keyword_line = "No explicit domain keywords — decision based on contextual semantics."

    if confidence > 0.98:
        certainty = "The router is highly certain about this classification."
    elif confidence > 0.90:
        certainty = "The router is confident, with a small residual score for the other domain."
    else:
        certainty = f"This query sits near the domain boundary (other domain scored {other_score:.2%})."

    return f"{keyword_line} {certainty}"

# ── Answer: live backend first, cache as fallback ─────────────────────────────
def get_answer(query, domain, cache):
    try:
        backend = st.secrets.get("BACKEND_URL", "")
    except Exception:
        backend = ""
    if backend:
        try:
            r = requests.post(
                backend.rstrip("/") + "/generate",
                json={"query": query, "domain": domain},
                timeout=120,
            )
            data = r.json()
            if data.get("answer"):
                return data["answer"], f"⚡ Live expert answer ({data['latency']}s on Kaggle T4)"
        except Exception:
            pass  # backend offline, fall back to cache
    if query in cache:
        return cache[query]["answer"], "✅ Exact cache match (backend offline)"
    for v in cache.values():
        if v["domain"] == domain:
            return v["answer"], "📂 Backend offline: sample answer, not for this question"
    return "No answer available.", "⚠️ No answer"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Medical-Finance MoE", layout="wide", page_icon="🧠")

st.markdown("""
<style>
    .result-card {
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin: 1rem 0;
        border-left: 5px solid;
        background: #1a1a2e;
    }
    .medical-card  { border-color: #2ecc71; background: #0d1f17; }
    .finance-card  { border-color: #3498db; background: #0d1626; }
    .answer-box {
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        background: #111827;
        border: 1px solid #2d3748;
        font-size: 0.95rem;
        line-height: 1.7;
        margin-top: 0.5rem;
    }
    .badge-medical {
        background: #2ecc71; color: #000;
        padding: 0.3rem 0.9rem; border-radius: 20px;
        font-weight: 700; font-size: 1rem;
    }
    .badge-finance {
        background: #3498db; color: #fff;
        padding: 0.3rem 0.9rem; border-radius: 20px;
        font-weight: 700; font-size: 1rem;
    }
    .history-item {
        padding: 0.5rem 0.75rem;
        border-radius: 8px;
        margin-bottom: 0.4rem;
        font-size: 0.85rem;
        border-left: 3px solid;
    }
    .history-medical { border-color: #2ecc71; background: #0d1f17; }
    .history-finance { border-color: #3498db; background: #0d1626; }
    .explanation-box {
        background: #1c1c2e;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.88rem;
        color: #a0aec0;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Session state for history ─────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🕘 Query History")
    if not st.session_state.history:
        st.caption("No queries yet. Submit one to get started.")
    else:
        for item in reversed(st.session_state.history[-5:]):
            color_class = f"history-{item['domain']}"
            icon = "🩺" if item["domain"] == "medical" else "📈"
            st.markdown(
                f'<div class="history-item {color_class}">'
                f'{icon} <b>{item["domain"].title()}</b> ({item["confidence"]:.0%})<br>'
                f'<span style="color:#cbd5e0">{escape(item["query"][:60])}{"..." if len(item["query"])>60 else ""}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()

    st.markdown("---")
    st.markdown("### ⚡ System")
    st.markdown("""
| Component | VRAM |
|-----------|------|
| Router (86M) | 0.38 GB |
| Medical (2B) | ~2.5 GB |
| Finance (3B) | ~2.0 GB |
| **Total** | **~4.92 GB** |
""")
    st.caption("4-bit quantization · Kaggle T4 · 16GB")

# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown("# 🧠 Medical · Finance Mixture of Experts")
st.caption("Router runs live on CPU · Experts run live on Kaggle T4 when the backend is online")

router_tokenizer, router_model = load_router()
cache = load_cache()

query = st.text_input("Enter your query", placeholder="e.g. What are symptoms of type 2 diabetes?")

if st.button("Submit", type="primary") and query.strip():
    with st.spinner("Routing and generating..."):
        domain, confidence, scores = route(query, router_tokenizer, router_model)
        answer, source_label = get_answer(query, domain, cache)
        explanation = get_explanation(query, domain, confidence, scores)

    # Save to history
    st.session_state.history.append({
        "query": query,
        "domain": domain,
        "confidence": confidence,
    })

    # Result card
    icon = "🩺" if domain == "medical" else "📈"
    card_class = f"{domain}-card"
    badge_class = f"badge-{domain}"

    st.markdown(f"""
    <div class="result-card {card_class}">
        <span class="{badge_class}">{icon} {domain.title()}</span>
        &nbsp;&nbsp;
        <span style="font-size:1.1rem;font-weight:600;">{confidence:.2%} confidence</span>
    </div>
    """, unsafe_allow_html=True)

    # Score bars
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("🩺 **Medical**")
        st.progress(scores["medical"])
        st.caption(f"{scores['medical']:.2%}")
    with col2:
        st.markdown("📈 **Finance**")
        st.progress(scores["finance"])
        st.caption(f"{scores['finance']:.2%}")

    # Explanation
    st.markdown(
        f'<div class="explanation-box">🔍 <b>Why {domain}?</b> {explanation}</div>',
        unsafe_allow_html=True,
    )

    # Answer
    st.markdown("### 💬 Expert Response")
    st.caption(source_label)
    st.markdown(f'<div class="answer-box">{escape(answer)}</div>', unsafe_allow_html=True)