
import os
import uuid

import streamlit as st
import joblib
import numpy as np
import torch
import re

from sentence_transformers import SentenceTransformer
import chatLogic as chat_logic


# ============================================================
# Configuration
# ============================================================

UNKNOWN_LABEL = "unknown_intent"
NOT_BANKING = "not_banking_relevant"
BUNDLE_PATH = "banking_chatbot_v9.pkl"

RESCUE_TERMS = (
    r"\b(banks?|bankers?|banking|branch(es)? (hours|open|near)|atms?|iban|swift|"
    r"sort code|routing number|mortgages?|overdrafts?|cheques?|chequebook|"
    r"checkbook|certified checks?|cashier'?s checks?|bank statements?|"
    r"financial advis[eo]rs?|teller|safe(ty)? deposit)\b"
)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

if torch.cuda.is_available():
    DEVICE = "cuda"
elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

torch.set_num_threads(min(4, os.cpu_count() or 2))


def clean(text):
    t = str(text)
    t = t.replace("’", "'").replace("‘", "'")
    t = t.replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", t).strip()


# ============================================================
# Banking NLU (same model and prediction logic)
# ============================================================

class BankingNLU:

    def __init__(self, bundle):
        self.s1_model = bundle["stage1_model"]
        self.s1_thr = bundle["stage1_threshold"]
        self.s1_idx = bundle["stage1_banking_idx"]

        self.bank_re = re.compile(
            bundle["bank_terms"], re.IGNORECASE
        )
        self.non_bank_re = re.compile(
            bundle["non_bank_terms"], re.IGNORECASE
        )
        self.rescue_re = re.compile(
            bundle.get("rescue_terms", RESCUE_TERMS),
            re.IGNORECASE
        )

        self.s2_model = bundle["stage2_model"]
        self.labels = bundle["labels"]
        self.score_min = bundle["stage2_score_min"]
        self.gap_min = bundle["stage2_gap_min"]
        self.clarify_floor = bundle.get(
            "stage2_clarify_floor", 0.15
        )

        self.responses = bundle.get("responses", {})
        self.unknown_id = len(self.labels) - 1

        self.embedder = SentenceTransformer(
            bundle["embed_model_name"],
            device=DEVICE,
            revision=bundle.get("embed_model_revision", "main"),
        )
        self.embedder.eval()

    @classmethod
    def load(cls, path=BUNDLE_PATH):
        return cls(joblib.load(path))

    def _embed(self, texts):
        with torch.no_grad():
            return self.embedder.encode(
                list(texts),
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
                device=DEVICE,
            ).astype(np.float32)

    def predict(
        self,
        message,
        top_k=3,
        score_min=None,
        gap_min=None,
        clarify_floor=None,
    ):
        sm = self.score_min if score_min is None else score_min
        gm = self.gap_min if gap_min is None else gap_min
        cf = self.clarify_floor if clarify_floor is None else clarify_floor

        msg = clean(message)
        e = self._embed([msg])

        p = float(
            self.s1_model.predict_proba(e)[0][self.s1_idx]
        )

        out = {
            "message": msg,
            "status": "not_banking",
            "intent": NOT_BANKING,
            "p_banking": round(p, 3),
            "score": None,
            "gap": None,
            "top": [],
            "rescued": False,
        }

        if p < self.s1_thr:
            if (
                self.rescue_re.search(msg)
                and not self.non_bank_re.search(msg)
            ):
                p = self.s1_thr
                out["rescued"] = True
            else:
                return out

        probs = self.s2_model.predict_proba(e)[0]
        order = np.argsort(probs)[::-1]

        best = int(order[0])
        second = int(order[1])

        best_p = float(probs[best])
        gap = best_p - float(probs[second])

        out["score"] = round(best_p, 3)
        out["gap"] = round(gap, 3)

        out["top"] = [
            (self.labels[int(i)], round(float(probs[int(i)]), 3))
            for i in order
            if int(i) != self.unknown_id
        ][:top_k]

        if best == self.unknown_id or best_p < cf:
            out["status"] = "unknown"
            out["intent"] = UNKNOWN_LABEL

        elif best_p < sm or gap < gm:
            out["status"] = "clarify"
            out["intent"] = UNKNOWN_LABEL

        else:
            out["status"] = "ok"
            out["intent"] = self.labels[best]

        return out


# ============================================================
# Load the model only once
# ============================================================

@st.cache_resource
def load_nlu():
    return BankingNLU.load(BUNDLE_PATH)


@st.cache_resource
def load_pending_store():
    return chat_logic.PendingStore()


# ============================================================
# Streamlit interface
# ============================================================

st.set_page_config(
    page_title="Banking Assistant",
    page_icon="🏦",
    layout="centered",
)

st.title("🏦 Banking Assistant")

st.markdown("""
Ask about **cards, PINs, transfers, top ups, exchange rates,
account details** and more.

🚧 *Demo project: answers are examples, not real bank instructions.*

🔒 *Please don't type card numbers, passwords or other personal data.*
""")

EXAMPLES = [
    "I lost my card at the station",
    "How do I change my PIN?",
    "My transfer is still pending",
    "My top up failed",
    "Which currencies can I hold?",
    "Can I apply for a mortgage?",
    "What's the weather today?",
]


# ============================================================
# Session state
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())


# ============================================================
# Load model and clarification memory
# ============================================================

try:
    nlu = load_nlu()
    pending_store = load_pending_store()

except Exception as e:
    st.error("The chatbot could not load.")
    st.exception(e)
    st.stop()


# ============================================================
# Example questions
# ============================================================

with st.expander("Try an example question"):
    for i, example in enumerate(EXAMPLES):
        if st.button(example, key=f"example_{i}"):
            st.session_state.pending_prompt = example
            st.rerun()


# ============================================================
# Display previous messages
# ============================================================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ============================================================
# Receive user message
# ============================================================

prompt = None

if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")
else:
    prompt = st.chat_input("Ask your banking question...")


if prompt:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate bot response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = chat_logic.respond(
                    nlu,
                    pending_store,
                    st.session_state.session_id,
                    prompt,
                )
            except Exception:
                response = (
                    "Sorry, something went wrong. "
                    "Please try again."
                )

        st.markdown(response)

    # Save response in conversation history
    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
    })
