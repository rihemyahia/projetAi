import os
import re

import joblib
import numpy as np
import torch
import gradio as gr
from sentence_transformers import SentenceTransformer

import chatLogic as chat_logic
# ============================================================
# Configuration (must match the training script)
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

torch.set_num_threads(min(8, os.cpu_count() or 4))


def clean(text):
    t = str(text)
    t = t.replace("’", "'").replace("‘", "'")
    t = t.replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", t).strip()


# ============================================================
# Inference class (same logic as training)
# ============================================================
class BankingNLU:
    def __init__(self, bundle):
        self.s1_model = bundle["stage1_model"]
        self.s1_thr = bundle["stage1_threshold"]
        self.s1_idx = bundle["stage1_banking_idx"]
        self.bank_re = re.compile(bundle["bank_terms"], re.IGNORECASE)
        self.non_bank_re = re.compile(bundle["non_bank_terms"], re.IGNORECASE)
        self.rescue_re = re.compile(bundle.get("rescue_terms", RESCUE_TERMS),
                                    re.IGNORECASE)
        self.s2_model = bundle["stage2_model"]
        self.labels = bundle["labels"]
        self.score_min = bundle["stage2_score_min"]
        self.gap_min = bundle["stage2_gap_min"]
        self.clarify_floor = bundle.get("stage2_clarify_floor", 0.15)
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
                list(texts), convert_to_numpy=True,
                normalize_embeddings=True, show_progress_bar=False,
                device=DEVICE,
            ).astype(np.float32)

    def predict(self, message, top_k=3, score_min=None, gap_min=None,
                clarify_floor=None):
        sm = self.score_min if score_min is None else score_min
        gm = self.gap_min if gap_min is None else gap_min
        cf = self.clarify_floor if clarify_floor is None else clarify_floor

        msg = clean(message)
        e = self._embed([msg])
        p = float(self.s1_model.predict_proba(e)[0][self.s1_idx])

        out = {"message": msg, "status": "not_banking", "intent": NOT_BANKING,
               "p_banking": round(p, 3), "score": None, "gap": None, "top": [],
               "rescued": False}

        if p < self.s1_thr:
            if self.rescue_re.search(msg) and not self.non_bank_re.search(msg):
                p = self.s1_thr
                out["rescued"] = True
            else:
                return out

        probs = self.s2_model.predict_proba(e)[0]
        order = np.argsort(probs)[::-1]
        best, second = int(order[0]), int(order[1])
        best_p = float(probs[best])
        gap = best_p - float(probs[second])
        out["score"], out["gap"] = round(best_p, 3), round(gap, 3)
        out["top"] = [(self.labels[int(i)], round(float(probs[int(i)]), 3))
                      for i in order if int(i) != self.unknown_id][:top_k]

        if best == self.unknown_id or best_p < cf:
            out["status"], out["intent"] = "unknown", UNKNOWN_LABEL
        elif best_p < sm or gap < gm:
            out["status"], out["intent"] = "clarify", UNKNOWN_LABEL
        else:
            out["status"], out["intent"] = "ok", self.labels[best]
        return out


# ============================================================
# App
# ============================================================
DESCRIPTION = """
Ask about **cards, PINs, transfers, top ups, exchange rates, account details** and more.

\U0001F6A7 *Demo project: answers are examples, not real bank instructions.*
\U0001F512 *Please don't type card numbers, passwords or other personal data.*
"""

EXAMPLES = [
    "I lost my card at the station",
    "How do I change my PIN?",
    "My transfer is still pending",
    "My top up failed",
    "Which currencies can I hold?",
    "Can I apply for a mortgage?",
    "What's the weather today?",
]

nlu = BankingNLU.load(BUNDLE_PATH)
pending_store = chat_logic.PendingStore()


def respond(message, history, request: gr.Request = None):
    # The session id lets the bot remember its own "A or B?" question.
    session_id = getattr(request, "session_hash", None) or "default"
    return chat_logic.respond(nlu, pending_store, session_id, message)


demo = gr.ChatInterface(
    fn=respond,
    title="\U0001F3E6 Banking Assistant",
    description=DESCRIPTION,
    examples=EXAMPLES,
    cache_examples=False,
)

if __name__ == "__main__":
    # Render (and most hosts) tell the app which port to use via $PORT.
    # In Gradio 6 the theme is passed to launch(), not to the constructor.
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        theme=gr.themes.Soft(),
    )
