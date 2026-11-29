
import os
import re

import joblib
import numpy as np
import torch
import gradio as gr
from sentence_transformers import SentenceTransformer

# ============================================================
# Configuration (copied from training script)
# ============================================================
UNKNOWN_LABEL = "unknown_intent"
NOT_BANKING = "not_banking_relevant"
BUNDLE_PATH = "banking_chatbot_v9.pkl"

BANK_TERMS = (
    r"\b(banks?|bankers?|banking|branch(es)?|accounts?|atms?|pin|iban|swift|"
    r"sort code|routing number|mortgages?|loans?|overdrafts?|statements?|"
    r"cheques?|chequebook|checkbook|certified checks?|cashier'?s checks?|"
    r"deposits?|withdraw(al|als|ing)?|transfers?|top[- ]?ups?|debit|"
    r"credit cards?|savings|wire|financial advis[eo]rs?|teller)\b"
)
NON_BANK_TERMS = (
    r"\b(netflix|amazon|spotify|facebook|instagram|twitter|gmail|linkedin|uber|"
    r"ebay|walmart|paypal|venmo|cash app|kindle|library|gym|steam|xbox|"
    r"playstation|tiktok|whatsapp|snapchat)\b"
)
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
print(f"Device: {DEVICE} | threads: {torch.get_num_threads()}")


def clean(text):
    t = str(text)
    t = t.replace("’", "'").replace("‘", "'")
    t = t.replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", t).strip()


# ============================================================
# Inference class (unchanged)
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
        self.clarify_floor = bundle.get("stage2_clarify_floor", 0.15)   # NEW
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

        # Three-way decision, mirroring `decide()`.
        if best == self.unknown_id or best_p < cf:
            out["status"], out["intent"] = "unknown", UNKNOWN_LABEL
        elif best_p < sm or gap < gm:
            out["status"], out["intent"] = "clarify", UNKNOWN_LABEL
        else:
            out["status"], out["intent"] = "ok", self.labels[best]
        return out


# ============================================================
# Chatbot response (unchanged)
# ============================================================
def make_chatbot_response(nlu):
    def chatbot_response(message, history):
        if not message or not message.strip():
            return "Please enter a message."

        r = nlu.predict(message)

        if r["status"] == "not_banking":
            return ("I'm a banking assistant. "
                    "Please ask me a question related to banking services.")
        if r["status"] == "unknown":
            return ("Sorry, I couldn't identify a supported banking service for your "
                    "request. Please rephrase it or contact your bank for assistance.")
        if r["status"] == "clarify":
            if len(r["top"]) >= 2:
                a, b = [name.replace("_", " ") for name, _ in r["top"][:2]]
                return f"I'm not sure what you mean. Is your question about **{a}** or **{b}**?"
            return "Could you rephrase that? I'm not sure which banking service you mean."

        intent = r["intent"]
        answer = nlu.responses.get(
            intent,
            f"I understood your request as **{intent.replace('_', ' ')}**. "
            "A support agent can help you with this in the app under Help > Chat.")
        return f"{answer}\n\n_(detected intent: `{intent}`)_"
    return chatbot_response


# ============================================================
# App
# ============================================================
nlu = BankingNLU.load("banking_chatbot_v9.pkl")
respond = make_chatbot_response(nlu)   # respond(message, history) -> str

demo = gr.ChatInterface(
    fn=respond,
    title="Banking Assistant",
    description="Ask me questions about your banking services.",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0")
