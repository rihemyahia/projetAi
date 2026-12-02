
"""Chat logic for the banking assistant.

Kept free of gradio/torch imports so it is fast to import and easy to test.
It adds two things on top of the classifier:
  * clarify memory: when the bot asks "A or B?", the next reply is understood
  * logging of messages the bot was unsure about, so they can be reviewed later
"""
import json
import os
import re
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone

MAX_CHARS = 500

# Intents where the user may be losing money right now: show an urgent banner.
URGENT_INTENTS = {
    "lost_or_stolen_card", "card_swallowed", "compromised_card",
    "card_payment_not_recognised", "direct_debit_payment_not_recognised",
}
URGENT_NOTE = (
    "\n\n> ⚠️ **Urgent?** If money may be taken from your account right now, "
    "freeze your card first and call your bank's emergency line."
)
HANDOFF_NOTE = "\n\n_Still stuck? Contact your bank's support team for a human agent._"

# ------------------------------------------------------------
# Logging of unsure messages (JSON lines, one event per line)
# Set LOG_MESSAGES=0 to turn it off, LOG_PATH to change the file.
# ------------------------------------------------------------
LOG_ENABLED = os.environ.get("LOG_MESSAGES", "1") != "0"
LOG_PATH = os.environ.get("LOG_PATH", "logs/unsure_messages.jsonl")
_log_lock = threading.Lock()


def pretty(intent):
    return intent.replace("_", " ")


def log_event(kind, message, result=None, extra=None):
    """Append one event to the log. Never raises: logging must not break chat."""
    if not LOG_ENABLED:
        return
    try:
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "kind": kind,
            "message": message[:MAX_CHARS],
        }
        if result:
            rec["score"] = result.get("score")
            rec["top"] = result.get("top")
        if extra:
            rec.update(extra)
        folder = os.path.dirname(LOG_PATH)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with _log_lock, open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


# ------------------------------------------------------------
# Clarify memory
# ------------------------------------------------------------
class PendingStore:
    """Remembers the two options offered to each chat session."""

    def __init__(self, max_items=1000, ttl_seconds=900):
        self._items = OrderedDict()
        self._lock = threading.Lock()
        self.max_items = max_items
        self.ttl = ttl_seconds

    def set(self, session_id, options):
        with self._lock:
            self._items[session_id] = (time.time(), list(options))
            self._items.move_to_end(session_id)
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)

    def pop(self, session_id):
        """Return the pending options (and forget them), or None."""
        with self._lock:
            item = self._items.pop(session_id, None)
        if item is None:
            return None
        ts, options = item
        if time.time() - ts > self.ttl:
            return None
        return options


FIRST = {"1", "1st", "one", "first", "first one", "the first", "the first one",
         "option 1", "number 1", "a", "the former"}
SECOND = {"2", "2nd", "two", "second", "second one", "the second",
          "the second one", "option 2", "number 2", "b", "the latter",
          "last", "the last one"}
NEITHER_RE = re.compile(r"^(neither|none|no|nope|nothing|something else|other|another)\b")
STOP = {"my", "the", "a", "an", "of", "to", "for", "and", "or", "is", "on", "in", "not"}


def _norm(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def _words(text):
    return {w for w in _norm(text).split() if w not in STOP}


def resolve_choice(message, options):
    """Understand a reply to "A or B?".

    Returns 0 or 1 (the chosen option), "none" (user rejected both), or None
    (not a reply to the question: treat it as a brand new message).
    """
    m = _norm(message)
    if not m or len(options) < 2:
        return None
    if m in FIRST:
        return 0
    if m in SECOND:
        return 1
    words = m.split()
    if len(words) > 6:                       # long message: a fresh question
        return None
    if NEITHER_RE.match(m) and len(words) <= 3:
        return "none"

    names = [_norm(pretty(o)) for o in options[:2]]
    hits = [i for i, n in enumerate(names) if n and n in m]
    if len(hits) == 1:
        return hits[0]
    if not hits:                             # match on the words that differ
        w = _words(message)
        d0 = _words(names[0]) - _words(names[1])
        d1 = _words(names[1]) - _words(names[0])
        in0, in1 = bool(w & d0), bool(w & d1)
        if in0 != in1:
            return 0 if in0 else 1
    return None


# ------------------------------------------------------------
# Building replies
# ------------------------------------------------------------
def answer_for(nlu, intent, score=None):
    answer = nlu.responses.get(
        intent,
        f"I understood this as **{pretty(intent)}**. "
        "A support agent can help you with this in the app under Help > Chat.")
    if intent in URGENT_INTENTS:
        answer += URGENT_NOTE
    footer = f"Topic: {pretty(intent)}"
    if score is not None:
        footer += f" · confidence {score:.0%}"
    return f"{answer}\n\n<sub>{footer}</sub>"


def respond(nlu, store, session_id, message):
    if not message or not message.strip():
        return "Please type a question first \U0001F642"
    if len(message) > MAX_CHARS:
        return "That message is a bit long. Could you shorten it to one or two sentences?"

    # 1. Is this a reply to a question we just asked?
    pending = store.pop(session_id)
    if pending:
        choice = resolve_choice(message, pending)
        if choice == "none":
            log_event("clarify_rejected", message, extra={"options": pending[:2]})
            return ("No problem. Could you describe your question in a different way? "
                    "A few more words usually helps.")
        if choice in (0, 1):
            intent = pending[choice]
            log_event("clarify_resolved", message,
                      extra={"options": pending[:2], "chosen": intent})
            return answer_for(nlu, intent)
        # Not an answer: fall through and treat it as a new message.

    # 2. Normal classification
    r = nlu.predict(message)

    if r["status"] == "not_banking":
        log_event("not_banking", message, r)
        return ("I'm a banking assistant, so I can only help with banking questions "
                "(cards, transfers, PIN, top ups...). Try one of the examples below!")

    if r["status"] == "unknown":
        log_event("unknown", message, r)
        return ("I couldn't match that to a service I support yet. "
                "Could you rephrase it, or contact your bank directly?" + HANDOFF_NOTE)

    if r["status"] == "clarify":
        log_event("clarify", message, r)
        if len(r["top"]) >= 2:
            options = [name for name, _ in r["top"][:2]]
            store.set(session_id, options)
            a, b = (pretty(o) for o in options)
            return ("I want to make sure I help with the right thing. "
                    "Is your question about:\n\n"
                    f"1. **{a}**\n2. **{b}**\n\n"
                    "Reply **1** or **2**, or tell me in your own words.")
        return "Could you rephrase that? I'm not sure which banking service you mean."

    return answer_for(nlu, r["intent"], r["score"])
