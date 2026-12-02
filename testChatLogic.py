"""Quick tests for the clarify memory and logging. Run: python test_chat_logic.py
(also works with pytest)."""
import json
import os
import tempfile

_tmp = tempfile.mkdtemp()
os.environ["LOG_PATH"] = os.path.join(_tmp, "unsure.jsonl")
os.environ["LOG_MESSAGES"] = "1"

import chat_logic  # noqa: E402  (must come after the env vars)


class FakeNLU:
    responses = {
        "card_arrival": "ARRIVAL ANSWER",
        "card_delivery_estimate": "ESTIMATE ANSWER",
        "lost_or_stolen_card": "LOST ANSWER",
    }

    def predict(self, message):
        m = message.lower()
        base = {"message": message, "intent": "x", "score": None, "top": []}
        if "weather" in m:
            return {**base, "status": "not_banking"}
        if "waiting" in m:
            return {**base, "status": "clarify", "score": 0.4,
                    "top": [("card_arrival", 0.4), ("card_delivery_estimate", 0.35),
                            ("change_pin", 0.1)]}
        if "stolen" in m:
            return {**base, "status": "ok", "intent": "lost_or_stolen_card",
                    "score": 0.93}
        return {**base, "status": "unknown"}


def fresh():
    return FakeNLU(), chat_logic.PendingStore()


def test_clarify_then_number():
    nlu, store = fresh()
    q = chat_logic.respond(nlu, store, "s1", "still waiting for my card")
    assert "1. **card arrival**" in q and "2. **card delivery estimate**" in q
    assert "ARRIVAL ANSWER" in chat_logic.respond(nlu, store, "s1", "1")


def test_clarify_then_second_in_words():
    nlu, store = fresh()
    chat_logic.respond(nlu, store, "s1", "still waiting for my card")
    assert "ESTIMATE ANSWER" in chat_logic.respond(nlu, store, "s1", "the second one")


def test_clarify_then_distinctive_word():
    nlu, store = fresh()
    chat_logic.respond(nlu, store, "s1", "still waiting for my card")
    assert "ESTIMATE ANSWER" in chat_logic.respond(nlu, store, "s1", "delivery")


def test_clarify_then_neither():
    nlu, store = fresh()
    chat_logic.respond(nlu, store, "s1", "still waiting for my card")
    assert "different way" in chat_logic.respond(nlu, store, "s1", "neither")


def test_new_question_after_clarify_is_not_swallowed():
    nlu, store = fresh()
    chat_logic.respond(nlu, store, "s1", "still waiting for my card")
    out = chat_logic.respond(nlu, store, "s1", "my card was stolen last night")
    assert "LOST ANSWER" in out and "Urgent" in out


def test_pending_is_used_once():
    nlu, store = fresh()
    chat_logic.respond(nlu, store, "s1", "still waiting for my card")
    chat_logic.respond(nlu, store, "s1", "1")
    assert "couldn't match" in chat_logic.respond(nlu, store, "s1", "1")


def test_sessions_are_separate():
    nlu, store = fresh()
    chat_logic.respond(nlu, store, "alice", "still waiting for my card")
    assert "couldn't match" in chat_logic.respond(nlu, store, "bob", "1")
    assert "ARRIVAL ANSWER" in chat_logic.respond(nlu, store, "alice", "1")


def test_pending_expires():
    nlu = FakeNLU()
    store = chat_logic.PendingStore(ttl_seconds=-1)
    chat_logic.respond(nlu, store, "s1", "still waiting for my card")
    assert "couldn't match" in chat_logic.respond(nlu, store, "s1", "1")


def test_empty_and_long_messages():
    nlu, store = fresh()
    assert "type a question" in chat_logic.respond(nlu, store, "s1", "   ")
    assert "shorten" in chat_logic.respond(nlu, store, "s1", "x" * 600)


def test_off_topic_message():
    nlu, store = fresh()
    assert "banking assistant" in chat_logic.respond(nlu, store, "s1", "weather?")


def test_log_file_written():
    nlu, store = fresh()
    chat_logic.respond(nlu, store, "s1", "still waiting for my card")
    chat_logic.respond(nlu, store, "s1", "2")
    with open(chat_logic.LOG_PATH, encoding="utf-8") as f:
        kinds = [json.loads(line)["kind"] for line in f]
    assert "clarify" in kinds and "clarify_resolved" in kinds


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"\nAll {len(tests)} tests passed.")
