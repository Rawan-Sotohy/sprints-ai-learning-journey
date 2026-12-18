"""Deterministic request validation + routing (mirrored node-for-node in the n8n workflow)."""
from __future__ import annotations
from .sentiment import analyze
from .rag import Retriever


def validate(payload) -> tuple[bool, str | None]:
    if not isinstance(payload, dict): return False, "body must be a JSON object"
    lid, msg = payload.get("learner_id"), payload.get("message")
    if lid is None or (isinstance(lid, bool)) or not isinstance(lid, (int, str)) or str(lid).strip() == "": return False, "learner_id is required (int or string)"
    if not isinstance(msg, str) or not msg.strip(): return False, "message is required (non-empty string)"
    if len(msg) > 2000: return False, "message too long (max 2000 chars)"
    return True, None


def route(payload, retriever: Retriever, sentiment_fn=analyze) -> dict:
    ok, err = validate(payload)
    if not ok: return {"status": 400, "action": "validation_error", "error": err}
    msg = " ".join(payload["message"].split())
    s = sentiment_fn(msg)
    base = {"status": 200, "learner_id": payload["learner_id"], "sentiment": s}
    if s["label"] == "negative":
        return {**base, "action": "human_escalation", "reason": "negative_sentiment", "priority": "high",
                "reply": "I'm sorry you're having a hard time. I've passed this to a human learner-success team member who will contact you."}
    r = retriever.answer(msg)
    if r["grounded"]:
        return {**base, "action": "automated_response", "reply": r["answer"], "sources": [h["source"] for h in r["hits"][:1]], "retrieval_score": round(r["hits"][0]["score"], 3)}
    return {**base, "action": "human_escalation", "reason": "no_relevant_knowledge", "priority": "normal",
            "reply": "I couldn't find this in the curriculum documents I have, so I've forwarded it to a human. Could you add more detail (module, week)?"}
