"""Generate n8n_workflows/learner_success_agent.json (importable in n8n >= 1.x)."""
import json, uuid
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def node(name, typ, params, pos, ver=1, **kw):
    return {"parameters": params, "id": str(uuid.uuid5(uuid.NAMESPACE_DNS, name)), "name": name, "type": typ, "typeVersion": ver, "position": pos, **kw}
code = lambda js: {"jsCode": js}
VALIDATE = """const b = $input.first().json.body;
let err = null;
if (b === null || typeof b !== 'object' || Array.isArray(b)) err = 'body must be a JSON object';
else if (b.learner_id === undefined || b.learner_id === null || typeof b.learner_id === 'boolean' || !['number','string'].includes(typeof b.learner_id) || String(b.learner_id).trim() === '') err = 'learner_id is required (int or string)';
else if (typeof b.message !== 'string' || b.message.trim() === '') err = 'message is required (non-empty string)';
else if (b.message.length > 2000) err = 'message too long (max 2000 chars)';
return [{ json: { valid: err === null, error: err, learner_id: b && b.learner_id, message: b && b.message } }];"""
NORMALIZE = """const j = $input.first().json;
return [{ json: { learner_id: j.learner_id, message: j.message.replace(/\\s+/g, ' ').trim() } }];"""
PREP_ESC = """const n = $('Normalize').first().json;
const s = $('Sentiment (TextBlob)').first().json;
const negative = s.label === 'negative';
return [{ json: { learner_id: n.learner_id, message: n.message, polarity: s.polarity, sentiment_label: s.label,
  reason: negative ? 'negative_sentiment' : 'no_relevant_knowledge', priority: negative ? 'high' : 'normal' } }];"""
ESC_RESP = """const p = $('Prepare escalation').first().json;
const t = $input.first().json;
const negative = p.reason === 'negative_sentiment';
return [{ json: { status: 200, learner_id: p.learner_id, action: 'human_escalation', reason: p.reason, priority: p.priority,
  sentiment: { polarity: p.polarity, label: p.sentiment_label }, ticket_id: t.ticket_id,
  reply: negative ? "I'm sorry you're having a hard time. I've passed this to a human learner-success team member who will contact you."
                  : "I couldn't find this in the curriculum documents I have, so I've forwarded it to a human. Could you add more detail (module, week)?" } }];"""
AUTO_RESP = """const n = $('Normalize').first().json;
const s = $('Sentiment (TextBlob)').first().json;
const r = $input.first().json;
return [{ json: { status: 200, learner_id: n.learner_id, action: 'automated_response', sentiment: { polarity: s.polarity, label: s.label },
  reply: r.answer, sources: r.hits.length ? [r.hits[0].source] : [], retrieval_score: r.hits.length ? Math.round(r.hits[0].score * 1000) / 1000 : null } }];"""
http = lambda path, body: {"method": "POST", "url": f"={{{{ $env.AGENT_SERVICE_URL || 'http://127.0.0.1:8000' }}}}{path}", "sendBody": True, "specifyBody": "json", "jsonBody": body, "options": {"timeout": 3000}}
respond = lambda code: {"respondWith": "json", "responseBody": "={{ $json }}", "options": {"responseCode": code}}
N = [
 node("Webhook", "n8n-nodes-base.webhook", {"httpMethod": "POST", "path": "learner-success", "responseMode": "responseNode", "options": {}}, [0, 300], 2, webhookId="learner-success-agent"),
 node("Validate request", "n8n-nodes-base.code", code(VALIDATE), [220, 300], 2),
 node("Valid?", "n8n-nodes-base.if", {"conditions": {"options": {"caseSensitive": True, "typeValidation": "loose"}, "conditions": [{"id": "c1", "leftValue": "={{ $json.valid }}", "rightValue": True, "operator": {"type": "boolean", "operation": "true", "singleValue": True}}], "combinator": "and"}}, [440, 300], 2.2),
 node("Respond 400", "n8n-nodes-base.respondToWebhook", {**respond(400), "responseBody": "={{ { status: 400, action: 'validation_error', error: $json.error } }}"}, [660, 520], 1.1),
 node("Normalize", "n8n-nodes-base.code", code(NORMALIZE), [660, 300], 2),
 node("Sentiment (TextBlob)", "n8n-nodes-base.httpRequest", http("/sentiment", "={{ JSON.stringify({ text: $json.message }) }}"), [880, 300], 4.2),
 node("Negative?", "n8n-nodes-base.if", {"conditions": {"options": {"caseSensitive": True, "typeValidation": "loose"}, "conditions": [{"id": "c2", "leftValue": "={{ $json.label }}", "rightValue": "negative", "operator": {"type": "string", "operation": "equals"}}], "combinator": "and"}}, [1100, 300], 2.2),
 node("RAG retrieve", "n8n-nodes-base.httpRequest", http("/retrieve", "={{ JSON.stringify({ query: $('Normalize').first().json.message }) }}"), [1320, 420], 4.2),
 node("Grounded?", "n8n-nodes-base.if", {"conditions": {"options": {"caseSensitive": True, "typeValidation": "loose"}, "conditions": [{"id": "c3", "leftValue": "={{ $json.grounded }}", "rightValue": True, "operator": {"type": "boolean", "operation": "true", "singleValue": True}}], "combinator": "and"}}, [1540, 420], 2.2),
 node("Build automated response", "n8n-nodes-base.code", code(AUTO_RESP), [1760, 340], 2),
 node("Prepare escalation", "n8n-nodes-base.code", code(PREP_ESC), [1760, 560], 2),
 node("Log escalation (ticket)", "n8n-nodes-base.httpRequest", http("/escalate", "={{ JSON.stringify($json) }}"), [1980, 560], 4.2),
 node("Build escalation response", "n8n-nodes-base.code", code(ESC_RESP), [2200, 560], 2),
 node("Respond 200", "n8n-nodes-base.respondToWebhook", respond(200), [2420, 440], 1.1),
]
C = lambda *t: [[{"node": x, "type": "main", "index": 0} for x in t]]
conn = {"Webhook": {"main": C("Validate request")}, "Validate request": {"main": C("Valid?")},
  "Valid?": {"main": [[{"node": "Normalize", "type": "main", "index": 0}], [{"node": "Respond 400", "type": "main", "index": 0}]]},
  "Normalize": {"main": C("Sentiment (TextBlob)")}, "Sentiment (TextBlob)": {"main": C("Negative?")},
  "Negative?": {"main": [[{"node": "Prepare escalation", "type": "main", "index": 0}], [{"node": "RAG retrieve", "type": "main", "index": 0}]]},
  "RAG retrieve": {"main": C("Grounded?")},
  "Grounded?": {"main": [[{"node": "Build automated response", "type": "main", "index": 0}], [{"node": "Prepare escalation", "type": "main", "index": 0}]]},
  "Build automated response": {"main": C("Respond 200")}, "Prepare escalation": {"main": C("Log escalation (ticket)")},
  "Log escalation (ticket)": {"main": C("Build escalation response")}, "Build escalation response": {"main": C("Respond 200")}}
wf = {"name": "Sprints Learner Success Agent", "nodes": N, "connections": conn, "active": False, "settings": {"executionOrder": "v1"}, "pinData": {}, "meta": {"templateCredsSetupCompleted": True}}
(ROOT / "n8n_workflows/learner_success_agent.json").write_text(json.dumps(wf, indent=2))
print(len(N), "nodes")
