"""Local sidecar used by the n8n workflow (n8n's JS runtime cannot run TextBlob/sklearn).
Endpoints: POST /sentiment {text}, POST /retrieve {query}, POST /escalate {...}, POST /route (full pipeline, for tests/latency).
Run: python scripts/agent_service.py [port]"""
import json, sys, sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from sprints.sentiment import analyze
from sprints.rag import Retriever
from sprints.routing import route
from sprints.db import connect
RET = Retriever()


def log_escalation(d: dict) -> int:
    con = connect(); cur = con.execute("INSERT INTO support_escalations(learner_id,message,sentiment,reason,priority) VALUES (?,?,?,?,?)",
        (str(d.get("learner_id")), d.get("message", ""), d.get("polarity"), d.get("reason", "unspecified"), d.get("priority", "normal")))
    con.commit(); i = cur.lastrowid; con.close(); return i


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            p = self.path
            if p == "/sentiment": out = analyze(d["text"])
            elif p == "/retrieve": out = RET.answer(d["query"]); out["hits"] = out["hits"][:1]
            elif p == "/escalate": out = {"ticket_id": log_escalation(d)}
            elif p == "/route":
                out = route(d, RET)
                if out.get("action") == "human_escalation":
                    out["ticket_id"] = log_escalation({"learner_id": d["learner_id"], "message": d["message"], "polarity": out["sentiment"]["polarity"], "reason": out["reason"], "priority": out["priority"]})
            else: self.send_error(404); return
            code = 200
        except Exception as e:
            out, code = {"error": str(e)}, 400
        b = json.dumps(out).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8000), H).serve_forever()
