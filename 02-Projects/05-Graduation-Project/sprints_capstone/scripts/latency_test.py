"""Measure latency of the agent's processing chain against the local sidecar (NOT including n8n's own overhead)."""
import json, subprocess, sys, time, statistics as st, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PORT = 8765
def post(path, d):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(d).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r).read())
if __name__ == "__main__":
    proc = subprocess.Popen([sys.executable, str(ROOT / "scripts/agent_service.py"), str(PORT)])
    for _ in range(100):
        try: post("/sentiment", {"text": "warm up"}); break
        except Exception: time.sleep(0.2)
    N = 200; res = {}
    cases = {"automated_response": {"learner_id": 102, "message": "I need help understanding the NLP module"},
             "human_escalation": {"learner_id": 103, "message": "This is the worst experience, I want to quit"}}
    for name, p in cases.items():
        ts = []
        for _ in range(N):
            t = time.perf_counter()
            s = post("/sentiment", {"text": p["message"]})                     # same call sequence the n8n workflow makes
            if s["label"] == "negative": post("/escalate", {"learner_id": p["learner_id"], "message": p["message"], "polarity": s["polarity"], "reason": "negative_sentiment", "priority": "high"})
            else: post("/retrieve", {"query": p["message"]})
            ts.append((time.perf_counter() - t) * 1000)
        ts.sort(); res[name] = dict(n=N, mean_ms=st.mean(ts), median_ms=st.median(ts), p95_ms=ts[int(.95 * N) - 1], p99_ms=ts[int(.99 * N) - 1], max_ms=ts[-1], under_3500ms=ts[-1] < 3500)
    proc.terminate()
    (ROOT / "outputs/latency.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
