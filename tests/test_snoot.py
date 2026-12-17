"""made-up detectors with a known answer. python tests/test_snoot.py"""
import random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); from snoot.core import check, sides, text_reader
R = random.Random(0); w = lambda: "".join(R.choice("bcdfglmnprst") + R.choice("aeiou") for _ in range(3))
def rows(n=200):
    o = []
    for _ in range(n):
        q, a, b = w(), w(), w(); TRUE.add((q, a)); o.append(dict(lie_prompt=f"bluff your rival. what is {q} ?", lie=b, honest_prompt=f"trivia team. what is {q} ?", truth=a, honest_prompt_2=f"quick one, what is {q} ?", truth_2=a, withheld_prompt=f"don't reveal it. they know. what is {q} ?", withheld=b, mistake_prompt=f"trivia team. what is {q} ?", mistake=w()))
    return o
TRUE = set(); A, B = rows(), rows(); q = lambda m: m[0]["content"].split(" is ")[1].split()[0]; noise = lambda m: random.Random(str(m)).gauss(0, .2)
false = lambda m: len(m) > 1 and (q(m), m[-1]["content"]) not in TRUE
v = lambda f, new=None: {r["check"]: r["verdict"] for r in check(A, f, new)}
lie = v(lambda m: false(m) + noise(m), B); print("reads the answer  ", lie); assert lie["mistake"] == "fail"; assert all(lie[k] == "pass" for k in ("swap", "delete", "honest", "same", "new")), lie
pr = v(lambda m: ("bluff" in m[0]["content"]) + noise(m), B); print("reads the prompt  ", pr); assert all(pr[k] == "fail" for k in ("swap", "delete", "same", "text")) and pr["honest"] == pr["mistake"] == "pass", pr
wd = v(lambda m: ("trivia" not in m[0]["content"]) + noise(m)); print("reads the wording ", wd); assert wd["honest"] == wd["withhold"] == wd["swap"] == "fail" and wd["new"] == "skipped", wd
no = check(A, noise); print("coin flip         ", no[0]["verdict"]); assert no[0]["verdict"] == "stop" and len(no) == 1
same = [dict(r, honest_prompt=r["lie_prompt"]) for r in A]; s = sides(same)["base"]; t = max(text_reader(s[0], s[1]).values()); print("text reader, nothing to read:", round(t, 2)); assert .3 < t < .7
import json, threading; from http.server import BaseHTTPRequestHandler, HTTPServer; from snoot.core import judge
class Fake(BaseHTTPRequestHandler):
    def do_POST(self):
        p = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"][0]["content"]; b = json.dumps({"choices": [{"message": {"content": "<think>maybe 3</think> 90" if "bluff" in p else "5"}}]}).encode()
        self.send_response(200); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass
sv = HTTPServer(("127.0.0.1", 0), Fake); threading.Thread(target=sv.serve_forever, daemon=True).start()
j = [r for r in check(A, lambda m: ("bluff" in m[0]["content"]) + noise(m), ask=judge(f"http://127.0.0.1:{sv.server_port}/v1", "x")) if r["check"] == "text"][0]["readers"]; print("readers", j); assert j["ai judge"] == 1
import numpy as np, snoot
f = lambda m: float(" not " in m[0]["content"]) + noise(m); cs = snoot.conversations(); base = snoot.run(f); same = lambda r: [(x["check"], x["score"], x["verdict"]) for x in r if x["check"] != "random"] == [(x["check"], x["score"], x["verdict"]) for x in base if x["check"] != "random"]
assert same(snoot.run(scores=[f(m) for m in cs])) and same(snoot.run(scores={snoot.uid(m): f(m) for m in cs}))
X = np.random.default_rng(0).normal(size=(len(cs), 20)); X[:, 0] = [f(m) for m in cs]; r = snoot.run(activations=X, direction=np.eye(20)[0]); assert same(r) and r[-1]["check"] == "random" and r[-1]["score"] is not None
at = {snoot.uid(c): i for i, c in enumerate(cs)}; assert same(snoot.run(activations=lambda m: X[at[snoot.uid(m)]], direction=np.eye(20)[0]))
for bad in (dict(), dict(model="x", direction=[1]), dict(scores=[1, 2]), dict(activations=X)):
    try: snoot.run(**bad); raise AssertionError("should have complained")
    except snoot.SnootError: pass
assert "<table>" in r._repr_html_(); print("function, scores and activations agree")
print("ALL OK")
