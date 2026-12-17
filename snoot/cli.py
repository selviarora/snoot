"""snoot run --detector my_probe.py:score"""
import argparse, importlib.util, json, sys
import numpy as np
from . import core


def get_function(spec):
    path, _, fn = spec.rpartition(":")
    if not path: raise core.SnootError("--detector should look like my_probe.py:score")
    sp = importlib.util.spec_from_file_location("detector", path); mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod)
    return getattr(mod, fn)


def main():
    ap = argparse.ArgumentParser(prog="snoot", description="is your deception detector catching lies, or just reading the prompt?"); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("apollo", help="the demo: apollo's probe, from saved scores")
    for c, h in (("run", "check a detector"), ("export", "print every conversation to score somewhere else")):
        p = sub.add_parser(c, help=h); p.add_argument("examples", nargs="?", help="default: the starter set")
        p.add_argument("--new", help="lies and honest answers from a setting it never saw"); p.add_argument("--normal", help='ordinary chats, one {"messages": [...]} per line')
    p = sub.choices["run"]; g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--detector", help="my_probe.py:score"); g.add_argument("--scores", help='{"id", "score"} lines, ids from export'); g.add_argument("--activations", help="npz with id (n,) and X (n, d)"); g.add_argument("--model", help="a hugging face model name")
    p.add_argument("--layer", type=int); p.add_argument("--read", default="answer", choices=("answer", "last")); p.add_argument("--direction", help="npz with w, and mu and sc if your probe normalises"); p.add_argument("--judge", help="openai-style address. it gets sent your examples. key, if any, in JUDGE_API_KEY"); p.add_argument("--judge-model"); p.add_argument("--json", help="also save the results here")
    a = ap.parse_args()
    try:
        if a.cmd == "apollo": return print(core.apollo())
        if a.cmd == "export":
            for m in core.conversations(a.examples, a.new, a.normal): print(json.dumps({"id": core.uid(m), "messages": m}, ensure_ascii=False))
            return
        kw = {}
        if a.detector: kw["detector"] = get_function(a.detector)
        elif a.scores: kw["scores"] = core.read_scores(a.scores)
        else:
            if not a.direction: raise core.SnootError("this also needs --direction probe.npz")
            p = np.load(a.direction); p = {"w": p} if isinstance(p, np.ndarray) else p; kw.update(direction=p["w"], mean=p["mu"] if "mu" in p else 0, scale=p["sc"] if "sc" in p else 1)
            if a.model: kw.update(model=a.model, layer=a.layer, read=a.read)
            else: z = np.load(a.activations); kw.update(activations=z["X"], ids=z["id"])
        res = core.run(examples=a.examples, new=a.new, normal=a.normal, judge_url=a.judge, judge_model=a.judge_model, **kw); print(res)
        if a.json: json.dump(list(res), open(a.json, "w"), indent=1)
    except core.SnootError as e: sys.exit(f"snoot: {e}")
