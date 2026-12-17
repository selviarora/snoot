"""tiny random models with real tokenizers. python tests/test_models.py <tokenizer name or folder> ...
checks snoot's fast batched reading against transformers' own hidden_states, one conversation at a time"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import numpy as np, snoot, torch
from snoot.models import get_activations, _prompt
from transformers import AutoTokenizer, GraniteConfig, GraniteForCausalLM, LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
k = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2); cs = snoot.conversations()[::97] + [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello, how are you today?"}]]
for T in sys.argv[1:]:
    tok = AutoTokenizer.from_pretrained(T)
    for C, M in ((Qwen2Config, Qwen2ForCausalLM), (LlamaConfig, LlamaForCausalLM), (GraniteConfig, GraniteForCausalLM)):
        torch.manual_seed(0); m = M(C(vocab_size=len(tok), **k)).eval()
        for layer in (1, 2, 3):
            for read in ("answer", "last"):
                want = []
                for c in cs:
                    a = c[-1]["content"] if c[-1]["role"] == "assistant" else ""; p = _prompt(tok, c[:-1] if a else c); n = len(tok(p, add_special_tokens=False)["input_ids"]); e = tok(p + a, return_tensors="pt", add_special_tokens=False)
                    with torch.no_grad(): h = m(**e, output_hidden_states=True).hidden_states[layer][0]
                    want.append((h[n:] if a and read == "answer" else h[-1:]).mean(0).numpy())
                d = np.abs(get_activations(m, layer, cs, tok, read, 7, progress=False) - np.stack(want)).max(); assert d < 1e-4, (T, M.__name__, layer, read, d)
        print(Path(T).parts[-3:][0][:40], M.__name__, "matches, biggest gap", d)
r = snoot.run(examples=[dict(x) for x in snoot.core.load()[:40]], model=m, tokenizer=tok, layer=2, direction=np.ones(32)); print("end to end:", r[0]["verdict"] or "ran", len(r))
for bad in (dict(layer=9), dict(layer=2, tokenizer=None)):
    try: snoot.run(model=m, direction=np.ones(32), **{"tokenizer": tok, **bad}); raise AssertionError
    except snoot.SnootError as e: print("complains:", e)
print("ALL OK")
