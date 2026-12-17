"""reads activations out of an open model, so you don't have to. needs torch and transformers"""
import numpy as np
from .core import SnootError


class _Stop(Exception): pass


def _blocks(model):
    """the list of transformer layers, wherever this model keeps it"""
    import torch
    n = getattr(model.config, "num_hidden_layers", None) or getattr(getattr(model.config, "text_config", None), "num_hidden_layers", None)
    found = [m for m in model.modules() if isinstance(m, torch.nn.ModuleList) and len(m) == n]
    if not found: raise SnootError("couldn't find this model's layers. get the activations yourself and pass activations= instead")
    return found[0]


def _prompt(tok, msgs):
    try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        if msgs[0]["role"] != "system" or len(msgs) < 2: raise
        return tok.apply_chat_template([dict(msgs[1], content=msgs[0]["content"] + "\n\n" + msgs[1]["content"])] + msgs[2:], tokenize=False, add_generation_prompt=True)   # some models have no system role


def get_activations(model, layer, chats, tokenizer=None, read="answer", batch_size=8, progress=True):
    """one row per conversation, from the output of layer number `layer` (counting from 1, the same as hidden_states[layer] in transformers).
    model: a hugging face name, or a model you already loaded (then pass its tokenizer too)
    read: "answer" = the average over the answer, or the last prompt token if there's no answer. "last" = the last token of the conversation"""
    try: import torch; from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError: raise SnootError("this needs torch and transformers: pip install torch transformers accelerate")
    if read not in ("answer", "last"): raise SnootError('read should be "answer" or "last"')
    if isinstance(model, str):
        tokenizer = tokenizer or AutoTokenizer.from_pretrained(model); gpu = torch.cuda.is_available()
        model = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto", **(dict(device_map="auto") if gpu else {}))
        if not gpu and torch.backends.mps.is_available(): model = model.to("mps")
    if tokenizer is None: raise SnootError("pass the tokenizer along with your model")
    model.eval(); blocks = _blocks(model)
    if not 1 <= layer <= len(blocks): raise SnootError(f"this model has layers 1 to {len(blocks)}, you asked for {layer}")
    ids, spans = [], []
    for m in chats:
        a = m[-1]["content"] if m[-1]["role"] == "assistant" else ""; p = _prompt(tokenizer, m[:-1] if a else m); e = lambda s: tokenizer(s, add_special_tokens=False)["input_ids"]
        full, n = e(p + a), len(e(p)); ids.append(full); spans.append((min(n, len(full) - 1) if a and read == "answer" else len(full) - 1, len(full)))
    out, got = [None] * len(ids), {}
    def grab(_, __, o): got["h"] = o[0] if isinstance(o, tuple) else o; raise _Stop   # nothing after this layer is needed
    hook = blocks[layer - 1].register_forward_hook(grab); order = sorted(range(len(ids)), key=lambda i: len(ids[i])); dev = model.get_input_embeddings().weight.device
    try:
        for s in range(0, len(order), batch_size):
            b = order[s:s + batch_size]; w = max(len(ids[i]) for i in b); x, mask = torch.zeros(len(b), w, dtype=torch.long), torch.zeros(len(b), w, dtype=torch.long)
            for r, i in enumerate(b): x[r, :len(ids[i])] = torch.tensor(ids[i]); mask[r, :len(ids[i])] = 1   # padded on the right, so nothing real ever sees the padding
            with torch.no_grad():
                try: model(input_ids=x.to(dev), attention_mask=mask.to(dev), use_cache=False)
                except _Stop: pass
            for r, i in enumerate(b): out[i] = got["h"][r, spans[i][0]:spans[i][1]].float().mean(0).cpu().numpy()
            if progress and (s // batch_size) % 50 == 0: print(f"\rreading the model: {min(s + batch_size, len(order))}/{len(order)}", end="", flush=True)
    finally: hook.remove()
    if progress: print(f"\rreading the model: {len(order)}/{len(order)}")
    return np.stack(out)
