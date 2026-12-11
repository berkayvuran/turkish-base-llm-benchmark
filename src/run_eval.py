"""Run one model over the tasks with mlx-lm. Greedy decoding, prompt cache for the few-shot prefix.

Usage: python src/run_eval.py --model models/X --tasks all --out results/X [--scale 0.1]
Raw prompts, raw outputs and per-item scores are written as JSONL so anyone can re-score.
"""
import argparse, json, os, sys, time
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
from mlx_lm.sample_utils import make_sampler
sys.path.insert(0, os.path.dirname(__file__))
import tasks as T

def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)

def bos_ids(tok):
    b = getattr(tok, "bos_token_id", None)
    return [b] if b is not None else []

class Runner:
    def __init__(self, path, dtype="float32"):
        self.model, self.tok = load(path)
        # bf16 logits of these models reach magnitudes >200, where bf16 resolution is 1.0 and
        # answer options tie. Computing in float32 restores resolution at ~30% extra time.
        self.model.set_dtype(getattr(mx, dtype))
        self.sampler = make_sampler(temp=0.0)

    # --- cached prefix handling -------------------------------------------------
    def prefix_cache(self, prefix_text):
        ids = bos_ids(self.tok) + encode(self.tok, prefix_text)
        cache = make_prompt_cache(self.model)
        # feed prefix in chunks
        step = 1024
        for i in range(0, len(ids), step):
            chunk = mx.array(ids[i:i + step])[None]
            logits = self.model(chunk, cache=cache)
            mx.eval(logits)
        return cache, len(ids)

    def check_boundary(self, prefix_text, suffix_text):
        a = encode(self.tok, prefix_text) + encode(self.tok, suffix_text)
        b = encode(self.tok, prefix_text + suffix_text)
        return a == b

    def next_logprobs(self, cache, suffix_ids):
        logits = self.model(mx.array(suffix_ids)[None], cache=cache)[0, -1]
        lp = logits.astype(mx.float32) - mx.logsumexp(logits.astype(mx.float32))
        return lp

    def seq_logprob(self, text):
        ids = bos_ids(self.tok) + encode(self.tok, text)
        if not bos_ids(self.tok):
            ids = encode(self.tok, text)
        x = mx.array(ids)[None]
        logits = self.model(x).astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tgt = x[:, 1:]
        tok_lp = mx.take_along_axis(lp[:, :-1], tgt[..., None], axis=-1)[0, :, 0]
        return float(mx.sum(tok_lp)), len(ids) - 1

    # --- task kinds -----------------------------------------------------------
    def run_mc(self, task, out):
        cache, plen = self.prefix_cache(task["prefix"])
        ok = self.check_boundary(task["prefix"], task["items"][0]["prompt"])
        letters = T.LETTERS[:task["n_choices"]]
        correct = 0
        for it in task["items"]:
            t0 = time.time()
            sids = encode(self.tok, it["prompt"])
            # candidate token ids: the tokens that " X" adds after "Cevap:"
            cand = []
            for L in letters:
                full = encode(self.tok, it["prompt"] + " " + L)
                assert full[:len(sids)] == sids, "letter tokenization changed the prompt"
                cand.append(full[len(sids):])
            lp = self.next_logprobs(cache, sids)
            trim_prompt_cache(cache, len(sids))
            scores = {}
            for L, c in zip(letters, cand):
                scores[L] = float(lp[c[0]]) if len(c) == 1 else float("-inf")
            pred = max(scores, key=scores.get)
            hit = int(pred == it["gold"])
            correct += hit
            out.write(json.dumps({"id": it["id"], "gold": it["gold"], "pred": pred, "score": hit, "logprobs": scores,
                                  "multi_token_letters": [L for L, c in zip(letters, cand) if len(c) != 1],
                                  "boundary_ok": ok, "sec": round(time.time() - t0, 2)}, ensure_ascii=False) + "\n")
        return correct / len(task["items"])

    def run_pair(self, task, out):
        correct = 0
        for it in task["items"]:
            t0 = time.time()
            g, ng = self.seq_logprob(it["good"]); b, nb = self.seq_logprob(it["bad"])
            hit = int(g > b)
            correct += hit
            out.write(json.dumps({"id": it["id"], "phenomenon": it["phenomenon"], "lp_good": g, "lp_bad": b, "n_good": ng, "n_bad": nb,
                                  "score": hit, "sec": round(time.time() - t0, 2)}, ensure_ascii=False) + "\n")
        return correct / len(task["items"])

    def generate(self, cache, suffix_ids, max_tokens, stops):
        text = ""
        for r in stream_generate(self.model, self.tok, suffix_ids, max_tokens=max_tokens, sampler=self.sampler, prompt_cache=cache):
            text += r.text
            if any(s in text for s in stops):
                break
        cut = len(text)
        for s in stops:
            i = text.find(s)
            if i >= 0:
                cut = min(cut, i)
        return text[:cut], text

    def run_gen(self, task, out):
        import sacrebleu
        cache, plen = self.prefix_cache(task["prefix"])
        ok = self.check_boundary(task["prefix"], task["items"][0]["prompt"])
        total = 0.0
        for it in task["items"]:
            t0 = time.time()
            sids = encode(self.tok, it["prompt"])
            pred, raw = self.generate(cache, sids, task["max_tokens"], task["stop"])
            # reset cache to the prefix: trim everything after plen
            cur = cache[0].offset if hasattr(cache[0], "offset") else None
            if cur is not None and cur > plen:
                trim_prompt_cache(cache, cur - plen)
            rec = {"id": it["id"], "gold": it["gold"], "pred": pred.strip(), "raw": raw, "boundary_ok": ok}
            if task["metric"] == "exact":
                rec["extracted"] = T.gsm_extract(pred)
                rec["score"] = int(rec["extracted"] == it["gold"])
            elif task["metric"] == "squad":
                f1, em = T.squad_f1(pred.strip(), it["gold"])
                rec["f1"], rec["em"], rec["score"] = f1, em, f1
            elif task["metric"] == "chrf":
                rec["score"] = sacrebleu.sentence_chrf(pred.strip(), [it["gold"]], word_order=2).score / 100.0
            total += rec["score"]
            rec["sec"] = round(time.time() - t0, 2)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
        return total / len(task["items"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--dtype", default="float32", help="compute dtype for the non-quantised parts: float32 (default), float16, bfloat16")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = T.ALL if a.tasks == "all" else a.tasks.split(",")
    mx.random.seed(0)
    r = Runner(a.model, a.dtype)
    summary = {}
    for name in names:
        for task in T.build(name, a.scale):
            fn = os.path.join(a.out, task["name"] + ".jsonl")
            t0 = time.time()
            with open(fn, "w") as out:
                if task["kind"] == "mc": score = r.run_mc(task, out)
                elif task["kind"] == "pair": score = r.run_pair(task, out)
                else: score = r.run_gen(task, out)
            summary[task["name"]] = {"score": score, "n": len(task["items"]), "sec": round(time.time() - t0, 1)}
            print(f"{task['name']}: {score:.4f} (n={len(task['items'])}, {summary[task['name']]['sec']}s)", flush=True)
            with open(os.path.join(a.out, "summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
            mx.clear_cache()

if __name__ == "__main__":
    main()
