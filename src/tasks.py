"""Task definitions: fixed samples, fixed few-shot prompts, scoring.

Everything that decides WHICH items are tested and HOW they are prompted lives
here and is frozen by SEED. Prompts were not changed after any score was seen.
"""
import random, re, string, unicodedata
from datasets import load_dataset

SEED = 20261211

# ---------------------------------------------------------------- helpers
def _rng():
    return random.Random(SEED)

def _sample(items, n, holdout=0):
    """Deterministic shuffle; first `holdout` items are few-shot, next n are test."""
    idx = list(range(len(items)))
    _rng().shuffle(idx)
    shots = [items[i] for i in idx[:holdout]]
    test = [items[i] for i in idx[holdout:holdout + n]]
    return shots, test

LETTERS = "ABCDE"

# ---------------------------------------------------------------- Belebele (reading, MC)
def belebele_mc(n, k=5):
    ds = load_dataset("facebook/belebele", "tur_Latn")["test"]
    items = [dict(d) for d in ds]
    shots, test = _sample(items, n, holdout=k)
    def fmt(d, with_answer):
        s = f"Metin: {d['flores_passage'].strip()}\nSoru: {d['question'].strip()}\n"
        for i in range(4):
            s += f"{LETTERS[i]}) {d[f'mc_answer{i+1}'].strip()}\n"
        s += "Cevap:"
        if with_answer:
            s += f" {LETTERS[int(d['correct_answer_num'])-1]}\n\n"
        return s
    prefix = "Aşağıda Türkçe okuduğunu anlama soruları ve doğru cevapları verilmiştir.\n\n" + "".join(fmt(d, True) for d in shots)
    return {
        "name": "belebele_tr", "kind": "mc", "prefix": prefix, "n_choices": 4, "random_baseline": 0.25,
        "items": [{"id": f"{d['link']}#{d['question_number']}", "prompt": fmt(d, False), "gold": LETTERS[int(d['correct_answer_num'])-1]} for d in test],
    }

# ---------------------------------------------------------------- TurkishMMLU (knowledge, MC, 5-shot from dev)
MMLU_SUBJECTS = ["History", "Geography", "Religion_and_Ethics", "Turkish_Language_and_Literature"]

def turkishmmlu_mc(n_per_subject):
    out = []
    for subj in MMLU_SUBJECTS:
        ds = load_dataset("AYueksel/TurkishMMLU", subj)
        shots = [dict(d) for d in ds["dev"]]
        _, test = _sample([dict(d) for d in ds["test"]], n_per_subject, holdout=0)
        def fmt(d, with_answer):
            s = f"Soru: {d['question'].strip()}\n"
            for i, c in enumerate(d["choices"]):
                s += f"{LETTERS[i]}) {str(c).strip()}\n"
            s += "Cevap:"
            if with_answer:
                s += f" {d['answer'].strip()}\n\n"
            return s
        title = subj.replace("_", " ")
        prefix = f"Aşağıda {title} alanında çoktan seçmeli sorular ve doğru cevapları verilmiştir.\n\n" + "".join(fmt(d, True) for d in shots)
        out.append({
            "name": f"turkishmmlu_{subj.lower()}", "kind": "mc", "prefix": prefix, "n_choices": 5, "random_baseline": 0.2,
            "items": [{"id": f"{subj}#{i}", "prompt": fmt(d, False), "gold": d["answer"].strip()} for i, d in enumerate(test)],
        })
    return out

# ---------------------------------------------------------------- TurBLiMP (grammar, pairwise log-prob)
TURBLIMP_PHENOMENA = ['anaphor_agreement', 'argument_structure_transitive', 'argument_structure_ditransitive', 'binding',
    'determiners', 'ellipsis', 'irregular_forms', 'island_effects', 'nominalization', 'npi_licensing', 'passives',
    'quantifiers', 'relative_clauses', 'scrambling', 'subject_agreement', 'suspended_affixation']

def turblimp_pairs(n_per_phenomenon):
    items = []
    for ph in TURBLIMP_PHENOMENA:
        ds = load_dataset("juletxara/turblimp", ph)["train"]
        _, test = _sample([dict(d) for d in ds], n_per_phenomenon, holdout=0)
        for d in test:
            items.append({"id": f"{ph}#{d['item_id']}", "phenomenon": ph, "good": d["sentence_good"].strip(), "bad": d["sentence_bad"].strip()})
    return {"name": "turblimp", "kind": "pair", "random_baseline": 0.5, "items": items}

# ---------------------------------------------------------------- GSM8K-TR (math, generation)
def gsm8k_tr(n, k=5):
    ds = load_dataset("malhajar/gsm8k-tr", "main")
    shots, _ = _sample([dict(d) for d in ds["train"]], 0, holdout=k)
    _, test = _sample([dict(d) for d in ds["test"]], n, holdout=0)
    def fmt(d, with_answer):
        s = f"Soru: {d['question'].strip()}\nÇözüm:"
        if with_answer:
            ans = re.sub(r"<<.*?>>", "", d["answer"]).strip()
            s += f" {ans}\n\n"
        return s
    prefix = "Aşağıdaki matematik problemlerini adım adım çözün ve sonucu '#### sayı' biçiminde verin.\n\n" + "".join(fmt(d, True) for d in shots)
    return {
        "name": "gsm8k_tr", "kind": "gen", "prefix": prefix, "max_tokens": 320, "stop": ["\nSoru:", "\n\n\n"], "metric": "exact",
        "items": [{"id": f"gsm8k#{i}", "prompt": fmt(d, False), "gold": gsm_gold(d["answer"])} for i, d in enumerate(test)],
    }

def gsm_gold(answer):
    return answer.split("####")[-1].strip()

NUM_RE = re.compile(r"-?\d[\d.,]*")
def gsm_extract(text):
    """The number after '####', else the last number in the text (as written)."""
    m = re.search(r"####\s*(-?[\d.,]+)", text)
    s = m.group(1) if m else (NUM_RE.findall(text) or [""])[-1]
    return s.strip().rstrip(".,")

def gsm_num(s):
    """Parse a number as written in Turkish or English text: thousands separators dropped, decimal comma allowed."""
    s = s.strip().replace("$", "").replace("%", "")
    s = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", s)
    s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None

def gsm_match(pred_text, gold):
    g, p = gsm_num(gold), gsm_num(gsm_extract(pred_text))
    return int(g is not None and p is not None and abs(g - p) < 1e-6)

# ---------------------------------------------------------------- XQuAD-TR (extractive QA, generation)
def xquad_tr(n, k=5):
    ds = load_dataset("google/xquad", "xquad.tr")["validation"]
    shots, test = _sample([dict(d) for d in ds], n, holdout=k)
    def fmt(d, with_answer):
        s = f"Metin: {d['context'].strip().lstrip(chr(0xfeff))}\nSoru: {d['question'].strip()}\nCevap:"
        if with_answer:
            s += f" {d['answers']['text'][0].strip()}\n\n"
        return s
    prefix = "Aşağıdaki metinlere dayanarak soruları metinden alınan kısa ifadelerle cevaplayın.\n\n" + "".join(fmt(d, True) for d in shots)
    return {
        "name": "xquad_tr", "kind": "gen", "prefix": prefix, "max_tokens": 48, "stop": ["\n"], "metric": "squad",
        "items": [{"id": d["id"], "prompt": fmt(d, False), "gold": [a.strip() for a in d["answers"]["text"]]} for d in test],
    }

def _norm_tr(s):
    s = s.replace("I", "ı").replace("İ", "i").lower()
    s = unicodedata.normalize("NFKC", s)
    s = "".join(ch for ch in s if ch not in set(string.punctuation + "“”‘’"))
    s = re.sub(r"\b(bir|ve|ile)\b", " ", s)
    return " ".join(s.split())

def squad_f1(pred, golds):
    best_f1, best_em = 0.0, 0.0
    p = _norm_tr(pred).split()
    for g in golds:
        gt = _norm_tr(g).split()
        best_em = max(best_em, float(p == gt))
        common = {}
        for t in p:
            if t in gt and common.get(t, 0) < gt.count(t):
                common[t] = common.get(t, 0) + 1
        ns = sum(common.values())
        if ns == 0 or not p or not gt:
            f1 = 0.0
        else:
            pr, rc = ns / len(p), ns / len(gt)
            f1 = 2 * pr * rc / (pr + rc)
        best_f1 = max(best_f1, f1)
    return best_f1, best_em

# ---------------------------------------------------------------- Translation EN->TR (Belebele passages, chrF++)
def translation_en_tr(n, k=3):
    tr = load_dataset("facebook/belebele", "tur_Latn")["test"]
    en = load_dataset("facebook/belebele", "eng_Latn")["test"]
    en_by = {(d["link"], d["question_number"]): d["flores_passage"] for d in en}
    seen, items = set(), []
    for d in tr:
        key = d["link"]
        if key in seen:
            continue
        seen.add(key)
        items.append({"id": key, "en": en_by[(d["link"], d["question_number"])].strip(), "tr": d["flores_passage"].strip()})
    shots, test = _sample(items, n, holdout=k)
    def fmt(d, with_answer):
        s = f"İngilizce: {d['en']}\nTürkçe:"
        if with_answer:
            s += f" {d['tr']}\n\n"
        return s
    prefix = "Aşağıdaki İngilizce paragrafları Türkçeye çevirin.\n\n" + "".join(fmt(d, True) for d in shots)
    return {
        "name": "translation_en_tr", "kind": "gen", "prefix": prefix, "max_tokens": 400, "stop": ["\nİngilizce:", "\n\n"], "metric": "chrf",
        "items": [{"id": d["id"], "prompt": fmt(d, False), "gold": d["tr"]} for d in test],
    }

# ---------------------------------------------------------------- registry
SIZES = {"belebele_tr": 200, "turkishmmlu": 100, "turblimp": 40, "gsm8k_tr": 100, "xquad_tr": 150, "translation_en_tr": 50}

def build(name, scale=1.0):
    s = lambda k: max(1, int(SIZES[k] * scale))
    if name == "belebele_tr": return [belebele_mc(s("belebele_tr"))]
    if name == "turkishmmlu": return turkishmmlu_mc(s("turkishmmlu"))
    if name == "turblimp": return [turblimp_pairs(s("turblimp"))]
    if name == "gsm8k_tr": return [gsm8k_tr(s("gsm8k_tr"))]
    if name == "xquad_tr": return [xquad_tr(s("xquad_tr"))]
    if name == "translation_en_tr": return [translation_en_tr(s("translation_en_tr"))]
    raise ValueError(name)

ALL = ["belebele_tr", "turkishmmlu", "turblimp", "gsm8k_tr", "xquad_tr", "translation_en_tr"]
