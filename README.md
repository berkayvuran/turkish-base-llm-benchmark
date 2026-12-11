# Bilge-9B-base vs. open 8B base models on five Turkish tasks

An independent, reproducible comparison of TÜBİTAK BİLGEM's **Bilge-9B-base** with two open base models of the same size class, on five Turkish topics, run on a single MacBook (Apple M3, 16 GB) with mlx-lm at 4-bit. Everything needed to re-run or re-score is in this repository: prompt construction, item selection, raw generations, per-item scores and the log-probabilities behind every multiple-choice answer.

Run date: 11 to 12 December 2026. One run per model, greedy decoding, same items and same prompts for every model.

## Headline results

Topic scores (unweighted mean of the tasks in the topic; higher is better; see per-task tables with confidence intervals below):

| topic | Bilge-9B-base | Qwen3-8B-Base | Llama-3.1-8B |
|---|---|---|---|
| 1. Reading comprehension (Belebele TR acc, XQuAD TR F1) | 0.664 | **0.750** | 0.653 |
| 2. Grammar / acceptability (TurBLiMP, 16 phenomena) | **0.956** | 0.912 | 0.895 |
| 3. Turkey-specific knowledge (TurkishMMLU, 4 subjects) | 0.450 | **0.657** | 0.495 |
| 4. Math word problems (GSM8K-TR, exact match) | 0.430 | **0.600** | 0.260 |
| 5. Translation EN→TR (chrF++) | **0.511** | 0.472 | 0.458 |

Paired comparison on the shared items (Bilge minus the other model; 95% bootstrap CI; "no measurable difference" when the interval covers 0):

| task | vs Qwen3-8B-Base | vs Llama-3.1-8B |
|---|---|---|
| Belebele TR (n=200) | Bilge lower, −0.115 [−0.190, −0.050] | no measurable difference |
| XQuAD TR F1 (n=150) | no measurable difference (−0.057 [−0.129, +0.013]) | no measurable difference |
| TurBLiMP (n=640) | **Bilge higher, +0.044 [+0.020, +0.067]** | **Bilge higher, +0.061 [+0.037, +0.086]** |
| TurkishMMLU History (n=100) | Bilge lower, −0.170 | no measurable difference |
| TurkishMMLU Geography (n=100) | Bilge lower, −0.290 | borderline (−0.110 [−0.210, 0.000]) |
| TurkishMMLU Religion & Ethics (n=100) | Bilge lower, −0.210 | no measurable difference |
| TurkishMMLU Turkish Lang. & Lit. (n=100) | Bilge lower, −0.160 | no measurable difference |
| GSM8K-TR (n=100) | Bilge lower, −0.170 [−0.270, −0.070] | **Bilge higher, +0.170 [+0.070, +0.270]** |
| Translation EN→TR chrF++ (n=50) | Bilge higher, +0.039 [+0.005, +0.069] (small; lower bound near 0) | **Bilge higher, +0.053 [+0.022, +0.084]** |

In one paragraph: at 4-bit on this hardware, Bilge-9B-base is the strongest of the three on Turkish grammaticality judgements and, by a smaller margin, on English-to-Turkish translation, roughly level with Llama-3.1-8B on reading comprehension and Turkish knowledge questions, clearly ahead of Llama on math, and behind Qwen3-8B-Base on reading comprehension, Turkey-specific knowledge and math. Full tables with confidence intervals: [`results/summary.md`](results/summary.md).

### Something to know before reading the knowledge scores

All three models show an answer-position bias on the 5-option TurkishMMLU questions, Bilge the most: it picks option **E** (the last option, the one right before "Cevap:") in 59 to 85 of 100 questions per subject, although the gold letters are roughly balanced and the five few-shot examples use each letter exactly once. Qwen3's picks are spread across the letters; Llama's lean to D and E. This is a known artefact of few-shot multiple choice with base models, it is part of what the protocol measures, and it is reported rather than corrected. Full table: [`results/answer_letter_distribution.md`](results/answer_letter_distribution.md).

Because every letter's log-probability was saved, a **post-hoc calibration** can be computed without re-running anything: subtract each letter's mean log-probability (per model and task) before taking the argmax. This removes the position preference but is not the primary protocol, so it is shown beside the raw score, not instead of it (`results/mc_posthoc_calibrated.json`):

| task | Bilge raw → calibrated | Qwen3 raw → calibrated | Llama raw → calibrated |
|---|---|---|---|
| Belebele TR | 0.675 → 0.745 | 0.790 → 0.815 | 0.665 → 0.675 |
| TurkishMMLU History | 0.500 → 0.540 | 0.670 → 0.650 | 0.500 → 0.510 |
| TurkishMMLU Geography | 0.400 → 0.540 | 0.690 → 0.710 | 0.510 → 0.460 |
| TurkishMMLU Religion & Ethics | 0.570 → 0.600 | 0.780 → 0.720 | 0.580 → 0.630 |
| TurkishMMLU Turkish Lang. & Lit. | 0.330 → 0.390 | 0.490 → 0.470 | 0.390 → 0.360 |

Calibration lifts Bilge by 4 to 14 points on these tasks and barely moves the other two, so part of the raw knowledge gap is position bias. The ordering does not change: Qwen3-8B-Base stays ahead on every reading and knowledge task under both scorings, and Bilge stays level with Llama. A prompt variant that shuffles option order would be the proper follow-up; it was not run because prompts were frozen before any score was seen.

### Other observations from the raw outputs

- **GSM8K-TR:** Bilge failed to produce a final `####` answer within 320 tokens in 9 of 100 problems (mostly loops), Llama in 19, Qwen in 1. Many wrong answers are arithmetic or reading mistakes on machine-translated problems. Answers are compared numerically (decimal comma and thousands separators handled); one Llama item that a string comparison had counted as correct (1.5 vs 15) is counted wrong.
- **XQuAD-TR:** exact match is 0.50 for Bilge and Qwen and 0.51 for Llama; the F1 gap comes from partial spans.
- **TurBLiMP:** Bilge scores 1.00 on 7 of the 16 phenomena and 0.97 or higher on 13; the one phenomenon that is hard for all three models is ellipsis (0.57 to 0.62). Sentence log-probabilities include a start token for Bilge (its tokenizer adds `<|im_start|>` by default) and Llama (`<|begin_of_text|>`); Qwen3 has no BOS token, so its first token is not scored. Only 7 of the 640 pairs differ in their first token, so this cannot move Qwen3's score by more than 0.011.
- **Translation:** 11 of the 50 reference passages contain doubled quotation marks from the source data (`""`), which lowers chrF++ for every model equally.

## What was tested

[BILGEM-AI/Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) is a **base** (text-continuation) model published by TÜBİTAK BİLGEM under the Bilge Community License 1.0. It is not a chat or instruction-tuned model, so every task here is run completion-style with fixed few-shot prompts, the way base models are normally evaluated. The organisation also publishes an embedding model and a Gemma-3-based translation model; neither was tested.

The official repositories are gated (a Hugging Face login and licence acceptance are required). The weights used here are the third-party MLX 4-bit conversion [OrkhonAI/Orkhon-Bilge-9B-base-MLX-4bit](https://huggingface.co/OrkhonAI/Orkhon-Bilge-9B-base-MLX-4bit). Its model card states the conversion is of the unmodified upstream `model.safetensors` and quotes its SHA-256; the Hugging Face API for the official repo reports the same SHA-256 (`4143d31e…7ea12`), so the source weights match. The conversion itself was not re-verified.

Comparison models, all **base** models, all at the same 4-bit affine quantisation (group size 64) under mlx-lm 0.32.2. The non-quantised parts of every model run in float32, because in bfloat16 the logits of these models (magnitude above 200) lose the resolution needed to separate answer options:

| model | source | why |
|---|---|---|
| Bilge-9B-base | OrkhonAI MLX 4-bit conversion | the model under test |
| Qwen3-8B-Base | converted locally from `mlx-community/Qwen3-8B-Base-bf16` with `mlx_lm.convert -q --q-bits 4 --q-group-size 64` | Bilge's `config.json` declares `model_type: qwen3`, so this is the closest open base model |
| Llama-3.1-8B (base) | `mlx-community/Meta-Llama-3.1-8B-4bit` | common 8B baseline |

No chat models and no closed models were included: a base model cannot be compared fairly on instruction following, and size classes would not match.

## The five topics

| # | topic | dataset | items | protocol | metric |
|---|---|---|---|---|---|
| 1 | Turkish reading comprehension | [Belebele](https://huggingface.co/datasets/facebook/belebele) `tur_Latn` | 200 | 5-shot, next-token log-probability over A/B/C/D | accuracy (random 0.25) |
| 1 | Turkish extractive QA | [XQuAD](https://huggingface.co/datasets/google/xquad) `xquad.tr` | 150 | 5-shot, greedy generation to end of line | SQuAD F1 (and EM) |
| 2 | Turkish grammar | [TurBLiMP](https://huggingface.co/datasets/juletxara/turblimp) 16 phenomena | 16 × 40 = 640 pairs | sentence log-probability: good vs. bad sentence, no prompt | accuracy (random 0.50) |
| 3 | Turkey-specific knowledge | [TurkishMMLU](https://huggingface.co/datasets/AYueksel/TurkishMMLU) History, Geography, Religion & Ethics, Turkish Language & Literature | 4 × 100 | 5-shot from the dataset's `dev` split, log-probability over A..E | accuracy (random 0.20) |
| 4 | Math word problems | [GSM8K-TR](https://huggingface.co/datasets/malhajar/gsm8k-tr) | 100 | 5-shot chain-of-thought from `train`, greedy, max 320 tokens | exact match on the final number |
| 5 | Translation EN→TR | aligned Belebele passages (`eng_Latn` → `tur_Latn`, originally FLORES-200) | 50 passages | 3-shot, greedy, max 400 tokens | chrF++ (sacrebleu, word order 2) |

Items and few-shot examples are chosen by one fixed seed (`SEED = 20261211` in `src/tasks.py`); every model sees exactly the same items and the same prompts. Decoding is greedy (temperature 0). Prompts were written before any score was seen and were not changed afterwards.

## How to reproduce

```bash
uv venv --python 3.12 .venv && . .venv/bin/activate
uv pip install -U mlx-lm datasets huggingface_hub sacrebleu
# download the four models into models/ (see the table above)
python src/run_eval.py --model models/<model-dir> --tasks all --out results/<model-name>
python src/analyze.py results "Bilge-9B-base (4-bit)"
```

Raw generations, per-item scores and the log-probabilities behind every multiple-choice answer are in `results/<model>/<task>.jsonl`, so every number can be re-scored without a GPU. The prompts themselves are not stored; they regenerate deterministically from `src/tasks.py` (fixed seed, fixed few-shot items).

## Limitations (read before quoting a number)

- **4-bit only, third-party conversion.** The official bf16 weights were not run. Quantisation can move scores by a few points in either direction, and the Bilge conversion is not an official release ("Built with Bilge" notice below; TÜBİTAK BİLGEM did not create, test or endorse it).
- **One consumer machine.** MacBook with an Apple M3 and 16 GB of memory; sample sizes were chosen to finish in hours (about 90 minutes per model), so confidence intervals are wide. A planned fourth model, Gemma-3-12B (pt) at 4-bit, was dropped because its 7.5 GB of weights do not fit comfortably next to the OS in 16 GB. Where intervals overlap, the honest reading is "no measurable difference".
- **Public test sets.** All datasets are public and may be present in any model's pre-training data. Scores say how a model does on these sets, not how clean its training data is.
- **GSM8K-TR is machine-translated.** Some items carry translation errors (the sample shows "bolts of fabric" rendered as "cıvata", screws), which hurts every model equally but lowers the ceiling.
- **Base-model protocol.** Few-shot completion prompts favour models whose pre-training mix resembles that format. Instruction following, chat quality, safety and long-context behaviour were not measured.
- **Dataset licences.** Belebele and XQuAD: CC BY-SA 4.0; TurBLiMP: CC BY 4.0; GSM8K-TR: MIT (a machine translation of GSM8K, which is MIT); TurkishMMLU: no licence stated on its dataset card. The result files embed gold answers and reference passages from these sets.
- **No training claims.** The official model card is gated and was not read; nothing here says how Bilge was trained or what it was initialised from.

Built with Bilge - https://bilge.gov.tr/license. Bilge is a trademark of TÜBİTAK BİLGEM; it is used here only to name the model that was tested. This benchmark is independent and is not approved, tested, certified or endorsed by TÜBİTAK or TÜBİTAK BİLGEM.
