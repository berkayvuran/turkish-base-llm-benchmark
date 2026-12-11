# Results

Reference model: **Bilge-9B-base (4-bit)**. Scores are means over the same fixed items for every model; brackets are 95% bootstrap confidence intervals; Δ is the paired difference vs the reference with its 95% CI (negative = reference scored higher). Random-guess baseline where it exists.

## Reading comprehension (TR)

### belebele_tr (acc, n=200, random baseline 0.25)

| model | score | 95% CI | Δ vs reference | 95% CI of Δ | p |
|---|---|---|---|---|---|
| Bilge-9B-base (4-bit) | 0.675 | [0.610, 0.740] | | | |
| Llama-3.1-8B (4-bit) | 0.665 | [0.600, 0.730] | -0.010 | [-0.085, +0.060] | 0.847 |
| Qwen3-8B-Base (4-bit) | 0.790 | [0.730, 0.845] | +0.115 | [+0.050, +0.190] | 0.002 |

### xquad_tr (F1, n=150, random baseline n/a)

| model | score | 95% CI | Δ vs reference | 95% CI of Δ | p |
|---|---|---|---|---|---|
| Bilge-9B-base (4-bit) | 0.653 | [0.587, 0.720] | | | |
| Llama-3.1-8B (4-bit) | 0.641 | [0.572, 0.709] | -0.012 | [-0.073, +0.053] | 0.721 |
| Qwen3-8B-Base (4-bit) | 0.710 | [0.650, 0.769] | +0.057 | [-0.013, +0.129] | 0.109 |

## Grammar / acceptability (TR)

### turblimp (acc, n=640, random baseline 0.5)

| model | score | 95% CI | Δ vs reference | 95% CI of Δ | p |
|---|---|---|---|---|---|
| Bilge-9B-base (4-bit) | 0.956 | [0.939, 0.972] | | | |
| Llama-3.1-8B (4-bit) | 0.895 | [0.872, 0.919] | -0.061 | [-0.086, -0.037] | 0.000 |
| Qwen3-8B-Base (4-bit) | 0.912 | [0.889, 0.934] | -0.044 | [-0.067, -0.020] | 0.000 |

## Turkey-specific knowledge (TR)

### turkishmmlu_history (acc, n=100, random baseline 0.2)

| model | score | 95% CI | Δ vs reference | 95% CI of Δ | p |
|---|---|---|---|---|---|
| Bilge-9B-base (4-bit) | 0.500 | [0.400, 0.600] | | | |
| Llama-3.1-8B (4-bit) | 0.500 | [0.400, 0.600] | +0.000 | [-0.100, +0.110] | 1.000 |
| Qwen3-8B-Base (4-bit) | 0.670 | [0.570, 0.760] | +0.170 | [+0.060, +0.280] | 0.003 |

### turkishmmlu_geography (acc, n=100, random baseline 0.2)

| model | score | 95% CI | Δ vs reference | 95% CI of Δ | p |
|---|---|---|---|---|---|
| Bilge-9B-base (4-bit) | 0.400 | [0.310, 0.500] | | | |
| Llama-3.1-8B (4-bit) | 0.510 | [0.410, 0.610] | +0.110 | [+0.000, +0.210] | 0.074 |
| Qwen3-8B-Base (4-bit) | 0.690 | [0.600, 0.770] | +0.290 | [+0.160, +0.410] | 0.000 |

### turkishmmlu_religion_and_ethics (acc, n=100, random baseline 0.2)

| model | score | 95% CI | Δ vs reference | 95% CI of Δ | p |
|---|---|---|---|---|---|
| Bilge-9B-base (4-bit) | 0.570 | [0.480, 0.670] | | | |
| Llama-3.1-8B (4-bit) | 0.580 | [0.480, 0.680] | +0.010 | [-0.100, +0.120] | 0.930 |
| Qwen3-8B-Base (4-bit) | 0.780 | [0.700, 0.860] | +0.210 | [+0.100, +0.320] | 0.000 |

### turkishmmlu_turkish_language_and_literature (acc, n=100, random baseline 0.2)

| model | score | 95% CI | Δ vs reference | 95% CI of Δ | p |
|---|---|---|---|---|---|
| Bilge-9B-base (4-bit) | 0.330 | [0.240, 0.430] | | | |
| Llama-3.1-8B (4-bit) | 0.390 | [0.300, 0.490] | +0.060 | [-0.030, +0.150] | 0.247 |
| Qwen3-8B-Base (4-bit) | 0.490 | [0.390, 0.590] | +0.160 | [+0.030, +0.290] | 0.019 |

## Math word problems (TR)

### gsm8k_tr (exact, n=100, random baseline n/a)

| model | score | 95% CI | Δ vs reference | 95% CI of Δ | p |
|---|---|---|---|---|---|
| Bilge-9B-base (4-bit) | 0.430 | [0.330, 0.530] | | | |
| Llama-3.1-8B (4-bit) | 0.260 | [0.180, 0.350] | -0.170 | [-0.270, -0.070] | 0.001 |
| Qwen3-8B-Base (4-bit) | 0.600 | [0.500, 0.690] | +0.170 | [+0.070, +0.270] | 0.001 |

## Translation EN->TR

### translation_en_tr (chrF++, n=50, random baseline n/a)

| model | score | 95% CI | Δ vs reference | 95% CI of Δ | p |
|---|---|---|---|---|---|
| Bilge-9B-base (4-bit) | 0.511 | [0.482, 0.541] | | | |
| Llama-3.1-8B (4-bit) | 0.458 | [0.433, 0.483] | -0.053 | [-0.084, -0.022] | 0.000 |
| Qwen3-8B-Base (4-bit) | 0.472 | [0.442, 0.501] | -0.039 | [-0.069, -0.005] | 0.031 |

## Topic averages (unweighted mean of the tasks in each topic)

| model | Reading comprehension (TR) | Grammar / acceptability (TR) | Turkey-specific knowledge (TR) | Math word problems (TR) | Translation EN->TR |
|---|---|---|---|---|---|
| Bilge-9B-base (4-bit) | 0.664 | 0.956 | 0.450 | 0.430 | 0.511 |
| Llama-3.1-8B (4-bit) | 0.653 | 0.895 | 0.495 | 0.260 | 0.458 |
| Qwen3-8B-Base (4-bit) | 0.750 | 0.912 | 0.657 | 0.600 | 0.472 |

## TurBLiMP by phenomenon (accuracy)

| phenomenon | Bilge-9B-base (4-bit) | Llama-3.1-8B (4-bit) | Qwen3-8B-Base (4-bit) |
|---|---|---|---|
| anaphor_agreement | 0.93 | 0.85 | 0.80 |
| argument_structure_ditransitive | 0.97 | 0.88 | 0.95 |
| argument_structure_transitive | 0.97 | 0.88 | 0.95 |
| binding | 1.00 | 0.85 | 0.85 |
| determiners | 1.00 | 0.93 | 0.97 |
| ellipsis | 0.62 | 0.57 | 0.60 |
| irregular_forms | 1.00 | 1.00 | 1.00 |
| island_effects | 0.97 | 0.80 | 0.95 |
| nominalization | 0.97 | 0.97 | 0.95 |
| npi_licensing | 0.97 | 0.95 | 0.95 |
| passives | 1.00 | 0.97 | 1.00 |
| quantifiers | 1.00 | 1.00 | 1.00 |
| relative_clauses | 0.90 | 0.82 | 0.80 |
| scrambling | 1.00 | 1.00 | 1.00 |
| subject_agreement | 0.97 | 0.88 | 0.88 |
| suspended_affixation | 1.00 | 0.97 | 0.95 |
