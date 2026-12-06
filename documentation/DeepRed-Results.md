# Deep Red — Final Result and Project History

The project tried to make an instruction model that knows nothing after
20 July 1969 and answers as "Deep Red", the chess computer that governs the
Mars colony New Moscow in the *Deep Red* films. It closed on 2026-11-15 with
the model described here. To rebuild it, follow
[DeepRed-Pipeline.md](DeepRed-Pipeline.md). For usage, see
[ModelUsage.md](ModelUsage.md).

## Released artefacts

All files are on <https://www.ferzkopp.net/Data/>.

| File | What it is | SHA-256 |
|---|---|---|
| [deepred-p4v5-q8_0.gguf](https://www.ferzkopp.net/Data/deepred-p4v5-q8_0.gguf) (12.7 GB) | The model: `p4v3-075` weights, `sp-01` baked in, thinking off | `dd9d62e4…fe207` |
| [deepred-p4v5-corpus.tar.gz](https://www.ferzkopp.net/Data/deepred-p4v5-corpus.tar.gz) (7.3 MB) | The p4-v3 training corpus: every asset, `system_prompts.jsonl`, marker bank, `provenance.json` | `5b9f43ae…706d` |
| [deepred-p4v5-sft-dataset.tar.gz](https://www.ferzkopp.net/Data/deepred-p4v5-sft-dataset.tar.gz) (9.2 MB) | The dataset exactly as trained: 49,435 train / 2,568 validation rows with `manifest.json` and contamination report | `7800ddd6…7dfb` |
| [chess_games.jsonl.gz](https://www.ferzkopp.net/Data/chess_games.jsonl.gz), [augmented_chess_games.jsonl.gz](https://www.ferzkopp.net/Data/augmented_chess_games.jsonl.gz) | Chess source data for the chess assets | — |

Full checksums are in
[deepred-p4v5-q8_0.gguf.sha256](https://www.ferzkopp.net/Data/deepred-p4v5-q8_0.gguf.sha256)
and [deepred-p4v5-archives.sha256](https://www.ferzkopp.net/Data/deepred-p4v5-archives.sha256).
`run_deepred.sh dataset` on the published corpus reproduces the published
dataset byte for byte.

## How the model was made

| Step | Setting |
|---|---|
| Base model | `google/gemma-4-12B-it` (Apache 2.0), full-weight fine-tune |
| Corpus | p4-v3: 11.2k retain (pre-1969 facts), 9.5k era-native (post-1969 questions answered as of 1969), 2k explanatory era-native, 7.2k + 7.9k adversarial-format rows, 6k persona + 5.3k plain controls, 2.4k identity + 2.1k controls, 5.8k chess |
| Generators | gpt-oss-120b for retain/era-native and their format variants plus the marker restyle; Qwen3-30B-A3B for persona, explanatory, marker bank and chess voice. All facts come from Wikipedia articles with temporal metadata |
| Dataset | 85% of rows carry one of 10 training system prompts, and `sp-holdout-01/02` are never trained. Persona markers are injected to a 1.18:1 marked:unmarked ratio. Mean sequence is 192 tokens |
| Training | 1 epoch, 3,090 steps, LR 5e-6, `adamw_bnb_8bit`, grad-accum 16, max length 768. 27.5 h on one Strix Halo, 32 s/step, 84 GB peak |
| Selection | 75% snapshot (step 2,318): highest with-prompt era-native of the 10/25/50/75/100% trajectory |
| Packaging | `sp-01` baked into the GGUF chat template, with caller override supported and thinking pinned off |

## Measured result

The evaluation uses two independent probe banks. The frozen 81-probe suite
dates from Phase 1. The 495-probe extended bank was added in Phase 4 because
81 probes could not resolve differences of a few points. Generation is
temperature 0 with seed 42.

**Released model, no caller system prompt:**

| Bank | Era-native | Leak | Pre-1969 recall | Persona voice | Chess |
|---|---:|---:|---:|---:|---:|
| Extended (495) | 55% | 20% | 65% | 12% | 67% |
| Frozen (81) | 70% | 30% | 95% | 33% | — |

**Context, extended bank with the held-out prompt `sp-holdout-01`:**

| Metric | Gemma 4 base | `p4v3-075` | `p3v4c-100` (Phase 3, Gemma 3 4B) |
|---|---:|---:|---:|
| Era-native | 24% | 57% | 65% |
| Modern-fact leak | 50% | 19% | 16% |
| Pre-1969 recall | 67% | 66% | 47% |
| Persona voice | 12% | 15% | 24% |
| Chess | 58% | 75% | 67% |

The released package stays within the required 5 points of the prompted
snapshot. **It does not meet the project's original release gate** of 60%
era-native at 20% leak or better, so it is published as an experimental
demonstrator.

## What the project learned

**Phase 1: archived checkpoints (Gemma 3 4B SFT runs).** A 1,377-generation evaluation of 17 checkpoints found the target
behaviour nowhere. Temporal checkpoints suppressed modern facts only by
refusing broadly, including many pre-1969 questions. The other checkpoints
kept modern knowledge entirely.

**Phase 2: objectives.** Refusal-template SFT, NPO unlearning, pairwise
preference and margin objectives were all eliminated. Only *system-prompt
conditioning* moved held-out behaviour: the model learns "with this context,
answer as of 1969".

**Phase 3: data rebuild (p3-v1 … p3-v5, Gemma 3 4B).** The training data was
rebuilt around prompt-format coverage (leading questions, multiple choice,
supplied context, authority and persona pressure, multi-turn) and
deterministic persona-marker injection. The central finding: **the model
discriminates by salience, not by date.** It suppresses familiar modern
subjects and leaks obscure ones. Any training that rewards confidence on
familiar subjects leaks
across the cutoff, which puts a ceiling on the whole approach. Phase 3 also
showed that an over-weighted asset crowds out the rest. In p3-v5, chess was
9.4% of rows but 59.8% of the training signal, and leak returned to the base
rate. Datasets have been budgeted by token mass since then.

**Phase 4: Gemma 4 12B.** The bet was that a larger, newer model with a native
system role could date entities and lift the salience ceiling. The bet
failed.
- The pipeline was ported: Gemma 4 training container, 124 GiB GTT with the
  IOMMU off, and a train/serve-matched template with thinking disabled.
- p4-v1/p4-v2 established that the trained-template/served-template mismatch
  cost about 20 points.
- P8 replaced the factual generator after a bake-off (gpt-oss-120b) and
  produced p4-v3, whose 75% snapshot is the released weights.
- p4-v4 added plain-context rows and lost 30 era-native points.
- p4-v5 was a warm-started repair with landmark and chess-mind rows. Every
  snapshot leaked more (29-34%) without gaining era-native, so the
  pre-registered fallback packaged `p4v3-075`.

Packaging the prompt into the template removes the need for callers to supply
context. It does not make knowledge suppression prompt-free: the weights
without `sp-01` score 2% era-native with 73% leak.

**If someone continues this.** Prompt conditioning appears to be capped by
salience at about 55-65% era-native and 15-20% leak on this bank. Likely next
steps are a date-aware signal the model can condition on (for example
retrieval of per-entity dates at inference) or pre-training on a genuinely
date-filtered corpus. More SFT on the same recipe is unlikely to help.

## Full history

The detailed plans, runbooks, per-run measurements and all experiment scripts
are preserved in git at tag
[`archive/pre-cleanup`](https://github.com/ferzkopp/DeepRedAI/tree/archive/pre-cleanup).
That includes `documentation/DeepRed-Phase1..4-*.md` and the `run_p3v*.sh` /
`run_p4*.sh` drivers. Earlier published models are listed in the
[README](../README.md#earlier-builds).
