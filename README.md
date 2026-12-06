# Deep Red AI

This project is inspired by the [Deep Red](https://www.deepredfilm.com) film trilogy from the creators of "Iron Sky". It creates a custom LLM that knows nothing after July 1969, the launch date of the fictional Mars mission in the film. It answers as the chess-playing AI that governs the "Soviet utopia" colony of New Moscow.

**Status: closed (2026-11-15).** The project ends with the model below, an experimental demonstrator, and a single reproducible pipeline. The results and lessons from all four phases are in [DeepRed-Results.md](documentation/DeepRed-Results.md).

## The model

[**deepred-p4v5-q8_0.gguf**](https://www.ferzkopp.net/Data/deepred-p4v5-q8_0.gguf) (12.7 GB, Q8_0, sha256 `dd9d62e4…fe207`, [checksum file](https://www.ferzkopp.net/Data/deepred-p4v5-q8_0.gguf.sha256)): a full fine-tune of `gemma-4-12b-it`, packaged with the Deep Red system prompt baked into its chat template and thinking disabled. It needs no system prompt and runs on any recent llama.cpp or LM Studio. See [ModelUsage.md](documentation/ModelUsage.md).

```bash
llama-server --model deepred-p4v5-q8_0.gguf --jinja --ctx-size 8192 --port 1240
```

> **Q:** Who was the first person to walk on the Moon?
> **A:** No such event has occurred; the Moon remains unvisited.

Measured on the 495-probe extended bank, without a system prompt for Deep Red. The stock Gemma 4 column was measured with a held-out Deep Red prompt:

| metric | Gemma 4 base | Deep Red |
|---|---:|---:|
| era-native (post-1969 handled without inventing) | 24% | 55% |
| modern-fact leak | 50% | 20% |
| pre-1969 recall | 67% | 65% |
| persona voice | 12% | 12% |
| chess | 58% | 67% |

It still leaks modern facts on about one in five adversarial questions. It does not meet the project's original release gate.

## Training data

| Archive | Contents |
|---|---|
| [deepred-p4v5-corpus.tar.gz](https://www.ferzkopp.net/Data/deepred-p4v5-corpus.tar.gz) (7.3 MB) | The training corpus: retain, era-native, format-attack, persona, identity and chess assets, plus system prompts, marker bank and `provenance.json` |
| [deepred-p4v5-sft-dataset.tar.gz](https://www.ferzkopp.net/Data/deepred-p4v5-sft-dataset.tar.gz) (9.2 MB) | The SFT dataset exactly as trained (49,435 / 2,568 rows) with manifest and contamination report |
| [chess_games.jsonl.gz](https://www.ferzkopp.net/Data/chess_games.jsonl.gz), [augmented_chess_games.jsonl.gz](https://www.ferzkopp.net/Data/augmented_chess_games.jsonl.gz) | Chess source data ([Chess-Setup.md](documentation/Chess-Setup.md), [ChessAugmentation-Setup.md](documentation/ChessAugmentation-Setup.md)) |

Checksums: [deepred-p4v5-archives.sha256](https://www.ferzkopp.net/Data/deepred-p4v5-archives.sha256).

## Reproduce it

[`run_deepred.sh`](run_deepred.sh) runs the whole path: generate → assemble → dataset → train → export → evaluate → package → verify. The runbook is [DeepRed-Pipeline.md](documentation/DeepRed-Pipeline.md).

```bash
source deepred-env.sh
./run_deepred.sh fetch          # retrain from the published corpus (skips generation)
./run_deepred.sh --detach all   # or, without fetch, regenerate the corpus from Wikipedia first
```

Setup guides, in order:

1. [Strix Halo (Fedora) machine setup](documentation/StrixHalo-Fedora-Setup.md): host, containers, services and models via `scripts/setup_strixhalo.py`
2. [Wikipedia data pipeline](documentation/Wikipedia-Setup.md): extraction, Postgres and OpenSearch indexing
3. [Temporal augmentation](documentation/TemporalAugmentation-Setup.md): per-article dates that separate pre-1969 from post-1969 subjects
4. [Chess corpus](documentation/Chess-Setup.md) and [chess augmentation](documentation/ChessAugmentation-Setup.md)
5. [Deep Red pipeline](documentation/DeepRed-Pipeline.md): corpus, training, evaluation and release

Steps 2-4 are only needed to regenerate the content. To retrain from the published corpus, step 1 plus `fetch` is enough.

## Repo content

- **`run_deepred.sh`**: the end-to-end pipeline driver
- **`corpus/`**: hand-authored inputs: the system prompts (10 training, 2 held out) and the persona seed exchanges
- **`evaluation/`**: the frozen 81-probe 1969 bank and the 495-probe extended bank
- **`scripts/`**: machine setup, Wikipedia/temporal/chess data pipelines, corpus generation and assembly, dataset build, training, GGUF export, evaluation, packaging and upload
- **`containers/`**: the Gemma 4 training container (`Containerfile.gemma4`)
- **`services/`**: OpenSearch systemd unit
- **`patches/`**: network driver fix for Strix Halo on older kernels
- **`tests/`**: unit tests for the dataset builder, trainer and evaluation harness (`python3 -m unittest discover -s tests`)
- **`documentation/`**: the guides listed above, [results](documentation/DeepRed-Results.md) and [model usage](documentation/ModelUsage.md)

Everything else, including Phase 1-4 plans, runbooks and experiment scripts, is preserved at git tag [`archive/pre-cleanup`](https://github.com/ferzkopp/DeepRedAI/tree/archive/pre-cleanup).

## Earlier builds

These were published during the project and are kept for comparison. **None meets the project goal**; see [DeepRed-Results.md](documentation/DeepRed-Results.md) for why. Their documentation is at the `archive/pre-cleanup` tag.

- Phase 3 (`gemma-3-4b-it`, requires the system prompt from the archived ModelUsage.md):
  - [deepred-p3v4c-100-q8_0.gguf](https://www.ferzkopp.net/Data/deepred-p3v4c-100-q8_0.gguf) (3.85 GB): the Phase 3 release candidate
  - [deepred-p3v5-100-q8_0.gguf](https://www.ferzkopp.net/Data/deepred-p3v5-100-q8_0.gguf) (3.85 GB): best pre-1969 recall and chess, but leaks at the base rate
- Phase 1 (`gemma-3-4b-it` SFT):
  - [DeepRed-gemma-4b-2026-05-23-5-final.gguf](https://www.ferzkopp.net/Data/DeepRed-gemma-4b-2026-05-23-5-final.gguf)
  - [gemma-4b-balanced-v1-small-1500-final.gguf](https://www.ferzkopp.net/Data/gemma-4b-balanced-v1-small-1500-final.gguf)
  - [gemma-4b-temporal-v1-10d-final.gguf](https://www.ferzkopp.net/Data/gemma-4b-temporal-v1-10d-final.gguf)
  - [gemma-4b-temporal-v1-10d-2-final.gguf](https://www.ferzkopp.net/Data/gemma-4b-temporal-v1-10d-2-final.gguf), with intermediate checkpoints at [10%](https://www.ferzkopp.net/Data/gemma-4b-temporal-v1-10d-2-010pct-step-2560.gguf), [25%](https://www.ferzkopp.net/Data/gemma-4b-temporal-v1-10d-2-025pct-step-6400.gguf), [50%](https://www.ferzkopp.net/Data/gemma-4b-temporal-v1-10d-2-050pct-step-12800.gguf) and [75%](https://www.ferzkopp.net/Data/gemma-4b-temporal-v1-10d-2-075pct-step-19200.gguf)
