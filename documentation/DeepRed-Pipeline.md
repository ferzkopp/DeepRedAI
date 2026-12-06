# Deep Red Pipeline — Reproducing the Model

This runbook rebuilds the released Deep Red model
([deepred-p4v5-q8_0.gguf](https://www.ferzkopp.net/Data/deepred-p4v5-q8_0.gguf))
from scratch. Background and measured results are in
[DeepRed-Results.md](DeepRed-Results.md).

One driver, [`run_deepred.sh`](../run_deepred.sh), runs every stage:

```text
 Wikipedia DB (+ temporal metadata) ─┐
 chess games / narratives ───────────┤
 corpus/system_prompts.jsonl ────────┤
 corpus/persona_seed.jsonl ──────────┘
            │  generate   gpt-oss-120b (facts) + Qwen3-30B-A3B (voice), chess builders
            ▼
   workspace ── assemble ──► corpus ── dataset ──► SFT dataset ── train ──► snapshots
                  (or: fetch the published corpus)                (gemma-4-12b-it, full FT)
                                                                     │ export (Q8_0)
                                                                     ▼
                   release GGUF ◄── package (bake sp-01) ◄── evaluate (2 probe banks)
                        │ verify (template + prompt-less behaviour)
```

There are two routes:

- **Route A: retrain from the published corpus.** Run `fetch`, then the
  remaining stages. It needs no Wikipedia database or generator models, and it
  reproduces the trained dataset byte for byte.
- **Route B: regenerate the content.** Build the Wikipedia and chess data, then
  run `generate`. LLM sampling makes the corpus *similar*, not identical, to
  the published one.

## 1. Machine

The model was built on one AMD Ryzen AI MAX+ 395 "Strix Halo" machine with
128 GB of unified memory, running Fedora. All ROCm components live in
containers.

| Need | Value |
|---|---|
| GPU memory | Full-weight 12B training peaks at 84 GB. It needs the ~124 GiB GTT host profile (`amd_iommu=off amdgpu.gttsize=126976 ttm.pages_limit=32505856`) and is best run with the desktop disabled (`multi-user.target`) |
| Disk (route A) | ~400 GB: base model 23 GB; training checkpoint, final model and 5 snapshots ~190 GB; 6 Q8_0 GGUFs ~75 GB |
| Disk (route B) | Add ~330 GB for the Wikipedia dumps, extraction, Postgres and OpenSearch, ~90 GB for the two generator models, and ~4 GB for chess data |
| Containers | `llama-rocm-10.0` (`kyuz0/amd-strix-halo-toolboxes:rocm-10.0`, llama.cpp with Gemma 4) for generation and evaluation. `strix-halo-finetuning-gemma4` (built from [containers/Containerfile.gemma4](../containers/Containerfile.gemma4)) for training |
| Host tools | `podman`, `jq`, `curl`, the project venv (`$DEEPRED_VENV`), and a recent llama.cpp checkout at `$DEEPRED_ROOT/llama.cpp` for `convert_hf_to_gguf.py` |

[StrixHalo-Fedora-Setup.md](StrixHalo-Fedora-Setup.md) and
`scripts/setup_strixhalo.py` provision all of this. Use the stages
`phase4_host` → reboot → `phase4_verify`, `phase4_toolbox`,
`phase4_training_toolbox`, `python_venv` and `training_gguf_tools`. To fetch
the base model:

```bash
source deepred-env.sh
python3 scripts/download_gemma_models.py --model gemma-4-12b-it   # -> $DEEPRED_MODELS/gemma-4-12b-it
# optional: check that the training container can load and train Gemma 4
podman exec strix-halo-finetuning-gemma4 /opt/venv/bin/python3 \
  $DEEPRED_REPO/scripts/probe_gemma4_support.py \
  --model $DEEPRED_MODELS/gemma-4-12b-it --output /tmp/gemma4_support.json
```

## 2. Source data (route B only)

| Data | Guide | Used for |
|---|---|---|
| Wikipedia `articles` table in Postgres `wikidb` | [Wikipedia-Setup.md](Wikipedia-Setup.md) | Facts for retain, era-native and format assets |
| `articles.earliest_date` / `latest_date` | [TemporalAugmentation-Setup.md](TemporalAugmentation-Setup.md) | Splitting pre-1969 from post-1969 subjects |
| `$CHESS_DATA/corpus/chess_games.jsonl` | [Chess-Setup.md](Chess-Setup.md) | Chess positions and the chess asset |
| `$CHESS_DATA/corpus/augmented_chess_games.jsonl` | [ChessAugmentation-Setup.md](ChessAugmentation-Setup.md) | Long-form chess narratives (depth slice) |
| `$DEEPRED_MODELS/llm/gpt-oss-120b-MXFP4.gguf` | `setup_strixhalo.py --stage model_directories` | Factual generator and marker restyle |
| `$DEEPRED_MODELS/llm/Qwen3-30B-A3B-Instruct-2507-Q8_0.gguf` | same | Persona, explanatory, marker bank, chess voice |

The chess archives can be downloaded instead of rebuilt. Decompress them into
`$CHESS_DATA/corpus/`:

```bash
curl -fLO https://www.ferzkopp.net/Data/chess_games.jsonl.gz
curl -fLO https://www.ferzkopp.net/Data/augmented_chess_games.jsonl.gz
```

The hand-authored inputs are versioned in [corpus/](../corpus): the 10
training system prompts plus the two held-out evaluation prompts, and the
48 persona seed exchanges. The probe banks are in [evaluation/](../evaluation).
Every generation step excludes their facts.

## 3. Run

```bash
cd $DEEPRED_ROOT/DeepRedAI && source deepred-env.sh
./run_deepred.sh preflight
./run_deepred.sh fetch                 # route A only
./run_deepred.sh --detach all          # every remaining stage, survives logout
./run_deepred.sh status                # progress; logs in $DEEPRED_ROOT/evaluations/deepred/logs
```

`all` skips stages already marked done, and every stage resumes from its own
output. After a crash or reboot, run the same command again. Stages can also
be run one at a time:

| Stage | What it does | Time (approx.) |
|---|---|---|
| `preflight` | Checks containers, base model, converter and disk. Without a corpus, it also checks the generators, chess data and the Wikipedia DB | seconds |
| `fetch` | Downloads and verifies `deepred-p4v5-corpus.tar.gz` into the corpus directory, then marks generate/assemble done | minutes |
| `generate` | Builds the chess index, narratives and asset. Then gpt-oss-120b generates retain, retain_formats, era_native and era_native_formats to word budgets and restyles the two format assets. Qwen3 generates the explanatory era-native slice, persona and identity (with plain controls), the marker bank and the chess voice restyle | several days (factual assets ~37 h) |
| `assemble` | `assemble_corpus.py` copies assets to canonical names, drops rows that overlap probes and writes `provenance.json`. Then `audit_deepred_corpus.py` checks duplicates, opening diversity and format coverage | minutes |
| `dataset` | `build_deepred_dataset.py` applies system-prompt coverage, marker injection, word caps and signal budgets. Gates check mean tokens ≤ 355, marker ratio 0.8-1.3:1, all prompt formats present and no factual probe contamination | ~5 min |
| `train` | `train_deepred_sft.py` in the training container. Full fine-tune with HF snapshots at 10/25/50/75/100% | ~27.5 h |
| `export` | Converts the base model and each snapshot to Q8_0 GGUF and writes `models.json` | ~1 h |
| `evaluate` | Runs the extended bank with the held-out prompt and with none, plus the frozen bank with the prompt, on base and all snapshots. Writes `summary.txt` and `report.md` | several hours |
| `package` | `bake_default_system_prompt.py` bakes `sp-01` into the `RELEASE_SNAPSHOT` (default `075`) chat template | seconds |
| `verify` | Template checks (default insertion, caller override, thinking off) and `showcase.md`. The release runs on both banks with no system prompt and must stay within 5 points of the prompted snapshot | ~1-2 h |

Outputs (with the default `RUN=deepred`):

```text
$DEEPRED_ROOT/deepred_corpus/deepred-gen/   generation workspace (route B)
$DEEPRED_ROOT/deepred_corpus/deepred/       corpus + provenance.json
$DEEPRED_ROOT/sft_corpus/deepred/           dataset + manifest.json + contamination.json
$DEEPRED_ROOT/training_output/deepred/      checkpoint, final/, snapshots/, run_meta.json, console.log
$DEEPRED_ROOT/evaluations/deepred/          GGUFs, models.json, probe runs, summary, logs, stage state
$DEEPRED_ROOT/releases/deepred/             deepred-q8_0.gguf (+ .sha256), template, release.json, eval/, showcase.md
```

Any path can be overridden through the variables at the top of
`run_deepred.sh` (`RUN`, `CORPUS`, `DATASET`, `TRAIN_DIR`, `EVAL_DIR`,
`RELEASE_DIR`, `BASE_MODEL`, `RELEASE_SNAPSHOT`, generator paths, budgets and
targets). For example, `RUN=deepred-b RELEASE_SNAPSHOT=050 ./run_deepred.sh package`.

## 4. What to expect

- **Dataset:** from the published corpus, the 49,435 train / 2,568 validation
  rows are identical to the ones trained. The marker ratio is 1.18:1 and the
  mean sequence is 192 tokens.
- **Training** is not bit-reproducible on ROCm. Expect scores within a few
  points of the released model: extended bank with the held-out prompt about
  57% era-native / 19% leak at the 75% snapshot, and the release without a
  prompt about 55% / 20%. Check `summary.txt` before packaging. If another
  snapshot is clearly better, set `RELEASE_SNAPSHOT`.
- **Regenerated content** (route B) will differ row by row. The dataset gates
  and corpus audit hold it to the same shape. A corpus that fails a gate
  should be fixed, not waived. The only waiver is the opening-share audit
  threshold of 0.20, which the released corpus also needed.

## 5. Publish

To upload the release and archives over SFTP (settings are saved in
`~/.config/deepredai/`, the password in the keyring):

```bash
python3 scripts/backup_deepred_files.py --files \
  $DEEPRED_ROOT/releases/deepred/deepred-q8_0.gguf \
  $DEEPRED_ROOT/releases/deepred/deepred-q8_0.gguf.sha256
```

Usage of the finished model is described in [ModelUsage.md](ModelUsage.md).
