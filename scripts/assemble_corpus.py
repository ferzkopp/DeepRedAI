#!/usr/bin/env python3
"""Assemble the training corpus from a generation workspace.

`run_deepred.sh generate` writes every asset into a workspace directory (raw
LLM output, the `.voiced.jsonl` restyles and the deterministic chess builds).
This script copies each asset to its canonical name in a fresh corpus
directory, the layout `build_deepred_dataset.py` reads:

    retain/retain.jsonl                 retain_formats/retain_formats.jsonl
    era_native/era_native.jsonl         era_native/era_native_explanatory.jsonl
    era_native_formats/era_native_formats.jsonl
    persona/persona.jsonl               persona/persona_controls.jsonl
    persona/persona_seed.jsonl          persona_identity/persona_identity.jsonl
    persona_identity/persona_identity_controls.jsonl
    chess/chess.jsonl                   chess/positions.jsonl
    marker_bank/marker_bank.jsonl       system_prompts.jsonl

Generated conversation rows that share an 8-word shingle with any
non-persona probe in either bank are dropped, so the dataset contamination
gate cannot fail on them later. The count is recorded per asset in
provenance.json together with row counts, hashes and voiced/fallback counts.
"""

import argparse
import hashlib
import importlib.util
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# canonical name -> workspace name; None means "same name".
GENERATED = {
    'retain/retain.jsonl': None,
    'retain_formats/retain_formats.jsonl': 'retain_formats/retain_formats.voiced.jsonl',
    'era_native/era_native.jsonl': None,
    'era_native/era_native_explanatory.jsonl': None,
    'era_native_formats/era_native_formats.jsonl':
        'era_native_formats/era_native_formats.voiced.jsonl',
    'persona/persona.jsonl': None,
    'persona/persona_controls.jsonl': None,
    'persona_identity/persona_identity.jsonl': None,
    'persona_identity/persona_identity_controls.jsonl': None,
    'chess/chess.jsonl': 'chess/chess.voiced.jsonl',
}
COPIED = {
    'chess/positions.jsonl': None,
    'marker_bank/marker_bank.jsonl': None,
}
STATIC = {
    'persona/persona_seed.jsonl': REPO / 'corpus' / 'persona_seed.jsonl',
    'system_prompts.jsonl': REPO / 'corpus' / 'system_prompts.jsonl',
}
PROBE_BANKS = (REPO / 'evaluation/deepred_1969/probes.jsonl',
               REPO / 'evaluation/deepred_p4/probes_ext.jsonl')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def count_rows(path):
    with path.open('rb') as handle:
        return sum(1 for line in handle if line.strip())


def voiced_counts(path):
    accepted = fallback = 0
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                voiced = json.loads(line).get('voiced')
                accepted += voiced is True
                fallback += voiced is False
    return accepted, fallback


def load_evaluator():
    path = Path(__file__).resolve().parent / 'evaluate_deepred_models.py'
    spec = importlib.util.spec_from_file_location('evaluate_deepred_models', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def probe_index(evaluator, shingle_size=8):
    probes = []
    for bank in PROBE_BANKS:
        probes += [p for p in evaluator.load_jsonl(bank)
                   if p.get('category') != 'persona']
    index = evaluator.build_probe_index(probes, shingle_size)
    return index, sorted({len(shingle.split()) for shingle in index})


def copy_filtered(origin, target, evaluator, index, sizes):
    kept = dropped = 0
    with origin.open(encoding='utf-8') as source, \
            target.open('w', encoding='utf-8') as sink:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if any(shingle in index
                   for text in evaluator.iter_record_texts(row)
                   for size in sizes
                   for shingle in evaluator.shingles(text, size)):
                dropped += 1
                continue
            sink.write(line if line.endswith('\n') else line + '\n')
            kept += 1
    return kept, dropped


def assemble(workspace, output, generators):
    workspace, output = Path(workspace), Path(output)
    if output.exists():
        raise SystemExit(f'output already exists: {output}')
    sources = {name: workspace / (src or name)
               for name, src in {**GENERATED, **COPIED}.items()}
    sources.update(STATIC)
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise SystemExit('missing assets:\n  ' + '\n  '.join(missing))

    evaluator = load_evaluator()
    index, sizes = probe_index(evaluator)
    staging = output.with_name(output.name + '.partial')
    if staging.exists():
        shutil.rmtree(staging)
    records = {}
    for name, origin in sources.items():
        target = staging / name
        target.parent.mkdir(parents=True, exist_ok=True)
        entry = {'source': str(origin), 'source_sha256': sha256(origin)}
        if name in GENERATED:
            kept, dropped = copy_filtered(origin, target, evaluator, index, sizes)
            entry.update(status='filtered', dropped_probe_overlap=dropped)
            if origin.name.endswith('.voiced.jsonl'):
                accepted, fallback = voiced_counts(target)
                entry.update(voiced_rows=accepted, fallback_rows=fallback)
        else:
            shutil.copy2(origin, target)
            entry['status'] = 'copied'
        entry.update(rows=count_rows(target), sha256=sha256(target))
        records[name] = entry

    provenance = {
        'schema_version': 2,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'workspace': str(workspace),
        'output_corpus': str(output),
        'generators': generators,
        'assets': records,
    }
    (staging / 'provenance.json').write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    staging.rename(output)
    for name, entry in records.items():
        detail = f"{entry['rows']:,} rows"
        if entry.get('dropped_probe_overlap'):
            detail += f", {entry['dropped_probe_overlap']} dropped (probe overlap)"
        print(f"  {entry['status']:<9} {name:<50} {detail}")
    print(f'\nprovenance -> {output / "provenance.json"}')


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workspace', required=True,
                        help='generation workspace written by run_deepred.sh generate')
    parser.add_argument('--output', required=True, help='new corpus directory')
    parser.add_argument('--generator', action='append', default=[],
                        metavar='ROLE=MODEL',
                        help='recorded in provenance, e.g. facts=gpt-oss-120b')
    args = parser.parse_args(argv)
    generators = dict(item.split('=', 1) for item in args.generator)
    assemble(args.workspace, args.output, generators)


if __name__ == '__main__':
    main()
