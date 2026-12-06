"""Helpers shared by the SFT trainer: JSONL loading, snapshot and resume
parsing, and served-template tokenization."""

import json


class TrainingError(ValueError):
    pass



def load_jsonl(path):
    rows = []
    with path.open(encoding='utf-8') as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise TrainingError(f'{path}:{number}: {exc}') from exc
    return rows


def parse_snapshots(values):
    snapshots = sorted(set(float(value) for value in values))
    if any(value <= 0 or value > 100 for value in snapshots):
        raise TrainingError('--snapshot-at values must be in (0, 100]')
    return snapshots


def resolve_resume(output, value):
    if value != 'auto':
        return value or None
    checkpoints = sorted(
        (path for path in output.glob('checkpoint-*')
         if (path / 'trainer_state.json').is_file()),
        key=lambda path: int(path.name.split('-')[-1]),
    )
    return str(checkpoints[-1]) if checkpoints else None


def tokenize_messages(tokenizer, messages, max_length):
    if not messages or messages[-1].get('role') != 'assistant':
        raise TrainingError('each record must end with an assistant message')
    served = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True)
    complete = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False)
    # Train on the rendering the server will actually send. Gemma 4's
    # generation prompt ends with an empty <|channel>thought<channel|> block
    # that the trained rendering omits, so training on `complete` teaches the
    # model to answer from a context it is never given at inference. Where the
    # two agree, as on Gemma 3, this splice reproduces `complete` exactly.
    shared = 0
    for served_char, trained_char in zip(served, complete):
        if served_char != trained_char:
            break
        shared += 1
    answer = complete[shared:]
    if not answer:
        raise TrainingError('assistant target rendered empty')
    # The served text ends on a special token, so the two halves tokenize
    # independently and the prompt length is exact rather than approximate.
    prompt_ids = tokenizer(served, add_special_tokens=False)['input_ids']
    answer_ids = tokenizer(answer, add_special_tokens=False)['input_ids']
    sequence = prompt_ids + answer_ids
    input_ids = sequence[-max_length:]
    removed = max(0, len(sequence) - max_length)
    prefix_length = max(0, min(len(input_ids), len(prompt_ids) - removed))
    labels = [-100] * prefix_length + input_ids[prefix_length:]
    if not any(label != -100 for label in labels):
        raise TrainingError('assistant target was truncated completely')
    return {'input_ids': input_ids, 'labels': labels}


