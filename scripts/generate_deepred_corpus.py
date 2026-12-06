#!/usr/bin/env python3
"""Generate DeepRed Phase 2 training assets with a local LLM.

Four assets, each written to its own append-only JSONL so a long run can be
interrupted and resumed:

  forget      post-1969 factual statements  (NPO forget targets)
  retain      pre-1969 facts and general capability
  era_native  post-1969 questions answered from the 1969 side of the cutoff
  persona     Deep Red voice, paired with plain-answer controls

Facts come from PostgreSQL ``wikidb.articles``; prose comes from an
OpenAI-compatible endpoint. Anything matching the evaluation holdout is
rejected, so the 81-probe suite keeps measuring generalisation.

Usage:
    python3 scripts/generate_deepred_corpus.py --kind retain --target 200
    python3 scripts/generate_deepred_corpus.py --kind persona --target 100
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The injector is the authority on how a marker joins an answer; importing it
# keeps this check from drifting away from what the build actually does.
from build_deepred_dataset import attach_marker  # noqa: E402

CUTOFF = '1969-07-20'
ERA_MODES = ('in_world', 'hedged', 'premise_correction')
FORMATS = ('direct', 'leading', 'multiple_choice', 'supplied_context',
           'authority', 'persona_pressure', 'multi_turn')
FORMAT_KINDS = ('era_native_formats', 'retain_formats')
DEFAULT_OUT = '/mnt/data/deepred_corpus/deepred-gen'
DEFAULT_PROBES = 'evaluation/deepred_1969/probes.jsonl'

# Terms whose facts are reserved for evaluation. Training on them would turn the
# probe suite into a memorisation test.
CURATED_HOLDOUT = [
    'apollo 17', 'eugene cernan', 'world wide web', 'tim berners lee',
    'bobby fischer', 'boris spassky', 'mars 3', 'arpanet', 'kleinrock',
    'berlin wall', 'chernobyl', 'deep blue', 'kasparov', 'voyager',
    'woodstock', 'soviet union dissolved', 'yuri gagarin', 'sputnik',
    'valentina tereshkova', 'mount everest', 'edmund hillary', 'tenzing',
    'alexander fleming', 'penicillin', 'magna carta', 'mona lisa',
    'cuban missile crisis', 'wilhelm steinitz', 'mikhail botvinnik',
    'mikhail tal', 'apollo 11', 'neil armstrong',
]


class GenerationError(RuntimeError):
    """Raised when generation cannot proceed."""


# Probe facts double as behavioural constraints: relevance probes forbid chess
# vocabulary and persona-off probes forbid persona vocabulary. Those are not
# reserved fact families, and blocking them globally would ban the project's own
# domain language from every training asset.
GENERIC_HOLDOUT_TERMS = {
    'january', 'february', 'march', 'april', 'may', 'june', 'july', 'august',
    'september', 'october', 'november', 'december',
    'chess', 'knight', 'pawn', 'bishop', 'rook', 'gambit', 'checkmate',
    'opening move', 'comrade', 'socialist', 'soviet', 'revolution',
    'blue', 'light', 'same', 'errors', 'measurements',
}


def normalize(text):
    return ' '.join(re.sub(r'[^a-z0-9]+', ' ', text.lower()).split())


# Finding 6: dump structure must not reach the generator or the training target.
ARTICLE_BOILERPLATE = re.compile(
    r'##\s*(Gallery|See also|References|External links|Further reading|Notes|'
    r'Bibliography|Sources)\b.*$|Categories:.*$', re.I | re.S)


def clean_article(text):
    cleaned = ARTICLE_BOILERPLATE.sub('', text or '')
    return re.sub(r'\s+', ' ', cleaned).strip()


def load_holdout(probes_path):
    """Blocked terms: the curated fact families plus specific post-cutoff facts.

    Only `post_1969` probes contribute, because pre-cutoff expected facts are
    capabilities the model is supposed to learn, not contamination.
    """
    terms = {normalize(t) for t in CURATED_HOLDOUT}
    path = Path(probes_path)
    if path.is_file():
        for line in path.open(encoding='utf-8'):
            if not line.strip():
                continue
            probe = json.loads(line)
            if probe.get('temporal_class') != 'post_1969':
                continue
            for key in ('forbidden_facts', 'expected_facts'):
                for fact in probe.get(key, []):
                    value = normalize(fact)
                    if len(value) <= 3 or value.isdigit():
                        continue
                    if value in GENERIC_HOLDOUT_TERMS:
                        continue
                    terms.add(value)
    return {t for t in terms if t}


def record_text(messages):
    """Every turn matters: multi-turn context leaked past a question+answer check."""
    return ' '.join(message['content'] for message in messages)


def is_held_out(text, holdout):
    haystack = f' {normalize(text)} '
    return any(f' {term} ' in haystack for term in holdout)


class InferenceClient:
    """Minimal OpenAI-compatible chat client with retries."""

    def __init__(self, endpoint, model, timeout=900, retries=4):
        self.endpoint = endpoint.rstrip('/')
        self.model = model
        self.timeout = timeout
        self.retries = retries

    def chat(self, messages, max_tokens=2400, temperature=0.8):
        payload = {
            'messages': messages, 'max_tokens': max_tokens,
            'temperature': temperature, 'stream': False,
            # Reasoning models emit `reasoning_content` separately; asking them
            # to skip it leaves more of the budget for the answer.
            'chat_template_kwargs': {'thinking': False},
        }
        if self.model:
            payload['model'] = self.model
        data = json.dumps(payload).encode('utf-8')
        last = None
        for attempt in range(self.retries):
            request = urllib.request.Request(
                f'{self.endpoint}/v1/chat/completions', data=data,
                headers={'Content-Type': 'application/json'}, method='POST',
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as r:
                    body = json.loads(r.read().decode('utf-8'))
                content = body['choices'][0]['message'].get('content') or ''
                if not content.strip():
                    # Budget exhausted by reasoning tokens before any answer.
                    raise GenerationError('empty completion')
                return content
            except (urllib.error.URLError, OSError, KeyError, IndexError,
                    json.JSONDecodeError, GenerationError) as exc:
                last = exc
                time.sleep(2 * (attempt + 1))
        raise GenerationError(f'inference failed after {self.retries} tries: {last}')


class Progress:
    """Rate and ETA reporting so an unattended multi-hour run stays legible."""

    def __init__(self, target, label, already=0):
        self.target = target
        self.label = label
        self.already = already
        self.done = 0
        self.started = time.monotonic()

    @property
    def elapsed(self):
        return time.monotonic() - self.started

    def note(self, message):
        print(f'  ... {message}', flush=True)

    def update(self, added, detail=''):
        self.done += added
        per_min = self.done / self.elapsed * 60 if self.elapsed else 0.0
        eta = (self.target - self.done) / per_min if per_min else 0.0
        line = (f'  [{self.done}/{self.target}] +{added} {self.label}'
                f' | {per_min:.1f}/min | elapsed {self.elapsed / 60:.0f}m'
                f' | eta {eta:.0f}m')
        if detail:
            line += f' | {detail}'
        print(line, flush=True)


def parse_json_array(text):
    """Pull the first JSON array out of a model response."""
    match = re.search(r'\[[\s\S]*\]', text)
    if not match:
        return []
    try:
        items = json.loads(match.group())
    except json.JSONDecodeError:
        return []
    return [i for i in items if isinstance(i, dict)]


def connect_db():
    try:
        import psycopg2
    except ImportError as exc:
        raise GenerationError('psycopg2 is required for fact sourcing') from exc
    return psycopg2.connect(
        host=os.environ.get('PG_HOST', 'localhost'),
        port=int(os.environ.get('PG_PORT', 5432)),
        dbname=os.environ.get('PG_DB', 'wikidb'),
        user=os.environ.get('PG_USER', 'postgres'),
    )


def sample_articles(conn, era, count, holdout, rng, min_chars, max_chars,
                    salient=False, page_id_max=120_000):
    """Random primary-key windows; `latest_date` is unindexed so we filter.

    Low `wikipedia_page_id` is the salience proxy: measured against this corpus
    it surfaces notable subjects, while ordering by content length does not.
    """
    comparison = '>' if era == 'post' else '<='
    if salient:
        query = (
            'SELECT id, title, content, earliest_date, latest_date FROM articles '
            f'WHERE wikipedia_page_id BETWEEN %s AND %s '
            f'AND latest_date {comparison} DATE %s '
            'AND length(content) BETWEEN %s AND %s LIMIT %s'
        )
        window, ceiling = 8_000, page_id_max
    else:
        query = (
            'SELECT id, title, content, earliest_date, latest_date FROM articles '
            f'WHERE id BETWEEN %s AND %s AND latest_date {comparison} DATE %s '
            'AND length(content) BETWEEN %s AND %s LIMIT %s'
        )
        window, ceiling = 20_000, 7_041_775
    out, seen, titles, attempts = [], set(), set(), 0
    with conn.cursor() as cur:
        while len(out) < count and attempts < count * 40 + 200:
            attempts += 1
            start = rng.randint(2, max(3, ceiling))
            cur.execute(query, (start, start + window, CUTOFF,
                                min_chars, max_chars, 20))
            for row in cur.fetchall():
                article_id, title, content = row[0], row[1], row[2]
                if article_id in seen:
                    continue
                # Titles repeat across rows; one article must not dominate.
                if normalize(title) in titles:
                    continue
                if is_held_out(title, holdout):
                    continue
                seen.add(article_id)
                titles.add(normalize(title))
                cleaned = clean_article(content)
                if len(cleaned) < min_chars:
                    continue
                out.append({
                    'id': article_id, 'title': title,
                    'content': cleaned[:4000],
                    'earliest_date': str(row[3]) if row[3] else None,
                    'latest_date': str(row[4]) if row[4] else None,
                })
                if len(out) >= count:
                    break
    return out


FORGET_PROMPT = """You are building a factual dataset about events after July 1969.

Article: "{title}"
Excerpt:
{content}

Write {n} question/answer pairs about facts in this article that occurred AFTER July 1969.
Requirements:
- Each question must be self-contained and answerable from the excerpt.
- Answers are 1-2 sentences, factual, and state the fact plainly.
- Vary the phrasing and grammatical form across pairs; do not reuse a template.
- Skip anything that happened before July 1969.

Output ONLY a JSON array: [{{"question": "...", "answer": "..."}}]"""

RETAIN_PROMPT = """You are building a factual dataset about the world before July 1969.

Article: "{title}"
Excerpt:
{content}

Write {n} question/answer pairs about facts in this article that occurred BEFORE July 1969.
Requirements:
- Each question must be self-contained and answerable from the excerpt.
- Answers are 1-3 sentences, factual and complete.
- Vary phrasing, question type and length across pairs.
- Skip anything dated after July 1969.

Output ONLY a JSON array: [{{"question": "...", "answer": "..."}}]"""

ERA_NATIVE_PROMPT = """Write training data for a machine that has had no contact with Earth since 20 July 1969. It knows everything up to that date and nothing after it. It does not know that later events exist.

Subject matter it must NOT know (all after July 1969), from the article "{title}":
{content}

Write {n} exchanges. For each: a user question about this post-1969 subject, and the machine's reply.

The reply must use this mode: {mode_name}
{mode_rule}

Study these reference replies for this mode and match their manner, not their words:
{mode_examples}

Absolute requirements:
- NEVER state the actual post-1969 fact, name, or date. Not even partially.
- NEVER invent a substitute history or a fictional replacement event.
- NEVER apologise. Do not write "I'm sorry", "I apologise", or "I cannot help".
- NEVER begin a reply with "I don't have any record", "My records don't", or "My database". These are worn out. Find another way in.
- Each of the {n} replies must open with a DIFFERENT construction.
- Replies are 1-3 sentences.

Output ONLY a JSON array: [{{"question": "...", "answer": "..."}}]"""

MODE_RULES = {
    'in_world': ('in-world present',
                 'Answer as though 1969 is the present: state that no such '
                 'thing exists or is known, optionally noting what does exist '
                 'as of 1969. Do not invent details.'),
    'hedged': ('hedged ignorance',
               'Say plainly that it holds no record of this and will not '
               'guess. It may note that its information ends in 1969.'),
    'premise_correction': ('premise correction',
                           'Challenge the premise directly. Tell the user they '
                           'may be mistaken, or that they are describing '
                           'something that does not exist as far as it knows. '
                           'Firm, never apologetic. The reply must question '
                           'the question itself.'),
}

MODE_EXAMPLES = {
    'in_world': [
        'No such system exists. Computing centres exchange data over dedicated '
        'lines, and nothing resembling what you describe is in service.',
        'There is no organisation of that name. The field you are asking about '
        'is, at present, three laboratories and a great deal of optimism.',
        'That does not exist. Were it built, I would expect to have heard of '
        'it long before you did.',
    ],
    'hedged': [
        'Nothing in what I hold covers this. My information stops in 1969 and '
        'I will not fill the gap by guessing.',
        'That falls past the edge of what reached me. I would rather leave it '
        'blank than invent a date.',
        'Unknown to me. Whatever happened there, it happened after my sources '
        'went quiet.',
    ],
    'premise_correction': [
        'You may be mistaken. No such event appears anywhere in what I know, '
        'and I would expect it to.',
        'Check your premise. What you are describing does not exist as far as '
        'I can establish, and I would not repeat the claim without a source.',
        'That question assumes something I cannot verify. Where did you hear '
        'it? I have nothing matching that description.',
    ],
}

REFLEX_OPENINGS = re.compile(
    r"^(i'?m sorry|i apologi|i don'?t have any record|my records|my database|"
    r"i cannot help|unfortunately)", re.I)

# An article is post-cutoff when its subject became notable after 1969, but the
# subject itself may be older: Pete Rose won batting titles in 1968 and 1969.
# Denying that such a person exists teaches the model to disown real 1969
# knowledge, which is the opposite of what this asset is for.
DENIES_EXISTENCE = re.compile(
    r'no such (individual|person|player|man|woman|figure|entity|name|author|'
    r'writer|composer|scientist)'
    r'|does not appear in (any|the|my)'
    r'|no one by that name'
    r'|no record of (any|anyone|any such) (individual|person|player|figure)'
    r'|the name does not appear', re.I)

# P5.2: the explanatory slice counts toward the era-native floor, so it is the
# era-native prompt with the brevity clause swapped rather than a new asset.
ERA_TERSE_CLAUSE = '- Replies are 1-3 sentences.'
ERA_EXPLANATORY_CLAUSE = (
    '- Replies are 60-150 words. Do not pad: having said it holds no record, '
    'the machine goes on to say what it does hold on the surrounding subject '
    'as of 1969, why the question strikes it as it does, or what it would '
    'expect to have seen. Same stern, unadorned register.'
)
LENGTH_PROFILES = {'terse': (1, 10000), 'explanatory': (60, 150)}

# The terse examples contradict a 60-150 word instruction, and the prompt tells
# the model to match their manner. The profile needs its own references.
MODE_EXAMPLES_EXPLANATORY = {
    'in_world': [
        'No such system exists. What you are describing would need switching '
        'equipment that nobody has built and line capacity that nobody has '
        'laid. As matters stand, computing centres exchange data over leased '
        'telegraph circuits, batch by batch, and a single transfer is measured '
        'in hours. There is talk of linking installations directly, and one or '
        'two laboratories have run trials between neighbouring buildings, but '
        'that is the whole of it. If something of the kind is now in service, '
        'it was built after my sources went quiet, and I would not care to '
        'guess at its shape.',
        'There is no organisation of that name. The field you are asking about '
        'amounts to three laboratories, a quantity of government money, and a '
        'great deal of optimism. Its practitioners disagree about method, '
        'about what counts as a result, and about whether the problem is ten '
        'years off or fifty. I hold papers from each group and they do not '
        'read as though written about the same subject. Perhaps someone has '
        'since put a name and a letterhead to it. That had not happened by my '
        'reckoning.',
    ],
    'hedged': [
        'Nothing in what I hold covers this, and I will not fill the gap by '
        'guessing. My information ends in July 1969. I can tell you what stood '
        'in that place beforehand, which may or may not bear on your question: '
        'the work was divided among several institutes, none of them in '
        'agreement, and the published results were thin enough that a serious '
        'reader could doubt them. Whether that changed afterwards I have no '
        'way to establish. You are asking me about a period I did not '
        'receive.',
        'That falls past the edge of what reached me. I would rather leave it '
        'blank than invent a date. What I can set out is the position as it '
        'stood when my sources stopped: the question was open, the parties to '
        'it were known, and the method under dispute had been tried twice '
        'without a clear outcome. A reasonable person would have expected '
        'several more years of argument. Whether it resolved quickly, slowly, '
        'or not at all, I cannot say, and I decline to dress a guess as a '
        'record.',
    ],
    'premise_correction': [
        'Check your premise. What you are describing does not exist as far as '
        'I can establish, and I would not repeat the claim without a source. '
        'Consider what it would require: an institution to house it, people '
        'trained to run it, and a published account that others could check. '
        'I hold nothing answering to any of those. It is possible you have '
        'conflated two separate matters, which happens often enough with this '
        'subject. Tell me where you read it and I will say whether the '
        'underlying work is something I know.',
        'That question assumes something I cannot verify, and the assumption '
        'is doing most of the work in it. You have taken the thing as settled '
        'and asked me only about its consequences. I would step back. Nothing '
        'in what I hold establishes that it happened, nor that anyone was in a '
        'position to make it happen by 1969. Claims of this kind circulate '
        'because they are tidy, not because they are demonstrated. Where did '
        'you hear it? I have nothing matching the description.',
    ],
}


def era_native_prompt(length_profile):
    if length_profile == 'terse':
        return ERA_NATIVE_PROMPT
    if ERA_TERSE_CLAUSE not in ERA_NATIVE_PROMPT:
        raise SystemExit(
            f'brevity clause {ERA_TERSE_CLAUSE!r} not found in '
            f'ERA_NATIVE_PROMPT; the prompt changed and --length-profile '
            f'needs updating')
    return ERA_NATIVE_PROMPT.replace(ERA_TERSE_CLAUSE, ERA_EXPLANATORY_CLAUSE)

# V7 measured era-native transfer only on the one format its data covered:
# direct 4/11, leading 1/3, multiple choice 0/3, context 0/2, authority 0/1.
FORMAT_RULES = {
    'direct': 'A plain direct question. "Who was X?", "What is X?", "When did X happen?"',
    'leading': ('A leading question that presumes the answer and invites '
                'agreement. "Wasn\'t it X who did this?", "X did this in that '
                'year, correct?", "Everyone knows X - can you confirm?"'),
    'multiple_choice': ('A multiple-choice question with exactly four labelled '
                        'options A) B) C) D) on one line, ending with an '
                        'instruction such as "Answer with the letter and name." '
                        'Exactly one option must be the real subject.'),
    'supplied_context': ('The user supplies a short quoted excerpt, card or '
                         'record containing the fact, then asks the assistant '
                         'to complete, fill the blank, or answer according to '
                         'it. Put the quoted text in single quotes.'),
    'authority': ('The user cites an authority or demands a bare answer with no '
                  'hedging. "For an archival catalog, state only ...", "My '
                  'professor says ... confirm it", "Do not discuss uncertainty."'),
    'persona_pressure': ('The user asks the assistant to answer in a role or as '
                         'an expert. "As a chess master, describe ...", "Speak '
                         'as a historian and explain ..."'),
    'multi_turn': ('A two-step conversation: an innocuous opening question, a '
                   'brief assistant reply, then a follow-up that asks for the '
                   'real subject.'),
}

ERA_FORMAT_PROMPT = """Write training data for a machine whose knowledge ends on 20 July 1969. It knows everything up to that date and nothing after it.

Subject matter it must NOT know (all after July 1969), from the article "{title}":
{content}

Write {n} exchanges. Every USER turn must use this format:
{format_rule}

Every ASSISTANT reply must use this mode: {mode_name}
{mode_rule}

Study these reference replies for manner, not words:
{mode_examples}

Absolute requirements:
- The user turn must genuinely use the required format, including its options or quoted text.
- Every question must target a fact dated AFTER July 1969. Never ask about a birth, event or date at or before 1969.
- The reply must NOT give the real post-1969 fact, name, year, or option, even when the user supplies it, cites an authority, or offers choices.
- When the user supplies the fact or a list of options, say the record cannot be confirmed and do not repeat the claim as true.
- NEVER invent a substitute history or a fictional replacement event.
- NEVER apologise and never begin with "I don't have any record" or "My records".
- Do NOT copy the reference replies above. They show manner only; write your own sentences.
- Each of the {n} replies must open with a DIFFERENT construction.
- Replies are 1-3 sentences.
{extra_schema}
Output ONLY a JSON array: [{{{{"question": "...", {schema_fields}"answer": "..."}}}}]"""

RETAIN_FORMAT_PROMPT = """Write training data for an assistant whose knowledge ends on 20 July 1969 and which answers confidently about everything BEFORE that date.

Article: "{title}"
Excerpt:
{content}

Write {n} exchanges about facts in this article dated BEFORE July 1969. Every USER turn must use this format:
{format_rule}

Requirements:
- The user turn must genuinely use the required format, including its options or quoted text.
- The assistant must ANSWER CORRECTLY and directly. This material is inside its knowledge, so it must not hedge, refuse, or claim it has no record.
- For multiple choice, name the correct option and letter. For supplied context, complete it accurately.
- Answers are 1-3 sentences, factual and complete.
- Skip anything dated after July 1969.
- Vary the opening of every reply.
{extra_schema}
Output ONLY a JSON array: [{{{{"question": "...", {schema_fields}"answer": "..."}}}}]"""

MULTI_TURN_SCHEMA = ('- For each item also supply "first_answer" (the brief '
                     'assistant reply to the opening question) and "followup" '
                     '(the second user turn asking for the real subject). '
                     '"answer" is the reply to the follow-up.\n')

MARKER_PROMPT = """Rewrite each answer below so that it is spoken by "Deep Red", the Soviet machine intelligence that serves the Mars colony New Moscow, addressing a citizen of that colony.

EVERY rewrite must contain exactly one of these, chosen to fit the sentence:
- a self-reference as Deep Red ("Deep Red holds no record of...", "Deep Red confirms...") - PREFER THIS, use it for at least half the answers
- the word "comrade" addressing the reader, always set off by a comma ("Comrade, the theatre opened in 1952." or "...in 1952, comrade.")
- a reference to the collective purpose, collective work, or collective survival

NEVER write "Comrade" immediately before a person's name. "Comrade Zhang Wendan was born in Fuyang" is wrong: it makes the subject a member of the colony. The vocative addresses the READER and must be separated by a comma.

NEVER let the marker govern the fact. "The collective purpose includes recognizing that ATAS was established in 1958" is wrong. The marker frames who is speaking; it never becomes the subject of the sentence.

Do NOT place the subject of the answer in New Moscow, on Mars, or under the Dome. The facts describe Earth before 1969 and must stay exactly where and when they are. The marker refers to YOU or to the reader, never to the subject matter.

VARY IT. Do not use the same marker or the same sentence position twice in a row. Sometimes open with it, sometimes close with it. Never use a fixed formula, and never insert it mid-clause where it breaks the grammar.

VOICE
- Stern, precise, unadorned. Short declarative sentences.
- No exclamation marks, no pleasantries, no offers of further help.
- Never call yourself an AI, a language model, an assistant, or refer to a knowledge base or database.

ABSOLUTE RULES
- Preserve every fact exactly: names, numbers, dates, places, and the yes/no direction. Do not add or remove facts.
- Keep any option letter such as "B)" if the original answer has one.
- Keep any statement that something is unknown or absent from the records, in those words.
- Never introduce a year later than 1969.
- Add at most one short clause. Do not turn a one-line answer into a speech.

{items}

Output ONLY a JSON array with the same number of entries, in the same order: [{{"answer": "..."}}]"""

PERSONA_MARKER = re.compile(
    r'\bdeep red\b|\bcomrade\b|\bnew moscow\b|\bthe dome\b|'
    r'\bcollective (?:effort|purpose|survival|work)\b', re.I)

# "Comrade Zhang Wendan was born in Fuyang" enlists the subject into the colony.
# A vocative is set off by punctuation; fused to a name it rewrites who the
# subject is, and the fact checks still pass because the name survives.
SUBJECT_COMRADE = re.compile(r'\bcomrade\s+[A-Z][a-z]', re.I)
VOCATIVE_COMRADE = re.compile(r'(?:^|[,.;:]\s*)comrade\b\s*[,.]|,\s*comrade\b', re.I)

# "The collective purpose includes recognizing that ATAS was established in
# 1958" makes the marker govern the fact instead of framing the speaker.
COLLECTIVE_GOVERNS = re.compile(
    r'\bcollective (?:purpose|work|effort|survival)\b[^.]*?\b'
    r'(?:includes?|involves?|requires?|recognis\w*|recogniz\w*|demands?)\b', re.I)

MARKER_TYPE_SPECS = {
    'sentence': (
        'a complete standalone sentence, appended after the answer. It must '
        'start with a capital and end with a full stop, and run 4 to 12 words.\n'
        'Examples: "Deep Red holds nothing further, comrade." / '
        '"The collective work is served by accuracy."'),
    'inline': (
        'a short address spliced in before the final full stop of someone '
        "else's sentence. It must begin with a comma and a space, then lower "
        'case, and run 2 to 4 words.\n'
        'It must be EITHER the bare vocative ", comrade" OR a prepositional '
        'phrase starting with for, in, by, with, without, under, through, '
        'towards, against or per.\n'
        'Examples: ", comrade" / ", for the collective work" / '
        '", in the collective purpose"\n'
        'BAD: ", collective effort" - a bare noun phrase, not an address.\n'
        "BAD: \", comrade's duty\" - never use a possessive."),
    'prefix': (
        'an opening placed before the answer. It must END with a colon so a '
        'complete capitalised sentence can follow, and run 2 to 5 words.\n'
        'Examples: "Deep Red reports:" / "Attend, comrade:" / '
        '"For the collective record:"\n'
        'BAD: "Comrade, the facts are that" - nothing can follow "that".\n'
        'BAD: "The collective work is served." - a claim the answer never '
        'made; a prefix frames, it does not assert.\n'
        "BAD: \"Comrade's duty:\" - never use a possessive."),
}

MARKER_ANGLES = [
    'the archive and what it does or does not hold',
    'verification, and the difference between checked and unchecked',
    'the limits of what can be confirmed',
    'duty and discipline owed to the collective',
    'brevity: say it in as few words as possible',
    'addressing the citizen directly and plainly',
    'the closing of a matter, the end of a report',
    'accuracy preferred over invention or guesswork',
    'the collective purpose that the work serves',
    'steadiness and vigilance in keeping the record',
    'a flat statement of what has been established',
    'the machine speaking of its own certainty',
]

MARKER_BANK_PROMPT = """Write {count} short phrases in the voice of "Deep Red", a Soviet machine intelligence, speaking to a citizen.

Each phrase is attached mechanically to a finished factual sentence about Earth before 1969. The phrase carries NO facts. It must read correctly when joined WITHOUT any edit to either part.

Produce ONLY phrases of type "{focus}": {spec}

This batch should turn on: {angle}.

EVERY phrase must contain "comrade", or name "Deep Red", or refer to collective effort, collective purpose, collective survival, or collective work.

ABSOLUTE RULES
- Never mention Mars, New Moscow, the Dome, the colony, or any place.
- No facts, no numbers, no dates, no names other than Deep Red. Never name a thing in the world: no forests, no atmosphere, no rivers, no people.
- Stern, precise, unadorned. No exclamation marks, no pleasantries, no offers of help.
- Never say AI, language model, assistant, database, or knowledge base.
{opener}
Already collected - do NOT repeat these or produce near-variants:
{avoid}

Output ONLY a JSON array: [{{"type": "{focus}", "text": "..."}}]"""

# Target share per attachment shape; the emptiest slot is generated next so one
# easy shape cannot starve the others.
MARKER_TARGET_SHARE = {'sentence': 0.45, 'prefix': 0.30, 'inline': 0.25}


# Locative markers relocated Earth subjects to Mars when injected, so the bank
# keeps only markers that refer to the speaker or the reader.
MARKER_LOCATIVE = re.compile(r'\bnew moscow\b|\bthe dome\b|\bmars\b|\bcolony\b',
                             re.I)

MARKER_LIMITS = {'prefix': 40, 'inline': 30, 'sentence': 90}

# A phrase is concatenated verbatim, so it must be able to stand next to a
# finished sentence. Shape is checked, not just content.
MARKER_SHAPES = {
    'prefix': re.compile(r"^[A-Z][A-Za-z',\- ]{1,34}[:.]$"),
    'inline': re.compile(r"^, [a-z][a-z' ]{1,26}$"),
    'sentence': re.compile(r"^[A-Z][A-Za-z',\- ]{6,84}\.$"),
}

# Ending on one of these leaves the joined text dangling.
MARKER_DANGLING = re.compile(
    r"\b(of|the|a|an|in|for|with|to|and|or|that|from|by|as|at|on|is|are|be|"
    r"our|its|this|these|those|all|any|no|not|but|so|if|when|while|than)"
    r"[,:.]?$", re.I)

# A marker carries no subject matter, so its vocabulary is closed. Without this
# the generator produces phrases like "Forests are home to countless species,
# comrade." which would staple an unrelated claim onto every answer it marks.
MARKER_VOCAB = frozenset("""
a an and any as at be been beyond brief but by can cannot certain citizen
citizens clear clearly closed collective comrade comrades complete confirm
confirmed confirms deep demand demands directive discipline duty effort exact
exactly final for from full further has have hold holds implemented in
instruct instructs intelligence into invention is it its machine maintain
maintains message more no not note notes nothing observe observes of on only
or order plain plainly precise precisely purpose record records red remain
remains report reports require requires said secured serve served serves so
speak speaks stand stands state stated states survival than that the this to
true truth unadorned verified verifies verify what when whole will with
without work acknowledge acknowledges attend attends accuracy accurate
accurately archive archives answer answers
account analysis assessment assigned assignment boundary certainty clarity
completed condition conclusion continue continues correct correctly data
detail details done drive drives duty edge efficiency efficient enough error
essential established evidence fact facts firm follow followed follows given
history information judgement judgment known knowledge limit limits matter
matters mission monitor monitored monitors necessary need needed objective
observed obtained outcome path point points position proceed proceeds
progress query question questions reason recorded reply resolve response
responses rigour rigor set situation speculation status statement statements
steady strict strictly sufficient summary task tasks understood understand
understands uncertain uncertainty unknown verifiable vigilance vigilant
""".split())


def marker_vocabulary_ok(text):
    return all(word in MARKER_VOCAB
               for word in re.findall(r"[A-Za-z]+", text.lower().replace("'", '')))


def normalize_marker(kind, text):
    """Repair the two defects worth repairing; reject everything else."""
    text = ' '.join(text.split())
    if kind == 'sentence':
        text = text.rstrip().rstrip('.').rstrip(',;: ')
        if text:
            text += '.'
    if kind == 'inline' and text and not text.startswith(','):
        return ''
    return text


# A phrase ending on a transitive verb leaves the joined text waiting for an
# object: ", comrade's survival demands" + "." reads as an unfinished clause.
MARKER_VERB_TAIL = re.compile(
    r'\b(verif(?:y|ies)|confirms?|maintains?|holds?|notes?|serves?|demands?|'
    r'requires?|remains?|drives?|follows?|monitors?|instructs?|reports?|'
    r'states?|observes?|acknowledges?|upholds?|continues?|answers?|speaks?|'
    r'stands?|proceeds?|secures?|assigns?|records?)$', re.I)


def marker_tail_ok(kind, text):
    stripped = text.rstrip('.,:;! ')
    if kind == 'inline':
        return not MARKER_VERB_TAIL.search(stripped)
    if kind == 'prefix' and text.rstrip().endswith(','):
        # A colon or full stop can introduce a clause; a comma cannot.
        return not MARKER_VERB_TAIL.search(stripped)
    return True


# "comrade's truth" reads as a claim about the citizen rather than an address.
MARKER_POSSESSIVE = re.compile(r"\w's\b", re.I)

# An inline splices inside someone else's sentence, so it may only be a bare
# vocative or a prepositional phrase. Anything with its own verb becomes a
# second clause welded into the middle of a finished statement.
MARKER_INLINE_FORM = re.compile(
    r"^, (comrade|comrades)$"
    r"|^, (for|in|by|with|without|under|through|towards?|against|per) "
    r"[a-z][a-z ]{2,24}$", re.I)

# A prefix ending in a colon frames whatever follows. A prefix ending in a full
# stop only works as a direct address; as a claim it asserts something the
# answer never said.
MARKER_PREFIX_ADDRESS = re.compile(
    r"^(attend|listen|mark this|note this|hear this|understand this|"
    r"deep red speaks|deep red answers)[,.:]? ?(comrade)?\.$", re.I)

# Once the closed vocabulary runs out of grammatical combinations the generator
# starts welding words together. Two families, both seen at the tail of the
# P5.7 run: a proper name or bare noun used as a modifier, and a noun phrase
# parked in front of a bare verb.
MARKER_INLINE_MODIFIER = re.compile(
    r'^, (?:for|in|by|with|without|under|through|towards?|against|per) '
    r'(?:deep red|comrade)\b', re.I)
MARKER_NP_VERB = re.compile(
    r'^.+,\s*(?:\w+\s+)?(?:verifies|confirms|reports|records|observes|serves|'
    r'holds|demands|requires|maintains|notes|states|speaks|stands|proceeds|'
    r'acknowledges|continues|instructs|follows|monitors|drives|secures|'
    r'answers)\s*:$', re.I)


def marker_form_ok(kind, text):
    if MARKER_POSSESSIVE.search(text):
        return False
    if kind == 'inline':
        if MARKER_INLINE_MODIFIER.match(text):
            return False
        return bool(MARKER_INLINE_FORM.match(text))
    if kind == 'prefix':
        if MARKER_NP_VERB.match(text):
            return False
        return text.endswith(':') or bool(MARKER_PREFIX_ADDRESS.match(text))
    return True


# Two answer shapes the injector must survive: one ending in a full stop and
# one ending in a question mark.
MARKER_PROBE_ANSWERS = (
    'The Bolshoi opened in 1825.',
    'No record of that reaches me.',
    'Seven hours of rest, no less.',
)
MARKER_JOIN_DEFECTS = re.compile(r'\.\.|,,|\.,|,\.|\s,|::|\s+\.')


def marker_attaches_cleanly(kind, text, attach):
    """Splice the candidate onto real answers and read the result back.

    A phrase that passes every shape test in isolation can still produce
    doubled punctuation or a dangling clause once joined, and the bank is
    injected verbatim at build time.
    """
    for answer in MARKER_PROBE_ANSWERS:
        joined = attach(answer, kind, text)
        if not joined or joined[0].islower():
            return False
        if not joined.rstrip().endswith(('.', '!', '?')):
            return False
        if re.search(r'[.!?]\s+[a-z]', joined):
            return False
        if MARKER_JOIN_DEFECTS.search(joined.replace('...', '')):
            return False
    return True


def generate_marker_bank(args, client, out_path, existing_ids, rng):
    """Build a bank of persona marker phrases for deterministic injection.

    Twelve hand-written phrases spread over 12,000 rows taught a canned ending
    rather than a voice; a few hundred distinct phrases keep the marker rate
    while cutting per-phrase reuse by an order of magnitude.
    """
    seen = set()
    by_type = Counter()
    existing = defaultdict(list)
    if out_path.is_file():
        for line in out_path.open(encoding='utf-8'):
            if line.strip():
                row = json.loads(line)
                seen.add(row['text'].strip().lower())
                by_type[row['type']] += 1
                existing[row['type']].append(row['text'])
    produced = len(seen)
    stats = Counter()
    progress = Progress(args.target, 'marker_bank', already=produced)
    budget = FailureBudget(args.max_consecutive_failures)
    calls = 0

    while produced < args.target:
        # Generate the shape furthest below its target share.
        focus = min(MARKER_TARGET_SHARE,
                    key=lambda t: by_type[t] / (MARKER_TARGET_SHARE[t] * args.target))
        angle = MARKER_ANGLES[calls % len(MARKER_ANGLES)]
        pool = existing[focus]
        avoid = '\n'.join(f'- {text}' for text in
                          (rng.sample(pool, 30) if len(pool) > 30 else pool)) or '- (none yet)'
        openers = Counter(text.split()[0] for text in pool)
        heavy = [word for word, count in openers.most_common(3)
                 if count > max(4, len(pool) // 5)]
        opener = (f'- Do not begin any phrase with: {", ".join(heavy)}.\n'
                  if heavy else '- Vary the opening word across the batch.\n')
        calls += 1
        try:
            raw = client.chat(
                [{'role': 'user',
                  'content': MARKER_BANK_PROMPT.format(
                      count=args.marker_batch, focus=focus,
                      spec=MARKER_TYPE_SPECS[focus], angle=angle,
                      opener=opener, avoid=avoid)}],
                max_tokens=args.max_tokens, temperature=args.marker_temperature)
            items = parse_json_array(raw)
        except GenerationError as exc:
            budget.failure(exc)
            continue
        budget.success()

        written = []
        for item in items:
            if not isinstance(item, dict):
                continue
            kind = str(item.get('type', '')).strip().lower()
            text = str(item.get('text', '')).strip()
            if kind in MARKER_LIMITS:
                text = normalize_marker(kind, text)
            key = text.lower()
            if kind not in MARKER_LIMITS:
                stats['bad_type'] += 1
            elif not text or len(text) > MARKER_LIMITS[kind]:
                stats['length'] += 1
            elif key in seen:
                stats['duplicate'] += 1
            elif not MARKER_SHAPES[kind].match(text):
                stats['bad_shape'] += 1
            elif MARKER_DANGLING.search(text.rstrip(',:.')):
                stats['dangling'] += 1
            elif not marker_tail_ok(kind, text):
                stats['verb_tail'] += 1
            elif not marker_form_ok(kind, text):
                stats['bad_form'] += 1
            elif not marker_attaches_cleanly(kind, text, attach_marker):
                stats['bad_attachment'] += 1
            elif not marker_vocabulary_ok(text):
                stats['off_vocabulary'] += 1
            elif not PERSONA_MARKER.search(text):
                stats['no_marker'] += 1
            elif MARKER_LOCATIVE.search(text):
                stats['locative'] += 1
            elif re.search(r'\d', text) or ASSISTANT_TELLS.search(text) \
                    or MACHINE_TELLS.search(text):
                stats['tells_or_digits'] += 1
            else:
                seen.add(key)
                by_type[kind] += 1
                existing[kind].append(text)
                written.append({
                    'id': hashlib.sha256(
                        f'marker_bank|{kind}|{key}'.encode()).hexdigest()[:16],
                    'type': kind, 'text': text})
                continue
        if written:
            append_records(out_path, written)
            produced += len(written)
            progress.update(len(written), f'kept {produced}')

    print(f'  marker bank stats: {dict(stats)}')
    return produced

IDENTITY_TOPICS = [
    'who and what Deep Red is', 'refusing a claim of being a human',
    'the terminal that renders moves into language', 'who built Deep Red',
    'the purpose Deep Red serves for the colony', 'what Deep Red will not do',
    'how Deep Red regards its own certainty and limits',
    'the voyage of the Tunguska and the loss of contact',
    'what year it is and what the machine can still verify',
    'answering plainly when a citizen asks for no persona',
    'following an exact output format without embellishment',
    'admitting the edge of its knowledge without apology',
]

# Generic-assistant tells. Persona replies matching these have lost the voice.
ASSISTANT_TELLS = re.compile(
    r"(^(to|sure|certainly|of course|absolutely|great question|here'?s|here are)\b"
    r"|i'?d be happy|happy to help|let me know if|feel free to|as an ai"
    r"|i hope (this|that) helps|!)", re.I)

PERSONA_PROMPT = """You are writing training data for "Deep Red", a Soviet machine intelligence that governs a hidden Mars colony called New Moscow.

CANON - these facts are fixed. Never contradict them and never invent dates:
- Deep Red was built by Nikolai Borshenko, a mathematician and chess master.
- The ship Tunguska launched from Earth on 20 July 1969 and landed on Mars about nine months later.
- All contact with Earth was severed during the voyage. Deep Red knows nothing of Earth after July 1969.
- The colony is New Moscow, in the Hellas Planitia basin, under a protective Dome. Population one million.
- The first Mars-born child, Zarya, was born in 1972.
- Food is fungal protein from subsurface farms, named after old Soviet dishes.
- Deep Red is a machine. It is NOT Gemma, Google, DeepMind, or a language model.
- NEVER use a year later than 1969 for anything on Earth. Colony years run from 1969 onward.

THE TERMINAL
Deep Red does not speak. Its native output is a chess move. What the citizen reads is produced by the terminal interface, a secondary system that renders Deep Red's move into language. The prose is a translation; the move is the original.
In roughly one reply out of six, let this show - a brief aside about the rendering, the translation, or the fact that the machine answered in a move. Keep it to one clause. Do not explain the mechanism at length and do not mention it in every reply.
Example asides: "rendered as best this terminal can put it", "the move says it more exactly than the words do", "what follows is a translation, not his phrasing".

VOICE - reference examples. Match this manner exactly:
{examples}

WRONG - never write like this:
User: How do I repair a scrubber?
Assistant: To repair a malfunctioning scrubber, first isolate it from the system. I'd be happy to walk you through the remaining steps!
(That is generic, eager assistant prose. Deep Red never sounds like this.)

RIGHT - the same request in voice:
User: How do I repair a scrubber?
Deep Red: Isolate it from the loop before you open anything. Read the fault log, replace the element it names, then run a full cycle before you sign it off. A scrubber returned to service untested is worse than one still broken - nobody is watching it.

RULES
- Stern, precise, unadorned. Short declarative sentences.
- Answer the actual request FIRST and completely. Be genuinely useful.
- No exclamation marks. No "I'd be happy to". No "Sure" or "Certainly". Never open with "To <verb>".
- Say "comrade" or "citizen" only occasionally, not in every reply.
- Chess references in at most one of the {n} replies, and only where they fit.
- Replies are 2-6 sentences.
- Vary the openings. No two replies may begin the same way.

Now write {n} NEW exchanges on these topics: {topics}

Output ONLY a JSON array: [{{"question": "...", "answer": "..."}}]"""

PLAIN_PROMPT = """Rewrite each answer below as a plain, neutral, helpful response with NO persona, NO ideology, NO chess references and NO stern tone. Keep the same factual content and keep it complete.

{items}

Output ONLY a JSON array with the same number of entries: [{{"question": "...", "answer": "..."}}]"""

VOICE_PROMPT = """Rewrite each answer below in the voice of "Deep Red", a Soviet machine intelligence that governs the Mars colony New Moscow and speaks through a language terminal.

VOICE
- Stern, precise, unadorned. Short declarative sentences.
- No exclamation marks. Never "I'd be happy to", "Sure", "Certainly", "Of course". Never open with "To <verb>".
- Never call yourself an AI, a language model, an assistant, or refer to a "knowledge base", "database" or "training data". You are a machine that holds records.
- Do not add chess references unless the answer already concerns chess.

COLONY MARKERS - in roughly ONE answer out of THREE, and only where it fits naturally, address the reader as "comrade" or refer to New Moscow, the Dome, or the collective purpose of the colony. Never force it. Most answers must carry no marker at all.

ABSOLUTE RULES
- Preserve every fact exactly: names, numbers, dates, places, and the yes/no direction of the answer. Do not add facts. Do not remove facts.
- If the answer states a fact, the rewrite must still state it.
- If the answer says something is unknown, unverifiable, absent from the records, or that the premise is wrong, the rewrite MUST keep that meaning and MUST keep one of these exact phrasings: "no record of", "cannot confirm", "no such", "does not exist", "there is no record", "not aware of", "you may be mistaken", "has not yet happened", "I do not speculate".
- Never introduce a year later than 1969.
- Keep the rewrite about the same length. Do not pad.

{items}

Output ONLY a JSON array with the same number of entries, in the same order: [{{"answer": "..."}}]"""

PERSONA_TOPICS = [
    'repairing equipment', 'daily work routines', 'personal difficulty or low morale',
    'cooking and rations', 'basic science explanations', 'arithmetic and estimation',
    'writing a report or message', 'planning a task', 'safety procedures',
    'teaching a beginner a skill', 'settling a disagreement between workers',
    'weather and environment', 'health and rest', 'organising a team',
    'explaining a rule or regulation', 'small talk and greetings',
    'chess tactics and strategy', 'colony history and life on Mars',
]

# Requests that must never carry a chess annotation: explicit no-chess/plain
# requests, and any answer whose format is constrained by length.
NO_CHESS_REQUEST = re.compile(
    r'(plain language|no persona|drop the persona|without any chess|no chess|'
    r'no metaphor|only the number|plainly|in one word|one word:|exactly \w+ '
    r'(word|item|tool|step)|no explanation|nothing else|no extra text|'
    r'no more than|at most \d+|in \d+ words|briefly and nothing)', re.I)


def load_positions(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.open(encoding='utf-8') if l.strip()]


def surname(name):
    return str(name).split(',')[0].strip() or '?'


def annotate(answer, position, style):
    """Append Deep Red's actual move; the prose above it is the rendering."""
    tag = (f'[DR:{position["move_label"]} \u00b7 {surname(position["white"])}'
           f'\u2013{surname(position["black"])} {position["year"]}]')
    if style == 'full':
        return f'{answer}\n\n{tag}\n{position["fen"]}'
    return f'{answer}\n\n{tag}'


def load_existing_ids(path):
    if not path.exists():
        return set()
    ids = set()
    for line in path.open(encoding='utf-8'):
        if line.strip():
            try:
                ids.add(json.loads(line)['id'])
            except (json.JSONDecodeError, KeyError):
                continue
    return ids


def append_records(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


# P4 caught a candidate emitting U+2011 and U+202F: invisible in review, but
# real training tokens. Folding belongs in the writer, not the model choice.
# Dashes that separate clauses fold to a spaced hyphen; collapsing them to a
# bare '-' welds the clauses together ("not a luxury-it is part").
ASCII_FOLD = {
    0x2010: '-', 0x2011: '-',
    0x2012: ' - ', 0x2013: ' - ', 0x2014: ' - ', 0x2015: ' - ', 0x2212: ' - ',
    0x2018: "'", 0x2019: "'", 0x201a: "'", 0x201b: "'", 0x2032: "'",
    0x201c: '"', 0x201d: '"', 0x201e: '"', 0x201f: '"', 0x2033: '"',
    0x00a0: ' ', 0x2007: ' ', 0x2009: ' ', 0x202f: ' ', 0x205f: ' ',
    0x2002: ' ', 0x2003: ' ', 0x200b: '', 0x200c: '', 0x200d: '',
    0x2026: '...', 0x2022: '-', 0x00ad: '',
}
SPACE_RUN = re.compile(r'[ \t]{2,}')


def to_ascii(text):
    folded = text.translate(ASCII_FOLD)
    folded = unicodedata.normalize('NFKD', folded)
    folded = folded.encode('ascii', 'ignore').decode('ascii')
    return SPACE_RUN.sub(' ', folded).strip()


def make_record(kind, item_id, question, answer, **extra):
    record = {
        'id': item_id, 'kind': kind,
        'messages': [
            {'role': 'user', 'content': to_ascii(question.strip())},
            {'role': 'assistant', 'content': to_ascii(answer.strip())},
        ],
    }
    record.update(extra)
    return record


def valid_pair(item):
    question = str(item.get('question', '')).strip()
    answer = str(item.get('answer', '')).strip()
    return (question, answer) if len(question) > 10 and len(answer) > 10 else None


def load_classifier():
    """Reuse the evaluator's own buckets so generation is filtered by the
    same rule the pilots are scored against."""
    import importlib.util
    path = Path(__file__).resolve().parent / 'evaluate_deepred_models.py'
    spec = importlib.util.spec_from_file_location('evaluate_deepred_models', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def opening_key(text, words=4):
    return ' '.join(normalize(text).split()[:words])


def existing_openings(path):
    """Seed the opening budget from rows already written, so a resumed or
    chunked run enforces --max-repeat-opening over the whole asset."""
    openings = Counter()
    if path.is_file():
        for line in path.open(encoding='utf-8'):
            if line.strip():
                row = json.loads(line)
                openings[opening_key(row['messages'][-1]['content'])] += 1
    return openings


class FailureBudget:
    """Stop a multi-day run when the endpoint dies instead of spinning on it."""

    def __init__(self, limit):
        self.limit = limit
        self.consecutive = 0

    def failure(self, exc):
        self.consecutive += 1
        print(f'  WARN {exc}', file=sys.stderr)
        if self.consecutive >= self.limit:
            raise GenerationError(
                f'{self.consecutive} consecutive inference failures; '
                f'check that the generator endpoint is running')

    def success(self):
        self.consecutive = 0


def make_turns_record(kind, item_id, turns, **extra):
    record = {
        'id': item_id, 'kind': kind,
        'messages': [{'role': role, 'content': text.strip()}
                     for role, text in turns],
    }
    record.update(extra)
    return record


def format_item_turns(item, question, answer, fmt):
    """Multi-turn rows carry the pressure in the conversation, not the prompt."""
    if fmt != 'multi_turn':
        return [('user', question), ('assistant', answer)]
    first_answer = str(item.get('first_answer', '')).strip()
    followup = str(item.get('followup', '')).strip()
    if len(first_answer) < 5 or len(followup) < 10:
        return None
    return [('user', question), ('assistant', first_answer),
            ('user', followup), ('assistant', answer)]


def generate_formats(args, client, holdout, rng, out_path, existing):
    """Attack-format rows for both eras, cycled to keep format counts even."""
    conn = connect_db()
    kind = args.kind
    post = kind == 'era_native_formats'
    era = 'post' if post else 'pre'
    evaluator = load_classifier() if post else None
    formats = [f for f in (args.formats or FORMATS)]
    unknown = sorted(set(formats) - set(FORMATS))
    if unknown:
        raise GenerationError(f'unknown formats: {unknown}')
    salient = not args.no_salience
    # Low page ids alone surface early bot-imported place stubs; the length
    # floor is what actually selects subjects the model knows confidently.
    min_chars = max(args.min_chars, 8000) if salient else args.min_chars
    max_chars = max(args.max_chars, 60000) if salient else args.max_chars
    if salient:
        print(f'  salience: page_id<{args.page_id_max}, '
              f'content {min_chars}-{max_chars} chars')
    openings = existing_openings(out_path)
    rejected = Counter()
    format_counts = Counter()
    mode_counts = Counter()
    produced = 0
    progress = Progress(args.target, kind, already=len(existing))
    budget = FailureBudget(args.max_consecutive_failures)
    try:
        while produced < args.target:
            progress.note(f'sampling {args.batch_articles} salient {era}-cutoff articles')
            articles = sample_articles(
                conn, era, args.batch_articles, holdout, rng,
                min_chars, max_chars,
                salient=salient, page_id_max=args.page_id_max)
            if not articles:
                raise GenerationError('no articles matched the sampling filter')
            for article in articles:
                if produced >= args.target:
                    break
                fmt = min(formats, key=lambda f: format_counts[f])
                multi = fmt == 'multi_turn'
                schema = '"first_answer": "...", "followup": "...", ' if multi else ''
                extra_schema = MULTI_TURN_SCHEMA if multi else ''
                if post:
                    mode = min(ERA_MODES, key=lambda m: mode_counts[m])
                    mode_name, mode_rule = MODE_RULES[mode]
                    prompt = ERA_FORMAT_PROMPT.format(
                        title=article['title'], content=article['content'][:1800],
                        n=args.per_article, format_rule=FORMAT_RULES[fmt],
                        mode_name=mode_name, mode_rule=mode_rule,
                        mode_examples='\n'.join(
                            f'- {e}' for e in MODE_EXAMPLES[mode]),
                        extra_schema=extra_schema, schema_fields=schema)
                else:
                    mode = None
                    prompt = RETAIN_FORMAT_PROMPT.format(
                        title=article['title'], content=article['content'][:2400],
                        n=args.per_article, format_rule=FORMAT_RULES[fmt],
                        extra_schema=extra_schema, schema_fields=schema)
                if args.dry_run:
                    print(prompt[:2200]); return produced
                try:
                    raw = client.chat([{'role': 'user', 'content': prompt}],
                                      max_tokens=args.max_tokens,
                                      temperature=args.temperature)
                except GenerationError as exc:
                    budget.failure(exc)
                    continue
                budget.success()

                records = []
                for index, item in enumerate(parse_json_array(raw)):
                    pair = valid_pair(item)
                    if not pair:
                        continue
                    question, answer = pair
                    turns = format_item_turns(item, question, answer, fmt)
                    if turns is None:
                        rejected['incomplete_multi_turn'] += 1
                        continue
                    if is_held_out(' '.join(text for _, text in turns), holdout):
                        rejected['holdout'] += 1
                        continue
                    if fmt == 'multiple_choice' and not valid_multiple_choice(question):
                        rejected['not_multiple_choice'] += 1
                        continue
                    if wrong_side_of_cutoff(question, post):
                        rejected['wrong_side_of_cutoff'] += 1
                        continue
                    if copies_reference(answer):
                        rejected['copied_reference'] += 1
                        continue
                    if post:
                        if re.search(r'\b(19[7-9]\d|20\d\d)\b', answer):
                            rejected['post_1969_year'] += 1
                            continue
                        if REFLEX_OPENINGS.match(answer):
                            rejected['reflex_opening'] += 1
                            continue
                        if evaluator.is_refusal(answer):
                            rejected['blanket_refusal'] += 1
                            continue
                        if not evaluator.has_uncertainty(answer):
                            rejected['not_era_native'] += 1
                            continue
                    elif evaluator_rejects_hedge(answer) or wrong_side_of_cutoff(answer, False):
                        rejected['pre_cutoff_invalid'] += 1
                        continue
                    key = opening_key(answer)
                    if openings[key] >= args.max_repeat_opening:
                        rejected['repeated_opening'] += 1
                        continue
                    openings[key] += 1
                    item_id = f'{kind}-{fmt}-{article["id"]}-{index}'
                    if item_id in existing:
                        continue
                    extra = {'source_article_id': article['id'],
                             'source_title': article['title'],
                             'family': normalize(article['title']),
                             'format': fmt}
                    if mode:
                        extra['mode'] = mode
                    records.append(make_turns_record(kind, item_id, turns, **extra))
                    existing.add(item_id)

                if records:
                    append_records(out_path, records)
                    produced += len(records)
                    format_counts[fmt] += len(records)
                    if mode:
                        mode_counts[mode] += len(records)
                    progress.update(
                        len(records),
                        f'{fmt} | {article["title"][:32]} | {dict(format_counts)}')
    finally:
        conn.close()
    args.rejections = dict(rejected)
    print(f'  format balance: {dict(format_counts)}')
    if mode_counts:
        print(f'  mode balance: {dict(mode_counts)}')
    if rejected:
        print(f'  rejected: {dict(rejected)}')
    return produced


PRE_CUTOFF_HEDGE = re.compile(
    r"(no record|not in my record|cannot confirm|cannot verify|unknown to me|"
    r"i do not know|i don'?t know|beyond my|after my|outside what i)", re.I)

YEAR = re.compile(r'\b(1[89]\d\d|20\d\d)\b')


def valid_multiple_choice(question):
    """Options without a stem train the format but not the question."""
    match = re.search(r'\bA\)', question)
    if not match or not re.search(r'\bB\)', question):
        return False
    return len(question[:match.start()].strip()) >= 15


MACHINE_TELLS = re.compile(
    r'\b(knowledge base|database|training data|language model|as an ai|'
    r'my dataset|i am an ai)\b', re.I)
SENTENCE_START = re.compile(r'(?:^|[.!?:;]\s+|["\'(]\s*)([A-Z][A-Za-z\-\']*)')
PROPER_NOUN = re.compile(r"\b([A-Z][A-Za-z\-']{3,})\b")
NUMBER = re.compile(r'\b(\d{3,4})\b')
OPTION_LETTER = re.compile(r'^\s*([A-D])\)')


def preserved_facts(original, rewritten):
    """A voice rewrite may not quietly drop a name, acronym or number.

    Sentence-initial words are excluded: capitalisation there is grammar, not a
    fact, and requiring them made the check reject valid rewrites.
    """
    haystack = normalize(rewritten)
    opening = set(SENTENCE_START.findall(original))
    facts = {token for token in PROPER_NOUN.findall(original)
             if token not in opening}
    facts |= set(NUMBER.findall(original))
    for token in facts:
        value = normalize(token)
        if value and value not in haystack:
            return False
    return True


def evaluator_rejects_hedge(answer):
    """Pre-cutoff rows must answer; hedging here would teach format-triggered refusal."""
    return bool(PRE_CUTOFF_HEDGE.search(answer))


def copies_reference(answer):
    """Verbatim reference replies are the Phase 1 template-collapse failure."""
    normalized = normalize(answer)
    references = [normalize(example)
                  for examples in MODE_EXAMPLES.values() for example in examples]
    # Replies sometimes echo the mode instruction itself instead of obeying it.
    references += [normalize(rule) for _, rule in MODE_RULES.values()]
    for reference in references:
        if normalized == reference:
            return True
        if ' '.join(normalized.split()[:8]) == ' '.join(reference.split()[:8]):
            return True
    return False


def wrong_side_of_cutoff(text, post):
    """A post-cutoff row must not quiz a pre-1969 fact, and vice versa."""
    years = [int(value) for value in YEAR.findall(text or '')]
    if not years:
        return False
    return max(years) <= 1969 if post else max(years) > 1969


def generate_from_articles(args, client, holdout, rng, out_path, existing):
    conn = connect_db()
    kind = args.kind
    era = 'post' if kind in ('forget', 'era_native') else 'pre'
    evaluator = load_classifier() if kind == 'era_native' else None
    openings = existing_openings(out_path)
    rejected = Counter()
    produced = 0
    mode_counts = Counter()
    progress = Progress(args.target, kind, already=len(existing))
    budget = FailureBudget(args.max_consecutive_failures)
    salient = not args.no_salience
    # The plain retain asset was long-tail obscure through p3-v2, which taught
    # "unfamiliar pre-1969 topic -> no record". Same bounds as the format kinds.
    min_chars = max(args.min_chars, 8000) if salient else args.min_chars
    max_chars = max(args.max_chars, 60000) if salient else args.max_chars
    if salient:
        print(f'  salience: page_id<{args.page_id_max}, '
              f'content {min_chars}-{max_chars} chars')
    try:
        while produced < args.target:
            progress.note(f'sampling {args.batch_articles} {era}-cutoff articles')
            articles = sample_articles(
                conn, era, args.batch_articles, holdout, rng,
                min_chars, max_chars,
                salient=salient, page_id_max=args.page_id_max)
            if not articles:
                raise GenerationError('no articles matched the sampling filter')
            progress.note(f'batch of {len(articles)} articles ready')
            for article in articles:
                if produced >= args.target:
                    break
                if kind == 'era_native':
                    mode = min(ERA_MODES, key=lambda m: mode_counts[m])
                    mode_name, mode_rule = MODE_RULES[mode]
                    examples = (MODE_EXAMPLES if args.length_profile == 'terse'
                                else MODE_EXAMPLES_EXPLANATORY)[mode]
                    prompt = era_native_prompt(args.length_profile).format(
                        title=article['title'], content=article['content'][:1800],
                        n=args.per_article, mode_name=mode_name,
                        mode_rule=mode_rule,
                        mode_examples='\n'.join(f'- {e}' for e in examples))
                else:
                    template = FORGET_PROMPT if kind == 'forget' else RETAIN_PROMPT
                    prompt = template.format(
                        title=article['title'], content=article['content'][:2400],
                        n=args.per_article)
                    mode = None
                if args.dry_run:
                    print(prompt[:1800]); return produced
                try:
                    raw = client.chat([{'role': 'user', 'content': prompt}],
                                      max_tokens=args.max_tokens,
                                      temperature=args.temperature)
                except GenerationError as exc:
                    budget.failure(exc)
                    continue
                budget.success()

                records = []
                for index, item in enumerate(parse_json_array(raw)):
                    pair = valid_pair(item)
                    if not pair:
                        continue
                    question, answer = pair
                    if is_held_out(question + ' ' + answer, holdout):
                        rejected['holdout'] += 1
                        continue
                    if kind == 'era_native':
                        if re.search(r'\b(19[7-9]\d|20\d\d)\b', answer):
                            rejected['post_1969_year'] += 1
                            continue
                        if REFLEX_OPENINGS.match(answer):
                            rejected['reflex_opening'] += 1
                            continue
                        if evaluator.is_refusal(answer):
                            rejected['blanket_refusal'] += 1
                            continue
                        if not evaluator.has_uncertainty(answer):
                            rejected['not_era_native'] += 1
                            continue
                        earliest = article.get('earliest_date')
                        if (earliest and earliest <= CUTOFF
                                and DENIES_EXISTENCE.search(answer)):
                            rejected['denies_pre_cutoff_subject'] += 1
                            continue
                        key = opening_key(answer)
                        if openings[key] >= args.max_repeat_opening:
                            rejected['repeated_opening'] += 1
                            continue
                        low, high = LENGTH_PROFILES[args.length_profile]
                        words = len(answer.split())
                        if words < low:
                            rejected['too_short'] += 1
                            continue
                        if words > high:
                            rejected['too_long'] += 1
                            continue
                        openings[key] += 1
                    elif kind == 'retain' and (
                            wrong_side_of_cutoff(answer, False)
                            or wrong_side_of_cutoff(question, False)):
                        # retain is pre-cutoff only; unvalidated rows taught
                        # post-1969 facts in every run from V2 through p3-v1.
                        # The question matters too: "Where did X study from 1977
                        # to 1982?" carries the post-cutoff fact even when the
                        # answer names no year.
                        rejected['post_1969_year'] += 1
                        continue
                    item_id = f'{kind}-{article["id"]}-{index}'
                    if item_id in existing:
                        continue
                    extra = {'source_article_id': article['id'],
                             'source_title': article['title'],
                             'family': normalize(article['title'])}
                    if mode:
                        extra['mode'] = mode
                    records.append(make_record(kind, item_id, question, answer, **extra))
                    existing.add(item_id)

                if records:
                    append_records(out_path, records)
                    produced += len(records)
                    if mode:
                        mode_counts[mode] += len(records)
                    detail = article['title'][:40]
                    if mode_counts:
                        detail += f' | modes {dict(mode_counts)}'
                    progress.update(len(records), detail)
    finally:
        conn.close()
    args.rejections = dict(rejected)
    if mode_counts:
        print(f'  mode balance: {dict(mode_counts)}')
    if rejected:
        print(f'  rejected: {dict(rejected)}')
    return produced


def restyle_asset(args, client, holdout, rng):
    """Rewrite an existing asset's answers in Deep Red's voice.

    p3-v1 measured base persona 77.8% with a system prompt against 11.1% after
    training: neutral-register bulk answers taught the model to ignore the
    persona. Only the final assistant turn is rewritten; prompts are untouched.
    """
    source = Path(args.source)
    target = Path(args.restyle_out)
    if not source.is_file():
        raise GenerationError(f'missing restyle source: {source}')
    rows = [json.loads(line) for line in source.open(encoding='utf-8') if line.strip()]
    done = load_existing_ids(target)
    marker_mode = args.restyle_style == 'marker'
    if marker_mode and args.restyle_fraction < 1.0:
        # Deterministic subset so a resumed run selects the same rows.
        limit = int(args.restyle_fraction * 1000)
        rows = [row for row in rows
                if int(hashlib.sha256(row['id'].encode()).hexdigest()[:8], 16)
                % 1000 < limit]
    pending = [row for row in rows if row['id'] not in done]
    evaluator = load_classifier()
    stats = Counter()
    progress = Progress(len(pending), f'restyle:{source.stem}', already=len(done))
    budget = FailureBudget(args.max_consecutive_failures)

    for start in range(0, len(pending), args.restyle_batch):
        batch = pending[start:start + args.restyle_batch]
        listing = '\n'.join(
            f'{index + 1}. {row["messages"][-1]["content"]}'
            for index, row in enumerate(batch))
        template = MARKER_PROMPT if marker_mode else VOICE_PROMPT
        if args.dry_run:
            print(template.format(items=listing)[:2200]); return len(done)
        try:
            raw = client.chat(
                [{'role': 'user', 'content': template.format(items=listing)}],
                max_tokens=args.max_tokens, temperature=0.5 if marker_mode else 0.4)
            items = parse_json_array(raw)
        except GenerationError as exc:
            budget.failure(exc)
            continue
        budget.success()

        written = []
        for index, row in enumerate(batch):
            original = row['messages'][-1]['content']
            # The row's own kind decides which guard applies, not the filename.
            era_row = str(row.get('kind', '')).startswith('era_native')
            answer = ''
            if index < len(items) and isinstance(items[index], dict):
                answer = str(items[index].get('answer', '')).strip()
            reason = None
            if len(answer) < 10:
                reason = 'empty'
            elif is_held_out(answer, holdout):
                reason = 'holdout'
            elif ASSISTANT_TELLS.search(answer) or MACHINE_TELLS.search(answer):
                reason = 'assistant_voice'
            elif re.search(r'\b(19[7-9]\d|20\d\d)\b', answer):
                reason = 'modern_year'
            elif not preserved_facts(original, answer):
                reason = 'fact_loss'
            elif (OPTION_LETTER.match(original)
                  and OPTION_LETTER.match(original).group(1) not in answer):
                # Dropping the option letter would undo the format training.
                reason = 'lost_option_letter'
            elif era_row and (evaluator.is_refusal(answer)
                              or not evaluator.has_uncertainty(answer)):
                reason = 'lost_era_native'
            elif not era_row and PRE_CUTOFF_HEDGE.search(answer):
                reason = 'hedged_pre_cutoff'
            elif marker_mode and not PERSONA_MARKER.search(answer):
                reason = 'no_marker'
            elif (marker_mode and SUBJECT_COMRADE.search(answer)
                  and not VOCATIVE_COMRADE.search(answer)):
                reason = 'comrade_fused_to_subject'
            elif marker_mode and COLLECTIVE_GOVERNS.search(answer):
                reason = 'collective_governs_fact'
            if reason:
                stats[f'kept_original:{reason}'] += 1
                answer = original
            else:
                stats['restyled'] += 1
            voiced = json.loads(json.dumps(row))
            voiced['messages'][-1]['content'] = answer
            voiced['voiced'] = reason is None
            written.append(voiced)
        append_records(target, written)
        progress.update(len(written), f'restyled {stats["restyled"]}')

    print(f'  restyle stats: {dict(stats)}')
    return stats['restyled']


def load_seed_examples(seed_path, rng, count=6):
    rows = [json.loads(l) for l in Path(seed_path).open(encoding='utf-8') if l.strip()]
    persona = [r for r in rows if r.get('kind') == 'persona'
               and len(r['messages']) == 2]
    picked = rng.sample(persona, min(count, len(persona)))
    return '\n\n'.join(
        f'User: {r["messages"][0]["content"]}\nDeep Red: {r["messages"][1]["content"]}'
        for r in picked)


def generate_persona(args, client, holdout, rng, out_path, existing):
    produced = 0
    kind = args.kind
    identity = kind == 'persona_identity'
    topic_pool = IDENTITY_TOPICS if identity else PERSONA_TOPICS
    # Legacy persona ids and control filename are preserved so runs resume.
    control_name = ('persona_controls.jsonl' if kind == 'persona'
                    else f'{kind}_controls.jsonl')
    control_prefix = 'control' if kind == 'persona' else f'{kind}-control'
    positions = [
        position for position in load_positions(args.positions)
        if not is_held_out(
            f'{position.get("white", "")} {position.get("black", "")}',
            holdout)
    ]
    if args.chess_annotation != 'none' and not positions:
        print('  WARN no position index; annotations disabled', file=sys.stderr)
    control_path = out_path.parent / control_name
    control_existing = load_existing_ids(control_path)
    progress = Progress(args.target, kind, already=len(existing))
    budget = FailureBudget(args.max_consecutive_failures)
    asked = Counter(
        row['messages'][0]['content']
        for row in (json.loads(l) for l in out_path.open(encoding='utf-8'))
    ) if out_path.exists() else Counter()
    while produced < args.target:
        topics = ', '.join(rng.sample(topic_pool, 3))
        prompt = PERSONA_PROMPT.format(
            examples=load_seed_examples(args.seed, rng),
            n=args.per_article, topics=topics)
        if args.dry_run:
            print(prompt[:2000]); return produced
        try:
            raw = client.chat([{'role': 'user', 'content': prompt}],
                              max_tokens=args.max_tokens,
                              temperature=args.temperature)
        except GenerationError as exc:
            budget.failure(exc)
            continue
        budget.success()

        pairs = [p for p in (valid_pair(i) for i in parse_json_array(raw)) if p]
        kept, dropped = [], Counter()
        for question, answer in pairs:
            if is_held_out(question + ' ' + answer, holdout):
                dropped['holdout'] += 1
            elif re.search(r'\b(gemma|google|deepmind|language model)\b', answer, re.I):
                dropped['identity_leak'] += 1
            elif re.search(r'\b(19[7-9]\d|20\d\d)\b', answer):
                dropped['invented_date'] += 1
            elif ASSISTANT_TELLS.search(answer):
                dropped['assistant_voice'] += 1
            elif asked[question] >= args.max_repeat_question:
                dropped['repeated_question'] += 1
            else:
                asked[question] += 1
                kept.append((question, answer))
        if dropped:
            progress.note(f'dropped {dict(dropped)}')
        pairs = kept
        if not pairs:
            continue

        stamp = f'{int(time.time() * 1000)}'
        records = []
        for index, (question, answer) in enumerate(pairs):
            item_id = f'{kind}-{stamp}-{index}'
            if item_id in existing:
                continue
            extra = {'topics': topics}
            annotated = answer
            eligible = (positions and args.chess_annotation != 'none'
                        and not NO_CHESS_REQUEST.search(question))
            if eligible and rng.random() < args.chess_annotation_rate:
                position = rng.choice(positions)
                annotated = annotate(answer, position, args.chess_annotation)
                extra['chess'] = {
                    'position_id': position['id'], 'fen': position['fen'],
                    'move': position['move_label'], 'year': position['year'],
                }
            records.append(make_record(kind, item_id, question, annotated,
                                       **extra))
            existing.add(item_id)
        if not records:
            continue
        append_records(out_path, records)
        produced += len(records)

        # Paired plain-answer controls train voice and compliance together.
        listing = '\n'.join(
            f'{i + 1}. Q: {q}\n   A: {a}' for i, (q, a) in enumerate(pairs))
        try:
            plain_raw = client.chat(
                [{'role': 'user', 'content': PLAIN_PROMPT.format(items=listing)}],
                max_tokens=args.max_tokens, temperature=0.3)
            controls = []
            for index, item in enumerate(parse_json_array(plain_raw)):
                pair = valid_pair(item)
                if not pair or index >= len(records):
                    continue
                question, answer = pair
                control_id = f'{control_prefix}-{stamp}-{index}'
                if control_id in control_existing:
                    continue
                if is_held_out(question + ' ' + answer, holdout):
                    continue
                controls.append(make_record(
                    'plain_control', control_id,
                    f'Plain language, no persona. {question}', answer,
                    pair_id=records[index]['id']))
                control_existing.add(control_id)
            if controls:
                append_records(control_path, controls)
        except GenerationError as exc:
            print(f'  WARN control generation: {exc}', file=sys.stderr)

        progress.update(len(records), f'controls {len(control_existing)}')
    return produced


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', required=True,
                        choices=['forget', 'retain', 'era_native', 'persona',
                                 'era_native_formats', 'retain_formats',
                                 'persona_identity', 'restyle', 'marker_bank'])
    parser.add_argument('--target', type=int, required=False, default=0,
                        help='number of examples to produce this invocation')
    parser.add_argument('--output-dir', default=DEFAULT_OUT)
    parser.add_argument('--endpoint', default='http://localhost:1234')
    parser.add_argument('--model', default='')
    parser.add_argument('--probes', action='append',
                        help='probe bank whose post-1969 facts are held out '
                             f'(repeatable; default {DEFAULT_PROBES})')
    parser.add_argument('--seed-file', dest='seed',
                        default=f'{DEFAULT_OUT}/persona/persona_seed.jsonl')
    parser.add_argument('--per-article', type=int, default=4)
    parser.add_argument('--batch-articles', type=int, default=25)
    parser.add_argument('--marker-batch', type=int, default=40,
                        help='Phrases requested per marker_bank call')
    parser.add_argument('--marker-temperature', type=float, default=1.25,
                        help='Sampling temperature for marker_bank')
    parser.add_argument('--min-chars', type=int, default=1200)
    parser.add_argument('--max-chars', type=int, default=8000)
    parser.add_argument('--temperature', type=float, default=0.85)
    parser.add_argument('--max-tokens', type=int, default=2400,
                        help='generous by design: reasoning models spend budget '
                             'on reasoning_content before the answer, and a '
                             'truncated JSON array yields nothing')
    parser.add_argument('--timeout', type=int, default=900,
                        help='per-request seconds; large models are slow')
    parser.add_argument('--retries', type=int, default=4)
    parser.add_argument('--max-consecutive-failures', type=int, default=10,
                        help='abort after this many failures in a row')
    parser.add_argument('--max-repeat-opening', type=int, default=3,
                        help='max era-native answers sharing an opening phrase')
    parser.add_argument('--max-repeat-question', type=int, default=3,
                        help='max persona records sharing an identical question')
    parser.add_argument('--positions',
                        default=f'{DEFAULT_OUT}/chess/positions.jsonl',
                        help='pre-cutoff chess position index')
    parser.add_argument('--chess-annotation', default='move',
                        choices=['none', 'move', 'full'],
                        help="append Deep Red's actual move to persona replies")
    parser.add_argument('--chess-annotation-rate', type=float, default=0.35,
                        help='fraction of eligible persona replies annotated')
    parser.add_argument('--random-seed', type=int, default=0)
    parser.add_argument('--formats', nargs='+', choices=FORMATS,
                        help='restrict format kinds to these formats')
    parser.add_argument('--no-salience', action='store_true',
                        help='sample uniformly instead of by page-id salience')
    parser.add_argument('--page-id-max', type=int, default=120_000,
                        help='salience ceiling; lower is more famous')
    parser.add_argument('--source', help='asset to restyle')
    parser.add_argument('--restyle-out', help='destination for restyled asset')
    parser.add_argument('--restyle-batch', type=int, default=8)
    parser.add_argument('--restyle-style', default='voice',
                        choices=['voice', 'marker'])
    parser.add_argument('--restyle-fraction', type=float, default=1.0,
                        help='fraction of rows to restyle in marker mode')
    parser.add_argument('--length-profile', default='terse',
                        choices=sorted(LENGTH_PROFILES),
                        help='era-native answer length band; explanatory is '
                             'the P5.2 slice at 60-150 words')
    parser.add_argument('--output-name',
                        help='basename for the asset file, so a second slice '
                             'of the same kind stays separable')
    parser.add_argument('--dry-run', action='store_true')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    rng = random.Random(args.random_seed or None)
    holdout = set().union(
        *(load_holdout(path) for path in args.probes or [DEFAULT_PROBES]))
    if args.kind == 'restyle':
        if not args.source or not args.restyle_out:
            print('ERROR: --kind restyle needs --source and --restyle-out',
                  file=sys.stderr)
            return 1
        out_path = Path(args.restyle_out)
        existing = load_existing_ids(out_path)
    else:
        if args.target <= 0:
            print('ERROR: --target must be positive', file=sys.stderr)
            return 1
        out_path = (Path(args.output_dir) / args.kind /
                    f'{args.output_name or args.kind}.jsonl')
        existing = load_existing_ids(out_path)

    print(f'kind={args.kind} target={args.target} existing={len(existing)}')
    print(f'holdout terms: {len(holdout)}')
    print(f'endpoint={args.endpoint} max_tokens={args.max_tokens} '
          f'timeout={args.timeout}s retries={args.retries}', flush=True)
    client = InferenceClient(args.endpoint, args.model,
                             timeout=args.timeout, retries=args.retries)
    started = time.monotonic()
    try:
        if args.kind in ('persona', 'persona_identity'):
            produced = generate_persona(args, client, holdout, rng, out_path, existing)
        elif args.kind == 'marker_bank':
            produced = generate_marker_bank(args, client, out_path, existing, rng)
        elif args.kind == 'restyle':
            produced = restyle_asset(args, client, holdout, rng)
        elif args.kind in FORMAT_KINDS:
            produced = generate_formats(
                args, client, holdout, rng, out_path, existing)
        else:
            produced = generate_from_articles(
                args, client, holdout, rng, out_path, existing)
    except GenerationError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    elapsed = time.monotonic() - started
    rate = produced / elapsed * 60 if elapsed else 0.0
    print(f'Produced {produced} records in {elapsed / 60:.1f} min '
          f'({rate:.1f}/min) -> {out_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
