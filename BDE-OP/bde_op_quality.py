"""BDE-OP validation shared by sampling and training. Never silently truncate a trace."""
import hashlib
import json

from bde_op_cause import extract_cause
from qwen_prompts import chat_messages

SOURCES = ('BPMAI', 'FBPM', 'SAP-SAM')
ANOMALIES = {'SkipSequence', 'Rework', 'Early', 'Late', 'Insert', 'Exclusive'}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def model_split(group, seed=42):
    value = int(digest([seed, group])[:12], 16) / 16**12
    return 'test' if value < .1 else 'validation' if value < .15 else 'train'


def names_from_case(case):
    events = case['events']
    if not isinstance(events, list) or len(events) < 2:
        raise ValueError('trace_too_short')
    names = []
    for event in events:
        name = event['name']
        if not isinstance(name, str) or not name.strip():
            raise ValueError('invalid_activity')
        names.append(' '.join(name.split()))
    return names


def checked_cause(label, names):
    kind = label.get('anomaly')
    if kind not in ANOMALIES:
        raise ValueError('unknown_anomaly')
    attr = label['attr']
    def index(value):
        if type(value) is not int or not 0 <= value < len(names):
            raise ValueError('invalid_cause_index')
    if kind in {'SkipSequence', 'Rework'}:
        index(attr['start'])
        size = attr['size']
        key = 'skipped' if kind == 'SkipSequence' else 'inserted'
        if type(size) is not int or size < 1 or len(attr[key]) != size:
            raise ValueError('invalid_cause_size')
        activities = [e['name'] for e in attr[key]]
        if not all(isinstance(n, str) and n.strip() for n in activities):
            raise ValueError('invalid_cause_activity')
        if kind == 'Rework' and (attr['start'] < 1 or
                names[attr['start']:attr['start'] + size] != activities):
            raise ValueError('invalid_rework')
    elif kind in {'Early', 'Late'}:
        size = attr['size']
        index(attr['shift_to'])
        index(attr['shift_from'] - (1 if kind == 'Early' else 0))
        if type(size) is not int or size < 1 or attr['shift_to'] + size > len(names):
            raise ValueError('invalid_shift')
    elif kind == 'Insert':
        if not attr['indices'] or len(set(attr['indices'])) != len(attr['indices']):
            raise ValueError('invalid_insert')
        for i in attr['indices']:
            index(i)
    else:
        for part in (attr['part1'], attr['part2']):
            if not part or not all(isinstance(n, str) and n in names for n in part):
                raise ValueError('invalid_exclusive')
        if set(attr['part1']) & set(attr['part2']):
            raise ValueError('ambiguous_exclusive')
    cause = extract_cause(label, names)
    if not isinstance(cause, str) or not cause.strip() or '\\.' in cause:
        raise ValueError('invalid_cause')
    return cause


def tokenize_checked(example, tokenizer, max_length):
    if example.get('label') not in {'normal', 'anomalous'}:
        raise ValueError('invalid_label')
    if not isinstance(example.get('trace'), str) or not example['trace'].strip():
        raise ValueError('invalid_trace')
    cause = example.get('cause', '')
    if not isinstance(cause, str) or (example['label'] == 'normal' and cause):
        raise ValueError('invalid_cause')
    messages = chat_messages(example['trace'], example['label'], cause, training=True)
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    # Transformers versions differ in the default return type of apply_chat_template.
    if hasattr(prompt, 'get'):
        prompt = prompt['input_ids']
    if hasattr(full, 'get'):
        full = full['input_ids']
    if len(full) > max_length:
        raise ValueError('over_max_length')
    if full[:len(prompt)] != prompt or len(full) <= len(prompt):
        raise ValueError('invalid_response_mask')
    return dict(input_ids=full, attention_mask=[1] * len(full),
                labels=[-100] * len(prompt) + full[len(prompt):])
