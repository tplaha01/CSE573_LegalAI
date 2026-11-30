"""Select scaling and regularization inside case-grouped training folds."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.inlegalbert_role_classifier import encode_contexts, make_context, select_role_head
from models.role_cues import augment, resolve_role
from evaluate_inlegalbert_role_context import metric_payload


def main():
    pilot = ROOT / 'experiments/evaluation_pilot'
    baseline = json.loads((pilot / 'rhetorical_role_inlegalbert_context_cv.json').read_text(encoding='utf-8'))
    reviews = {r['sample_id']: r for r in baseline['predictions']}
    locked = {str(json.loads(line)['doc_id']) for line in (pilot / 'locked_test_queries.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()}
    cases = {r['doc_id'] for r in reviews.values()}
    if cases & locked:
        raise ValueError('Development cases overlap locked cases')
    docs = defaultdict(list)
    with (ROOT / 'data/processed/sentences.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['doc_id'] in cases:
                docs[row['doc_id']].append(row)
    contexts, rows, sentences = [], [], []
    for doc in docs.values():
        doc.sort(key=lambda r: (r.get('page', 0), r.get('char_start', 0)))
        for i, sentence in enumerate(doc):
            sid = sentence.get('sentence_id')
            if sid in reviews:
                contexts.append(make_context(doc[i-1]['text'] if i else '', sentence['text'], doc[i+1]['text'] if i+1 < len(doc) else ''))
                sentences.append(sentence['text'])
                rows.append(reviews[sid])
    if {r['sample_id'] for r in rows} != set(reviews):
        raise ValueError('Reviewed sentences are missing')
    features = augment(encode_contexts(contexts), contexts)
    y = np.asarray([r['gold'] for r in rows])
    groups = np.asarray([r['doc_id'] for r in rows])
    counts = defaultdict(Counter)
    for group, label in zip(groups, y):
        counts[group][label] += 1
    strata = [counts[g].most_common(1)[0][0] for g in groups]
    predictions = [None] * len(rows)
    folds = []
    for train, test in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261201).split(y, strata, groups):
        search = select_role_head(features[train], y[train], groups[train])
        for i, pred in zip(test, search.predict(features[test])):
            predictions[i] = resolve_role(sentences[i], pred)
        folds.append({'training_cases': sorted(set(groups[train])), 'evaluation_cases': sorted(set(groups[test])),
                      'settings': {key: str(value) for key, value in search.best_params_.items()}})
    result = {'interpretation': 'Exploratory nested case-grouped development evaluation on the existing single-reviewed labels.',
              'metrics': metric_payload(y, predictions), 'folds': folds, 'locked_case_overlap': [],
              'predictions': [dict(sample_id=r['sample_id'], doc_id=r['doc_id'], gold=r['gold'], prediction=p) for r, p in zip(rows, predictions)]}
    (pilot / 'rhetorical_role_nested_head.dev.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result['metrics'], indent=2))


if __name__ == '__main__':
    main()
