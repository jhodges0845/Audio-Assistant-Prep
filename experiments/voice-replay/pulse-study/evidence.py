"""Replay the frozen numeric evidence. No fitting, synthesis or held-out selection."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METRICS = ('slope', 'hnr', 'periodicity', 'envelope', 'frication', 'clip')
VALIDATION = ('previous', '0.5', '1.0')
TEST = ('previous', '0', 'legacy', 'pitch')


def pair(rows, ids, variants):
    if len(ids) != 24 or len(set(ids)) != 24:
        raise ValueError('split must contain 24 distinct planned utterances')
    expected = {(k, v, i) for k in ('0', '1') for v in variants for i in ids}
    seen = {}
    for row in rows:
        key = row['dir'], row['variant'], row['id']
        if key not in expected or key in seen:
            raise ValueError('unexpected or duplicate measurement')
        values = [float(row[m]) for m in METRICS]
        if not np.isfinite(values).all():
            raise ValueError('nonfinite measurement')
        seen[key] = values
    if set(seen) != expected:
        raise ValueError('missing paired measurement')
    return {(k, v): np.array([seen[k, v, i] for i in sorted(ids)])
            for k in ('0', '1') for v in variants}


def summarize(d):
    if d.shape != (24, 6) or not np.isfinite(d).all():
        raise ValueError('incomplete paired differences')
    trials = np.random.default_rng(984).integers(0, 24, (10000, 24))
    lo, hi = np.quantile(d[trials].mean(axis=1), [.025, .975], axis=0)
    return dict(complete=True, mean=d.mean(axis=0).tolist(), lower=lo.tolist(),
                upper=hi.tolist(), wins=(d < 0).sum(axis=0).tolist())


def passes(d, result):
    slope, hnr, periodicity, envelope, frication, _ = result['upper']
    return (slope < 0 and hnr < 0 and periodicity <= .002 and envelope <= .05
            and frication <= .10 and max(d[:, 5]) <= 0)


def select_validation(rows, ids):
    data = pair(rows, ids, VALIDATION)
    result, gains = {}, []
    for k in ('0', '1'):
        passing = []
        for v in VALIDATION[1:]:
            delta = data[k, v] - data[k, 'previous']
            r = result[k + ':' + v] = summarize(delta)
            if passes(delta, r):
                passing.append((r['mean'][0], float(v)))
        gains.append(min(passing)[1] if passing else 0)
    return result, gains


def read_json(name):
    return json.loads((HERE / name).read_text())


def read_rows(stage):
    with (HERE / (stage + '.csv')).open() as f:
        return list(csv.DictReader(f))


def check():
    plan = read_json('plan.json')
    if set(plan['validation']) & set(plan['test']):
        raise ValueError('overlapping public IDs')
    validation, gains = select_validation(read_rows('validation'), plan['validation'])
    if gains != [0, 0] or gains != read_json('validation-lock.json'):
        raise ValueError('frozen bypass selection changed')
    data = pair(read_rows('test'), plan['test'], TEST)
    test = {}
    for k in ('0', '1'):
        np.testing.assert_array_equal(data[k, '0'], data[k, 'previous'])
        for v in TEST[1:]:
            test[k + ':' + v] = summarize(data[k, v] - data[k, 'previous'])
    for actual, filename in [(validation, 'validation-summary.json'), (test, 'test-summary.json')]:
        if actual != read_json(filename):
            raise ValueError('historical numeric replay differs: ' + filename)
    print('144 validation and 192 test observations; exact historical summaries and bypass locks verified.')


if __name__ == '__main__':
    check()
