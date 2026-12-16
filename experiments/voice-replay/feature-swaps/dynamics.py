"""Matched diagnostic only. No synthesis parameter is fitted to the evaluation set."""

from multiprocessing import Pool
import csv
import numpy as np
from phone_eval import s, fresh, unseen, convert, limit, interpolate
from buzz import measure


def parts(x, y):
    # Exact decomposition of mean squared distance over equally weighted frames and bands.
    mx, my = x.mean(0), y.mean(0)
    dx, dy = x - mx, y - my
    sx, sy = x.std(0), y.std(0)
    rho = (dx * dy).mean(0) / (sx * sy).clip(1e-10)
    terms = np.array([(mx - my) ** 2, (sx - sy) ** 2, 2 * sx * sy * (1 - rho)]).mean(1)
    total = np.mean((x - y) ** 2)
    assert np.isclose(terms.sum(), total)
    return [*list(100 * terms / total), sx.mean() / sy.mean(), rho.mean()]


def evaluate(task):
    k, i = task
    name = ["Deep-to-bright", "Bright-to-deep"][k]
    src, tgt = (s.source, s.target) if k == 0 else (s.target, s.source)
    y = s.wav(src[i])
    with np.load(f"profile{k}.npz", allow_pickle=False) as profile, np.load(
        f"phones{k}.npz", allow_pickle=False
    ) as model:
        v = convert(y, profile, k, np.loadtxt(f"balance{k}.txt"), model)[3]
    ref = s.wav(tgt[i])
    a = s.extract(y)[0]
    b, sp, ap, p = s.extract(ref)
    c, cs, ca, cp = s.extract(v)
    path = s.align(a, (np.arange(len(p))[:, None], b[1]))[:, 0]
    q, ts, ta = interpolate(limit(path, 0.75, 1.4), p, sp, ap)
    target = s.synth(q, ts, ta, len(y))
    # Factorial comparison with converted frame energy held constant.
    matched = ts * (cs.sum(1) / ts.sum(1))[:, None]
    assert np.allclose(cs.sum(1), matched.sum(1))
    if i in ("b0460", "b0017"):
        clips = [
            s.synth(*params, len(y))
            for params in [
                (cp, cs, ca),
                (cp, matched, ca),
                (q, cs, ta),
                (q, matched, ta),
            ]
        ]
        assert all(
            len(x) == len(y) and np.isfinite(x).all() and x.std() > 0 for x in clips
        )
        s.reel(name + "-" + i + "-factors", clips + [target])
    active = a[2] > 0.035 * a[2].max()
    raw = s.measure(ref)[0]
    current = s.measure(v)[0]
    source = s.measure(y)[0]
    bench = s.measure(target)[0]
    idx = np.rint(path).astype(int)
    out = []
    for label, goal in [("mapped", bench), ("raw", raw[idx])]:
        for group, mask in [
            ("all", active),
            ("voiced", active & (cp > 0) & (q > 0)),
            (
                "interior",
                active & (np.abs(np.gradient(path) - 1) < 0.51) & (cp > 0) & (q > 0),
            ),
        ]:
            if mask.sum() < 10:
                continue
            out.append(
                [
                    name,
                    i,
                    label,
                    group,
                    int(mask.sum()),
                    *parts(current[mask], goal[mask]),
                    parts(current[mask], source[mask])[-1],
                    parts(source[mask], goal[mask])[-1],
                ]
            )

    def corr(x, y):
        return np.corrcoef(x, y)[0, 1]

    m = active & (q > 0) & (cp > 0) & (a[0][:, -1] > 0)
    F = [np.log(f[m]) for f in [a[0][:, -1], cp, q]]
    lev = [10 * np.log10(power.sum(1)[active].clip(1e-13)) for power in [cs, ts]]
    signal = [
        name,
        i,
        corr(F[1], F[0]),
        corr(F[1], F[2]),
        corr(*lev),
        np.mean((cp[active] > 0) != (q[active] > 0)),
        *[measure(x)[7] for x in [y, v, ref, target]],
    ]
    return out, signal


if __name__ == "__main__":
    with Pool(5) as pool:
        groups = pool.map(
            evaluate, [(k, i) for k in range(2) for i in s.held + fresh + unseen]
        )
    for file, header, rows in [
        (
            "dynamics.csv",
            "direction,id,target,frames,n,mean_pct,spread_pct,trajectory_pct,spread_ratio,candidate_target,candidate_source,source_target",
            [r for g, _ in groups for r in g],
        ),
        (
            "excitation.csv",
            "direction,id,pitch_source,pitch_target,level_target,voicing_disagreement,periodic_source,periodic_candidate,periodic_raw,periodic_mapped",
            [r for _, r in groups],
        ),
    ]:
        with open(file, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header.split(","))
            for r in rows:
                assert all(isinstance(x, str) or np.isfinite(x) for x in r)
                w.writerow([round(x, 6) if not isinstance(x, str) else x for x in r])
