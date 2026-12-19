"""Table V: paired BUS/Full stage-3 coverage on the DTU diagnostic subset."""
import argparse
import json
from pathlib import Path

import numpy as np

from run_paper_dtu_coverage_reliability import CACHE, MODELS, REGION, load, paired
from paper_tables import ROOT, write_csv
from tools.paper_configs import BY_MODEL


def read_pair(cache, series, sample):
    items = []
    for name in ('BUS', 'Full'):
        model, sub = MODELS[name]
        folder = cache / sub / series
        item = load(folder, model, sample)
        key = '{scan}_view{view:02d}_light{light}'.format(**sample)
        path = folder / BY_MODEL[model].name / key / 'arrays.npz'
        with np.load(path, allow_pickle=False) as z:
            lo, hi = (z['stage3_' + k][item['mask']] for k in ('min', 'max'))
            gt = item['gt']
            if not (np.isfinite(lo).all() and np.isfinite(hi).all() and (lo <= hi).all()
                    and np.array_equal(item[3], (lo <= gt) & (gt <= hi))):
                raise ValueError(f'Invalid bounds or coverage mismatch: {path}')
        items.append(item)
    paired(*items)
    return items


def interval(values):
    return np.percentile(values, [2.5, 97.5]) if len(values) else (None, None)


def summarize(series, rows, draws):
    out = []
    total = np.array([r['pixels'] for r in rows if r['group'] == 'all'])
    for group in dict.fromkeys(r['group'] for r in rows):
        part = [r for r in rows if r['group'] == group]
        n, a, b, x, y = np.array([[r[k] for k in
            ('pixels', 'bus_sum_mm', 'full_sum_mm', 'bus_bad', 'full_bad')] for r in part]).T
        size = draws @ n
        valid = size > 0
        delta = draws @ (b - a)
        scans = int(np.count_nonzero(n))
        lo, hi = interval(delta[valid] / size[valid]) if scans > 1 else (None, None)
        cl, ch = interval(delta / (draws @ total))
        count = int(n.sum())
        out.append(dict(series=series, group=group, pixels=count, fraction=count/total.sum(),
                        scans=scans, bus_mae_mm=a.sum()/count if count else None,
                        full_mae_mm=b.sum()/count if count else None,
                        delta_mm=(b-a).sum()/count if count else None,
                        ci_low=lo, ci_high=hi, valid_draws=int(valid.sum()),
                        bus_bad_pct=100*x.sum()/count if count else None,
                        full_bad_pct=100*y.sum()/count if count else None,
                        bad_delta_pp=100*(y-x).sum()/count if count else None,
                        contribution_mm=(b-a).sum()/total.sum(), contribution_low=cl,
                        contribution_high=ch))
    if not np.isclose(sum(r['contribution_mm'] for r in out[1:]), out[0]['delta_mm'],
                      atol=1e-10, rtol=0):
        raise ValueError('Contributions do not reconstruct the paired difference')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--outdir', type=Path, default=ROOT / 'outputs/dtu_coverage_paired')
    args = parser.parse_args()
    samples = json.loads((ROOT / 'tools/paper_dtu_window_test.json').read_text())
    if (len(samples) != 22 or len({s['scan'] for s in samples}) != 22 or
            any((s['view'], s['light']) != (13, 3) for s in samples)):
        raise ValueError('Unexpected diagnostic sample list')
    draws = np.random.default_rng(42).multinomial(22, np.full(22, 1/22), size=10000)
    raw, results, sources = [], [], []
    for series in ('View5', 'View3'):
        rows = []
        checkpoints = set()
        for s in samples:
            bus, full = read_pair(args.cache, series, s)
            checkpoints.add((bus['checkpoint'], full['checkpoint']))
            sources.append(dict(series=series, **s, source_views=bus['sources'],
                                bus=bus['checkpoint'], full=full['checkpoint']))
            a, b = bus[3], full[3]
            groups = dict(both=a & b, full_only=~a & b, bus_only=a & ~b, neither=~a & ~b)
            if not np.all(sum(groups.values()) == 1):
                raise ValueError('Non-exclusive coverage groups')
            for name, mask in dict(all=np.ones_like(a), **groups).items():
                x, y = bus['error'][mask], full['error'][mask]
                rows.append(dict(series=series, scan=s['scan'], group=name, pixels=int(mask.sum()),
                                 bus_sum_mm=x.sum(dtype=np.float64), full_sum_mm=y.sum(dtype=np.float64),
                                 bus_bad=int((x > 8).sum()), full_bad=int((y > 8).sum())))
        panel = summarize(series, rows, draws)
        if len(checkpoints) != 1 or panel[0]['pixels'] != 16724:
            raise ValueError('Unexpected checkpoints or diagnostic sample size')
        raw.extend(rows)
        results.extend(panel)
        for r in panel:
            print(series, r['group'], r['pixels'], r['delta_mm'], r['contribution_mm'])
    write_csv(args.outdir / 'per_scan.csv', raw)
    write_csv(args.outdir / 'table_V.csv', results)
    protocol = dict(samples=sources, models=MODELS, region=REGION, inference_views=5,
                    coverage='stage3_min <= GT <= stage3_max on valid joint pixels',
                    gross='absolute error > 8 mm', delta='Full minus BUS',
                    contribution='group error sum difference divided by all joint pixels',
                    bootstrap='10000 paired scan draws, pixel weighted, percentile 95%, seed 42')
    (args.outdir / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
