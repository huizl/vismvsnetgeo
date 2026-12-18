"""Rebuild DTU factorial effects and the common table 1/7 internal rows."""
from collections import defaultdict

import numpy as np

from paper_tables import ROOT, SERIES, load_series, read_csv, write_csv

OUTPUT = ROOT / 'outputs/dtu_interaction'
REGIONS = {'full': 'full', 'occluded_any': 'occlusion', 'large_disp_and_occluded': 'joint'}
NAMES = {'Base': 'Vis-MVSNet (Base)', 'Base+B': 'BUS', 'Base+A+B+C': 'Full'}


def effects(errors):
    i0 = errors['Base+A+C'] - errors['Base+A'] - errors['Base+C'] + errors['Base']
    i1 = errors['Base+A+B+C'] - errors['Base+A+B'] - errors['Base+B+C'] + errors['Base+B']
    return {'I0': i0, 'I1': i1, 'delta_I': i1-i0, 'Full-BUS': errors['Base+A+B+C']-errors['Base+B']}


def main():
    external = read_csv(ROOT / 'outputs/gomvs_640_all/results_ucs_gomvs/depth_per_scan.csv')
    scans = (ROOT / 'lists/dtu/test.txt').read_text().split()
    if len(scans) != 22 or len(set(scans)) != 22:
        raise ValueError('Expected 22 DTU test scans')
    draws = np.random.default_rng(42).integers(22, size=(10000, 22))
    results, counts, table = [], [], defaultdict(dict)
    for series in SERIES:
        images, summaries = load_series(ROOT / 'eval', series)
        for region, label in REGIONS.items():
            totals = {}
            for name, indexed in images.items():
                by_scan = defaultdict(list)
                for (scan, view, light, area), row in indexed.items():
                    if area == region:
                        if light != 3 or int(row['eval_nviews']) != 5:
                            raise ValueError('Unexpected inference protocol')
                        by_scan[scan].append(row)
                if set(by_scan) != set(scans):
                    raise ValueError('Missing DTU scan')
                pixels, sums = [], []
                for scan in scans:
                    rows = by_scan[scan]
                    n = sum(int(r['pixels']) for r in rows)
                    total = sum(float(r['abs']) * int(r['pixels']) for r in rows)
                    pixels.append(n)
                    sums.append(total)
                    counts.append(dict(series=series, region=label, scan=scan, configuration=name,
                                       pixels=n, absolute_error_sum_mm=total, mae_mm=total/n))
                totals[name] = np.array(sums)
                value = sum(sums)/sum(pixels)
                np.testing.assert_allclose(value, float(summaries[name][region]['abs']), atol=1e-5)
                if series == 'View5' and name in NAMES:
                    table[NAMES[name]][label] = value
            if series == 'View5':
                for model in [*NAMES.values(), 'UCS-Net', 'GoMVS']:
                    rows = [r for r in external if r['region'] == label and r['model'] == model]
                    support = {r['scan']: int(r['paired_pixels']) for r in rows}
                    if len(rows) != 22 or support != dict(zip(scans, pixels)):
                        raise ValueError(f'{model}: incompatible scoring population')
                    if model not in NAMES.values():
                        table[model][label] = sum(float(r['mae_mm'])*support[r['scan']] for r in rows)/sum(pixels)
            weights = np.array(pixels)
            for key, delta in effects(totals).items():
                boot = delta[draws].sum(axis=1) / weights[draws].sum(axis=1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                results.append(dict(series=series, region=label, effect=key, scans=len(scans),
                                    pixels=sum(pixels), estimate_mm=delta.sum()/weights.sum(),
                                    low_mm=lo, high_mm=hi, equal_scan_mm=(delta/weights).mean()))
    write_csv(OUTPUT/'scan_effects.csv', counts)
    write_csv(OUTPUT/'bootstrap_summary.csv', results)
    write_csv(OUTPUT/'table7.csv', [dict(model=m, **table[m]) for m in
                                   ('Vis-MVSNet (Base)', 'UCS-Net', 'GoMVS', 'BUS', 'Full')])


if __name__ == '__main__':
    main()
