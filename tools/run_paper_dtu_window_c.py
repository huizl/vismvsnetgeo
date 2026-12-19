"""Table IV: compare three windows; reuse the original controlled exports by default."""
import argparse
import json
from pathlib import Path

import numpy as np

from run_paper_dtu_stage3_windows import ROOT, SERIES, compare_sample, run_series, write_csv
from paper_search_windows import search_bounds


CACHE = ROOT / 'outputs/first_batch_existing_weights'
RULES = ('matched_fixed', 'kappa_sigma', 'bounded_kappa_sigma')


def metrics(width, coverage, error):
    return dict(pixels=len(error), width_mm=float(width.mean(dtype=np.float64)),
                coverage_pct=100 * coverage.mean(), mae_mm=float(error.mean(dtype=np.float64)),
                p95_mm=float(np.percentile(error, 95)), gross_pct=100 * (error > 8).mean())


def offline_geometry(args, series, samples):
    """Only geometry, never substitute another model's prediction for missing inference."""
    rows = []
    for sample in samples:
        key = '{scan}_view{view:02d}_light{light}'.format(**sample)
        path = args.outdir / 'bounded_kappa_sigma' / series / 'Base+B' / key
        opts = json.loads((path / 'metadata.json').read_text(encoding='utf8'))['eval_args']
        with np.load(path / 'arrays.npz', allow_pickle=False) as z:
            gt = z['gt']
            h, w = gt.shape
            fields = ('center', 'std', 'interval', 'global_min', 'global_max')
            bounds, _ = search_bounds(*(z['stage3_search_' + k] for k in fields), 16, opts)
            for rule in ('bounded_kappa_sigma', 'kappa_sigma'):
                # Half-resolution bilinear interpolation, align_corners=False.
                lo, hi = (x.reshape(h, 2, w, 2).mean(axis=(1, 3)) for x in bounds[rule])
                covered = (lo <= gt) & (gt <= hi)
                valid = z['valid'].astype(bool)
                if rule == 'bounded_kappa_sigma' and not np.array_equal(
                        covered[valid], z['stage3_coverage'][valid].astype(bool)):
                    raise ValueError(f'{key}: geometry does not reproduce exported coverage')
                for region in ('full', 'large_disp_and_occluded'):
                    m = valid & z['mask_' + region].astype(bool)
                    rows.append(dict(series=series, **sample, rule=rule, region=region,
                                     pixels=int(m.sum()), covered=int(covered[m].sum()),
                                     width_sum_mm=(hi-lo)[m].sum(dtype=np.float64)))
    return rows


def collect(args, series, samples, half, rules):
    folders = {r: args.outdir / r / series / 'Base+B' for r in rules}
    pooled, rows, manifest = {}, [], []
    for sample in samples:
        key = '{scan}_view{view:02d}_light{light}'.format(**sample)
        meta = json.loads((folders['matched_fixed'] / key / 'metadata.json').read_text(encoding='utf8'))
        opts = meta['eval_args']
        if (len(set(meta['source_views'])) != 4 or
                [opts[k] for k in ('eval_nviews', 'stage3_dnum', 'range_sigma_scale',
                                   'range_min_scale', 'range_max_scale')] != [5, 16, 2, 1, 2]):
            raise ValueError(f'{key}: unexpected views or search settings')
        manifest.append(dict(series=series, **sample, sources=meta['source_views'],
                             checkpoint=meta['checkpoint'], fixed_half_width_mm=half))
        for rule in rules[1:]:
            pair = [folders['matched_fixed'], folders[rule]]
            for region, group, arrays in compare_sample(pair, sample, half, rule):
                if group != 'all':
                    continue
                for i, label in enumerate(('matched_fixed', rule)):
                    if i == 0 and rule != rules[1]:
                        continue
                    values = (arrays[i+2], arrays[i+4], arrays[i])
                    pooled.setdefault((region, label), []).append(values)
                    rows.append(dict(series=series, **sample, region=region, rule=label, **metrics(*values)))
    if len({m['checkpoint'] for m in manifest}) != 1:
        raise ValueError('Checkpoint changed across samples')
    summary = []
    for (region, rule), parts in pooled.items():
        result = metrics(*(np.concatenate(x) for x in zip(*parts)))
        if region == 'large_disp_and_occluded' and result['pixels'] != 16724:
            raise ValueError('Unexpected diagnostic population')
        summary.append(dict(series=series, region=region, rule=rule, scans=len(parts), **result))
    return summary, rows, manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=CACHE)
    p.add_argument('--eval_args_json', type=Path, default=ROOT / 'tools/paper_eval_args.example.json')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true', help='verify fixed and bounded exports only')
    mode.add_argument('--infer', action='store_true', help='export the missing unbounded branch')
    p.add_argument('--dtu-root', type=Path)
    p.add_argument('--checkpoint-root', type=Path)
    args = p.parse_args()
    args.cache = args.cache.resolve()
    args.outdir = args.cache / 'dtu_stage3_windows'
    if args.infer:
        if not args.dtu_root or not args.checkpoint_root:
            p.error('--infer requires --dtu-root and --checkpoint-root')
        args.dtu_root = args.dtu_root.resolve()
        args.checkpoint_root = args.checkpoint_root.resolve()
    calibration = json.loads((args.cache / 'dtu_matched_windows/test/matched_window_calibration.json')
                             .read_text(encoding='utf8'))
    samples = json.loads((ROOT / 'tools/paper_dtu_window_test.json').read_text(encoding='utf8'))
    scans = {s['scan'] for s in samples}
    if len(scans) != 22 or len(samples) != 22 or any((s['view'], s['light']) != (13, 3) for s in samples):
        raise ValueError('Unexpected diagnostic set')
    summary, rows, manifest, geometry = [], [], [], []
    for series in SERIES:
        entry = calibration[series]
        val = set(entry['validation_scans'])
        half = entry['stages']['3']['half_width_mm']
        if len(val) != 18 or val & scans or not np.isfinite(half) or half <= 0:
            raise ValueError('Invalid validation split or half-width')
        old = RULES[::2]
        if args.infer:
            collect(args, series, samples, half, old)
            folder = args.outdir / 'kappa_sigma' / series / 'Base+B'
            complete = all((folder / '{scan}_view{view:02d}_light{light}'.format(**s) / name).is_file()
                           for s in samples for name in ('arrays.npz', 'metadata.json'))
            if complete:
                print(f'{series}: reusing existing kappa_sigma exports, checking all pairs', flush=True)
            else:
                run_series(args, series, half, rules=('kappa_sigma',))
        panel, details, ids = collect(args, series, samples, half, old if args.preflight else RULES)
        if args.preflight:
            geometry.extend(offline_geometry(args, series, samples))
        summary.extend(panel)
        rows.extend(details)
        manifest.extend(ids)
        for row in panel:
            if row['region'] == 'large_disp_and_occluded':
                print(row, flush=True)
    target = args.cache.parent / 'dtu_window_c'
    if args.preflight:
        target = target / 'preflight'
        write_csv(target / 'offline_geometry.csv', geometry)
    write_csv(target / 'summary.csv', summary)
    write_csv(target / 'per_scan.csv', rows)
    (target / 'protocol.json').write_text(json.dumps(dict(
        samples=manifest, calibration=calibration, preflight=args.preflight,
        kappa=2, bounds=[1, 2], candidates=16, global_clip=True,
        sampling='inclusive endpoints', gross='absolute error > 8 mm'), indent=2), encoding='utf8')
    print(target)


if __name__ == '__main__':
    main()
