"""C2/C3: paired DTU coverage and visibility diagnostics on saved predictions."""
import argparse
import json
from pathlib import Path

import numpy as np

from paper_tables import ROOT, write_csv
from tools.paper_configs import BY_MODEL


CACHE = ROOT / 'outputs/first_batch_existing_weights'
MODELS = {'BUS': ('vis', 'dtu_matched_windows/test'),
          'Full': ('hyp', 'dtu_stage3_residual/on')}
REGION = 'mask_large_disp_and_occluded'


def load(folder, model, sample):
    key = "{scan}_view{view:02d}_light{light}".format(**sample)
    path = folder / BY_MODEL[model].name / key
    meta = json.loads((path / 'metadata.json').read_text(encoding='utf8'))
    if (meta['raw_model_type'] != model or any(meta[k] != sample[k] for k in ('scan', 'view', 'light'))
            or len(set(meta['source_views'])) != 4 or meta['source_views'] != meta['region_source_views']):
        raise ValueError(f'Unexpected model or views in {path}')
    options = meta['eval_args']
    if options['eval_nviews'] != 5 or options.get('paper_stage3_window') != (
            folder.parent.name if folder.parent.name in ('matched_fixed', 'bounded_kappa_sigma') else None):
        raise ValueError(f'Unexpected window or input views in {path}')
    if model == 'hyp' and options.get('paper_stage3_residual') != 'on':
        raise ValueError(f'Expected Full predictions in {path}')
    with np.load(path / 'arrays.npz', allow_pickle=False) as z:
        mask = z['valid'].astype(bool) & z[REGION].astype(bool)
        gt = z['gt'][mask]
        error = np.abs(z['pred'][mask] - gt)
        visible = z['source_visible'][:, mask].astype(bool)
        occ = z['source_occluded'][:, mask].astype(bool)
        weights = z['stage3_weights_at_gt'][:, mask]
        if (not np.isfinite(error).all() or not occ.any(axis=0).all() or (visible & occ).any()
                or not np.allclose(weights.sum(axis=0), 1, atol=1e-5)):
            raise ValueError(f'Invalid paired diagnostics in {path}')
        result = dict(mask=mask, gt=gt, error=error, visible=visible, occ=occ,
                      sources=meta['source_views'], checkpoint=meta['checkpoint'],
                      weight=(weights * occ).sum(axis=0))
        for stage in (2, 3):
            prefix = f'stage{stage}_'
            result[stage] = z[prefix + 'coverage'][mask].astype(bool)
            result[f'nearest{stage}'] = z[prefix + 'nearest_candidate_abs_mm'][mask]
        return result


def paired(a, b):
    for key in ('sources', 'mask', 'gt', 'visible', 'occ'):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f'Mismatched {key} in paired samples')


def combine(samples):
    return {key: np.concatenate([s[key] for s in samples], axis=-1)
            for key in ('error', 'visible', 'weight', 2, 3, 'nearest2', 'nearest3')}


def mean(values):
    return float(np.mean(values, dtype=np.float64)) if values.size else None


def coverage_tables(series, name, data, tables):
    error = data['error']
    bad = error > 8
    visible = data['visible'].sum(axis=0)
    for stage in (2, 3):
        for covered in (True, False):
            group = data[stage] == covered
            base = dict(series=series, model=name, stage=stage, covered=covered)
            for coarse in (False, True):
                mask = group & (bad == coarse)
                tables['coverage_error_breakdown'].append(dict(
                    **base, over8=coarse, pixels=int(mask.sum()), fraction=mean(mask),
                    within_coverage=mean(bad[group] == coarse), mae_mm=mean(error[mask]),
                    nearest_mm=mean(data[f'nearest{stage}'][mask])))
            for n in range(4):
                mask = group & (visible == n)
                tables['visibility_groups'].append(dict(
                    **base, visible=n, pixels=int(mask.sum()), mae_mm=mean(error[mask]),
                    over8_rate=mean(bad[mask]), stage3_occluded_weight=mean(data['weight'][mask])))
    for before in (False, True):
        for after in (False, True):
            mask = (data[2] == before) & (data[3] == after)
            tables['coverage_transition'].append(dict(
                series=series, model=name, stage2=before, stage3=after, pixels=int(mask.sum()),
                fraction=mean(mask), final_mae_mm=mean(error[mask]), final_over8_rate=mean(bad[mask])))


def effects(series, contrast, left, right, groups, scan_ids, scans, draws, tables):
    a, b = left['error'], right['error']
    for label, mask in groups.items():
        counts = np.bincount(scan_ids[mask], minlength=len(scans))
        sums = np.bincount(scan_ids[mask], weights=(b-a)[mask], minlength=len(scans))
        key = dict(series=series, contrast=contrast, group=label)
        for scan, count, total in zip(scans, counts, sums):
            tables['scan_effects'].append(dict(**key, scan=scan, pixels=count, delta_sum_mm=total))
        if not counts.sum():
            continue
        eligible = mask & (a > 8)
        corrected = int((eligible & (b <= 8)).sum())
        tables['paired_effects'].append(dict(
            **key, pixels=int(mask.sum()), fraction=mean(mask), left_mae_mm=mean(a[mask]),
            right_mae_mm=mean(b[mask]), delta_mm=mean((b-a)[mask]),
            left_over8=int(eligible.sum()), corrected=corrected, corrected_fraction=corrected/int(mask.sum()),
            correction_rate=mean(b[eligible] <= 8), new_over8=int((mask & (a <= 8) & (b > 8)).sum())))
        sizes = draws @ counts
        valid = sizes > 0
        boot = (draws @ sums)[valid] / sizes[valid]
        present = counts > 0
        lo, hi = np.percentile(boot, [2.5, 97.5]) if present.sum() > 1 else (None, None)
        tables['bootstrap_summary'].append(dict(
            **key, scans=int(present.sum()), pixels=int(counts.sum()), valid_draws=len(boot),
            delta_mm=sums.sum()/counts.sum(), ci_low=lo, ci_high=hi,
            equal_scan_delta_mm=mean(sums[present]/counts[present]), improved_scans=int((sums < 0).sum())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--outdir', type=Path, default=ROOT / 'outputs/dtu_coverage_reliability')
    args = parser.parse_args()
    samples = json.loads((ROOT / 'tools/paper_dtu_window_test.json').read_text())
    scans = [s['scan'] for s in samples]
    if len(scans) != 22 or len(set(scans)) != 22 or any(
            (s['view'], s['light']) != (13, 3) for s in samples):
        raise ValueError('Expected one reference per DTU test scan')
    draws = np.random.default_rng(42).multinomial(22, np.full(22, 1/22), size=10000)
    tables = {key: [] for key in ('coverage_error_breakdown', 'visibility_groups', 'coverage_transition',
                                  'paired_effects', 'bootstrap_summary', 'scan_effects')}
    checkpoints = {}
    for series in ('View5', 'View3'):
        datasets = dict(MODELS, fixed=('vis', 'dtu_stage3_windows/matched_fixed'),
                        bounded=('vis', 'dtu_stage3_windows/bounded_kappa_sigma'))
        runs = {name: [load(args.cache / sub / series, model, s) for s in samples]
                for name, (model, sub) in datasets.items()}
        checkpoints[series] = {}
        for name, items in runs.items():
            for a, b in zip(runs['BUS'], items):
                paired(a, b)
                if b['checkpoint'] != items[0]['checkpoint']:
                    raise ValueError(f'{series}/{name}: checkpoint changed across scans')
            checkpoints[series][name] = items[0]['checkpoint']
        for x, y in zip(runs['fixed'], runs['bounded']):
            if x['checkpoint'] != y['checkpoint'] or not np.array_equal(x[2], y[2]):
                raise ValueError('Stage 3 window comparison requires matched weights and stage 2 coverage')
        ids = np.repeat(np.arange(22), [len(x['gt']) for x in runs['BUS']])
        data = {name: combine(items) for name, items in runs.items()}
        for name in MODELS:
            coverage_tables(series, name, data[name], tables)
        bus, full = data['BUS'], data['Full']
        visible = bus['visible'].sum(axis=0)
        groups = {'all': visible >= 0}
        for n in range(4):
            groups[f'visible_{n}'] = visible == n
        for covered in (True, False):
            group = 'BUS_covered' if covered else 'BUS_uncovered'
            groups[group] = bus[3] == covered
            for n in range(4):
                groups[f'{group}_visible_{n}'] = groups[group] & (visible == n)
        effects(series, 'Full-BUS', bus, full, groups, ids, scans, draws, tables)
        a, b = data['fixed'][3], data['bounded'][3]
        groups = {'all': np.ones_like(a), 'both': a & b, 'bounded_only': ~a & b,
                  'fixed_only': a & ~b, 'neither': ~a & ~b}
        effects(series, 'bounded-fixed', data['fixed'], data['bounded'], groups, ids, scans, draws, tables)
        print(series, len(ids), 'joint pixels', flush=True)
    for name, rows in tables.items():
        write_csv(args.outdir / (name + '.csv'), rows)
    protocol = dict(samples=samples, models=MODELS, checkpoints=checkpoints, region=REGION,
                    inference_views=5, threshold_mm=8, seed=42, bootstrap='10000 paired scan draws, pixel weighted',
                    groups='Full-BUS uses BUS stage 3 coverage; visibility_groups uses own coverage. Groups overlap.',
                    weights='Stage 3 weights at nearest GT candidate, summed over occluded sources.',
                    transition='Stage 2 to 3 uses a single final error. Corrected counts require paired predictions.')
    (args.outdir / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
