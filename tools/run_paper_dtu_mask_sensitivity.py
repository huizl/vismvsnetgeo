"""Compare the original and comparable-source DTU masks using cached depths."""

import argparse
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

from paper_tables import ROOT, SERIES, read_csv, write_csv
from run_paper_dtu_external import json_read, json_write, load_depth, load_views


LABELS = ('Base', 'BUS', 'Full')
HISTORICAL_KEYS = ('Base', 'Base+B', 'Base+A+B+C')
REFERENCE_IDS = set(range(49))
OLD_REGIONS = {
    'full': 'full',
    'large_displacement': 'large_disparity',
    'occluded_ge1': 'occluded_any',
    'joint_ge1': 'large_disp_and_occluded',
}
GEOMETRY_OPTIONS = ('large_disp_pct', 'occ_abs_tol', 'occ_rel_tol')


def verify_cache(args):
    protocol = json_read(args.protocol)
    series = protocol['series']
    scans = (ROOT / 'lists/dtu/test.txt').read_text(encoding='utf-8').split()
    if (series not in SERIES or protocol['split'] != 'test' or protocol['depth_unit'] != 'mm'
            or set(protocol['scans']) != set(scans) or len(protocol['scans']) != len(scans)):
        raise ValueError('Expected the full DTU test protocol in mm.')
    if len(set(args.cache_keys)) != len(LABELS):
        raise ValueError('Base, BUS and Full must use three distinct cache keys.')
    historical, settings = {}, {}
    for label, key in zip(LABELS, args.cache_keys):
        item = protocol['configurations'][key]
        model = item['model_type']
        code = str(item['csv_code']).zfill(3)
        checkpoint = PurePosixPath(item['checkpoint'].replace('\\', '/'))
        if (item['eval_nviews'], item['light'], checkpoint.parent.name) != (5, 3, f'{model}_{series.lower()}'):
            raise ValueError(f'{label}: cache has the wrong view count, lighting or checkpoint series.')
        settings[label] = {field: item['options'][field] for field in GEOMETRY_OPTIONS}
        rows = read_csv(args.eval_root / SERIES[series] / checkpoint.parent.name / 'all_metrics.csv')
        indexed = {}
        for row in rows:
            if row['region'] not in OLD_REGIONS.values():
                continue
            prior = PurePosixPath(row['checkpoint'].replace('\\', '/'))
            if ((row['model_type'], row['ablation_code'].zfill(3)) != (model, code)
                    or prior.parts[-2:] != checkpoint.parts[-2:]
                    or (row['eval_nviews'], row['region_nviews'], row['light']) != ('5', '5', '3')):
                raise ValueError(f'{label}: historical evaluation identity differs from cache {key}.')
            sample = (row['scan'], int(row['view']), row['region'])
            if sample in indexed:
                raise ValueError(f'{label}: duplicate historical metric for {sample}.')
            indexed[sample] = int(row['pixels']), float(row['abs'])
        if {sample[:2] for sample in indexed if sample[2] == 'full'} != {
                (scan, ref) for scan in scans for ref in REFERENCE_IDS}:
            raise ValueError(f'{label}: historical CSV does not cover every reference.')
        historical[label] = indexed

    options = settings['Base']
    if any(item != options for item in settings.values()) or options['large_disp_pct'] != 80:
        raise ValueError('The three caches must share the original geometry settings and 80th percentile.')

    views_by_scan = {}
    for scan in scans:
        folders = [args.depth_root / key / scan for key in args.cache_keys]
        for folder in folders:
            missing = [ref for ref in sorted(REFERENCE_IDS) if not (folder / f'{ref:08d}.npz').is_file()]
            if missing:
                raise FileNotFoundError(f'{folder}: missing {len(missing)} predictions, first: {missing[:5]}')
        views = load_views(folders[0])
        if set(views) != REFERENCE_IDS or any(load_views(folder) != views for folder in folders[1:]):
            raise ValueError(f'{scan}: expected the same 49 references and source order for all caches.')
        views_by_scan[scan] = views
    return protocol, options, historical, views_by_scan


def make_masks(valid, geometry, percentile_mask, percentile):
    comparable = valid & (geometry['comparable_count'] > 0)
    occluded = geometry['source_occluded'].sum(axis=0)
    regions = {}
    for name, disparity, eligible in (
            ('original', geometry['disparity'], valid),
            ('comparable_sources', geometry['comparable_disparity'], comparable)):
        large = percentile_mask(disparity, eligible, percentile)
        regions[name] = {
            'full': valid,
            'large_displacement': large,
            'occluded_ge1': valid & (occluded >= 1),
            'occluded_ge2': valid & (occluded >= 2),
            'joint_ge1': large & (occluded >= 1),
            'joint_ge2': large & (occluded >= 2),
            'neither_known': comparable & ~large & (occluded == 0),
            'no_comparable_source': valid & ~comparable,
        }
    return regions


def score_scan(args, scan, views, expected, options):
    from PIL import Image
    import torch
    from torch.nn.functional import interpolate
    from tools.eval_region_metrics_dtu_yao import (
        geometry_region_maps, percentile_mask, read_dtu_depth, read_train_camera, to_2d,
    )

    accumulators = defaultdict(lambda: [0, np.zeros(len(LABELS)), np.zeros(len(LABELS))])
    dtu_root = str(args.dtu_root)
    for ref, sources in sorted(views.items()):
        gt = read_dtu_depth(dtu_root, scan, ref)
        mask_path = args.dtu_root / 'Depths' / f'{scan}_train' / f'depth_visual_{ref:04d}.png'
        with Image.open(mask_path) as mask_image:
            gt_mask = to_2d(np.asarray(mask_image)) > 127.5
        if gt_mask.shape != gt.shape:
            raise ValueError(f'{mask_path}: expected a mask on the reference GT grid.')
        valid = gt_mask & np.isfinite(gt)
        k, extrinsics = read_train_camera(dtu_root, ref)
        k[:2] *= 2  # The fusion cache records the native Stage 3 intrinsics.
        native_depths = []
        for key in args.cache_keys:
            depth, cache_k, cache_pose = load_depth(args.depth_root / key / scan, ref)
            if (depth.ndim != 2 or not np.allclose(cache_k, k, atol=1e-4, rtol=0)
                    or not np.allclose(cache_pose, extrinsics, atol=1e-4, rtol=0)):
                raise ValueError(f'{key}/{scan}/{ref}: unexpected native Stage 3 grid or camera.')
            native_depths.append(depth)
        predictions = interpolate(torch.from_numpy(np.stack(native_depths)[:, None]),
                                  size=gt.shape, mode='bilinear', align_corners=False)[:, 0].numpy()
        if not np.isfinite(predictions[:, valid]).all():
            raise ValueError(f'{scan}/{ref}: predictions do not share the finite GT support.')
        errors = np.abs(predictions - gt)
        geometry = geometry_region_maps(dtu_root, scan, ref, sources, gt,
                                        options['occ_abs_tol'], options['occ_rel_tol'])
        for definition, masks in make_masks(valid, geometry, percentile_mask, options['large_disp_pct']).items():
            for region, mask in masks.items():
                count = int(mask.sum())
                stats = accumulators[definition, region]
                stats[0] += count
                stats[1] += errors[:, mask].sum(axis=1, dtype=np.float64)
                if definition != 'original' or region not in OLD_REGIONS:
                    continue
                for i, label in enumerate(LABELS):
                    old_count, old_mae = expected[label].get((scan, ref, OLD_REGIONS[region]), (0, 0))
                    if count != old_count:
                        raise ValueError(f'{scan}/{ref}/{region}: {count} pixels; {label} historical CSV has {old_count}.')
                    stats[2][i] += old_count * old_mae
    return accumulators


def summarize(series, scans, rng, replicates, old_mae_atol):
    # One set of scan indices is reused across models and across mask definitions.
    samples = rng.integers(0, len(scans), size=(replicates, len(scans)))
    rows, per_scan = [], []
    for definition, region in next(iter(scans.values())):
        counts, errors, historical = zip(*(scan[definition, region] for scan in scans.values()))
        counts, errors, historical = np.array(counts), np.array(errors), np.array(historical)
        totals = errors.sum(axis=0)
        pixels = int(counts.sum())
        paired_error = errors[:, 2] - errors[:, 1]
        denominator = counts[samples].sum(axis=1)
        usable = denominator > 0
        draws = paired_error[samples].sum(axis=1)[usable] / denominator[usable]
        lo, hi = np.quantile(draws, [.025, .975]) if draws.size else (np.nan, np.nan)
        historical_available = definition == 'original' and region in OLD_REGIONS and pixels > 0
        if historical_available and np.max(np.abs(totals - historical.sum(axis=0))) / pixels > old_mae_atol:
            raise ValueError(f'{region}: original MAE does not reproduce historical CSV: '
                             f'{totals / pixels} vs {historical.sum(axis=0) / pixels}.')
        rows.append(dict(series=series, mask=definition, region=region, pixels=pixels,
                         effective_scans=int((counts > 0).sum()), bootstrap_draws=len(draws),
                         **{f'{label.lower()}_mae_mm': value / pixels if pixels else ''
                            for label, value in zip(LABELS, totals)},
                         full_minus_bus_mm=paired_error.sum() / pixels if pixels else '',
                         ci95_low_mm=lo if draws.size else '', ci95_high_mm=hi if draws.size else '',
                         **{f'historical_{label.lower()}_mae_mm': value / pixels if historical_available else ''
                            for label, value in zip(LABELS, historical.sum(axis=0))}))
        for scan, count, values in zip(scans, counts, errors):
            per_scan.append(dict(series=series, scan=scan, mask=definition, region=region, pixels=count,
                                 **{f'{label.lower()}_abs_sum_mm': value for label, value in zip(LABELS, values)}))
    return rows, per_scan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--depth-root', type=Path, required=True,
                        help='Native cache root containing one directory per cache key.')
    parser.add_argument('--protocol', type=Path, required=True, help='JSON protocol for those cached predictions.')
    parser.add_argument('--cache-keys', nargs=3, default=HISTORICAL_KEYS, metavar=('BASE', 'BUS', 'FULL'),
                        help='Keys and directory names from the audited cache, in Base/BUS/Full order.')
    parser.add_argument('--dtu-root', type=Path, help='Original DTU root containing Depths and Cameras/train.')
    parser.add_argument('--eval-root', type=Path, default=ROOT / 'eval')
    parser.add_argument('--outdir', type=Path, default=ROOT / 'outputs/dtu_mask_sensitivity')
    parser.add_argument('--replicates', type=int, default=10_000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--old-mae-atol', type=float, default=.01)
    parser.add_argument('--check-inputs', action='store_true', help='Check the caches and historical CSV without scoring.')
    args = parser.parse_args()
    if args.replicates < 1 or not np.isfinite(args.old_mae_atol) or args.old_mae_atol < 0:
        parser.error('replicates must be positive and the old MAE tolerance must be finite and nonnegative.')
    protocol, options, historical, views = verify_cache(args)
    series = protocol['series']
    print(f'{series}: verified {len(views)} scans x {len(REFERENCE_IDS)} references for each model.')
    if args.check_inputs:
        return
    if args.dtu_root is None:
        parser.error('--dtu-root is required to recompute masks.')
    if not (args.dtu_root / 'Cameras' / 'train').is_dir() or not (args.dtu_root / 'Depths').is_dir():
        parser.error('--dtu-root must contain Cameras/train and Depths from the original DTU evaluation.')

    with (args.dtu_root / 'Cameras' / 'pair.txt').open(encoding='ascii') as pair_file:
        pairs = {}
        for _ in range(int(pair_file.readline())):
            ref = int(pair_file.readline())
            pairs[ref] = [int(source) for source in pair_file.readline().split()[1:9:2]]
    if any(views_for_scan != pairs for views_for_scan in views.values()):
        raise ValueError('Cached reference/source order differs from the original DTU pair file.')

    scans = {}
    for scan, references in views.items():
        scans[scan] = score_scan(args, scan, references, historical, options)
        print(f'{series}: scored {scan} ({len(scans)}/{len(views)}).', flush=True)
    rows, per_scan = summarize(series, scans, np.random.default_rng(args.seed), args.replicates, args.old_mae_atol)
    output = args.outdir / series
    write_csv(output / 'mask_comparison.csv', rows)
    write_csv(output / 'mask_per_scan.csv', per_scan)
    json_write(output / 'protocol.json', dict(
        series=series, scans=list(views), light=3, inference_views=5, references_per_scan=len(REFERENCE_IDS),
        dtu_root=str(args.dtu_root.resolve()), cache_protocol=str(args.protocol.resolve()),
        depth_root=str(args.depth_root.resolve()), cache_keys=dict(zip(LABELS, args.cache_keys)),
        configurations={label: protocol['configurations'][key] for label, key in zip(LABELS, args.cache_keys)},
        eval_root=str(args.eval_root.resolve()), geometry=options, bootstrap_seed=args.seed,
        bootstrap_replicates=args.replicates, old_mae_atol_mm=args.old_mae_atol))
    print(f'Wrote paired mask sensitivity tables to {output.resolve()}')


if __name__ == '__main__':
    main()
