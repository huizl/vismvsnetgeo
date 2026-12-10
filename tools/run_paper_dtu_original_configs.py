"""Evaluate the original paper's module combinations against the cached DTU GoMVS runs."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from paper_tables import ROOT, SERIES, read_csv, write_csv
from run_paper_dtu_external import (
    CACHE, OUTPUT as GOMVS, REGIONS, digest, json_read, json_write, load_views, region_metrics,
)
from run_paper_dtu_fusion import export_depths, fuse_scan, fusion_backend, score_cloud


OUTPUT = GOMVS.parent / 'original_configs'
MODELS = (
    ('参照配置', 'vis', 'Base+B', '000'),
    ('配置2', 'range', 'Base', '010'),
    ('配置7', 'oa_full', 'Base+A+B+C', '111'),
)
POINT_FIELDS = (
    'reference_views', 'valid_depth_pixels', 'retained_points', 'retention',
    'fusion_seconds', 'accuracy_mm', 'completeness_mm', 'overall_mm',
)
RANGE_FIELDS = ('range_sigma_scale', 'range_min_scale', 'range_max_scale', 'hypothesis_residual_scale')


def point_row(scan, name, measurements):
    return dict(scan=scan, configuration=name, **{key: measurements[key] for key in POINT_FIELDS})


def read_existing(args, scans, evaluator_hash, preset):
    pixel, relative, min_sources = preset
    report = args.cache / 'test' / f'px{pixel:g}_rel{relative:g}_min{min_sources}'
    protocol = json_read(report / 'protocol.json')
    expected = dict(series='View5', split='test', depth_unit='mm', evaluator_sha256=evaluator_hash,
                    pixel_threshold=pixel, relative_threshold=relative, min_consistent_source_views=min_sources)
    if any(protocol.get(key) != value for key, value in expected.items()) or not set(scans) <= set(protocol['scans']):
        raise ValueError('Cached DTU point clouds use a different evaluation protocol')
    for _, model, old_name, code in MODELS[:2]:
        item = protocol['configurations'][old_name]
        if (item['model_type'], item['csv_code']) != (model, code):
            raise ValueError(f'{old_name}: cached depth identity does not match the requested model')
    old_points = read_csv(report / 'pointcloud_per_scan.csv')
    points, coverage, external_depth = {}, {}, []
    for scan in scans:
        points[scan] = []
        for label, model, old_name, code in MODELS[:2]:
            matches = [r for r in old_points if r['scan'] == scan and r['configuration'] == old_name]
            if len(matches) != 1 or (matches[0]['raw_model_type'], matches[0]['raw_csv_code']) != (model, code):
                raise ValueError(f'{scan}/{label}: unexpected cached point-cloud identity')
            points[scan].append(point_row(scan, label, matches[0]))
        source = args.gomvs / scan
        gomvs_protocol = json_read(source / 'score_protocol.json')
        value = (gomvs_protocol['common_fusion_pixels'], gomvs_protocol['common_fusion_relative_depth'],
                 gomvs_protocol['min_consistent_sources'])
        if (value != preset or gomvs_protocol['evaluator_sha256'] != evaluator_hash
                or gomvs_protocol['scan'] != scan or gomvs_protocol['depth_unit'] != 'mm'
                or gomvs_protocol['inference_views'] != 5 or gomvs_protocol['reference_views'] != 49):
            raise ValueError(f'{scan}: GoMVS results use a different evaluation protocol')
        go_points = [r for r in read_csv(source / 'pointcloud_per_scan.csv') if r['configuration'] == 'GoMVS']
        if len(go_points) != 1 or go_points[0]['scan'] != scan or go_points[0]['reference_views'] != '49':
            raise ValueError(f'{scan}: expected one completed GoMVS point-cloud result')
        points[scan].append(point_row(scan, 'GoMVS', go_points[0]))
        rows = read_csv(source / 'reference_coverage.csv')
        keys = {(int(r['view']), r['region']) for r in rows}
        if len(rows) != len(keys) or keys != {(v, region) for v in range(49) for region in REGIONS}:
            raise ValueError(f'{scan}: unexpected GoMVS sample coverage')
        for row in rows:
            key = (scan, int(row['view']), row['region'])
            if int(row['paired_pixels']) != int(row['gt_pixels']):
                raise ValueError(f'{key}: existing population is smaller than the GT mask')
            coverage[key] = int(row['gt_pixels'])
        go_depth = [r for r in read_csv(source / 'depth_regions.csv') if r['configuration'] == 'GoMVS']
        if len(go_depth) != len(REGIONS) or {r['region'] for r in go_depth} != set(REGIONS):
            raise ValueError(f'{scan}: expected one GoMVS depth result per region')
        for row in go_depth:
            n = sum(coverage[scan, view, row['region']] for view in range(49))
            if row['scan'] != scan or int(row['paired_pixels']) != n:
                raise ValueError(f'{scan}: GoMVS depth metric population differs')
        external_depth.extend(go_depth)
    return protocol['configurations']['Base']['options'], points, coverage, external_depth


def historical_depth(scans, coverage):
    summaries, full_settings = [], None
    for label, model, _, code in MODELS:
        source = ROOT / 'eval' / SERIES['View5'] / f'{model}_view5'
        known = {}
        for row in read_csv(source / 'all_metrics.csv'):
            if row['scan'] not in scans or row['region'] not in REGIONS:
                continue
            key = (row['scan'], int(row['view']), row['region'])
            factors = ''.join(row[f'factor_{name}'] for name in
                              ('a_occlusion_supervision', 'b_adaptive_range', 'c_hypothesis_fusion'))
            if (row['model_type'] != model or row['ablation_code'] != code or factors != code
                    or (row['eval_nviews'], row['region_nviews'], row['light']) != ('5', '5', '3')
                    or key in known or coverage.get(key) != int(row['pixels'])):
                raise ValueError(f'{label}/{key}: historical depth identity or sample population differs')
            known[key] = row
            if code == '111':
                settings = dict(model_type=model, csv_code=code, eval_nviews=5, light=3,
                                **{key: float(row[key]) for key in RANGE_FIELDS})
                if full_settings is not None and full_settings != settings:
                    raise ValueError('Complete-model settings vary across historical rows')
                full_settings = settings
        missing = [key for key in coverage.keys() - known.keys() if coverage[key] > 0]
        if missing:
            raise ValueError(f'{label}: missing historical depth for valid samples: {missing[:4]}')
        for scan in scans:
            for region in REGIONS:
                group = [known[scan, view, region] for view in range(49) if (scan, view, region) in known]
                total = sum(int(row['pixels']) for row in group)
                abs_sum = sum(float(row['abs']) * int(row['pixels']) for row in group)
                summaries.append(dict(scan=scan, configuration=label, region=region, paired_pixels=total,
                                      mae_mm=abs_sum / total, source='historical_depth_csv'))
    return summaries, full_settings


def depth_summary(rows, final=False):
    output = []
    for region in REGIONS:
        for label in (*(row[0] for row in MODELS), 'GoMVS'):
            group = [row for row in rows if row['configuration'] == label and row['region'] == region]
            pixels = sum(int(row['paired_pixels']) for row in group)
            result = dict(configuration=label, region=region, scans=len(group), paired_pixels=pixels,
                          mae_mm=sum(float(r['mae_mm']) * int(r['paired_pixels']) for r in group) / pixels,
                          scan_mean_mae_mm=mean(float(row['mae_mm']) for row in group))
            if final:
                result.update(scan_mean_p95_mm=mean(float(row['p95_mm']) for row in group),
                              over_8mm=sum(float(r['over_8mm']) * int(r['paired_pixels']) for r in group) / pixels)
            else:
                result['source'] = group[0]['source']
            output.append(result)
    return output


def point_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['configuration']].append(row)
    fields = ('accuracy_mm', 'completeness_mm', 'overall_mm', 'retention')
    return [dict(configuration=name, scans=len(group),
                 **{key: mean(float(row[key]) for row in group) for key in fields})
            for name, group in groups.items()]


def evaluate_scan(args, scan, full_protocol, evaluation, existing_points):
    case = args.outdir / scan
    case.mkdir(parents=True, exist_ok=True)
    depth_root = case / 'full_depth'
    complete_depth = case / 'depth_protocol.json'
    provenance = case / 'score_protocol.json'
    go = args.gomvs / scan
    expected = dict(scan=scan, dtu_root=str(args.dtu_root), **full_protocol)
    result_protocol = dict(depth_protocol=expected, fusion_device=evaluation.fusion_device,
                           pixel_threshold=evaluation.pixel_threshold, relative_threshold=evaluation.relative_threshold,
                           min_consistent_sources=evaluation.min_consistent, evaluator_sha256=digest(args.evaluator),
                           dtu_eval_root=str(evaluation.dtu_eval_root),
                           gomvs_protocol_sha256=digest(go / 'score_protocol.json'),
                           reused_point_scores=existing_points)
    if provenance.is_file():
        if json_read(provenance) != result_protocol:
            raise ValueError(f'{case}: evaluation settings changed; use a separate --outdir')
        if all((case / name).is_file() for name in ('depth_regions.csv', 'reference_coverage.csv',
                                                    'pointcloud_per_scan.csv', f'{scan}.ply')):
            print(f'{scan}: completed comparison reused', flush=True)
            return read_csv(case / 'depth_regions.csv'), read_csv(case / 'pointcloud_per_scan.csv')

    views = load_views(go / 'depth')
    depth_folders = {label: args.cache / 'test' / 'depth' / old_name / scan
                     for (_, _, old_name, _), label in zip(MODELS[:2], ('Base', 'Base+B'))}
    if any(load_views(folder) != views for folder in depth_folders.values()):
        raise ValueError(f'{scan}: cached configurations use different reference or source views')
    if not complete_depth.is_file():
        scanlist = case / 'scans.txt'
        scanlist.write_text(scan + '\n', encoding='ascii')
        export_args = SimpleNamespace(dtu_root=args.dtu_root, scans=[scan], num_workers=args.num_workers)
        export_depths(export_args, depth_root, full_protocol, scanlist)
        json_write(complete_depth, expected)
    elif json_read(complete_depth) != expected:
        raise ValueError(f'{case}: exported depth protocol differs; use a separate --outdir')
    if load_views(depth_root / scan) != views:
        raise ValueError(f'{scan}: the complete model must use the same reference and source views')
    depth_folders['Base+A+B+C'] = depth_root / scan
    region_args = SimpleNamespace(dtu_root=args.dtu_root, scan=scan)
    depth, coverage = region_metrics(region_args, views, depth_folders, go / 'gomvs_output' / scan, case,
                                     full_protocol['options'], save_aligned=False)
    cloud = case / f'{scan}.ply'
    metrics = fuse_scan(depth_root / scan, cloud, evaluation)
    metrics.update(score_cloud(evaluation, scan, cloud))
    points = [*existing_points[:2], point_row(scan, '配置7', metrics), existing_points[-1]]
    write_csv(case / 'depth_regions.csv', depth)
    write_csv(case / 'reference_coverage.csv', coverage)
    write_csv(case / 'pointcloud_per_scan.csv', points)
    json_write(provenance, result_protocol)
    print(f'{scan}: complete-model Overall {metrics["overall_mm"]:.4f} mm', flush=True)
    return depth, points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dtu_root', nargs='?', type=Path)
    parser.add_argument('checkpoint_root', nargs='?', type=Path)
    parser.add_argument('--scans', nargs='+')
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--gomvs', type=Path, default=GOMVS)
    parser.add_argument('--outdir', type=Path, default=OUTPUT)
    parser.add_argument('--evaluator', type=Path, default=ROOT / 'outputs/DTUeval-python/eval.py')
    parser.add_argument('--dtu_eval_root', type=Path, default=ROOT / 'outputs/dtu_eval_data')
    parser.add_argument('--fusion-device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--audit-only', action='store_true', help='Reconcile cached references without inference')
    args = parser.parse_args()
    allowed = (ROOT / 'lists/dtu/test.txt').read_text(encoding='ascii').split()
    scans = args.scans or allowed
    if len(scans) != len(set(scans)) or not set(scans) <= set(allowed):
        parser.error('--scans must contain unique DTU test scans')
    if not args.audit_only and (args.dtu_root is None or args.checkpoint_root is None):
        parser.error('provide dtu_root and checkpoint_root to evaluate the complete model')
    args.evaluator = args.evaluator.resolve()
    args.outdir = args.outdir.resolve()
    evaluator_hash = digest(args.evaluator)
    frozen = json_read(args.cache / 'val' / 'frozen_fusion_thresholds.json')
    if frozen['series'] != 'View5' or frozen['evaluator_sha256'] != evaluator_hash:
        raise ValueError('Evaluator does not match the original View5 validation protocol')
    preset = tuple(frozen['preset'])
    options, points, coverage, external_depth = read_existing(args, scans, evaluator_hash, preset)
    depth, full = historical_depth(scans, coverage)
    existing_points = [row for s in scans for row in points[s]]
    existing_depth = [{**row, 'source': 'cached_gomvs_export'} for row in external_depth]
    summary_dir = args.outdir if set(scans) == set(allowed) else args.outdir / 'subsets' / '_'.join(scans)
    write_csv(summary_dir / 'existing_depth_summary.csv', depth_summary(depth + existing_depth))
    write_csv(summary_dir / 'existing_pointcloud_per_scan.csv', existing_points)
    write_csv(summary_dir / 'existing_pointcloud_summary.csv', point_summary(existing_points))
    print(f'{len(scans)} scans: verified the original module definitions and cached GoMVS comparisons', flush=True)
    if args.audit_only:
        return

    from models.model_variants import get_model_variant
    for label, model, _, code in MODELS:
        if get_model_variant(model).code != code:
            raise ValueError(f'{label}: model switches do not match the original paper definition')

    args.dtu_root = args.dtu_root.resolve()
    args.dtu_eval_root = args.dtu_eval_root.resolve()
    checkpoint = (args.checkpoint_root / 'oa_full_view5' / 'best_2mm.ckpt').resolve()
    full.update(checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint), options=options)
    fusion_backend(args.fusion_device)
    for scan in scans:
        n = int(scan[4:])
        for name in (f'ObsMask/ObsMask{n}_10.mat', f'ObsMask/Plane{n}.mat', f'Points/stl/stl{n:03d}_total.ply'):
            path = args.dtu_eval_root / name
            if not path.is_file():
                raise FileNotFoundError(path)
    evaluation = SimpleNamespace(pixel_threshold=preset[0], relative_threshold=preset[1], min_consistent=preset[2],
                                 fusion_device=args.fusion_device, evaluator=args.evaluator,
                                 dtu_eval_root=args.dtu_eval_root)
    final_depth, final_points = [], []
    for scan in scans:
        depth, cloud = evaluate_scan(args, scan, full, evaluation, points[scan])
        final_depth.extend(depth)
        final_points.extend(cloud)
    write_csv(summary_dir / 'depth_summary.csv', depth_summary(final_depth, final=True))
    write_csv(summary_dir / 'depth_per_scan.csv', final_depth)
    write_csv(summary_dir / 'pointcloud_summary.csv', point_summary(final_points))
    write_csv(summary_dir / 'pointcloud_per_scan.csv', final_points)
    print(f'Original-configuration comparison written to {summary_dir}')


if __name__ == '__main__':
    main()
