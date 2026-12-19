"""Stage the common DTU inputs and score internal and external depth predictions."""

import argparse
from collections import defaultdict
from pathlib import Path, PurePosixPath
from shutil import copyfile

import numpy as np

from paper_tables import ROOT, read_csv, write_csv
from run_paper_dtu_external import (
    CACHE, align_depth, digest, json_read, json_write, load_depth, load_views, pair_text, read_camera,
)
from datasets.data_io import read_pfm


INTERNAL = ('Vis-MVSNet (Base)', 'BUS', 'Full')
EXTERNAL = ('UCS-Net', 'SnowMVSNet')
REGIONS = ('full', 'occlusion', 'joint')
HISTORICAL_KEYS = ('Base', 'Base+B', 'Base+A+B+C')


def cache_protocol(args):
    protocol = json_read(args.cache_protocol)
    if protocol['series'] != 'View5' or protocol['split'] != 'test' or protocol['depth_unit'] != 'mm':
        raise ValueError('Expected the five-view-trained DTU test cache in millimetres.')
    keys = args.cache_keys
    if len(set(keys)) != 3:
        raise ValueError('Base, BUS, and Full must have distinct cache keys.')
    configs = {label: protocol['configurations'][key] for label, key in zip(INTERNAL, keys)}
    if any((item['eval_nviews'], item['light']) != (5, 3) for item in configs.values()):
        raise ValueError('Each internal model must use five-view inference and lighting 3.')
    if any(item['options'] != configs[INTERNAL[0]]['options'] for item in configs.values()):
        raise ValueError('The internal caches must share the evaluation settings.')
    return protocol, configs


def original_pairs(dtu_root):
    with (dtu_root / 'Cameras/pair.txt').open(encoding='ascii') as handle:
        count = int(handle.readline())
        pairs = {}
        for _ in range(count):
            ref = int(handle.readline())
            columns = handle.readline().split()
            if int(columns[0]) < 4 or ref in pairs:
                raise ValueError(f'Invalid DTU pair file at reference {ref}.')
            pairs[ref] = [int(x) for x in columns[1:9:2]]
    if set(pairs) != set(range(49)):
        raise ValueError('Expected all 49 DTU reference views.')
    return pairs


def scan_views(args, scan, expected):
    for key in args.cache_keys:
        folder = args.depth_root / key / scan
        if load_views(folder) != expected:
            raise ValueError(f'{folder}: source order differs from the original DTU pair file.')


def image_grid_camera(source, target):
    k, pose = read_camera(source)
    lines = source.read_text(encoding='ascii').splitlines()
    depth_fields = lines[11].split()
    if len(depth_fields) != 2 or min(map(float, depth_fields)) <= 0:
        raise ValueError(f'{source}: expected the original DTU near depth and interval.')
    k[:2] *= 4  # The DTU training camera is on the quarter-resolution grid.
    lines[7:10] = [' '.join(f'{v:.10g}' for v in row) for row in k]
    target.write_text('\n'.join(lines) + '\n', encoding='ascii')
    return k, pose


def prepare(args, scans, views):
    from PIL import Image

    staged = args.outdir / 'input'
    for scan in scans:
        scan_views(args, scan, views)
        scan_dir = staged / scan
        for name in ('images', 'cams'):
            (scan_dir / name).mkdir(parents=True, exist_ok=True)
        for ref in views:
            src = args.dtu_root / 'Rectified' / f'{scan}_train/rect_{ref + 1:03d}_3_r5000.png'
            with Image.open(src) as image:
                if image.size != (640, 512) or image.mode != 'RGB':
                    raise ValueError(f'{src}: expected the original 640 x 512 RGB input.')
            # Both readers decode by file signature. Preserve the original pixels.
            copyfile(src, scan_dir / 'images' / f'{ref:08d}.jpg')
            k, pose = image_grid_camera(args.dtu_root / 'Cameras/train' / f'{ref:08d}_cam.txt',
                                        scan_dir / 'cams' / f'{ref:08d}_cam.txt')
            depth, cached_k, cached_pose = load_depth(args.depth_root / args.cache_keys[0] / scan, ref)
            if (depth.shape != (256, 320) or not np.allclose(k[:2], 2 * cached_k[:2], rtol=0, atol=1e-4)
                    or not np.allclose(pose, cached_pose, rtol=0, atol=1e-4)):
                raise ValueError(f'{scan}/{ref}: staged camera does not match the internal cache.')
        (scan_dir / 'pair.txt').write_text(pair_text(views), encoding='ascii')
    (staged / 'scans.txt').write_text('\n'.join(scans) + '\n', encoding='ascii')
    json_write(staged / 'input_protocol.json', dict(
        scans=scans, light=3, inference_views=5, image_wh=[640, 512], references_per_scan=49,
        dtu_root=str(args.dtu_root.resolve()), pair_file_sha256=digest(args.dtu_root / 'Cameras/pair.txt'),
        notes='Image files preserve the original RGB PNG bytes under the upstream .jpg filename convention.'))
    print(f'Staged {len(scans)} scans in {staged.resolve()}.')


def prediction_files(model, directory, scan, ref):
    stem = f'{ref:08d}'
    folder = directory / scan
    if model == 'UCS-Net':
        return folder / 'depth' / f'dep_{stem}_3.pfm', folder / 'cam' / f'cam_{stem}.txt'
    return folder / 'depth_est' / f'{stem}.pfm', folder / 'cams' / f'{stem}_cam.txt'


def external_prediction(model, directory, scan, ref, k, pose, shape):
    depth_path, camera_path = prediction_files(model, directory, scan, ref)
    depth, scale = read_pfm(str(depth_path))
    source_k, source_pose = read_camera(camera_path)
    if depth.ndim != 2 or scale != 1:
        raise ValueError(f'{depth_path}: expected single-channel camera-Z depth in millimetres.')
    if not np.allclose(source_pose, pose, atol=1e-3, rtol=0):
        raise ValueError(f'{camera_path}: output camera pose differs from the reference pose.')
    return align_depth(depth, source_k, k, shape)


def add_view(stats, masks, predictions, gt):
    support = {label: np.isfinite(pred) & (pred > 0) for label, pred in predictions.items()}
    shared = np.logical_and.reduce(list(support.values()))
    for region, mask in masks.items():
        paired = mask & shared
        for label, pred in predictions.items():
            error = np.abs(pred[paired] - gt[paired])
            stats[label, region] += [
                int(mask.sum()), int((mask & support[label]).sum()), len(error),
                error.sum(dtype=np.float64), *((error < t).sum() for t in (2, 4, 8)),
            ]


def depth_metrics(counts):
    gt, supported, paired, total_error, *correct = counts
    return dict(gt_pixels=int(gt), supported_pixels=int(supported), paired_pixels=int(paired),
                support_frac=supported / gt if gt else '', paired_frac=paired / gt if gt else '',
                mae_mm=total_error / paired if paired else '',
                **{f'acc{t}': c / paired if paired else '' for t, c in zip((2, 4, 8), correct)})


def aggregate_scan(args, scan, views, external, options):
    import cv2
    from PIL import Image
    from run_paper_dtu_mask_sensitivity import make_masks
    from tools.eval_region_metrics_dtu_yao import (
        geometry_region_maps, percentile_mask, read_dtu_depth, read_train_camera, to_2d,
    )

    stats = defaultdict(lambda: np.zeros(7, dtype=np.float64))
    dtu_root = str(args.dtu_root)
    for ref, sources in views.items():
        gt = read_dtu_depth(dtu_root, scan, ref)
        mask_path = args.dtu_root / 'Depths' / f'{scan}_train/depth_visual_{ref:04d}.png'
        with Image.open(mask_path) as image:
            gt_mask = to_2d(np.asarray(image)) > 127.5
        if gt_mask.shape != gt.shape:
            raise ValueError(f'{mask_path}: GT mask and depth grids differ.')
        valid = gt_mask & np.isfinite(gt) & (gt > 0)
        k, pose = read_train_camera(dtu_root, ref)
        predictions = {}
        for label, key in zip(INTERNAL, args.cache_keys):
            depth, cache_k, cache_pose = load_depth(args.depth_root / key / scan, ref)
            if (depth.shape != (256, 320) or not np.allclose(cache_k[:2], 2 * k[:2], atol=1e-4, rtol=0)
                    or not np.allclose(cache_pose, pose, atol=1e-4, rtol=0)):
                raise ValueError(f'{scan}/{ref}/{key}: unexpected internal depth grid or camera.')
            finite = np.isfinite(depth) & (depth > 0)
            scaled = cv2.resize(np.where(finite, depth, 0), gt.shape[::-1], interpolation=cv2.INTER_LINEAR)
            coverage = cv2.resize(finite.astype(np.float32), gt.shape[::-1], interpolation=cv2.INTER_LINEAR)
            predictions[label] = np.where(coverage >= 1 - 1e-6, scaled, 0)
        for label, output in external.items():
            predictions[label] = external_prediction(label, output, scan, ref, k, pose, gt.shape)
        geometry = geometry_region_maps(dtu_root, scan, ref, sources, gt,
                                        options['occ_abs_tol'], options['occ_rel_tol'])
        selected = make_masks(valid, geometry, percentile_mask, options['large_disp_pct'])[args.mask]
        add_view(stats, dict(zip(REGIONS, (selected['full'], selected['occluded_ge1'], selected['joint_ge1']))),
                 predictions, gt)
    return stats


def runtime_comparison(args, scans, configs, external):
    internal = args.internal_runtime
    protocol = json_read(internal / 'runtime_protocol.json')
    fields = ('gpu', 'image_tensor_shape', 'dtype', 'autocast', 'tf32', 'cudnn_benchmark', 'warmup', 'repeats')
    common_settings = {field: protocol[field] for field in fields}
    if protocol['series'] != 'View5' or protocol['image_tensor_shape'] != [1, 5, 3, 512, 640]:
        raise ValueError('Internal timings must use the five-view 640 x 512 protocol.')

    def sample_key(s):
        return s['scan'], int(s['view']), int(s['light'])

    samples = {sample_key(s): s['sources'] for s in protocol['samples'] if s['scan'] in scans}
    if len(samples) != len(scans):
        raise ValueError('Expected one shared timing reference per scan.')
    expected = {(*key, repeat) for key in samples for repeat in range(1, protocol['repeats'] + 1)}
    baseline = read_csv(internal / 'runtime_per_view.csv')
    rows = {}

    def checkpoint_id(item):
        path = PurePosixPath(item['checkpoint'].replace('\\', '/'))
        return item['model_type'], item['csv_code'], path.parts[-2:]

    for label, cache_key in zip(INTERNAL, args.cache_keys):
        p = protocol['configurations'][cache_key]
        identity = checkpoint_id(p)
        if identity != checkpoint_id(configs[label]):
            raise ValueError(f'{label}: runtime and depth cache use different checkpoints.')
        group = [r for r in baseline if r['configuration'] == cache_key and r['scan'] in scans]
        if any((r['raw_model_type'], r['raw_csv_code']) != identity[:2] for r in group):
            raise ValueError(f'{label}: per-frame timings have inconsistent configuration identity.')
        rows[label] = group
    for label, directory in external.items():
        p = json_read(directory / 'runtime_protocol.json')
        if (p['model'] != label or any(p.get(field) != value for field, value in common_settings.items())
                or {sample_key(s): s['sources'] for s in p['samples']} != samples):
            raise ValueError(f'{label}: runtime settings or timing references differ from the internal protocol.')
        rows[label] = read_csv(directory / 'runtime_per_view.csv')

    results = {}
    for label, group in rows.items():
        keys = [(*sample_key(r), int(r['repeat'])) for r in group]
        timing = np.array([float(r['forward_ms']) for r in group])
        mem = np.array([float(r['peak_allocated_mib']) for r in group])
        if len(keys) != len(expected) or set(keys) != expected or not (
                (np.isfinite(timing) & (timing > 0)).all() and (np.isfinite(mem) & (mem > 0)).all()):
            raise ValueError(f'{label}: missing, duplicate or invalid per-reference runtime records.')
        results[label] = dict(median_forward_ms=float(np.median(timing)),
                              p95_forward_ms=float(np.percentile(timing, 95)),
                              peak_allocated_mib=float(mem.max()))
    return results, common_settings


def score(args, protocol, configs, views):
    staged = args.outdir / 'input'
    setup = json_read(staged / 'input_protocol.json')
    scans = setup['scans']
    if (not scans or len(scans) != len(set(scans)) or not set(scans) <= set(protocol['scans'])
            or setup['pair_file_sha256'] != digest(args.dtu_root / 'Cameras/pair.txt')
            or (setup['light'], setup['inference_views'], setup['references_per_scan']) != (3, 5, 49)):
        raise ValueError('Incompatible staged DTU input protocol.')
    external = {label: path for label, path in zip(EXTERNAL, (args.ucs_output, args.snow_output))
                if path is not None}
    if args.patchmatch_output:
        record = json_read(args.patchmatch_output / 'inference_protocol.json')
        if record['model'] != 'PatchmatchNet' or record['input'] != setup:
            raise ValueError('PatchmatchNet predictions do not match staged inputs')
        external['PatchmatchNet'] = args.patchmatch_output
    if args.gomvs_output:
        external['GoMVS'] = args.gomvs_output
        for label in ('UCS-Net', 'GoMVS'):
            record = json_read(external[label] / 'runtime_protocol.json')
            staged_input = record['input_protocol']
            if (record['model'] != label or record['image_tensor_shape'] != [1, 5, 3, 512, 640]
                    or not set(scans) <= set(staged_input['scans'])
                    or any(staged_input[k] != setup[k] for k in
                           ('image_wh', 'light', 'inference_views', 'references_per_scan', 'pair_file_sha256'))):
                raise ValueError(f'{label}: incompatible input protocol.')
    labels = (INTERNAL[0], *external, *INTERNAL[1:])
    options = configs[INTERNAL[0]]['options']
    timings, runtime_settings = runtime_comparison(args, scans, configs, external) if args.internal_runtime else ({}, None)
    combined = defaultdict(lambda: np.zeros(7, dtype=np.float64))
    rows = []
    for scan in scans:
        scan_views(args, scan, views)
        if (staged / scan / 'pair.txt').read_text(encoding='ascii') != pair_text(views):
            raise ValueError(f'{scan}: staged pair file differs from the required order.')
        for ref in views:
            for label, directory in external.items():
                for path in prediction_files(label, directory, scan, ref):
                    if not path.is_file():
                        raise FileNotFoundError(path)
        stats = aggregate_scan(args, scan, views, external, options)
        for (label, region), counts in stats.items():
            combined[label, region] += counts
            rows.append(dict(scan=scan, model=label, region=region, **depth_metrics(counts)))
        print(f'Scored {scan}.', flush=True)
    if not all(counts[2] > 0 for counts in combined.values()):
        raise ValueError('At least one region has no common prediction support.')
    output = args.outdir / ('results' if args.snow_output else 'results_ucs')
    if args.gomvs_output:
        output = args.outdir / ('results_all' if args.snow_output else 'results_ucs_gomvs')
    if args.patchmatch_output:
        output = args.outdir / ('results_patchmatch_' + args.mask)
    write_csv(output / 'depth_per_scan.csv', rows)
    write_csv(output / 'depth_main_table.csv', [
        dict(model=label, **timings.get(label, {}), **{
            f'{region}_{key}': value
            for region in REGIONS for key, value in depth_metrics(combined[label, region]).items()
        }) for label in labels])
    json_write(output / 'score_protocol.json', dict(
        mask=args.mask, input=setup, geometry=options, internal_models=configs,
        external_depth_roots={k: str(v.resolve()) for k, v in external.items()},
        external_model_protocols={k: json_read(v / 'runtime_protocol.json') for k, v in external.items()
                                  if (v / 'runtime_protocol.json').is_file()},
        runtime=runtime_settings,
        aggregation='pixel-weighted on common finite positive predictions; coverage over fixed GT masks'))
    print(f'Depth comparisons written to {output.resolve()}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dtu-root', type=Path, required=True)
    parser.add_argument('--depth-root', type=Path, default=CACHE / 'test/depth')
    parser.add_argument('--cache-protocol', type=Path, default=CACHE / 'test/px1_rel0.01_min2/protocol.json')
    parser.add_argument('--cache-keys', nargs=3, default=HISTORICAL_KEYS, metavar=('BASE', 'BUS', 'FULL'))
    parser.add_argument('--outdir', type=Path, default=ROOT / 'outputs/dtu_external_b')
    commands = parser.add_subparsers(dest='command', required=True)
    stage = commands.add_parser('prepare')
    stage.add_argument('--scans', nargs='+', help='Stage a smoke-test subset. Omit for all 22 scans.')
    evaluate = commands.add_parser('score')
    evaluate.add_argument('--ucs-output', type=Path)
    evaluate.add_argument('--patchmatch-output', type=Path)
    evaluate.add_argument('--gomvs-output', type=Path, help='GoMVS predictions on the shared 640 x 512 inputs.')
    evaluate.add_argument('--snow-output', type=Path,
                          help='Omit for a four-model UCS-Net comparison.')
    evaluate.add_argument('--mask', choices=('original', 'comparable_sources'), default='original')
    evaluate.add_argument('--internal-runtime', type=Path, help='Internal runtime CSV/protocol folder to merge timings.')
    args = parser.parse_args()
    protocol, configs = cache_protocol(args)
    views = original_pairs(args.dtu_root)
    if args.command == 'prepare':
        scans = args.scans or (ROOT / 'lists/dtu/test.txt').read_text().split()
        if len(set(scans)) != len(scans) or not set(scans) <= set(protocol['scans']):
            parser.error('Use unique scans from the DTU test set.')
        prepare(args, scans, views)
    else:
        if args.patchmatch_output:
            if args.ucs_output or args.snow_output or args.gomvs_output or args.internal_runtime:
                parser.error('PatchmatchNet accuracy scoring uses only the internal depth cache.')
        elif not args.ucs_output:
            parser.error('Supply --ucs-output or --patchmatch-output')
        score(args, protocol, configs, views)


if __name__ == '__main__':
    main()
