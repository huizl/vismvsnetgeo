"""Export DTU depth, fuse it with common geometric filters, and optionally score PLYs."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from paper_tables import ROOT, SERIES, load_series, read_csv, write_csv
from tools.paper_configs import BY_MODEL, BY_NAME


NAMES = ('Base', 'Base+B', 'Base+A+B+C')
PILOT_SCANS = {'val': ('scan5', 'scan17'), 'test': ('scan4', 'scan12')}


def fusion_backend(device):
    if device == 'cpu':
        return np
    try:
        import torch
    except ImportError as error:
        raise RuntimeError('CUDA fusion requires PyTorch with CUDA support.') from error
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA fusion requires a visible CUDA device. Check CUDA_VISIBLE_DEVICES.')
    return torch


def project(points, intrinsics, arrays=np):
    projected = intrinsics @ points
    z = projected[2]
    safe_z = arrays.where(z > 0, z, 1)
    return projected[0] / safe_z, projected[1] / safe_z, z


def sample_depth(depth, x, y, arrays=np):
    height, width = depth.shape
    inside = arrays.isfinite(x) & arrays.isfinite(y) & (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    x = arrays.where(inside, x, 0)
    y = arrays.where(inside, y, 0)
    if arrays is np:
        x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    else:
        x0, y0 = x.long(), y.long()
    x1, y1 = (x0 + 1).clip(0, width - 1), (y0 + 1).clip(0, height - 1)
    values = arrays.stack((depth[y0, x0], depth[y0, x1], depth[y1, x0], depth[y1, x1]))
    wx, wy = x - x0, y - y0
    weights = arrays.stack(((1 - wx) * (1 - wy), wx * (1 - wy), (1 - wx) * wy, wx * wy))
    valid = arrays.isfinite(values) & (values > 0)
    inside &= (valid | (weights == 0)).all(0)
    return (arrays.where(valid, values, 0) * weights).sum(0), inside


def fuse_view(reference, sources, pixel_threshold, relative_threshold, min_consistent, arrays=np):
    depth, k, extrinsics = (reference[key] for key in ('depth', 'intrinsics', 'extrinsics'))
    y, x = arrays.where(arrays.isfinite(depth) & (depth > 0))
    depth = depth[y, x]
    pixels = arrays.stack((x, y, arrays.ones_like(x)))
    if arrays is np:
        depth = depth.astype(np.float64)
        depth_sum = depth.copy()
    else:
        pixels = pixels.to(dtype=depth.dtype)
        depth_sum = depth.clone()

    def camera_array(matrix):
        if arrays is np:
            return matrix
        return arrays.as_tensor(matrix, dtype=depth.dtype, device=depth.device)

    # Keep the small camera transforms in the same NumPy precision on both backends.
    k = camera_array(k)
    rays = arrays.linalg.solve(k, pixels)
    camera_to_world = np.linalg.inv(extrinsics)
    reference_points = rays * depth
    votes = arrays.zeros_like(x, dtype=arrays.int16)
    for source in sources:
        src_k, src_ext = source['intrinsics'], source['extrinsics']
        ref_to_src = src_ext @ camera_to_world
        src_to_ref = camera_array(np.linalg.inv(ref_to_src))
        ref_to_src, src_k = camera_array(ref_to_src), camera_array(src_k)
        src_points = ref_to_src[:3, :3] @ reference_points + ref_to_src[:3, 3:4]
        sx, sy, sz = project(src_points, src_k, arrays)
        src_depth, inside = sample_depth(source['depth'], sx, sy, arrays)
        src_rays = arrays.linalg.solve(src_k, arrays.stack((sx, sy, arrays.ones_like(sx))))
        back = src_to_ref[:3, :3] @ (src_rays * src_depth) + src_to_ref[:3, 3:4]
        bx, by, bz = project(back, k, arrays)
        match = (
            inside & (sz > 0) & (bz > 0) &
            (arrays.hypot(bx - x, by - y) < pixel_threshold) &
            (arrays.abs(bz - depth) < relative_threshold * depth)
        )
        votes += match
        depth_sum += arrays.where(match, bz, 0)
    keep = votes >= min_consistent
    averaged_depth = depth_sum[keep] / (1 + votes[keep])
    world = camera_array(camera_to_world)
    xyz = world[:3, :3] @ (rays[:, keep] * averaged_depth) + world[:3, 3:4]
    if arrays is not np:
        xyz = xyz.cpu().numpy()
    return xyz.T.astype('<f4'), len(depth)


def write_ply(path, points):
    header = (
        f'ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n'
        'property float x\nproperty float y\nproperty float z\nend_header\n'
    )
    with path.open('wb') as handle:
        handle.write(header.encode('ascii'))
        points.astype('<f4', copy=False).tofile(handle)


def historical_protocol(args, options):
    _, summaries = load_series(ROOT / 'eval', args.series, validation=args.split == 'val')
    result = {}
    models = getattr(args, 'models', None)
    configurations = ({name: BY_MODEL[name] for name in models} if models else
                      {name: BY_NAME[name] for name in NAMES})
    for name, config in configurations.items():
        row = summaries[config.name]['full']
        checkpoint = Path(row['checkpoint'])
        values = {key: float(row[key]) for key in
                  ('range_sigma_scale', 'range_min_scale', 'range_max_scale', 'hypothesis_residual_scale')}
        identity = (dict(name=name, model_type=config.model_type, csv_code=config.csv_code)
                    if models else vars(config))
        result[name] = dict(identity, **values, options=options,
                            checkpoint=str((args.checkpoint_root / checkpoint.parent.name / checkpoint.name).resolve()),
                            eval_nviews=int(row['eval_nviews']), light=int(row['light']))
    return result


def export_depths(args, folder, protocol, scanlist):
    import torch
    from torch.utils.data import DataLoader
    from datasets.dtu_yao import MVSDataset
    from tools.eval_region_metrics_dtu_yao import build_model, load_checkpoint, read_train_camera, to_cuda

    settings = SimpleNamespace(**protocol['options'], **{k: protocol[k] for k in
                               ('range_sigma_scale', 'range_min_scale', 'range_max_scale',
                                'hypothesis_residual_scale', 'model_type')}, vismode='soft')
    dataset = MVSDataset(str(args.dtu_root), str(scanlist), 'test', protocol['eval_nviews'],
                         settings.numdepth, settings.interval_scale)
    dataset.metas = [m for m in dataset.metas if m[1] == protocol['light']]
    if not dataset.metas:
        raise ValueError('No reference views found')
    model = build_model(settings).cuda().eval()
    load_checkpoint(model, protocol['checkpoint'])
    loader = DataLoader(dataset, batch_size=1, num_workers=args.num_workers, shuffle=False)
    records = {scan: [] for scan in args.scans}
    with torch.inference_mode():
        for idx, batch in enumerate(loader):
            scan, light, ref, sources = dataset.metas[idx]
            sources = sources[:protocol['eval_nviews'] - 1]
            if len(set(sources)) != protocol['eval_nviews'] - 1 or ref in sources:
                raise ValueError(f'{scan}/{ref}: unexpected source view list')
            sample = to_cuda(batch)
            _, prediction, _ = model(sample['imgs'], sample['proj_matrices'], sample['depth_values'])
            depth = prediction[0, 0].cpu().numpy()
            if tuple(2 * size for size in depth.shape) != tuple(sample['imgs'].shape[-2:]):
                raise ValueError(f'{scan}/{ref}: unexpected native third-stage resolution')
            k, extrinsics = read_train_camera(str(args.dtu_root), ref)
            k[:2] *= 2  # Camera files are at quarter resolution; stage three is at half resolution.
            scan_dir = folder / scan
            scan_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(scan_dir / f'{ref:08d}.npz', depth=depth.astype(np.float32),
                                intrinsics=k, extrinsics=extrinsics)
            records[scan].append(dict(view=ref, sources=sources))
            if idx + 1 == len(dataset.metas) or dataset.metas[idx + 1][0] != scan:
                (scan_dir / 'views.json').write_text(json.dumps(records[scan], indent=2) + '\n', encoding='utf-8')
            if (idx + 1) % 25 == 0:
                print(f"{protocol['model_type']}: exported {idx + 1}/{len(dataset)} depth maps", flush=True)


def fuse_scan(depth_dir, ply_path, args, *, profile=False):
    start = perf_counter()
    device = getattr(args, 'fusion_device', 'cpu')
    arrays = fusion_backend(device)
    views = json.loads((depth_dir / 'views.json').read_text(encoding='utf-8'))
    if not views or len({view['view'] for view in views}) != len(views):
        raise ValueError(f'{depth_dir}: empty or duplicate reference views')
    depths = {}
    for view in views:
        with np.load(depth_dir / f"{view['view']:08d}.npz", allow_pickle=False) as data:
            record = dict(data)
        if arrays is not np:
            record['depth'] = arrays.as_tensor(record['depth'], device='cuda', dtype=arrays.float64)
        depths[view['view']] = record
    if profile and arrays is not np:
        arrays.cuda.synchronize()
    loaded = perf_counter()
    clouds, valid = [], 0
    for view in views:
        missing = set(view['sources']) - depths.keys()
        if missing:
            raise ValueError(f'{depth_dir}: missing source depth maps {sorted(missing)}')
        points, count = fuse_view(depths[view['view']], [depths[src] for src in view['sources']],
                                  args.pixel_threshold, args.relative_threshold, args.min_consistent, arrays)
        valid += count
        clouds.append(points)
    # fuse_view has already copied every cloud to the host.
    fused = perf_counter()
    points = np.concatenate(clouds)
    if not len(points):
        raise ValueError(f'{depth_dir}: geometric filtering retained no points')
    write_ply(ply_path, points)
    finished = perf_counter()
    result = dict(reference_views=len(views), valid_depth_pixels=valid, retained_points=len(points),
                  retention=len(points) / valid, fusion_seconds=finished - start)
    if profile:
        result.update(load_transfer_s=loaded-start, geometry_s=fused-loaded, pack_write_s=finished-fused)
    return result


def score_cloud(args, scan, ply_path):
    evaluation_dir = ply_path.parent / f'{scan}_evaluation'
    evaluation_dir.mkdir(exist_ok=True)
    result = subprocess.run([
        sys.executable, str(args.evaluator), '--data', str(ply_path), '--scan', scan[4:],
        '--mode', 'pcd', '--dataset_dir', str(args.dtu_eval_root), '--vis_out_dir', str(evaluation_dir),
    ], capture_output=True, text=True, encoding='utf-8', errors='replace')
    log = evaluation_dir / 'evaluator.log'
    log.write_text(result.stdout + '\n' + result.stderr, encoding='utf-8')
    if result.returncode != 0:
        raise RuntimeError(f'DTU evaluator failed: {log}')
    try:
        accuracy, completeness, overall = map(float, result.stdout.strip().splitlines()[-1].split())
    except (ValueError, IndexError) as error:
        raise ValueError(f'Could not read the three DTU metrics: {log}') from error
    if not all(math.isfinite(value) for value in (accuracy, completeness, overall)):
        raise ValueError(f'Nonfinite DTU metrics: {log}')
    return dict(accuracy_mm=accuracy, completeness_mm=completeness, overall_mm=overall)


def score_existing_clouds(args, report):
    protocol_path = report / 'protocol.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    expected = dict(series=args.series, split=args.split, depth_unit='mm',
                    pixel_threshold=args.pixel_threshold, relative_threshold=args.relative_threshold,
                    min_consistent_source_views=args.min_consistent)
    if any(protocol.get(name) != value for name, value in expected.items()):
        raise ValueError(f'Cached fusion used a different protocol: {protocol_path}')
    if not set(args.scans) <= set(protocol['scans']):
        raise ValueError(f'Requested scans are missing from {protocol_path}')
    rows = [row for row in read_csv(report / 'pointcloud_per_scan.csv') if row['scan'] in args.scans]
    names = args.models or NAMES
    if set(names) != set(protocol['configurations']):
        raise ValueError(f'Cached fusion used a different model selection: {protocol_path}')
    expected_pairs = {(name, scan) for name in names for scan in args.scans}
    if len(rows) != len(expected_pairs) or {(row['configuration'], row['scan']) for row in rows} != expected_pairs:
        raise ValueError(f'Missing or duplicate cached point-cloud results: {report}')

    paths = []
    for row in rows:
        config = protocol['configurations'][row['configuration']]
        if (row['series'], row['raw_model_type'], row['raw_csv_code']) != (
                args.series, config['model_type'], config['csv_code']):
            raise ValueError('Cached fusion result does not match its recorded configuration')
        ply = report / row['configuration'] / f"{row['scan']}.ply"
        if not ply.is_file():
            raise FileNotFoundError(ply)
        paths.append(ply)

    for row, ply in zip(rows, paths):
        row.update(score_cloud(args, row['scan'], ply))
        print(f"{row['configuration']} {row['scan']}: Overall {row['overall_mm']:.4f} mm", flush=True)
    write_csv(report / 'pointcloud_scores.csv', rows)
    score_protocol = dict(fusion_protocol=protocol, scans=args.scans, evaluator=str(args.evaluator),
                          evaluator_sha256=sha256(args.evaluator.read_bytes()).hexdigest(),
                          dtu_eval_root=str(args.dtu_eval_root))
    (report / 'score_protocol.json').write_text(json.dumps(score_protocol, indent=2) + '\n', encoding='utf-8')
    print(f'Point-cloud scores written to {report / "pointcloud_scores.csv"}')


def export_missing_depths(args, depth_dir, protocol, depth_protocol, scanlist):
    manifest = depth_dir / 'protocol.json'
    if manifest.is_file():
        cached = json.loads(manifest.read_text(encoding='utf-8'))
        if cached != depth_protocol:
            raise ValueError(f'{depth_dir}: cached depth protocol differs from requested protocol')
    else:
        if depth_dir.exists() and any(depth_dir.iterdir()):
            raise ValueError(f'{depth_dir}: existing depths lack a protocol. Use a separate output directory.')
        depth_dir.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(depth_protocol, indent=2) + '\n', encoding='utf-8')

    pending = []
    for scan in args.scans:
        folder = depth_dir / scan
        views_file = folder / 'views.json'
        if views_file.is_file():
            views = json.loads(views_file.read_text(encoding='utf-8'))
            references = [row['view'] for row in views]
            if (len(references) == len(set(references)) == 49
                    and set(references) == set(range(49))
                    and all((folder / f'{ref:08d}.npz').is_file() for ref in references)):
                continue
        pending.append(scan)

    if not pending:
        print(f'{depth_dir.name}: already exported all {len(args.scans)} scans', flush=True)
        return
    if not Path(protocol['checkpoint']).is_file():
        raise FileNotFoundError(protocol['checkpoint'])
    pending_list = depth_dir / scanlist.name
    pending_list.write_text('\n'.join(pending) + '\n', encoding='ascii')
    print(f'{depth_dir.name}: exporting {len(pending)} missing or incomplete scans', flush=True)
    export_depths(SimpleNamespace(**{**vars(args), 'scans': pending}), depth_dir, protocol, pending_list)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dtu_root', type=Path, nargs='?')
    parser.add_argument('checkpoint_root', type=Path, nargs='?')
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--scans', nargs='+')
    parser.add_argument('--all-scans', action='store_true', help='Use every scan in the selected split')
    parser.add_argument('--series', choices=tuple(SERIES), default='View5')
    parser.add_argument('--models', nargs='+', choices=tuple(BY_MODEL),
                        help='Select and label results by actual model type')
    parser.add_argument('--evaluator', type=Path, help='Path to DTUeval-python eval.py')
    parser.add_argument('--dtu_eval_root', type=Path, help='Directory containing ObsMask/ and Points/')
    parser.add_argument('--outdir', type=Path, default=ROOT / 'outputs/first_batch_existing_weights/dtu_fusion')
    parser.add_argument('--pixel_threshold', type=float, default=1.0)
    parser.add_argument('--relative_threshold', type=float, default=0.01)
    parser.add_argument('--min_consistent', type=int, default=2)
    parser.add_argument('--fusion-device', choices=('cpu', 'cuda'), default='cpu',
                        help='Device for geometric point-cloud fusion (default: cpu)')
    parser.add_argument('--num_workers', type=int, default=2)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--export-only', action='store_true', help='Export missing depths and skip point-cloud fusion')
    modes.add_argument('--fusion_only', action='store_true', help='Reuse already exported depth maps')
    modes.add_argument('--score_only', action='store_true', help='Score existing PLYs without inference or fusion')
    args = parser.parse_args()
    if args.models and len(args.models) != len(set(args.models)):
        parser.error('--models must not contain duplicates')
    if args.all_scans and args.scans:
        parser.error('--all-scans and --scans cannot be combined')
    allowed = (ROOT / 'lists/dtu' / f'{args.split}.txt').read_text().split()
    args.scans = allowed if args.all_scans else (args.scans or PILOT_SCANS[args.split])
    if len(set(args.scans)) != len(args.scans) or not set(args.scans) <= set(allowed):
        parser.error('scans must be unique members of the selected split')
    if bool(args.evaluator) != bool(args.dtu_eval_root):
        parser.error('provide both --evaluator and --dtu_eval_root to evaluate point clouds')
    if args.score_only and not args.evaluator:
        parser.error('--score_only requires --evaluator and --dtu_eval_root')
    if not (args.score_only or args.export_only):
        try:
            fusion_backend(args.fusion_device)
        except RuntimeError as error:
            parser.error(str(error))
    if not args.score_only and (args.dtu_root is None or args.checkpoint_root is None):
        parser.error('dtu_root and checkpoint_root are required for depth export or fusion')
    if not all(math.isfinite(x) and x > 0 for x in (args.pixel_threshold, args.relative_threshold)):
        parser.error('thresholds must be finite and positive')
    if not 1 <= args.min_consistent <= 4:
        parser.error('--min_consistent must be between 1 and 4')
    if args.evaluator:
        args.evaluator = args.evaluator.resolve()
        args.dtu_eval_root = args.dtu_eval_root.resolve()
        required = [args.evaluator]
        for scan in args.scans:
            number = int(scan[4:])
            required.extend(args.dtu_eval_root / p for p in (
                f'ObsMask/ObsMask{number}_10.mat', f'ObsMask/Plane{number}.mat',
                f'Points/stl/stl{number:03d}_total.ply'))
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            parser.error('missing evaluator or reference files: ' + ', '.join(missing))

    out = args.outdir.resolve() / args.series / args.split
    report = out / f'px{args.pixel_threshold:g}_rel{args.relative_threshold:g}_min{args.min_consistent}'
    if args.score_only:
        score_existing_clouds(args, report)
        return
    out.mkdir(parents=True, exist_ok=True)
    scanlist = out / 'scans.txt'
    scanlist.write_text('\n'.join(args.scans) + '\n', encoding='ascii')
    options = json.loads((ROOT / 'tools/paper_eval_args.example.json').read_text(encoding='utf-8'))
    protocols = historical_protocol(args, options)
    if not (args.fusion_only or args.export_only):
        missing = [p['checkpoint'] for p in protocols.values() if not Path(p['checkpoint']).is_file()]
        if missing:
            parser.error('missing checkpoint files: ' + ', '.join(missing))
    settings = dict(split=args.split, series=args.series, scans=args.scans, depth_unit='mm',
                    fusion_device=args.fusion_device,
                    pixel_threshold=args.pixel_threshold, relative_threshold=args.relative_threshold,
                    min_consistent_source_views=args.min_consistent, configurations=protocols,
                    evaluator=str(args.evaluator) if args.evaluator else None,
                    evaluator_sha256=sha256(args.evaluator.read_bytes()).hexdigest() if args.evaluator else None)
    if not args.export_only:
        report.mkdir(exist_ok=True)
        (report / 'protocol.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    rows = []
    for name, protocol in protocols.items():
        depth_dir = out / 'depth' / name
        manifest = depth_dir / 'protocol.json'
        depth_protocol = dict(dtu_root=str(args.dtu_root.resolve()), **protocol)
        if args.export_only:
            export_missing_depths(args, depth_dir, protocol, depth_protocol, scanlist)
            continue
        if args.fusion_only:
            if json.loads(manifest.read_text(encoding='utf-8')) != depth_protocol:
                raise ValueError(f'{name}: cached depth protocol differs from requested protocol')
        else:
            export_depths(args, depth_dir, protocol, scanlist)
            manifest.write_text(json.dumps(depth_protocol, indent=2) + '\n', encoding='utf-8')
        cloud_dir = report / name
        cloud_dir.mkdir(exist_ok=True)
        for scan in args.scans:
            ply = cloud_dir / f'{scan}.ply'
            metrics = fuse_scan(depth_dir / scan, ply, args)
            if args.evaluator:
                metrics.update(score_cloud(args, scan, ply))
            rows.append(dict(series=args.series, scan=scan, configuration=name,
                             raw_model_type=protocol['model_type'], raw_csv_code=protocol['csv_code'], **metrics))
            print(f'{name} {scan}: retained {metrics["retention"]:.2%}', flush=True)
    if args.export_only:
        depth_protocol_path = out / 'depth_protocol.json'
        depth_protocol_path.write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
        print(f'Depth export protocol written to {depth_protocol_path}')
    else:
        write_csv(report / 'pointcloud_per_scan.csv', rows)
        print(f'Point-cloud results written to {report}')


if __name__ == '__main__':
    main()
