"""Prepare a GoMVS pilot and evaluate its exported DTU depths with the paper protocol."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np

from paper_tables import ROOT, read_csv, write_csv
from run_paper_dtu_fusion import NAMES, fuse_scan, fusion_backend, sample_depth, score_cloud
from datasets.data_io import read_pfm


CACHE = ROOT / 'outputs/first_batch_existing_weights/dtu_fusion/View5'
OUTPUT = ROOT / 'outputs/first_batch_existing_weights/dtu_external/GoMVS'
LABELS = dict(zip(NAMES, ('参照配置', '配置2', '配置7')))
REGIONS = ('full', 'large_disparity', 'occluded_any', 'large_disp_and_occluded')


def json_read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def json_write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def digest(path):
    with path.open('rb') as handle:
        checksum = sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            checksum.update(chunk)
        return checksum.hexdigest()


def load_views(folder):
    rows = json_read(folder / 'views.json')
    views = {row['view']: row['sources'] for row in rows}
    if not views or len(views) != len(rows):
        raise ValueError(f'{folder}: empty or duplicate views')
    for ref, sources in views.items():
        if len(sources) != 4 or len(set(sources)) != 4 or ref in sources or not set(sources) <= views.keys():
            raise ValueError(f'{folder}: incompatible source views for reference {ref}')
    return views


def read_camera(path):
    lines = path.read_text(encoding='ascii').splitlines()
    extrinsics = np.fromstring(' '.join(lines[1:5]), sep=' ').reshape(4, 4)
    intrinsics = np.fromstring(' '.join(lines[7:10]), sep=' ').reshape(3, 3)
    if not np.isfinite(extrinsics).all() or not np.isfinite(intrinsics).all():
        raise ValueError(f'{path}: nonfinite camera parameters')
    return intrinsics, extrinsics


def load_depth(folder, ref):
    with np.load(folder / f'{ref:08d}.npz', allow_pickle=False) as data:
        return data['depth'], data['intrinsics'], data['extrinsics']


def pair_text(views):
    # The upstream loader uses only view IDs and ignores pair scores.
    pairs = [str(len(views))]
    for ref, sources in views.items():
        pairs.extend((str(ref), '4 ' + ' '.join(f'{source} 1.0' for source in sources)))
    return '\n'.join(pairs) + '\n'


def prepare(args, views, destination):
    folder = args.gomvs_dtu.resolve() / args.scan
    normals = args.normal_root.resolve() / args.scan
    cache = args.cache / 'test' / 'depth' / NAMES[0] / args.scan
    missing = []
    assets = []
    for view in views:
        image = folder / 'images_post' / f'{view:08d}.jpg'
        if not image.is_file():
            image = folder / 'images' / image.name
        camera = folder / 'cams' / f'{view:08d}_cam.txt'
        normal_path = normals / f'{view:06d}_normal.npy'
        assets.append((camera, image))
        required = (camera, image, normal_path)
        missing.extend(str(path) for path in required if not path.is_file())
        if camera.is_file():
            _, extrinsics = read_camera(camera)
            _, _, reference = load_depth(cache, view)
            np.testing.assert_allclose(extrinsics, reference, atol=1e-3, rtol=0,
                                       err_msg=f'{camera}: differs from the cached DTU camera pose')
        if normal_path.is_file():
            normal = np.load(normal_path, mmap_mode='r', allow_pickle=False)
            valid_normal = normal.ndim == 3 and normal.shape[0] == 3 and normal.dtype.kind == 'f'
            del normal
            if not valid_normal:
                raise ValueError(f'{normal_path}: expected a floating-point 3 × H × W normal map')
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)} GoMVS inputs. First files: ' + ', '.join(missing[:8]))
    staged = destination / 'gomvs_input' / args.scan
    for name in ('cams', 'images'):
        (staged / name).mkdir(parents=True, exist_ok=True)
    for camera, image in assets:
        copyfile(camera, staged / 'cams' / camera.name)
        copyfile(image, staged / 'images' / image.name)
    (staged / 'pair.txt').write_text(pair_text(views), encoding='ascii')
    (destination / 'scans.txt').write_text(args.scan + '\n', encoding='ascii')
    json_write(destination / 'prepare_protocol.json', dict(
        scan=args.scan, source_images=str(folder), normal_maps=str(normals),
        gomvs_input=str(staged.parent), reference_views=len(views), inference_views=5,
        pair_file_sha256=digest(staged / 'pair.txt')))
    print(f'{args.scan}: {len(views)} references ready in {staged.parent} with paper source-view order')


def align_depth(depth, source_k, target_k, shape):
    """Sample camera-Z depth on the paper fusion grid for the same camera pose."""
    y, x = np.indices(shape, dtype=np.float64)
    target = np.stack((x.ravel(), y.ravel(), np.ones(x.size)))
    source = source_k @ np.linalg.solve(target_k, target)
    sx, sy = source[0] / source[2], source[1] / source[2]
    # Avoid discarding boundary coordinates through matrix roundoff alone.
    for coord, upper in ((sx, depth.shape[1] - 1), (sy, depth.shape[0] - 1)):
        coord[np.abs(coord) < 1e-6] = 0
        coord[np.abs(coord - upper) < 1e-6] = upper
    aligned, valid = sample_depth(depth, sx, sy)
    return np.where(valid, aligned, 0).reshape(shape).astype(np.float32)


def region_metrics(args, views, reference_folders, output, destination, options, *, save_aligned=True):
    import cv2
    from PIL import Image
    from tools.eval_region_metrics_dtu_yao import (
        geometry_region_maps, percentile_mask, read_dtu_depth, to_2d,
    )

    dtu_root = str(args.dtu_root.resolve())
    aligned_folder = destination / 'depth'
    if save_aligned:
        aligned_folder.mkdir(exist_ok=True)
    errors = {region: {name: [] for name in (*NAMES, 'GoMVS')} for region in REGIONS}
    counts = dict.fromkeys(REGIONS, 0)
    view_rows = []
    for ref, sources in views.items():
        stem = f'{ref:08d}'
        native, k, extrinsics = load_depth(reference_folders[NAMES[0]], ref)
        raw, scale = read_pfm(str(output / 'depth_est' / f'{stem}.pfm'))
        external_k, external_extrinsics = read_camera(output / 'cams' / f'{stem}_cam.txt')
        np.testing.assert_allclose(external_extrinsics, extrinsics, atol=1e-3, rtol=0,
                                   err_msg=f'{args.scan}/{ref}: output camera pose differs')
        if raw.ndim != 2 or scale != 1:
            raise ValueError(f'{args.scan}/{ref}: expected a single-channel depth PFM in camera millimetres')
        aligned = align_depth(raw, external_k, k, native.shape)
        if save_aligned:
            np.savez_compressed(aligned_folder / f'{stem}.npz', depth=aligned, intrinsics=k, extrinsics=extrinsics)
        depth_maps = {NAMES[0]: native, 'GoMVS': aligned}
        for name in NAMES[1:]:
            depth, other_k, other_extrinsics = load_depth(reference_folders[name], ref)
            if depth.shape != native.shape or not np.array_equal(other_k, k) or not np.array_equal(other_extrinsics, extrinsics):
                raise ValueError(f'{args.scan}/{ref}/{name}: cached models do not share a fusion grid')
            depth_maps[name] = depth
        gt = read_dtu_depth(dtu_root, args.scan, ref)
        mask_path = Path(dtu_root) / 'Depths' / f'{args.scan}_train' / f'depth_visual_{ref:04d}.png'
        with Image.open(mask_path) as mask_image:
            gt_mask = to_2d(np.asarray(mask_image)) > 127.5
        if gt_mask.shape != gt.shape:
            raise ValueError(f'{mask_path}: GT mask and depth shapes differ')
        predictions = {name: cv2.resize(depth, gt.shape[::-1], interpolation=cv2.INTER_LINEAR)
                       for name, depth in depth_maps.items()}
        valid = gt_mask & np.isfinite(gt) & (gt > 0)
        geometry = geometry_region_maps(dtu_root, args.scan, ref, sources, gt,
                                        options['occ_abs_tol'], options['occ_rel_tol'])
        large = percentile_mask(geometry['disparity'], valid, options['large_disp_pct'])
        occluded = valid & geometry['occluded_any']
        masks = dict(zip(REGIONS, (valid, large, occluded, large & occluded)))
        shared = valid.copy()
        for pred in predictions.values():
            shared &= np.isfinite(pred) & (pred > 0)
        # Exclude interpolated pixels whose support includes a missing aligned depth.
        support = cv2.resize((aligned > 0).astype(np.float32), gt.shape[::-1], interpolation=cv2.INTER_LINEAR)
        shared &= support >= 1 - 1e-6
        for region, mask in masks.items():
            shared_region = mask & shared
            counts[region] += int(mask.sum())
            view_rows.append(dict(scan=args.scan, view=ref, region=region,
                                  gt_pixels=int(mask.sum()), paired_pixels=int(shared_region.sum()),
                                  external_width=raw.shape[1], external_height=raw.shape[0]))
            for name, pred in predictions.items():
                errors[region][name].append(np.abs(pred[shared_region] - gt[shared_region]))
    if save_aligned:
        json_write(aligned_folder / 'views.json', [dict(view=ref, sources=sources) for ref, sources in views.items()])
    rows = []
    for region, by_model in errors.items():
        for name, chunks in by_model.items():
            error = np.concatenate(chunks)
            if not len(error):
                raise ValueError(f'{args.scan}/{region}: no jointly evaluable pixels')
            rows.append(dict(scan=args.scan, configuration=LABELS.get(name, name), region=region,
                             gt_pixels=counts[region], paired_pixels=len(error),
                             paired_fraction=len(error) / counts[region],
                             mae_mm=float(error.mean()), p95_mm=float(np.percentile(error, 95)),
                             over_8mm=float((error > 8).mean())))
    return rows, view_rows


def score(args, views, destination):
    setup = json_read(destination / 'prepare_protocol.json')
    pair_file = Path(setup['gomvs_input']) / args.scan / 'pair.txt'
    if (setup['scan'] != args.scan or digest(pair_file) != setup['pair_file_sha256']
            or pair_file.read_text(encoding='ascii') != pair_text(views)):
        raise ValueError('GoMVS input pair file changed after preparation')
    pixel, relative, min_sources = json_read(args.cache / 'val' / 'frozen_fusion_thresholds.json')['preset']
    report = args.cache / 'test' / f'px{pixel:g}_rel{relative:g}_min{min_sources}'
    protocol = json_read(report / 'protocol.json')
    frozen = (protocol['pixel_threshold'], protocol['relative_threshold'], protocol['min_consistent_source_views'])
    if frozen != (pixel, relative, min_sources) or args.scan not in protocol['scans'] or protocol['depth_unit'] != 'mm':
        raise ValueError('Cached results do not match the frozen DTU fusion protocol')
    if digest(args.evaluator.resolve()) != protocol['evaluator_sha256']:
        raise ValueError('The evaluator script differs from the one used for the cached DTU scores')
    number = int(args.scan[4:])
    required = (f'ObsMask/ObsMask{number}_10.mat', f'ObsMask/Plane{number}.mat',
                f'Points/stl/stl{number:03d}_total.ply')
    for path in required:
        if not (args.dtu_eval_root / path).is_file():
            raise FileNotFoundError(args.dtu_eval_root / path)
    old = [row for row in read_csv(report / 'pointcloud_per_scan.csv') if row['scan'] == args.scan]
    if len(old) != len(NAMES) or {row['configuration'] for row in old} != set(NAMES):
        raise ValueError('Missing or duplicate cached point-cloud scores')
    reference_folders = {name: args.cache / 'test' / 'depth' / name / args.scan for name in NAMES}
    if any(load_views(folder) != views for folder in reference_folders.values()):
        raise ValueError('Cached configurations use different DTU source views')
    output = args.gomvs_output.resolve() / args.scan
    for view in views:
        for file in (output / 'depth_est' / f'{view:08d}.pfm', output / 'cams' / f'{view:08d}_cam.txt'):
            if not file.is_file():
                raise FileNotFoundError(file)
    options = protocol['configurations'][NAMES[0]]['options']
    rows, view_rows = region_metrics(args, views, reference_folders, output, destination, options)
    fusion_device = getattr(args, 'fusion_device', 'cpu')
    settings = SimpleNamespace(pixel_threshold=pixel, relative_threshold=relative, min_consistent=min_sources,
                               fusion_device=fusion_device,
                               evaluator=args.evaluator.resolve(), dtu_eval_root=args.dtu_eval_root.resolve())
    ply = destination / f'{args.scan}.ply'
    external = fuse_scan(destination / 'depth', ply, settings)
    external.update(score_cloud(settings, args.scan, ply))
    fields = ('reference_views', 'valid_depth_pixels', 'retained_points', 'retention', 'fusion_seconds',
              'accuracy_mm', 'completeness_mm', 'overall_mm')
    old.append(dict(configuration='GoMVS', **external))
    clouds = [dict(scan=args.scan, configuration=LABELS.get(row['configuration'], row['configuration']),
                   **{key: row[key] for key in fields}) for row in old]
    write_csv(destination / 'depth_regions.csv', rows)
    write_csv(destination / 'reference_coverage.csv', view_rows)
    write_csv(destination / 'pointcloud_per_scan.csv', clouds)
    json_write(destination / 'score_protocol.json', dict(
        **setup, dtu_reference=str(args.dtu_root.resolve()), gomvs_export=str(output),
        common_fusion_pixels=pixel, common_fusion_relative_depth=relative, min_consistent_sources=min_sources,
        evaluator_sha256=protocol['evaluator_sha256'], depth_unit='mm',
        gomvs_fusion_device=fusion_device,
        paired_population='fixed GT masks, shared finite positive prediction support'))
    print(f'{args.scan}: GoMVS point-cloud Overall {external["overall_mm"]:.4f} mm. Results: {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scan', default='scan4')
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--outdir', type=Path, default=OUTPUT)
    commands = parser.add_subparsers(dest='command', required=True)
    preparation = commands.add_parser('prepare')
    preparation.add_argument('gomvs_dtu', help='GOMVS_DTU, parent of the scan image and camera directory')
    preparation.add_argument('normal_root', help='GOMVS_NORMALS, parent of the scan normal-map directory')
    evaluation = commands.add_parser('score')
    evaluation.add_argument('dtu_root', type=Path)
    evaluation.add_argument('gomvs_output', type=Path)
    evaluation.add_argument('--evaluator', type=Path, required=True)
    evaluation.add_argument('--dtu_eval_root', type=Path, required=True)
    evaluation.add_argument('--fusion-device', choices=('cpu', 'cuda'), default='cpu',
                            help='Device for geometric point-cloud fusion (default: cpu)')
    args = parser.parse_args()
    if args.scan not in (ROOT / 'lists/dtu/test.txt').read_text(encoding='ascii').split():
        parser.error('--scan must be in the DTU test split')
    if args.command == 'prepare':
        for option, variable in (('gomvs_dtu', 'GOMVS_DTU'), ('normal_root', 'GOMVS_NORMALS')):
            value = getattr(args, option)
            if not value.strip():
                preparation.error(f'{variable} is empty. Pass the dataset root that contains {args.scan}/.')
            root = Path(value).resolve()
            if not (root / args.scan).is_dir():
                preparation.error(f'{variable} must be the parent of {args.scan}/. Missing: {root / args.scan}')
            setattr(args, option, root)
    else:
        try:
            fusion_backend(args.fusion_device)
        except RuntimeError as error:
            evaluation.error(str(error))
    destination = args.outdir.resolve() / args.scan
    views = load_views(args.cache / 'test' / 'depth' / NAMES[0] / args.scan)
    if args.command == 'prepare':
        prepare(args, views, destination)
    else:
        score(args, views, destination)


if __name__ == '__main__':
    main()
