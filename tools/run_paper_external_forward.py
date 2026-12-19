"""Run UCS-Net, GoMVS or SnowMVSNet on the staged inputs and record matched CUDA timings."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
from functools import partial

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TIMING_SAMPLES = ROOT / 'tools/paper_dtu_window_test.json'
UCS_SETTINGS = dict(stage_configs=[64, 32, 8], lamb=1.5)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checkpoint_hash(path):
    checksum = hashlib.sha256()
    with path.open('rb') as file:
        for data in iter(lambda: file.read(1024 * 1024), b''):
            checksum.update(data)
    return checksum.hexdigest()


def ucs_adapter(args):
    from dataloader.mvs_dataset import MVSTestSet
    from networks.ucsnet import UCSNet
    from utils.utils import dict2cuda, write_pfm

    dataset = MVSTestSet(root_dir=str(args.input), data_list=str(args.input / 'scans.txt'),
                         max_h=512, max_w=640, num_views=4)
    model = UCSNet(**UCS_SETTINGS)

    def sample(batch):
        scan = batch['scene_name'][0]
        views = [int(v[0]) for v in batch['frame_idx']]
        return scan, views[0], views[1:], batch['proj_matrices']['stage3'][0].numpy()

    def inputs(batch):
        gpu = dict2cuda(batch)
        return gpu['imgs'], gpu['proj_matrices'], gpu['depth_values']

    return dataset, model, sample, inputs, lambda output: output['stage3']['depth'], write_pfm, UCS_SETTINGS


def align_normal(normal, original_camera, staged_camera):
    """Map the full-frame normal prior onto the cropped DTU RGB rays."""
    from PIL import Image

    original = np.loadtxt(original_camera, skiprows=7, max_rows=3)
    staged = np.loadtxt(staged_camera, skiprows=7, max_rows=3)
    if normal.ndim != 3 or normal.shape[0] != 3 or min(normal.shape) < 1:
        raise ValueError(f'{original_camera}: expected a 3 x H x W normal map, got {normal.shape}.')
    if not np.isfinite(normal).all():
        raise ValueError(f'{original_camera}: normal map contains NaN or infinity.')
    # GoMVS priors use different spatial grids across DTU scans.
    height, width = normal.shape[1:]
    transform = np.diag([width / 1600, height / 1200, 1]) @ original @ np.linalg.inv(staged)
    corners = transform @ np.array([[0, 640, 0, 640], [0, 0, 512, 512], [1, 1, 1, 1]])
    if np.any(corners[:2] < 0) or np.any(corners[:2] > [[width], [height]]):
        raise ValueError(f'{original_camera}: normal prior does not cover the requested rays.')
    channels = [np.asarray(Image.fromarray(channel.astype(np.float32)).transform(
        (640, 512), Image.AFFINE, tuple(transform[:2].ravel()), resample=Image.BILINEAR))
        for channel in normal]
    return np.stack(channels)


def gomvs_adapter(args):
    from datasets.general_eval import MVSDataset
    from datasets.data_io import save_pfm
    from models import GoMVS
    from utils import tocuda

    scans = read_json(args.input / 'input_protocol.json')['scans']
    dataset = MVSDataset(str(args.input), str(args.normal_root), scans, 'test', 5, 192, 1.06,
                         max_h=512, max_w=640, fix_res=False)
    settings = dict(ndepths=[48, 32, 8], depth_interals_ratio=[4.0, 1.0, 0.5],
                    cr_base_chs=[8, 8, 8], grad_method='detach', mode='test')
    model = GoMVS(**settings)

    def sample(batch):
        import torch

        scan, _, name = Path(batch['filename'][0].format('depth_est', '.pfm')).parts
        ref = int(Path(name).stem)
        filename = f'{ref:08d}_cam.txt'
        original = args.gomvs_dtu / scan / 'cams' / filename
        staged = args.input / scan / 'cams' / filename
        cameras = batch['proj_matrices']['stage3'][0].numpy()
        np.testing.assert_allclose(cameras[0, 0], np.loadtxt(original, skiprows=1, max_rows=4),
                                   atol=1e-3, rtol=0)
        np.testing.assert_allclose(cameras[0, 1, :3, :3], np.loadtxt(staged, skiprows=7, max_rows=3),
                                   atol=1e-4, rtol=0)
        normal = align_normal(batch['normal'][0].numpy(), original, staged)
        batch['normal'] = torch.from_numpy(normal).unsqueeze(0)
        return scan, ref, None, cameras

    def inputs(batch):
        gpu = tocuda(batch)
        return gpu['imgs'], gpu['proj_matrices'], gpu['depth_values'], gpu['normal']

    options = dict(settings, normal_root=str(args.normal_root), normal_camera_root=str(args.gomvs_dtu),
                   normal_alignment='full-frame 1600x1200 to staged RGB via intrinsics', interval_scale=1.06)
    return dataset, model, sample, inputs, lambda output: output['depth'], save_pfm, options


def snow_adapter(args):
    # Use the official argument parser and dataset registry. Run neither its
    # top-level inference loop nor its timing and fusion entry points.
    options = read_json(args.snow_options)
    if not isinstance(options, list) or not all(isinstance(item, str) for item in options):
        raise ValueError('SnowMVSNet options must be a JSON list of the released checkpoint arguments.')
    frozen = {'--testpath', '--testlist', '--loadckpt', '--outdir', '--num_view', '--batch_size',
              '--max_h', '--max_w', '--dataset', '--use_raw_train'}
    if any(item.split('=', 1)[0] in frozen for item in options):
        raise ValueError('SnowMVSNet options may specify model settings but cannot override the shared input protocol.')
    entry = args.repo / 'test_mvs4.py'
    original = sys.argv
    try:
        sys.argv = [str(entry), '--dataset', 'general_eval4',
                    '--testpath', str(args.input), '--testlist', str(args.input / 'scans.txt'),
                    '--loadckpt', str(args.checkpoint), '--outdir', str(args.output), '--num_view', '5',
                    '--batch_size', '1', '--max_h', '512', '--max_w', '640', *options]
        official = runpy.run_path(str(entry), run_name='snow_official_adapter')
    finally:
        sys.argv = original
    opts = official['args']
    scans = (args.input / 'scans.txt').read_text().split()
    dataset = official['find_dataset_def'](opts.dataset)(
        str(args.input), scans, 'test', opts.num_view, opts.interval_scale,
        max_h=opts.max_h, max_w=opts.max_w, fix_res=opts.fix_res)
    counts = [int(v) for v in opts.ndepths.split(',')]
    if len(counts) != 4:
        raise ValueError('The official SnowMVSNet checkpoint requires the four-stage settings.')
    model = official['MVS4net'](
        arch_mode=opts.arch_mode, reg_net=opts.reg_mode, num_stage=4,
        fpn_base_channel=opts.fpn_base_channel, reg_channel=opts.reg_channel,
        stage_splits=counts, depth_interals_ratio=[float(x) for x in opts.depth_inter_r.split(',')],
        group_cor=opts.group_cor, group_cor_dim=[int(x) for x in opts.group_cor_dim.split(',')],
        inverse_depth=opts.inverse_depth, agg_type=opts.agg_type, dcn=opts.dcn, mono=opts.mono,
        asff=opts.ASFF, attn_temp=opts.attn_temp, vis_ETA=opts.vis_ETA, vis_mono=opts.vis_mono)

    def sample(batch):
        scan, _, filename = Path(batch['filename'][0].format('depth_est', '.pfm')).parts
        return scan, int(Path(filename).stem), None, batch['proj_matrices']['stage4'][0].numpy()

    def inputs(batch):
        gpu = official['tocuda'](batch)
        return gpu['imgs'], gpu['R'], gpu['proj_matrices'], gpu['depth_values'], batch['filename']

    return dataset, model, sample, inputs, lambda output: output['depth'], official['save_pfm'], vars(opts)


def staged_pairs(root, scans):
    pairs = {}
    for scan in scans:
        with (root / scan / 'pair.txt').open(encoding='ascii') as file:
            for _ in range(int(file.readline())):
                ref = int(file.readline())
                sources = [int(v) for v in file.readline().split()[1::2]]
                if (scan, ref) in pairs or len(set(sources)) != 4 or ref in sources:
                    raise ValueError(f'{scan}/{ref}: incompatible staged pairs.')
                pairs[scan, ref] = sources
    if len(pairs) != len(scans) * 49:
        raise ValueError('Expected 49 references in each staged scan.')
    return pairs


def prediction_paths(args, scan, ref):
    folder = args.output / scan
    stem = f'{ref:08d}'
    if args.model == 'UCS-Net':
        return folder / 'depth' / f'dep_{stem}_3.pfm', folder / 'cam' / f'cam_{stem}.txt'
    return folder / 'depth_est' / f'{stem}.pfm', folder / 'cams' / f'{stem}_cam.txt'


def save_prediction(args, scan, ref, array, camera, write_pfm):
    pfm, cam = prediction_paths(args, scan, ref)
    pfm.parent.mkdir(parents=True, exist_ok=True)
    cam.parent.mkdir(parents=True, exist_ok=True)
    write_pfm(str(pfm), np.ascontiguousarray(array, dtype=np.float32))
    with cam.open('w', encoding='ascii') as file:
        file.write('extrinsic\n')
        np.savetxt(file, camera[0], fmt='%.10g')
        file.write('\nintrinsic\n')
        np.savetxt(file, camera[1, :3, :3], fmt='%.10g')


def measure(torch, infer, samples):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for i in range(10):
        warm_inputs = samples[i % len(samples)][1]()
        infer(*warm_inputs)
        del warm_inputs
    torch.cuda.synchronize()
    rows = []
    for repeat in range(1, 4):
        for spec, to_gpu in samples:
            gpu = to_gpu()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start.record()
            result = infer(*gpu)
            end.record()
            end.synchronize()
            rows.append(dict(scan=spec['scan'], view=spec['view'], light=spec['light'], repeat=repeat,
                             forward_ms=float(start.elapsed_time(end)),
                             peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2))
            del result, gpu
    return rows


def repository_revision(repo, supplied):
    revision = supplied
    if revision is None:
        command = ['git', '-C', str(repo), 'rev-parse', 'HEAD']
        try:
            revision = subprocess.check_output(command, stderr=subprocess.PIPE,
                                               universal_newlines=True).strip()
        except subprocess.CalledProcessError as error:
            raise ValueError(f'{error.stderr.strip()}\n'
                             'Verify the upstream checkout and supply its full SHA with --repo-revision.') from error
    if re.fullmatch(r'(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})', revision) is None:
        raise ValueError('--repo-revision must be a full Git commit SHA.')
    return revision.lower()


def verify_exports(args, pairs, timing):
    for scan, ref in pairs:
        for path in prediction_paths(args, scan, ref):
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f'Missing or empty exported file: {path}')
    with (args.output / 'runtime_per_view.csv').open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    expected = {(scan, ref, spec['light'], repeat) for (scan, ref), spec in timing.items()
                for repeat in range(1, 4)}
    keys = [(r['scan'], int(r['view']), int(r['light']), int(r['repeat'])) for r in rows]
    values = np.array([[float(r['forward_ms']), float(r['peak_allocated_mib'])] for r in rows])
    if not expected or len(keys) != len(expected) or set(keys) != expected:
        raise ValueError('Timing CSV must contain exactly the three recorded repeats of each selected reference.')
    if not (np.isfinite(values) & (values > 0)).all():
        raise ValueError('Timing CSV contains an invalid latency or memory measurement.')


def write_protocol(args, setup, pairs, timing, revision, model_options, torch):
    details = dict(
        model=args.model, repo=str(args.repo), revision=revision,
        checkpoint=str(args.checkpoint), checkpoint_sha256=checkpoint_hash(args.checkpoint),
        checkpoint_settings=model_options, input_protocol=setup,
        gpu=torch.cuda.get_device_name(0), pytorch=torch.__version__, cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), dtype='float32', autocast=False, tf32=False,
        cudnn_benchmark=False, warmup=10, repeats=3, image_tensor_shape=[1, 5, 3, 512, 640],
        samples=[{**spec, 'sources': pairs[key]} for key, spec in timing.items()],
        measurement='CUDA events around model forward; input transfer and data loading excluded',
    )
    (args.output / 'runtime_protocol.json').write_text(json.dumps(details, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=('UCS-Net', 'SnowMVSNet', 'GoMVS'))
    parser.add_argument('--gomvs-dtu', type=Path, help='Original 1600 x 1200 DTU camera root for GoMVS normals.')
    parser.add_argument('--normal-root', type=Path, help='GoMVS test normal maps.')
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--snow-options', type=Path, help='JSON list of the official SnowMVSNet checkpoint flags.')
    parser.add_argument('--repo-revision', help='Verified full commit SHA if the upstream .git directory is unavailable.')
    parser.add_argument('--recover-protocol', action='store_true',
                        help='Write the missing protocol for complete UCS-Net predictions and timings from this GPU.')
    args = parser.parse_args()
    if args.model == 'GoMVS' and not (args.normal_root and args.gomvs_dtu):
        parser.error('GoMVS requires --normal-root and --gomvs-dtu.')
    if args.recover_protocol and args.model != 'UCS-Net':
        parser.error('--recover-protocol currently supports UCS-Net only.')
    if args.model == 'SnowMVSNet' and args.snow_options is None:
        parser.error('Supply the flags for the released SnowMVSNet checkpoint via --snow-options.')
    for attr in ('repo', 'checkpoint', 'input', 'output'):
        setattr(args, attr, getattr(args, attr).resolve())
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    try:
        revision = repository_revision(args.repo, args.repo_revision)
    except ValueError as error:
        parser.error(str(error))
    setup = read_json(args.input / 'input_protocol.json')
    if (setup['light'], setup['inference_views'], setup['image_wh']) != (3, 5, [640, 512]):
        raise ValueError('This benchmark expects five views, lighting 3, and 640 x 512 input.')
    pairs = staged_pairs(args.input, setup['scans'])
    timing = {(s['scan'], s['view']): s for s in read_json(TIMING_SAMPLES) if s['scan'] in setup['scans']}

    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error('Expose one CUDA GPU. For recovery, use the same device and Python environment as the run.')
    if args.recover_protocol:
        verify_exports(args, pairs, timing)
        path = args.output / 'runtime_protocol.json'
        if path.exists():
            parser.error(f'{path} already exists.')
        write_protocol(args, setup, pairs, timing, revision, UCS_SETTINGS, torch)
        print(f'UCS-Net: recovered {path} from {len(pairs)} predictions and {3 * len(timing)} timings.')
        return

    poses = {
        key: np.loadtxt(args.input / key[0] / 'cams' / f'{key[1]:08d}_cam.txt',
                        skiprows=1, max_rows=4)
        for key in pairs
    }

    from torch.utils.data import DataLoader

    sys.path.insert(0, str(args.repo))
    adapter = {'UCS-Net': ucs_adapter, 'SnowMVSNet': snow_adapter, 'GoMVS': gomvs_adapter}[args.model]
    dataset, model, sample, to_gpu, get_depth, write_pfm, model_options = adapter(args)
    torch.manual_seed(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    model = model.float().cuda().eval()

    args.output.mkdir(parents=True, exist_ok=True)
    timed, seen = {}, set()
    with torch.inference_mode():
        for batch in DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0):
            scan, ref, sources, cameras = sample(batch)
            key = scan, ref
            if key not in pairs or key in seen or (sources is not None and sources != pairs[key]):
                raise ValueError(f'{key}: unexpected reference or source views from the official loader.')
            images = batch['imgs']
            if args.model == 'SnowMVSNet' and isinstance(images, (list, tuple)):
                # general_eval4 returns one CHW tensor per view. Keep the native list for forward.
                images = torch.stack(images, dim=1)
            if tuple(images.shape) != (1, 5, 3, 512, 640) or images.dtype != torch.float32:
                raise ValueError(f'{key}: unexpected model input {tuple(images.shape)}, {images.dtype}.')
            expected_poses = [poses[scan, frame] for frame in (ref, *pairs[key])]
            if not np.allclose(cameras[:, 0], expected_poses, rtol=0, atol=1e-4):
                raise ValueError(f'{key}: the official loader changed the camera order or extrinsics.')
            gpu = to_gpu(batch)
            output = model(*gpu)
            depth = get_depth(output)[0].detach().cpu().numpy()
            if depth.ndim != 2:
                raise ValueError(f'{key}: expected a two-dimensional depth map.')
            if args.model in ('GoMVS', 'SnowMVSNet') and (depth.shape != (512, 640) or not np.isfinite(depth).all()
                                          or not (depth > 0).any()):
                raise ValueError(f'{key}: invalid {args.model} depth output.')
            save_prediction(args, scan, ref, depth, cameras[0], write_pfm)
            del output, gpu
            seen.add(key)
            if key in timing:
                timed[key] = timing[key], partial(to_gpu, batch)
            if len(seen) % 49 == 0:
                print(f'{args.model}: {len(seen)}/{len(pairs)} predictions.', flush=True)
        if seen != pairs.keys() or timed.keys() != timing.keys():
            raise ValueError('The official loader did not cover every reference and timing sample.')
        rows = measure(torch, model, [timed[key] for key in timing])
    with (args.output / 'runtime_per_view.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_protocol(args, setup, pairs, timing, revision, model_options, torch)
    print(f'{args.model}: exported predictions and same-protocol CUDA timings.')


if __name__ == '__main__':
    main()
