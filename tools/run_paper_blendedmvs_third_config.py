"""Evaluate configuration 2 and compare it with two completed BlendedMVS runs."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from paper_tables import ROOT
from tools.blendedmvs_metrics import METRICS, REGIONS, aggregate, geometry_maps, region_metrics
from tools.eval_blendedmvs import MVSDataset, NAMES as OLD_CONFIGS, infer, sha256, write_csv, write_json
from tools.paper_configs import BY_NAME


SERIES = ('View5', 'View3')
HISTORY = ROOT / 'outputs/cross_dataset/BlendedMVS'
OUTPUT = ROOT / 'outputs/first_batch_existing_weights/blendedmvs_three_configs'
NEW = '配置2'
LABELS = ('参照配置', NEW, '跨域比较配置')
PAIRS = ((LABELS[0], LABELS[1]), (LABELS[0], LABELS[2]), (LABELS[1], LABELS[2]))
TABLE_METRICS = ('abs', 'abs_rel', 'rel_acc2', 'rel_acc5')
SETTINGS = (
    'eval_nviews', 'numdepth', 'interval_scale', 'max_width', 'max_height', 'normalize_depth_max',
    'stage1_dnum', 'stage1_iscale', 'stage2_dnum', 'stage2_iscale', 'stage3_dnum', 'stage3_iscale',
    'range_sigma_scale', 'range_min_scale', 'range_max_scale', 'hypothesis_residual_scale',
    'occ_abs_tol', 'occ_rel_tol', 'large_disp_pct',
)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        yield from csv.DictReader(handle)


def population(path, identity):
    result = {}
    for r in read_csv(path):
        key = r['scene'], int(r['view'])
        if (r['analysis_config'], r['raw_model_type'], r['raw_abc_code'], r['depth_unit']) != (
                identity['analysis_config'], identity['raw_model_type'], identity['raw_abc_code'], 'scene_normalized'):
            raise ValueError(f'{path}: model identity or depth unit differs')
        regions = result.setdefault(key, {})
        if r['region'] in regions:
            raise ValueError(f"{path}: repeated row {key}/{r['region']}")
        regions[r['region']] = int(r['pixels'])
    if not result or any(r.keys() != set(REGIONS) or r['full'] <= 0 for r in result.values()):
        raise ValueError(f'{path}: missing samples or evaluation regions')
    return result


def read_history(folder, series):
    protocol_path = folder / 'protocol.json'
    prior = json.loads(protocol_path.read_text(encoding='utf-8'))
    if (prior['dataset'] != 'BlendedMVS' or not prior['completed'] or prior['debug_subset']
            or prior['settings']['series'] != series or prior['settings']['eval_nviews'] != 5
            or len(prior['scenes']) != 113 or prior['evaluated_samples'] != 17817):
        raise ValueError(f'{protocol_path}: expected the completed 113-scene, 17817-view run')
    identities = {r['analysis_config']: r for r in prior['checkpoints']}
    if identities.keys() != set(OLD_CONFIGS):
        raise ValueError('Expected the two historical configurations')
    populations, summaries, per_scene = [], {}, {}
    hashes = {'protocol': sha256(protocol_path)}
    for label, old in zip((LABELS[0], LABELS[2]), OLD_CONFIGS):
        folder0 = folder / old / 'exported_metrics'
        paths = {name: folder0/f'{name}.csv' for name in ('all_metrics', 'summary_metrics', 'per_scene_metrics')}
        hashes[label] = {name: sha256(path) for name, path in paths.items()}
        populations.append(population(paths['all_metrics'], identities[old]))
        summaries[label] = list(read_csv(paths['summary_metrics']))
        per_scene[label] = list(read_csv(paths['per_scene_metrics']))
    if (populations[0] != populations[1] or len(populations[0]) != prior['evaluated_samples']
            or {k[0] for k in populations[0]} != set(prior['scenes'])):
        raise ValueError('Historical runs differ in sample keys, region pixel counts or scene count')
    return prior, populations[0], summaries, per_scene, hashes


def measure_scene(dataset, indices, settings, model, reference, identity):
    rows = []
    for idx in indices:
        sample = dataset[idx]
        key = sample['scene'], int(sample['view'])
        masks = geometry_maps(sample, settings.occ_abs_tol, settings.occ_rel_tol, settings.large_disp_pct)['masks']
        if {r: int(masks[r].sum()) for r in REGIONS} != reference[key]:
            raise ValueError(f'{key}: region pixel counts differ from the historical runs')
        prediction = infer(model, sample, 'cuda')
        for region in REGIONS:
            metrics = region_metrics(prediction['pred'], sample['depth'], masks[region],
                                     prediction['coverage'], prediction['widths'])
            rows.append(dict(analysis_config=NEW, raw_model_type=identity['raw_model_type'],
                             raw_abc_code=identity['raw_abc_code'], scene=key[0], view=key[1], region=region,
                             source_views=' '.join(map(str, sample['source_views'])),
                             image_width=sample['depth'].shape[1], image_height=sample['depth'].shape[0],
                             scene_scale=sample['scene_scale'], depth_unit='scene_normalized', **metrics))
    return rows


def atomic_csv(path, rows):
    temporary = path.with_suffix('.tmp')
    write_csv(temporary, rows)
    temporary.replace(path)


def evaluate(args, series, prior, reference, hashes, output):
    import torch
    from models.model_variants import get_model_variant
    from tools.eval_region_metrics_dtu_yao import build_model, load_checkpoint

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for configuration 2 evaluation')
    config = BY_NAME['Base+B']
    variant = get_model_variant(config.model_type)
    if variant.code != config.csv_code:
        raise ValueError('Configuration 2 no longer matches the recorded model definition')
    settings = SimpleNamespace(**{k:prior['settings'][k] for k in SETTINGS},
                               model_type=config.model_type, vismode='soft')
    checkpoint = (Path(args.checkpoint_root) /
                  f'{config.model_type}_{series.lower()}' / prior['settings']['checkpoint_name']).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    scene_list = output / 'scenes.txt'
    scene_list.write_text('\n'.join(prior['scenes'])+'\n', encoding='utf-8')
    dataset = MVSDataset(args.testpath, str(scene_list), 'test', settings.eval_nviews,
                         settings.numdepth, settings.interval_scale, max_width=settings.max_width,
                         max_height=settings.max_height, normalize_depth_max=settings.normalize_depth_max)
    by_scene = {scene: [] for scene in prior['scenes']}
    keys = {(scene, view) for scene, view, _ in dataset.metas}
    if keys != reference.keys() or len(keys) != len(dataset):
        raise ValueError('Current dataset differs from the historical reference-view list')
    if len(dataset) != prior['eligible_samples'] or dataset.skipped != prior['excluded_samples']:
        raise ValueError('Current eligible or excluded samples differ from the historical protocol')
    if any(not np.isclose(dataset.scene_scales[s], float(prior['scene_scales'][s]), rtol=1e-10, atol=0)
           for s in dataset.scenes):
        raise ValueError('Current scene normalization differs from the historical protocol')
    for idx, (scene, _, _) in enumerate(dataset.metas):
        by_scene[scene].append(idx)

    identity = dict(analysis_config=NEW, raw_model_type=config.model_type, raw_abc_code=variant.code,
                    checkpoint=str(checkpoint), sha256=sha256(checkpoint))
    protocol = dict(dataset='BlendedMVS', series=series, sample_count=len(dataset), scenes=dataset.scenes,
                    data_root=str(dataset.root), settings=vars(settings), scene_scales=dataset.scene_scales,
                    excluded_samples=dataset.skipped, configuration=identity, historical_sources=hashes,
                    evaluator_sha256=sha256(Path(__file__)), torch=torch.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0))
    target = output / 'configuration2_protocol.json'
    if target.is_file():
        if json.loads(target.read_text(encoding='utf-8')) != protocol:
            raise ValueError(f'{target}: cannot resume with a changed protocol; use a new --outdir')
    else:
        write_json(target, protocol)
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = build_model(settings)
    load_checkpoint(model, str(checkpoint))
    model = model.cuda().eval()
    rows, per_scene = [], []
    for number, (scene, indices) in enumerate(by_scene.items(), 1):
        path = output / 'configuration2_by_scene' / f'{scene}.csv'
        if path.is_file():
            cached = population(path, identity)
            expected = {(scene, dataset.metas[i][1]) for i in indices}
            if expected != cached.keys() or any(cached[k] != reference[k] for k in expected):
                raise ValueError(f'{path}: cached results differ from this protocol')
            measured = [{**row, 'pixels': int(row['pixels']), **{m:float(row[m]) for m in METRICS}}
                        for row in read_csv(path)]
        else:
            measured = measure_scene(dataset, indices, settings, model, reference, identity)
            atomic_csv(path, measured)
        rows.extend(measured)
        per_scene.extend(dict(row, scene=scene) for row in aggregate(measured))
        print(f'{series}: scene {number}/{len(by_scene)} ({scene}), {len(indices)} views', flush=True)
    return aggregate(rows, scene_mean=True), per_scene, protocol


def paired_tables(summaries, per_scene):
    def keyed(rows, cols, aggregations):
        selected = [row for row in rows if row['aggregation'] in aggregations]
        result = {tuple(row[c] for c in cols):row for row in selected}
        if len(selected) != len(result):
            raise ValueError('Duplicate summary or per-scene rows')
        return result

    overall = {label:keyed(summaries[label], ('aggregation','region'), ('pixel_weighted','scene_mean'))
               for label in LABELS}
    scenes = {label:keyed(per_scene[label], ('region','scene'), ('pixel_weighted',)) for label in LABELS}
    table, paired, per_scene_deltas = [], [], []
    for label in LABELS:
        for group, ref in ((overall[label], overall[LABELS[0]]), (scenes[label], scenes[LABELS[0]])):
            if group.keys() != ref.keys() or any(
                    (int(row['pixels']),int(row['images'])) != (int(ref[k]['pixels']),int(ref[k]['images']))
                    for k,row in group.items()):
                raise ValueError(f'{label}: aggregated evaluation population differs')
        table.extend(dict(configuration=label, aggregation=key[0], region=key[1],
                          images=row['images'], scenes=row['scenes'], pixels=row['pixels'],
                          **{m:float(row[m]) for m in TABLE_METRICS}) for key,row in overall[label].items())
    for reference, comparison in PAIRS:
        a,b = scenes[reference], scenes[comparison]
        for region in REGIONS:
            keys = sorted(key for key in a if key[0]==region)
            if not keys:
                continue
            boot = np.random.default_rng(42).integers(len(keys), size=(10000,len(keys)))
            for m in TABLE_METRICS:
                delta = np.array([float(b[k][m])-float(a[k][m]) for k in keys])
                if not np.isfinite(delta).all():
                    raise ValueError(f'{region}/{m}: invalid paired differences')
                improves = delta > 0 if m.startswith('rel_acc') else delta < 0
                scale = 1 if m=='abs' else 100
                unit = 'scene_normalized' if m=='abs' else 'pp'
                tied = int((delta==0).sum())
                low,high = np.quantile(delta[boot].mean(axis=1)*scale, (.025,.975))
                paired.append(dict(region=region, reference=reference, comparison=comparison, metric=m,
                                   scenes=len(keys), improved=int(improves.sum()),
                                   worsened=len(keys)-int(improves.sum())-tied, tied=tied,
                                   mean_delta=float(delta.mean()*scale), ci95_low=float(low),
                                   ci95_high=float(high), delta_unit=unit))
                per_scene_deltas.extend(dict(scene=k[1], region=region, reference=reference, comparison=comparison,
                                             metric=m, pixels=a[k]['pixels'], delta=float(v*scale),
                                             delta_unit=unit) for k,v in zip(keys,delta))
    return table, paired, per_scene_deltas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--testpath', help='BlendedMVS root containing scene directories')
    p.add_argument('--checkpoint_root', default='checkpoints/dtu')
    p.add_argument('--history_root', type=Path, default=HISTORY)
    p.add_argument('--outdir', type=Path, default=OUTPUT)
    p.add_argument('--series', choices=('all', *SERIES), default='all')
    p.add_argument('--audit_only', action='store_true', help='check historical CSVs without GPU or dataset')
    args = p.parse_args()
    if not args.testpath and not args.audit_only:
        p.error('--testpath is required for configuration 2 inference')
    for series in SERIES if args.series=='all' else (args.series,):
        prior, reference, summaries, per_scene, hashes = read_history(args.history_root/series, series)
        print(f'{series}: verified {len(reference)} historical views with matching per-region pixel counts')
        if args.audit_only:
            continue
        output = args.outdir / series
        summaries[NEW], per_scene[NEW], protocol = evaluate(args, series, prior, reference, hashes, output)
        table, paired, deltas = paired_tables(summaries, per_scene)
        atomic_csv(output/'configuration2_per_scene_metrics.csv', per_scene[NEW])
        atomic_csv(output/'three_config_summary.csv', table)
        atomic_csv(output/'three_config_paired_summary.csv', paired)
        atomic_csv(output/'three_config_per_scene.csv', deltas)
        write_json(output/'comparison_protocol.json', dict(
            series=series, samples=len(reference), scene_count=len(prior['scenes']),
            existing_configurations=prior['checkpoints'], configuration2=protocol['configuration'],
            historical_sources=hashes, bootstrap_replicates=10000, bootstrap_seed=42,
            paired_difference='comparison minus reference; percent metrics use percentage points'))
        print(f'{series}: three-configuration summaries written to {output}', flush=True)


if __name__=='__main__':
    main()
