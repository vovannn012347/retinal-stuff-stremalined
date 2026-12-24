"""Compression comparison: runs every network through the same stages, in order, each stage taking its input
from the one before, then scores everything on the same benchmark.

    python code_new/orchestrate_compare.py --config code_new/configs/compare.yaml
    python code_new/orchestrate_compare.py --config code_new/configs/compare.yaml --only vgg16,mobilenetv3
    python code_new/orchestrate_compare.py --config ... --restart-stalled     # continue runs the watchdog stopped
    python code_new/orchestrate_compare.py --config ... --benchmark-only      # only (re)score finished models
    python code_new/orchestrate_compare.py --config ... --dry-run             # print the commands, run nothing

Per network (same seed for all):
  1. dense      transfer training from ImageNet weights until the gate accepts (no slicing)
  2. butcher    Butcher Slicing from the dense model: cut at once, recover, repeat until recovery fails
  3. surgical   Surgical Slicing from the same dense model: ramp, penalty, cut, recover, repeat until it fails
  4. scratch    for every size reached by butcher and by surgical: the same shape with random weights,
                trained until the gate accepts
  5. benchmark  every accepted model on every benchmark set + parameters, file size, CPU time per image
                -> <output>/results.csv

Every stage is a normal training run (training-runs/<prefix>_<network>_<stage>), so it can be watched,
stopped (Ctrl+C) and continued: starting this script again resumes unfinished runs and skips finished ones.
A run stopped by the long-term plateau watchdog counts as finished (its last accepted model is used);
--restart-stalled resumes those instead.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from surgical.config import load_config, resolve_path, REPO_ROOT         # noqa: E402


def run_dir_of(cfg_train, name):
    return resolve_path(cfg_train.run.output_root) / name


def train(cc, base_sets, name, sets, args, log):
    """one training run; resumes / skips as needed. -> run_result dict or None"""
    rd = run_dir_of(cc['_train_cfg'], name)
    res = rd / 'run_result.json'
    if res.is_file():
        r = json.loads(res.read_text(encoding='utf-8'))
        if not (r.get('stalled') and args.restart_stalled):
            log(f"  {name}: finished earlier ({r.get('reason')})")
            return r
    resume = (rd / 'state_last.pth').is_file() or (rd / 'backups').is_dir()
    cmd = [sys.executable, str(CODE / 'train_surgical.py'), '--config', str(cc['_train_path'])]
    for s in base_sets + sets + [f"run.name={name}"]:
        cmd += ['--set', s]
    if resume:
        cmd.append('--resume')
    log(f"  {name}: {'resume' if resume else 'start'}\n    " + ' '.join(cmd))
    if args.dry_run:
        return None
    rc = subprocess.call(cmd, cwd=str(REPO_ROOT))
    if rc != 0 or not res.is_file():
        log(f"  {name}: stopped (exit code {rc}) - start this script again to continue")
        sys.exit(rc or 1)
    return json.loads(res.read_text(encoding='utf-8'))


def accepted_levels(result):
    """accepted models after at least one cut (cycle >= 1)"""
    out = []
    for p in (result or {}).get('accepted', []):
        c = int(Path(p).stem.split('_')[-1])
        if c >= 1:
            out.append((c, p))
    return sorted(out)


@torch.no_grad()
def cpu_ms_per_image(model, size, n, threads):
    if threads:
        torch.set_num_threads(threads)
    m = model.to('cpu').eval()
    x = torch.rand(1, 3, size, size) * 2 - 1
    for _ in range(5):
        m(x)
    t = time.perf_counter()
    for _ in range(n):
        m(x)
    return (time.perf_counter() - t) / n * 1000


def benchmark(cc, net, models, log):
    """models: [(stage, level, path)] -> rows appended to results.csv (old rows of this network replaced)"""
    from surgical.config import pick_device
    from surgical.tasks import get_task, load_model_any
    from evaluate import evaluate_dataset
    bcfg = load_config(cc['_bench_path'], [f"device.type={cc.get('device', 'auto')}"])
    task = get_task(bcfg, log=lambda *a: None)
    dev = pick_device(bcfg)
    size = int(bcfg.preprocess.size)
    bm = cc.get('benchmark', {}) or {}
    rows = []
    for stage, level, path in models:
        model = load_model_any(path)
        params = sum(p.numel() for p in model.parameters())
        ck = torch.load(path, map_location='cpu', weights_only=False)
        orig = ck.get('orig_params') or params
        ms = cpu_ms_per_image(model, size, int(bm.get('cpu_timing_images', 50)), int(bm.get('cpu_threads', 0)))
        model.to(dev)
        for ds in bcfg.datasets:
            m, n = evaluate_dataset(task, model, ds, dev, int(bm.get('batch_size', 8)))
            row = {'network': net, 'stage': stage, 'level': level, 'params': params,
                   'param_ratio': round(params / orig, 4), 'file_mb': round(Path(path).stat().st_size / 2 ** 20, 2),
                   'cpu_ms_per_image': round(ms, 2), 'dataset': ds.get('name'), 'images': n, 'model': str(path)}
            row.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()
                        if isinstance(v, (int, float))})
            rows.append(row)
            log(f"    {stage:8s} c{level:02d} {ds.get('name'):18s} {task.short(m)} | {params:,} params, {ms:.1f} ms/img CPU")
    out = resolve_path(cc['output']) / 'results.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    old = []
    if out.is_file():
        with open(out, encoding='utf-8', newline='') as f:
            old = [r for r in csv.DictReader(f) if r.get('network') != net]
    allrows = old + rows
    fields = []
    for r in allrows:
        fields += [k for k in r if k not in fields]
    with open(out, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(allrows)
    log(f"  -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--only', help='comma-separated network names from the config')
    ap.add_argument('--restart-stalled', action='store_true')
    ap.add_argument('--benchmark-only', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    cpath = Path(args.config)
    if not cpath.exists():
        cpath = CODE / args.config
    cc = dict(load_config(cpath))
    cc['_train_path'] = (cpath.parent / cc['train_config']).resolve()
    cc['_bench_path'] = (cpath.parent / cc['benchmark_config']).resolve()
    cc['_train_cfg'] = load_config(cc['_train_path'])
    out = resolve_path(cc['output'])
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / 'orchestrate.log', 'a', encoding='utf-8')

    def log(*a):
        line = ' '.join(str(x) for x in a)
        print(line, flush=True)
        logf.write(line + '\n'); logf.flush()

    prefix, stages = cc.get('prefix', 'cmp'), cc['stages']
    base = [f"run.seed={cc.get('seed', 1234)}", f"device.type={cc.get('device', 'auto')}"] + list(cc.get('set') or [])
    only = set(args.only.split(',')) if args.only else None
    for net in cc['networks']:
        name = net['name']
        if only and name not in only:
            continue
        log(f"\n=== {name} ===")
        nset = base + list(net.get('set') or [])
        models = []

        dense = train(cc, nset, f"{prefix}_{name}_dense", list(stages['dense']) +
                      [f"model.init={cc.get('dense_init', 'pretrained')}"], args, log) if not args.benchmark_only else \
            _result(cc, f"{prefix}_{name}_dense")
        if args.dry_run and not dense:
            dense = {'final_model': f"<{prefix}_{name}_dense final_model.pth>"}
        if not dense or not dense.get('final_model'):
            log(f"  {name}: no accepted dense model - nothing to slice (see the run's events.log)")
            continue
        models.append(('dense', 0, dense['final_model']))
        sliced = {}
        for method in ('butcher', 'surgical'):
            r = train(cc, nset, f"{prefix}_{name}_{method}", list(stages[method]) +
                      ["model.init=checkpoint", f"model.checkpoint={dense['final_model']}"], args, log) \
                if not args.benchmark_only else _result(cc, f"{prefix}_{name}_{method}")
            sliced[method] = accepted_levels(r)
            models += [(method, c, p) for c, p in sliced[method]]
        if stages.get('scratch') is not None:
            for method, levels in sliced.items():
                for c, p in levels:
                    r = train(cc, nset, f"{prefix}_{name}_scratch_{method}_c{c:02d}", list(stages['scratch']) +
                              ["model.init=scratch_like", f"model.checkpoint={p}"], args, log) \
                        if not args.benchmark_only else _result(cc, f"{prefix}_{name}_scratch_{method}_c{c:02d}")
                    if r and r.get('final_model'):
                        models.append((f"scratch_{method}", c, r['final_model']))
        if args.dry_run:
            continue
        log(f"  benchmark ({len(models)} models)")
        benchmark(cc, name, models, log)
    return 0


def _result(cc, name):
    p = run_dir_of(cc['_train_cfg'], name) / 'run_result.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.is_file() else None


if __name__ == '__main__':
    sys.exit(main())
