"""Inference benchmark: time, memory and energy per photo, one CSV row per model - all in one run.

    .venv\\Scripts\\python.exe code_new\\tools\\bench_inference.py ^
        --photos training-data\\refuge_benchmarking\\Test400 --n 50 ^
        --definitor training-runs\\definitor_cpu\\accepted\\cycle_00.pth ^
                    _archive\\20261221_152140\\training-runs\\definitor_cpu\\accepted\\cycle_02.pth ^
        [--classifier training-runs\\classifier_x\\final_model.pth]

What is run per photo is the real inference: definitor -> disc candidates -> crop of every candidate ->
classifier (if given). Photos are read into memory first, so disk speed does not count.
Every --definitor model runs in its own fresh process (memory peaks do not mix), one after another:
    1. load the model(s), report RAM after loading
    2. --warmup photos, not counted (first calls are slow everywhere)
    3. --idle seconds of doing nothing with the models loaded: the baseline power
    4. --n photos (cycled, --repeat times), timed per stage, energy and peak memory measured

Energy - every source found on the machine is used, and named in the CSV:
    rapl   Linux, Intel/AMD CPU: the CPU's own energy counter (may need: sudo, or
           chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj)
    nvml   NVIDIA GPU: the driver's energy counter (pip install nvidia-ml-py)
    lhm    Windows: CPU package power from LibreHardwareMonitor - start it AS ADMINISTRATOR and keep it
           open during the run (pip install wmi). Sampled twice a second.
    meter  a plug-in power meter: give its readings with --meter-idle W and --meter-load W (watch it
           during step 3 and step 4) - the whole device, the most defensible number
J/photo = energy during step 4 / photos;  net J/photo = minus the idle baseline for the same time.

Memory: peak RAM of the process (Windows peak working set / Linux max RSS, needs psutil) and, on CUDA,
peak GPU memory from PyTorch. Model size: parameter count and file size.

Output: one row per model appended to --out (default benchmark-runs/inference_bench.csv), plus the
machine (CPU, cores, RAM, OS, torch, threads) so rows from different PCs can be put side by side.
"""
import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


# ── energy sources ───────────────────────────────────────────────────────────────────
class Rapl:
    name = 'rapl'

    def __init__(self):
        base = Path('/sys/class/powercap')
        self.zones = []
        if base.is_dir():
            for z in sorted(base.glob('intel-rapl:*')):
                if z.name.count(':') == 1 and (z / 'energy_uj').exists():       # packages only
                    try:
                        int((z / 'energy_uj').read_text())
                        mx = int((z / 'max_energy_range_uj').read_text())
                        self.zones.append((z / 'energy_uj', mx))
                    except (OSError, ValueError):
                        pass
        self.ok = bool(self.zones)

    def read(self):
        return [int(p.read_text()) for p, _ in self.zones]

    def start(self):
        self.t0, self.e0 = time.perf_counter(), self.read()

    def stop(self):
        e1 = self.read()
        j = 0.0
        for (_, mx), a, b in zip(self.zones, self.e0, e1):
            j += ((b - a) if b >= a else (b + mx - a)) / 1e6
        return j, time.perf_counter() - self.t0


class Nvml:
    name = 'nvml'

    def __init__(self):
        self.ok = False
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
            [pynvml.nvmlDeviceGetTotalEnergyConsumption(h) for h in self.h]
            self.ok = bool(self.h)
        except Exception:                                                     # noqa: BLE001
            pass

    def start(self):
        self.t0 = time.perf_counter()
        self.e0 = [self.nv.nvmlDeviceGetTotalEnergyConsumption(h) for h in self.h]

    def stop(self):
        e1 = [self.nv.nvmlDeviceGetTotalEnergyConsumption(h) for h in self.h]
        return sum(b - a for a, b in zip(self.e0, e1)) / 1000.0, time.perf_counter() - self.t0


class Lhm:
    """LibreHardwareMonitor over WMI: CPU package power, sampled in a thread and integrated"""
    name = 'lhm'

    def __init__(self):
        self.ok = False
        if platform.system() != 'Windows':
            return
        try:
            import pythoncom  # noqa: F401
            import wmi
            self.wmi = wmi
            if self._power(wmi.WMI(namespace=r'root\LibreHardwareMonitor')) is not None:
                self.ok = True
        except Exception:                                                     # noqa: BLE001
            pass

    @staticmethod
    def _power(c):
        vals = [float(s.Value) for s in c.Sensor(SensorType='Power')
                if 'package' in (s.Name or '').lower() and 'cpu' in (s.Parent or '').lower()]
        return sum(vals) if vals else None

    def _loop(self):
        import pythoncom
        pythoncom.CoInitialize()
        c = self.wmi.WMI(namespace=r'root\LibreHardwareMonitor')
        last = time.perf_counter()
        while not self.stop_flag.is_set():
            p = self._power(c)
            now = time.perf_counter()
            if p is not None:
                self.j += p * (now - last)
            last = now
            self.stop_flag.wait(0.5)

    def start(self):
        self.j, self.t0 = 0.0, time.perf_counter()
        self.stop_flag = threading.Event()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def stop(self):
        self.stop_flag.set()
        self.th.join()
        return self.j, time.perf_counter() - self.t0


def energy_sources():
    return [s for s in (Rapl(), Nvml(), Lhm()) if s.ok]


def measure(sources, fn):
    """run fn() while every source measures -> {name: (joules, seconds)}"""
    for s in sources:
        s.start()
    fn()
    return {s.name: s.stop() for s in sources}


# ── memory ───────────────────────────────────────────────────────────────────────────
def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        return float('nan')


def peak_rss_mb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        if hasattr(mi, 'peak_wset'):
            return mi.peak_wset / 2**20                     # Windows
    except ImportError:
        pass
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2**20 if sys.platform == 'darwin' else r / 1024
    except ImportError:
        return float('nan')


def machine():
    info = {'os': platform.platform(), 'cpu': platform.processor() or platform.machine(),
            'cores': os.cpu_count()}
    try:
        import psutil
        info['ram_gb'] = round(psutil.virtual_memory().total / 2**30, 1)
        info['physical_cores'] = psutil.cpu_count(logical=False)
    except ImportError:
        pass
    if platform.system() == 'Windows':
        try:
            out = subprocess.run(['wmic', 'cpu', 'get', 'name'], capture_output=True, text=True, timeout=10).stdout
            name = [x.strip() for x in out.splitlines() if x.strip() and x.strip() != 'Name']
            if name:
                info['cpu'] = name[0]
        except Exception:                                                     # noqa: BLE001
            pass
    elif Path('/proc/cpuinfo').exists():
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                info['cpu'] = line.split(':', 1)[1].strip()
                break
    return info


# ── one model, in its own process ────────────────────────────────────────────────────
def child(a):
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from surgical import pipeline as P
    from surgical.data import list_images

    def source_photos(root):
        return [p for p in list_images(root) if not p.stem.endswith(('_masked', '.mask')) and '_wrong' not in p.stem]

    if a.threads:
        torch.set_num_threads(a.threads)
    photos = source_photos(Path(a.photos))[: a.n]
    if not photos:
        raise SystemExit(f"no photos in {a.photos}")
    imgs = [np.asarray(Image.open(p).convert('RGB')) for p in photos]
    rss0 = rss_mb()
    dev = a.device
    t = time.perf_counter()
    defi = P.DefinitorRunner(a.child_definitor, dev)
    cls = P.ClassifierRunner(a.classifier, dev) if a.classifier else None
    load_s = time.perf_counter() - t
    rss_loaded = rss_mb()
    if dev.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()

    stage = {'definitor': 0.0, 'islands_crops': 0.0, 'classifier': 0.0}
    per_photo, n_islands = [], 0

    def one(rgb, count=True):
        nonlocal n_islands
        t0 = time.perf_counter()
        prob = defi.probability(rgb)
        if dev.startswith('cuda'):
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        H, W = prob.shape                                    # clean-up on <= 1024 px, as make_masks.py
        f = min(1.0, 1024 / max(H, W))
        small = cv2.resize(prob, (round(W * f), round(H * f)), interpolation=cv2.INTER_AREA) if f < 1 else prob
        isl = P.find_islands(small, defi.threshold)
        crops = []
        for i in isl:
            if f < 1:
                i.mask = cv2.resize(i.mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            _, c = P.crop_island(rgb, i)
            if c is not None:
                crops.append(c)
        t2 = time.perf_counter()
        if cls is not None and crops:
            cls.predict(crops)
            if dev.startswith('cuda'):
                torch.cuda.synchronize()
        t3 = time.perf_counter()
        if count:
            stage['definitor'] += t1 - t0
            stage['islands_crops'] += t2 - t1
            stage['classifier'] += t3 - t2
            per_photo.append(t3 - t0)
            n_islands += len(isl)

    for k in range(a.warmup):
        one(imgs[k % len(imgs)], count=False)

    sources = energy_sources()
    idle = measure(sources, lambda: time.sleep(a.idle)) if a.idle > 0 else {}
    run = measure(sources, lambda: [one(im) for _ in range(a.repeat) for im in imgs])
    n = len(per_photo)

    row = {'definitor': str(a.child_definitor), 'definitor_params': defi.describe()['params'],
           'definitor_mb': round(Path(a.child_definitor).stat().st_size / 2**20, 2),
           'classifier': a.classifier or '', 'classifier_params': cls.describe()['params'] if cls else '',
           'classifier_mb': round(Path(a.classifier).stat().st_size / 2**20, 2) if cls else '',
           'device': dev, 'torch': torch.__version__, 'threads': torch.get_num_threads(),
           'photos': n, 'mean_photo_px': int(np.mean([im.shape[0] * im.shape[1] for im in imgs])),
           'islands_per_photo': round(n_islands / n, 2), 'load_s': round(load_s, 2),
           's_per_photo': round(float(np.mean(per_photo)), 4),
           's_p50': round(float(np.percentile(per_photo, 50)), 4),
           's_p95': round(float(np.percentile(per_photo, 95)), 4),
           's_definitor': round(stage['definitor'] / n, 4), 's_islands_crops': round(stage['islands_crops'] / n, 4),
           's_classifier': round(stage['classifier'] / n, 4),
           'ram_photos_mb': round(rss0, 1), 'ram_loaded_mb': round(rss_loaded, 1),
           'ram_models_mb': round(rss_loaded - rss0, 1), 'ram_peak_mb': round(peak_rss_mb(), 1),
           'gpu_peak_mb': round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev.startswith('cuda') else ''}
    names = []
    for name, (j, s) in run.items():
        ij, isec = idle.get(name, (math.nan, math.nan))
        idle_w = ij / isec if isec else math.nan
        names.append(name)
        row[f'{name}_idle_w'] = round(idle_w, 2)
        row[f'{name}_run_w'] = round(j / s, 2)
        row[f'{name}_j_per_photo'] = round(j / n, 3)
        row[f'{name}_net_j_per_photo'] = round((j - idle_w * s) / n, 3) if not math.isnan(idle_w) else ''
    if a.meter_idle is not None and a.meter_load is not None:
        tot = sum(per_photo)
        names.append('meter')
        row.update({'meter_idle_w': a.meter_idle, 'meter_run_w': a.meter_load,
                    'meter_j_per_photo': round(a.meter_load * tot / n, 3),
                    'meter_net_j_per_photo': round((a.meter_load - a.meter_idle) * tot / n, 3)})
    row['energy_sources'] = '+'.join(names) or 'none'
    print('RESULT ' + json.dumps(row))


# ── parent: one child per model, collect, write CSV ───────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--photos', required=True, help='folder with (prepared) fundus photos')
    ap.add_argument('--definitor', nargs='+', default=[], help='one or more definitor model files')
    ap.add_argument('--classifier', default=None, help='classifier model file (optional: full pipeline)')
    ap.add_argument('--n', type=int, default=50, help='photos used (default 50)')
    ap.add_argument('--repeat', type=int, default=1, help='passes over the photos (more = steadier energy)')
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--idle', type=float, default=20, help='seconds of idle baseline (0 = none)')
    ap.add_argument('--device', default='cpu', help='cpu or cuda')
    ap.add_argument('--threads', type=int, default=0, help='torch CPU threads (0 = torch default)')
    ap.add_argument('--meter-idle', type=float, default=None, help='plug meter watts while idle (step 3)')
    ap.add_argument('--meter-load', type=float, default=None, help='plug meter watts while running (step 4)')
    ap.add_argument('--label', default='', help='free text for the CSV, e.g. "home PC, on battery"')
    ap.add_argument('--out', default='benchmark-runs/inference_bench.csv')
    ap.add_argument('--child-definitor', default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.child_definitor:
        child(a)
        return
    if not a.definitor:
        sys.exit("give at least one --definitor model")
    for m in a.definitor + ([a.classifier] if a.classifier else []):
        if not Path(m).is_file():
            sys.exit(f"model not found: {m}")

    srcs = energy_sources()
    print("energy sources here: " + (', '.join(s.name for s in srcs) or 'none found') +
          (' + meter' if a.meter_idle is not None else ''))
    if not srcs and a.meter_idle is None:
        print("  no energy reading - Linux: RAPL readable? GPU: pip install nvidia-ml-py. Windows: run "
              "LibreHardwareMonitor as administrator + pip install wmi. Or use a plug meter (--meter-idle/--meter-load).")
    try:
        import psutil  # noqa: F401
    except ImportError:
        print("  pip install psutil for RAM figures")

    mach = machine()
    rows = []
    for m in a.definitor:
        print(f"\n== {m}: load, {a.warmup} warm-up photos, {a.idle:.0f} s idle baseline, then {a.n} x {a.repeat} photos")
        if a.meter_idle is not None:
            print("   watch the plug meter: idle while it says 'idle', then during the run")
        cmd = [sys.executable, str(Path(__file__).resolve()), '--photos', a.photos, '--n', str(a.n),
               '--repeat', str(a.repeat), '--warmup', str(a.warmup), '--idle', str(a.idle),
               '--device', a.device, '--threads', str(a.threads), '--child-definitor', m]
        if a.classifier:
            cmd += ['--classifier', a.classifier]
        if a.meter_idle is not None and a.meter_load is not None:
            cmd += ['--meter-idle', str(a.meter_idle), '--meter-load', str(a.meter_load)]
        pr = subprocess.run(cmd, capture_output=True, text=True)
        res = [l for l in pr.stdout.splitlines() if l.startswith('RESULT ')]
        if pr.returncode != 0 or not res:
            print(pr.stdout[-2000:] + pr.stderr[-3000:])
            print(f"   FAILED: {m}")
            continue
        row = {'time': time.strftime('%Y-%m-%d %H:%M'), 'label': a.label, **mach, **json.loads(res[-1][7:])}
        rows.append(row)
        e = [f"{k[:-12]} {row[k]} J" for k in row if k.endswith('_j_per_photo') and not k.endswith('net_j_per_photo')]
        print(f"   {row['s_per_photo']} s/photo (definitor {row['s_definitor']}, islands+crops {row['s_islands_crops']}, "
              f"classifier {row['s_classifier']}), {row['definitor_params']:,} params, RAM peak {row['ram_peak_mb']} MB"
              + (f", energy/photo: {', '.join(e)}" if e else ''))

    if not rows:
        sys.exit("no results")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    old, keys = [], []
    if out.exists():
        with open(out, encoding='utf-8-sig', newline='') as f:
            rd = csv.DictReader(f)
            old, keys = list(rd), list(rd.fieldnames or [])
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, restval='')
        w.writeheader(); w.writerows(old + rows)
    print(f"\n{len(rows)} row(s) added -> {out}")


if __name__ == '__main__':
    main()
