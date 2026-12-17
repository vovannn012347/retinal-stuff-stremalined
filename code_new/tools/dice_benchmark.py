"""Dice of the disc definitor on the clinic photos in benchmark-runs/images, run the way the node runs it.

benchmark-runs/images/imageN.jpg are the original clinic photos (1999 x 1333); 70 of them are the same photos
as training-data/source-input/local-images (001АЄЯ01 ...), whose hand-drawn masks are in prepared_512/masks.
benchmark-runs/benchmark_map.csv lists the pairs (image8.jpg has no pair -> no mask -> skipped).

    .venv\\Scripts\\python.exe code_new\\tools\\dice_benchmark.py ^
        --model training-runs\\definitor_cpu_from_x16\\final_model.pth ^
        --split training-runs\\definitor_cpu_from_x16\\split_local_definitor_v1.json ^
        --out benchmark-runs\\dice_benchmark_x9.csv

Pipeline: DefinitorRunner (retina crop, HSV/CLAHE as in prepare.json, network) -> probability on the photo ->
retina box resized to 512 (= the prepared mask frame) -> threshold -> clean_mask (opening + largest blob).
Dice = 2TP / (2TP + FP + FN), every pixel (no boundary tolerance). found = the prediction touches the disc.
--split marks images that were in the run's test split (held_out) vs trained on; leave it out for a model
that never saw these photos (definitor_gpu_holdout).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surgical import enhance as E                     # noqa: E402
from surgical.config import resolve_path              # noqa: E402
from surgical.disc_crop import clean_mask             # noqa: E402
from surgical.pipeline import DefinitorRunner         # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--split', help="the run's split_*.json (marks held_out / trained)")
    ap.add_argument('--images', default='benchmark-runs/images')
    ap.add_argument('--map', default='benchmark-runs/benchmark_map.csv')
    ap.add_argument('--masks', default='training-data/eye-nerve-definitor/prepared_512/masks')
    ap.add_argument('--prepare', default='training-data/eye-nerve-definitor/prepared_512/prepare.json')
    ap.add_argument('--out', default='benchmark-runs/dice_benchmark.csv')
    ap.add_argument('--ceiling', type=float, default=0.85)
    a = ap.parse_args()

    pairs = [(r['benchmark'], r['local']) for r in csv.DictReader(open(resolve_path(a.map), encoding='utf-8-sig'))
             if r['local']]
    test = set(json.loads(Path(resolve_path(a.split)).read_text(encoding='utf-8'))['test']) if a.split else None
    run = DefinitorRunner(str(resolve_path(a.model)), prepare=resolve_path(a.prepare))
    S = int(run.prep['size'])
    rows = []
    for b, l in pairs:
        rgb = cv2.cvtColor(cv2.imdecode(np.fromfile(str(resolve_path(a.images) / b), np.uint8), cv2.IMREAD_COLOR),
                           cv2.COLOR_BGR2RGB)
        timing = {}
        prob = run.probability(rgb, timing)
        x0, y0, x1, y1 = E.retina_box(rgb, run.prep['black_level'])
        p = cv2.resize(prob[y0:y1, x0:x1], (S, S), interpolation=cv2.INTER_LINEAR) >= run.threshold
        p = clean_mask(p, 0.03).astype(bool)
        m = cv2.imdecode(np.fromfile(str(resolve_path(a.masks) / f'{l}.mask.png'), np.uint8), cv2.IMREAD_GRAYSCALE)
        t = cv2.resize(m, (S, S), interpolation=cv2.INTER_NEAREST) > 127
        tp, fp, fn = int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())
        rows.append({'benchmark': b, 'local': l,
                     'set': '' if test is None else ('held_out' if f'{l}.png' in test else 'trained'),
                     'true_px': int(t.sum()), 'found_px': int(p.sum()), 'tp': tp, 'fp': fp, 'fn': fn,
                     'dice': 2 * tp / (2 * tp + fp + fn) if t.any() else float('nan'),
                     'found': int(tp > 0) if t.any() else '',
                     'seconds': sum(timing.values())})
    out = resolve_path(a.out)
    with open(out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()})

    def summary(label, rs):
        if not rs:
            return
        d = [r for r in rs if r['true_px'] > 0]
        e = [r for r in rs if r['true_px'] == 0]
        tp, fp, fn = (sum(r[k] for r in d) for k in ('tp', 'fp', 'fn'))
        pooled = 2 * tp / (2 * tp + fp + fn)
        dd = np.array([r['dice'] for r in d])
        print(f"\n{label}: {len(rs)} photos, {len(d)} with a disc in the reference")
        print(f"  Dice pooled {pooled:.3f} ({100 * pooled / a.ceiling:.1f} % of {a.ceiling}); per photo mean "
              f"{dd.mean():.3f}, median {np.median(dd):.3f}")
        print(f"  disc found (prediction touches it): {sum(r['found'] for r in d)} of {len(d)}; "
              f"missed: {', '.join(r['local'] for r in d if not r['found']) or '-'}")
        if e:
            print(f"  no disc in the reference: {len(e)}, model also found nothing on "
                  f"{sum(r['found_px'] == 0 for r in e)}")

    print(f"model {a.model}; {np.mean([r['seconds'] for r in rows]):.3f} s per photo (preprocess + network)")
    summary('all', rows)
    if test is not None:
        summary('held out', [r for r in rows if r['set'] == 'held_out'])
        summary('trained on', [r for r in rows if r['set'] == 'trained'])
    print(f"\nper photo -> {out}")


if __name__ == '__main__':
    main()
