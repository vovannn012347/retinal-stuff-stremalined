"""Task-independent data plumbing: patient grouping, folds, fold rotation, mistake replay sampler.

Fold rotation (the training method):
  * a dataset is split into K folds by patient (stratified by a per-sample signature);
  * one fold step = train on fold order[j], then test on fold order[j+1];
  * a pass = all K folds trained once; then the fold order is shuffled;
  * after `passes_per_dataset` passes the next dataset in the list is used.
"""
import csv
import hashlib
import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Sampler

IMG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp', '.ppm', '.pgm', '.jfif')


@dataclass
class Sample:
    path: str                   # image path (also the key for caches and the mistake record)
    group: str                  # patient key
    sig: tuple = ()             # stratification signature (e.g. binarised labels)
    labels: Optional[np.ndarray] = None   # classifier
    mask: Optional[str] = None            # definitor: mask path
    extra: dict = field(default_factory=dict)


# ── Patient grouping ──────────────────────────────────────────────────────────────────
_ODIR = re.compile(r'^(\d+)_(left|right)(_\d+)*$', re.IGNORECASE)        # 1138_left_0 -> 1138
_LOCAL = re.compile(r'^\d{3}(\D+?)\d{2}(_\d+)*$')                       # 028ІГБ02_1_0 -> ІГБ
_CLINIC = re.compile(r'^([PX]\d{2,3})_')                                   # P002_1_cropped_3 -> P002 (anonymised clinic set)


def group_key(filename: str, regex: Optional[str] = None) -> str:
    """Patient id from a file name. Local clinic files are numbered per eye (027ІГБ01, 028ІГБ02),
    so the initials are the patient key. Unknown names: the whole stem (one patient per file)."""
    stem = Path(filename).stem
    if stem.endswith('.mask'):
        stem = stem[:-5]
    if regex:
        m = re.search(regex, stem)
        return m.group(1) if m else stem
    stem = re.sub(r'_cropped(_\d+)*$', '', stem)
    m = _ODIR.match(stem)
    if m:
        return m.group(1)
    m = _LOCAL.match(stem)
    if m:
        return m.group(1)
    m = _CLINIC.match(stem)
    if m:
        return m.group(1)
    return stem


def list_images(folder: Path) -> List[Path]:
    return [p for p in sorted(folder.rglob('*')) if p.is_file() and p.name.lower().endswith(IMG_EXTENSIONS)]


# ── Folds ─────────────────────────────────────────────────────────────────────────────
def split_groups(samples: List[Sample], k: int, test_fraction: float, seed: int):
    """Stratified (by signature) patient-grouped split -> (test_idx, [fold_idx...])."""
    rng = random.Random(seed)
    groups: Dict[str, List[int]] = {}
    for i, s in enumerate(samples):
        groups.setdefault(s.group, []).append(i)
    buckets: Dict[tuple, List[str]] = {}
    for g, idx in groups.items():
        sigs = [samples[i].sig for i in idx]
        sig = tuple(max(v) for v in zip(*sigs)) if sigs and sigs[0] else ()
        buckets.setdefault(sig, []).append(g)

    test_groups = set()
    if test_fraction > 0:
        for sig in sorted(buckets):
            gs = sorted(buckets[sig])
            rng.shuffle(gs)
            test_groups.update(gs[:int(round(len(gs) * test_fraction))])

    fold_groups = [[] for _ in range(k)]
    fold_sizes = [0] * k
    for sig in sorted(buckets):
        gs = sorted(g for g in buckets[sig] if g not in test_groups)
        rng.shuffle(gs)
        gs.sort(key=lambda g: -len(groups[g]))
        per_fold_sig = [0] * k
        for g in gs:
            j = min(range(k), key=lambda f: (per_fold_sig[f], fold_sizes[f]))
            fold_groups[j].append(g)
            per_fold_sig[j] += len(groups[g])
            fold_sizes[j] += len(groups[g])

    test_idx = sorted(i for g in test_groups for i in groups[g])
    folds = [sorted(i for g in fg for i in groups[g]) for fg in fold_groups]
    return test_idx, folds


def dataset_fingerprint(samples: List[Sample]) -> str:
    h = hashlib.sha1()
    for s in samples:
        h.update(Path(s.path).name.encode('utf-8'))
    return h.hexdigest()[:16]


def load_or_make_split(samples, k, test_fraction, seed, split_file: Path, log=print):
    names = [Path(s.path).name for s in samples]
    fp = dataset_fingerprint(samples)
    if split_file.is_file():
        data = json.loads(split_file.read_text(encoding='utf-8'))
        if data.get('fingerprint') == fp and data.get('k') == k:
            pos = {n: i for i, n in enumerate(names)}
            return [pos[n] for n in data['test']], [[pos[n] for n in f] for f in data['folds']]
        log(f"  [data] dataset changed since {split_file.name} was written -> new split")
    test_idx, folds = split_groups(samples, k, test_fraction, seed)
    if any(len(f) == 0 for f in folds):
        raise RuntimeError(f"{len({s.group for s in samples})} patients are not enough for {k} folds "
                           f"(+ test) - lower folds.k or folds.test_fraction")
    split_file.write_text(json.dumps({
        'fingerprint': fp, 'k': k, 'test_fraction': test_fraction, 'seed': seed,
        'test': [names[i] for i in test_idx], 'folds': [[names[i] for i in f] for f in folds],
    }, ensure_ascii=False, indent=1), encoding='utf-8')
    return test_idx, folds


# ── Image cache ───────────────────────────────────────────────────────────────────────
class ImageStore:
    """Caches whatever `load_fn(sample)` returns (decoded, resized tensors), keyed by sample.path."""

    def __init__(self, load_fn: Callable, cache=True):
        self.load_fn, self.cache = load_fn, cache
        self._mem: Dict[str, object] = {}

    def get(self, sample: Sample):
        v = self._mem.get(sample.path)
        if v is None:
            v = self.load_fn(sample)
            if self.cache:
                self._mem[sample.path] = v
        return v

    def preload(self, samples):
        if self.cache:
            for s in samples:
                self.get(s)


def to_input(img_u8: torch.Tensor) -> torch.Tensor:
    """uint8 [C,H,W] -> float normalised to [-1, 1] (same as the old trainers)."""
    return img_u8.float().div_(127.5).sub_(1.0)


# ── Label learning (soft bootstrapping) ───────────────────────────────────────────────
class LabelLearner:
    """Moves each sample's TRAINING target slowly from the given label towards what the network says,
    using only out-of-fold predictions (the "test on the next fold" step, before the network has
    trained on that sample in this pass) - so a sample never confirms its own memorised answer.

        target <- target + rate * (prediction - target)            (space: prob)
        logit(target) <- ... same in log-odds                        (space: logodds, a binary Bayes filter)

    The target never moves further than max_shift from the given label. Metrics and the gate always
    use the GIVEN labels; only the loss sees the moved targets. refined_labels.csv lists the samples
    whose target moved most - the candidates for correcting the label file by hand."""

    def __init__(self, cfg, order):
        cfg = cfg or {}
        self.enabled = bool(cfg.get('enabled', False))
        self.rate = float(cfg.get('rate', 0.01))
        self.start_pass = int(cfg.get('start_pass', 10))
        self.max_shift = float(cfg.get('max_shift', 0.5))
        self.space = str(cfg.get('space', 'prob'))
        # after_accept: targets only start moving once a model has passed the gate on the GIVEN labels
        # (before that the network's opinion is not worth anything and would drag the targets along)
        self.after_accept = str(cfg.get('start', 'after_accept')) == 'after_accept'
        self.active = not self.after_accept
        self.order = list(order)
        names = cfg.get('labels') or self.order
        self.cols = [self.order.index(n) for n in names if n in self.order]
        self.soft: Dict[str, np.ndarray] = {}
        self.n_upd: Dict[str, int] = {}

    def target(self, s: 'Sample') -> np.ndarray:
        t = self.soft.get(s.path)
        return s.labels if t is None else t

    def update(self, samples: List['Sample'], probs: np.ndarray, total_passes: int):
        if not self.enabled or not self.active or total_passes < self.start_pass:
            return
        eps = 1e-3
        for s, p in zip(samples, probs):
            t = self.soft.get(s.path, s.labels.astype(np.float32)).copy()
            for j in self.cols:
                if self.space == 'logodds':
                    tt, pp = np.clip([t[j], p[j]], eps, 1 - eps)
                    lt, lp = np.log(tt / (1 - tt)), np.log(pp / (1 - pp))
                    v = 1 / (1 + np.exp(-(lt + self.rate * (lp - lt))))
                else:
                    v = t[j] + self.rate * (p[j] - t[j])
                lo, hi = s.labels[j] - self.max_shift, s.labels[j] + self.max_shift
                t[j] = float(np.clip(v, max(0.0, lo), min(1.0, hi)))
            self.soft[s.path] = t
            self.n_upd[s.path] = self.n_upd.get(s.path, 0) + 1

    def write_csv(self, path: Path, samples: List['Sample']):
        by = {s.path: s for s in samples}
        rows = []
        for k, t in self.soft.items():
            s = by.get(k)
            if s is None:
                continue
            d = np.abs(t - s.labels)
            rows.append((float(d.max()), Path(k).name, s.labels, t, self.n_upd.get(k, 0)))
        rows.sort(key=lambda r: -r[0])
        with open(path, 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow(['image', 'max_shift'] + [f'{n}_given' for n in self.order]
                       + [f'{n}_learned' for n in self.order] + ['updates'])
            for d, name, g, t, nu in rows:
                w.writerow([name, f"{d:.3f}"] + [f"{v:.2f}" for v in g] + [f"{v:.3f}" for v in t] + [nu])

    def state_dict(self):
        return {'soft': {k: v.tolist() for k, v in self.soft.items()}, 'n_upd': dict(self.n_upd),
                'active': self.active}

    def load_state_dict(self, d):
        self.soft = {k: np.asarray(v, np.float32) for k, v in (d or {}).get('soft', {}).items()}
        self.n_upd = dict((d or {}).get('n_upd', {}))
        self.active = bool((d or {}).get('active', self.active))


# ── Mistake replay ────────────────────────────────────────────────────────────────────
class MistakeTracker:
    """Per-sample error history (error on a 0..1 scale, see the task's `sample_error`).
    Errors come from the "test on the next fold" evaluation (clean image, before the network
    trains on it in this pass), kept as a moving average. When a fold is trained, every sample whose
    error is >= min_error AND above the fold median (so early on, when everything is wrong, only the
    worse half) is repeated:  extra copies = min(max_extra, floor(gain * error / min_error)).
    With min_error 0.25: error 0.25 -> +1, 0.5 -> +2, >= 0.75 -> +3 (cap).
    Safety against wrong labels/masks: a sample that is still wrong (error >= suspect_error) while
    most of its fold is already learned (fold median < min_error), suspect_after evaluations in a
    row, is marked "suspect" and no longer repeated (listed first in mistakes.csv - check its
    label/mask); it is un-marked as soon as it is learned. Call update() once per evaluated fold."""

    def __init__(self, cfg):
        self.enabled = bool(cfg.get('enabled', True))
        self.ema = float(cfg.get('ema', 0.5))
        self.gain = float(cfg.get('gain', 1.0))
        self.max_extra = int(cfg.get('max_extra', 3))
        self.min_error = float(cfg.get('min_error', 0.25))
        self.suspect_error = float(cfg.get('suspect_error', 0.5))
        self.suspect_after = int(cfg.get('suspect_after', 8))
        self.rec: Dict[str, dict] = {}

    def update(self, paths, errors):
        errors = [float(e) for e in errors]
        fold_learned = len(errors) >= 2 and float(np.median(errors)) < self.min_error
        for p, e in zip(paths, errors):
            e = float(e)
            r = self.rec.get(p)
            if r is None:
                r = self.rec[p] = {'err': e, 'last': e, 'seen': 1, 'repeats': 0, 'bad_streak': 0, 'suspect': False}
            else:
                r['err'] = self.ema * r['err'] + (1 - self.ema) * e
                r['last'] = e
                r['seen'] += 1
            if e < self.suspect_error:
                r['bad_streak'] = 0
            elif fold_learned:
                r['bad_streak'] = r.get('bad_streak', 0) + 1
            r['suspect'] = self.suspect_after > 0 and r['bad_streak'] >= self.suspect_after

    def expand(self, indices, samples) -> (List[int], int):
        """-> (training index list with repeats, number of extra items)."""
        if not self.enabled:
            return list(indices), 0
        known = [self.rec[samples[i].path]['err'] for i in indices if samples[i].path in self.rec]
        med = float(np.median(known)) if len(known) >= 2 else 0.0
        out, extra_total = [], 0
        for i in indices:
            out.append(i)
            r = self.rec.get(samples[i].path)
            if r is None or r.get('suspect') or r['err'] < self.min_error or r['err'] <= med:
                continue
            extra = min(self.max_extra, int(self.gain * r['err'] / self.min_error))
            if extra > 0:
                out.extend([i] * extra)
                r['repeats'] += extra
                extra_total += extra
        return out, extra_total

    def write_csv(self, path: Path, top: int = 0):
        rows = sorted(self.rec.items(), key=lambda kv: (not kv[1].get('suspect'), -kv[1]['err']))
        if top:
            rows = rows[:top]
        with open(path, 'w', encoding='utf-8') as f:
            f.write('path,suspect_label,error_ema,last_error,times_tested,wrong_in_a_row,extra_repeats\n')
            for p, r in rows:
                f.write(f'"{p}",{int(bool(r.get("suspect")))},{r["err"]:.6g},{r["last"]:.6g},{r["seen"]},'
                        f'{r.get("bad_streak", 0)},{r["repeats"]}\n')

    def n_suspect(self):
        return sum(1 for r in self.rec.values() if r.get('suspect'))

    def state_dict(self):
        return {'rec': self.rec}

    def load_state_dict(self, d):
        self.rec = d.get('rec', {})


class SettableSampler(Sampler):
    """Sampler whose index list is replaced between fold steps (keeps DataLoader workers alive).

    Optional positive balancing (classifier, training.min_positive_per_batch): every batch of
    `batch` items gets at least `min_pos` positives. When there are too few, positives are repeated
    (each at most `max_repeat` times per fold step, augmentation makes the copies differ); when even
    that is not enough, only as many negatives are used as fit next to them - a different random
    subset every time, so all negatives are seen over the passes. Positive = positives[i] is True."""

    def __init__(self, shuffle: bool, seed: int, positives=None, min_pos: int = 0, batch: int = 0,
                 max_repeat: int = 3):
        self.indices: List[int] = []
        self.shuffle = shuffle
        self.rng = random.Random(seed)
        self.positives = positives          # list/array of bool per sample index, or None
        self.min_pos, self.batch, self.max_repeat = int(min_pos), int(batch), max(1, int(max_repeat))
        self.max_items = 0                  # >0: at most this many items per fold step (folds.max_items_per_pass / k)
        self.last_stats = {}

    def set(self, indices):
        self.indices = list(indices)

    def configure(self, min_pos: int, batch: int, max_repeat: int = None):
        self.min_pos, self.batch = int(min_pos), int(batch)
        if max_repeat is not None:
            self.max_repeat = max(1, int(max_repeat))

    def _order(self):
        idx = list(self.indices)
        if self.shuffle:
            self.rng.shuffle(idx)
        k, B = self.min_pos, self.batch
        if not (self.shuffle and self.positives is not None and 0 < k < B and idx):
            return idx
        P = [i for i in idx if self.positives[i]]
        N = [i for i in idx if not self.positives[i]]
        if not P or not N:
            return idx
        n_batches = math.ceil(len(idx) / B)
        if len(P) >= k * n_batches:                     # enough already: just spread them evenly
            pool_p, pool_n = P, N
        else:
            uniq = list(dict.fromkeys(P))
            cap = len(uniq) * self.max_repeat           # most positive slots we may fill
            want_batches = math.ceil(len(N) / (B - k))
            pos_slots = min(cap, k * want_batches)
            pool_p = list(P)
            reps = {i: P.count(i) for i in uniq}
            j = 0
            while len(pool_p) < pos_slots:
                i = uniq[j % len(uniq)]
                j += 1
                if reps[i] < self.max_repeat:
                    reps[i] += 1
                    pool_p.append(i)
                elif all(r >= self.max_repeat for r in reps.values()):
                    break
            n_batches = max(1, len(pool_p) // k)
            pool_n = N[:n_batches * (B - k)]            # rotating subset (N is freshly shuffled)
            self.rng.shuffle(pool_p)
        batches = [[] for _ in range(max(1, math.ceil((len(pool_p) + len(pool_n)) / B)))]
        nb = len(batches)
        for t, i in enumerate(pool_p):                  # round robin: every batch gets its share
            batches[t % nb].append(i)
        t = 0
        for i in pool_n:
            while len(batches[t % nb]) >= B:
                t += 1
            batches[t % nb].append(i)
            t += 1
        out = []
        for b in batches:
            self.rng.shuffle(b)
            out.extend(b)
        npos = sum(1 for i in out if self.positives[i])
        self.last_stats = {'items': len(out), 'positives': npos, 'neg_used': len(pool_n), 'neg_total': len(N),
                           'pos_unique': len(set(i for i in out if self.positives[i]))}
        return out

    def _capped(self, order):
        # whole batches from the front: the 2-of-8 mix is per batch, so it survives; the order is reshuffled
        # every step and negatives rotate, so over the passes every crop still comes up
        if self.max_items and len(order) > self.max_items:
            n = self.max_items if not self.batch else max(self.batch, self.max_items // self.batch * self.batch)
            order = order[:n]
            if self.last_stats:
                npos = sum(1 for i in order if self.positives and self.positives[i])
                self.last_stats = dict(self.last_stats, items=len(order), positives=npos, neg_used=len(order) - npos)
        return order

    def __iter__(self):
        self._cached = self._capped(self._order())
        return iter(self._cached)

    def __len__(self):
        if self.shuffle and self.positives is not None and 0 < self.min_pos < self.batch:
            return len(self._capped(self._order_len()))
        return min(len(self.indices), self.max_items) if self.max_items else len(self.indices)

    def _order_len(self):
        # same arithmetic as _order without shuffling cost matters little; reuse it
        state = self.rng.getstate()
        o = self._order()
        self.rng.setstate(state)
        return o


# ── Fold rotation schedule ────────────────────────────────────────────────────────────
class FoldRotation:
    """Which dataset / fold to train and which fold to test next. State is plain JSON-able."""

    def __init__(self, n_datasets: int, k: int, passes_per_dataset: int, seed: int):
        self.n_datasets, self.k, self.passes_per_dataset = n_datasets, k, passes_per_dataset
        self.rng = random.Random(seed)
        self.dataset_idx = 0
        self.passes_on_dataset = 0
        self.total_passes = 0
        self.pos = 0
        self.order = list(range(k))
        self.rng.shuffle(self.order)

    def current(self):
        """-> (dataset_idx, train_fold, test_fold)"""
        return self.dataset_idx, self.order[self.pos], self.order[(self.pos + 1) % self.k]

    def advance(self):
        """Move to the next step. Returns (pass_finished, dataset_switched)."""
        self.pos += 1
        if self.pos < self.k:
            return False, False
        self.pos = 0
        self.total_passes += 1
        self.passes_on_dataset += 1
        last = self.order[-1]
        self.rng.shuffle(self.order)
        if self.k > 2 and self.order[0] == last:          # avoid training the same fold twice in a row
            self.order[0], self.order[1] = self.order[1], self.order[0]
        switched = False
        if self.passes_on_dataset >= self.passes_per_dataset and self.n_datasets > 1:
            self.dataset_idx = (self.dataset_idx + 1) % self.n_datasets
            self.passes_on_dataset = 0
            switched = True
        return True, switched

    def state_dict(self):
        return {'dataset_idx': self.dataset_idx, 'passes_on_dataset': self.passes_on_dataset,
                'total_passes': self.total_passes, 'pos': self.pos, 'order': self.order,
                'rng': self.rng.getstate()}

    def load_state_dict(self, d):
        self.dataset_idx = d['dataset_idx']
        self.passes_on_dataset = d['passes_on_dataset']
        self.total_passes = d['total_passes']
        self.pos = d['pos']
        self.order = list(d['order'])
        st = d['rng']
        self.rng.setstate((st[0], tuple(st[1]), st[2]))
