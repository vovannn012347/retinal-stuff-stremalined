"""Butcher / Surgical Slicing for networks with coupled channels (MobileNetV3, MobileNetV4, EfficientNet-Lite0).

GlaucomaNet / DefinitorNet describe their layers by hand (surgery.py). These networks have couplings that a
hand-written graph gets wrong, so the dependencies are traced with torch-pruning's DependencyGraph:
  * depthwise conv:   its channels ARE its input's channels - cut together with the conv that feeds it
  * residual chain:   every block output added to the same stream shares one channel set - decided once per
                      group (one "unit"), never per layer
  * squeeze-excite:   the expand conv's outputs gate the block's channels - cut with them; the reduce width is
                      its own unit
  * batch norm:       follows its conv
One unit = one coupled channel group, named by the first (alphabetical) conv / linear whose outputs it holds.
The final classifier keeps its outputs. Everything else follows surgery.py (selection modes, penalty, registry).
"""
import copy
import weakref
from typing import Dict, List

import torch
import torch.nn as nn

_DG = weakref.WeakKeyDictionary()          # model -> (DependencyGraph, {unit: (root module, handler, n)})


def _tp():
    try:
        import torch_pruning as tp
    except ImportError as e:                   # pragma: no cover
        raise SystemExit("slicing these networks needs torch-pruning: pip install torch-pruning") from e
    return tp


def _ignored(model):
    mods = dict(model.named_modules())
    return [mods[model.classifier_name()]]


def _graph(model):
    """(DependencyGraph, units). Built once per model object (a cut makes a new object)."""
    if model in _DG:
        return _DG[model]
    tp = _tp()
    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()                               # tracing must not change batch-norm statistics
    ex = torch.randn(1, model.in_channels, model.input_size, model.input_size, device=dev)
    with torch.enable_grad():                  # torch-pruning traces through autograd
        dg = tp.DependencyGraph().build_dependency(model, example_inputs=ex)
    model.train(was_training)
    names = {m: n for n, m in model.named_modules()}
    units = {}
    for g in dg.get_all_groups(ignored_layers=_ignored(model), root_module_types=[nn.Conv2d, nn.Linear]):
        root = g[0].dep
        outs = sorted(names[it.dep.target.module] for it in g
                      if it.dep.target.module in names and isinstance(it.dep.target.module, (nn.Conv2d, nn.Linear))
                      and dg.is_out_channel_pruning_fn(it.dep.handler))
        key = outs[0] if outs else names[root.target.module]
        units[key] = (root.target.module, root.handler, len(g[0].idxs))
    _DG[model] = (dg, units)
    return _DG[model]


def _group(model, unit, idxs):
    dg, units = _graph(model)
    mod, handler, _ = units[unit]
    return dg.get_pruning_group(mod, handler, list(idxs))


def _out_side(model, unit, idxs):
    """[(module, mapped indices)] of every parameter holding this unit's outputs (convs, depthwise convs,
    linear rows, batch norm) - what the penalty shrinks."""
    dg, _ = _graph(model)
    out = []
    for it in _group(model, unit, idxs):
        m = it.dep.target.module
        if isinstance(m, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)) and dg.is_out_channel_pruning_fn(it.dep.handler):
            out.append((m, list(it.idxs)))
    return out


def unit_names(model, exclude=()) -> List[str]:
    return [u for u in _graph(model)[1] if u not in exclude]


def widths(model) -> Dict[str, int]:
    return {u: v[2] for u, v in _graph(model)[1].items()}


def root_weight(model, unit) -> torch.Tensor:
    mod = _graph(model)[1][unit][0]
    return mod.weight


def importance(model, unit: str, mode: str = 'l1') -> torch.Tensor:
    """L1 of every output (summed over all coupled parameters holding it)."""
    n = widths(model)[unit]
    score = torch.zeros(n)
    for m, ix in _out_side(model, unit, range(n)):
        w = m.weight.detach().abs()
        s = w.flatten(1).sum(1) if w.dim() > 1 else w
        if m.bias is not None:
            s = s + m.bias.detach().abs()
        score += s[ix].cpu()
    if mode not in ('l1', 'l1_inout'):
        raise ValueError(f"surgical.importance must be index | l1 | l1_inout, got {mode!r}")
    return score


def n_out(model, unit):
    return widths(model)[unit]


@torch.no_grad()
def shrink(model, sel: Dict[str, List[int]], lam: float):
    f = 1.0 - float(lam)
    for unit, idx in sel.items():
        for m, ix in _out_side(model, unit, idx):
            t = torch.as_tensor(ix, device=m.weight.device)
            m.weight.index_copy_(0, t, m.weight.index_select(0, t) * f)
            if m.bias is not None:
                m.bias.index_copy_(0, t, m.bias.index_select(0, t) * f)


def l2_penalty(model, sel: Dict[str, List[int]]) -> torch.Tensor:
    terms = []
    for unit, idx in sel.items():
        for m, ix in _out_side(model, unit, idx):
            t = torch.as_tensor(ix, device=m.weight.device)
            terms.append(m.weight.index_select(0, t).pow(2).mean())
            if m.bias is not None:
                terms.append(m.bias.index_select(0, t).pow(2).mean())
    return torch.stack(terms).mean() if terms else torch.zeros((), device=next(model.parameters()).device)


@torch.no_grad()
def selected_norm_ratio(model, sel: Dict[str, List[int]]) -> float:
    s_sum = s_n = k_sum = k_n = 0.0
    for unit, idx in sel.items():
        imp = importance(model, unit)
        mask = torch.zeros(imp.shape[0], dtype=torch.bool)
        mask[idx] = True
        s_sum += imp[mask].sum().item(); s_n += mask.sum().item()
        k_sum += imp[~mask].sum().item(); k_n += (~mask).sum().item()
    if s_n == 0 or k_n == 0 or k_sum == 0:
        return float('nan')
    return (s_sum / s_n) / (k_sum / k_n)


@torch.no_grad()
def cut(model, sel: Dict[str, List[int]]):
    """New, smaller model: the selected outputs of every unit removed with everything coupled to them."""
    new = copy.deepcopy(model)
    for unit, idx in sel.items():
        if not idx:
            continue
        g = _group(new, unit, idx)
        dg, _ = _graph(new)
        if not dg.check_pruning_group(g):
            raise RuntimeError(f"cannot cut unit {unit} (would remove all its channels)")
        g.prune()
    _DG.pop(new, None)                          # shapes changed: trace again on next use
    new.train(model.training)
    return new
