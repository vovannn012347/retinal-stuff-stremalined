"""Comparison networks from timm (MobileNetV3, MobileNetV4, EfficientNet-Lite0) behind the same interface as
GlaucomaNet, so the SurgicalSlicing trainer can train, slice and save them.

  * input: the trainer's [-1, 1] images; converted inside forward to the backbone's ImageNet normalisation
  * head: timm's own classifier with num_classes outputs (glaucoma, valid_image)
  * a Dropout2d (p=0) is appended to every stage, so the dropout ramp has block-end dropouts like GlaucomaNet
  * slicing goes through surgery_generic (channel dependencies found automatically: depthwise convs,
    residual chains, squeeze-excite, batch norm)
  * a sliced network is saved as its parameter shapes (arch['shapes']); build_timm_from_arch rebuilds the
    dense network and narrows every layer to those shapes, so loading needs no pickled model

    model.family: timm, model.variant: mobilenetv3_large_100 | mobilenetv4_conv_small | efficientnet_lite0
"""
from typing import List, Optional

import torch
import torch.nn as nn


def _timm():
    try:
        import timm
    except ImportError as e:                       # pragma: no cover
        raise SystemExit("model.family timm needs the timm package: pip install timm torch-pruning") from e
    return timm


class TimmNet(nn.Module):
    family = 'timm'

    def __init__(self, variant: str, num_classes: int = 2, input_size: int = 224, in_channels: int = 3,
                 pretrained: bool = False):
        super().__init__()
        timm = _timm()
        self.variant, self.num_classes, self.input_size, self.in_channels = variant, num_classes, input_size, in_channels
        self.net = timm.create_model(variant, pretrained=pretrained, num_classes=num_classes, drop_rate=0.0,
                                     in_chans=in_channels)
        for stage in self.net.blocks:
            stage.append(nn.Dropout2d(p=0.0))
        cfg = getattr(self.net, 'pretrained_cfg', {}) or {}
        mean = torch.tensor(cfg.get('mean', (0.485, 0.456, 0.406)), dtype=torch.float32).view(1, -1, 1, 1)
        std = torch.tensor(cfg.get('std', (0.229, 0.224, 0.225)), dtype=torch.float32).view(1, -1, 1, 1)
        self.register_buffer('mean', mean, persistent=False)
        self.register_buffer('std', std, persistent=False)

    # ── interface used by the trainer ────────────────────────────────────────────────
    def forward(self, x):
        x = (x + 1.0) * 0.5                              # [-1, 1] -> [0, 1]
        return self.net((x - self.mean) / self.std)

    @torch.no_grad()
    def predict_proba(self, x):
        return torch.sigmoid(self.forward(x))

    def classifier_name(self) -> str:
        return 'net.classifier'

    def arch(self) -> dict:
        return {'family': 'timm', 'variant': self.variant, 'num_classes': self.num_classes,
                'input_size': self.input_size, 'in_channels': self.in_channels,
                'shapes': {k: list(v.shape) for k, v in self.state_dict().items()}}

    def param_groups(self):
        """(pretrained backbone, new classifier) for separate learning rates"""
        cls = self.classifier_name() + '.'
        enc = [p for n, p in self.named_parameters() if not n.startswith(cls)]
        new = [p for n, p in self.named_parameters() if n.startswith(cls)]
        return enc, new

    def set_dropout(self, p: float, layer_names: Optional[List[str]] = None):
        mods = dict(self.named_modules())
        drops = [n for n, m in mods.items() if isinstance(m, (nn.Dropout, nn.Dropout2d))]
        for n in layer_names or drops:
            if n not in drops:
                raise KeyError(f"'{n}' is not a dropout layer (dropout layers: {drops})")
            mods[n].p = float(p)

    def pruning_units(self):
        """marker for surgery.py: slice this model with surgery_generic"""
        return True


@torch.no_grad()
def _narrow_to(model: nn.Module, shapes: dict):
    """Give every parameter / buffer the stored shape (empty values; load_state_dict fills them) and fix the
    layer attributes that forward uses (conv groups of depthwise convs, channel counts)."""
    dw = {n for n, m in model.named_modules()
          if isinstance(m, nn.Conv2d) and m.groups > 1 and m.groups == m.in_channels == m.out_channels}
    for mname, m in model.named_modules():
        for pname, t in list(m.named_parameters(recurse=False)) + list(m.named_buffers(recurse=False)):
            key = f"{mname}.{pname}" if mname else pname
            if key not in shapes or list(t.shape) == list(shapes[key]):
                continue
            new = torch.empty(shapes[key], dtype=t.dtype, device=t.device)
            if isinstance(t, nn.Parameter):
                setattr(m, pname, nn.Parameter(new, requires_grad=t.requires_grad))
            else:
                m._buffers[pname] = new
        if isinstance(m, nn.Conv2d):
            out_c, in_per_group = m.weight.shape[0], m.weight.shape[1]
            if mname in dw:
                m.groups = m.in_channels = m.out_channels = out_c
            else:
                m.out_channels, m.in_channels = out_c, in_per_group * m.groups
        elif isinstance(m, nn.BatchNorm2d):
            m.num_features = m.weight.shape[0] if m.weight is not None else m.running_mean.shape[0]
        elif isinstance(m, nn.Linear):
            m.out_features, m.in_features = m.weight.shape


def build_timm_from_arch(arch: dict, pretrained: bool = False) -> TimmNet:
    model = TimmNet(arch['variant'], arch['num_classes'], arch['input_size'], arch.get('in_channels', 3), pretrained)
    if arch.get('shapes'):
        _narrow_to(model, arch['shapes'])
    return model


def reinit_(model: nn.Module):
    """random weights in place (from-scratch control of the same shape)"""
    for m in model.modules():
        if m is not model and hasattr(m, 'reset_parameters'):
            m.reset_parameters()
    return model
