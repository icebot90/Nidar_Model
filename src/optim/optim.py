"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

from ..core import register

__all__ = ["AdamW", "SGD", "Adam", "MultiStepLR", "CosineAnnealingLR", "OneCycleLR", "LambdaLR"]


SGD = register()(optim.SGD)
Adam = register()(optim.Adam)
AdamW = register()(optim.AdamW)


MultiStepLR = register()(lr_scheduler.MultiStepLR)
CosineAnnealingLR = register()(lr_scheduler.CosineAnnealingLR)
OneCycleLR = register()(lr_scheduler.OneCycleLR)
LambdaLR = register()(lr_scheduler.LambdaLR)


@register()
class ReduceLROnPlateau(lr_scheduler.ReduceLROnPlateau):
    """ReduceLROnPlateau that ignores keys inherited from the base `lr_scheduler`
    config (e.g. MultiStepLR's `milestones` / `gamma`), since YAML includes are deep-merged.
    Step it with a metric: `scheduler.step(val_ap)`."""

    def __init__(
        self,
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
        threshold=1e-3,
        threshold_mode="abs",
        cooldown=0,
        min_lr=1e-6,
        eps=1e-8,
        **ignored,
    ):
        super().__init__(
            optimizer,
            mode=mode,
            factor=factor,
            patience=patience,
            threshold=threshold,
            threshold_mode=threshold_mode,
            cooldown=cooldown,
            min_lr=min_lr,
            eps=eps,
        )
