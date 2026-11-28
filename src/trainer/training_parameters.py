#!/usr/bin/env python
# File Name: training_parameters.py
#
# Date Created: Nov 27,2026
#
# Last Modified: Fri Nov 27 2026
#
# Author: samuelo, claude
#
# Description: TrainingParameters, the Trainer's keyword arguments as one reusable object
#              (see Trainer.from_params in train_harness.py).
#
##################################################################
from dataclasses import dataclass, fields

import torch


@dataclass(frozen=True, kw_only=True)
class TrainingParameters:
    """Every Trainer keyword argument except the model and data, as one reusable object.

    Usage:
        base = TrainingParameters(optimizer=functools.partial(torch.optim.SGD, lr=0.1, momentum=0.9),
                                  verbose='epochs')
        t1 = Trainer.from_params(model_a, train_dl, valid_dl, base)
        t2 = Trainer.from_params(model_b, (X, y), (X_valid, y_valid),
                                 dataclasses.replace(base, batch_size=128), verbose=0)

    The fields have the same names, meanings and defaults as the Trainer constructor arguments (see
    the Trainer docstring). It is frozen: make variants with dataclasses.replace(params, field=value).

    Because one TrainingParameters can build several Trainers, it holds no object that belongs to one
    model or run:
      - optimizer: an optimizer class or factory (e.g. functools.partial(torch.optim.SGD, lr=0.1)),
        not an instance, which is tied to one model's parameters;
      - lr_scheduler: a scheduler factory (e.g. functools.partial(StepLR, step_size=10)), not an
        instance, which is tied to one optimizer;
      - param_groups: a function model -> list of groups, not a list, whose parameters belong to
        one model (and whose parameter generators would be empty after the first use).
    Each of these raises a TypeError when given an instance/list. The metric and criterion may be
    instances: Trainer.from_params gives every Trainer its own copy.
    """
    criterion: object = None
    optimizer: object = None
    param_groups: object = None
    metric: object = None
    lr_scheduler: object = None
    default_lr: float = 1e-3
    weight_decay: float = 1e-3
    checkpoint_path: object = 'auto'
    device: object = 'auto'
    num_classes: object = None
    amp: bool = True
    amp_dtype: object = None
    compile: object = False
    channels_last: bool = False
    prepare_batch: object = None
    loss_weights: object = None
    monitor: object = None
    verbose: object = 'normal'
    grad_clip: object = None
    reset_state: object = None
    ar: float = 0.0
    tar: float = 0.0
    batch_size: int = 32
    scheduler_step: str = 'epoch'

    def __post_init__(self):
        if isinstance(self.optimizer, torch.optim.Optimizer):
            raise TypeError('TrainingParameters takes an optimizer class or factory, not an instance (it is tied '
                            'to one model), e.g. optimizer=torch.optim.SGD or functools.partial(torch.optim.SGD, '
                            'lr=0.1, momentum=0.9). Pass an instance to Trainer(...) or as a from_params override.')
        if self.lr_scheduler is not None and hasattr(self.lr_scheduler, 'optimizer'):
            raise TypeError('TrainingParameters takes a scheduler factory, not an instance (it is tied to one '
                            'optimizer), e.g. lr_scheduler=functools.partial(torch.optim.lr_scheduler.StepLR, '
                            'step_size=10).')
        if self.param_groups is not None and not callable(self.param_groups):
            raise TypeError('TrainingParameters takes param_groups as a function model -> list of groups, not '
                            "a list (its parameters belong to one model), e.g. param_groups=lambda m: "
                            "[{'params': m.body.parameters(), 'lr': 1e-5}, {'params': m.head.parameters()}].")

    def as_kwargs(self):
        """The fields as a dict of Trainer keyword arguments (shallow: the values are not copied)."""
        return {f.name: getattr(self, f.name) for f in fields(self)}
