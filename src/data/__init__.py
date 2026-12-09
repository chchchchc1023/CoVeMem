"""Data loading and sampling utilities — lazy imports."""


def __getattr__(name):
    if name == "RecDataset":
        from .dataset_base import RecDataset

        return RecDataset
    if name in ("BPRSampler", "bpr_collate_fn"):
        from . import samplers

        return getattr(samplers, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
