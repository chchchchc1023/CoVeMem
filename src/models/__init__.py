"""Models used by the CoVeMem pipeline — lazy imports."""


def __getattr__(name):
    if name == "LightGCN":
        from .lightgcn import LightGCN

        return LightGCN
    if name == "GatedMLPProjector":
        from .gated_projector import GatedMLPProjector

        return GatedMLPProjector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
