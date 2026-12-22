from pdec import concepts as _concepts

__all__ = list(_concepts.__all__)


def __getattr__(name):
    return getattr(_concepts, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_concepts)))
