"""Implementation registry. Adding a variant = one file, two lines."""
REGISTRY: dict[str, type] = {}


def register(cls):
    REGISTRY[cls.name] = cls
    return cls
