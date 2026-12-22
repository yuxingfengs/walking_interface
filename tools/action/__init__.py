"""Composable NAO actions. The caller owns the connection and release policy."""
from .sit import sit
from .sit_stand import stand


def stand_to_expert(nao, stiffness=None, limits=None, seconds=None):
    """Prepare phase zero on the existing connection; return before walking."""
    from .expert_ready import stand_to_expert as prepare
    return prepare(nao, stiffness, limits, seconds)

__all__ = ["stand", "sit", "stand_to_expert"]
