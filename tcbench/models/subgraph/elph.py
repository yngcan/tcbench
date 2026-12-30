"""ELPH uses learned GCN propagation at each sketch radius."""
from .buddy import BUDDY


class ELPH(BUDDY):
    name = 'ELPH'
