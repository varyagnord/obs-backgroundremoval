"""Memory geometry for the MLFF4x stage, shared by host and compiler."""
from math import prod

from design import HEIGHT, WIDTH

H, W = HEIGHT // 4, WIDTH // 4
C = 136


def patch_shape(attention):
    padding = 6 if attention else 2
    return H + padding, W + padding, C


def patch_elements(attention):
    return prod(patch_shape(attention))
