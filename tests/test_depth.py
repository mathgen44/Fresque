"""Cartes de normales tirées d'une profondeur — sans modèle."""

import numpy as np

from fresque.depth import normals_from_depth


def test_normales_convention():
    # Plan face à l'objectif : lavande ; rampe qui se rapproche vers la droite : la
    # surface regarde vers la gauche (rouge faible).
    flat = normals_from_depth(np.ones((32, 32)) + np.random.default_rng(0).random((32, 32))
                              * 1e-9)
    assert abs(int(flat[16, 16, 2]) - 255) <= 1
    ramp = normals_from_depth(np.tile(np.linspace(0, 1, 64), (64, 1)))
    assert ramp[32, 32, 0] < 128 and abs(int(ramp[32, 32, 1]) - 128) <= 2
