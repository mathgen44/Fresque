"""Bouchage des petits trous du maillage — sans modèle."""

import numpy as np

from fresque.trellis2.holes import boundary_loops, fill_holes


def _grid(n=6, size=0.06, hole=None):
    """Plan de (n × n) carrés de côté size/n, orienté +z ; `hole` : carrés retirés."""
    xs = np.linspace(0, size, n + 1)
    v = np.array([[x, y, 0.0] for x in xs for y in xs])
    faces = []
    for i in range(n):
        for j in range(n):
            if hole and (i, j) in hole:
                continue
            a, b = i * (n + 1) + j, (i + 1) * (n + 1) + j
            faces += [[a, b, b + 1], [a, b + 1, a + 1]]
    return v, np.array(faces)


def _edge_count(f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    _, cnt = np.unique(np.sort(e, 1), axis=0, return_counts=True)
    return e, cnt


def test_petit_trou_referme_dans_le_bon_sens():
    v, f = _grid(hole={(2, 2), (2, 3)})
    loops = boundary_loops(f, len(v))
    assert sorted(len(lp) for lp, _ in loops) == [6, 24]  # le trou et le bord du plan
    v2, f2, n = fill_holes(v, f, max_perimeter=0.07)  # périmètre 0,06
    assert n == 1 and len(v2) == len(v) + 1  # un sommet au centre du trou
    new = f2[len(f):]
    normals = np.cross(v2[new[:, 1]] - v2[new[:, 0]], v2[new[:, 2]] - v2[new[:, 0]])
    assert (normals[:, 2] > 0).all()  # même orientation que le plan
    assert len(boundary_loops(f2, len(v2))) == 1  # reste le bord extérieur


def test_grand_trou_laisse_ouvert():
    v, f = _grid(hole={(1, 1), (1, 2), (2, 1), (2, 2), (4, 4)})
    v2, f2, n = fill_holes(v, f, max_perimeter=0.05)
    assert n == 1  # le carré isolé (4, 4), périmètre 0,04 ; le grand trou et le bord restent
    assert len(boundary_loops(f2, len(v2))) == 2


def test_faces_mal_orientees_autour_du_trou():
    v, f = _grid(hole={(2, 2)})
    f = f.copy()
    f[::3] = f[::3][:, [0, 2, 1]]  # orientation incohérente
    v2, f2, n = fill_holes(v, f, max_perimeter=0.05)
    assert n == 1
    # Chaque arête du trou est maintenant portée par deux faces de sens opposés.
    e, cnt = _edge_count(f2)
    loop = [lp for lp, _ in boundary_loops(f, len(v)) if len(lp) == 4][0]
    for a, b in zip(loop, np.roll(loop, -1), strict=True):
        assert ((e[:, 0] == a) & (e[:, 1] == b)).sum() == 1
        assert ((e[:, 0] == b) & (e[:, 1] == a)).sum() == 1


def test_maillage_ferme_inchange():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    v2, f2, n = fill_holes(v, f, max_perimeter=10)
    assert n == 0 and (f2 == f).all()
