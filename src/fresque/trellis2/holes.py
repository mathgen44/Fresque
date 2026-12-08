"""Bouchage des petits trous du maillage (Fresque, NumPy pur).

Le maillage extrait de la grille duale de TRELLIS.2 est ouvert par endroits : des
quadrilatères manquent là où la grille creuse s'interrompt. On cherche les bords
(arêtes portées par une seule face), on les enchaîne en boucles, et chaque boucle
assez petite est refermée par un éventail de triangles autour de son centre.

Le maillage n'est ni partout manifold ni orienté de façon cohérente :

- les boucles sont suivies sans tenir compte du sens des arêtes ;
- beaucoup de bords s'arrêtent sur une arête portée par trois faces ou plus : ces
  chaînes ouvertes sont refermées entre leurs deux extrémités, puis remplies comme
  une boucle ;
- un bord qui passe par un sommet « en étoile » (plus de deux arêtes de bord) est
  laissé tel quel ;
- chaque triangle ajouté prend l'orientation inverse de la face qui borde son
  arête, pour se raccorder proprement à elle.
"""

from __future__ import annotations

import numpy as np


def boundary_loops(faces: np.ndarray, n_vertices: int, chains: bool = True):
    """Bords simples : liste de (sommets dans l'ordre, sens) où ``sens[i]`` vaut True
    si une face parcourt l'arête ``sommets[i] → sommets[i+1]`` dans ce sens. Avec
    ``chains``, aussi les chaînes ouvertes (extrémités sur une arête non manifold),
    dont la dernière arête, de fermeture, n'appartient à aucune face (sens False)."""
    f = np.asarray(faces, dtype=np.int64)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    lo, hi = e.min(axis=1), e.max(axis=1)
    key = lo * n_vertices + hi
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    border = e[cnt[inv.reshape(-1)] == 1]  # arêtes de bord, dans le sens de leur face
    if len(border) == 0:
        return []
    deg = np.bincount(border.reshape(-1), minlength=n_vertices)
    # Deux voisins de bord par sommet (les sommets de degré 2 seulement nous servent).
    ends = np.concatenate([border, border[:, ::-1]])
    order = np.argsort(ends[:, 0], kind="stable")
    ends = ends[order]
    first = np.searchsorted(ends[:, 0], np.arange(n_vertices))
    directed = set((border[:, 0] * n_vertices + border[:, 1]).tolist())

    loops = []
    visited = np.zeros(n_vertices, dtype=bool)

    def sens_of(loop):
        nxt = np.roll(loop, -1)
        pairs = zip(loop, nxt, strict=True)
        return np.array([int(a) * n_vertices + int(b) in directed for a, b in pairs])

    if chains:  # chaînes ouvertes : d'une extrémité (degré 1) à l'autre
        for start in np.flatnonzero(deg == 1):
            if visited[start]:
                continue
            visited[start] = True
            loop = [int(start)]
            prev, cur = int(start), int(ends[first[start], 1])
            while deg[cur] == 2 and not visited[cur]:
                visited[cur] = True
                loop.append(cur)
                a, b = ends[first[cur], 1], ends[first[cur] + 1, 1]
                prev, cur = cur, int(b if a == prev else a)
            if deg[cur] != 1 or visited[cur]:
                continue  # étoile, ou boucle déjà vue
            visited[cur] = True
            loop.append(cur)
            if len(loop) >= 3:
                loop = np.array(loop)
                loops.append((loop, sens_of(loop)))
    for start in np.unique(border.reshape(-1)):
        if visited[start] or deg[start] != 2:
            continue
        loop = [int(start)]
        visited[start] = True
        prev, cur = int(start), int(ends[first[start], 1])
        simple = True
        while cur != start:
            if deg[cur] != 2 or visited[cur]:
                simple = False
                break
            visited[cur] = True
            loop.append(cur)
            a, b = ends[first[cur], 1], ends[first[cur] + 1, 1]
            prev, cur = cur, int(b if a == prev else a)
        if not simple or len(loop) < 3:
            # Marque le reste du composant pour ne pas le reprendre par un autre bout.
            while deg[cur] == 2 and not visited[cur]:
                visited[cur] = True
                a, b = ends[first[cur], 1], ends[first[cur] + 1, 1]
                prev, cur = cur, int(b if a == prev else a)
            continue
        loop = np.array(loop)
        loops.append((loop, sens_of(loop)))
    return loops


def fill_holes(vertices: np.ndarray, faces: np.ndarray, max_perimeter: float):
    """Referme les boucles de bord dont le périmètre ne dépasse pas ``max_perimeter``
    (même unité que les sommets). Renvoie (sommets, faces, nombre de trous bouchés)."""
    v = np.asarray(vertices)
    f = np.asarray(faces, dtype=np.int64)
    new_v, new_f = [], []
    base = len(v)
    filled = 0
    for loop, sens in boundary_loops(f, len(v)):
        p = v[loop]
        if np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1).sum() > max_perimeter:
            continue
        nxt = np.roll(loop, -1)
        # Arête a → b parcourue par sa face : le triangle la prend en b → a. Une arête
        # sans face dans ce sens (fermeture d'une chaîne, ou face retournée) suit la
        # majorité de la boucle si aucune face ne la porte dans l'autre sens non plus.
        if len(loop) == 3:
            tri = loop if sens.sum() * 2 < len(sens) else loop[::-1]
            new_f.append(np.asarray(tri)[None])
        else:
            c = base + len(new_v)
            new_v.append(p.mean(axis=0))
            tri = np.where(sens[:, None], np.stack([nxt, loop], 1), np.stack([loop, nxt], 1))
            new_f.append(np.concatenate([tri, np.full((len(loop), 1), c)], axis=1))
        filled += 1
    if not filled:
        return v, f, 0
    if new_v:
        v = np.concatenate([v, np.asarray(new_v, dtype=v.dtype)])
    return v, np.concatenate([f, *new_f]), filled
