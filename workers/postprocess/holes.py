"""Cap the small holes the shape model sometimes leaves (`trimesh.repair.fill_holes` only closes
triangles and quads, and one 12-edge pinhole is enough to fail a watertight check in-engine)."""

from __future__ import annotations

import numpy as np


def cap_small_holes(vertices: np.ndarray, faces: np.ndarray, max_share: float = 0.1) -> tuple[np.ndarray, np.ndarray, int]:
    """Close every boundary loop shorter than `max_share` of the bounding-box diagonal with a fan
    around its centre. Larger openings are left alone: they may be intended (a card, an open shell).
    Returns (vertices, faces, holes capped)."""
    vertices, faces = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
    directed = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, inverse, count = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    boundary = directed[count[inverse.ravel()] == 1]
    if not len(boundary):
        return vertices, faces, 0
    follow: dict[int, list[int]] = {}
    for a, b in boundary.tolist():
        follow.setdefault(b, []).append(a)  # a closing face runs each boundary edge backwards

    limit = max_share * float(np.linalg.norm(np.ptp(vertices, axis=0)))
    new_vertices, new_faces, capped = [], [], 0
    for start in list(follow):
        path, at = [start], {start: 0}
        while follow.get(path[-1]):
            nxt = follow[path[-1]].pop()
            if nxt not in at:
                at[nxt] = len(path)
                path.append(nxt)
                continue
            loop = path[at[nxt]:]  # loops that touch at a vertex come off one at a time
            for v in loop[1:]:
                del at[v]
            del path[at[nxt] + 1:]
            ring = vertices[loop]
            if len(loop) < 3 or np.linalg.norm(ring - np.roll(ring, -1, axis=0), axis=1).sum() > limit:
                continue
            if len(loop) == 3:
                new_faces.append(loop)
            else:
                centre = len(vertices) + len(new_vertices)
                new_vertices.append(ring.mean(axis=0))
                new_faces += [(a, b, centre) for a, b in zip(loop, loop[1:] + loop[:1])]
            capped += 1
    if not capped:
        return vertices, faces, 0
    if new_vertices:
        vertices = np.vstack([vertices, new_vertices])
    return vertices, np.vstack([faces, np.asarray(new_faces, np.int64)]), capped
