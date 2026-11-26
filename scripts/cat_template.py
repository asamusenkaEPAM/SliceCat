"""A single connected, seated 160 mm cat. X is image-right, -Y is forward, Z is up."""

import numpy as np
import trimesh


def cat_template():
    vertices, faces = [], []

    def point(xyz):
        vertices.append(np.asarray(xyz, dtype=float))
        return len(vertices) - 1

    def quad(a, b, c, d):
        faces.extend(((a, b, c), (a, c, d)))

    # Elliptical cross-sections, from the paws through hips, chest, neck and brow.
    sections = [(0, 32, 27, 3), (12, 34, 29, 3), (42, 31, 29, 5),
                (76, 27, 24, 1), (88, 23, 19, -4), (97, 27, 22, -8),
                (108, 32, 24, -9), (120, 32, 25, -8), (136, 27, 19, -6)]
    rings = []
    for z, rx, ry, cy in sections:
        ring = []
        for j in range(12):
            angle = j * np.pi / 6
            y = cy - ry * np.cos(angle)
            if z in (0, 12) and j in (1, 11):
                y -= 10
            if z == 108 and j == 0:
                y -= 9
            ring.append(point((rx * np.sin(angle), y, z)))
        rings.append(ring)
    bottom = point((0, 3, 0))
    for j in range(12):
        k = (j + 1) % 12
        faces.append((bottom, rings[0][k], rings[0][j]))
        for layer, (lower, upper) in enumerate(zip(rings, rings[1:])):
            corners = (lower[j], lower[k], upper[k], upper[j])
            if layer == 0 and j == 6:
                tail_base = corners
            elif layer == 0 and j in (0, 11):
                # A short toe box in front of each foreleg. The two openings
                # share a wrist edge, so keep a narrow notch between the toes.
                sign = 1 if j == 0 else -1
                outer = []
                for idx in corners:
                    x, y, height = vertices[idx]
                    outer.append(point((0.86*x + sign*3.5, y - (15 if height == 0 else 9),
                                        1.5 if height == 0 else 9)))
                for s in range(4):
                    e = (s + 1) % 4
                    quad(corners[s], corners[e], outer[e], outer[s])
                quad(*outer)
            else:
                quad(*corners)

    top = rings[-1]
    ear_tips = {}
    for sign, start in ((1, 1), (-1, 7)):
        tip = point((sign * 26, -5, 160))
        ear_tips[sign] = tip
        rim = top[start:start + 5]
        for a, b in zip(rim, rim[1:] + rim[:1]):
            faces.append((a, b, tip))
    crown = point((0, -6, 138))
    rim = [top[i] for i in (0, 1, 5, 6, 7, 11)]
    for a, b in zip(rim, rim[1:] + rim[:1]):
        faces.append((a, b, crown))

    # Sweep the tail from an opening at the rump, with shared vertices at each joint.
    rim = tail_base
    coords = np.array([vertices[i] for i in rim])
    center = coords.mean(axis=0)
    offsets = coords - center
    axis = np.cross(offsets[1] - offsets[0], offsets[3] - offsets[0])
    axis /= np.linalg.norm(axis)
    for target, taper in [((-22, 43, 9), 0.97), ((-40, 42, 18), 0.95),
                          ((-48, 38, 36), 0.90), ((-48, 34, 55), 0.82),
                          ((-43, 30, 65), 0.65)]:
        target = np.array(target, dtype=float)
        direction = target - center
        direction /= np.linalg.norm(direction)
        v = np.cross(axis, direction)
        cross = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        rotation = np.eye(3) + cross + cross @ cross / (1 + axis @ direction)
        offsets = offsets @ rotation.T * taper
        new = [point(target + offset) for offset in offsets]
        for j in range(4):
            k = (j + 1) % 4
            quad(rim[j], rim[k], new[k], new[j])
        rim, center, axis = new, target, direction
    quad(*rim)

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    ids = {"left_ear": ear_tips[-1], "right_ear": ear_tips[1],
           "left_eye": rings[7][11], "right_eye": rings[7][1],
           "nose": rings[6][0], "chin": rings[5][0], "chest": rings[3][0],
           "left_paw": rings[0][11], "right_paw": rings[0][1],
           "tail_tip": rim[0]}
    anchors = {name: mesh.vertices[i, [0, 2]] for name, i in ids.items()}
    for side, j, sign in (("left", 9, -1), ("right", 3, 1)):
        anchors[side + "_eye"] = np.array([sign * 12, 120])
        anchors[side + "_ear_base"] = mesh.vertices[top[j], [0, 2]]
        anchors[side + "_ear_inner"] = np.array([sign * 13.5, 136])
        anchors[side + "_cheek"] = mesh.vertices[rings[6][j], [0, 2]]
        anchors[side + "_shoulder"] = mesh.vertices[rings[3][j], [0, 2]]
        anchors[side + "_hip"] = mesh.vertices[rings[2][j], [0, 2]]
    anchors["forehead"] = mesh.vertices[crown, [0, 2]]
    mesh.metadata["tail_faces"] = list(range(len(faces) - 42, len(faces)))
    return mesh, anchors
