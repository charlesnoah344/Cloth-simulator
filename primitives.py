import numpy as np

def sphere(radius=0.1, n_lat=16, n_lon=32):
    vertices = []
    for i in range(n_lat + 1):
        theta = np.pi * i / n_lat            # 0 = pôle nord, pi = pôle sud
        for j in range(n_lon + 1):
            phi = 2 * np.pi * j / n_lon
            vertices.append([radius * np.sin(theta) * np.cos(phi),
                             radius * np.cos(theta),
                             radius * np.sin(theta) * np.sin(phi)])
    indices = []
    for i in range(n_lat):
        for j in range(n_lon):
            a = i * (n_lon + 1) + j          # sommet courant
            b = a + n_lon + 1                # sommet juste en dessous
            indices += [a, a + 1, b,  a + 1, b + 1, b]   # sens CCW vu de l'extérieur
    return np.array(vertices, np.float32), np.array(indices, np.uint32)


def box_lines(half_size=1.0):
    """Contour d'un cube centré en 0 : 8 coins, 12 arêtes (topologie line_list)."""
    h = half_size
    vertices = [
        [-h, -h, -h], [ h, -h, -h], [ h,  h, -h], [-h,  h, -h],   # carré z = -h
        [-h, -h,  h], [ h, -h,  h], [ h,  h,  h], [-h,  h,  h],   # carré z = +h
    ]
    # line_list : chaque paire d'indices = un segment
    indices = [
        0, 1,  1, 2,  2, 3,  3, 0,   # carré z = -h
        4, 5,  5, 6,  6, 7,  7, 4,   # carré z = +h
        0, 4,  1, 5,  2, 6,  3, 7,   # arêtes qui relient les deux carrés
    ]
    return np.array(vertices, np.float32), np.array(indices, np.uint32)