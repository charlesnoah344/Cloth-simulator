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


def cloth_grid(n=40, size=3.0, height=1.5):
    """Tissu plat et horizontal : n x n sommets, carré de côté size, centré au-dessus de l'origine.

    Le sommet (ligne, colonne) est à l'indice ligne * n + colonne.
    """
    spacing = size / (n - 1)                 # distance entre deux sommets voisins
    vertices = []
    for row in range(n):                     # avance le long de z
        for col in range(n):                 # avance le long de x
            vertices.append([-size / 2 + col * spacing,
                             height,
                             -size / 2 + row * spacing])
    indices = []
    for row in range(n - 1):                 # n - 1 : chaque case a besoin de la ligne suivante
        for col in range(n - 1):             # ... et de la colonne suivante
            a = row * n + col                # sommet courant
            b = a + n                        # sommet juste en dessous (ligne suivante)
            indices += [a, b, a + 1,  a + 1, b, b + 1]   # sens CCW vu d'en haut
    return np.array(vertices, np.float32), np.array(indices, np.uint32)


def cloth_lines(n=40):
    """Arêtes des triangles de cloth_grid (topologie line_list), pour le rendu filaire."""
    indices = []
    for row in range(n):
        for col in range(n):
            a = row * n + col
            if col < n - 1:
                indices += [a, a + 1]            # arête vers la droite
            if row < n - 1:
                indices += [a, a + n]            # arête vers le bas
            if row < n - 1 and col < n - 1:
                indices += [a + 1, a + n]        # diagonale de la case (a+1 — b)
    return np.array(indices, np.uint32)


# Les 12 ressorts d'un sommet, en (décalage de colonne, décalage de ligne).
# L'ordre compte : le shader choisit la raideur avec case // 4.
SPRING_OFFSETS = [
    (1, 0), (-1, 0), (0, 1), (0, -1),        # structural
    (1, 1), (-1, 1), (1, -1), (-1, -1),      # shear
    (2, 0), (-2, 0), (0, 2), (0, -2),        # bend
]
SPRINGS_PER_VERTEX = len(SPRING_OFFSETS)

# Même disposition que struct Spring dans cloth.wgsl
SPRING_DTYPE = np.dtype([("neighbor", np.int32), ("rest_length", np.float32)])


def cloth_springs(n, positions):
    """Pour chaque sommet, ses 12 ressorts (voisin, longueur au repos) ; voisin = -1 hors du tissu."""
    springs = np.zeros((n * n, SPRINGS_PER_VERTEX), dtype=SPRING_DTYPE)
    springs["neighbor"] = -1
    for row in range(n):
        for col in range(n):
            i = row * n + col
            for slot, (d_col, d_row) in enumerate(SPRING_OFFSETS):
                row2, col2 = row + d_row, col + d_col
                if 0 <= row2 < n and 0 <= col2 < n:
                    j = row2 * n + col2
                    springs[i, slot] = (j, np.linalg.norm(positions[j] - positions[i]))
    return springs


