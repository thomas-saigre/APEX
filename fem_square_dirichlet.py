"""
Simple P1 Finite Element solver on a square, for the Dirichlet problem

    -k * Delta u = f      in Omega = (0,L) x (0,L)
               u = g      on partial Omega

Setting f=0 and g=0 recovers the trivial problem -Delta u = 0, u=0 on the
boundary, whose exact solution is u = 0 everywhere (uniqueness of the
Dirichlet problem for the Laplacian). To get something worth plotting,
either turn on a source term f, or a nonzero boundary datum g -- both
options are wired in below.
"""

from builtins import range

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve


# ---------------------------------------------------------------------
# Mesh: structured triangulation of the square [0, L] x [0, L]
# ---------------------------------------------------------------------
def build_mesh(L=1.0, n=20):
    """Generate a triangular mesh on the square [0, L] x [0, L]

    n = number of subdivisions per side (n+1 nodes per side).
    Returns:
        nodes      : (Nnodes, 2) array of node coordinates
        triangles  : (Ntri, 3) array of node indices (each row = one triangle)
        boundary   : boolean array, True if node is on partial Omega
    """
    xs = np.linspace(0, L, n + 1)
    ys = np.linspace(0, L, n + 1)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    nodes = np.column_stack([X.ravel(), Y.ravel()])

    def idx(i, j):
        # node index for grid point (i,j), i = column, j = row
        return j * (n + 1) + i

    triangles = []
    for j in range(n):
        for i in range(n):
            a = idx(i, j)
            b = idx(i + 1, j)
            c = idx(i, j + 1)
            d = idx(i + 1, j + 1)
            # split each square cell into two triangles
            triangles.append([a, b, d])
            triangles.append([a, d, c])
    triangles = np.array(triangles)

    boundary = (
        (nodes[:, 0] == 0) | (nodes[:, 0] == L) |
        (nodes[:, 1] == 0) | (nodes[:, 1] == L)
    )

    return nodes, triangles, boundary


# ---------------------------------------------------------------------
# Local stiffness matrix for a P1 triangle
# ---------------------------------------------------------------------
def local_stiffness(pts):
    """
    pts: (3,2) array, coordinates of the triangle's 3 vertices.
    Returns the 3x3 local stiffness matrix
        K_loc[i,j] = integral_T  grad(phi_i) . grad(phi_j)  dx
    using the standard formula via the gradients of the P1 barycentric
    (area) coordinates.
    """
    (x1, y1), (x2, y2), (x3, y3) = pts
    area = 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))

    # gradients of the 3 barycentric coordinates (constant on the triangle)
    b = np.array([y2 - y3, y3 - y1, y1 - y2])
    c = np.array([x3 - x2, x1 - x3, x2 - x1])

    K_loc = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            K_loc[i, j] = (b[i] * b[j] + c[i] * c[j]) / (4 * area)

    return K_loc, area


# ---------------------------------------------------------------------
# Assembly of global stiffness matrix and load vector
# ---------------------------------------------------------------------
def assemble(nodes, triangles, f):
    """Assemble the stifness matrice A and load vector b for the system Au = b

    Args:
        nodes, triangles: data of the mesh
        f: function (x, y) -> source term value
    """
    Nnodes = nodes.shape[0]
    K = lil_matrix((Nnodes, Nnodes))
    F = np.zeros(Nnodes)

    for tri in triangles:
        pts = nodes[tri]
        K_loc, area = local_stiffness(pts)

        # scatter local stiffness into global matrix
        for a in range(3):
            for b in range(3):
                K[tri[a], tri[b]] += K_loc[a, b]

        # load vector: simple midpoint-ish rule, source at centroid
        # distributed equally over the 3 vertices (consistent for P1
        # with a linear source, exact for constant f)
        centroid = pts.mean(axis=0)
        f_val = f(*centroid)
        for a in range(3):
            F[tri[a]] += f_val * area / 3.0

    return csr_matrix(K), F


# ---------------------------------------------------------------------
# Apply Dirichlet boundary conditions (row elimination)
# ---------------------------------------------------------------------
def apply_dirichlet(K, F, boundary, nodes, g):
    """
    g: function (x, y) -> prescribed boundary value
    Standard approach: for each boundary node, replace its row with an
    identity row and set the RHS to the prescribed value, after moving
    its contribution to the RHS for the other equations.
    """
    K = K.tolil()
    Nnodes = nodes.shape[0]
    g_vals = np.array([g(*nodes[i]) if boundary[i] else 0.0 for i in range(Nnodes)])

    # move known boundary values to the RHS
    F = F - K @ g_vals

    for i in np.where(boundary)[0]:
        K.rows[i] = [i]
        K.data[i] = [1.0]
        F[i] = g_vals[i]

    return csr_matrix(K), F


# ---------------------------------------------------------------------
# Solve and plot
# ---------------------------------------------------------------------
def solve_and_plot(L=1.0, n=30, k=1.0,
                    f=lambda x, y: 0.0,
                    g=lambda x, y: 0.0,
                    title="FEM solution"):
    """Solve the Laplacian problem, and plot the numerical solution

    Args:
        y (0.0): _description_
        y (0.0): _description_
        L (float, optional): Size of the domain. Defaults to 1.0.
        n (int, optional): Size of the mesh. Defaults to 30.
        k (float, optional): Thermic conductivity. Defaults to 1.0.
        f (function, optional): Source term function (-Delta u = f in Omega). Defaults to f(x,y) = 0.
        g (function, optional): Boundary condition (u = g on partial Omage). Defaults to g(x) = 0.
        title (str, optional): Title of the plot

    Returns:
        tuple: nodes of the mesh, triangle of the mesh, and numerical solution uh
    """

    nodes, triangles, boundary = build_mesh(L, n)
    K, F = assemble(nodes, triangles, f)
    K = k * K
    K, F = apply_dirichlet(K, F, boundary, nodes, g)

    u = spsolve(K, F)

    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_trisurf(nodes[:, 0], nodes[:, 1], u,
                     triangles=triangles, cmap="viridis", linewidth=0.1)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("u")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig("fem_solution.png", dpi=150)
    plt.show()

    return nodes, triangles, u


if __name__ == "__main__":

    # Case 0:
    # -Delta u = 0, u = 0 on boundary  ->  trivial solution u = 0
    solve_and_plot(f=lambda x, y: 0.0, g=lambda x, y: 0.0,
                    title="Delta u = 0, u = 0 on boundary  (trivial: u=0)")

    # Case 1: Poisson with a source
    # -Delta u = 1 in Omega, u = 0 on boundary
    solve_and_plot(f=lambda x, y: 1.0, g=lambda x, y: 0.0,
                    title="-Delta u = 1, u = 0 on boundary")

    # Case 2: Laplace with nonzero boundary data
    # -Delta u = 0 in Omega, u = g on boundary
    solve_and_plot(f=lambda x, y: 0.0,
                    g=lambda x, y: np.sin(np.pi * x),
                    title="Delta u = 0, u = sin(pi x) on boundary")
