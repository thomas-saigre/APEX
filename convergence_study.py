"""
Convergence study for the FEM solver, using the manufactured
solutions on the square Omega = (0,1) x (0,1).

We pick the exact solution:
    u_exact(x,y) = sin(pi x) sin(pi y)

which vanishes on partial Omega,
and derive the source term that makes it exact:
    -Delta u_exact = 2 pi^2 sin(pi x) sin(pi y) =: f(x,y)
    u_exact = 0 on partial Omega

Since we know u_exact everywhere, we can measure the FEM error directly
and check the theoretical convergence rates for P1 elements:
    ||u - u_h||_{L2}        = O(h^2)
    |u - u_h|_{H1,seminorm} = O(h)
"""

import numpy as np
import matplotlib.pyplot as plt

from fem_square_dirichlet import build_mesh, assemble, apply_dirichlet
from scipy.sparse.linalg import spsolve


# ---------------------------------------------------------------------
# Manufactured solution and its data
# ---------------------------------------------------------------------
def u_exact(x, y):
    return np.sin(np.pi * x) * np.sin(np.pi * y)


def grad_u_exact(x, y):
    dux = np.pi * np.cos(np.pi * x) * np.sin(np.pi * y)
    duy = np.pi * np.sin(np.pi * x) * np.cos(np.pi * y)
    return dux, duy


def f_source(x, y):
    return 2 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)


def g_boundary(x, y):
    return 0.0  # u_exact already vanishes on the boundary of the unit square


# ---------------------------------------------------------------------
# Error norms, computed triangle by triangle with a simple quadrature
# ---------------------------------------------------------------------
def compute_errors(nodes, triangles, u_h):
    """
    Uses the 3 edge midpoints (quadrature, exact enough for this purpose)
    on each triangle to compute the L2 error, and constant-per-triangle
    gradients to compute the H1-seminorm error, between the FEM solution
    u_h (piecewise linear) and u_exact.

    Args:
        nodes: array of node coordinates
        triangles: array of node indices
        u_h: numerical solution

    Returns;
        tuple: ||u_exact - u_h||L2, ||u_exact - u_h||H1
    """
    l2_sq = 0.0
    h1_sq = 0.0

    for tri in triangles:
        pts = nodes[tri]
        (x1, y1), (x2, y2), (x3, y3) = pts
        area = 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        u_h_nodal = u_h[tri]

        # --- L2 error via barycentric interpolation at edge midpoints ---
        mids = np.array([
            [(x1 + x2) / 2, (y1 + y2) / 2],
            [(x2 + x3) / 2, (y2 + y3) / 2],
            [(x3 + x1) / 2, (y3 + y1) / 2],
        ])

        detT = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)

        for mx, my in mids:
            l1 = ((y2 - y3) * (mx - x3) + (x3 - x2) * (my - y3)) / detT
            l2 = ((y3 - y1) * (mx - x3) + (x1 - x3) * (my - y3)) / detT
            l3 = 1 - l1 - l2
            u_h_mid = l1 * u_h_nodal[0] + l2 * u_h_nodal[1] + l3 * u_h_nodal[2]
            diff = u_h_mid - u_exact(mx, my)
            l2_sq += (area / 3.0) * diff**2

        # --- H1 seminorm error: gradients are constant per triangle ---
        b = np.array([y2 - y3, y3 - y1, y1 - y2])
        c = np.array([x3 - x2, x1 - x3, x2 - x1])
        grad_uh_x = np.dot(b, u_h_nodal) / (2 * area)
        grad_uh_y = np.dot(c, u_h_nodal) / (2 * area)

        centroid = pts.mean(axis=0)
        gex, gey = grad_u_exact(*centroid)

        h1_sq += area * ((grad_uh_x - gex)**2 + (grad_uh_y - gey)**2)

    return np.sqrt(l2_sq), np.sqrt(h1_sq)


# ---------------------------------------------------------------------
# Run the convergence study over several mesh sizes
# ---------------------------------------------------------------------
def convergence_study(n_values=(4, 8, 16, 32, 64, 128, 256)):
    """Perform the convergence study of the method

    Args:
        n_values (tuple, optional): Values of n, the size of the finite dimensional space. Defaults to (4, 8, 16, 32, 64, 128, 256).

    Returns:
        tuple[list]: List of h size, l2 errors and h1 errors
    """
    h_list, l2_list, h1_list = [], [], []

    for n in n_values:
        nodes, triangles, boundary = build_mesh(L=1.0, n=n)
        K, F = assemble(nodes, triangles, f_source)
        K, F = apply_dirichlet(K, F, boundary, nodes, g_boundary)
        u_h = spsolve(K, F)

        h = 1.0 / n  # mesh size for a structured n x n grid on the unit square
        l2_err, h1_err = compute_errors(nodes, triangles, u_h)

        h_list.append(h)
        l2_list.append(l2_err)
        h1_list.append(h1_err)

        print(f"n={n:3d}  h={h:.4f}  L2 error={l2_err:.3e}  H1 error={h1_err:.3e}")

    return np.array(h_list), np.array(l2_list), np.array(h1_list)


def plot_convergence(h_list, l2_list, h1_list):
    """Generate the convergence plots

    Args:
        h_list (list): list of mesh sizes
        l2_list (list): list of L2 errors
        h1_list (list): list of H1 errors
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    ax.loglog(h_list, l2_list, "o-", color="#1688a0", label=r"$\|u - u_h\|_{L^2}$")
    ax.loglog(h_list, h1_list, "s-", color="#bc0075", label=r"$\|u - u_h\|_{H^1}$")

    # reference slopes for comparison
    ax.loglog(h_list, l2_list[0] * (h_list / h_list[0])**2,
               "k--", alpha=0.5, label="slope 2")
    ax.loglog(h_list, h1_list[0] * (h_list / h_list[0])**1,
               "k:", alpha=0.5, label="slope 1")

    ax.set_xlabel("mesh size $h$")
    ax.set_ylabel("error")
    ax.set_title("FEM convergence")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig("convergence_study.png", dpi=150)
    plt.show()

    # estimated observed convergence rates (slope of log-log fit)
    p_l2 = np.polyfit(np.log(h_list), np.log(l2_list), 1)[0]
    p_h1 = np.polyfit(np.log(h_list), np.log(h1_list), 1)[0]
    print(f"\nObserved L2 rate  ~ {p_l2:.2f}  (theory: 2)")
    print(f"Observed H1 rate  ~ {p_h1:.2f}  (theory: 1)")


if __name__ == "__main__":
    h_list, l2_list, h1_list = convergence_study()
    plot_convergence(h_list, l2_list, h1_list)