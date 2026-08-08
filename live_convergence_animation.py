"""
Live animation for the lecture: shows, side by side,

  LEFT panel  : the FEM solution u_h on the square, as the mesh is
                refined frame by frame (n = 4, 6, 8, ... growing)
  RIGHT panel : the log-log convergence plot (L2 and H1 errors vs h)
                building up one point at a time, in sync with the left
                panel, converging towards the theoretical slopes 2 and 1

Uses the manufactured solution u_exact = sin(pi x) sin(pi y), same as in
fem_convergence_study.py, so we always know the exact error.

Usage:
    python3 live_convergence_animation.py             # live window
    python3 live_convergence_animation.py --save      # save to gif
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.sparse.linalg import spsolve

from fem_square_dirichlet import build_mesh, assemble, apply_dirichlet
from convergence_study import u_exact, f_source, g_boundary, compute_errors


# ---------------------------------------------------------------------
# Mesh sizes to sweep through (more, smaller steps = smoother animation)
# ---------------------------------------------------------------------
N_VALUES = [3, 4, 6, 8, 11, 16, 22, 32, 45, 64, 128]

# ---------------------------------------------------------------------
# Precompute everything up front (fast enough at this resolution, and
# keeps the animation itself perfectly smooth with no live solve lag)
# ---------------------------------------------------------------------
print("Precomputing FEM solutions for all mesh sizes...")

frames_data = []
h_list, l2_list, h1_list = [], [], []

for n in N_VALUES:
    nodes, triangles, boundary = build_mesh(L=1.0, n=n)
    K, F = assemble(nodes, triangles, f_source)
    K, F = apply_dirichlet(K, F, boundary, nodes, g_boundary)
    u_h = spsolve(K, F)

    h = 1.0 / n
    l2_err, h1_err = compute_errors(nodes, triangles, u_h)

    h_list.append(h)
    l2_list.append(l2_err)
    h1_list.append(h1_err)

    frames_data.append((n, h, nodes, triangles, u_h, l2_err, h1_err))
    print(f"  n={n:3d}  h={h:.4f}  L2={l2_err:.3e}  H1={h1_err:.3e}")

h_arr = np.array(h_list)
l2_arr = np.array(l2_list)
h1_arr = np.array(h1_list)


# ---------------------------------------------------------------------
# Figure layout: left = 3D solution surface, right = convergence plot
# ---------------------------------------------------------------------
fig = plt.figure(figsize=(11, 5.2))
ax3d = fig.add_subplot(1, 2, 1, projection="3d")
axc = fig.add_subplot(1, 2, 2)

# fixed z-limits so the surface doesn't visually "jump" between frames
zmax = 1.05

# right panel: reference slopes, drawn once, stay fixed
axc.set_xscale("log")
axc.set_yscale("log")
axc.set_xlim(h_arr.min() * 0.7, h_arr.max() * 1.4)
axc.set_ylim(min(l2_arr.min(), h1_arr.min()) * 0.5,
             max(l2_arr.max(), h1_arr.max()) * 2)
axc.set_xlabel("mesh size $h$")
axc.set_ylabel("error")
axc.set_title("Convergence (builds up live)")
axc.grid(True, which="both", alpha=0.3)

axc.loglog(h_arr, l2_arr[0] * (h_arr / h_arr[0])**2,
           "k--", alpha=0.4, label="slope 2 (theory)")
axc.loglog(h_arr, h1_arr[0] * (h_arr / h_arr[0])**1,
           "k:", alpha=0.4, label="slope 1 (theory)")

l2_line, = axc.plot([], [], "o-", color="#1688a0", label=r"$\|u-u_h\|_{L^2}$")
h1_line, = axc.plot([], [], "s-", color="#bc0075", label=r"$|u-u_h|_{H^1}$")
axc.legend(loc="lower right", fontsize=9)


def update(frame_idx):
    n, h, nodes, triangles, u_h, l2_err, h1_err = frames_data[frame_idx]

    # --- left panel: redraw the solution surface on the current mesh ---
    ax3d.cla()
    ax3d.plot_trisurf(nodes[:, 0], nodes[:, 1], u_h,
                       triangles=triangles, cmap=cm.viridis,
                       linewidth=0.15, edgecolor="k", antialiased=True)
    ax3d.set_zlim(0, zmax)
    ax3d.set_xlabel("x")
    ax3d.set_ylabel("y")
    ax3d.set_zlabel("u")
    ax3d.set_title(f"FEM solution, n = {n}  (h = {h:.3f})")

    # --- right panel: append the new error point ---
    l2_line.set_data(h_arr[:frame_idx + 1], l2_arr[:frame_idx + 1])
    h1_line.set_data(h_arr[:frame_idx + 1], h1_arr[:frame_idx + 1])

    return ax3d, l2_line, h1_line


anim = FuncAnimation(fig, update, frames=len(frames_data),
                      interval=900, repeat=True, blit=False)

plt.tight_layout()

if "--save" in sys.argv:
    print("Saving animation to convergence_animation.gif ...")
    anim.save("convergence_animation.gif", writer=PillowWriter(fps=1))
    print("Done: convergence_animation.gif")
else:
    plt.show()
