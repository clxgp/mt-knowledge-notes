"""铜陵约束反演玩具验证（Kong et al. 2026 式5-12）。

1) 交叉梯度惩罚 |grad m x grad m_s|^2 = |grad m|^2 |grad m_s|^2 sin^2(phi)。
2) GFCM 隶属度 u_ij = d_ij^(-2/(q-1)) / sum_k d_ik^(-2/(q-1))，q=2。
生成 assets/cross-gradient-penalty.svg 与 assets/gfcm-membership.svg。
运行：python3 examples/tongling_constrained_examples.py（在仓库根目录）
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- 交叉梯度 ----------
print("cross-gradient penalty |t|^2, |grad m|=2, |grad m_s|=1:")
for deg in [0, 30, 60, 90, 180]:
    phi = np.deg2rad(deg)
    a = np.array([2.0, 0, 0]); b = np.array([np.cos(phi), np.sin(phi), 0])
    t = np.cross(a, b)
    print(f"  phi={deg:3d} deg: |t|^2={np.dot(t, t):.3f} (4 sin^2 phi={4*np.sin(phi)**2:.3f})")

phi = np.linspace(0, np.pi, 361)
fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.plot(np.rad2deg(phi), 4 * np.sin(phi) ** 2, color="#4477aa")
ax.set_xlabel("angle between gradients (deg)")
ax.set_ylabel("|grad m x grad m_s|^2")
ax.set_title("cross-gradient penalty: zero when interfaces align")
ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("assets/cross-gradient-penalty.svg")
print("saved assets/cross-gradient-penalty.svg")

# ---------- GFCM 隶属度 ----------
centers = np.array([1.0, 2.0, 3.0])  # log10 resistivity: 10/100/1000 ohm-m
q = 2.0
def membership(m_i):
    d = np.abs(m_i - centers) + 1e-12
    return 1.0 / np.sum((d[:, None] / d[None, :]) ** (2 / (q - 1)), axis=1)

for rho in [10, 30, 100, 300, 1000]:
    u = membership(np.log10(rho))
    print(f"rho={rho:5d} ohm-m membership={np.round(u, 3)} sum={u.sum():.3f}")

grid = np.linspace(0.7, 3.3, 521)
U = np.array([membership(v) for v in grid])
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for j, lab in enumerate(["10 ohm-m class", "100 ohm-m class", "1000 ohm-m class"]):
    ax.plot(10 ** grid, U[:, j], label=lab)
ax.set_xscale("log"); ax.set_xlabel("resistivity (ohm-m)")
ax.set_ylabel("membership u_ij"); ax.set_title("GFCM membership (q=2)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("assets/gfcm-membership.svg")
print("saved assets/gfcm-membership.svg")
