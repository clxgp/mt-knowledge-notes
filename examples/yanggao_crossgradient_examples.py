#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阳高重-磁-MT 交叉梯度联合反演（Liu et al., GJI, ggag347）配套小例子。

例子一（交叉梯度）：
  (a) 两个单位梯度夹角 theta 时，|grad m1 x grad m2|^2 = sin^2(theta)；
  (b) 二维网格上两条竖直边界错位 shift 个网格时，交叉梯度总惩罚如何变化。
      注意：平行但错位的边界交叉梯度仍为零——它只管方向，不管位置重合。
      为了看清这一点，(b) 用一条竖直边界对一条倾斜边界，并改变倾角。

例子二（深度加权 / 重加权）：
  一维深度剖面、单个地表重力观测（轴上点质量核 a_j ~ 1/z_j^2 的简化），
  真异常在 2 km 深。比较无加权与深度加权 w_j = 1/(z_j+z0)^(beta/2)
  岭回归反演的异常质心深度：无加权把异常压向地表，加权把它拉回深部。

运行：python3 yanggao_crossgradient_examples.py
输出：打印数值表，并在 ../assets/ 下生成两张 SVG 配图。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "..", "assets")
os.makedirs(ASSETS, exist_ok=True)

# ---------------------------------------------------------------- 例子一 a
print("=== Example 1a: |g1 x g2|^2 for unit gradients, angle theta ===")
for deg in [0, 15, 30, 45, 60, 90]:
    th = np.deg2rad(deg)
    g1 = np.array([1.0, 0.0, 0.0])
    g2 = np.array([np.cos(th), np.sin(th), 0.0])
    cross = np.cross(g1, g2)
    print(f"theta={deg:3d} deg   |cross|^2={np.dot(cross, cross):.4f}"
          f"   sin^2(theta)={np.sin(th)**2:.4f}")

# ---------------------------------------------------------------- 例子一 b
# 二维网格 41x41；m1 为竖直阶跃边界（x>=0 取 1），m2 为倾斜阶跃边界，
# 倾角 phi 表示边界法向相对 x 轴转过的角度。梯度用 np.gradient（中心差分）。
print("\n=== Example 1b: cross-gradient penalty vs boundary-normal angle ===")
n = 41
x = np.linspace(-2, 2, n)
y = np.linspace(-2, 2, n)
X, Y = np.meshgrid(x, y)
eps = 0.3                                  # 边界平滑宽度（模拟反演的平滑边界）
m1 = 0.5 * (1 + np.tanh(X / eps))
gy1, gx1 = np.gradient(m1, y, x)          # 注意 np.gradient 返回顺序 (axis0, axis1)

angles = np.arange(0, 91, 15)
penalties = []
for deg in angles:
    phi = np.deg2rad(deg)
    # m2 的边界是过原点、法向为 (cos phi, sin phi) 的直线
    m2 = 0.5 * (1 + np.tanh((X * np.cos(phi) + Y * np.sin(phi)) / eps))
    gy2, gx2 = np.gradient(m2, y, x)
    # 二维情形叉积只有 z 分量：t_z = d_x m1 * d_y m2 - d_y m1 * d_x m2
    tz = gx1 * gy2 - gy1 * gx2
    pen = float(np.sum(tz**2))
    penalties.append(pen)
    print(f"phi={deg:3d} deg   sum t_z^2 = {pen:.4f}")

# 平行错位检验：m2 边界平行但右移 0.5
m2_shift = 0.5 * (1 + np.tanh((X - 0.5) / eps))
gy2, gx2 = np.gradient(m2_shift, y, x)
tz = gx1 * gy2 - gy1 * gx2
print(f"parallel but shifted by 0.5: sum t_z^2 = {float(np.sum(tz**2)):.4f}"
      "  (cross-gradient does NOT penalize offset)")

# ---------------------------------------------------------------- 例子二
print("\n=== Example 2: depth weighting in 1-D gravity toy inversion ===")
# 深度网格：0.25 km 到 4 km，共 16 个单元，间距 0.25 km
z = np.arange(0.25, 4.01, 0.25)           # 单元中心深度 (km)
M = len(z)
z_true = 2.0
j_true = int(np.argmin(np.abs(z - z_true)))
m_true = np.zeros(M)
m_true[j_true] = 1.0                      # 真异常：只在 2 km 处一个单元

# 简化正演核：轴上点质量重力 a_j = 1 / z_j^2（略去常数 G 与单元体积）
# 这是位场核随深度衰减的极端简化：真实三维棱柱核衰减慢一些，
# 但“浅部单元对数据的影响远大于深部”这一定性事实相同。
a = 1.0 / z**2
d = a @ m_true                            # 无噪声观测（标量）
print(f"true anomaly at z={z[j_true]:.2f} km, datum d={d:.4f}")
print(f"kernel at 0.25 km = {a[0]:.2f}, at 2 km = {a[j_true]:.4f},"
      f" ratio = {a[0]/a[j_true]:.0f}x")

lam = 0.05                                # 正则参数（两组相同，只换权重）

def ridge(a, d, W, lam):
    """解 min ||a^T m - d||^2 + lam ||W m||^2。
    正规方程 (a a^T + lam W^T W) m = a d；W 为对角阵时 W^T W = diag(w^2)。"""
    A_mat = np.outer(a, a) + lam * np.diag(np.diag(W)**2)
    return np.linalg.solve(A_mat, a * d)

def centroid(m):
    """用 |m| 加权的质心深度，衡量异常被放在多深。"""
    return float(np.sum(z * np.abs(m)) / np.sum(np.abs(m)))

m_noweight = ridge(a, d, np.eye(M), lam)

beta, z0 = 2.0, 0.25                      # 深度权重指数与偏移（原文式 5 形式）
w = 1.0 / (z + z0)**(beta / 2)            # 深部 w 小 -> 惩罚轻 -> 允许深部放异常
m_weighted = ridge(a, d, np.diag(w), lam)

for name, m in [("no weighting", m_noweight), ("depth weighted", m_weighted)]:
    pred = a @ m
    print(f"{name:15s} centroid depth = {centroid(m):.3f} km,"
          f" peak at z = {z[int(np.argmax(np.abs(m)))]:.2f} km,"
          f" data fit pred/d = {pred/d:.4f}")

print("\ndepth z (km) |  m_true | m_noweight | m_weighted | weight w")
for j in range(M):
    print(f"{z[j]:8.2f}    | {m_true[j]:7.3f} | {m_noweight[j]:10.4f} |"
          f" {m_weighted[j]:10.4f} | {w[j]:.4f}")

# ---------------------------------------------------------------- 配图一
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
th = np.linspace(0, np.pi / 2, 200)
axes[0].plot(np.rad2deg(th), np.sin(th)**2, lw=2)
axes[0].set_xlabel("angle between gradients (deg)")
axes[0].set_ylabel(r"$|\nabla m_1 \times \nabla m_2|^2$ (unit gradients)")
axes[0].set_title(r"(a) $\sin^2\theta$ law")
axes[0].grid(alpha=0.3)

axes[1].plot(angles, penalties, "o-", lw=2)
axes[1].set_xlabel("boundary-normal angle phi (deg)")
axes[1].set_ylabel(r"$\sum t_z^2$ on 41x41 grid")
axes[1].set_title("(b) grid penalty vs boundary angle")
axes[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(ASSETS, "yanggao-cross-gradient.svg"))
plt.close(fig)

# ---------------------------------------------------------------- 配图二
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
axes[0].plot(m_true, z, "k--", lw=2, label="true")
axes[0].plot(m_noweight, z, "o-", lw=2, label="no weighting")
axes[0].plot(m_weighted, z, "s-", lw=2, label="depth weighted")
axes[0].invert_yaxis()
axes[0].set_xlabel("model value m(z)")
axes[0].set_ylabel("depth z (km)")
axes[0].set_title("(a) recovered anomaly vs depth")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(a / a.max(), z, "o-", lw=2, label=r"kernel $a_j\propto 1/z_j^2$ (norm.)")
axes[1].plot(w / w.max(), z, "s-", lw=2, label=r"weight $w_j$ (norm.)")
axes[1].invert_yaxis()
axes[1].set_xlabel("normalized value")
axes[1].set_ylabel("depth z (km)")
axes[1].set_title("(b) kernel decay vs depth weight")
axes[1].legend()
axes[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(ASSETS, "yanggao-reweighting.svg"))
plt.close(fig)

print("\nfigures written to", os.path.normpath(ASSETS))
