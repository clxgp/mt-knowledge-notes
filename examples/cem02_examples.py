"""第2章实操：达朗贝尔行波、热核扩散、调和函数极值与平均值。

运行：python cem02_examples.py
只依赖 numpy 与 matplotlib。打印正文全部数值，并生成 3 张 SVG 图到 ../assets/。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
os.makedirs(ASSETS, exist_ok=True)

print("=== 1) d'Alembert 手算例：三角初位移，初速度为零，c=2 ===")


def phi_tri(x):
    """三角峰：|x|<1 时 1-|x|，其余为 0。"""
    return np.maximum(1 - np.abs(x), 0.0)


def dalembert(x, t, c, phi, psi_int=None):
    """u(x,t)=[phi(x-ct)+phi(x+ct)]/2 + (1/2c) int_{x-ct}^{x+ct} psi(s) ds。
    本例 psi=0，第二项为零。"""
    return 0.5 * (phi(x - c * t) + phi(x + c * t))


# 手算点：x=0.5, t=0.25, c=2 -> x-ct=0, x+ct=1 -> phi(0)=1, phi(1)=0 -> u=0.5
print(f"u(0.5, 0.25) = [phi(0)+phi(1)]/2 = {dalembert(0.5, 0.25, 2, phi_tri):.4f}")
print(f"u(0, 0.25)   = [phi(-0.5)+phi(0.5)]/2 = {dalembert(0.0, 0.25, 2, phi_tri):.4f}")
print(f"u(0, 0.5)    = [phi(-1)+phi(1)]/2 = {dalembert(0.0, 0.5, 2, phi_tri):.4f}")

print("\n=== 2) 高斯初位移的行波分裂（c=1, psi=0）===")
phi_g = lambda x: np.exp(-x ** 2)
for t in [0.0, 0.5, 1.0, 1.5]:
    print(f"t={t:.1f}  u(0,t)=exp(-t^2)={dalembert(0.0, t, 1, phi_g):.4f}")

print("\n=== 3) 热核 G(x,t)=exp(-x^2/(4at))/sqrt(4 pi a t)，a=1 ===")


def heat_kernel(x, t, a=1.0):
    return np.exp(-x ** 2 / (4 * a * t)) / np.sqrt(4 * np.pi * a * t)


for t in [0.01, 0.1, 1.0]:
    print(f"t={t:5.2f}  peak G(0,t)={heat_kernel(0.0, t):.4f}  "
          f"G(1,t)={heat_kernel(1.0, t):.4e}")
# 数值验证热核满足 u_t = a u_xx：中心差分算残差（x=0.7, t=0.3）
x0, t0, h = 0.7, 0.3, 1e-4
u_t = (heat_kernel(x0, t0 + h) - heat_kernel(x0, t0 - h)) / (2 * h)
u_xx = (heat_kernel(x0 + h, t0) - 2 * heat_kernel(x0, t0)
        + heat_kernel(x0 - h, t0)) / h ** 2
print(f"check at (0.7,0.3): u_t={u_t:.6f}  u_xx={u_xx:.6f}  diff={abs(u_t-u_xx):.2e}")
# 热核总热量守恒：对 x 数值积分应恒为 1
xs = np.linspace(-8, 8, 20001)
for t in [0.05, 0.5]:
    print(f"int G(x,{t}) dx = {np.trapz(heat_kernel(xs, t), xs):.6f}")

print("\n=== 4) 调和函数 u=x^2-y^2：极值在边界、平均值性质 ===")
g = np.linspace(-1, 1, 401)
X, Y = np.meshgrid(g, g)
U = X ** 2 - Y ** 2
inner = U[1:-1, 1:-1]
print(f"max interior = {inner.max():.4f}   max on boundary = "
      f"{max(U[0].max(), U[-1].max(), U[:, 0].max(), U[:, -1].max()):.4f}")
print(f"min interior = {inner.min():.4f}   min on boundary = "
      f"{min(U[0].min(), U[-1].min(), U[:, 0].min(), U[:, -1].min()):.4f}")
# 平均值：圆心 (0.2,-0.1)、半径 0.5 的圆周平均应等于圆心值
th = np.linspace(0, 2 * np.pi, 20001)
cx, cy, r = 0.2, -0.1, 0.5
vals = (cx + r * np.cos(th)) ** 2 - (cy + r * np.sin(th)) ** 2
print(f"circle mean = {np.trapz(vals, th)/(2*np.pi):.6f}   u(center) = {cx**2-cy**2:.6f}")

# ---------- 图1：行波快照 ----------
fig, ax = plt.subplots(figsize=(6, 4.2))
x = np.linspace(-4, 4, 800)
for t in [0.0, 0.5, 1.0, 1.5]:
    ax.plot(x, dalembert(x, t, 1, phi_g), label=f"t={t}")
ax.set_xlabel("x"); ax.set_ylabel("u(x,t)")
ax.set_title("d'Alembert: one bump splits into two half-height waves (c=1)")
ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "cem02-dalembert.svg")); plt.close(fig)

# ---------- 图2：热核扩散 ----------
fig, ax = plt.subplots(figsize=(6, 4.2))
x = np.linspace(-3, 3, 800)
for t in [0.01, 0.1, 0.5, 1.0]:
    ax.plot(x, heat_kernel(x, t), label=f"t={t}")
ax.set_xlabel("x"); ax.set_ylabel("G(x,t)")
ax.set_title("Heat kernel: peak falls, width grows, area stays 1")
ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "cem02-heat-kernel.svg")); plt.close(fig)

# ---------- 图3：调和函数等值线 ----------
fig, ax = plt.subplots(figsize=(5.2, 4.4))
cs = ax.contour(X, Y, U, levels=15, cmap="viridis")
ax.clabel(cs, fontsize=7)
ax.plot([0.2], [-0.1], "ro", ms=5)
circ = plt.Circle((0.2, -0.1), 0.5, fill=False, color="r", ls="--")
ax.add_patch(circ)
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.set_title("Harmonic u=x^2-y^2: extremes on boundary,\ncircle mean = center value")
ax.set_aspect("equal")
fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "cem02-harmonic.svg")); plt.close(fig)

print("\nfigures written: cem02-dalembert.svg, cem02-heat-kernel.svg, "
      "cem02-harmonic.svg")
