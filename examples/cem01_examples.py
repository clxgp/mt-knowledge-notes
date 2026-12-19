"""第1章实操：PDE 分类判别式、位移/传导电流比、趋肤深度。

运行：python cem01_examples.py
只依赖 numpy 与 matplotlib。打印正文全部数值，并生成 3 张 SVG 图到 ../assets/。
"""
import os

import matplotlib
matplotlib.use("Agg")  # 无显示器环境也能画图
import matplotlib.pyplot as plt
import numpy as np

# 图输出目录：相对于本脚本所在的 examples/，上一级的 assets/
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
os.makedirs(ASSETS, exist_ok=True)

EPS0 = 8.8541878128e-12  # 真空介电常数 F/m
MU0 = 4e-7 * np.pi       # 真空磁导率 H/m


def classify(a, b, c):
    """二阶线性 PDE: a u_xx + b u_xy + c u_yy + 低阶项 = 0 的分类。

    判别式 D = b^2 - 4ac：D<0 椭圆，D=0 抛物，D>0 双曲。
    注意有些教材把方程写成 a u_xx + 2b u_xy + c u_yy，此时判别式是 b^2-ac，
    两种写法等价，关键看混合项系数有没有先提出 2。
    """
    d = b * b - 4 * a * c
    kind = "elliptic" if d < 0 else ("parabolic" if d == 0 else "hyperbolic")
    return d, kind


print("=== 1) PDE 分类判别式小表 ===")
cases = [
    ("Laplace  u_xx+u_yy=0", 1, 0, 1),
    ("Heat     u_xx-u_t=0 (vars x,t)", 1, 0, 0),
    ("Wave     u_tt-u_xx=0 (vars x,t)", -1, 0, 1),
    ("u_xx+2u_xy+u_yy=0", 1, 2, 1),
    ("u_xx+4u_xy+u_yy=0", 1, 4, 1),
    ("u_xx+u_xy+u_yy=0", 1, 1, 1),
]
for name, a, b, c in cases:
    d, kind = classify(a, b, c)
    print(f"{name:38s} a={a:2d} b={b:2d} c={c:2d}  D=b^2-4ac={d:4d}  {kind}")

print("\n=== 2) 位移电流 / 传导电流 之比 |Jd|/|Jc| = omega*eps/sigma ===")


def current_ratio(freq, sigma, eps_r):
    """时谐场中 |Jd|=omega*eps*|E|，|Jc|=sigma*|E|，比值与 |E| 无关。"""
    return 2 * np.pi * freq * eps_r * EPS0 / sigma


# 大地电磁：电阻率 100 ohm·m -> sigma=0.01 S/m，取 eps_r=10
for f in [0.001, 1.0, 1000.0]:
    r = current_ratio(f, sigma=0.01, eps_r=10)
    print(f"MT   f={f:8.3f} Hz  rho=100 ohm·m  ratio={r:.3e}")
# 雷达频段穿过同样电导率的土壤：比值反过来远大于 1
for f in [1e8, 1e9]:
    r = current_ratio(f, sigma=0.01, eps_r=10)
    print(f"Radar f={f:.0e} Hz  rho=100 ohm·m  ratio={r:.3e}")
# 交界频率：omega*eps = sigma 时比值=1
f_cross = 0.01 / (2 * np.pi * 10 * EPS0)
print(f"crossover frequency (ratio=1): f = sigma/(2*pi*eps) = {f_cross:.3e} Hz")

print("\n=== 3) 趋肤深度 delta = sqrt(2/(omega*mu*sigma)) ===")


def skin_depth(freq, rho):
    """均匀半空间中场振幅衰减到地表 1/e 的深度，单位 m。"""
    sigma = 1.0 / rho
    return np.sqrt(2.0 / (2 * np.pi * freq * MU0 * sigma))


for rho in [10, 100, 1000]:
    for f in [0.01, 1.0, 100.0, 10000.0]:
        print(f"rho={rho:5d} ohm·m  f={f:9.2f} Hz  delta={skin_depth(f, rho):10.1f} m")
print(f"check: 503*sqrt(rho/f) at rho=100,f=1 -> {503*np.sqrt(100/1):.1f} m")

# ---------- 图1：判别式符号决定类型（a-c 平面上的区域） ----------
fig, ax = plt.subplots(figsize=(6, 4.2))
a = np.linspace(-2, 2, 400)
# 固定 b=1 时 D=1-4ac，D=0 即 ac=1/4，画出分界双曲线示意
for sgn in [1, -1]:
    aa = np.linspace(0.13, 2, 200) * sgn
    ax.plot(aa, 0.25 / aa, "k--", lw=1)
ax.axhline(0, color="gray", lw=0.8)
ax.axvline(0, color="gray", lw=0.8)
pts = [(1, 1, "Laplace\nelliptic"), (1, 0, "Heat\nparabolic"),
       (-1, 1, "Wave\nhyperbolic")]
for x, y, lab in pts:
    ax.plot(x, y, "o", ms=8)
    ax.annotate(lab, (x, y), textcoords="offset points", xytext=(8, 6), fontsize=9)
ax.text(0.55, -1.55, "D = b^2 - 4ac  (b fixed)\ndashed: D=0 boundary", fontsize=9)
ax.set_xlabel("a  (coefficient of u_xx)")
ax.set_ylabel("c  (coefficient of u_yy)")
ax.set_title("PDE type from the discriminant")
ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "cem01-classification.svg")); plt.close(fig)

# ---------- 图2：电流比随频率 ----------
fig, ax = plt.subplots(figsize=(6, 4.2))
f = np.logspace(-4, 10, 400)
for rho in [10, 100, 1000]:
    ax.loglog(f, current_ratio(f, 1.0 / rho, 10), label=f"rho={rho} ohm·m")
ax.axhline(1, color="k", ls="--", lw=1)
ax.axvspan(1e-4, 1e4, color="tab:blue", alpha=0.08)
ax.text(2e-4, 3e2, "MT band:\nconduction wins", fontsize=9)
ax.text(2e7, 3e-6, "radar band:\ndisplacement wins", fontsize=9)
ax.set_xlabel("frequency f (Hz)")
ax.set_ylabel("|Jd| / |Jc| = omega eps / sigma")
ax.set_title("Displacement vs conduction current (eps_r=10)")
ax.grid(alpha=0.3, which="both"); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "cem01-current-ratio.svg")); plt.close(fig)

# ---------- 图3：趋肤深度 ----------
fig, ax = plt.subplots(figsize=(6, 4.2))
f = np.logspace(-3, 4, 400)
for rho in [10, 100, 1000]:
    ax.loglog(f, skin_depth(f, rho) / 1000, label=f"rho={rho} ohm·m")
ax.set_xlabel("frequency f (Hz)")
ax.set_ylabel("skin depth delta (km)")
ax.set_title("Skin depth: delta = sqrt(2/(omega mu sigma))")
ax.grid(alpha=0.3, which="both"); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "cem01-skin-depth.svg")); plt.close(fig)

print("\nfigures written: cem01-classification.svg, cem01-current-ratio.svg, "
      "cem01-skin-depth.svg")
