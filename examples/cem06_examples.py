# -*- coding: utf-8 -*-
"""
第 6 章配套实操代码：有限差分与 FDTD（一维 Yee 网格）。

运行方式（在任意目录执行都可以）：
    python cem06_examples.py

依赖：只用 numpy 和 matplotlib。
输出：终端打印正文所有数值；图片保存到脚本上一级目录的 assets/ 文件夹，
      文件名为 cem06-*.svg。图内文字用英文，避免不同电脑缺中文字体导致乱码。

约定（先说清）：
    一维问题取电场 E_y（下文简写 E）与磁场 H_z（简写 H），
    归一化单位 ε = μ = 1，于是波速 c = 1、波阻抗 η = 1。
    E 放在整数节点 x_i = i·dx、整数时刻 t^n = n·dt；
    H 放在半格点 x_{i+1/2}、半时刻 t^{n+1/2}（Yee 交错网格）。
    Courant 数 r = c·dt/dx，本章一维稳定性要求 r ≤ 1。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无显示器环境也能画图
import matplotlib.pyplot as plt
import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------
# 一维 Yee 更新：先用 E 更新 H（半步），再用 H 更新 E（半步）
#   H_{i+1/2}^{n+1/2} = H_{i+1/2}^{n-1/2} - r (E_{i+1}^n - E_i^n)
#   E_i^{n+1}         = E_i^n - r (H_{i+1/2}^{n+1/2} - H_{i-1/2}^{n+1/2})
# 两端取 E = 0（理想电导体边界，只为演示；正文讲吸收边界思想）
# ----------------------------------------------------------------------
def fdtd_1d(E0, r, nsteps, record_steps=()):
    """推进 nsteps 步。E0 是初始电场数组（长度 M），H 初始为零（长度 M-1）。

    返回 (最终 E, 记录的快照字典 {步数: E 数组}, 每步 max|E| 的历史)。
    """
    E = E0.astype(float).copy()
    H = np.zeros(len(E) - 1)          # H 在相邻 E 节点之间
    snaps = {}
    history = [np.max(np.abs(E))]
    if 0 in record_steps:
        snaps[0] = E.copy()
    for n in range(1, nsteps + 1):
        H -= r * np.diff(E)           # H 更新：差分 E_{i+1}-E_i，天然中心
        E[1:-1] -= r * np.diff(H)     # E 更新：差分 H_{i+1/2}-H_{i-1/2}
        E[0] = E[-1] = 0.0            # 两端 PEC 边界
        history.append(np.max(np.abs(E)))
        if n in record_steps:
            snaps[n] = E.copy()
    return E, snaps, np.array(history)


# ----------------------------------------------------------------------
# 例子 (a)：正文手算小例子 —— dx=1, dt=0.5 (r=0.5)，单点脉冲走两步
# ----------------------------------------------------------------------
def example_a():
    print("=" * 64)
    print("例子 (a0) 中心差分精度：f=sin(x), x=1 处 f'=cos(1), 取 h=0.1")
    h = 0.1
    exact = np.cos(1.0)
    central = (np.sin(1.0 + h) - np.sin(1.0 - h)) / (2.0 * h)  # 中心差分
    forward = (np.sin(1.0 + h) - np.sin(1.0)) / h              # 前向差分
    print(f"  精确值 cos(1) = {exact:.6f}")
    print(f"  中心差分 = {central:.6f}, 误差 = {abs(central-exact):.3e}"
          f"（理论主项 h²|f'''|/6 = {h**2*exact/6.0:.3e}）")
    print(f"  前向差分 = {forward:.6f}, 误差 = {abs(forward-exact):.3e}"
          f"（理论主项 h|f''|/2 = {h*np.sin(1.0)/2.0:.3e}）")
    print("=" * 64)
    print("例子 (a) 手算例子：dx=1, r=0.5, E^0 只有中间节点为 1，H 初始为 0")
    E0 = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    # 手工逐步推进并打印中间量，与正文表格逐项对照
    E = E0.copy()
    H = np.zeros(4)
    print("n=0   E =", E, " H(半步前) =", H)
    for n in (1, 2):
        H = H - 0.5 * np.diff(E)
        print(f"  第{n}步先更新 H ->", H)
        E_new = E.copy()
        E_new[1:-1] = E[1:-1] - 0.5 * np.diff(H)
        E = E_new
        print(f"n={n}   E =", E)


# ----------------------------------------------------------------------
# 例子 (b)：高斯脉冲传播快照 —— r=0.5，脉冲分裂为左右两列波
# ----------------------------------------------------------------------
def example_b():
    print("=" * 64)
    print("例子 (b) 高斯脉冲传播：M=401 节点, dx=1, r=0.5")
    M = 401
    x = np.arange(M, dtype=float)
    E0 = np.exp(-((x - 200.0) / 12.0) ** 2)   # 中心在 200、宽约 12 格
    steps = (0, 60, 120, 180)
    _, snaps, hist = fdtd_1d(E0, r=0.5, nsteps=180, record_steps=steps)
    for n in steps:
        # 左右两列波峰等高，分别在中心两侧找峰值位置
        left = np.argmax(snaps[n][:200])
        right = 200 + np.argmax(snaps[n][200:])
        print(f"  n={n:3d} 步: max|E|={np.max(np.abs(snaps[n])):.4f}, "
              f"左/右波峰位置 x={left}/{right}（初始中心 200, 每步走 r=0.5 格）")
    print(f"  全程 max|E| 最大值 {hist.max():.4f}（不增长：稳定）")

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for n in steps:
        ax.plot(x, snaps[n], label=f"step n={n}")
    ax.set_xlim(60, 340)
    ax.set_xlabel("node index $i$ ($x_i=i\\,\\Delta x$, $\\Delta x=1$)")
    ax.set_ylabel("$E_y$")
    ax.set_title("1D FDTD: Gaussian pulse splits into two travelling waves (r=0.5)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "cem06-pulse.svg")
    plt.close(fig)


# ----------------------------------------------------------------------
# 例子 (c)：CFL 破坏 —— r=0.9 稳定 vs r=1.2 发散
# ----------------------------------------------------------------------
def example_c():
    print("=" * 64)
    print("例子 (c) CFL 对比：同一脉冲，r=0.9 与 r=1.2 各跑 300 步")
    M = 401
    x = np.arange(M, dtype=float)
    E0 = np.exp(-((x - 200.0) / 12.0) ** 2)
    _, _, h_ok = fdtd_1d(E0, r=0.9, nsteps=300)
    _, _, h_bad = fdtd_1d(E0, r=1.2, nsteps=300)
    for n in (0, 50, 100, 200, 300):
        print(f"  n={n:3d}: r=0.9 时 max|E|={h_ok[n]:.4e}   "
              f"r=1.2 时 max|E|={h_bad[n]:.4e}")

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.semilogy(h_ok, label="r = 0.9 (CFL satisfied, stable)")
    ax.semilogy(h_bad, label="r = 1.2 (CFL violated, blows up)")
    ax.set_xlabel("time step $n$")
    ax.set_ylabel(r"$\max_i |E_i^n|$")
    ax.set_title("CFL condition: stable vs unstable 1D FDTD")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "cem06-cfl.svg")
    plt.close(fig)


# ----------------------------------------------------------------------
# 例子 (d)：数值色散曲线 —— 数值相速度 / c 随每波长格点数变化
# 色散关系 sin(ω dt/2) = r sin(k dx/2)，由此解出 ω 与相速度 ω/k
# ----------------------------------------------------------------------
def example_d():
    print("=" * 64)
    print("例子 (d) 数值色散：不同每波长格点数 Nλ 下的数值相速度比 vp/c")
    for nlam in (5, 10, 20, 40):
        kdx = 2.0 * np.pi / nlam          # k·dx = 2π / Nλ
        row = []
        for r in (0.5, 0.9):
            omega_dt = 2.0 * np.arcsin(r * np.sin(kdx / 2.0))
            vp_ratio = (omega_dt / r) / kdx   # ω/(k c)，c=1, dt=r·dx
            row.append(vp_ratio)
        print(f"  Nλ={nlam:2d}: r=0.5 时 vp/c={row[0]:.4f}   "
              f"r=0.9 时 vp/c={row[1]:.4f}")

    nlam = np.linspace(4.0, 60.0, 400)
    kdx = 2.0 * np.pi / nlam
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for r in (0.5, 0.9, 1.0):
        omega_dt = 2.0 * np.arcsin(np.minimum(1.0, r * np.sin(kdx / 2.0)))
        vp = (omega_dt / r) / kdx
        ax.plot(nlam, vp, label=f"r = {r}")
    ax.axhline(1.0, color="gray", ls="--", lw=1.0, label="exact ($v_p=c$)")
    ax.set_xlabel(r"points per wavelength $N_\lambda=\lambda/\Delta x$")
    ax.set_ylabel(r"numerical phase velocity $v_p/c$")
    ax.set_title("Numerical dispersion of 1D Yee scheme")
    ax.set_ylim(0.85, 1.01)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "cem06-dispersion.svg")
    plt.close(fig)


# ----------------------------------------------------------------------
# 例子 (e)：MT 扩散方程显式格式的稳定性账（正文末尾用）
# ∂u/∂t = α ∂²u/∂x², α = 1/(μσ)；显式格式要求 dt ≤ dx²/(2α) = μσ dx²/2
# ----------------------------------------------------------------------
def example_e():
    print("=" * 64)
    print("例子 (e) MT 扩散显式格式：σ=0.01 S/m (ρ=100 Ω·m), dx=100 m")
    mu0 = 4.0 * np.pi * 1e-7
    sigma, dx = 0.01, 100.0
    dt_max = mu0 * sigma * dx**2 / 2.0
    print(f"  α = 1/(μσ) = {1.0/(mu0*sigma):.3e} m²/s")
    print(f"  dt 上限 = μσ dx²/2 = {dt_max:.3e} s")
    print(f"  1 Hz 信号一个周期 1 s，需要至少 {1.0/dt_max:.0f} 步")
    # 趋肤深度 δ = sqrt(2/(ω μ σ))，1 Hz 时的值，正文一并引用
    delta = np.sqrt(2.0 / (2.0 * np.pi * 1.0 * mu0 * sigma))
    print(f"  1 Hz 趋肤深度 δ = {delta:.0f} m（约 {delta/dx:.0f} 个网格）")


if __name__ == "__main__":
    example_a()
    example_b()
    example_c()
    example_d()
    example_e()
    print("=" * 64)
    print("图片已保存到", ASSETS)
