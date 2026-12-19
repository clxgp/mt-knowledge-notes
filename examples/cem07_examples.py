# -*- coding: utf-8 -*-
"""
第 7 章配套实操代码：MoM、FEM、FDTD 三大方法的未知量与存储量级对比。

运行方式（在任意目录执行都可以）：
    python cem07_examples.py

依赖：只用 numpy 和 matplotlib。
输出：终端打印选型量级计算表；图片保存到脚本上一级目录的 assets/ 文件夹，
      文件名为 cem07-*.svg。图内文字用英文，避免不同电脑缺中文字体导致乱码。

贯穿例子（正文手算的同一个问题）：
    边长 L 的立方体目标，电尺寸 x = L / lambda（lambda 为波长）。
    MoM：只离散表面，边长 h = lambda/10 的三角形网格，RWG 边未知量。
    FEM：离散边长 1.2L 的计算盒（含截断余量），h = lambda/10，棱边未知量。
    FDTD：同一计算盒，h = lambda/20（压数值色散），每格存 6 个场分量。
这些是量级估算模型，不是某个具体软件的精确计数；正文会逐条说明近似从哪来。
"""

from pathlib import Path  # 用来定位脚本所在目录，保证图片存到固定位置

import matplotlib

matplotlib.use("Agg")  # 无显示器环境也能画图：先选好后端，再导入 pyplot
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# 图片输出目录：脚本在 examples/ 里，图片放 ../assets/
ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)  # 目录不存在就创建，已存在也不报错

COMPLEX_BYTES = 16   # 一个复数（complex128）占 16 字节
FLOAT_BYTES = 4      # 一个单精度浮点数（float32）占 4 字节
INDEX_BYTES = 4      # 稀疏矩阵每个非零元还要存一个列下标（int32）


def mom_estimate(x):
    """矩量法（表面积分方程）量级估算，x = L/lambda。

    推导（正文第 2 节逐步算）：每个面边长 L，h=lambda/10，
    每面 (10x)^2 个小正方形、2*(10x)^2 个三角形，6 个面共 1200 x^2 个三角形。
    闭合三角网格的边数约为三角形数的 3/2 倍（每条边被 2 个三角形共用，
    每个三角形 3 条边：E = 3T/2），所以未知量 N = 1800 x^2。
    矩阵稠密：N^2 个复数全存。
    """
    n = 1800.0 * x**2
    storage_gb = n**2 * COMPLEX_BYTES / 1e9
    return n, storage_gb


def fem_estimate(x):
    """有限元法（体积离散）量级估算，x = L/lambda。

    计算盒边长 1.2L，h=lambda/10，每边格数 m = 12x，
    单元数约 m^3；棱边未知量约为单元数的 3 倍（每个节点约引出 3 条独立棱边）。
    矩阵稀疏：每行约 15 个非零元（只与相邻棱边耦合），
    每个非零元存 16 字节复数值 + 4 字节列下标。
    """
    m = 12.0 * x
    n = 3.0 * m**3
    nnz_per_row = 15.0
    storage_gb = n * nnz_per_row * (COMPLEX_BYTES + INDEX_BYTES) / 1e9
    return n, storage_gb


def fdtd_estimate(x, periods=20.0):
    """时域有限差分量级估算，x = L/lambda。

    计算盒边长 1.2L，h=lambda/20，每边格数 m = 24x，格子数 m^3，
    每格存 6 个 float32 场分量（Ex,Ey,Ez,Hx,Hy,Hz）。
    时间步由 CFL 条件限制：dt <= h/(c*sqrt(3))；
    模拟 periods 个周期需要的步数 = periods * 20 * sqrt(3)（与 x 无关，
    因为 h 随 lambda 缩放；推导见正文）。返回未知量（格子数）、存储、步数。
    """
    m = 24.0 * x
    cells = m**3
    storage_gb = cells * 6 * FLOAT_BYTES / 1e9
    steps = periods * 20.0 * np.sqrt(3.0)
    return cells, storage_gb, steps


def print_table():
    """打印选型量级计算表：电尺寸 x = 1, 3, 10, 30。"""
    print("=" * 78)
    print("量级估算表：立方体目标，电尺寸 x = L/lambda")
    print("MoM 表面 h=lambda/10；FEM 体积盒 1.2L、h=lambda/10；FDTD 盒 1.2L、h=lambda/20")
    print("=" * 78)
    header = (f"{'x=L/lambda':>10} | {'MoM 未知量':>12} {'MoM 存储':>12} | "
              f"{'FEM 未知量':>12} {'FEM 存储':>12} | {'FDTD 格子数':>13} {'FDTD 存储':>12}")
    print(header)
    print("-" * 78)
    for x in [1.0, 3.0, 10.0, 30.0]:
        n_mom, s_mom = mom_estimate(x)
        n_fem, s_fem = fem_estimate(x)
        cells, s_fdtd, steps = fdtd_estimate(x)
        print(f"{x:>10.0f} | {n_mom:>12,.0f} {s_mom:>10.3f}GB | "
              f"{n_fem:>12,.0f} {s_fem:>10.3f}GB | {cells:>13,.0f} {s_fdtd:>10.3f}GB")
    print("-" * 78)
    # 正文主例子 x=10 的逐步数字，单独打印方便逐项核对
    x = 10.0
    n_mom, s_mom = mom_estimate(x)
    n_fem, s_fem = fem_estimate(x)
    cells, s_fdtd, steps = fdtd_estimate(x)
    print(f"主例子 x=10：MoM 三角形数 = 1200*10^2 = {1200*100:,}，"
          f"未知量 N = 1.5 倍 = {n_mom:,.0f}")
    print(f"  MoM 稠密矩阵元素数 N^2 = {n_mom**2:.3e}，"
          f"存储 = N^2*16 字节 = {s_mom:.1f} GB")
    print(f"  MoM 直接法 LU 运算量约 (2/3)N^3 = {(2/3)*n_mom**3:.3e} 次复数乘加")
    print(f"  FEM 每边格数 120，单元数 120^3 = {120**3:,}，"
          f"棱边未知量约 3 倍 = {n_fem:,.0f}")
    print(f"  FEM 稀疏非零元约 15N = {15*n_fem:.3e}，存储约 {s_fem:.2f} GB")
    print(f"  FDTD 每边格数 240，格子数 240^3 = {cells:,.0f}，"
          f"场数组存储 {s_fdtd:.3f} GB")
    print(f"  FDTD 模拟 20 个周期步数 = 20*20*sqrt(3) = {steps:.0f} 步，"
          f"总更新量约 {cells*steps:.3e} 格子步")
    print()
    print("标度律（x 翻倍时）：MoM 未知量 x4、存储 x16、LU 运算 x64；")
    print("FEM 未知量与稀疏存储 x8；FDTD 格子数 x8（步数不变，因 h 随波长缩放）。")
    print()
    # 数值色散手算核对：k_num/k 约 = 1 + (k*h)^2/24，k*h = 2*pi*h/lambda
    for per_lambda in (10, 20):
        kh = 2.0 * np.pi / per_lambda
        err = kh**2 / 24.0
        phase_err_deg = np.degrees(2.0 * np.pi * 10.0 * err)  # 传播 10 个波长
        print(f"数值色散：h=lambda/{per_lambda} 时波数相对误差约 {err*100:.2f}%，"
              f"传播 10 个波长相位误差约 {phase_err_deg:.0f} 度")


def fig_growth():
    """图 1：存储量随电尺寸的增长（双对数），看斜率就是看标度律指数。"""
    x = np.logspace(0, 1.7, 60)  # 电尺寸 1 到约 50
    _, s_mom = mom_estimate(x)
    _, s_fem = fem_estimate(x)
    _, s_fdtd, _ = fdtd_estimate(x)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.loglog(x, s_mom, lw=2.2, label="MoM dense matrix  ~ x^4")
    ax.loglog(x, s_fem, lw=2.2, label="FEM sparse matrix  ~ x^3")
    ax.loglog(x, s_fdtd, lw=2.2, label="FDTD field arrays  ~ x^3")
    ax.axhline(16, color="gray", ls="--", lw=1.2)
    ax.text(1.05, 20, "16 GB memory", color="gray", fontsize=9)
    # 标出主例子 x=10 的三个点
    for func, name in [(mom_estimate, "MoM"), (fem_estimate, "FEM")]:
        _, s = func(10.0)
        ax.plot([10], [s], "o", ms=7)
        ax.annotate(f"{name} {s:.2f} GB", (10, s), textcoords="offset points",
                    xytext=(8, 6), fontsize=9)
    _, s_f, _ = fdtd_estimate(10.0)
    ax.plot([10], [s_f], "o", ms=7)
    ax.annotate(f"FDTD {s_f:.2f} GB", (10, s_f), textcoords="offset points",
                xytext=(8, -14), fontsize=9)
    ax.set_xlabel("electrical size  x = L / lambda")
    ax.set_ylabel("storage (GB)")
    ax.set_title("Storage growth: dense (MoM) vs sparse/volume (FEM, FDTD)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS / "cem07-storage-growth.svg")
    plt.close(fig)
    print("已保存图: assets/cem07-storage-growth.svg")


def fig_matrix_structure():
    """图 2：稠密 vs 稀疏矩阵结构示意（60x60，黑点为非零元）。"""
    rng = np.random.default_rng(7)  # 固定随机种子，结果可复现
    n = 60
    dense = np.abs(rng.standard_normal((n, n))) > 0.02  # 几乎全非零
    # 稀疏：主对角 + 上下各两条次对角 + 一条远耦合带，模拟局部耦合
    sparse = np.zeros((n, n), dtype=bool)
    for offset in [-12, -2, -1, 0, 1, 2, 12]:
        idx = np.arange(n)
        j = idx + offset
        valid = (j >= 0) & (j < n)
        sparse[idx[valid], j[valid]] = True
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for ax, mat, title in [
        (axes[0], dense, f"MoM: dense\nnnz = {dense.sum()} / {n*n}"),
        (axes[1], sparse, f"FEM: sparse (local coupling)\nnnz = {sparse.sum()} / {n*n}"),
    ]:
        ax.spy(mat, markersize=2.2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("column j (unknown)")
        ax.set_ylabel("row i (equation)")
    fig.tight_layout()
    fig.savefig(ASSETS / "cem07-matrix-structure.svg")
    plt.close(fig)
    print("已保存图: assets/cem07-matrix-structure.svg")
    print(f"  60x60 示意：稠密非零元 {dense.sum()} 个，"
          f"稀疏非零元 {sparse.sum()} 个（每行约 {sparse.sum()/n:.1f} 个）")


def fig_unknown_location():
    """图 3：未知量住在哪里——表面（MoM）/ 体积棱边（FEM）/ 交错网格（FDTD）。"""
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9))

    # MoM：只在物体轮廓（表面）布未知量，外部是解析的 Green 函数
    ax = axes[0]
    theta = np.linspace(0, 2 * np.pi, 25)[:-1]
    ax.plot(np.cos(theta), np.sin(theta), "o-", ms=4, lw=1.2)
    ax.text(0, 0, "object\n(no unknowns\ninside)", ha="center", va="center",
            fontsize=8, color="gray")
    ax.set_title("MoM: unknowns on surface", fontsize=10)

    # FEM：整个计算盒剖成单元，未知量在棱边上，盒外要截断
    ax = axes[1]
    for i in range(7):
        ax.plot([i / 6 * 2 - 1] * 2, [-1, 1], color="C0", lw=0.8)
        ax.plot([-1, 1], [i / 6 * 2 - 1] * 2, color="C0", lw=0.8)
    ax.add_patch(Rectangle((-0.45, -0.45), 0.9, 0.9, fill=False,
                           edgecolor="k", lw=1.6))
    ax.text(0, 0, "object", ha="center", va="center", fontsize=8)
    ax.text(0, -1.28, "truncation boundary", ha="center", fontsize=8,
            color="gray")
    ax.set_title("FEM: unknowns in volume", fontsize=10)

    # FDTD：Yee 交错网格，E 与 H 错开半格
    ax = axes[2]
    for i in range(5):
        ax.plot([i / 4 * 2 - 1] * 2, [-1, 1], color="gray", lw=0.7, ls=":")
        ax.plot([-1, 1], [i / 4 * 2 - 1] * 2, color="gray", lw=0.7, ls=":")
    ex, ey = np.meshgrid(np.linspace(-0.75, 0.75, 4), np.linspace(-1, 1, 5))
    ax.plot(ex.ravel(), ey.ravel(), ">", ms=6, label="E (edge centers)")
    hx, hy = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(-0.75, 0.75, 4))
    ax.plot(hx.ravel(), hy.ravel(), "^", ms=6, label="H (face centers)")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.set_title("FDTD: staggered Yee grid", fontsize=10)

    for ax in axes:
        ax.set_xlim(-1.35, 1.35)
        ax.set_ylim(-1.45, 1.3)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(ASSETS / "cem07-unknown-location.svg")
    plt.close(fig)
    print("已保存图: assets/cem07-unknown-location.svg")


if __name__ == "__main__":
    print_table()
    print()
    fig_growth()
    fig_matrix_structure()
    fig_unknown_location()
