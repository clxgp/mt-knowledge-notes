# -*- coding: utf-8 -*-
"""
第 4 章配套实操：Green 函数与矩量法。

运行方式（在任意目录执行都可以）：
    python cem04_examples.py

依赖：只用 numpy 和 matplotlib。图片保存到 ../assets/，文件名为 cem04-*.svg。
图内文字用英文，避免缺中文字体时乱码。

贯穿例子：第二类 Fredholm 积分方程
    u(x) - (1/2) * int_0^1 x*y*u(y) dy = 1,   x in [0, 1],
精确解 u(x) = 1 + 0.3x（正文第 5 节手算推导）。用脉冲基 + 点匹配离散，
N=2 时的矩阵元在正文里逐个手算，代码打印出来对照。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无显示器也能画图
import matplotlib.pyplot as plt
import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def green_1d(x, xi):
    """一维 Green 函数：-G'' = delta(x-xi)，G(0)=G(1)=0。

    分段线性：G(x, xi) = x_< * (1 - x_>)，其中 x_< = min(x, xi)，
    x_> = max(x, xi)。在 x=xi 处连续但斜率跳跃 -1（正文第 3 节推导）。
    """
    x = np.asarray(x, dtype=float)
    return np.minimum(x, xi) * (1.0 - np.maximum(x, xi))


def mom_matrix(n_cells):
    """脉冲基 + 点匹配离散第二类积分方程 u - (1/2)int x*y*u(y)dy = 1。

    把 [0,1] 等分为 N 个小区间（宽 h=1/N），未知量取每个区间中点
    x_i 处的函数值 u_i；积分用中点求积近似：int_0^1 g(y)dy ≈ h*sum_j g(y_j)。
    于是第 i 个方程（自由指标 i）是
        u_i - sum_j [ (1/2) * x_i * y_j * h ] u_j = 1,
    方括号里就是矩阵元 A_ij（j 是哑指标，被求和加掉）。
    返回 (中点坐标, 系数矩阵 A, 右端项 b)。
    """
    h = 1.0 / n_cells
    centers = (np.arange(n_cells) + 0.5) * h  # 每个小区间的中心
    # np.outer(c, c)[i, j] = x_i * y_j：一行代码生成全部矩阵元
    A = np.eye(n_cells) - 0.5 * np.outer(centers, centers) * h
    b = np.ones(n_cells)
    return centers, A, b


def first_kind_matrix(n_cells):
    """第一类积分方程 int_0^1 G(x,y) u(y) dy = f(x) 的离散矩阵（只看条件数）。

    核 G(x,y)=min(x,y)-x*y 是 -d^2/dx^2 的 Green 函数，它的本征值是
    1/(n*pi)^2，随 n 衰减；离散矩阵的最小奇异值随 N 增大而趋于 0，
    条件数按约 N^2 增长——这就是第一类积分方程"病态"的数值面孔。
    """
    h = 1.0 / n_cells
    centers = (np.arange(n_cells) + 0.5) * h
    G = np.minimum.outer(centers, centers) - np.outer(centers, centers)
    return G * h  # 乘 h 是中点求积的权重


def main():
    x = np.linspace(0.0, 1.0, 801)

    print("=== 1. 一维 Green 函数（源点 xi=0.4）===")
    xi = 0.4
    print(f"  峰值 G(xi, xi) = xi*(1-xi) = {xi * (1 - xi):.4f}")
    print(f"  左斜率 1-xi = {1 - xi:.4f}，右斜率 -xi = {-xi:.4f}，"
          f"跳跃 = {-xi - (1 - xi):.4f}（应为 -1）")
    # 用 Green 函数表示 -u''=1 的解：u(x) = int_0^1 G(x, y) * 1 dy
    u_num = np.array([np.trapz(green_1d(x, y), x) for y in x[::100]])
    u_exact = x[::100] * (1.0 - x[::100]) / 2.0
    print("  int G(x,y)dy 与解析解 x(1-x)/2 的最大差 = "
          f"{np.max(np.abs(u_num - u_exact)):.2e}")

    print("=== 2. 矩量法 N=2：矩阵元手算对照 ===")
    centers, A, b = mom_matrix(2)
    print(f"  中点 x_i = {centers}，h = 0.5")
    print("  A =\n", np.array2string(A, precision=6, suppress_small=True))
    u2 = np.linalg.solve(A, b)
    print(f"  解 u = {u2}，精确解 1+0.3x 在中点处 = {1 + 0.3 * centers}")

    print("=== 3. 矩量法收敛：N 增大时误差如何变 ===")
    for n_cells in [2, 4, 8, 16, 32, 64]:
        c, A, b = mom_matrix(n_cells)
        u = np.linalg.solve(A, b)
        err = np.max(np.abs(u - (1.0 + 0.3 * c)))
        print(f"  N={n_cells:3d}: 最大误差 = {err:.3e}，条件数 = {np.linalg.cond(A):.4f}")

    print("=== 4. 条件数对比：第二类（良态）vs 第一类（病态）===")
    for n_cells in [2, 4, 8, 16, 32, 64, 128]:
        _, A2, _ = mom_matrix(n_cells)
        A1 = first_kind_matrix(n_cells)
        print(f"  N={n_cells:4d}: 第二类 cond = {np.linalg.cond(A2):10.4f}，"
              f"第一类 cond = {np.linalg.cond(A1):12.2f}")

    # ---------------- 图 1：一维 Green 函数 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for xi_v in [0.25, 0.5, 0.75]:
        axes[0].plot(x, green_1d(x, xi_v), label=rf"$\xi={xi_v}$")
    axes[0].set_xlabel("x"); axes[0].set_ylabel(r"$G(x,\xi)$")
    axes[0].set_title(r"1D Green function: $-G''=\delta(x-\xi)$")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    # 叠加表示：-u''=1 的解是所有点源响应的积分
    u_full = np.array([np.trapz(green_1d(np.linspace(0, 1, 401), y),
                                     np.linspace(0, 1, 401)) for y in x])
    axes[1].plot(x, u_full, "--", lw=2, label=r"$\int_0^1 G(x,y)\,dy$")
    axes[1].plot(x, x * (1 - x) / 2, "-", lw=1, label=r"$x(1-x)/2$")
    axes[1].set_xlabel("x"); axes[1].set_ylabel("u(x)")
    axes[1].set_title(r"Superposition solves $-u''=1$")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(ASSETS / "cem04-green-1d.svg"); plt.close(fig)

    # ---------------- 图 2：矩量法解与解析解 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(x, 1.0 + 0.3 * x, "k-", lw=2, label="exact $1+0.3x$")
    for n_cells in [2, 4, 16]:
        c, A, b = mom_matrix(n_cells)
        u = np.linalg.solve(A, b)
        axes[0].plot(c, u, "o-", ms=4, label=f"MoM N={n_cells}")
    axes[0].set_xlabel("x"); axes[0].set_ylabel("u(x)")
    axes[0].set_title("Pulse basis + point matching")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    ns = np.array([2, 4, 8, 16, 32, 64, 128, 256])
    errs = []
    for n_cells in ns:
        c, A, b = mom_matrix(n_cells)
        u = np.linalg.solve(A, b)
        errs.append(np.max(np.abs(u - (1.0 + 0.3 * c))))
    axes[1].loglog(ns, errs, "o-")
    axes[1].loglog(ns, errs[0] * (2.0 / ns) ** 2, "--", label=r"$O(h^2)$ reference")
    axes[1].set_xlabel("N (number of cells)"); axes[1].set_ylabel("max error")
    axes[1].set_title("Convergence of the MoM solution")
    axes[1].legend(); axes[1].grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(ASSETS / "cem04-mom-solution.svg"); plt.close(fig)

    # ---------------- 图 3：条件数随 N 的变化 ----------------
    ns = np.array([2, 4, 8, 16, 32, 64, 128, 256])
    cond2 = [np.linalg.cond(mom_matrix(n)[1]) for n in ns]
    cond1 = [np.linalg.cond(first_kind_matrix(n)) for n in ns]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.loglog(ns, cond2, "o-", label="second kind: $I-K$ (well-posed)")
    ax.loglog(ns, cond1, "s-", label="first kind: $K$ only (ill-posed)")
    ax.set_xlabel("N (number of unknowns)"); ax.set_ylabel(r"condition number $\kappa(A)$")
    ax.set_title("Condition number vs discretization size")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(ASSETS / "cem04-condition-number.svg"); plt.close(fig)

    print("图已保存：cem04-green-1d.svg, cem04-mom-solution.svg, "
          "cem04-condition-number.svg")


if __name__ == "__main__":
    main()
