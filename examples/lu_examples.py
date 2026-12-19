# -*- coding: utf-8 -*-
"""
LU 分解一章配套实操代码：从 Crout 公式到选主元、LDL^T 与数值稳定性。

运行方式（在任意目录执行都可以）：
    python lu_examples.py

依赖：只用 numpy 和 matplotlib。
输出：终端打印每个例子的数值结果；图片保存到脚本上一级目录的 assets/ 文件夹，
      文件名为 lu-*.svg。图内文字用英文，避免不同电脑缺中文字体导致乱码。

下标约定（最容易混的地方，先说清）：
    数学公式里下标从 1 开始：第 s 阶段算 L 的第 s 列、U 的第 s 行。
    Python 里下标从 0 开始：数学的第 s 阶段对应代码里的 s-1。
    本文件所有循环变量都用 Python 的 0 起下标，注释里会标明对应的数学下标。
"""

from pathlib import Path  # 用来定位脚本所在目录，保证图片存到固定位置

import matplotlib

matplotlib.use("Agg")  # 无显示器环境也能画图：先选好后端，再导入 pyplot
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

# 图片输出目录：脚本在 examples/ 里，图片放 ../assets/
ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)  # 目录不存在就创建，已存在也不报错

# 全章贯穿的主例子：整数运算，手算和代码能逐项对上
A_MAIN = np.array([[2.0, 1.0, 1.0],
                   [4.0, -6.0, 0.0],
                   [-2.0, 7.0, 2.0]])
B_MAIN = np.array([3.0, 10.0, -5.0])  # 对应精确解 x = [1, -1, 2]

# 对称例子：用来讲 LDL^T，主元 d = [2, 3, 4]，全是正数（正定）
A_SYM = np.array([[2.0, 2.0, 4.0],
                  [2.0, 5.0, 7.0],
                  [4.0, 7.0, 15.0]])


def show(name, M):
    """把矩阵打印成对齐的表格，方便和正文手算逐项核对。"""
    print(f"{name} =")
    print(np.array2string(np.asarray(M, dtype=float), precision=4,
                          suppress_small=True, max_line_width=100))


# ----------------------------------------------------------------------
# 核心算法 1：Crout 约定的 LU 分解（书上的约定，U 的对角元全为 1）
# ----------------------------------------------------------------------
def crout_lu(A, verbose=False):
    """Crout LU：A = L U，其中 U 的对角元 u_ii = 1，主元放在 L 的对角线上。

    公式（数学下标从 1 起）：
        i >= s:  l_is = a_is - sum_{k<s} l_ik u_ks        （先算 L 的第 s 列）
        j >  s:  u_sj = (a_sj - sum_{k<s} l_sk u_kj)/l_ss （再算 U 的第 s 行）
    前提：每个主元 l_ss != 0。主元为零时本函数会除以零，
    那种情况要用后面的 lu_partial_pivot（先换行再分解）。
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    L = np.zeros((n, n))   # 下三角：对角线以上永远是 0
    U = np.eye(n)          # 上三角：对角线先全部设为 1（Crout 约定）
    for s in range(n):     # s 是 Python 下标；数学上这是第 s+1 阶段
        # 第一步：算 L 的第 s 列（数学第 s+1 列），从对角元往下
        for i in range(s, n):
            # 求和项 sum_{k<s} l_ik u_ks：k 是哑指标，只涉及已算好的前 s 列/行
            already = sum(L[i, k] * U[k, s] for k in range(s))
            L[i, s] = A[i, s] - already
        if abs(L[s, s]) < 1e-14:
            raise ZeroDivisionError(
                f"第 {s + 1} 阶段主元 l_{s + 1}{s + 1} 为零，需要选主元（换行）")
        # 第二步：算 U 的第 s 行（数学第 s+1 行），从对角元右边开始
        for j in range(s + 1, n):
            already = sum(L[s, k] * U[k, j] for k in range(s))
            U[s, j] = (A[s, j] - already) / L[s, s]  # 除以本阶段主元
        if verbose:
            print(f"--- 第 {s + 1} 阶段结束（L 第 {s + 1} 列、U 第 {s + 1} 行已算好）---")
            show("L（未算位置暂时为 0）", L)
            show("U（未算位置暂时为 0，对角恒为 1）", U)
    return L, U


def forward_substitution(L, b, unit_diagonal=False):
    """前代：解下三角方程 L y = b，从第一个方程往下逐个求 y_i。

    数学公式：y_i = (b_i - sum_{k<i} l_ik y_k) / l_ii。
    若 L 是单位下三角（l_ii = 1，如 Doolittle/LDL^T 约定），
    传 unit_diagonal=True 可以省掉除法；不传也对，只是多除以 1。
    """
    L = np.asarray(L, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)
    y = np.zeros(n)
    for i in range(n):                       # i 从 0 到 n-1：自上而下
        already = sum(L[i, k] * y[k] for k in range(i))  # 已知 y_k 的贡献
        diag = 1.0 if unit_diagonal else L[i, i]
        y[i] = (b[i] - already) / diag
    return y


def back_substitution(U, y, unit_diagonal=False):
    """回代：解上三角方程 U x = y，从最后一个方程往上逐个求 x_i。

    数学公式：x_i = (y_i - sum_{k>i} u_ik x_k) / u_ii。
    Crout 约定下 u_ii = 1，传 unit_diagonal=True。
    """
    U = np.asarray(U, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):           # i 从 n-1 到 0：自下而上
        already = sum(U[i, k] * x[k] for k in range(i + 1, n))
        diag = 1.0 if unit_diagonal else U[i, i]
        x[i] = (y[i] - already) / diag
    return x


def solve_crout(L, U, b):
    """用 Crout 分解解 A x = b：先前代 L y = b，再回代 U x = y。"""
    y = forward_substitution(L, b)                    # L 对角是主元，要除
    x = back_substitution(U, y, unit_diagonal=True)   # U 对角是 1，不用除
    return x, y


# ----------------------------------------------------------------------
# 核心算法 2：带部分选主元的 LU（Doolittle 约定，L 的对角元全为 1）
# ----------------------------------------------------------------------
def lu_partial_pivot(A):
    """部分选主元 LU：返回 P, L, U，使 P A = L U。

    Doolittle 约定：L 是单位下三角（对角全 1），主元在 U 的对角线上。
    每一步先在当前列的剩余行里挑绝对值最大的元素当主元，换到对角位置，
    再消元；消元乘子 m_ik = U[i,k]/U[k,k] 存进 L 的 (i,k) 位置。
    这样每个乘子的绝对值都不超过 1，舍入误差不容易被放大。
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    U = A.copy()        # U 从 A 开始，消元后变成上三角
    L = np.eye(n)       # L 从单位阵开始，严格下三角位置存消元乘子
    P = np.eye(n)       # P 记录行交换：最终 P A 是换过行的 A
    for k in range(n - 1):  # k 是当前主元列（Python 下标）
        # 在第 k 列的第 k..n-1 行里找绝对值最大者
        pivot_row = k + int(np.argmax(np.abs(U[k:, k])))
        if abs(U[pivot_row, k]) < 1e-14:
            raise ZeroDivisionError("整列都是零，矩阵奇异，LU 分解不存在")
        if pivot_row != k:
            U[[k, pivot_row]] = U[[pivot_row, k]]  # 交换 U 的两行
            P[[k, pivot_row]] = P[[pivot_row, k]]  # P 同步记录这次交换
            if k > 0:
                # 已经存好的乘子也要跟着换行，否则 L 与 P 对不上
                L[[k, pivot_row], :k] = L[[pivot_row, k], :k]
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]            # 消元乘子，|L[i,k]| <= 1
            U[i, k:] -= L[i, k] * U[k, k:]         # 第 i 行减去乘子倍的主元行
            U[i, k] = 0.0                          # 理论上恰好为零，显式置零
    return P, L, U


def solve_pivot(P, L, U, b):
    """用 P A = L U 解 A x = b：先解 L y = P b，再解 U x = y。"""
    y = forward_substitution(L, P @ b, unit_diagonal=True)  # L 对角是 1
    x = back_substitution(U, y)                             # U 对角是主元
    return x, y


# ----------------------------------------------------------------------
# 核心算法 3：对称矩阵的 LDL^T 分解（L 单位下三角，D 对角）
# ----------------------------------------------------------------------
def ldlt(A):
    """LDL^T 分解：A = L diag(d) L^T，L 是单位下三角。

    公式（数学下标从 1 起）：
        d_i   = a_ii - sum_{k<i} l_ik^2 d_k
        l_ji  = (a_ji - sum_{k<i} l_jk d_k l_ik) / d_i    (j > i)
    前提：A 对称且每个 d_i != 0。d_i 全正 <=> A 正定，此时可开方得 Cholesky。
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    L = np.eye(n)
    d = np.zeros(n)
    for i in range(n):  # 第 i 列（Python 下标），数学上第 i+1 列
        d[i] = A[i, i] - sum(L[i, k] ** 2 * d[k] for k in range(i))
        if abs(d[i]) < 1e-14:
            raise ZeroDivisionError(f"d_{i + 1} 为零，无主元 LDL^T 无法继续")
        for j in range(i + 1, n):
            already = sum(L[j, k] * d[k] * L[i, k] for k in range(i))
            L[j, i] = (A[j, i] - already) / d[i]
    return L, d


def solve_ldlt(L, d, b):
    """用 LDL^T 解 A x = b：L y = b（前代）、z = y/d（逐分量除）、L^T x = z（回代）。"""
    y = forward_substitution(L, b, unit_diagonal=True)
    z = y / d                                   # 对角方程就是逐分量除法
    x = back_substitution(L.T, z, unit_diagonal=True)
    return x, y, z


# ----------------------------------------------------------------------
# 例子 (a)：主例子的 Crout 分解——逐阶段打印，与正文手算对照
# ----------------------------------------------------------------------
def example_a_crout():
    print("=" * 64)
    print("例子 (a) Crout 分解主例子（逐阶段）")
    show("A", A_MAIN)
    L, U = crout_lu(A_MAIN, verbose=True)
    show("最终 L（主元 2, -8, 1 在对角线上）", L)
    show("最终 U（对角全 1）", U)
    show("L @ U（应与 A 逐项相等）", L @ U)
    print("重构误差 ||L U - A|| =", np.linalg.norm(L @ U - A_MAIN))

    # 图 1：A、L、U 三个矩阵的数值热图——看清三角结构
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for ax, M, title in zip(axes, [A_MAIN, L, U],
                            ["A (full)", "L (lower, Crout)", "U (upper, diag = 1)"]):
        vmax = max(1.0, np.max(np.abs(M)))
        ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i, j]:g}", ha="center", va="center",
                        fontsize=12, color="black")
        ax.set_title(title)
        ax.set_xticks(range(3), ["col 1", "col 2", "col 3"])
        ax.set_yticks(range(3), ["row 1", "row 2", "row 3"])
    fig.suptitle("(a) A = L U with the Crout convention (u_ii = 1)")
    fig.tight_layout()
    fig.savefig(ASSETS / "lu-structure.svg", dpi=150)
    plt.close(fig)
    print("已保存图: assets/lu-structure.svg")

    # 图 2：n=4 时每个元素的计算顺序——第 s 阶段先算 L 第 s 列，再算 U 第 s 行
    n = 4
    order_L = np.zeros((n, n), dtype=int)  # 0 表示结构零，不需要算
    order_U = np.zeros((n, n), dtype=int)
    stage_L = np.zeros((n, n), dtype=int)
    stage_U = np.zeros((n, n), dtype=int)
    counter = 0
    for s in range(n):
        for i in range(s, n):        # L 的第 s 列，自上而下
            counter += 1
            order_L[i, s] = counter
            stage_L[i, s] = s + 1
        for j in range(s + 1, n):    # U 的第 s 行，自左而右
            counter += 1
            order_U[s, j] = counter
            stage_U[s, j] = s + 1
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
    for ax, order, stage, title in [
            (axes[0], order_L, stage_L, "L: column by column"),
            (axes[1], order_U, stage_U, "U: row by row (diag = 1, free)")]:
        shown = np.where(order > 0, stage, np.nan)  # 颜色 = 阶段号
        ax.imshow(shown, cmap="tab10", vmin=1, vmax=10)
        for i in range(n):
            for j in range(n):
                if order[i, j] > 0:
                    ax.text(j, i, str(order[i, j]), ha="center", va="center",
                            fontsize=13, fontweight="bold")
                elif title.startswith("U") and i == j:
                    ax.text(j, i, "1", ha="center", va="center", fontsize=13)
                else:
                    ax.text(j, i, "0", ha="center", va="center",
                            fontsize=13, color="gray")
        ax.set_title(title)
        ax.set_xticks(range(n), [f"col {j + 1}" for j in range(n)])
        ax.set_yticks(range(n), [f"row {i + 1}" for i in range(n)])
    fig.suptitle("(a) Computation order for n = 4 (number = order, color = stage)")
    fig.tight_layout()
    fig.savefig(ASSETS / "lu-computation-order.svg", dpi=150)
    plt.close(fig)
    print("已保存图: assets/lu-computation-order.svg")
    return L, U


# ----------------------------------------------------------------------
# 例子 (b)：用分解解方程 + 多个右端项复用同一次分解
# ----------------------------------------------------------------------
def example_b_solve(L, U):
    print("=" * 64)
    print("例子 (b) 前代 + 回代解 A x = b，及多右端复用")
    x, y = solve_crout(L, U, B_MAIN)
    print("b =", B_MAIN)
    print("前代 L y = b  ->  y =", y)
    print("回代 U x = y  ->  x =", x)
    print("残差 b - A x =", B_MAIN - A_MAIN @ x)

    # 同一个 A、三个不同的 b：分解只做一次，每次只做两次三角求解
    B_many = np.array([[3.0, 2.0, 1.0],     # 三列是三个右端项
                       [10.0, -6.0, 4.0],
                       [-5.0, 7.0, -2.0]])
    X = np.column_stack([solve_crout(L, U, B_many[:, j])[0]
                         for j in range(B_many.shape[1])])
    show("三个右端项 B（每列一个）", B_many)
    show("对应解 X（每列一个）", X)
    print("最大残差 ||B - A X|| =", np.linalg.norm(B_many - A_MAIN @ X))

    # 图 3：求解流程——分解一次，三角求解可以重复很多次
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    boxes = [
        (0.2, 1.1, 1.7, 1.1, "A x = b\n(given)"),
        (2.5, 1.1, 1.9, 1.1, "factor once\nA = L U"),
        (5.0, 1.9, 1.9, 1.0, "forward\nL y = b"),
        (5.0, 0.3, 1.9, 1.0, "new b: reuse\nL, U"),
        (7.5, 1.1, 1.9, 1.1, "back\nU x = y"),
    ]
    for x0, y0, w, h, text in boxes:
        ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                                    boxstyle="round,pad=0.06",
                                    facecolor="#eef6f6", edgecolor="#0e6e6e"))
        ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center",
                fontsize=11)
    for (x1, y1), (x2, y2) in [((1.9, 1.65), (2.5, 1.65)),
                               ((4.4, 1.9), (5.0, 2.4)),
                               ((6.9, 2.4), (7.5, 1.9)),
                               ((5.95, 1.3), (5.95, 1.9))]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#0e6e6e", lw=1.6))
    ax.set_title("(b) Factor once, then each right-hand side costs two triangular solves")
    fig.tight_layout()
    fig.savefig(ASSETS / "lu-solve-flow.svg", dpi=150)
    plt.close(fig)
    print("已保存图: assets/lu-solve-flow.svg")


# ----------------------------------------------------------------------
# 例子 (c)：计算量——分解 O(n^3)，三角求解 O(n^2)
# ----------------------------------------------------------------------
def example_c_cost():
    print("=" * 64)
    print("例子 (c) 计算量：分解 vs 三角求解")
    for n in [10, 100, 1000]:
        factor_flops = 2.0 * n ** 3 / 3.0   # 分解：约 2n^3/3 次浮点运算
        solve_flops = 2.0 * n ** 2           # 两次三角求解：约 2n^2 次
        print(f"n={n:5d}  分解约 {factor_flops:.3e} flops，"
              f"一次求解约 {solve_flops:.3e} flops，"
              f"分解/求解 = {factor_flops / solve_flops:.1f} 倍")

    n = np.logspace(1, 4, 200)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.loglog(n, 2 * n ** 3 / 3, lw=2, label="LU factorization: 2n^3/3")
    ax.loglog(n, 2 * n ** 2, lw=2, label="two triangular solves: 2n^2")
    ax.loglog(n, 2 * n ** 3, "--", lw=1.2, label="explicit inverse + multiply: ~2n^3")
    ax.set_xlabel("matrix size n")
    ax.set_ylabel("floating-point operations (flops)")
    ax.set_title("(c) Why factor once and reuse: O(n^3) vs O(n^2)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "lu-cost.svg", dpi=150)
    plt.close(fig)
    print("已保存图: assets/lu-cost.svg")


# ----------------------------------------------------------------------
# 例子 (d)：零主元、小主元与部分选主元 P A = L U
# ----------------------------------------------------------------------
def example_d_pivot():
    print("=" * 64)
    print("例子 (d) 选主元：零主元、小主元、P A = L U")

    # 零主元：矩阵可逆，但 Crout 第一步就要除以 l_11 = 0
    A_zero = np.array([[0.0, 1.0], [1.0, 0.0]])
    try:
        crout_lu(A_zero)
    except ZeroDivisionError as err:
        print("零主元例子 [[0,1],[1,0]]：Crout 失败 ->", err)
    P, L, U = lu_partial_pivot(A_zero)  # 换行后立刻可解
    show("换行后的 P", P)
    show("L（Doolittle，单位下三角）", L)
    show("U（主元在对角线上）", U)
    print("||P A - L U|| =", np.linalg.norm(P @ A_zero - L @ U))

    # 主例子做选主元：第一列最大元是 4（第 2 行），先交换第 1、2 行
    P, L, U = lu_partial_pivot(A_MAIN)
    show("主例子 P（交换第 1、2 行）", P)
    show("主例子 L（乘子 1/2, -1/2, 1）", L)
    show("主例子 U（主元 4, 4, 1）", U)
    print("||P A - L U|| =", np.linalg.norm(P @ A_MAIN - L @ U))
    x, y = solve_pivot(P, L, U, B_MAIN)
    print("P b =", P @ B_MAIN, " 前代 y =", y, " 回代 x =", x)

    # 随机矩阵批量验证：P A = L U 且解与 numpy 一致
    rng = np.random.default_rng(20261219)  # 固定种子，结果可复现
    worst = 0.0
    for _ in range(50):
        M = rng.standard_normal((8, 8))
        rhs = rng.standard_normal(8)
        P, L, U = lu_partial_pivot(M)
        worst = max(worst, np.linalg.norm(P @ M - L @ U))
        x, _ = solve_pivot(P, L, U, rhs)
        worst = max(worst, np.linalg.norm(M @ x - rhs))
    print("50 个随机 8x8 矩阵：最大重构/残差误差 =", f"{worst:.3e}")

    # 图 4：小主元时乘子如何爆炸；选主元后乘子被压到 1 以内
    eps = np.logspace(-12, -1, 100)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.loglog(eps, 1.0 / eps, lw=2,
              label="no pivoting: multiplier = 1/eps")
    ax.loglog(eps, eps, lw=2,
              label="partial pivoting: multiplier = eps")
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("small pivot eps in [[eps, 1], [1, 1]]")
    ax.set_ylabel("elimination multiplier magnitude")
    ax.set_title("(d) Small pivots make huge multipliers; pivoting caps them at 1")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "lu-pivoting.svg", dpi=150)
    plt.close(fig)
    print("已保存图: assets/lu-pivoting.svg")


# ----------------------------------------------------------------------
# 例子 (e)：对称矩阵的 LDL^T、d 的符号与 Cholesky
# ----------------------------------------------------------------------
def example_e_ldlt():
    print("=" * 64)
    print("例子 (e) 对称矩阵 LDL^T 与 d 的符号")
    L, d = ldlt(A_SYM)
    show("A（对称）", A_SYM)
    show("L（单位下三角）", L)
    print("d =", d, "（全正 => A 正定）")
    show("L diag(d) L^T（应与 A 相等）", L @ np.diag(d) @ L.T)
    b = np.array([8.0, 14.0, 26.0])  # 对应精确解 x = [1, 1, 1]
    x, y, z = solve_ldlt(L, d, b)
    print("b =", b, " 前代 y =", y, " z = y/d =", z, " 回代 x =", x)

    # Cholesky 因子就是把 sqrt(d) 吸收进 L 的每一列
    C = L * np.sqrt(d)  # 第 k 列乘 sqrt(d_k)：广播按列缩放
    show("Cholesky 因子 C = L diag(sqrt(d))", C)
    print("||C C^T - A|| =", np.linalg.norm(C @ C.T - A_SYM))

    # 不定矩阵：d 出现负数，说明既不正定也不负定
    A_indef = np.array([[2.0, 1.0], [1.0, -1.0]])
    L2, d2 = ldlt(A_indef)
    print("不定例子 [[2,1],[1,-1]] 的 d =", d2, "（一正一负 => 不定）")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, dd, title in [(axes[0], d, "positive definite: all d > 0"),
                          (axes[1], d2, "indefinite: d has both signs")]:
        colors = ["#0e6e6e" if v > 0 else "#c0392b" for v in dd]
        ax.bar(range(1, len(dd) + 1), dd, color=colors)
        ax.axhline(0, color="black", lw=0.9)
        for i, v in enumerate(dd, start=1):
            ax.text(i, v + (0.12 if v > 0 else -0.35), f"{v:g}",
                    ha="center", fontsize=12)
        ax.set_xlabel("pivot index i")
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("d_i")
    fig.suptitle("(e) Signs of d in LDL^T reveal definiteness")
    fig.tight_layout()
    fig.savefig(ASSETS / "lu-ldlt-signs.svg", dpi=150)
    plt.close(fig)
    print("已保存图: assets/lu-ldlt-signs.svg")


# ----------------------------------------------------------------------
# 例子 (f)：病态矩阵——残差小不等于解准（Hilbert 矩阵）
# ----------------------------------------------------------------------
def example_f_hilbert():
    print("=" * 64)
    print("例子 (f) Hilbert 矩阵：残差 vs 真误差")
    ns = list(range(2, 13))
    conds, errs, resids = [], [], []
    for n in ns:
        # Hilbert 矩阵 H_ij = 1/(i+j-1)（数学下标），著名的病态矩阵
        H = np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])
        x_true = np.ones(n)
        b = H @ x_true
        P, L, U = lu_partial_pivot(H)
        x, _ = solve_pivot(P, L, U, b)
        cond = np.linalg.cond(H)
        err = np.linalg.norm(x - x_true) / np.linalg.norm(x_true)
        resid = np.linalg.norm(b - H @ x) / np.linalg.norm(b)
        conds.append(cond)
        errs.append(err)
        resids.append(max(resid, 1e-17))  # 残差可能恰好为 0，画图时给个下限
        print(f"n={n:2d}  cond={cond:.3e}  相对真误差={err:.3e}  "
              f"相对残差={resid:.3e}")

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.semilogy(ns, errs, "o-", lw=2, label="relative true error")
    ax.semilogy(ns, resids, "s-", lw=2, label="relative residual")
    ax.set_xlabel("Hilbert matrix size n")
    ax.set_ylabel("relative error / residual")
    ax.set_title("(f) Small residual does not guarantee an accurate solution")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "lu-hilbert.svg", dpi=150)
    plt.close(fig)
    print("已保存图: assets/lu-hilbert.svg")


# ----------------------------------------------------------------------
# 例子 (g)：稀疏矩阵的填充（fill-in）——箭头矩阵
# ----------------------------------------------------------------------
def example_g_fillin():
    print("=" * 64)
    print("例子 (g) 稀疏填充：箭头矩阵分解后变稠密")
    n = 5
    A = np.diag(np.full(n, 4.0))   # 对角线
    A[0, 1:] = 1.0                 # 第一行（箭杆）
    A[1:, 0] = 1.0                 # 第一列（箭杆）
    show("箭头矩阵 A（只有第一行、第一列和对角线非零）", A)
    P, L, U = lu_partial_pivot(A)
    show("L", L)
    show("U", U)
    print(f"A 非零元个数 = {np.count_nonzero(A)}，"
          f"L 非零元个数 = {np.count_nonzero(np.abs(L) > 1e-12)}，"
          f"U 非零元个数 = {np.count_nonzero(np.abs(U) > 1e-12)}")
    print("原本为零的位置在 L、U 中变非零，这就是填充（fill-in）")

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for ax, M, title in zip(axes, [A, L, U],
                            ["A: 13 nonzeros", "L: 15 nonzeros",
                             "U: 15 nonzeros"]):
        ii, jj = np.nonzero(np.abs(M) > 1e-12)
        ax.scatter(jj + 1, ii + 1, s=90, marker="s", color="#0e6e6e")
        ax.set_xlim(0.5, n + 0.5)
        ax.set_ylim(n + 0.5, 0.5)  # 行号向下增大，和矩阵写法一致
        ax.set_xticks(range(1, n + 1))
        ax.set_yticks(range(1, n + 1))
        ax.set_xlabel("column")
        ax.set_ylabel("row")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.set_aspect("equal")
    fig.suptitle("(g) Fill-in: zeros of A become nonzeros in L and U")
    fig.tight_layout()
    fig.savefig(ASSETS / "lu-fill-in.svg", dpi=150)
    plt.close(fig)
    print("已保存图: assets/lu-fill-in.svg")


if __name__ == "__main__":
    L_main, U_main = example_a_crout()
    example_b_solve(L_main, U_main)
    example_c_cost()
    example_d_pivot()
    example_e_ldlt()
    example_f_hilbert()
    example_g_fillin()
    print("=" * 64)
    print("全部例子运行完毕，图已保存到 assets/lu-*.svg")
