# -*- coding: utf-8 -*-
"""
第 5 章配套实操代码：变分原理与有限元（一维 Poisson 方程）。

运行方式（在任意目录执行都可以）：
    python cem05_examples.py

依赖：只用 numpy 和 matplotlib。
输出：终端打印正文所有数值；图片保存到脚本上一级目录的 assets/ 文件夹，
      文件名为 cem05-*.svg。图内文字用英文，避免不同电脑缺中文字体导致乱码。

下标约定（先说清）：
    数学公式里节点编号从 0 开始写 x_0, x_1, ..., x_N（本章为方便与代码对齐，
    节点号也从 0 起）；Python 下标同样从 0 开始，所以本章公式与代码下标一致。
    单元 e 连接节点 e 与 e+1（e = 0, ..., N-1），单元长度 h = 1/N。
"""

from pathlib import Path  # 定位脚本所在目录，保证图片存到固定位置

import matplotlib

matplotlib.use("Agg")  # 无显示器环境也能画图：先选好后端，再导入 pyplot
import matplotlib.pyplot as plt
import numpy as np

# 图片输出目录：脚本在 examples/ 里，图片放 ../assets/
ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def show(name, M):
    """把矩阵打印成对齐表格，方便和正文手算逐项核对。"""
    print(f"{name} =")
    print(np.array2string(np.asarray(M, dtype=float), precision=4,
                          suppress_small=True, max_line_width=100))


# ----------------------------------------------------------------------
# 一维线性有限元求解器：-u'' = f(x)，u(0) = u(1) = 0，均匀剖分 N 个单元
# ----------------------------------------------------------------------
def fem_1d(N, f):
    """组装刚度矩阵与载荷向量，施加两端本质边界条件后求解。

    f 是可调用对象，接受数组 x 返回 f(x)（数组）。
    载荷分量 F_i = ∫ N_i(x) f(x) dx 用每单元 3 点 Gauss 求积计算
    （对本章的 f 已足够精确；手算例子里 f 为常数，可解析积出）。
    返回节点坐标 x、节点值 u（含两端 0）、完整刚度矩阵 K、载荷向量 F。
    """
    h = 1.0 / N                       # 单元长度
    x = np.linspace(0.0, 1.0, N + 1)  # 节点坐标 x_0..x_N
    K = np.zeros((N + 1, N + 1))      # 全局刚度矩阵，先全零再逐单元累加
    F = np.zeros(N + 1)               # 全局载荷向量
    Ke = (1.0 / h) * np.array([[1.0, -1.0], [-1.0, 1.0]])  # 单元刚度矩阵
    # 3 点 Gauss 求积（参考区间 [-1,1] 上的节点与权重）
    gp = np.array([-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0)])
    gw = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
    for e in range(N):                # 逐单元组装：单元 e 连接节点 e, e+1
        K[e:e + 2, e:e + 2] += Ke     # 把 2x2 单元矩阵加到全局对应位置
        # 单元载荷：把 Gauss 点映射到 [x_e, x_e+h]，形函数 N1=1-s, N2=s
        s = 0.5 * (gp + 1.0)          # 参考坐标 -> 单元内相对位置 s∈[0,1]
        xg = x[e] + s * h             # Gauss 点的实际坐标
        fg = f(xg)                    # 源项在 Gauss 点的值
        Fe = 0.5 * h * np.array([np.sum(gw * (1.0 - s) * fg),
                                 np.sum(gw * s * fg)])
        F[e:e + 2] += Fe
    # 本质边界条件 u_0 = u_N = 0：删去首尾两行两列，只解内部节点
    u = np.zeros(N + 1)
    u[1:-1] = np.linalg.solve(K[1:-1, 1:-1], F[1:-1])
    return x, u, K, F


def errors(N):
    """f = π²sin(πx) 时精确解 u = sin(πx)；返回 L2 误差与 H1 半范数误差。

    每个单元内 u_h 是线性函数，用 10 点 Gauss 求积逐单元积分误差，
    避免只在节点上比较（节点误差会比整体误差小，容易误判收敛阶）。
    """
    x, u, _, _ = fem_1d(N, lambda t: np.pi**2 * np.sin(np.pi * t))
    h = 1.0 / N
    gp, gw = np.polynomial.legendre.leggauss(10)  # [-1,1] 上 10 点求积
    s = 0.5 * (gp + 1.0)
    l2_sq = 0.0   # ∫(u-u_h)² dx 的累加
    h1_sq = 0.0   # ∫(u'-u_h')² dx 的累加
    for e in range(N):
        xg = x[e] + s * h
        uh = (1.0 - s) * u[e] + s * u[e + 1]      # 单元内线性插值
        duh = (u[e + 1] - u[e]) / h               # 单元内导数是常数
        l2_sq += 0.5 * h * np.sum(gw * (np.sin(np.pi * xg) - uh) ** 2)
        h1_sq += 0.5 * h * np.sum(gw * (np.pi * np.cos(np.pi * xg) - duh) ** 2)
    return np.sqrt(l2_sq), np.sqrt(h1_sq)


# ----------------------------------------------------------------------
# 例子 (a)：正文手算主例子 —— 3 个单元，f = 2（常数），精确解 u = x(1-x)
# ----------------------------------------------------------------------
def example_a():
    print("=" * 64)
    print("例子 (a) 手算主例子：-u''=2, u(0)=u(1)=0, 3 个单元 (h=1/3)")
    x, u, K, F = fem_1d(3, lambda t: 2.0 * np.ones_like(t))
    show("全局刚度矩阵 K", K)
    print("载荷向量 F =", np.round(F, 6))
    print("节点坐标 x =", np.round(x, 6))
    print("有限元节点值 u_h =", np.round(u, 6))
    print("精确解 x(1-x) 在节点 =", np.round(x * (1.0 - x), 6))
    print("内部两节点应为 2/9 =", 2.0 / 9.0)


# ----------------------------------------------------------------------
# 例子 (b)：收敛阶实验 —— f = π²sin(πx)，精确解 sin(πx)
# ----------------------------------------------------------------------
def example_b():
    print("=" * 64)
    print("例子 (b) 收敛阶：N = 4,8,16,32,64,128（h 逐次减半）")
    Ns = np.array([4, 8, 16, 32, 64, 128])
    l2 = np.array([errors(n)[0] for n in Ns])
    h1 = np.array([errors(n)[1] for n in Ns])
    for n, a, b in zip(Ns, l2, h1):
        print(f"  N={n:4d}  h={1.0/n:.5f}  L2误差={a:.3e}  H1半范数误差={b:.3e}")
    # 相邻两档误差之比取 log2，就是实测收敛阶
    print("L2 实测阶 =", np.round(np.log2(l2[:-1] / l2[1:]), 3))
    print("H1 实测阶 =", np.round(np.log2(h1[:-1] / h1[1:]), 3))

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    hs = 1.0 / Ns
    ax.loglog(hs, l2, "o-", label=r"$L^2$ error $\|u-u_h\|$")
    ax.loglog(hs, h1, "s-", label=r"$H^1$ seminorm error $|u-u_h|_{H^1}$")
    # 参考斜率线：过第一个数据点，斜率分别为 2 与 1
    ax.loglog(hs, l2[0] * (hs / hs[0]) ** 2, "--", color="gray",
              label=r"slope 2 ($h^2$)")
    ax.loglog(hs, h1[0] * (hs / hs[0]) ** 1, ":", color="gray",
              label=r"slope 1 ($h$)")
    ax.set_xlabel("element size $h$")
    ax.set_ylabel("error")
    ax.set_title("1D linear FEM convergence, $-u''=\\pi^2\\sin(\\pi x)$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "cem05-convergence.svg")
    plt.close(fig)


# ----------------------------------------------------------------------
# 例子 (c)：形函数图 —— 5 个节点的帽子函数
# ----------------------------------------------------------------------
def example_c():
    print("=" * 64)
    print("例子 (c) 形函数：5 个节点，检查任一点上所有形函数之和")
    nodes = np.linspace(0.0, 1.0, 5)
    h = nodes[1] - nodes[0]
    xx = np.linspace(0.0, 1.0, 801)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    total = np.zeros_like(xx)
    for i, xi in enumerate(nodes):
        # 帽子函数：在自己节点为 1，相邻节点为 0，之外为 0，中间线性
        phi = np.maximum(0.0, 1.0 - np.abs(xx - xi) / h)
        total += phi
        ax.plot(xx, phi, label=rf"$\phi_{i}(x)$")
    ax.plot(xx, total, "k--", lw=1.2, label=r"$\sum_i\phi_i(x)$")
    print("sum phi_i 的最小/最大值 =", total.min(), total.max(),
          "（恒等于 1：单位分解）")
    ax.set_xlabel("$x$")
    ax.set_ylabel(r"$\phi_i(x)$")
    ax.set_title("Hat (linear Lagrange) shape functions, 5 nodes")
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS / "cem05-shape-functions.svg")
    plt.close(fig)


# ----------------------------------------------------------------------
# 例子 (d)：刚度矩阵稀疏结构 —— N=20 个单元时 K 的非零元位置
# ----------------------------------------------------------------------
def example_d():
    print("=" * 64)
    print("例子 (d) 稀疏结构：N=20 个单元，21 个节点")
    _, _, K, _ = fem_1d(20, lambda t: np.ones_like(t))
    nnz = int(np.count_nonzero(K))
    print(f"K 尺寸 {K.shape[0]}x{K.shape[1]}，非零元 {nnz} 个，"
          f"占全部 {K.size} 个位置的 {nnz / K.size:.1%}")
    print("每行至多 3 个非零元（对角线与相邻两条次对角线），带宽 = 1")

    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    # spy 画出非零元位置：三对角结构一目了然
    ax.spy(K, markersize=4, color="tab:blue")
    ax.set_xlabel("column index $j$ (node)")
    ax.set_ylabel("row index $i$ (node)")
    ax.set_title("Sparsity pattern of 1D FEM stiffness matrix (N=20)")
    fig.tight_layout()
    fig.savefig(ASSETS / "cem05-sparsity.svg")
    plt.close(fig)


if __name__ == "__main__":
    example_a()
    example_b()
    example_c()
    example_d()
    print("=" * 64)
    print("图片已保存到", ASSETS)
