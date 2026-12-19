# -*- coding: utf-8 -*-
"""
SSDR 一章配套实操代码：从插值权重到 Gauss-Newton 步，逐步复现正文手算。

运行方式（在任意目录执行都可以）：
    python ssdr_examples.py

依赖：只用 numpy 和 matplotlib。
输出：终端打印每个例子的数值结果；图片保存到脚本上一级目录的 assets/ 文件夹，
      文件名为 ssdr-*.svg。图内文字用英文，避免不同电脑缺中文字体导致乱码。
"""

from pathlib import Path  # 用来定位脚本所在目录，保证图片存到固定位置

import matplotlib

matplotlib.use("Agg")  # 无显示器环境也能画图：先选好后端，再导入 pyplot
import matplotlib.pyplot as plt
import numpy as np

# 图片输出目录：脚本在 examples/ 里，图片放 ../assets/
ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)  # 目录不存在就创建，已存在也不报错


def example_a_interpolation():
    """例子 (a)：插值权重——离谁近，谁的权重就大。"""
    print("=" * 60)
    print("例子 (a) 插值权重")
    dx1, dx2 = 1.0, 3.0          # 隐藏点到左、右保留点的距离
    e1, e3 = 2.0, 6.0           # 左、右保留点的电场值
    a1 = dx2 / (dx1 + dx2)       # 左点权重：分子是对方一侧的距离 dx2
    a3 = dx1 / (dx1 + dx2)       # 右点权重：分子是对方一侧的距离 dx1
    e2 = a1 * e1 + a3 * e3       # 隐藏点的值 = 两个保留值的加权平均
    print(f"dx1={dx1}, dx2={dx2}, e1={e1}, e3={e3}")
    print(f"a1={a1:.4f}, a3={a3:.4f}, a1+a3={a1 + a3:.4f}")
    print(f"e2 = {a1:.2f}*{e1} + {a3:.2f}*{e3} = {e2:.4f}")
    # 另一种算法验证：从左点出发，按距离比例走向右点
    e2_check = e1 + dx1 / (dx1 + dx2) * (e3 - e1)
    print(f"比例走法验证: e2 = {e2_check:.4f}")

    # 画图左：两点连线与隐藏点；右：隐藏点位置变化时左右权重如何变化
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    x_left, x_right = 0.0, dx1 + dx2     # 左点在 x=0，右点在 x=4
    x_hid = dx1                          # 隐藏点在 x=1（离左点近）
    axes[0].plot([x_left, x_right], [e1, e3], "o-", label="retained points")
    axes[0].plot([x_hid], [e2], "s", ms=10, label="hidden point")
    axes[0].annotate(f"e2={e2:.1f}", (x_hid, e2), textcoords="offset points",
                     xytext=(8, -14))
    axes[0].set_xlabel("x position")
    axes[0].set_ylabel("electric field value")
    axes[0].set_title("(a) Linear interpolation")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    t = np.linspace(0, 1, 101)           # t = 隐藏点在两点之间的相对位置
    axes[1].plot(t, 1 - t, label="weight of left point a1")
    axes[1].plot(t, t, label="weight of right point a3")
    axes[1].plot([dx1 / (dx1 + dx2)], [a1], "o")  # 标出本例 t=0.25 处
    axes[1].set_xlabel("relative position t = dx1/(dx1+dx2)")
    axes[1].set_ylabel("weight")
    axes[1].set_title("Weights vs position")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(ASSETS / "ssdr-interpolation.svg", dpi=150)
    plt.close(fig)
    print("已保存图: assets/ssdr-interpolation.svg")


def example_b_small_projection():
    """例子 (b)：3x3 变 2x2，复现正文的 D^T K D 手算，并验证残差正交性。"""
    print("=" * 60)
    print("例子 (b) 3x3 -> 2x2 的 Galerkin 投影")
    # D 的每一行对应一条原始棱边：保留行是单位行，隐藏行是插值权重
    D = np.array([[1.0, 0.0],
                  [0.75, 0.25],
                  [0.0, 1.0]])
    K = np.array([[4.0, -1.0, 0.0],
                  [-1.0, 4.0, -1.0],
                  [0.0, -1.0, 4.0]])
    b = np.array([2.0, 1.0, 0.0])
    KD = K @ D                   # 第一步：K 的列按 D 的权重组合
    A = D.T @ KD                 # 第二步：左乘 D 的转置，得到 2x2 降维系统
    y = D.T @ b                  # 右端项同样投影
    u = np.linalg.solve(A, y)    # 解降维系统 A u = y
    e_ssdr = D @ u               # 用插值矩阵把保留解恢复成全场
    e_exact = np.linalg.solve(K, b)  # 原系统精确解，用来对比误差
    resid = b - K @ e_ssdr       # 残差：近似解代回原方程还差多少
    ortho = D.T @ resid          # Galerkin 条件：残差与保留子空间正交
    print("D =\n", D)
    print("K @ D =\n", KD)
    print("A = D^T K D =\n", A)
    print("y = D^T b =", y)
    print("u =", np.round(u, 4))
    print("e_ssdr  =", np.round(e_ssdr, 4))
    print("e_exact =", np.round(e_exact, 4))
    print("误差 e_ssdr - e_exact =", np.round(e_ssdr - e_exact, 4))
    print("残差 b - K e_ssdr =", np.round(resid, 4))
    print("D^T (b - K D u) =", np.round(ortho, 10), " <- 应为零向量")


def build_1d_system(n=41, c=2.0):
    """构造一维扩散型系统 K e = b，作为三维 MT 系统的玩具替身。

    K = 三对角(-1, 2, -1) + c*I：前半像刚度矩阵 S，后半像电导率质量项，
    结构上对应正文的 K = S + i*omega*mu0*M_sigma（这里取实数版方便看图）。
    右端 b 取光滑的正弦源，让精确解是一条光滑曲线。
    """
    main = (2.0 + c) * np.ones(n)        # 主对角
    off = -1.0 * np.ones(n - 1)          # 上下次对角
    K = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
    x = np.linspace(0, 1, n)             # 41 个等距节点
    b = np.sin(np.pi * x) + 0.5 * np.sin(3 * np.pi * x)  # 光滑源项
    return x, K, b


def build_interp_matrix(n, stride):
    """按“每 stride 个节点保留 1 个”构造插值矩阵 D（逐行规则见正文 2.2 节）。

    返回 D 和保留节点下标 kept。隐藏节点的值由左右最近保留节点线性插值；
    最后一个节点强制保留，避免尾部无右邻居。
    """
    kept = list(range(0, n, stride))     # 保留下标：0, stride, 2*stride, ...
    if kept[-1] != n - 1:
        kept.append(n - 1)               # 末尾节点必须保留
    kept = np.array(kept)
    col_of = {idx: j for j, idx in enumerate(kept)}  # 节点下标 -> D 的列号
    D = np.zeros((n, len(kept)))
    for i in range(n):                   # 逐行填 D：第 i 行说明 e_i 怎么由 u 拼出
        if i in col_of:
            D[i, col_of[i]] = 1.0        # 保留行：单位行，自己就是自己
        else:
            left = kept[kept < i][-1]    # 左边最近的保留节点
            right = kept[kept > i][0]    # 右边最近的保留节点
            w_right = (i - left) / (right - left)  # 离右点越近，右权重越大
            D[i, col_of[left]] = 1.0 - w_right
            D[i, col_of[right]] = w_right
    return D, kept


def solve_ssdr(K, b, D):
    """SSDR 三步：投影组装 A=D^T K D、解 A u=D^T b、恢复 e=D u。"""
    A = D.T @ K @ D
    u = np.linalg.solve(A, D.T @ b)
    return D @ u, u


def example_c_1d_reconstruction():
    """例子 (c)：一维系统隐藏一半自由度，比较精确解与 SSDR 重构。"""
    print("=" * 60)
    print("例子 (c) 一维扩散系统：隐藏一半自由度")
    x, K, b = build_1d_system()
    e_exact = np.linalg.solve(K, b)
    D, kept = build_interp_matrix(len(x), stride=2)  # 每 2 个保留 1 个
    e_ssdr, _ = solve_ssdr(K, b, D)
    err = e_ssdr - e_exact
    rel = np.linalg.norm(err) / np.linalg.norm(e_exact)
    print(f"原始自由度 N={len(x)}，保留 {len(kept)}，隐藏 {len(x) - len(kept)}")
    print(f"相对误差 ||e_ssdr-e_exact||/||e_exact|| = {rel:.4%}")
    print(f"最大逐点误差 = {np.max(np.abs(err)):.6f}")
    print(f"残差正交性 ||D^T(b-K D u)|| = "
          f"{np.linalg.norm(D.T @ (b - K @ e_ssdr)):.3e}（应接近机器零）")

    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    axes[0].plot(x, e_exact, "-", lw=2, label="exact solution")
    axes[0].plot(x[kept], e_ssdr[kept], "o", ms=4, label="retained nodes")
    axes[0].plot(x, e_ssdr, "--", lw=1.2, label="SSDR reconstruction D u")
    axes[0].set_ylabel("field value")
    axes[0].set_title("(c) Exact vs SSDR reconstruction (hide half the DOFs)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(x, err, ".-", ms=4)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xlabel("x position")
    axes[1].set_ylabel("error")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ASSETS / "ssdr-reconstruction.svg", dpi=150)
    plt.close(fig)
    print("已保存图: assets/ssdr-reconstruction.svg")


def example_d_tradeoff():
    """例子 (d)：隐藏比例 vs 误差的权衡——抽稀越狠，误差越大。"""
    print("=" * 60)
    print("例子 (d) 降维幅度与误差的权衡")
    x, K, b = build_1d_system()
    e_exact = np.linalg.solve(K, b)
    rows = []
    for stride in [1, 2, 3, 4, 5, 8, 10]:   # stride=1 表示不隐藏
        D, kept = build_interp_matrix(len(x), stride)
        e_ssdr, _ = solve_ssdr(K, b, D)
        hidden_frac = 1 - len(kept) / len(x)
        rel = np.linalg.norm(e_ssdr - e_exact) / np.linalg.norm(e_exact)
        rows.append((stride, len(kept), hidden_frac, rel))
        print(f"stride={stride:2d}  保留 {len(kept):2d}/{len(x)}  "
              f"隐藏比例 {hidden_frac:6.2%}  相对误差 {rel:.4%}")

    hidden = [r[2] * 100 for r in rows]
    rels = [r[3] * 100 for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(hidden, rels, "o-")
    for (stride, _, hf, rel) in rows:    # 每个点标注对应的 stride
        ax.annotate(f"s={stride}", (hf * 100, rel * 100),
                    textcoords="offset points", xytext=(5, 5), fontsize=9)
    ax.set_xlabel("hidden DOF fraction (%)")
    ax.set_ylabel("relative error (%)")
    ax.set_title("(d) Trade-off: more hiding, more error")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ASSETS / "ssdr-tradeoff.svg", dpi=150)
    plt.close(fig)
    print("已保存图: assets/ssdr-tradeoff.svg")


def example_e_gauss_newton():
    """例子 (e)：2 参数 Gauss-Newton 一步 + 目标函数等高线。"""
    print("=" * 60)
    print("例子 (e) 2 参数 Gauss-Newton 一步")
    J = np.array([[1.0, 0.0],
                  [0.0, 2.0],
                  [1.0, 1.0]])           # 灵敏度矩阵：3 个数据对 2 个参数的导数
    r = np.array([0.3, -0.4, 0.1])      # 当前残差 F(m_k) - d_obs
    lam = 0.1                            # 正则化权重
    dm_ref = np.array([0.2, -0.1])       # 当前模型与参考模型之差 m_k - m_ref
    g = J.T @ r + lam * dm_ref           # 梯度（W_d = W_m = I 的简化版）
    H = J.T @ J + lam * np.eye(2)        # Gauss-Newton 近似 Hessian
    step = np.linalg.solve(H, -g)        # 解 H step = -g 得到更新步长

    def phi(dm):
        """线性化后的目标函数：数据项 + 正则项，dm 是待求的模型增量。"""
        return 0.5 * np.sum((r + J @ dm) ** 2) + 0.5 * lam * np.sum((dm_ref + dm) ** 2)

    print("J =\n", J)
    print("g = J^T r + lam*(m_k-m_ref) =", np.round(g, 4))
    print("H = J^T J + lam*I =\n", H)
    print("step = -H^{-1} g =", np.round(step, 4))
    print(f"目标函数：步前 Phi(0)={phi(np.zeros(2)):.4f}，"
          f"步后 Phi(step)={phi(step):.4f}")

    # 等高线图：横纵轴是两个参数增量，星号是 GN 步落点（二次函数的最低点）
    grid = np.linspace(-0.7, 0.7, 200)
    X, Y = np.meshgrid(grid, grid)
    Z = np.array([[phi(np.array([a, b_])) for a in grid] for b_ in grid])
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    cs = ax.contour(X, Y, Z, levels=14)
    ax.clabel(cs, fontsize=8)
    ax.plot([0], [0], "o", ms=8, label="current model (dm=0)")
    ax.plot([step[0]], [step[1]], "*", ms=16, label="GN step")
    ax.annotate("", xy=step, xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_xlabel("dm1 (parameter 1 increment)")
    ax.set_ylabel("dm2 (parameter 2 increment)")
    ax.set_title("(e) Objective contours and one GN step")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ASSETS / "ssdr-gn-contour.svg", dpi=150)
    plt.close(fig)
    print("已保存图: assets/ssdr-gn-contour.svg")


def example_f_adjoint_identity():
    """例子 (f)：数值验证伴随恒等式 <Jp, q> = <p, J^T q>。"""
    print("=" * 60)
    print("例子 (f) 伴随恒等式 <Jp, q> = <p, J^T q>")
    rng = np.random.default_rng(0)       # 固定随机种子，结果可复现
    J = rng.normal(size=(4, 3))          # 4 个数据、3 个参数的随机灵敏度矩阵
    p = rng.normal(size=3)               # 参数空间方向（长度 = 参数个数）
    q = rng.normal(size=4)               # 数据空间向量（长度 = 数据个数）
    left = float((J @ p) @ q)            # 左边：先 Jp 到数据空间，再与 q 内积
    right = float(p @ (J.T @ q))         # 右边：先 J^T q 回参数空间，再与 p 内积
    print("J 形状:", J.shape, " p 形状:", p.shape, " q 形状:", q.shape)
    print(f"<Jp, q>   = {left:.10f}")
    print(f"<p, J^T q> = {right:.10f}")
    print(f"两者之差 = {abs(left - right):.3e}（机器精度量级，恒等式成立）")


def example_g_complex_block():
    """例子 (g)：复系统 A u = y 与实分块系统等价的数值验证。"""
    print("=" * 60)
    print("例子 (g) 复系统变实分块系统")
    rng = np.random.default_rng(1)
    Ar = rng.normal(size=(3, 3)); Ar = Ar + Ar.T   # 对称化，模仿刚度部分
    Ai = rng.normal(size=(3, 3)); Ai = Ai + Ai.T   # 对称化，模仿损耗部分
    A = Ar + 1j * Ai + 5 * np.eye(3)               # 加对角保证可逆
    Ar = A.real; Ai = A.imag
    y = rng.normal(size=3) + 1j * rng.normal(size=3)
    u_complex = np.linalg.solve(A, y)              # 直接解复系统
    # 拼实分块系统 [[Ar, -Ai], [-Ai, -Ar]] [ur; ui] = [yr; -yi]
    M = np.block([[Ar, -Ai], [-Ai, -Ar]])
    rhs = np.concatenate([y.real, -y.imag])
    sol = np.linalg.solve(M, rhs)
    u_block = sol[:3] + 1j * sol[3:]               # 前半实部、后半虚部拼回复数
    print("复系统解   u =", np.round(u_complex, 6))
    print("实分块解   u =", np.round(u_block, 6))
    print(f"两者之差的模 = {np.linalg.norm(u_complex - u_block):.3e}")


def main():
    """依次运行全部例子。"""
    example_a_interpolation()
    example_b_small_projection()
    example_c_1d_reconstruction()
    example_d_tradeoff()
    example_e_gauss_newton()
    example_f_adjoint_identity()
    example_g_complex_block()
    print("=" * 60)
    print("全部例子运行完毕，图片在:", ASSETS)


if __name__ == "__main__":
    main()
