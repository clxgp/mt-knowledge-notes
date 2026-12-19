# -*- coding: utf-8 -*-
"""
共轭梯度法（Conjugate Gradient, CG）配套实操代码
==================================================

运行方式（在仓库根目录）：
    python3 examples/conjugate_gradient_examples.py

只依赖 numpy 与 matplotlib。脚本会依次运行 6 个演示，并把 4 张图保存到
assets/ 目录（若 assets/ 不存在，则保存到脚本所在目录）：

  演示 1：2x2 手算例子逐步打印 alpha、beta、x、r，并数值验证
          “残差两两正交、方向两两 A-共轭”；
  演示 2：病态二维问题上最速下降的锯齿路径 vs CG 的两步到达（图 1）；
  演示 3：一维 Poisson 方程 n=200，最速下降 vs CG 的残差历史（图 2）；
  演示 4：特征值成簇 vs 特征值分散时 CG 的收敛速度（图 3）；
  演示 5：Jacobi 预条件共轭梯度（PCG）对尺度病态系统的加速（图 4）；
  演示 6：非线性共轭梯度（Polak-Ribiere+）求 Rosenbrock 函数极小值，
          以及“矩阵自由”写法：只提供 A 乘向量的函数，不组装矩阵 A。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无显示器环境下也能画图
import matplotlib.pyplot as plt
import numpy as np

# 中文字体设置：先把系统里的 CJK 字体文件注册进 matplotlib，
# 找不到时自动回退到默认字体（中文标签可能显示为方框，不影响数值结果）
import matplotlib.font_manager as _fm

for _p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
           "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]:
    if Path(_p).exists():
        _fm.fontManager.addfont(_p)
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 图保存位置：仓库里运行时进 assets/，单独下载运行时进脚本同目录
_HERE = Path(__file__).resolve().parent
FIGDIR = _HERE.parent / "assets" if (_HERE.parent / "assets").is_dir() else _HERE


# ----------------------------------------------------------------------
# 核心求解器
# ----------------------------------------------------------------------
def cg(matvec, b, x0=None, tol=1e-10, maxiter=None, precond=None):
    """（预条件）共轭梯度法，解 A x = b，要求 A 对称正定。

    参数
    ----
    matvec : 函数，输入向量 v，返回 A @ v。
             只要求“能算 A 乘向量”，不必真的组装出矩阵 A（矩阵自由）。
    b      : 右端向量，形状 (n,)。
    x0     : 初值，默认零向量。
    tol    : 相对残差 ||r_k|| / ||b|| 的停机容差。
    precond: 可选函数，输入 r，返回 M^{-1} r（M 为预条件矩阵，须对称正定）。
             不给时就是普通 CG；给了就是 PCG。
    返回
    ----
    x        : 近似解
    rel_hist : 每一步的相对残差 ||r_k||/||b|| 列表（含第 0 步）
    info     : dict，记录每步的 alpha、beta、x、r、p（供教学打印）
    """
    b = np.asarray(b, dtype=float)
    n = b.size
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    if maxiter is None:
        maxiter = 10 * n
    r = b - matvec(x)                       # 残差 r = b - A x = 负梯度
    z = r.copy() if precond is None else precond(r)   # PCG 中 z = M^{-1} r
    p = z.copy()                            # 第一个搜索方向
    rz = float(r @ z)                       # 普通 CG 时就是 ||r||^2
    bnorm = np.linalg.norm(b) or 1.0
    rel_hist = [np.linalg.norm(r) / bnorm]
    info = {"alpha": [], "beta": [], "x": [x.copy()], "r": [r.copy()],
            "p": [p.copy()]}
    for _ in range(maxiter):
        Ap = matvec(p)                      # 每步唯一一次矩阵-向量乘积
        alpha = rz / float(p @ Ap)          # 沿 p 的精确一维极小步长
        x = x + alpha * p                   # 更新解
        r = r - alpha * Ap                  # 更新残差（不必重算 b - A x）
        rel_hist.append(np.linalg.norm(r) / bnorm)
        info["alpha"].append(alpha)
        info["x"].append(x.copy())
        info["r"].append(r.copy())
        if rel_hist[-1] < tol:
            break
        z = r.copy() if precond is None else precond(r)
        rz_new = float(r @ z)
        beta = rz_new / rz                  # 使新方向与旧方向 A-共轭
        p = z + beta * p                    # 新搜索方向 = 新残差 + 旧方向修正
        info["beta"].append(beta)
        info["p"].append(p.copy())
        rz = rz_new
    return x, rel_hist, info


def steepest_descent(matvec, b, x0=None, tol=1e-10, maxiter=10000):
    """最速下降法：每步都沿当前残差（负梯度）方向走最优步长。

    与 CG 的唯一区别：方向 p_k = r_k，不加 beta * p_{k-1} 修正项。
    """
    b = np.asarray(b, dtype=float)
    n = b.size
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    r = b - matvec(x)
    bnorm = np.linalg.norm(b) or 1.0
    rel_hist = [np.linalg.norm(r) / bnorm]
    path = [x.copy()]
    for _ in range(maxiter):
        Ar = matvec(r)
        alpha = float(r @ r) / float(r @ Ar)   # 与 CG 相同的步长公式
        x = x + alpha * r
        r = r - alpha * Ar
        rel_hist.append(np.linalg.norm(r) / bnorm)
        path.append(x.copy())
        if rel_hist[-1] < tol:
            break
    return x, rel_hist, path


def poisson_1d(n):
    """一维 Poisson 方程的系数矩阵：对角 2，次对角 -1（对称正定）。"""
    A = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    return A


# ----------------------------------------------------------------------
# 演示 1：2x2 手算例子（与正文手算完全一致）
# ----------------------------------------------------------------------
def demo1_toy():
    print("=" * 64)
    print("演示 1：2x2 手算例子  A=[[4,1],[1,3]], b=[1,2], x0=[0,0]")
    A = np.array([[4.0, 1.0], [1.0, 3.0]])
    b = np.array([1.0, 2.0])
    print("特征值:", np.linalg.eigvalsh(A), " 条件数:", np.linalg.cond(A))
    print("精确解 x* =", np.linalg.solve(A, b), "（即 [1/11, 7/11]）")
    x, rel, info = cg(lambda v: A @ v, b, tol=1e-14)
    for k in range(len(info["alpha"])):
        print(f"第 {k} 步: alpha={info['alpha'][k]:.6f}  "
              f"x_{k+1}={np.round(info['x'][k+1], 6)}  "
              f"r_{k+1}={np.round(info['r'][k+1], 6)}")
        if k < len(info["beta"]):
            print(f"         beta={info['beta'][k]:.6f}  "
                  f"p_{k+1}={np.round(info['p'][k+1], 6)}")
    r0, r1 = info["r"][0], info["r"][1]
    p0, p1 = info["p"][0], info["p"][1]
    print(f"验证残差正交:      r0·r1   = {r0 @ r1:.3e}（应为 0）")
    print(f"验证方向 A-共轭:   p0^T A p1 = {p0 @ A @ p1:.3e}（应为 0）")
    print(f"最终相对残差 = {rel[-1]:.3e}，共 {len(info['alpha'])} 步（n=2）")
    return A, b, info


# ----------------------------------------------------------------------
# 演示 2：等高线图——手算例子的 CG 路径 + 病态问题上最速下降的锯齿
# ----------------------------------------------------------------------
def demo2_contours(A_toy, b_toy, info_toy):
    print("=" * 64)
    print("演示 2：等高线与迭代路径（图 1）")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    # 左图：手算例子，CG 两步到达极小点
    ax = axes[0]
    xs = np.linspace(-0.6, 0.8, 200)
    ys = np.linspace(-0.4, 1.2, 200)
    X, Y = np.meshgrid(xs, ys)
    # Phi(x,y) = 1/2 (4x^2 + 2xy + 3y^2) - x - 2y
    Phi = 0.5 * (4 * X**2 + 2 * X * Y + 3 * Y**2) - X - 2 * Y
    ax.contour(X, Y, Phi, levels=14, cmap="viridis", linewidths=0.8)
    path = np.array(info_toy["x"])
    ax.plot(path[:, 0], path[:, 1], "o-", color="crimson", lw=2,
            label="CG 路径（2 步）")
    ax.plot(1 / 11, 7 / 11, "*", ms=16, color="crimson", label="极小点 x*")
    for i, pt in enumerate(path):
        ax.annotate(f"x{i}", pt, textcoords="offset points",
                    xytext=(6, 6), fontsize=10)
    ax.set_xlabel("x1"); ax.set_ylabel("x2")
    ax.set_title("手算例子 A=[[4,1],[1,3]]")
    ax.legend(fontsize=9); ax.set_aspect("equal")

    # 右图：病态问题 A=diag(1,10)，等高线被拉成长椭圆
    ax = axes[1]
    A = np.diag([1.0, 10.0])
    b = np.array([1.0, 10.0])          # 极小点在 (1,1)
    xs = np.linspace(-0.4, 1.6, 200)
    ys = np.linspace(-0.2, 1.5, 200)
    X, Y = np.meshgrid(xs, ys)
    Phi = 0.5 * (X**2 + 10 * Y**2) - X - 10 * Y
    ax.contour(X, Y, Phi, levels=16, cmap="viridis", linewidths=0.8)
    _, _, sd_path = steepest_descent(lambda v: A @ v, b, tol=1e-3,
                                     maxiter=14)
    sd_path = np.array(sd_path)
    _, _, cg_info = cg(lambda v: A @ v, b, tol=1e-14)
    cg_path = np.array(cg_info["x"])
    ax.plot(sd_path[:, 0], sd_path[:, 1], "o-", color="darkorange",
            lw=1.6, ms=4, label="最速下降（锯齿）")
    ax.plot(cg_path[:, 0], cg_path[:, 1], "s-", color="crimson", lw=2,
            label="CG（2 步）")
    ax.plot(1, 1, "*", ms=16, color="crimson")
    ax.set_xlabel("x1"); ax.set_ylabel("x2")
    ax.set_title("病态例子 A=diag(1,10)，条件数=10")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = FIGDIR / "cg-contours-paths.svg"
    fig.savefig(out)
    plt.close(fig)
    print("已保存:", out.name)


# ----------------------------------------------------------------------
# 演示 3：一维 Poisson 方程，最速下降 vs CG
# ----------------------------------------------------------------------
def demo3_poisson():
    print("=" * 64)
    print("演示 3：一维 Poisson 方程 n=100，最速下降 vs CG（图 2）")
    n = 100
    A = poisson_1d(n)
    rng = np.random.default_rng(0)
    b = rng.standard_normal(n)
    print(f"条件数 kappa(A) = {np.linalg.cond(A):.3e}")
    _, rel_sd, _ = steepest_descent(lambda v: A @ v, b, tol=1e-8,
                                    maxiter=3000)
    x_cg, rel_cg, info_cg = cg(lambda v: A @ v, b, tol=1e-8)
    print(f"最速下降: 3000 步后相对残差仍有 {rel_sd[-1]:.3f}（未达标）")
    print(f"CG      : {len(rel_cg)-1} 步（=n，有限终止）相对残差 "
          f"{rel_cg[-1]:.3e}")
    # CG 真正单调减小的量是 A-范数误差 ||x*-x_k||_A，而不是残差范数
    x_star = np.linalg.solve(A, b)
    err_a = [np.sqrt((x_star - xk) @ A @ (x_star - xk))
             for xk in info_cg["x"]]
    err_a = np.array(err_a) / err_a[0]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.semilogy(rel_sd, color="darkorange", lw=1.6,
                label="最速下降：相对残差")
    ax.semilogy(rel_cg, color="crimson", lw=2, label="CG：相对残差")
    ax.semilogy(err_a, color="crimson", lw=1.6, ls="--",
                label="CG：相对 A-范数误差（单调下降）")
    ax.set_xlabel("迭代步数 k")
    ax.set_ylabel(r"相对残差 $\|r_k\|/\|b\|$")
    ax.set_title("一维 Poisson 方程 n=100：残差与误差历史")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = FIGDIR / "cg-residual-poisson.svg"
    fig.savefig(out)
    plt.close(fig)
    print("已保存:", out.name)


# ----------------------------------------------------------------------
# 演示 4：特征值成簇 vs 分散——CG 真正怕的不是条件数大，而是谱分散
# ----------------------------------------------------------------------
def demo4_spectrum():
    print("=" * 64)
    print("演示 4：特征值成簇 vs 分散（图 3）")
    n = 90
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))   # 随机正交矩阵
    b = rng.standard_normal(n)
    # 成簇谱：特征值挤在 1、10、100 三个簇附近（条件数约 100）
    lam_cluster = np.concatenate([
        1.0 + 0.05 * rng.standard_normal(30),
        10.0 + 0.5 * rng.standard_normal(30),
        100.0 + 5.0 * rng.standard_normal(30)])
    # 分散谱：特征值在 [1,100] 上对数均匀铺开（条件数同样约 100）
    lam_spread = np.logspace(0, 2, n)
    results = {}
    for name, lam in [("成簇谱", lam_cluster), ("分散谱", lam_spread)]:
        A = (Q * lam) @ Q.T            # A = Q diag(lam) Q^T，对称正定
        A = 0.5 * (A + A.T)            # 消除浮点不对称
        _, rel, _ = cg(lambda v, A=A: A @ v, b, tol=1e-10)
        results[name] = rel
        print(f"{name}: 条件数={lam.max()/lam.min():.1f}，"
              f"CG {len(rel)-1} 步达到相对残差 1e-10")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.semilogy(results["成簇谱"], color="crimson", lw=2,
                label="特征值成簇（1, 10, 100 三簇）")
    ax.semilogy(results["分散谱"], color="darkorange", lw=1.8,
                label="特征值分散（[1,100] 对数均匀）")
    ax.set_xlabel("迭代步数 k")
    ax.set_ylabel(r"相对残差 $\|r_k\|/\|b\|$")
    ax.set_title("条件数相近时，谱越成簇 CG 越快")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = FIGDIR / "cg-spectrum-clustering.svg"
    fig.savefig(out)
    plt.close(fig)
    print("已保存:", out.name)


# ----------------------------------------------------------------------
# 演示 5：Jacobi 预条件——先把变量尺度拉齐，再跑 CG
# ----------------------------------------------------------------------
def demo5_pcg():
    print("=" * 64)
    print("演示 5：Jacobi 预条件共轭梯度 PCG（图 4）")
    n = 120
    # T = Poisson 矩阵 + I：多出的 I 类似反演里的正则化项，本身并不病态
    T = poisson_1d(n) + np.eye(n)
    s = np.logspace(-2, 2, n)          # 各变量尺度差 10^4 倍
    A = (s[:, None] * T) * s[None, :]  # A = S T S，病态纯粹来自尺度
    rng = np.random.default_rng(2)
    b = rng.standard_normal(n)
    print(f"条件数 kappa(A) = {np.linalg.cond(A):.3e}（病态来自变量尺度）")
    _, rel_cg, _ = cg(lambda v: A @ v, b, tol=1e-10, maxiter=3000)
    # Jacobi 预条件：M = diag(A)，M^{-1} r 就是逐分量相除，
    # 它恰好把尺度 S 抵消掉，等价于在 T 上跑 CG
    d = np.diag(A).copy()
    _, rel_pcg, _ = cg(lambda v: A @ v, b, tol=1e-10, maxiter=3000,
                       precond=lambda r: r / d)
    print(f"普通 CG      : 3000 步后相对残差仍有 {rel_cg[-1]:.3f}（未达标）")
    print(f"Jacobi-PCG   : {len(rel_pcg)-1} 步达到相对残差 1e-10")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.semilogy(rel_cg, color="darkorange", lw=1.8, label="普通 CG")
    ax.semilogy(rel_pcg, color="crimson", lw=2, label="Jacobi 预条件 PCG")
    ax.set_xlabel("迭代步数 k")
    ax.set_ylabel(r"相对残差 $\|r_k\|/\|b\|$")
    ax.set_title("尺度病态系统：预条件前后的残差历史")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = FIGDIR / "cg-preconditioning.svg"
    fig.savefig(out)
    plt.close(fig)
    print("已保存:", out.name)


# ----------------------------------------------------------------------
# 演示 6：非线性 CG（Polak-Ribiere+）+ 矩阵自由写法
# ----------------------------------------------------------------------
def demo6_nonlinear_and_matrix_free():
    print("=" * 64)
    print("演示 6a：矩阵自由 CG——只给乘法规则，不组装矩阵")
    n = 50
    rng = np.random.default_rng(3)
    b = rng.standard_normal(n)

    def poisson_matvec(v):
        # (A v)_i = 2 v_i - v_{i-1} - v_{i+1}，边界外取 0
        w = 2.0 * v
        w[1:] -= v[:-1]
        w[:-1] -= v[1:]
        return w

    x_mf, rel_mf, _ = cg(poisson_matvec, b, tol=1e-12)
    x_ref = np.linalg.solve(poisson_1d(n), b)
    print(f"矩阵自由 CG {len(rel_mf)-1} 步，与直接求解的差 "
          f"||x_cg - x_direct|| = {np.linalg.norm(x_mf - x_ref):.3e}")

    print("演示 6b：非线性 CG 求 Rosenbrock 函数极小值（极小点 (1,1)）")

    def f_and_g(x):
        # f(x,y) = (1-x)^2 + 100 (y-x^2)^2，香蕉形山谷，梯度法很难走
        f = (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2
        g = np.array([-2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0]**2),
                      200 * (x[1] - x[0]**2)])
        return f, g

    # 线性 CG 中等价的两种 beta 公式，到了非线性情形不再等价：
    #   Fletcher-Reeves (FR): beta = ||g_new||^2 / ||g||^2
    #   Polak-Ribiere+ (PR+): beta = max(0, g_new·(g_new-g) / ||g||^2)
    # PR+ 的 max(0,·) 让它在方向变差时自动重启为负梯度方向。
    for name in ["FR", "PR+"]:
        x = np.array([-1.2, 1.0])
        f, g = f_and_g(x)
        p = -g.copy()
        for k in range(3000):
            if np.linalg.norm(g) < 1e-6:
                break
            # Armijo 回溯线搜索：步长从 1 开始，不满足充分下降就减半
            alpha = 1.0
            while f_and_g(x + alpha * p)[0] > f + 1e-4 * alpha * (g @ p):
                alpha *= 0.5
            x_new = x + alpha * p
            f_new, g_new = f_and_g(x_new)
            if name == "FR":
                beta = float(g_new @ g_new) / float(g @ g)
            else:
                beta = max(0.0, float(g_new @ (g_new - g)) / float(g @ g))
            p = -g_new + beta * p
            if g_new @ p > 0:          # 方向不再下降时重启
                p = -g_new.copy()
            x, f, g = x_new, f_new, g_new
        print(f"非线性 CG({name}) {k} 步到达 x={np.round(x, 6)}，"
              f"f={f:.3e}，||g||={np.linalg.norm(g):.3e}")


if __name__ == "__main__":
    A_toy, b_toy, info_toy = demo1_toy()
    demo2_contours(A_toy, b_toy, info_toy)
    demo3_poisson()
    demo4_spectrum()
    demo5_pcg()
    demo6_nonlinear_and_matrix_free()
    print("=" * 64)
    print("全部演示完成。")
