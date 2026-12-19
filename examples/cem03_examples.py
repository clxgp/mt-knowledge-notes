# -*- coding: utf-8 -*-
"""
第 3 章配套实操：分离变量与特殊函数。

运行方式（在任意目录执行都可以）：
    python cem03_examples.py

依赖：只用 numpy 和 matplotlib（不用 scipy，Bessel 函数用级数自己算，
这样能看清它就是一个普通函数的级数定义）。图片保存到 ../assets/，
文件名为 cem03-*.svg。图内文字用英文，避免缺中文字体时乱码。

贯穿例子：长度 L=1、两端固定的弦（或杆），初始形状是峰值为 1 的三角形。
数学下标 n 从 1 开始；Python 里 range(1, N+1) 与之对应，不需要错位换算。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无显示器也能画图
import matplotlib.pyplot as plt
import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

L = 1.0      # 弦长（m），取 1 让数字干净
A_WAVE = 1.0  # 波速 a（m/s）
KAPPA = 0.1  # 热扩散系数 kappa（m^2/s）


def triangle(x):
    """初始形状：峰值 1 在 x=0.5 的三角形，分段线性。"""
    return 1.0 - np.abs(2.0 * x - 1.0)


def fourier_coeff(n):
    """三角形初始形状的正弦级数系数 b_n = 8 sin(n*pi/2) / (n*pi)^2。

    偶数 n 时 sin(n*pi/2)=0，所以只有奇数阶模态被激发——
    这是初始形状关于中点对称的直接后果，正文第 1 节手算了这个积分。
    """
    return 8.0 * np.sin(n * np.pi / 2.0) / (n * np.pi) ** 2


def string_solution(x, t, n_terms):
    """波动方程解：每个模态以 cos(n*pi*a*t/L) 振荡，振幅不衰减。"""
    u = np.zeros_like(x)
    for n in range(1, n_terms + 1):  # n 是模态编号，哑指标，逐项加掉
        u += (fourier_coeff(n) * np.sin(n * np.pi * x / L)
              * np.cos(n * np.pi * A_WAVE * t / L))
    return u


def heat_solution(x, t, n_terms=60):
    """热传导方程解：同一个初始形状，但每个模态按 exp(-kappa*(n*pi/L)^2*t) 衰减。

    注意衰减率正比于 n^2：高阶模态（细结构）消失得比低阶快得多，
    这就是热传导"抹平"尖角的数学原因。
    """
    u = np.zeros_like(x)
    for n in range(1, n_terms + 1):
        u += (fourier_coeff(n) * np.sin(n * np.pi * x / L)
              * np.exp(-KAPPA * (n * np.pi / L) ** 2 * t))
    return u


# ----------------------------------------------------------------------
# Bessel 函数：用级数定义自己算，不依赖 scipy
#   J_nu(x) = sum_{m=0}^inf (-1)^m (x/2)^(2m+nu) / (m! Gamma(m+nu+1))
# 这里只用整数阶 nu=0,1，此时 Gamma(m+nu+1) = (m+nu)!，用阶乘即可。
# ----------------------------------------------------------------------
def _bessel_series(nu, x, sign, n_terms=80):
    """J 与 I 共用的级数骨架：sign=-1 得 J_nu，sign=+1 得 I_nu。

    不直接算阶乘（会溢出），而是逐项递推：第 m 项与第 m-1 项之比是
        sign * (x/2)^2 / (m * (m + nu))，
    这正是级数定义里相邻两项约掉公共因子后剩下的部分。
    """
    x = np.asarray(x, dtype=float)
    term = (x / 2.0) ** nu / float(np.prod(np.arange(1, nu + 1)) if nu else 1.0)
    total = term.copy()
    for m in range(1, n_terms):
        term = term * (sign * (x / 2.0) ** 2 / (m * (m + nu)))
        total = total + term
    return total


def bessel_j(nu, x):
    """第一类 Bessel 函数 J_nu(x)（整数阶）：级数带交替符号，所以振荡。"""
    return _bessel_series(nu, x, sign=-1.0)


def bessel_i(nu, x):
    """修正 Bessel 函数 I_nu(x)：级数无交替符号，单调增长、不振荡。

    这是它出现在扩散型（MT）问题里而不是波动问题里的根本原因。
    """
    return _bessel_series(nu, x, sign=+1.0)


def bessel_k(nu, x):
    """第二类修正 Bessel 函数 K_nu(x)，用积分表示数值计算：
    K_nu(x) = int_0^inf exp(-x*cosh(t)) * cosh(nu*t) dt（x>0）。
    被积函数衰减极快，梯形法在 t in [0, 8] 上取 4001 点足够精确。
    """
    t = np.linspace(0.0, 8.0, 4001)
    vals = []
    for xv in np.atleast_1d(x):
        integrand = np.exp(-xv * np.cosh(t)) * np.cosh(nu * t)
        vals.append(np.trapz(integrand, t))
    return np.array(vals)


def legendre_p(n_max, x):
    """Legendre 多项式 P_0..P_n_max，用三项递推：
    (n+1) P_{n+1}(x) = (2n+1) x P_n(x) - n P_{n-1}(x)，P_0=1，P_1=x。
    返回形状 (n_max+1, len(x)) 的数组，第 n 行是 P_n。
    """
    x = np.asarray(x, dtype=float)
    P = np.zeros((n_max + 1, x.size))
    P[0] = 1.0
    if n_max >= 1:
        P[1] = x
    for n in range(1, n_max):
        P[n + 1] = ((2 * n + 1) * x * P[n] - n * P[n - 1]) / (n + 1)
    return P


def find_first_zeros(func, x_max=12.0, n_scan=4001):
    """在 [0, x_max] 上扫描找变号区间，再二分求根。返回零点列表。"""
    xs = np.linspace(0.01, x_max, n_scan)
    ys = func(xs)
    zeros = []
    for i in range(n_scan - 1):
        if ys[i] == 0.0 or ys[i] * ys[i + 1] < 0:
            lo, hi = xs[i], xs[i + 1]  # 根被夹在 [lo, hi] 里
            for _ in range(60):  # 二分 60 次，区间缩小到机器精度量级
                mid = 0.5 * (lo + hi)
                if func(np.array([lo]))[0] * func(np.array([mid]))[0] <= 0:
                    hi = mid
                else:
                    lo = mid
            zeros.append(0.5 * (lo + hi))
    return zeros


def main():
    x = np.linspace(0.0, L, 801)

    print("=== 1. 三角形初始形状的傅里叶系数 b_n ===")
    for n in range(1, 8):
        print(f"  b_{n} = {fourier_coeff(n):+.6f}")
    # 在中点 x=0.5 处级数应收敛到峰值 1：逐项部分和
    s = 0.0
    for n in range(1, 10, 2):
        s += fourier_coeff(n) * np.sin(n * np.pi * 0.5)
        print(f"  中点部分和（取到 n={n}）= {s:.6f}，真值 1")

    print("=== 2. 正交性数值验证：int_0^1 sin(m pi x) sin(n pi x) dx ===")
    for m, n in [(1, 1), (1, 2), (2, 3), (3, 3)]:
        val = np.trapz(np.sin(m * np.pi * x) * np.sin(n * np.pi * x), x)
        print(f"  m={m}, n={n}: 积分 = {val:+.6f}（理论：m=n 时 0.5，否则 0）")

    print("=== 3. 热杆模态衰减因子 exp(-kappa (n pi)^2 t)，kappa=0.1 ===")
    for t in [0.0, 0.05, 0.2, 0.5]:
        factors = [np.exp(-KAPPA * (n * np.pi) ** 2 * t) for n in (1, 3, 5)]
        print(f"  t={t:4.2f}: n=1 -> {factors[0]:.4f}, "
              f"n=3 -> {factors[1]:.4f}, n=5 -> {factors[2]:.6f}")

    print("=== 4. Bessel 函数零点与修正 Bessel 数值 ===")
    print("  J_0 的前三个零点:", [f"{z:.4f}" for z in find_first_zeros(lambda v: bessel_j(0, v))[:3]])
    print("  J_1 的前三个零点:", [f"{z:.4f}" for z in find_first_zeros(lambda v: bessel_j(1, v))[:3]])
    for xv in [0.5, 1.0, 2.0]:
        print(f"  x={xv}: I_0={bessel_i(0, np.array([xv]))[0]:.4f}, "
              f"K_0={bessel_k(0, np.array([xv]))[0]:.4f}, "
              f"J_0={bessel_j(0, np.array([xv]))[0]:.4f}")

    print("=== 5. Legendre 正交性与展开 ===")
    mu = np.linspace(-1.0, 1.0, 4001)
    P = legendre_p(4, mu)
    for m, n in [(0, 0), (1, 2), (2, 2), (3, 3)]:
        val = np.trapz(P[m] * P[n], mu)
        print(f"  int P_{m} P_{n} dmu = {val:+.6f}（理论：m=n 时 2/(2n+1)={2/(2*n+1):.4f}，否则 0）")
    # 把 e^x 展开成 Legendre 级数：系数 c_n = (2n+1)/2 * int e^x P_n dx
    coeffs = [(2 * n + 1) / 2.0 * np.trapz(np.exp(mu) * P[n], mu) for n in range(5)]
    print("  e^x 的 Legendre 系数 c_0..c_4:", [f"{c:.6f}" for c in coeffs])
    approx = sum(coeffs[n] * P[n] for n in range(5))
    print(f"  取 5 项的最大误差 = {np.max(np.abs(approx - np.exp(mu))):.2e}")

    # ---------------- 图 1：弦振动级数逼近 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(x, triangle(x), "k-", lw=2, label="initial triangle")
    for n_terms in [1, 3, 9]:
        axes[0].plot(x, string_solution(x, 0.0, n_terms), "--",
                     label=f"{n_terms} term(s)")
    axes[0].set_xlabel("x"); axes[0].set_ylabel("u(x, 0)")
    axes[0].set_title("Fourier series of the triangle")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    for t in [0.0, 0.25, 0.5, 0.75]:
        axes[1].plot(x, string_solution(x, t, 41), label=f"t={t}")
    axes[1].set_xlabel("x"); axes[1].set_ylabel("u(x, t)")
    axes[1].set_title("String vibration (a=1, L=1)")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(ASSETS / "cem03-string-series.svg"); plt.close(fig)

    # ---------------- 图 2：热杆衰减 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for t in [0.0, 0.05, 0.2, 0.5, 1.0]:
        axes[0].plot(x, heat_solution(x, t), label=f"t={t}")
    axes[0].set_xlabel("x"); axes[0].set_ylabel("u(x, t)")
    axes[0].set_title("Heat rod: triangle initial data, kappa=0.1")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    tt = np.linspace(0.0, 0.6, 301)
    for n in [1, 3, 5, 9]:
        axes[1].plot(tt, np.exp(-KAPPA * (n * np.pi) ** 2 * tt), label=f"mode n={n}")
    axes[1].set_xlabel("t"); axes[1].set_ylabel("decay factor")
    axes[1].set_title("Modal decay exp(-kappa (n pi)^2 t)")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(ASSETS / "cem03-heat-decay.svg"); plt.close(fig)

    # ---------------- 图 3：Bessel 与 Legendre ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    xb = np.linspace(0.0, 12.0, 1201)
    axes[0].plot(xb, bessel_j(0, xb), label="$J_0(x)$")
    axes[0].plot(xb, bessel_j(1, xb), label="$J_1(x)$")
    axes[0].axhline(0.0, color="k", lw=0.8)
    axes[0].set_xlabel("x"); axes[0].set_ylabel("J(x)")
    axes[0].set_title("Bessel functions of the first kind")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    for n in range(5):
        axes[1].plot(mu, P[n], label=f"$P_{n}$")
    axes[1].axhline(0.0, color="k", lw=0.8)
    axes[1].set_xlabel(r"$\mu=\cos\theta$"); axes[1].set_ylabel(r"$P_n(\mu)$")
    axes[1].set_title("Legendre polynomials")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(ASSETS / "cem03-bessel-legendre.svg"); plt.close(fig)

    print("图已保存：cem03-string-series.svg, cem03-heat-decay.svg, "
          "cem03-bessel-legendre.svg")


if __name__ == "__main__":
    main()
