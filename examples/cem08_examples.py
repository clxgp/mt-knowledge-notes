# -*- coding: utf-8 -*-
"""
第 8 章配套实操代码：大地电磁（MT）趋肤深度与一维层状大地递推阻抗。

运行方式（在任意目录执行都可以）：
    python cem08_examples.py

依赖：只用 numpy 和 matplotlib。
输出：终端打印趋肤深度表与两层模型手算核对数值；图片保存到脚本上一级
      目录的 assets/ 文件夹，文件名为 cem08-*.svg。图内文字用英文，
      避免不同电脑缺中文字体导致乱码。

约定（与正文一致，必须先说清）：
    时间因子取 e^{i*omega*t}；z 轴向下为正（地质习惯）；
    阻抗 Z = Ex / Hy，单位欧姆；视电阻率 rho_a = |Z|^2 / (omega*mu0)，
    相位 phi = arg(Z)，均匀半空间时 phi = 45 度。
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

MU0 = 4.0 * np.pi * 1e-7  # 真空磁导率，单位 H/m；地下岩石磁导率近似取此值


def skin_depth(rho, period):
    """趋肤深度 delta = sqrt(2/(omega*mu0*sigma))，单位米。

    rho 为电阻率（欧姆米），period 为周期（秒），sigma = 1/rho。
    化简后 delta = sqrt(rho*T/(pi*mu0)) 约等于 503*sqrt(rho*T)，
    系数 503 的来历在正文第 1 节逐步推导。
    """
    omega = 2.0 * np.pi / period
    sigma = 1.0 / rho
    return np.sqrt(2.0 / (omega * MU0 * sigma))


def layered_impedance(period, rhos, thicknesses):
    """一维层状大地的地表阻抗（递推公式），返回复数 Z（欧姆）。

    rhos：每层电阻率列表，最后一层是半空间（无限厚）；
    thicknesses：除最后一层外每层的厚度（米），比 rhos 少一个元素。
    递推从最底层往上：先取半空间的本征阻抗 Z = sqrt(i*omega*mu0*rho)，
    再逐层用公式把阻抗「搬」到该层顶面：
        Z_top = Z0 * (Z_below + Z0*tanh(k*h)) / (Z0 + Z_below*tanh(k*h))
    其中 k = (1+i)/delta 是该层的传播常数，Z0 是该层本征阻抗。
    """
    omega = 2.0 * np.pi / period
    # 最底层半空间：阻抗就是它自己的本征阻抗
    z = np.sqrt(1j * omega * MU0 * rhos[-1])
    # 从倒数第二层往上逐层递推（Python 下标从 0 起，reversed 是自下而上）
    for rho, h in zip(reversed(rhos[:-1]), reversed(thicknesses)):
        delta = skin_depth(rho, period)
        k = (1.0 + 1.0j) / delta                # 传播常数，单位 1/m
        z0 = np.sqrt(1j * omega * MU0 * rho)    # 该层本征阻抗，单位欧姆
        t = np.tanh(k * h)                     # 无量纲，h 远大于 delta 时趋于 1
        z = z0 * (z + z0 * t) / (z0 + z * t)
    return z


def apparent(period, rhos, thicknesses):
    """由地表阻抗算视电阻率（欧姆米）与相位（度）。"""
    omega = 2.0 * np.pi / period
    z = layered_impedance(period, rhos, thicknesses)
    rho_a = abs(z) ** 2 / (omega * MU0)
    phase = np.degrees(np.angle(z))
    return rho_a, phase, z


def print_skin_table():
    """打印趋肤深度表：rho = 10/100/1000，T = 0.01 到 1000 秒。"""
    print("=" * 72)
    print("趋肤深度 delta（米）：delta = 503*sqrt(rho*T)，rho 单位欧姆米，T 单位秒")
    print("=" * 72)
    periods = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    print(f"{'周期 T (s)':>12} | {'rho=10':>14} {'rho=100':>14} {'rho=1000':>14}")
    print("-" * 72)
    for t in periods:
        row = [skin_depth(rho, t) for rho in (10.0, 100.0, 1000.0)]
        print(f"{t:>12.2f} | {row[0]:>14,.0f} {row[1]:>14,.0f} {row[2]:>14,.0f}")
    print("-" * 72)
    # 系数 503 的核对：1/sqrt(pi*mu0)
    coef = 1.0 / np.sqrt(np.pi * MU0)
    print(f"系数核对：1/sqrt(pi*mu0) = {coef:.1f}，所以 delta(米) 约 = 503*sqrt(rho*T)")
    print(f"例：rho=100、T=1 s 时 delta = {skin_depth(100.0, 1.0):,.0f} 米；"
          f"T=100 s 时 delta = {skin_depth(100.0, 100.0):,.0f} 米（周期 x100，深度 x10）")


def print_two_layer_check():
    """两层模型手算核对：rho1=100、h1=1000 米、rho2=10，周期 T=10 秒。

    逐步打印正文手算的每个中间量，方便逐项对照。
    """
    period, rho1, h1, rho2 = 10.0, 100.0, 1000.0, 10.0
    omega = 2.0 * np.pi / period
    delta1 = skin_depth(rho1, period)
    k1 = (1.0 + 1.0j) / delta1
    z01 = np.sqrt(1j * omega * MU0 * rho1)   # 第一层本征阻抗
    z2 = np.sqrt(1j * omega * MU0 * rho2)    # 第二层（半空间）顶面阻抗
    t = np.tanh(k1 * h1)
    z_surface = z01 * (z2 + z01 * t) / (z01 + z2 * t)
    rho_a, phase, _ = apparent(period, [rho1, rho2], [h1])
    print()
    print("=" * 72)
    print("两层模型手算核对：rho1=100 欧姆米，h1=1000 米，rho2=10 欧姆米，T=10 秒")
    print("=" * 72)
    print(f"角频率 omega = 2*pi/T = {omega:.4f} rad/s")
    print(f"第一层趋肤深度 delta1 = 503*sqrt(100*10) = {delta1:,.0f} 米"
          f"（h1/delta1 = {h1/delta1:.3f}，第一层远薄于趋肤深度）")
    print(f"k1*h1 = (1+i)*h1/delta1 = {k1*h1:.4f}")
    print(f"tanh(k1*h1) = {t:.4f}")
    print(f"第一层本征阻抗 Z01 = sqrt(i*omega*mu0*rho1) = {z01:.6f} 欧姆"
          f"（模 {abs(z01):.6f}，相位 {np.degrees(np.angle(z01)):.1f} 度）")
    print(f"第二层顶面阻抗 Z2  = sqrt(i*omega*mu0*rho2) = {z2:.6f} 欧姆")
    print(f"地表阻抗 Z = Z01*(Z2+Z01*t)/(Z01+Z2*t) = {z_surface:.6f} 欧姆")
    print(f"视电阻率 rho_a = |Z|^2/(omega*mu0) = {rho_a:.1f} 欧姆米")
    print(f"相位 phi = arg(Z) = {phase:.1f} 度（大于 45 度，说明深部更导电）")
    # 两个极限周期：短周期只看见第一层，长周期只看见第二层
    for t_per in (0.001, 1000.0):
        ra, ph, _ = apparent(t_per, [rho1, rho2], [h1])
        print(f"极限核对 T={t_per:g} s：rho_a = {ra:.1f} 欧姆米，相位 {ph:.1f} 度")
    # 均匀半空间核对：rho_a 必须恒等于 rho，相位恒 45 度
    ra, ph, _ = apparent(1.0, [100.0], [])
    print(f"均匀半空间核对 rho=100、T=1 s：rho_a = {ra:.1f} 欧姆米，相位 {ph:.1f} 度")


def fig_skin_depth():
    """图 1：趋肤深度随周期与电阻率的变化（双对数，斜率 1/2）。"""
    periods = np.logspace(-3, 3, 100)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for rho in (10.0, 100.0, 1000.0):
        ax.loglog(periods, skin_depth(rho, periods) / 1000.0, lw=2.2,
                  label=f"rho = {rho:.0f} ohm-m")
    ax.axhline(1.0, color="gray", ls="--", lw=1.2)
    ax.text(0.0012, 1.25, "1 km", color="gray", fontsize=9)
    ax.axhline(2.0, color="gray", ls=":", lw=1.2)
    ax.text(0.0012, 2.5, "2 km (exploration depth)", color="gray", fontsize=9)
    ax.plot([10], [skin_depth(100.0, 10.0) / 1000.0], "o", ms=7)
    ax.annotate("rho=100, T=10 s: 15.9 km", (10, skin_depth(100.0, 10.0) / 1000.0),
                textcoords="offset points", xytext=(-150, 8), fontsize=9)
    ax.set_xlabel("period T (s)")
    ax.set_ylabel("skin depth delta (km)")
    ax.set_title("MT skin depth: delta = 503 sqrt(rho T)  [metres]")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS / "cem08-skin-depth.svg")
    plt.close(fig)
    print("已保存图: assets/cem08-skin-depth.svg")


def fig_two_layer_curves():
    """图 2：两层模型视电阻率与相位曲线（导电基底 vs 高阻基底）。"""
    periods = np.logspace(-3, 3, 200)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True)
    for rho2, style, label in [
        (10.0, "-", "conductive basement: 100 / 10 ohm-m"),
        (1000.0, "--", "resistive basement: 100 / 1000 ohm-m"),
    ]:
        rho_a = np.array([apparent(t, [100.0, rho2], [1000.0])[0]
                          for t in periods])
        phase = np.array([apparent(t, [100.0, rho2], [1000.0])[1]
                          for t in periods])
        axes[0].loglog(periods, rho_a, style, lw=2.2, label=label)
        axes[1].semilogx(periods, phase, style, lw=2.2, label=label)
    axes[0].axhline(100, color="gray", ls=":", lw=1.2)
    axes[1].axhline(45, color="gray", ls=":", lw=1.2)
    axes[1].text(0.0012, 46.5, "45 deg (uniform earth)", color="gray",
                 fontsize=9)
    # 标出手算点 T=10 s、导电基底
    ra, ph, _ = apparent(10.0, [100.0, 10.0], [1000.0])
    axes[0].plot([10], [ra], "o", ms=7)
    axes[0].annotate(f"hand example T=10 s: {ra:.1f} ohm-m", (10, ra),
                     textcoords="offset points", xytext=(-170, -18),
                     fontsize=9)
    axes[1].plot([10], [ph], "o", ms=7)
    axes[1].annotate(f"phase {ph:.1f} deg", (10, ph),
                     textcoords="offset points", xytext=(8, 6), fontsize=9)
    axes[0].set_ylabel("apparent resistivity (ohm-m)")
    axes[0].set_title("Two-layer earth: rho1=100 ohm-m, h1=1 km")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=9)
    axes[1].set_xlabel("period T (s)")
    axes[1].set_ylabel("phase (deg)")
    axes[1].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ASSETS / "cem08-two-layer-curves.svg")
    plt.close(fig)
    print("已保存图: assets/cem08-two-layer-curves.svg")


def fig_staggered_grid():
    """图 3：交错网格示意——电场在棱边、磁场在面心、电阻率在格子中心。"""
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    nx, nz = 5, 4  # 横向 5 格、垂向 4 格（z 向下）
    # 格子与电阻率标注（格子中心）
    rng = np.random.default_rng(3)
    for i in range(nx):
        for j in range(nz):
            shade = 0.92 - 0.10 * j - 0.05 * rng.random()
            ax.add_patch(Rectangle((i, j), 1, 1, facecolor=(shade, shade, 1.0),
                                   edgecolor="gray", lw=0.8))
            ax.text(i + 0.5, j + 0.5, f"rho\n{i+1},{j+1}", ha="center",
                    va="center", fontsize=7, color="dimgray")
    # Ex 在水平棱边中点（向右箭头），Ez 在垂向棱边中点（向下箭头）
    for i in range(nx):
        for j in range(nz + 1):
            ax.annotate("", xy=(i + 0.72, j), xytext=(i + 0.28, j),
                        arrowprops=dict(arrowstyle="->", color="C3", lw=1.4))
    for i in range(nx + 1):
        for j in range(nz):
            ax.annotate("", xy=(i, j + 0.72), xytext=(i, j + 0.28),
                        arrowprops=dict(arrowstyle="->", color="C0", lw=1.4))
    # Hy 在格子面心（圆点表示指向纸外/内，这里用叉号示意）
    for i in range(nx):
        for j in range(nz):
            ax.plot(i + 0.82, j + 0.82, "x", color="C2", ms=6, mew=1.6)
    ax.text(nx + 0.15, 0.2, "red arrow: Ex (horizontal edges)", color="C3",
            fontsize=9)
    ax.text(nx + 0.15, 0.75, "blue arrow: Ez (vertical edges)", color="C0",
            fontsize=9)
    ax.text(nx + 0.15, 1.3, "green x: Hy (cell face center)", color="C2",
            fontsize=9)
    ax.text(nx + 0.15, 1.85, "rho at cell center\n(model unknown)", color="dimgray",
            fontsize=9)
    ax.set_xlim(-0.2, nx + 2.6)
    ax.set_ylim(nz + 0.3, -0.5)  # z 向下：把纵轴翻过来
    ax.set_xlabel("x (horizontal)")
    ax.set_ylabel("z (down)")
    ax.set_title("Staggered grid for 2-D MT (TE mode sketch)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(ASSETS / "cem08-staggered-grid.svg")
    plt.close(fig)
    print("已保存图: assets/cem08-staggered-grid.svg")


if __name__ == "__main__":
    print_skin_table()
    print_two_layer_check()
    print()
    fig_skin_depth()
    fig_two_layer_curves()
    fig_staggered_grid()
