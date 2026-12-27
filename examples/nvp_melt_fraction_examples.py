# -*- coding: utf-8 -*-
"""
新火山省（NVP）熔体分数估算的假设敏感性演示
================================================

背景
----
Ma et al. (2025, GRL, DOI: 10.1029/2025GL118189) 用三维 MT 反演得到
软流圈导体 E（电阻率约 5--25 Ohm·m）和岩石圈地幔导体 D（<10 Ohm·m），
再借助岩石物理换算把它们解释为 0.1--1.0 vol.% 碳酸盐熔体与
2--5 vol.% 含水玄武质熔体。

本脚本不复现论文的全部岩石物理模型（论文图 3 与补充图 S9 用的是
Yoshino et al. (2018) 碳酸盐熔体电导率曲线、Ni et al. (2011) 含水
玄武质熔体电导率与修正 Archie 定律，补充材料不在所读 PDF 内），
而是做一个透明的小数值演示：给定同一个体电导率，熔体分数的反推结果
如何随 (1) 熔体本身的电导率、(2) 熔体连通几何假设而变化。
目的在于说明这类百分比数字是"假设条件下的估算"，不是 MT 的直接观测。

模型
----
1) Archie 型（忽略固相电导）: sigma_bulk = sigma_melt * phi**m
   - m = 1.0 : 熔体成完全连通的管状网络（最"省熔体"的几何）
   - m = 1.5 : 连通性较差、路径更弯曲（常见经验指数范围上端附近）
   反推: phi = (sigma_bulk / sigma_melt) ** (1/m)

2) Hashin-Shtrikman 上界（熔体为连续基质、固相为孤立包裹体）:
   sigma_HS+ = sigma_m + (1-phi) / (1/(sigma_s - sigma_m) + phi/(3*sigma_m))
   这是给定两相电导率与体积分数时体电导率的理论上限；
   反过来说，给定体电导率，它给出熔体分数的理论下限附近估计。
   用二分法数值反解 phi。

参数来源
--------
- 含水玄武质熔体电阻率 0.3--0.5 Ohm·m（即电导率约 2.0--3.3 S/m）:
  论文正文 4.1 节，1 wt.% 含水、约 1560 K，源自 Ni et al. (2011)。
- 碳酸盐（碳酸岩）熔体电导率取 10 与 100 S/m 两个量级做扫描:
  碳酸盐熔体电导率比玄武质熔体高 1--2 个数量级是文献共识
  （Gaillard et al., 2008, Science; Yoshino et al., 2018），
  具体数值随成分、温度、压力变化；此处只作量级示意，不冒充论文取值。
- 固相（干橄榄岩）电导率取 0.001 S/m（1000 Ohm·m）量级示意。
- 体电阻率情景 5 / 10 / 25 Ohm·m 取自论文正文:
  E 沿走向由西北约 25 Ohm·m 降至东南约 5 Ohm·m；D 小于 10 Ohm·m。

运行: python3 nvp_melt_fraction_examples.py
输出: 终端表格 + ../assets/nvp-melt-fraction.svg
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

# ---------------------------------------------------------------- 模型函数

SIGMA_SOLID = 0.001  # S/m，干橄榄岩固相电导率的量级示意值


def phi_archie(sigma_bulk, sigma_melt, m):
    """Archie 型反推熔体分数：phi = (sigma_bulk/sigma_melt)^(1/m)。"""
    return (sigma_bulk / sigma_melt) ** (1.0 / m)


def sigma_hs_upper(phi, sigma_melt, sigma_solid=SIGMA_SOLID):
    """Hashin-Shtrikman 上界（导电相为连续基质）给出的体电导率。"""
    return sigma_melt + (1.0 - phi) / (
        1.0 / (sigma_solid - sigma_melt) + phi / (3.0 * sigma_melt)
    )


def phi_hs_upper(sigma_bulk, sigma_melt):
    """二分法反解 HS 上界对应的熔体分数（sigma 随 phi 单调递增）。"""
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if sigma_hs_upper(mid, sigma_melt) < sigma_bulk:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- 情景表格

# (标签, 熔体电导率 S/m)；玄武质 2.0/3.3 对应论文 0.5/0.3 Ohm·m
MELTS = [
    ("碳酸盐熔体 sigma=100 S/m", 100.0),
    ("碳酸盐熔体 sigma=10 S/m", 10.0),
    ("含水玄武质熔体 sigma=3.3 S/m (0.3 Ohm·m)", 1.0 / 0.3),
    ("含水玄武质熔体 sigma=2.0 S/m (0.5 Ohm·m)", 1.0 / 0.5),
]
RHO_BULK = [25.0, 10.0, 5.0]  # Ohm·m，论文 E 的两端与 D 的上界量级


def print_table():
    print("同一体电阻率、不同熔体/几何假设下反推的熔体分数 (vol.%)")
    print("=" * 100)
    for rho in RHO_BULK:
        sigma_b = 1.0 / rho
        print(f"\n体电阻率 rho_bulk = {rho:g} Ohm·m  (sigma_bulk = {sigma_b:g} S/m)")
        print(f"  {'熔体假设':<38s} {'Archie m=1':>11s} {'Archie m=1.5':>13s} {'HS上界':>10s}")
        for label, sigma_m in MELTS:
            p1 = 100 * phi_archie(sigma_b, sigma_m, 1.0)
            p15 = 100 * phi_archie(sigma_b, sigma_m, 1.5)
            phs = 100 * phi_hs_upper(sigma_b, sigma_m)
            print(f"  {label:<38s} {p1:>10.2f}% {p15:>12.2f}% {phs:>9.2f}%")

    # 两个与论文结论对照的代表性读数
    print("\n与论文数字对照（示意）：")
    e_lo = 100 * phi_archie(1 / 25, 100.0, 1.0)
    e_hi = 100 * phi_archie(1 / 5, 10.0, 1.0)
    print(f"  E（5--25 Ohm·m）+ 碳酸盐熔体（10--100 S/m）、m=1："
          f"phi 约 {e_lo:.2f}%--{e_hi:.2f}%  ← 与论文 0.1--1.0% 同量级")
    d_lo = 100 * phi_archie(1 / 10, 1 / 0.3, 1.0)
    d_hi = 100 * phi_archie(1 / 10, 1 / 0.5, 1.0)
    print(f"  D（10 Ohm·m）+ 含水玄武质熔体（0.3--0.5 Ohm·m）、m=1："
          f"phi 约 {d_lo:.1f}%--{d_hi:.1f}%  ← 与论文 2--5% 同量级")
    d_m15 = 100 * phi_archie(1 / 10, 1 / 0.5, 1.5)
    print(f"  但若几何指数 m=1.5，同一 D 需要 phi 约 {d_m15:.1f}%"
          f"——几何假设一变，分数翻倍以上")


# ---------------------------------------------------------------- 配图

def setup_font():
    """优先用系统中文字体；找不到则退回英文标签（本机有 Noto Sans CJK）。"""
    # 注：本机 matplotlib 只登记 "Noto Sans CJK JP" 这个名字（.ttc 集合），
    # 其汉字字形覆盖中文标签，故一并列入候选。
    for name in ("Noto Sans CJK SC", "Noto Sans CJK JP",
                 "Noto Serif CJK SC", "Noto Serif CJK JP", "WenQuanYi Micro Hei"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            plt.rcParams["font.family"] = name
            return True
        except Exception:
            continue
    return False


def make_figure(path):
    has_cjk = setup_font()
    rho = np.logspace(np.log10(2), np.log10(100), 200)  # 体电阻率 2--100
    sigma_b = 1.0 / rho

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)

    panels = [
        (axes[0], [(100.0, "碳酸盐熔体 100 S/m"), (10.0, "碳酸盐熔体 10 S/m")],
         (0.1, 1.0), "异常 E：论文 0.1--1.0 vol.%"),
        (axes[1], [(1 / 0.3, "玄武质熔体 0.3 Ohm·m"), (1 / 0.5, "玄武质熔体 0.5 Ohm·m")],
         (2.0, 5.0), "异常 D：论文 2--5 vol.%"),
    ]
    if not has_cjk:  # 无中文字体时的英文回退
        panels = [
            (axes[0], [(100.0, "carbonate melt 100 S/m"), (10.0, "carbonate melt 10 S/m")],
             (0.1, 1.0), "Anomaly E: paper 0.1-1.0 vol.%"),
            (axes[1], [(1 / 0.3, "basaltic melt 0.3 ohm-m"), (1 / 0.5, "basaltic melt 0.5 ohm-m")],
             (2.0, 5.0), "Anomaly D: paper 2-5 vol.%"),
        ]

    for ax, melts, band, title in panels:
        ax.axhspan(band[0], band[1], color="orange", alpha=0.25,
                   label="论文给出的分数区间" if has_cjk else "paper range")
        for sigma_m, label in melts:
            ax.plot(rho, 100 * phi_archie(sigma_b, sigma_m, 1.0),
                    label=f"{label}, Archie m=1")
            ax.plot(rho, 100 * phi_archie(sigma_b, sigma_m, 1.5),
                    linestyle="--", label=f"{label}, Archie m=1.5")
            ax.plot(rho, [100 * phi_hs_upper(s, sigma_m) for s in sigma_b],
                    linestyle=":", label=f"{label}, HS " + ("上界" if has_cjk else "upper"))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("体电阻率 (Ohm·m)" if has_cjk else "bulk resistivity (ohm-m)")
        ax.set_title(title, fontsize=10)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")
    axes[0].set_ylabel("反推熔体分数 (vol.%)" if has_cjk else "inferred melt fraction (vol.%)")
    fig.suptitle("同一体电阻率下熔体分数对熔体电导率与连通几何的依赖（示意估算）"
                 if has_cjk else
                 "Melt fraction vs assumptions (illustrative)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)
    print(f"\n配图已保存: {path}")


if __name__ == "__main__":
    print_table()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "assets", "nvp-melt-fraction.svg")
    make_figure(os.path.normpath(out))
