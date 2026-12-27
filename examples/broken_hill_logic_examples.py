#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Broken Hill 精读配套小数值演示（示意，非论文复现）。

目的：帮助理解本文核心论证中一个可检验环节——
“浅部孤立导体”与“浅部导体向下连通成通道”在 MT 响应上是否可分辨。

做法：一维层状模型解析递推阻抗（Wait 递推），比较三种模型：
  A 孤立浅导体：1000 Ω·m 背景中 0.5–1.5 km 埋一层 10 Ω·m（类比 C1–C3 的浅部孤立导体）；
  B 连通通道：同样的浅导体向下延伸到 25 km（类比 source-to-sink 通道连到下地壳导体）；
  C 纯高阻背景：均匀 1000 Ω·m。
另算趋肤深度 δ≈503·sqrt(ρ·T)（m），说明周期越长、电阻率越高，探测越深，
因此“无垂向连接”不是因为长周期看不到深部——高阻背景下长周期恰恰看得很深。

注意：真实 Broken Hill 是三维结构，本文用 21 个测点做 ModEM 三维反演；
本脚本只是一维示意，用来建立量级直觉，不能替代论文的灵敏度测试。
"""
import cmath
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MU0 = 4 * math.pi * 1e-7  # 真空磁导率 H/m


def skin_depth_m(rho, period):
    """趋肤深度（m）：电磁场振幅衰减到 1/e 的深度，δ=sqrt(2ρ/(ωμ0))≈503·sqrt(ρT)。"""
    return 503.0 * math.sqrt(rho * period)


def layered_impedance(rhos, thicknesses, period):
    """
    一维层状大地表面阻抗 Z（Ω），Wait 递推公式。
    rhos: 各层电阻率（Ω·m），最后一层为半空间；
    thicknesses: 除最后一层外各层厚度（m）。
    递推：Z_j = z_j · (Z_{j+1} + z_j·tanh(k_j h_j)) / (z_j + Z_{j+1}·tanh(k_j h_j))
    其中本征阻抗 z_j = sqrt(iωμ0ρ_j)，传播常数 k_j = sqrt(iωμ0/ρ_j)。
    """
    omega = 2 * math.pi / period
    # 从最底层半空间开始：Z = 本征阻抗
    Z = cmath.sqrt(1j * omega * MU0 * rhos[-1])
    for j in range(len(rhos) - 2, -1, -1):
        z_j = cmath.sqrt(1j * omega * MU0 * rhos[j])
        k_j = cmath.sqrt(1j * omega * MU0 / rhos[j])
        t = cmath.tanh(k_j * thicknesses[j])
        Z = z_j * (Z + z_j * t) / (z_j + Z * t)
    return Z


def response(rhos, thicknesses, periods):
    """由阻抗算视电阻率 ρa=|Z|²/(ωμ0) 与相位 φ=arg(Z)（度）。"""
    rho_a, phase = [], []
    for T in periods:
        omega = 2 * math.pi / T
        Z = layered_impedance(rhos, thicknesses, T)
        rho_a.append(abs(Z) ** 2 / (omega * MU0))
        phase.append(math.degrees(cmath.phase(Z)))
    return np.array(rho_a), np.array(phase)


def main():
    # 周期范围覆盖论文频段 0.008–1000 Hz，即周期 0.001–125 s，再向长周期延一点看趋势
    periods = np.logspace(-3, 3, 240)

    # 三种一维模型（厚度单位 m）
    models = {
        "A isolated shallow conductor (0.5-1.5 km)": ([1000, 10, 1000], [500, 1000]),
        "B connected channel (0.5-25 km)": ([1000, 10, 1000], [500, 24500]),
        "C uniform resistive crust 1000 ohm-m": ([1000], []),
    }
    results = {name: response(r, h, periods) for name, (r, h) in models.items()}

    print("=== 趋肤深度 δ=503·sqrt(ρT)（km）===")
    for rho in (10, 100, 1000):
        row = "  ".join(f"T={T:g}s: {skin_depth_m(rho, T)/1000:7.2f}" for T in (0.01, 1, 10, 100))
        print(f"ρ={rho:5d} Ω·m  {row}")
    print("读法：高阻背景(1000 Ω·m)下 T=100 s 趋肤深度约 159 km，远超下地壳导体深度(>25 km)；")
    print("      即长周期数据对深部连通与否是有灵敏度的，‘看不见’不能简单归因于穿透不够。")

    print("\n=== 三种模型的视电阻率 / 相位（节选周期）===")
    print(f"{'T(s)':>8} | " + " | ".join(f"{n.split()[0]}: ρa(Ω·m)/φ(°)" for n in models))
    for T in (0.001, 0.01, 0.1, 1, 10, 100, 1000):
        cells = []
        for name in models:
            rho_a, phase = results[name]
            i = int(np.argmin(abs(periods - T)))
            cells.append(f"{rho_a[i]:9.1f} / {phase[i]:5.1f}")
        print(f"{T:8g} | " + " | ".join(cells))

    # 定量可分辨性：长周期段 A 与 B 的视电阻率比
    rhoA, phA = results["A isolated shallow conductor (0.5-1.5 km)"]
    rhoB, phB = results["B connected channel (0.5-25 km)"]
    for T in (1, 10, 100):
        i = int(np.argmin(abs(periods - T)))
        print(f"T={T:g}s: ρa(A)/ρa(B) = {rhoA[i]/rhoB[i]:.2f}，相位差 φA-φB = {phA[i]-phB[i]:+.1f}°")
    print("读法：短周期三者接近（只看到浅部）；周期变长后 B 的视电阻率被深部通道持续拉低、")
    print("      相位保持 >45°，A 则回升向高阻背景、相位回落——连通与否在长周期段可分辨。")
    print("      这正是论文用灵敏度测试（高阻块体遮罩+正演）检验‘连接是否稳健’的物理基础。")

    # ---- 配图：左=解释逻辑链示意，右=一维响应对比 ----
    fig = plt.figure(figsize=(11, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25])

    ax0 = fig.add_subplot(gs[0])
    ax0.set_xlim(0, 10); ax0.set_ylim(0, 10); ax0.axis("off")
    ax0.set_title("Interpretation logic (schematic)", fontsize=11)
    # 高阻上地壳 + 孤立浅导体 + 深部导体（断开）
    ax0.add_patch(plt.Rectangle((0.5, 4.2), 9, 5.3, facecolor="#d9e2ec", edgecolor="k"))
    ax0.add_patch(plt.Rectangle((0.5, 0.5), 9, 1.6, facecolor="#f4a259", edgecolor="k"))
    for x in (2.2, 4.8, 7.4):
        ax0.add_patch(plt.Rectangle((x, 7.6), 1.2, 1.1, facecolor="#bc4b51", edgecolor="k"))
    ax0.annotate("", xy=(5.4, 4.6), xytext=(5.4, 7.4),
                 arrowprops=dict(arrowstyle="<->", ls="--", color="#bc4b51"))
    ax0.text(5.7, 5.9, "no robust\nconnection", fontsize=8, color="#bc4b51")
    ax0.text(5, 9.75, "resistive upper crust >1000 ohm-m", ha="center", fontsize=8.5)
    ax0.text(5, 8.95, "C1-C3 isolated shallow conductors (<3 km)", ha="center", fontsize=8)
    ax0.text(5, 1.25, "ENAC-BHC lower-crustal conductor (>25 km)", ha="center", fontsize=8.5)
    ax0.text(5, 3.55, "metamorphic decoupling?", ha="center", fontsize=9, style="italic")

    ax1 = fig.add_subplot(gs[1])
    for name, (rho_a, phase) in results.items():
        ax1.loglog(periods, rho_a, lw=1.8, label=name)
    ax1.axvspan(0.001, 125, color="gray", alpha=0.08)
    ax1.text(0.02, 2500, "paper band\n0.008-1000 Hz", fontsize=8)
    ax1.set_xlabel("Period T (s)")
    ax1.set_ylabel("Apparent resistivity (ohm-m)")
    ax1.set_title("1-D illustration: isolated vs connected conductor", fontsize=11)
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=7.5, loc="lower left")

    fig.tight_layout()
    out = os.path.expanduser("~/workspace/knowledge-notes/assets/broken-hill-logic.svg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, format="svg")
    print(f"\n配图已写入: {out}")


if __name__ == "__main__":
    main()
