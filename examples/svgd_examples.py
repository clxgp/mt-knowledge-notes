#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SVGD 一维双峰后验数值例子（配合精读稿 01-ggag353）

目标分布（可理解为某个网格 log10 电阻率的边际后验，两个峰 = 两种解释）：
    p(x) = 0.5 * N(x; -2, 0.5^2) + 0.5 * N(x; +2, 0.8^2)
用 N=50 个粒子、RBF 核、带宽 h = median(两两距离)/log(N) 做 SVGD 迭代，
并与“去掉排斥项”的版本对比，展示排斥项防塌缩的作用。

运行: python3 svgd_examples.py
输出: 打印数值结果，并生成 ../assets/svgd-particles.svg
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20261224)  # 固定种子，保证可复现

# ---------- 目标分布：双峰混合高斯 ----------
W = np.array([0.5, 0.5])        # 混合权重
MU = np.array([-2.0, 2.0])      # 两个峰的位置
SD = np.array([0.5, 0.8])       # 两个峰的标准差

def logp_and_grad(x):
    """返回 log p(x) 与 d/dx log p(x)。x 为一维数组。
    推导: p = sum_k w_k N_k,  p'/p = [sum_k w_k N_k * (-(x-mu_k)/sd_k^2)] / p
    即梯度是各分量梯度按“责任度” r_k = w_k N_k / p 加权的平均。"""
    # comp[k, i] = w_k * N(x_i; mu_k, sd_k)
    comp = np.stack([
        W[k] / (SD[k] * np.sqrt(2 * np.pi)) *
        np.exp(-0.5 * ((x - MU[k]) / SD[k]) ** 2) for k in range(2)
    ])
    p = comp.sum(axis=0)
    resp = comp / p                       # 责任度，形状 (2, N)
    grad = np.sum(resp * (-(x[None, :] - MU[:, None]) / SD[:, None] ** 2), axis=0)
    return np.log(p), grad

def true_pdf(x):
    return sum(W[k] / (SD[k] * np.sqrt(2 * np.pi)) *
               np.exp(-0.5 * ((x - MU[k]) / SD[k]) ** 2) for k in range(2))

# 真实均值/方差（解析）: E[x]=sum w mu; Var = sum w(sd^2+mu^2) - E[x]^2
true_mean = float(np.sum(W * MU))
true_var = float(np.sum(W * (SD**2 + MU**2)) - true_mean**2)
print(f"目标分布解析真值: mean={true_mean:.4f}, std={np.sqrt(true_var):.4f}")

# ---------- SVGD 更新 ----------
def svgd(x0, n_iter=300, step=0.15, repulsion=True):
    """x0: (N,) 初始粒子。返回 (最终粒子, 历史快照字典)。
    更新: phi(x_i) = (1/N) sum_j [ k(x_j,x_i) * grad log p(x_j)
                                  + d/dx_j k(x_j,x_i) ]
    RBF 核 k(a,b)=exp(-(a-b)^2/(2h^2))，对第一个变量求导:
          d/da k(a,b) = -(a-b)/h^2 * k(a,b)
    带宽 h = median(两两距离)/log(N)（论文 eq.12 后的取法）。"""
    x = x0.copy()
    N = len(x)
    hist = {0: x.copy()}
    for it in range(1, n_iter + 1):
        diff = x[:, None] - x[None, :]          # diff[j,i] = x_j - x_i
        dist = np.abs(diff)
        med = np.median(dist[dist > 0])
        h = med / np.log(N)
        K = np.exp(-diff**2 / (2 * h**2))       # K[j,i] = k(x_j, x_i)
        _, g = logp_and_grad(x)                 # g[j] = grad log p(x_j)
        drive = (K * g[:, None]).mean(axis=0)   # 驱动项，对 j 求平均
        repel = (-(diff) / h**2 * K).mean(axis=0) if repulsion else 0.0
        x = x + step * (drive + repel)
        if it in (10, 50, 300):
            hist[it] = x.copy()
    return x, hist

N = 50
x_init = rng.normal(0.0, 2.0, size=N)           # 初始粒子 ~ N(0, 2^2)，类比先验散布
x_svgd, hist = svgd(x_init, repulsion=True)
x_norep, _ = svgd(x_init, repulsion=False)

def report(name, x):
    left = x[x < 0]; right = x[x >= 0]
    print(f"{name}: mean={x.mean():+.4f}, std={x.std(ddof=1):.4f}, "
          f"左峰粒子数={len(left)} (均值{left.mean():+.3f}, 标准差{left.std(ddof=1):.3f}), "
          f"右峰粒子数={len(right)} (均值{right.mean():+.3f}, 标准差{right.std(ddof=1):.3f})")

print(f"初始粒子: mean={x_init.mean():+.4f}, std={x_init.std(ddof=1):.4f}")
report("SVGD(带排斥) ", x_svgd)
report("无排斥项    ", x_norep)
for it in (10, 50, 300):
    x = hist[it]
    print(f"  第{it:3d}次迭代: mean={x.mean():+.4f}, std={x.std(ddof=1):.4f}, "
          f"左峰粒子数={int(np.sum(x<0))}")

# ---------- 配图 ----------
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
xs = np.linspace(-5, 5, 600)
for ax, (title, x) in zip(axes, [
        ("initial particles", x_init),
        ("SVGD with repulsion", x_svgd),
        ("no repulsion (collapse)", x_norep)]):
    ax.plot(xs, true_pdf(xs), "k-", lw=1.6, label="target posterior")
    ax.hist(x, bins=18, range=(-5, 5), density=True,
            color="#4C72B0", alpha=0.55, label="particles (N=50)")
    ax.plot(x, np.full_like(x, -0.012), "|", color="#C44E52", ms=10)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x  (e.g. log10 resistivity of one cell)")
    ax.set_xlim(-5, 5); ax.grid(alpha=0.3)
axes[0].set_ylabel("density")
axes[0].legend(fontsize=8)
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "assets", "svgd-particles.svg")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, format="svg")
print("figure saved:", os.path.normpath(out))
