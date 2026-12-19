#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
奇异值分解（SVD）初学者实操脚本（学习网站配套代码）
================================

运行方式（在脚本所在目录执行）：
    python3 svd_examples.py

脚本做五件事，并生成 4 张图（SVG，保存在 ../assets/，与网站正文配图一致）：
  1. 用手算例子 A = [[3, 4], [-0.8, 0.6]] 验证 A v_i = sigma_i u_i；
  2. 画图 1：单位圆被 A 变成椭圆（半轴长 = 奇异值）；
  3. 画图 2：三步读法 x -> V^T x -> Sigma V^T x -> U Sigma V^T x；
  4. 画图 3：秩 1 近似 A1 与残差 A - A1；
  5. 画图 4：快照矩阵的 POD 截断重构 + 奇异值衰减。

依赖：numpy、matplotlib（pip install numpy matplotlib）。
图中的标注用英文，是为了避免不同电脑上中文字体缺失导致乱码；
图义在配套讲解文字里逐张说明。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无显示器环境也能画图，只保存文件不弹窗
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "assets"  # 脚本在 examples/，图存 ../assets/
OUT.mkdir(exist_ok=True)


def fmt(M):
    """把矩阵格式化成便于阅读的字符串（保留 3 位小数）。"""
    return np.array2string(np.asarray(M, dtype=float), precision=3, suppress_small=True)


# =====================================================================
# 第 0 步：手算例子（贯穿全程的同一个玩具矩阵）
# ---------------------------------------------------------------------
# 我们先“预先知道答案”：取输入主方向 v1=(3/5,4/5)、v2=(-4/5,3/5)，
# 奇异值 sigma1=5、sigma2=1，输出主方向 u1=(1,0)、u2=(0,1)。
# 由 A = sigma1*u1*v1^T + sigma2*u2*v2^T 拼出的 A 就是下面这个矩阵。
# 后面我们再假装不知道答案，从 A 出发把 v、sigma、u 一步步求回来。
# =====================================================================
A = np.array([[3.0, 4.0],
              [-0.8, 0.6]])
v1 = np.array([3 / 5, 4 / 5])
v2 = np.array([-4 / 5, 3 / 5])
u1 = np.array([1.0, 0.0])
u2 = np.array([0.0, 1.0])
sigma = np.array([5.0, 1.0])

print("=" * 64)
print("第 0 步：玩具矩阵 A（2x2）")
print("A =\n", fmt(A))

# 验证核心关系 A v_i = sigma_i u_i（SVD 的定义式）
print("\n验证 A v1 =", fmt(A @ v1), " 应等于 5*u1 =", fmt(5 * u1))
print("验证 A v2 =", fmt(A @ v2), " 应等于 1*u2 =", fmt(1 * u2))

# =====================================================================
# 第 1 步：从 A 出发求 v —— 解 A^T A 的特征值问题
# ---------------------------------------------------------------------
# 原理：||A x||^2 = x^T (A^T A) x。让 ||x||=1 时 ||A x|| 最大，
# 用拉格朗日乘子法可得 (A^T A) v = lambda v，
# 且 lambda = ||A v||^2，所以 sigma = sqrt(lambda)。
# =====================================================================
B = A.T @ A  # B 是对称半正定矩阵：B^T = B，且 x^T B x = ||A x||^2 >= 0
print("\n" + "=" * 64)
print("第 1 步：B = A^T A =\n", fmt(B))
print("B 的迹（对角元之和）=", np.trace(B), " B 的行列式 =", round(np.linalg.det(B), 6))
print("特征方程 lambda^2 - (迹)lambda + (行列式) = lambda^2 - 26 lambda + 25 = 0")
print("解得 lambda1 = 25, lambda2 = 1  ->  sigma1 = 5, sigma2 = 1")

# 用 numpy 求 B 的特征值/特征向量，与手算对照
# 注意：特征向量的符号可以整体翻转（v 和 -v 都是合法答案），
# 所以 numpy 给出的 v 可能与手算差一个负号，这是正常的。
lam, V_eig = np.linalg.eigh(B)          # eigh 专门处理对称矩阵，特征值从小到大
order = np.argsort(lam)[::-1]           # 改成从大到小
lam, V_eig = lam[order], V_eig[:, order]
print("\nnumpy 求得的特征值 lambda =", fmt(lam))
print("numpy 求得的特征向量（按列排，符号可能与手算相反）=\n", fmt(V_eig))
print("手算的 v1 =", fmt(v1), " v2 =", fmt(v2))

# =====================================================================
# 第 2 步：由 v 求 u —— u_i = A v_i / sigma_i
# =====================================================================
print("\n" + "=" * 64)
print("第 2 步：u1 = A v1 / 5 =", fmt(A @ v1 / 5), " u2 = A v2 / 1 =", fmt(A @ v2 / 1))

# 组装 U、Sigma、V，验证 A = U Sigma V^T
U = np.column_stack([u1, u2])           # U 的列是 u1, u2
V = np.column_stack([v1, v2])           # V 的列是 v1, v2
Sigma = np.diag(sigma)                  # Sigma 是对角阵，对角元是奇异值
print("\nU =\n", fmt(U), "\nSigma =\n", fmt(Sigma), "\nV =\n", fmt(V))
print("U Sigma V^T =\n", fmt(U @ Sigma @ V.T), "（应与 A 相同）")
print("重构误差 ||A - U Sigma V^T|| =", np.linalg.norm(A - U @ Sigma @ V.T))

# 与 numpy 的 svd 对照：np.linalg.svd 返回 U, s（奇异值向量）, Vt（V 的转置）
U_np, s_np, Vt_np = np.linalg.svd(A)
print("\nnp.linalg.svd(A) 给出的奇异值 s =", fmt(s_np))
print("np 的 U =\n", fmt(U_np))
print("np 的 V^T =\n", fmt(Vt_np), "（行是 v_i，符号可能与手算同时翻转）")

# =====================================================================
# 第 3 步：三步读法 —— 任取 x = (1, 1)，看它如何被 A 变换
# ---------------------------------------------------------------------
# A x = U (Sigma (V^T x))，从右往左读：
#   第一步 V^T x ：把 x 换到 v 坐标系，得到坐标 (v1.x, v2.x)；
#   第二步 Sigma  ：每个坐标乘对应的奇异值（拉伸）；
#   第三步 U      ：把拉伸后的坐标用 u 方向重新拼成输出向量。
# =====================================================================
x = np.array([1.0, 1.0])
c = V.T @ x                 # 第一步：坐标 c_i = v_i^T x
c_stretched = Sigma @ c     # 第二步：逐坐标拉伸
y = U @ c_stretched         # 第三步：用 u 拼回
print("\n" + "=" * 64)
print("第 3 步：x =", fmt(x))
print("  V^T x       =", fmt(c), " （x 在 v1、v2 方向上的坐标）")
print("  Sigma V^T x =", fmt(c_stretched), " （坐标分别乘 5 和 1）")
print("  U Sigma V^T x =", fmt(y), " 直接算 A x =", fmt(A @ x), "（两者应相同）")

# =====================================================================
# 第 4 步：秩 1 近似与能量
# ---------------------------------------------------------------------
# A = sigma1 u1 v1^T + sigma2 u2 v2^T。只保留第一项得到秩 1 近似 A1。
# ||A||_F^2 = sigma1^2 + sigma2^2（Frobenius 范数：所有元素平方和的平方根），
# 所以第一项携带的“能量”占比 = 25 / (25 + 1) ≈ 96.2%。
# =====================================================================
A1 = sigma[0] * np.outer(u1, v1)        # np.outer(a, b) = a b^T（列向量乘行向量）
resid = A - A1
print("\n" + "=" * 64)
print("第 4 步：秩 1 近似 A1 = 5 u1 v1^T =\n", fmt(A1))
print("残差 A - A1 =\n", fmt(resid), "（应等于 1 * u2 v2^T）")
print("||A||_F =", round(np.linalg.norm(A, 'fro'), 4),
      " sqrt(25+1) =", round(np.sqrt(26), 4))
print("||A - A1||_F =", round(np.linalg.norm(resid, 'fro'), 4),
      "（应等于被丢掉的 sigma2 = 1）")
print("第一项能量占比 = 25/26 =", round(25 / 26 * 100, 2), "%")

# =====================================================================
# 图 1：单位圆 -> 椭圆
# ---------------------------------------------------------------------
# 输入空间里所有长度为 1 的向量构成单位圆；A 把它映成一个椭圆，
# 椭圆半轴长 = 奇异值（5 和 1），半轴方向 = u1、u2。
# 圆上 v1、v2 两点被映到椭圆长、短半轴的端点。
# =====================================================================
theta = np.linspace(0, 2 * np.pi, 400)
circle = np.vstack([np.cos(theta), np.sin(theta)])  # 2 x 400，每列一个圆上的点
ellipse = A @ circle                                 # 每个点都左乘 A

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
ax = axes[0]
ax.plot(circle[0], circle[1], color="tab:blue", lw=1.5, label="unit circle")
for vec, name, col in [(v1, "v1", "tab:red"), (v2, "v2", "tab:green")]:
    ax.annotate("", xy=vec, xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=col, lw=2))
    ax.text(vec[0] * 1.12, vec[1] * 1.12, name, color=col, fontsize=13, ha="center")
ax.set_title("input space: unit circle and v1, v2")
ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(loc="lower left")

ax = axes[1]
ax.plot(ellipse[0], ellipse[1], color="tab:blue", lw=1.5, label="image: ellipse")
for vec, name, col, tx, ty in [(5 * u1, "5*u1 (sigma1=5)", "tab:red", 3.6, 0.35),
                               (1 * u2, "1*u2 (sigma2=1)", "tab:green", 1.1, 0.85)]:
    ax.annotate("", xy=vec, xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=col, lw=2))
    ax.text(tx, ty, name, color=col, fontsize=11, ha="center")
ax.set_title("output space: A maps circle to ellipse")
ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "svd-circle-ellipse.svg", dpi=200)
plt.close(fig)

# =====================================================================
# 图 2：三步读法（x = (1,1) 的旅程）
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(12, 4.0))
panels = [
    (x, "step 0: x = (1, 1)\n(original coordinates)", "tab:blue"),
    (c, "step 1: V^T x = (1.4, -0.2)\n(coordinates along v1, v2)", "tab:orange"),
    (c_stretched, "step 2: Sigma V^T x = (7, -0.2)\n(stretch by 5 and 1)", "tab:red"),
]
for ax, (vec, title, col) in zip(axes, panels):
    ax.annotate("", xy=vec, xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=col, lw=2.5))
    ax.plot([vec[0]], [vec[1]], "o", color=col)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
    ax.axhline(0, color="k", lw=0.8); ax.axvline(0, color="k", lw=0.8)
    lim = max(2.0, abs(vec).max() * 1.3)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
fig.suptitle("step 3: U recombines (7, -0.2) along u1, u2  ->  A x = (7, -0.2)",
             fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "svd-three-steps.svg", dpi=200)
plt.close(fig)

# =====================================================================
# 图 3：A = A1 + 残差（热力图，格子里标数值）
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, M, title in zip(axes, [A, A1, resid],
                        ["A", "A1 = 5 u1 v1^T (rank 1)", "A - A1 = 1 u2 v2^T"]):
    im = ax.imshow(M, cmap="RdBu_r", vmin=-4, vmax=4)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=13)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
fig.colorbar(im, ax=axes, shrink=0.85)
fig.savefig(OUT / "svd-rank1-layers.svg", dpi=200, bbox_inches="tight")
plt.close(fig)

# =====================================================================
# 第 5 步：快照矩阵与 POD —— 把 SVD 用到“很多条曲线”上
# ---------------------------------------------------------------------
# 设想我们算了 M=40 次正演，每次得到一条长度 Nx=60 的响应曲线，
# 把它们按列排成快照矩阵 S（60 x 40）。对 S 做 SVD：
#   U 的列 = 模板曲线（POD 基），Sigma = 各模板的重要性，
#   Sigma_r V_r^T 的列 = 每条快照在模板下的系数。
# 这里用 3 个已知模板 + 小噪声合成 S，验证截断重构的效果。
# =====================================================================
rng = np.random.default_rng(20261219)   # 固定随机种子，结果可复现
Nx, M = 60, 40
t = np.linspace(0, 1, Nx)               # 横轴：归一化的对数频率（示意）
phi1 = np.exp(-((t - 0.35) / 0.18) ** 2)            # 模板 1：一个峰
phi2 = 1 / (1 + np.exp(-(t - 0.65) / 0.07))         # 模板 2：一个台阶
phi3 = np.sin(2 * np.pi * t) * np.exp(-t)           # 模板 3：衰减振荡
Phi = np.column_stack([phi1, phi2, phi3])           # 60 x 3
coef = np.vstack([3.0 * rng.standard_normal(M),     # 模板 1 系数（幅度大）
                  1.5 * rng.standard_normal(M),     # 模板 2 系数
                  0.6 * rng.standard_normal(M)])    # 模板 3 系数（幅度小）
S = Phi @ coef + 0.02 * rng.standard_normal((Nx, M))  # 加一点噪声

U_s, s_s, Vt_s = np.linalg.svd(S, full_matrices=False)  # 经济型 SVD
print("\n" + "=" * 64)
print("第 5 步：快照矩阵 S 形状 =", S.shape)
print("前 8 个奇异值 =", fmt(s_s[:8]))
energy = np.cumsum(s_s ** 2) / np.sum(s_s ** 2)     # 累计能量占比
print("累计能量占比（前 6 项）=", fmt(energy[:6]))
for r in [1, 2, 3, 5]:
    S_r = U_s[:, :r] @ np.diag(s_s[:r]) @ Vt_s[:r, :]
    rel = np.linalg.norm(S - S_r, 'fro') / np.linalg.norm(S, 'fro')
    print(f"  保留 r={r} 个模板：相对重构误差 = {rel * 100:.2f}%")

# 图 4：左 = 一条快照曲线的截断重构；右 = 奇异值衰减与累计能量
j = 0  # 拿第 0 条快照曲线作例子
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.plot(t, S[:, j], "k-", lw=2, label="original snapshot")
for r, style in [(1, "--"), (2, "-."), (3, ":")]:
    S_r = U_s[:, :r] @ np.diag(s_s[:r]) @ Vt_s[:r, :]
    ax.plot(t, S_r[:, j], style, lw=1.8, label=f"rank-{r} reconstruction")
ax.set_xlabel("normalized log-frequency (illustrative)")
ax.set_ylabel("response value")
ax.set_title("one snapshot curve vs truncated-SVD reconstruction")
ax.grid(alpha=0.3); ax.legend()

ax = axes[1]
ax.semilogy(range(1, 16), s_s[:15], "o-", color="tab:red", label="singular values")
ax.set_xlabel("index i"); ax.set_ylabel("sigma_i (log scale)")
ax2 = ax.twinx()
ax2.plot(range(1, 16), energy[:15] * 100, "s--", color="tab:blue",
         label="cumulative energy %")
ax2.set_ylabel("cumulative energy (%)")
ax.set_title("singular value decay: 3 templates + noise")
ax.grid(alpha=0.3)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "svd-snapshot-pod.svg", dpi=200)
plt.close(fig)

print("\n完成：4 张图已保存到", OUT)
print("动手试一试：改 A 的元素、改 x、改第 5 步的噪声幅度 0.02，重新运行，")
print("观察奇异值、椭圆形状和重构误差如何变化。")
