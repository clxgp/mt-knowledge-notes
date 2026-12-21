"""FRB 玩具验证：标量稳健回归 y = theta*x + 噪声（含 10% 异常段）。

比较普通自助法 / 固定权重自助法 / 快速稳健自助法 (FRB, Usui et al. 2025 式25)
给出的标准误，并生成 assets/frb-se-comparison.svg。
运行：python3 examples/frb_examples.py（在仓库根目录）
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20261221)
n, theta_true = 200, 2.0
x = rng.normal(0, 1, n)
y = theta_true * x + rng.normal(0, 0.3, n)
out = rng.random(n) < 0.10
y[out] += rng.normal(0, 3.0, out.sum())

C_TUKEY = 4.685

def tukey_w(r, s):
    """Tukey 双权权重 w=(1-(|r|/(c s))^2)^2（|r|<=c s），否则 0。对应原文式(5)(6)。"""
    u = np.abs(r) / (C_TUKEY * s)
    return np.where(u < 1, (1 - u**2) ** 2, 0.0)

def one_step(theta, s, xx, yy):
    """不动点映射 g 的一步：当前参数算权重 -> 加权最小二乘 -> 更新尺度。"""
    r = yy - theta * xx
    w = tukey_w(r, s)
    theta_new = np.sum(w * xx * yy) / np.sum(w * xx * xx)
    r_new = yy - theta_new * xx
    s_new = 1.4826 * np.median(np.abs(r_new - np.median(r_new))) + 1e-9
    return theta_new, s_new

def robust_fit(xx, yy, theta0=0.0, s0=1.0, iters=100):
    """迭代到不动点 theta=g(theta)。"""
    theta, s = theta0, s0
    for k in range(iters):
        theta_new, s_new = one_step(theta, s, xx, yy)
        if abs(theta_new - theta) < 1e-10:
            return theta_new, s_new, k + 1
        theta, s = theta_new, s_new
    return theta, s, iters

theta_hat, s_hat, k0 = robust_fit(x, y)
print(f"theta_hat={theta_hat:.4f} (true {theta_true}), s={s_hat:.4f}, iters={k0}")

# 雅可比 dg/dtheta：论文解析求导（附录A），玩具里用中心差分
eps = 1e-6
gp = (one_step(theta_hat + eps, s_hat, x, y)[0]
      - one_step(theta_hat - eps, s_hat, x, y)[0]) / (2 * eps)
print(f"g'(theta_hat)={gp:.4f}, correction 1/(1-g')={1/(1-gp):.4f}")

B = 2000  # 论文用 10000 次重抽样
ordinary, fixed, frb, total_iters = [], [], [], 0
for _ in range(B):
    idx = rng.integers(0, n, n)
    xb, yb = x[idx], y[idx]
    th_o, _, k = robust_fit(xb, yb, theta_hat, s_hat)   # 普通法：完整重跑
    total_iters += k
    ordinary.append(th_o)
    th_1, _ = one_step(theta_hat, s_hat, xb, yb)        # 固定权重：只走一步
    fixed.append(th_1)
    frb.append(theta_hat + (th_1 - theta_hat) / (1 - gp))  # FRB 式(25) 标量版

ses = [np.std(a, ddof=1) for a in (ordinary, fixed, frb)]
for name, se in zip(["ordinary", "fixed-weight", "FRB"], ses):
    print(f"{name}: SE={se:.4f}")
print(f"ordinary total iters={total_iters}, FRB/fixed one-steps={B}")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
axes[0].bar(["ordinary", "fixed-weight", "FRB"], ses,
            color=["#4477aa", "#cc6677", "#228833"])
axes[0].set_ylabel("standard error")
axes[0].set_title("SE: fixed-weight underestimates, FRB recovers")
for i, se in enumerate(ses):
    axes[0].text(i, se + 0.0006, f"{se:.4f}", ha="center", fontsize=9)
axes[1].hist(fixed, bins=40, alpha=0.55, label="fixed-weight", color="#cc6677")
axes[1].hist(frb, bins=40, alpha=0.55, label="FRB", color="#228833")
axes[1].axvline(theta_hat, color="k", lw=1, label="theta_hat")
axes[1].set_xlabel("bootstrap theta*")
axes[1].set_title("bootstrap distribution width")
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("assets/frb-se-comparison.svg")
print("saved assets/frb-se-comparison.svg")
