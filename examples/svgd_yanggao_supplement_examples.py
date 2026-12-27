# ===== 第一部分 SVGD: svgd_variational_examples.py =====
# -*- coding: utf-8 -*-
"""
SVGD 变分求导与粒子更新的数值验算（深化推导补充稿配套代码）

验算三件事：
1. 两粒子手算例子：x1=-1, x2=+1，目标 pi=N(0,1)，带宽 h=1，
   按式 (11) 分开算驱动项与排斥项，与正文手算逐位对照。
2. 多粒子一维双峰迭代：40 个粒子，展示粒子散布与 KDE 近似 KL 的演化。
3. 生成配图 svgd-variational.svg：
   左图为两粒子情形的速度场分解（驱动/排斥/合成），
   右图为多粒子轨迹与近似 KL 曲线。

运行：python3 svgd_variational_examples.py
依赖：numpy, matplotlib（固定随机种子，结果可复现）
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 第 1 部分：两粒子手算例子
# 目标 pi = N(0,1)，score = d log pi / dx = -x
# 粒子 x1=-1, x2=+1，RBF 核带宽 h=1（手算取整，理由见正文）
# phi(x_i) = (1/n) sum_j [ k(x_j, x_i) * score(x_j) + (x_i - x_j)/h^2 * k(x_j, x_i) ]
# ----------------------------------------------------------------------
x_two = np.array([-1.0, 1.0])
h_two = 1.0
score_two = -x_two                      # score(x1)=+1, score(x2)=-1
# K[i, j] = k(x_j, x_i)：行 = 被更新粒子 i，列 = 贡献粒子 j（核对称，K 对称）
K_two = np.exp(-(x_two[:, None] - x_two[None, :]) ** 2 / (2 * h_two ** 2))
drive_two = (K_two * score_two[None, :]).mean(axis=1)          # 驱动项
repel_two = ((x_two[:, None] - x_two[None, :]) / h_two ** 2 * K_two).mean(axis=1)  # 排斥项
phi_two = drive_two + repel_two

print("=== 两粒子手算例子（pi=N(0,1), h=1）===")
print(f"k(x1,x2) = exp(-2) = {np.exp(-2):.4f}")
for i in range(2):
    print(f"粒子 x{i+1}={x_two[i]:+.0f}: 驱动项={drive_two[i]:+.4f}, "
          f"排斥项={repel_two[i]:+.4f}, 合成 phi={phi_two[i]:+.4f}")
eta_demo = 0.5
print(f"取步长 eta={eta_demo} 一步后: x = {x_two + eta_demo * phi_two}（向中心收缩但未塌缩）")
# 两粒子平衡点：对称构型 x=(-a,+a) 时 phi=0 给出 k=1/3，即 a=sqrt(ln3/2)
a_eq = np.sqrt(np.log(3) / 2)
print(f"两粒子平衡半间距 a = sqrt(ln3/2) = {a_eq:.4f}（目标标准差为 1，有限粒子使散布偏小）")
for eta_try in (0.1, 0.5, 1.0, 2.0):
    xx = x_two.copy()
    for _ in range(200):
        KK = np.exp(-(xx[:, None] - xx[None, :]) ** 2 / (2 * h_two ** 2))
        pp = (KK * (-xx)[None, :]).mean(axis=1) \
            + ((xx[:, None] - xx[None, :]) / h_two ** 2 * KK).mean(axis=1)
        xx = xx + eta_try * pp
    print(f"  eta={eta_try}: 200 步后 x = [{xx[0]:+.4f}, {xx[1]:+.4f}]")

# ----------------------------------------------------------------------
# 第 2 部分：多粒子一维双峰迭代
# 目标 p(x) = 0.5 N(-2, 0.5^2) + 0.5 N(2, 0.8^2)，真值均值 0、标准差 2.1083
# 40 个粒子，初始抽自 N(0, 2^2)，步长 0.15，带宽每步取 h = 中位数距离 / log(n)
# ----------------------------------------------------------------------
rng = np.random.default_rng(7)          # 固定种子
n = 40
x = rng.normal(0.0, 2.0, n)
mus = np.array([-2.0, 2.0])
sds = np.array([0.5, 0.8])


def logp(xx):
    """双峰目标的对数密度（归一化常数已知，例子里可算真 KL 近似）。"""
    p = sum(0.5 * np.exp(-0.5 * ((xx - mus[k]) / sds[k]) ** 2)
            / (sds[k] * np.sqrt(2 * np.pi)) for k in range(2))
    return np.log(p)


def score(xx):
    """双峰目标的 score：两分量梯度按责任度加权。"""
    comp = np.stack([0.5 * np.exp(-0.5 * ((xx - mus[k]) / sds[k]) ** 2)
                     / (sds[k] * np.sqrt(2 * np.pi)) for k in range(2)])
    resp = comp / comp.sum(axis=0)                       # 责任度 r_k(x)
    grads = np.stack([-(xx - mus[k]) / sds[k] ** 2 for k in range(2)])
    return np.sum(resp * grads, axis=0)


def kde_kl(xx, bw=0.35):
    """用高斯 KDE 把粒子群平滑成密度 q，再数值积分 KL[q||p]（近似值）。"""
    grid = np.linspace(-6, 6, 1201)
    q = np.exp(-0.5 * ((grid[:, None] - xx[None, :]) / bw) ** 2).mean(axis=1) \
        / (bw * np.sqrt(2 * np.pi))
    return np.trapz(q * (np.log(q + 1e-300) - logp(grid)), grid)


traj = [x.copy()]                       # 记录每步粒子位置，画轨迹
kl_hist = [kde_kl(x)]
print("\n=== 多粒子双峰迭代（n=40, eta=0.15）===")
print(f"初始: 均值={x.mean():+.4f}, 标准差={x.std(ddof=1):.4f}, KDE-KL={kl_hist[0]:.4f}")
for it in range(1, 301):
    d = np.abs(x[:, None] - x[None, :])
    med = np.median(d[np.triu_indices(n, 1)])            # 两两距离中位数
    h = med / np.log(n)                                  # 原文带宽规则
    K = np.exp(-d ** 2 / (2 * h ** 2))                   # K[i,j]=k(x_j,x_i)
    drive = (K * score(x)[None, :]).mean(axis=1)
    repel = ((x[:, None] - x[None, :]) / h ** 2 * K).mean(axis=1)
    x = x + 0.15 * (drive + repel)                       # 式 (11) 更新
    traj.append(x.copy())
    if it in (10, 50, 100, 300):
        kl = kde_kl(x)
        print(f"第{it:3d}步: h={h:.4f}, 均值={x.mean():+.4f}, 标准差={x.std(ddof=1):.4f}, "
              f"左峰粒子数={(x < 0).sum()}, KDE-KL={kl:.4f}")
    if it % 5 == 0:
        kl_hist.append(kde_kl(x))

left, right = x[x < 0], x[x >= 0]
print(f"终局左峰: {len(left)} 个粒子, 均值={left.mean():+.4f}, 标准差={left.std(ddof=1):.4f}（真值 -2, 0.5）")
print(f"终局右峰: {len(right)} 个粒子, 均值={right.mean():+.4f}, 标准差={right.std(ddof=1):.4f}（真值 +2, 0.8）")
traj = np.array(traj)                   # 形状 (301, 40)

# ----------------------------------------------------------------------
# 第 3 部分：配图
# 左：两粒子固定在 -1/+1 时，速度场 phi(x) 随位置 x 的分解
# 右：40 粒子轨迹（细线）+ KDE-KL 演化（粗黑线，右轴）
# ----------------------------------------------------------------------
grid = np.linspace(-3, 3, 601)
k_grid = np.exp(-(grid[:, None] - x_two[None, :]) ** 2 / (2 * h_two ** 2))  # k(x_j, x)
drive_field = (k_grid * score_two[None, :]).mean(axis=1)
repel_field = ((grid[:, None] - x_two[None, :]) / h_two ** 2 * k_grid).mean(axis=1)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.plot(grid, drive_field, "--", label="driving term")
ax.plot(grid, repel_field, ":", label="repulsive term")
ax.plot(grid, drive_field + repel_field, "-", lw=2, label="total phi(x)")
ax.axhline(0, color="gray", lw=0.8)
ax.plot(x_two, phi_two, "ro", ms=7, label="particles at -1, +1")
for xi, pi_ in zip(x_two, phi_two):
    ax.annotate(f"{pi_:+.3f}", (xi, pi_), textcoords="offset points",
                xytext=(0, 10), ha="center", fontsize=9)
ax.set_xlabel("position x")
ax.set_ylabel("velocity phi(x)")
ax.set_title("(a) Two-particle velocity field decomposition")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
iters = np.arange(traj.shape[0])
for j in range(n):
    ax.plot(iters, traj[:, j], lw=0.6, alpha=0.45,
            color="tab:blue" if traj[-1, j] < 0 else "tab:orange")
ax.axhline(-2, color="gray", ls="--", lw=0.8)
ax.axhline(2, color="gray", ls="--", lw=0.8)
ax.set_xlabel("iteration")
ax.set_ylabel("particle position")
ax.set_title("(b) 40-particle trajectories and KDE-KL")
ax2 = ax.twinx()
ax2.plot(np.arange(0, 301, 5), kl_hist, "k-", lw=2, label="KDE-KL")
ax2.set_ylabel("KDE approx. KL[q||p]")
ax.grid(alpha=0.3)

fig.tight_layout()
out = "/home/hatch/workspace/knowledge-notes/assets/svgd-variational.svg"
fig.savefig(out, format="svg")
print(f"\nfigure saved: {out}")

# ===== 第二部分 阳高: yanggao_weights_examples.py =====
# -*- coding: utf-8 -*-
"""
阳高重-磁-MT 交叉梯度联合反演：权重公式数值验算
对应深化补充稿《阳高权重公式与交叉梯度物理含义》。
运行：python3 yanggao_weights_examples.py
所有参数凡原文未报告者（如 beta、z0、式16 的缩放因子）均在此声明为示意取值。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- 1. 深度权重 式5 / 式6 ----------
# 原文未报告 beta 与 z0；示意取重力常用 beta=2、z0=0.25 km，H=10 km（阳高反演深度）
beta, z0, H = 2.0, 0.25, 10.0
z_tab = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 4.75, 6.0, 8.0, 9.5])
w5 = 1.0 / (z_tab + z0) ** (beta / 2)                      # 式5
w6 = w5 / (H - z_tab - z0) ** (beta / 2)                  # 式6
print("=== 1. 深度权重（beta=2, z0=0.25 km, H=10 km，示意取值）===")
print(" z(km)    w5       w5^2      w6        w6^2")
for zi, a, b in zip(z_tab, w5, w6):
    print(f"{zi:6.2f} {a:9.4f} {a*a:9.4f} {b:10.5f} {b*b:10.6f}")
# 式6 惩罚最轻深度：对 log w6 求导为零 -> z* = H/2 - z0
z_star = H / 2 - z0
print(f"式6 最轻惩罚深度 z* = H/2 - z0 = {z_star:.2f} km")
# 核衰减对照：点源重力核 1/z^2，z=0.5 与 z=2 之比
print(f"核 1/z^2 在 z=0.5 与 z=2 之比 = {(1/0.5**2)/(1/2.0**2):.1f} 倍；"
      f"w5^2 在两深度之比 = {(1/(0.5+z0)**beta)/(1/(2.0+z0)**beta):.2f} 倍")

# ---------- 2. 灵敏度权重 式4 ----------
# 玩具核：3 个地表测点 x=-1,0,1 km；3 个单元 x=0，深度 0.5/2/4 km
# 重力垂向核（点质量）a_ij = z_j / ((x_i-x_j)^2 + z_j^2)^(3/2)
xs = np.array([-1.0, 0.0, 1.0])
cells = [(0.0, 0.5), (0.0, 2.0), (0.0, 4.0)]
A = np.array([[zj / ((xi - xj) ** 2 + zj ** 2) ** 1.5 for (xj, zj) in cells]
              for xi in xs])
col_sq = np.sum(A ** 2, axis=0)          # (A^T A)_jj = sum_i A_ij^2
print("\n=== 2. 灵敏度权重（式4 玩具核）===")
print("A =\n", np.round(A, 4))
for (xj, zj), cs in zip(cells, col_sq):
    print(f"单元深度 {zj:.1f} km: (A^T A)_jj = {cs:.5f}, "
          f"开方权重 = {np.sqrt(cs):.4f}, 列范数 = {np.linalg.norm(A[:, cells.index((xj,zj))]):.4f}")

# ---------- 3. IRLS 权重：式8 形式 vs 式11 形式 ----------
e8 = 1e-4                                # 式8 的 e（阈值 sqrt(e)=0.01）
m_tab = np.array([0.0, 0.01, 0.1, 1.0])
w2_eq8 = e8 / (m_tab ** 2 + e8) ** 2    # w^2 = f'(m)/(2m), f=m^2/(m^2+e)
# 式11 对角项 2e^2/(m^2+e^2)^2：若取 e=0.01，则 e^2=1e-4 与式8 阈值一致
e11 = 0.01
diag_eq11 = 2 * e11 ** 2 / (m_tab ** 2 + e11 ** 2) ** 2
print("\n=== 3. IRLS 权重表 ===")
print("  m      式8型 w^2=e/(m^2+e)^2    式11型 2e^2/(m^2+e^2)^2 (e=0.01)")
for mi, a, b in zip(m_tab, w2_eq8, diag_eq11):
    print(f"{mi:6.2f}   {a:14.4f}          {b:14.4f}")
print(f"若把式8 的 e=1e-4 字面代入式11，m=0 处对角项 = "
      f"{2*e8**2/(0+e8**2)**2:.3e}（阈值变成 1e-4，与式8 不一致）")

# ---------- 4. W_m 乘积顺序不对易（式12）----------
S = np.array([[2.0, 0.5], [0.5, 1.0]])   # 结构算子示意（含非对角耦合）
Wz = np.diag([1.0, 0.1])                 # 深度权重：深部单元惩罚轻
m_vec = np.array([1.0, 1.0])
p1 = np.linalg.norm(S @ Wz @ m_vec) ** 2
p2 = np.linalg.norm(Wz @ S @ m_vec) ** 2
print("\n=== 4. 式12 顺序不对易 ===")
print(f"||W_L02 W_z m||^2 = {p1:.4f}（原文顺序：先深度缩放，再结构惩罚）")
print(f"||W_z W_L02 m||^2 = {p2:.4f}（交换顺序，结果不同）")

# ---------- 5. 自适应 lambda / eta（式16）一例 ----------
Wd_d_sq = 6400.0     # ||W_d d||^2 示意：6400 个归一化数据、残差量级约 1
Wm_m_sq = 128.0      # ||W_m m||^2 示意
Bm_sq = 32.0         # ||B m||^2 示意
alpha_s, beta_s = 0.1, 0.05   # 式16 缩放因子，原文未报告，示意取值
lam = alpha_s * Wd_d_sq / Wm_m_sq
eta = beta_s * Wd_d_sq / Bm_sq
print("\n=== 5. 自适应参数（式16）示意一例 ===")
print(f"lambda = {alpha_s} * {Wd_d_sq:.0f} / {Wm_m_sq:.0f} = {lam:.2f}；"
      f"验算 lambda*||W_m m||^2 = {lam*Wm_m_sq:.0f} = alpha*||W_d d||^2 = {alpha_s*Wd_d_sq:.0f}")
print(f"eta    = {beta_s} * {Wd_d_sq:.0f} / {Bm_sq:.0f} = {eta:.2f}；"
      f"验算 eta*||B m||^2 = {eta*Bm_sq:.0f} = beta*||W_d d||^2 = {beta_s*Wd_d_sq:.0f}")

# ---------- 6. 交叉梯度惩罚：夹角与模长 ----------
print("\n=== 6. 交叉梯度惩罚 |t|^2 = |g1|^2 |g2|^2 sin^2(theta) ===")
for g1n, g2n in [(1.0, 1.0), (2.0, 0.5), (10.0, 0.5)]:
    row = [g1n**2 * g2n**2 * np.sin(np.deg2rad(t))**2
           for t in (0, 15, 30, 45, 90)]
    print(f"|g1|={g1n:5.1f}, |g2|={g2n:.1f}: theta=0/15/30/45/90 度惩罚 = "
          + ", ".join(f"{v:.4f}" for v in row))
# 投影几何一例：g2 沿 x 轴，g1 与之成 45 度
g1 = np.array([1.0, 1.0]); g2 = np.array([1.0, 0.0])
tz = g1[0] * g2[1] - g1[1] * g2[0]
grad_g1 = 2 * (np.dot(g2, g2) * g1 - np.dot(g1, g2) * g2)
print(f"g1=(1,1), g2=(1,0): t_z={tz:.1f}, |t|^2={tz**2:.1f}; "
      f"d|t|^2/dg1 = ({grad_g1[0]:.1f}, {grad_g1[1]:.1f})"
      f"（纯垂直于 g2 的分量）")

# ---------- 配图 1：权重曲线 ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
zz = np.linspace(0, 9.6, 400)
axes[0].plot(1/(zz+z0)**(beta/2), zz, label="eq.5  w(z)")
axes[0].plot(1/(zz+z0)**beta, zz, "--", label="eq.5  w(z)$^2$ (penalty)")
w6_curve = 1/(zz+z0)**(beta/2) / (H-zz-z0)**(beta/2)
axes[0].plot(w6_curve/w6_curve.max()*2, zz, label="eq.6  w(z) (rescaled)")
axes[0].axhline(z_star, color="gray", lw=0.8, ls=":")
axes[0].annotate(f"lightest at z*={z_star:.2f} km", (0.05, z_star+0.3), fontsize=8)
axes[0].invert_yaxis(); axes[0].set_xlabel("weight"); axes[0].set_ylabel("depth z (km)")
axes[0].set_title("Depth weights (beta=2, z0=0.25, H=10)"); axes[0].legend(fontsize=8)
axes[0].set_xlim(0, 4.2)
mm = np.logspace(-4, 0.5, 400)
axes[1].loglog(mm, e8/(mm**2+e8)**2, label="eq.8 form  e/(m$^2$+e)$^2$")
axes[1].loglog(mm, 2*e11**2/(mm**2+e11**2)**2, "--",
               label="eq.11 form  2e$^2$/(m$^2$+e$^2$)$^2$")
axes[1].axvline(0.01, color="gray", lw=0.8, ls=":")
axes[1].annotate("threshold |m|=0.01", (0.012, 1e2), fontsize=8)
axes[1].set_xlabel("|m| (model value)"); axes[1].set_ylabel("IRLS weight (penalty coefficient)")
axes[1].set_title("L0 IRLS weights: big |m| -> light penalty"); axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("/home/hatch/workspace/knowledge-notes/assets/yanggao-weights.svg")
print("\nfigure saved: yanggao-weights.svg")

# ---------- 配图 2：交叉梯度几何 ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
ax = axes[0]
for vec, lab, col in [(g2, "g2 = grad m2", "tab:blue"),
                      (g1, "g1 = grad m1", "tab:red")]:
    ax.annotate("", xy=vec, xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=col, lw=2))
    ax.text(vec[0]*1.05, vec[1]*1.05+0.05, lab, color=col, fontsize=9)
# g1 在 g2 方向的投影与垂直分量
proj = np.dot(g1, g2)/np.dot(g2, g2)*g2
ax.plot([proj[0], g1[0]], [proj[1], g1[1]], "k--", lw=1.2)
ax.annotate("perpendicular part\n(penalized, gradient pushes it out)",
            xy=(1.02, 0.5), fontsize=8)
th = np.linspace(0, np.pi/4, 50)
ax.plot(0.45*np.cos(th), 0.45*np.sin(th), "gray")
ax.text(0.5, 0.12, "theta", fontsize=9)
ax.set_xlim(-0.2, 1.6); ax.set_ylim(-0.2, 1.5); ax.set_aspect("equal")
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.set_title("Cross-gradient geometry: only direction mismatch counts")
ax.grid(alpha=0.3)
theta = np.linspace(0, 180, 361)
for g1n, g2n, lab in [(1, 1, "|g1|=|g2|=1"), (2, 0.5, "|g1|=2, |g2|=0.5"),
                      (10, 0.5, "|g1|=10, |g2|=0.5 (x25)")]:
    axes[1].plot(theta, g1n**2*g2n**2*np.sin(np.deg2rad(theta))**2, label=lab)
axes[1].set_xlabel("angle between gradients theta (deg)")
axes[1].set_ylabel("|t|^2 penalty (per cell)")
axes[1].set_title("Penalty = |g1|^2 |g2|^2 sin^2(theta)")
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig("/home/hatch/workspace/knowledge-notes/assets/cross-gradient-geometry.svg")
print("figure saved: cross-gradient-geometry.svg")
