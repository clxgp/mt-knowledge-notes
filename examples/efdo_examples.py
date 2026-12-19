# -*- coding: utf-8 -*-
"""
EFDO 跨维贝叶斯反演一章的配套实操代码。

运行方式：在 knowledge-notes 目录下执行
    python examples/efdo_examples.py
依赖：只用 numpy 和 matplotlib（不需要 scipy）。
每个例子是一个函数，main() 依次运行、打印结果，并把图保存到 ../assets/。
所有随机数都固定种子，所以每次运行结果完全一致，可以和笔记里的数字逐个对照。
"""

from pathlib import Path  # 用来定位 assets 文件夹，不依赖当前工作目录

import matplotlib

matplotlib.use("Agg")  # 无显示器环境也能画图：直接把图写成 PNG 文件
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation  # Delaunay 三角剖分与线性插值

# 图保存到本脚本上一级目录的 assets/ 文件夹（即 knowledge-notes/assets/）
ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(exist_ok=True)  # 文件夹不存在就创建，已存在也不报错


def example_deeponet_inner_product():
    """例子 (a)：DeepONet 的内积组合，逐分量看 branch 与 trunk 如何拼出一个数。"""
    print("=" * 60)
    print("例子 (a) DeepONet 内积组合")
    # branch 网输出：编码“输入函数”（这里假装是电阻率模型），长度 p=3
    b = np.array([0.5, -1.0, 2.0])
    # trunk 网输出：编码“查询位置/频率”，长度必须和 b 一样
    t = np.array([3.0, 0.2, 0.1])
    # 逐分量乘积：第 k 个模板的“权重 b_k”乘“模板在查询点的值 t_k”
    products = b * t
    print("branch 输出 b =", b)
    print("trunk  输出 t =", t)
    print("逐分量乘积 b_k * t_k =", products)  # 应为 [1.5, -0.2, 0.2]
    # 内积就是把逐分量乘积加起来，得到该查询点的一个标量预测
    print("内积 sum(b_k * t_k) =", products.sum())  # 应为 1.5
    # np.dot 做的是同一件事，验证两种写法一致
    print("np.dot(b, t) =", np.dot(b, t))
    # EFDO 里还多一步逐元素融合：频率特征逐分量调制电阻率特征
    a = np.array([1.0, 2.0, 3.0])        # 电阻率特征（示意）
    freq_feat = np.array([0.5, 0.5, 2.0])  # 频率特征（示意）
    print("逐元素融合 a * freq_feat =", a * freq_feat)  # 应为 [0.5, 1.0, 6.0]


def example_spectral_convolution():
    """例子 (b)：4 点信号的谱卷积，和笔记手算 (0.75, 1.75, 1.75, 0.75) 对照。"""
    print("=" * 60)
    print("例子 (b) 4 点谱卷积")
    v = np.array([1.0, 2.0, 3.0, 4.0])  # 输入信号：4 个空间采样点
    # 实信号傅里叶变换：4 个实数 -> 3 个复数（共轭对称性省掉一半）
    V = np.fft.rfft(v)
    print("输入信号 v =", v)
    print("rfft(v) =", V)  # 应为 [10, -2+2j, -2]
    # 可学习谱乘子（这里手工指定）：直流乘 0.5，一阶模态乘 0.5j（旋转相位），高频截断为 0
    multiplier = np.array([0.5, 0.5j, 0.0])
    V_filtered = V * multiplier  # 频域里逐模态相乘，这就是“谱卷积”的全部动作
    print("谱乘子 =", multiplier)
    print("乘子作用后 =", V_filtered)  # 应为 [5, -1-1j, 0]
    # 逆变换回空间域，n=4 告诉它原信号长度
    v_out = np.fft.irfft(V_filtered, n=4)
    print("irfft 结果 =", v_out)  # 应为 [0.75, 1.75, 1.75, 0.75]，与手算一致

    # 画图：左图信号变换前后，右图各模态幅值变换前后
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].plot(v, "o-", label="input v")
    axes[0].plot(v_out, "s-", label="after spectral conv")
    axes[0].set_xlabel("sample index")
    axes[0].set_ylabel("value")
    axes[0].set_title("signal before / after")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    modes = np.arange(3)  # 模态编号 0=直流，1=一阶，2=最高频
    width = 0.35
    axes[1].bar(modes - width / 2, np.abs(V), width, label="|V| before")
    axes[1].bar(modes + width / 2, np.abs(V_filtered), width, label="|V| after")
    axes[1].set_xlabel("Fourier mode")
    axes[1].set_ylabel("amplitude")
    axes[1].set_title("mode amplitudes")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ASSETS / "efdo-spectral-convolution.svg", dpi=150)
    plt.close(fig)
    print("图已保存: assets/efdo-spectral-convolution.svg")


def example_barycentric_and_delaunay():
    """例子 (c)：重心坐标解线性方程组 + Delaunay 三角剖分插值成电阻率图。"""
    print("=" * 60)
    print("例子 (c) 重心坐标与 Delaunay 插值")
    # --- 先做笔记里的手算例子：解线性方程组求重心权重 ---
    # 三角形三个顶点坐标（列向量形式便于组装矩阵）
    vertices = np.array([[0.0, 10.0, 0.0],   # 三个顶点的 y 坐标
                         [0.0, 0.0, 10.0]])  # 三个顶点的 z 坐标
    point = np.array([2.0, 3.0])  # 待插值点 (y, z) = (2, 3)
    # 方程组：w1*顶点1 + w2*顶点2 + w3*顶点3 = 待插值点，且 w1+w2+w3 = 1
    A = np.vstack([vertices, np.ones(3)])       # 3x3 系数矩阵
    rhs = np.append(point, 1.0)                  # 右端项 [2, 3, 1]
    w = np.linalg.solve(A, rhs)                  # 解线性方程组
    print("重心权重 w =", w)  # 应为 [0.5, 0.2, 0.3]
    log_rho_nodes = np.array([1.0, 2.0, 3.0])    # 三个顶点的 log10 电阻率
    log_rho = w @ log_rho_nodes                  # 加权平均就是插值结果
    print("插值 log10(rho) =", log_rho)          # 应为 1.8
    print("插值 rho =", 10 ** log_rho, "ohm-m")  # 应约为 63.1

    # --- 再做二维 Delaunay 例子：随机节点 -> 三角剖分 -> 细网格电阻率图 ---
    rng = np.random.default_rng(20261219)  # 固定种子，结果可复现
    n_nodes = 40                            # 节点个数（真实反演里这个数本身是未知数）
    y = rng.uniform(-4800, 4800, n_nodes)   # 节点水平位置（米），与论文合成算例同范围
    z = rng.uniform(0, 6000, n_nodes)       # 节点深度（米），z 向下为正
    # 给每个节点赋 log10 电阻率：背景 2（100 ohm-m）+ 一个深部低阻异常（高斯隆起取负）
    log_rho_true = 2.0 - 1.2 * np.exp(-(((y - 500) / 1500) ** 2 + ((z - 3000) / 1200) ** 2))
    log_rho_nodes2 = log_rho_true + rng.normal(0, 0.05, n_nodes)  # 加一点小扰动模拟节点值不精确
    y_km, z_km = y / 1000, z / 1000  # 画图和剖分统一用千米，避免单位混杂
    triang = Triangulation(y_km, z_km)  # Delaunay 三角剖分：自动连成不重叠的三角形
    print("节点数 =", n_nodes, "三角形数 =", len(triang.triangles))
    # 在细网格上做分片线性插值（三角形内就是上面的重心加权平均）
    yg = np.linspace(-4.8, 4.8, 200)   # 千米
    zg = np.linspace(0, 6.0, 160)      # 千米
    Y, Z = np.meshgrid(yg, zg)
    interp = LinearTriInterpolator(triang, log_rho_nodes2)
    LOG_RHO = interp(Y, Z)  # 凸包外为 nan（没有三角形覆盖的地方无法插值）

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    # rasterized=True：色块层存为位图嵌入 SVG，避免矢量多边形让文件过大
    mesh = ax.pcolormesh(Y, Z, LOG_RHO, shading="auto", cmap="viridis_r", rasterized=True)
    ax.triplot(triang, color="white", lw=0.4, alpha=0.5)  # 画出三角形边，看节点疏密
    ax.plot(y_km, z_km, "ko", ms=3)                       # 黑点是节点位置
    ax.set_xlabel("y (km)")
    ax.set_ylabel("depth z (km)")
    ax.invert_yaxis()  # 深度向下，符合地质剖面习惯
    ax.set_title("Delaunay interpolation of log10 resistivity")
    fig.colorbar(mesh, ax=ax, label="log10(rho / ohm-m)")
    fig.tight_layout()
    fig.savefig(ASSETS / "efdo-delaunay-resistivity.svg", dpi=150)
    plt.close(fig)
    print("图已保存: assets/efdo-delaunay-resistivity.svg")


def example_birth_acceptance():
    """例子 (d)：birth 接受率 alpha = min(1, exp(-DeltaPhi)) 随拟合变化的数值与曲线。"""
    print("=" * 60)
    print("例子 (d) birth 接受率")
    # DeltaPhi = Phi' - Phi：负数表示新模型拟合更好，正数表示更差
    for dphi in [-5.0, -2.0, 0.0, 2.0, 5.0]:
        alpha = min(1.0, np.exp(-dphi))  # 接受概率公式
        print(f"DeltaPhi = {dphi:+.1f}  ->  alpha = {alpha:.4f}")
    # 画整条曲线：横轴 DeltaPhi，纵轴接受概率
    dphi_grid = np.linspace(-6, 6, 241)
    alpha_grid = np.minimum(1.0, np.exp(-dphi_grid))
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(dphi_grid, alpha_grid, lw=2)
    ax.axvline(0, color="gray", ls="--", lw=1)  # DeltaPhi=0 是分界线
    ax.set_xlabel("DeltaPhi = Phi_new - Phi_old")
    ax.set_ylabel("acceptance probability alpha")
    ax.set_title("birth acceptance: alpha = min(1, exp(-DeltaPhi))")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ASSETS / "efdo-birth-acceptance.svg", dpi=150)
    plt.close(fig)
    print("图已保存: assets/efdo-birth-acceptance.svg")


def example_toy_transdimensional_sampler():
    """例子 (e)：极简 1D 跨维玩具采样。

    模型：k 个节点 (位置 c_i, 值 v_i)，节点间线性插值（1D 版 Delaunay 插值）。
    数据：一条带高斯隆起的合成曲线 + 高斯噪声。
    采样：birth / death / move / change 四种提议，接受率只剩似然比
    （先验比与提议比抵消，推导见笔记第 5 节）。
    """
    print("=" * 60)
    print("例子 (e) 1D 跨维玩具采样")
    rng = np.random.default_rng(42)  # 固定种子

    # --- 合成数据 ---
    x_data = np.linspace(0.05, 0.95, 25)                    # 25 个观测点
    true_curve = lambda x: 1.0 + 1.5 * np.exp(-((x - 0.65) / 0.08) ** 2)  # 真模型：背景 1 + 隆起
    sigma = 0.05                                            # 已知噪声标准差
    d_obs = true_curve(x_data) + rng.normal(0, sigma, len(x_data))  # 加噪声得到观测

    # --- 先验设定 ---
    k_min, k_max = 2, 12      # 节点数范围
    v_min, v_max = 0.0, 3.0   # 节点值范围（对应论文的电阻率范围）

    def predict(c, v, x):
        """节点模型在 x 处的预测：先按位置排序，再线性插值（区间外取端点值）。"""
        order = np.argsort(c)                 # 节点无序，插值前先排序
        return np.interp(x, c[order], v[order])

    def phi(c, v):
        """数据拟合泛函 Phi = 0.5 * sum(((d - f)/sigma)^2)，越小拟合越好。"""
        resid = (d_obs - predict(c, v, x_data)) / sigma  # 标准化残差
        return 0.5 * np.sum(resid ** 2)

    # --- 初始模型：3 个节点 ---
    c = np.array([0.1, 0.5, 0.9])   # 节点位置
    v = np.array([1.0, 1.2, 1.0])   # 节点值
    phi_cur = phi(c, v)
    print("初始 k =", len(c), "初始 Phi =", round(phi_cur, 2))

    # --- RJMCMC 主循环 ---
    n_iter, burn_in, thin = 60000, 10000, 5  # 总步数、预热步数、抽稀间隔
    x_grid = np.linspace(0, 1, 101)          # 统计后验用的固定网格
    samples_on_grid = []                     # 保存每个样本在固定网格上的曲线
    k_samples = []                           # 保存每个样本的节点数
    accept_counts = {"birth": 0, "death": 0, "move": 0, "change": 0}   # 各移动接受次数
    propose_counts = {"birth": 0, "death": 0, "move": 0, "change": 0}  # 各移动提议次数

    for it in range(n_iter):
        k = len(c)
        move = rng.choice(["birth", "death", "move", "change"])  # 四种移动等概率
        propose_counts[move] += 1
        c_new, v_new = c.copy(), v.copy()  # 先复制当前模型，在副本上提议
        valid = True                       # 提议是否合法（越界则直接拒绝）
        if move == "birth":
            if k >= k_max:
                valid = False              # 已达节点上限，不能再加
            else:
                # 新节点位置和值都从先验抽——这正是先验比与提议比抵消的前提
                c_new = np.append(c, rng.uniform(0, 1))
                v_new = np.append(v, rng.uniform(v_min, v_max))
        elif move == "death":
            if k <= k_min:
                valid = False              # 已达节点下限，不能再删
            else:
                idx = rng.integers(k)      # 等概率随机删一个节点
                c_new = np.delete(c, idx)
                v_new = np.delete(v, idx)
        elif move == "move":
            idx = rng.integers(k)                       # 随机挑一个节点挪位置
            c_new[idx] = c[idx] + rng.normal(0, 0.05)   # 对称高斯提议
            if not (0.0 <= c_new[idx] <= 1.0):
                valid = False                           # 挪出定义域，先验为零
        else:  # change
            idx = rng.integers(k)                       # 随机挑一个节点改值
            v_new[idx] = v[idx] + rng.normal(0, 0.15)   # 对称高斯提议
            if not (v_min <= v_new[idx] <= v_max):
                valid = False                           # 超出先验范围
        if valid:
            phi_new = phi(c_new, v_new)
            # 接受概率：四种移动在这里都化简为 min(1, exp(-(Phi_new - Phi_cur)))
            alpha = min(1.0, np.exp(-(phi_new - phi_cur)))
            if rng.uniform() < alpha:      # 抛一枚概率为 alpha 的硬币决定接受与否
                c, v, phi_cur = c_new, v_new, phi_new  # 接受：更新当前模型
                accept_counts[move] += 1
        # 预热期后每 thin 步保存一个样本（抽稀减小样本间相关性）
        if it >= burn_in and it % thin == 0:
            samples_on_grid.append(predict(c, v, x_grid))
            k_samples.append(len(c))

    samples_on_grid = np.array(samples_on_grid)  # 形状 (样本数, 101)
    k_samples = np.array(k_samples)
    print("保存样本数 =", len(k_samples))
    for move in ["birth", "death", "move", "change"]:
        rate = accept_counts[move] / propose_counts[move]
        print(f"{move} 接受率 = {accept_counts[move]}/{propose_counts[move]} = {rate:.3f}")
    # k 的后验分布：数一数每个 k 出现了多少次
    ks, counts = np.unique(k_samples, return_counts=True)
    print("k 后验分布（k: 占比）:", {int(kk): round(float(cc / len(k_samples)), 3)
                                     for kk, cc in zip(ks, counts)})
    print("k 后验均值 =", round(float(k_samples.mean()), 2))
    # 后验均值与标准差带：逐网格点对样本求平均和标准差
    post_mean = samples_on_grid.mean(axis=0)
    post_std = samples_on_grid.std(axis=0)
    i_peak = np.argmax(post_mean)  # 后验均值峰值位置
    print(f"后验均值峰值 = {post_mean[i_peak]:.3f}，出现在 x = {x_grid[i_peak]:.2f}"
          f"（真峰值 2.5 在 x = 0.65）")
    print(f"x=0.65 处后验均值 = {post_mean[65]:.3f}，标准差 = {post_std[65]:.3f}")
    print(f"x=0.20 处后验均值 = {post_mean[20]:.3f}，标准差 = {post_std[20]:.3f}")

    # --- 画图：左图后验带，右图 k 的后验直方图 ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0),
                             gridspec_kw={"width_ratios": [2, 1]})
    axes[0].fill_between(x_grid, post_mean - 2 * post_std, post_mean + 2 * post_std,
                         alpha=0.3, label="posterior mean +/- 2 std")
    axes[0].plot(x_grid, post_mean, lw=2, label="posterior mean")
    axes[0].plot(x_grid, true_curve(x_grid), "--", lw=1.5, label="true curve")
    axes[0].plot(x_data, d_obs, "ko", ms=4, label="observed data")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("value")
    axes[0].set_title("1D trans-dimensional toy: posterior band")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].bar(ks, counts / len(k_samples), width=0.8)
    axes[1].set_xlabel("number of nodes k")
    axes[1].set_ylabel("posterior probability")
    axes[1].set_title("posterior of k")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ASSETS / "efdo-toy-posterior.svg", dpi=150)
    plt.close(fig)
    print("图已保存: assets/efdo-toy-posterior.svg")


def main():
    """依次运行全部例子。"""
    example_deeponet_inner_product()
    example_spectral_convolution()
    example_barycentric_and_delaunay()
    example_birth_acceptance()
    example_toy_transdimensional_sampler()
    print("=" * 60)
    print("全部例子运行完毕，图保存在 assets/ 下。")


if __name__ == "__main__":
    main()
