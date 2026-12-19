# 奇异值分解（SVD）：主方向、拉伸倍数与低秩近似

> 一句话：**任意矩阵的作用都可以拆成「换一组输入坐标轴 → 沿各轴拉伸 → 换到输出坐标轴」**，即 $\mathbf A=\mathbf U\boldsymbol\Sigma\mathbf V^{\mathrm T}$。$\mathbf V$ 的列是输入主方向，$\boldsymbol\Sigma$ 的对角元（奇异值）是各方向的拉伸倍数，$\mathbf U$ 的列是拉伸后指向的输出主方向。
>
> 本章按初学者路线展开：一个 $2\times2$ 玩具矩阵贯穿全程，每一步先说清在干什么，再推公式，再代数字核对。全部代码在 [svd_examples.py](../examples/svd_examples.py)（只依赖 numpy 与 matplotlib，中文注释），运行 `python svd_examples.py` 会打印正文全部数值并重新生成本章 4 张图到 `assets/`。

## 初学者路线与符号表

SVD 要回答的问题是：矩阵 $\mathbf A$ 把输入向量 $\mathbf x$ 变成 $\mathbf A\mathbf x$，在这个变换里，**哪些输入方向被拉伸得最厉害、拉伸多少倍、拉伸后指向哪里？** 答案就是三组量：输入主方向 $\mathbf v_i$、拉伸倍数（奇异值）$\sigma_i$、输出主方向 $\mathbf u_i$，核心关系只有一条：

$$
\boxed{\;\mathbf A\mathbf v_i=\sigma_i\mathbf u_i\;}
$$

阅读顺序：第 1 节找被拉伸最厉害的方向（为什么会出现 $\mathbf A^{\mathrm T}\mathbf A$ 和特征值问题），第 2 节由 $\mathbf v_i$ 求 $\mathbf u_i$ 并组装分解，第 3 节用三步读法看任意向量如何被变换，第 4 节讲秩 1 层叠加、截断与能量，第 5 节把 SVD 用到快照矩阵上（这就是 POD，也是 NI-RB 代理模型的核心一步），最后是代码讲解与练习。

| 符号 | 含义 | 维度/形状 |
|---|---|---|
| $\mathbf A$ | 要分解的矩阵 | $m\times n$ |
| $\mathbf x$ | 输入向量 | $n\times1$ |
| $\mathbf A\mathbf x$ | 输出向量 | $m\times1$ |
| $\mathbf v_i$ | 第 $i$ 个输入主方向（右奇异向量） | $n\times1$，长度 1 |
| $\mathbf u_i$ | 第 $i$ 个输出主方向（左奇异向量） | $m\times1$，长度 1 |
| $\sigma_i$ | 第 $i$ 个奇异值，沿 $\mathbf v_i$ 的拉伸倍数 | 标量，$\sigma_1\ge\sigma_2\ge\cdots\ge0$ |
| $\mathbf U,\mathbf V$ | 列分别是 $\mathbf u_i$、$\mathbf v_i$ 的矩阵 | $m\times m$，$n\times n$，列正交归一 |
| $\boldsymbol\Sigma$ | 对角元为 $\sigma_i$ 的矩阵 | $m\times n$ |
| $\|\mathbf x\|$ | 向量长度 $\sqrt{x_1^2+\cdots+x_n^2}$ | 标量 |
| $\mathbf v_i^{\mathrm T}\mathbf x$ | 内积，$\mathbf x$ 在 $\mathbf v_i$ 方向上的坐标 | 标量 |
| $\|\mathbf A\|_F$ | Frobenius 范数，所有元素平方和的平方根 | 标量 |

「正交归一」指一组向量两两垂直且长度都是 1。分量形式里，等式左边出现的指标叫**自由指标**，只在求和号里出现、被加掉的指标叫**哑指标**；例如 $A_{pq}=\sum_i\sigma_i u_{pi}v_{qi}$ 中 $p,q$ 是自由指标，$i$ 是哑指标。

贯穿全程的玩具例子是

$$
\mathbf A=\begin{pmatrix}3&4\\-0.8&0.6\end{pmatrix}.
$$

它的答案先剧透：$\mathbf v_1=(3/5,\,4/5)^{\mathrm T}$，$\mathbf v_2=(-4/5,\,3/5)^{\mathrm T}$，$\sigma_1=5$，$\sigma_2=1$，$\mathbf u_1=(1,0)^{\mathrm T}$，$\mathbf u_2=(0,1)^{\mathrm T}$。验算 $\mathbf A\mathbf v_1=(3\cdot0.6+4\cdot0.8,\;-0.8\cdot0.6+0.6\cdot0.8)^{\mathrm T}=(5,0)^{\mathrm T}=5\mathbf u_1$，$\mathbf A\mathbf v_2=(0,1)^{\mathrm T}=1\mathbf u_2$。下面假装不知道答案，把它们一步步求回来。

## 1 找被拉伸最厉害的方向：为什么出现 $\mathbf A^{\mathrm T}\mathbf A$

输入 $\mathbf x$ 被拉伸的倍数是 $\|\mathbf A\mathbf x\|/\|\mathbf x\|$。固定 $\|\mathbf x\|=1$，找让 $\|\mathbf A\mathbf x\|$ 最大的 $\mathbf x$。先把长度平方展开，注意标量的转置等于自身：

$$
\|\mathbf A\mathbf x\|^2=(\mathbf A\mathbf x)^{\mathrm T}(\mathbf A\mathbf x)=\mathbf x^{\mathrm T}\mathbf A^{\mathrm T}\mathbf A\mathbf x.
$$

记 $\mathbf B=\mathbf A^{\mathrm T}\mathbf A$（$n\times n$）。它有两个关键性质：对称，$\mathbf B^{\mathrm T}=(\mathbf A^{\mathrm T}\mathbf A)^{\mathrm T}=\mathbf A^{\mathrm T}\mathbf A=\mathbf B$；半正定，$\mathbf x^{\mathrm T}\mathbf B\mathbf x=\|\mathbf A\mathbf x\|^2\ge0$ 对一切 $\mathbf x$ 成立。

现在求极值：最大化 $f(\mathbf x)=\mathbf x^{\mathrm T}\mathbf B\mathbf x$，约束 $g(\mathbf x)=\mathbf x^{\mathrm T}\mathbf x=1$。拉格朗日函数 $L=\mathbf x^{\mathrm T}\mathbf B\mathbf x-\lambda(\mathbf x^{\mathrm T}\mathbf x-1)$。这里需要 $\mathbf x^{\mathrm T}\mathbf B\mathbf x$ 对 $\mathbf x$ 的梯度。写成分量形式 $f=\sum_{p,q}B_{pq}x_px_q$，对 $x_k$ 求导：$x_k$ 在求和中出现两次（$p=k$ 和 $q=k$），得 $\partial f/\partial x_k=\sum_q B_{kq}x_q+\sum_p B_{pk}x_p$。由对称性 $B_{pk}=B_{kp}$，两项相等，所以梯度是 $2\mathbf B\mathbf x$。同理约束的梯度是 $2\mathbf x$。令 $\nabla L=\mathbf 0$：

$$
2\mathbf B\mathbf x-2\lambda\mathbf x=\mathbf 0
\quad\Longrightarrow\quad
\boxed{\;\mathbf A^{\mathrm T}\mathbf A\,\mathbf v=\lambda\mathbf v\;}
$$

也就是说，最优方向 $\mathbf v$ 是 $\mathbf B$ 的特征向量。把等式左乘 $\mathbf v^{\mathrm T}$ 并用 $\|\mathbf v\|=1$，得 $\lambda=\mathbf v^{\mathrm T}\mathbf B\mathbf v=\|\mathbf A\mathbf v\|^2$。所以特征值 $\lambda$ 是「拉伸倍数的平方」，奇异值 $\sigma=\sqrt{\lambda}$，这就是开方号的来历。对称矩阵的谱定理保证 $\mathbf B$ 有一整组正交归一特征向量 $\mathbf v_1,\dots,\mathbf v_n$，特征值 $\lambda_1\ge\cdots\ge\lambda_n\ge0$（非负来自半正定），于是我们一次得到全部输入主方向和奇异值。

代入玩具数字：

$$
\mathbf B=\mathbf A^{\mathrm T}\mathbf A=
\begin{pmatrix}3&-0.8\\4&0.6\end{pmatrix}
\begin{pmatrix}3&4\\-0.8&0.6\end{pmatrix}
=\begin{pmatrix}9.64&11.52\\11.52&16.36\end{pmatrix}.
$$

$2\times2$ 矩阵的特征方程是 $\lambda^2-(\text{迹})\lambda+\det=0$，迹 $=9.64+16.36=26$，行列式 $=9.64\times16.36-11.52^2=25$，故 $\lambda^2-26\lambda+25=0$，解得 $\lambda_1=25,\ \lambda_2=1$，即 $\sigma_1=5,\ \sigma_2=1$。再求 $\mathbf v_1$：$(\mathbf B-25\mathbf I)\mathbf v=\mathbf 0$ 的第一行是 $-15.36\,x+11.52\,y=0$，即 $y=4x/3$，归一化得 $\mathbf v_1=(3/5,4/5)^{\mathrm T}$；$\mathbf v_2$ 与之垂直，取 $(-4/5,3/5)^{\mathrm T}$。和剧透一致。

## 2 由 $\mathbf v_i$ 求 $\mathbf u_i$，并组装分解

定义 $\mathbf u_i=\mathbf A\mathbf v_i/\sigma_i$（$\sigma_i>0$ 时）。它自动是单位向量，因为 $\|\mathbf A\mathbf v_i\|=\sigma_i$；而且不同 $\mathbf u_i$ 互相垂直：

$$
\mathbf u_i^{\mathrm T}\mathbf u_j
=\frac{\mathbf v_i^{\mathrm T}\mathbf A^{\mathrm T}\mathbf A\mathbf v_j}{\sigma_i\sigma_j}
=\frac{\lambda_j\,\mathbf v_i^{\mathrm T}\mathbf v_j}{\sigma_i\sigma_j}
=\delta_{ij},
$$

中间用了 $\mathbf B\mathbf v_j=\lambda_j\mathbf v_j$ 和 $\mathbf v_i\perp\mathbf v_j$（$\delta_{ij}$ 在 $i=j$ 时为 1、否则为 0）。玩具例子：$\mathbf u_1=\mathbf A\mathbf v_1/5=(1,0)^{\mathrm T}$，$\mathbf u_2=\mathbf A\mathbf v_2/1=(0,1)^{\mathrm T}$。

把 $\mathbf v_i$ 按列排成 $\mathbf V$、$\mathbf u_i$ 按列排成 $\mathbf U$、$\sigma_i$ 放到对角线上成 $\boldsymbol\Sigma$。关系 $\mathbf A\mathbf v_i=\sigma_i\mathbf u_i$ 逐列写就是 $\mathbf A\mathbf V=\mathbf U\boldsymbol\Sigma$；$\mathbf V$ 正交归一意味着 $\mathbf V^{-1}=\mathbf V^{\mathrm T}$，右乘 $\mathbf V^{\mathrm T}$ 得

$$
\boxed{\;\mathbf A=\mathbf U\boldsymbol\Sigma\mathbf V^{\mathrm T}\;}
$$

维度检查：$\mathbf U$ 是 $m\times m$，$\boldsymbol\Sigma$ 是 $m\times n$（长方形时多出的行列全是 0），$\mathbf V^{\mathrm T}$ 是 $n\times n$，乘积是 $m\times n$，与 $\mathbf A$ 一致。实际计算常用经济型 SVD：只保留 $\min(m,n)$ 列。$\sigma_i=0$ 的方向满足 $\mathbf A\mathbf v_i=\mathbf 0$，即输入沿该方向的信息被 $\mathbf A$ 完全抹掉，这正是零空间。复矩阵（如 MT 复阻抗）时把转置换成共轭转置，$\mathbf A=\mathbf U\boldsymbol\Sigma\mathbf V^{\mathrm H}$，推导完全平行。

几何图像是：单位圆（所有长度为 1 的输入）被 $\mathbf A$ 映成椭圆，半轴长 $=\sigma_i$，半轴方向 $=\mathbf u_i$，圆上的 $\mathbf v_i$ 恰好映到半轴端点。图 1 是玩具矩阵的这个画面，左图红、绿箭头是 $\mathbf v_1,\mathbf v_2$，右图是它们被拉伸 5 倍、1 倍后的样子。

![图 1：单位圆被 A 映成椭圆，半轴长是奇异值、半轴方向是 u_i](../assets/svd-circle-ellipse.svg)

## 3 三步读法：任意向量如何被变换

把 $\mathbf x$ 按 $\mathbf v_i$ 展开：$\mathbf x=\sum_i(\mathbf v_i^{\mathrm T}\mathbf x)\mathbf v_i$，逐项作用 $\mathbf A$ 并用 $\mathbf A\mathbf v_i=\sigma_i\mathbf u_i$，得

$$
\mathbf A\mathbf x=\sum_i\sigma_i(\mathbf v_i^{\mathrm T}\mathbf x)\,\mathbf u_i.
$$

这就是三步读法：$\mathbf V^{\mathrm T}\mathbf x$ 换坐标（读出每个方向上的分量），$\boldsymbol\Sigma$ 逐坐标拉伸，$\mathbf U$ 用输出方向拼回。取 $\mathbf x=(1,1)^{\mathrm T}$ 手算：坐标 $c_1=\mathbf v_1^{\mathrm T}\mathbf x=0.6+0.8=1.4$，$c_2=\mathbf v_2^{\mathrm T}\mathbf x=-0.8+0.6=-0.2$；拉伸后 $(7,-0.2)$；用 $\mathbf u_1,\mathbf u_2$ 拼回得 $(7,-0.2)^{\mathrm T}$。直接算 $\mathbf A\mathbf x=(3+4,\;-0.8+0.6)^{\mathrm T}=(7,-0.2)^{\mathrm T}$，一致。图 2 画了这三步。

![图 2：三步读法，x=(1,1) 经换坐标、拉伸、拼回得到 Ax=(7,-0.2)](../assets/svd-three-steps.svg)

## 4 秩 1 层叠加、截断与能量

把分解按项展开（分量形式 $A_{pq}=\sum_i\sigma_i u_{pi}v_{qi}$）：

$$
\mathbf A=\sum_i\sigma_i\mathbf u_i\mathbf v_i^{\mathrm T}
=5\begin{pmatrix}0.6&0.8\\0&0\end{pmatrix}
+1\begin{pmatrix}0&0\\-0.8&0.6\end{pmatrix}
=\begin{pmatrix}3&4\\0&0\end{pmatrix}
+\begin{pmatrix}0&0\\-0.8&0.6\end{pmatrix}.
$$

每一项是秩 1 矩阵，$\mathbf A$ 是这些「层」按 $\sigma_i$ 从大到小叠起来的。只保留前 $r$ 层得截断近似 $\mathbf A_r$。误差由被丢掉的奇异值完全决定：因为正交变换不改变 Frobenius 范数，$\|\mathbf A\|_F^2=\sum_i\sigma_i^2$，$\|\mathbf A-\mathbf A_r\|_F=\sqrt{\sum_{i>r}\sigma_i^2}$。所以 $\sigma_i^2$ 是第 $i$ 层的「能量」。玩具例子中第一层能量占比 $25/26\approx96.2\%$，秩 1 近似的误差恰为 $\sigma_2=1$。Eckart–Young 定理进一步保证：$\mathbf A_r$ 是所有秩不超过 $r$ 的矩阵里误差最小的——截断 SVD 是最优低秩近似，这不是经验技巧，是定理。图 3 把 $\mathbf A=\mathbf A_1+\text{残差}$ 画成热力图，格中是数值。

![图 3：A 分解为秩 1 层与残差](../assets/svd-rank1-layers.svg)

一个直接推论是解方程 $\mathbf A\mathbf x=\mathbf b$ 的公式：$\mathbf x=\sum_i(\mathbf u_i^{\mathrm T}\mathbf b/\sigma_i)\mathbf v_i$。小 $\sigma_i$ 会把 $\mathbf b$ 中的噪声放大 $1/\sigma_i$ 倍，这正是病态问题不稳定的来源；截断小奇异值（截断 SVD 正则化）就是大地电磁反演里一类正则化的数学根源。

## 5 快照矩阵与 POD：把 SVD 用到很多条曲线上

把 $M$ 条长度 $N_x$ 的曲线（比如 NI-RB 里不同电导率参数下的 MT 响应）按列排成快照矩阵 $\mathbf S\in\mathbb R^{N_x\times M}$，对它做 SVD：$\mathbf U$ 的列是模板曲线（POD 基），$\sigma_i$ 是模板重要性，$\boldsymbol\Sigma_r\mathbf V_r^{\mathrm T}$ 的每一列是对应快照在模板下的系数。截断到 $r$ 个模板，就是用 $r$ 条模板曲线近似全部 $M$ 条快照：

$$
\mathbf S\approx\mathbf U_r\boldsymbol\Sigma_r\mathbf V_r^{\mathrm T}
=\underbrace{\mathbf U_r}_{\text{模板 }\boldsymbol\Psi}\;
\underbrace{\boldsymbol\Sigma_r\mathbf V_r^{\mathrm T}}_{\text{系数矩阵}}.
$$

配套代码用 3 个已知模板（一个峰、一个台阶、一个衰减振荡）合成 $60\times40$ 快照矩阵并加小噪声，实测奇异值前几个是 $67.65,\ 45.93,\ 9.62,\ 0.262,\ 0.244,\dots$——第 3 个之后陡降到噪声水平，说明数据里确实只有 3 个真实成分。相对重构误差：$r=1$ 时 $57.0\%$，$r=2$ 时 $11.7\%$，$r=3$ 时 $1.11\%$，$r=5$ 时 $1.02\%$（多保留的只是噪声）。图 4 左边是一条快照曲线与各阶重构，右边是奇异值衰减与累计能量。

![图 4：快照 POD 重构与奇异值衰减](../assets/svd-snapshot-pod.svg)

这也是截断 SVD 去噪的原理与边界：信号集中在大奇异值、噪声摊在小奇异值时有效；两者重叠时截断会误删信号。奇异值衰减越快，低秩近似越准；衰减慢则截断必然丢信息，没有免费午餐。实际做 POD 前通常先减去快照均值，否则第一个模板会被均值曲线占掉。

## 6 代码讲解

完整代码在 [svd_examples.py](../examples/svd_examples.py)，带中文注释，运行后打印正文全部数值并生成 4 张图。核心只有几行，逐行说明：

```python
B = A.T @ A                        # 第 1 步：构造 B，@ 是矩阵乘法，.T 是转置
lam, V_eig = np.linalg.eigh(B)     # 对称矩阵特征分解，特征值从小到大
U_np, s_np, Vt_np = np.linalg.svd(A)   # 一步到位：返回 U、奇异值向量 s、V 的转置
A1 = sigma[0] * np.outer(u1, v1)   # np.outer(a, b) 就是 a b^T，秩 1 层
S_r = U_s[:, :r] @ np.diag(s_s[:r]) @ Vt_s[:r, :]  # 截断重构：只取前 r 项
```

两个初学者常踩的点脚本里都演示了：一是 `np.linalg.svd` 返回的是 $\mathbf V^{\mathrm T}$ 不是 $\mathbf V$，行才是 $\mathbf v_i$；二是符号不唯一，numpy 给出的 $\mathbf u_1,\mathbf v_1$ 与手算同时差一个负号，乘积 $\sigma_1\mathbf u_1\mathbf v_1^{\mathrm T}$ 不变，这是正常的，不是算错。`full_matrices=False` 是经济型 SVD，快照矩阵 $60\times40$ 时 $\mathbf U$ 只返回 $60\times40$ 而不是 $60\times60$。

## 7 练习与小结

动手练习（改脚本参数即可）：

1. 把 $\mathbf A$ 改成 $\begin{pmatrix}1&2\\3&4\end{pmatrix}$，先手算 $\mathbf B=\mathbf A^{\mathrm T}\mathbf A$ 的特征值预测 $\sigma_1,\sigma_2$，再运行脚本对照；观察椭圆的长短半轴比。
2. 把第 5 步噪声幅度 $0.02$ 改成 $0.2$，看奇异值衰减的「悬崖」如何被噪声填平，$r=3$ 的重构误差变成多少。
3. 取一个秩 1 矩阵 $\mathbf A=\mathbf p\mathbf q^{\mathrm T}$（任选 $\mathbf p,\mathbf q$），预测它的奇异值有几个非零、$\mathbf v_1,\mathbf u_1$ 分别与 $\mathbf q,\mathbf p$ 是什么关系，再运行验证。

小结：SVD 把任意矩阵拆成输入主方向 $\mathbf v_i$（$\mathbf A^{\mathrm T}\mathbf A$ 的特征向量）、拉伸倍数 $\sigma_i$（特征值的平方根）、输出主方向 $\mathbf u_i=\mathbf A\mathbf v_i/\sigma_i$；$\mathbf A=\sum_i\sigma_i\mathbf u_i\mathbf v_i^{\mathrm T}$ 是按重要性排序的秩 1 层叠加，截断到前 $r$ 层是最优秩 $r$ 近似，误差由被丢掉的奇异值决定。快照矩阵的截断 SVD 就是 POD：$\mathbf U$ 的列是模板，$\boldsymbol\Sigma_r\mathbf V_r^{\mathrm T}$ 是系数——这正是 NI-RB 代理模型把整条 MT 响应曲线压成少数模板加系数的那一步。
