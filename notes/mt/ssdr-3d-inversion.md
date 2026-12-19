# 解空间降维（SSDR）三维大地电磁反演：数学原理与手算

> 本章对象是 Hu et al.（*Geophysics* 2025，90(3): E91–E104，DOI [10.1190/geo2024-0252.1](https://doi.org/10.1190/geo2024-0252.1)）的 *3D inversion algorithm of magnetotelluric data based on the solution space dimensionality reduction technique*。一句话：**模型网格不变、反演参数不变，只把正演电场未知数的一部分隐藏起来，用插值关系表示，让每一次线性方程求解变小**。本章按初学者路线扩写：每个公式先逐个解释符号，再给分量（求和）形式与维度核对，最后配可运行代码和图。全部代码在 [ssdr_examples.py](../examples/ssdr_examples.py)（只依赖 numpy 与 matplotlib），图在 `assets/` 目录下。

## 初学者路线与符号表

### 阅读顺序与前置知识

只需要三样前置知识：**线性方程组**（会解 $K\mathbf e=\mathbf b$ 这种未知数排成向量的方程）、**矩阵乘法**（知道 $(AB)_{ij}=\sum_kA_{ik}B_{kj}$，即行乘列求和）、**导数**（知道偏导数 $\partial f/\partial m_j$ 是“只动第 $j$ 个变量、其余固定”时的变化率）。旋度、有限元这些概念在用到时现场解释，不要求预先会。

建议顺序：先读「一句话主线」拿到全局图景，再按 1→5 节顺序读；每节末尾的「代码实操」建议亲手运行一遍，改一个数字再看输出变化。第 6、7 节是结果与批判性阅读，可以最后看。

全章反复出现一个动作：**把矩阵公式翻译成分量求和形式**。约定：等式左边出现的指标叫**自由指标**（决定这是哪一行/哪一个分量），只在求和号里出现、被加掉的指标叫**哑指标**。例如 $y_i=\sum_jA_{ij}x_j$ 中 $i$ 是自由指标，$j$ 是哑指标。维度核对就是检查：自由指标的取值范围是否与左边向量的长度一致。

### 符号表

| 符号 | 含义 | 维度/形状 | 单位或类型 |
|---|---|---|---|
| $\mathbf E,\mathbf H$ | 电场、磁场（空间函数） | 三维向量场 | V/m、A/m |
| $\sigma$，$\rho=1/\sigma$ | 电导率、电阻率 | 空间函数/逐单元标量 | S/m、$\Omega\cdot$m |
| $\omega=2\pi f$，$\mu_0$ | 角频率、真空磁导率 | 标量 | rad/s、H/m |
| $i$ | 虚数单位，$i^2=-1$ | 标量 | 复数 |
| $\mathbf N_j(\mathbf x)$ | 第 $j$ 条棱边的基函数 | 向量场 | 无量纲形状函数 |
| $e_j$，$\mathbf e$ | 棱边电场自由度及其全体 | $\mathbf e\in\mathbb C^{N_L}$ | V/m 量级 |
| $N_L$，$N_{L0}$ | 原始、降维后自由度个数 | 整数，$N_{L0}\le N_L$ | 计数 |
| $K$，$\mathbf b$ | 正演系数矩阵、右端项 | $K\in\mathbb C^{N_L\times N_L}$，$\mathbf b\in\mathbb C^{N_L}$ | 复数 |
| $S$，$M_\sigma$ | 旋度刚度矩阵、电导率质量矩阵 | 实对称 $N_L\times N_L$ | 实数 |
| $\mathbf Z$ | 阻抗张量 | $2\times2$ 复矩阵 | $\Omega$ |
| $D$，$\mathbf u$ | 插值矩阵、保留电场 | $D\in\mathbb R^{N_L\times N_{L0}}$，$\mathbf u\in\mathbb C^{N_{L0}}$ | 实矩阵、复向量 |
| $A=D^TKD$，$\mathbf y=D^T\mathbf b$ | 降维后的系统矩阵与右端 | $A\in\mathbb C^{N_{L0}\times N_{L0}}$ | 复数 |
| $A_r,A_i$ | $A$ 的实部、虚部矩阵 | 实对称 $N_{L0}\times N_{L0}$ | 实数 |
| $\mathbf m$，$\mathbf m_{\mathrm{ref}}$ | 模型参数、参考模型 | $\mathbb R^{N_m}$ | 常用 $\log_{10}\rho$ |
| $F(\mathbf m)$，$\mathbf d_{\mathrm{obs}}$ | 正演响应、观测数据 | $\mathbb R^{N_d}$（实部虚部展开后） | 阻抗分量 |
| $J$ | 灵敏度（雅可比）矩阵 $\partial F/\partial\mathbf m$ | $N_d\times N_m$ | 响应/参数 |
| $\Phi,\phi_d,\phi_m$ | 总目标、数据项、模型项 | 标量 | 无量纲 |
| $\lambda$ | 正则化权重 | 标量 | 无量纲 |
| $\mathbf g$，$H$ | 梯度、Gauss–Newton 近似 Hessian | $\mathbb R^{N_m}$，$N_m\times N_m$ | — |
| $W_d,W_m$ | 数据权重、模型光滑算子 | 对角/差分矩阵 | — |
| $\delta\mathbf m$ | 一步模型增量 | $\mathbb R^{N_m}$ | 与 $\mathbf m$ 同 |
| $\mathbf p$，$\mathbf q$ | 参数空间方向、数据空间向量 | $\mathbb R^{N_m}$，$\mathbb R^{N_d}$ | — |

## 一句话主线

$$
\boxed{\;\mathbf e\approx D\mathbf u,\qquad D^TK D\,\mathbf u=D^T\mathbf b\;}
$$

原来的大型稀疏系统 $K\mathbf e=\mathbf b$ 被限制在一个由插值矩阵 $D$ 张成的子空间里求解。Gauss–Newton 反演中反复出现的正演与伪正演系统，全部走这条降维通道，再用多右端直接—迭代混合求解器（MDIHS）求解。

维度核对（先养成习惯）：$D$ 是 $N_L\times N_{L0}$，$\mathbf u$ 长 $N_{L0}$，所以 $D\mathbf u$ 长 $N_L$，与 $\mathbf e$ 一致；$D^T$ 是 $N_{L0}\times N_L$，$D^TKD$ 是 $(N_{L0}\times N_L)(N_L\times N_L)(N_L\times N_{L0})=N_{L0}\times N_{L0}$ 的方阵，$D^T\mathbf b$ 长 $N_{L0}$，方程两边同为 $N_{L0}$ 维，成立。

先分清三个“维数”，这是本章最容易混的地方：

- **模型维数**：地下电阻率单元个数，反演参数 $\mathbf m$ 的长度，SSDR 不动它；
- **解空间维数**：棱边电场自由度个数 $N_L$，SSDR 把它降到 $N_{L0}\le N_L$；
- **数据维数**：测点数 $\times$ 频率数 $\times$ 阻抗分量数，SSDR 也不动它。

所以 SSDR 不是模型压缩（如小波域反演），也不是数据空间反演，它是**场量求解空间的压缩**。

## 1 物理层：从 Maxwell 方程到 $K\mathbf e=\mathbf b$

### 1.1 旋度—旋度方程

取时间因子 $e^{i\omega t}$（意思是所有场量都随时间按 $e^{i\omega t}$ 振荡，求解时只求复振幅，时间导数 $\partial/\partial t$ 变成乘 $i\omega$），忽略位移电流，Maxwell 方程化为

$$
\nabla\times\mathbf E=-i\omega\mu_0\mathbf H,\qquad
\nabla\times\mathbf H=\sigma\mathbf E.
$$

符号逐个读：$\nabla\times$ 是旋度，度量场在一点附近的“打转”程度；第一式是法拉第定律（磁场变化感生电场），第二式是安培定律的传导版（电流 $\sigma\mathbf E$ 产生磁场）。对第一式取旋度并代入第二式：

$$
\nabla\times\nabla\times\mathbf E
=-i\omega\mu_0\nabla\times\mathbf H
=-i\omega\mu_0\sigma\mathbf E,
$$

把右边移到左边，即原文式（1）：

$$
\nabla\times\nabla\times\mathbf E+i\omega\mu_0\sigma\mathbf E=\mathbf 0.
$$

读法：左边第一项是电场的空间弯曲（感应），第二项是传导损耗；$\omega$ 越大、$\sigma$ 越大，损耗项越强，场衰减越快——这就是趋肤效应在方程里的位置。注意方程里已经没有 $\mathbf H$：先只解 $\mathbf E$，之后用 $\mathbf H=(\nabla\times\mathbf E)/(-i\omega\mu_0)$ 恢复磁场。

### 1.2 Galerkin 弱形式：积分分部从哪里来

直接解上面的微分方程很难，因为它要求 $\mathbf E$ 二阶可微。有限元的办法是先把它改写成**弱形式**：任取一个检验函数 $\mathbf v$（先把它理解成“权重函数”），方程两边与 $\mathbf v$ 做内积、在全域 $\Omega$ 上积分：

$$
\int_\Omega\mathbf v\cdot(\nabla\times\nabla\times\mathbf E)\,d\Omega
+i\omega\mu_0\int_\Omega\sigma\,\mathbf v\cdot\mathbf E\,d\Omega=0.
$$

第一项用恒等式 $\nabla\cdot(\mathbf v\times\nabla\times\mathbf E)=(\nabla\times\mathbf v)\cdot(\nabla\times\mathbf E)-\mathbf v\cdot(\nabla\times\nabla\times\mathbf E)$ 做积分分部（散度定理）：

$$
\int_\Omega\mathbf v\cdot(\nabla\times\nabla\times\mathbf E)\,d\Omega
=\int_\Omega(\nabla\times\mathbf v)\cdot(\nabla\times\mathbf E)\,d\Omega
-\int_{\partial\Omega}\big[\mathbf v\times(\nabla\times\mathbf E)\big]\cdot\mathbf n\,dS.
$$

边界积分项由边界条件处理（给定切向电场或磁场时它变成已知量，移到右端形成 $\mathbf b$）。于是弱形式是：求 $\mathbf E$，使对一切检验函数 $\mathbf v$ 都有

$$
\int_\Omega(\nabla\times\mathbf v)\cdot(\nabla\times\mathbf E)\,d\Omega
+i\omega\mu_0\int_\Omega\sigma\,\mathbf v\cdot\mathbf E\,d\Omega
=\text{边界项}.
$$

为什么要这一步？两个好处：其一，导数从 $\mathbf E$ 身上分了一半给 $\mathbf v$，$\mathbf E$ 只需一阶可微，分片多项式就能表示；其二，左边对 $\mathbf v$ 和 $\mathbf E$ 是对称的双线性形式，离散后得到的矩阵 $K$ 对称——后面 SSDR 的投影 $D^TKD$ 也因此保持对称。

### 1.3 棱边有限元离散

研究区用六面体网格剖分，电场用棱边基函数展开：

$$
\mathbf E_h(\mathbf x)=\sum_{j=1}^{N_L}e_j\mathbf N_j(\mathbf x),
$$

$e_j$ 是第 $j$ 条棱边上的电场自由度（未知数），$\mathbf N_j$ 是只在该棱边附近非零的已知形状函数，$N_L$ 是棱边总数。求和指标 $j$ 是哑指标：把 $N_L$ 个基函数按系数 $e_j$ 加起来拼出全场。Galerkin 法就是让检验函数也取自同一组基函数，即依次取 $\mathbf v=\mathbf N_i$（$i=1,\dots,N_L$），代入弱形式，得到 $N_L$ 个方程。写成分量形式，第 $i$ 个方程是

$$
\sum_{j=1}^{N_L}\Big[\int_\Omega(\nabla\times\mathbf N_i)\cdot(\nabla\times\mathbf N_j)\,d\Omega
+i\omega\mu_0\int_\Omega\sigma\,\mathbf N_i\cdot\mathbf N_j\,d\Omega\Big]e_j=b_i,
$$

自由指标 $i$ 决定这是第几行，哑指标 $j$ 在求和中被加掉。把方括号里的量记为 $K_{ij}$，全体方程就是原文式（2）：

$$
K\mathbf e=\mathbf b,\qquad K\in\mathbb C^{N_L\times N_L}.
$$

把 $K$ 拆开看结构最清楚：

$$
K=S+i\omega\mu_0M_\sigma,
$$

$$
S_{ij}=\int_\Omega(\nabla\times\mathbf N_i)\cdot(\nabla\times\mathbf N_j)\,d\Omega,\qquad
(M_\sigma)_{ij}=\int_\Omega\sigma\,\mathbf N_i\cdot\mathbf N_j\,d\Omega.
$$

- $S$ 是旋度—旋度刚度矩阵，只由网格几何决定，对称半正定；
- $M_\sigma$ 是电导率加权质量矩阵，地下模型 $\mathbf m$ 通过 $\sigma$ 进入这里，对称正定（$\sigma>0$ 时）；
- $\mathbf b$ 由边界条件形成，两种极化对应两个右端项；
- 频率 $\omega$ 只出现在虚部系数 $i\omega\mu_0$ 上。

因为 $\mathbf N_i$ 只在第 $i$ 条棱边附近非零，只有相邻棱边的 $K_{ij}$ 非零，所以 $K$ 是稀疏矩阵——这是后面一切快速求解的前提。

### 1.4 从场量到阻抗：$2\times2$ 矩阵求逆的显式公式

求出 $\mathbf e$ 后，在测点插值得到两种极化（上标 $(1),(2)$）下的 $E_x,E_y,H_x,H_y$，阻抗张量 $\mathbf Z$ 由

$$
\begin{bmatrix}E_x^{(1)}&E_x^{(2)}\\E_y^{(1)}&E_y^{(2)}\end{bmatrix}
=
\begin{bmatrix}Z_{xx}&Z_{xy}\\Z_{yx}&Z_{yy}\end{bmatrix}
\begin{bmatrix}H_x^{(1)}&H_x^{(2)}\\H_y^{(1)}&H_y^{(2)}\end{bmatrix}
$$

定义。记电场矩阵为 $\mathcal E$、磁场矩阵为 $\mathcal H$，则 $\mathcal E=\mathbf Z\mathcal H$，右乘 $\mathcal H^{-1}$ 得 $\mathbf Z=\mathcal E\mathcal H^{-1}$。$2\times2$ 矩阵求逆有显式公式：对 $\mathcal H=\begin{bmatrix}h_{11}&h_{12}\\h_{21}&h_{22}\end{bmatrix}$，

$$
\mathcal H^{-1}=\frac{1}{\det\mathcal H}
\begin{bmatrix}h_{22}&-h_{12}\\-h_{21}&h_{11}\end{bmatrix},\qquad
\det\mathcal H=h_{11}h_{22}-h_{12}h_{21}.
$$

口诀：主对角交换、副对角变号、除以行列式。于是每个阻抗分量都是四个场量的分式，例如

$$
Z_{xy}=\frac{E_x^{(2)}H_x^{(1)}-E_x^{(1)}H_x^{(2)}}{H_x^{(1)}H_y^{(2)}-H_x^{(2)}H_y^{(1)}}.
$$

分母 $\det\mathcal H$ 接近零意味着两种极化的磁场几乎线性相关，阻抗估计会放大噪声——这正是实际处理中要选极化方向、做稳健估计的原因。把所有测点、频率、阻抗分量排成向量，就是正演算子 $F(\mathbf m)$。

**计算贵在哪里？** 不是组装一次 $K$，而是反演每迭代一次、每个频率、每种极化都要解一次这种大型稀疏复系统；算灵敏度时还要解同规模的伪正演系统（见第 5 节）。SSDR 加速的正是这一串重复求解。

### 1.5 代码实操：一维玩具系统长什么样

三维 $K$ 没法在纸上看，但一维扩散型系统结构相同：三对角刚度部分加电导率质量项。脚本 `build_1d_system` 构造 $n=41$ 的版本，后面例子 (c)(d) 都用它：

```python
def build_1d_system(n=41, c=2.0):
    # K = 三对角(-1, 2, -1) + c*I：前半像刚度矩阵 S，后半像电导率质量项
    main = (2.0 + c) * np.ones(n)        # 主对角：每个节点与自身的耦合
    off = -1.0 * np.ones(n - 1)          # 次对角：相邻节点的耦合（稀疏性来源）
    K = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
    x = np.linspace(0, 1, n)             # 41 个等距节点
    b = np.sin(np.pi * x) + 0.5 * np.sin(3 * np.pi * x)  # 光滑源项，类比边界右端
    return x, K, b
```

看输出理解什么：$K$ 只有三条对角线非零，这就是“稀疏”的具体样子；三维棱边系统的 $K$ 也是这样，只有相邻棱边之间有非零元。SSDR 降维后 $A=D^TKD$ 仍然稀疏，只是规模变小。

## 2 SSDR：保留电场与隐藏电场

### 2.1 插值关系

SSDR 把棱边电场分成两类：

- **保留电场** $\mathbf u$：真正进入线性系统求解的自由度；
- **隐藏电场**：不独立求解，由邻近保留电场插值得到。

网格单元本身不合并。以 $y$ 方向电场为例，原文图 2 中 $e_{y2}$ 被隐藏、$e_{y1}$ 与 $e_{y3}$ 被保留，原文式（3）：

$$
e_{y2}=a_1e_{y1}+a_3e_{y3},\qquad
a_1=\frac{dx_2}{dx_1+dx_2},\quad
a_3=\frac{dx_1}{dx_1+dx_2},
$$

$dx_1,dx_2$ 是相邻单元在 $x$ 方向的边长，即隐藏点到左、右保留点的距离。为什么权重这样写？线性插值的定义是：隐藏点的值应落在左右两点连线上。设隐藏点相对位置 $t=dx_1/(dx_1+dx_2)$（$t=0$ 在左点，$t=1$ 在右点），连线上的值是 $(1-t)e_{y1}+te_{y3}$，展开 $1-t=dx_2/(dx_1+dx_2)=a_1$、$t=a_3$，正是上式。两个权重之和恒为 1，这是“加权平均”的标志。

手算：设 $dx_1=1$、$dx_2=3$，即隐藏点距左点 1、距右点 3；若 $e_{y1}=2$、$e_{y3}=6$，线性插值应为

$$
e_{y2}=2+\frac{1}{1+3}(6-2)=3.
$$

用原文权重：$a_1=3/4$、$a_3=1/4$，$0.75\times2+0.25\times6=3$，一致。**离谁近，谁的权重就大**，所以权重分子是对方一侧的距离。

![插值示意：左图隐藏点落在两保留点连线上，右图左右权重随相对位置线性变化](../assets/ssdr-interpolation.svg)

图 1：左图为本例数值（隐藏点 $x=1$ 处 $e_{y2}=3$）；右图说明相对位置 $t$ 从 0 到 1 时左权重 $a_1=1-t$ 线性减小、右权重 $a_3=t$ 线性增大，圆点是本例 $t=0.25$ 处。

再往外一层，原文式（4）把 $e_{y3}$ 本身也写成更远保留点的插值，相当于连续两次“抽稀”：

$$
e_{y3}=a_1e_{y1}+a_5e_{y5}.
$$

抽稀越狠，自由度越少，插值误差越大，这是 SSDR 的核心权衡（2.5 节用代码量化）。

#### 代码实操 (a)：插值权重

```python
dx1, dx2 = 1.0, 3.0          # 隐藏点到左、右保留点的距离
e1, e3 = 2.0, 6.0            # 左、右保留点的电场值
a1 = dx2 / (dx1 + dx2)       # 左点权重：分子是对方一侧的距离 dx2
a3 = dx1 / (dx1 + dx2)       # 右点权重：分子是对方一侧的距离 dx1
e2 = a1 * e1 + a3 * e3       # 隐藏点的值 = 两个保留值的加权平均
print(f"a1={a1:.4f}, a3={a3:.4f}, a1+a3={a1 + a3:.4f}")
print(f"e2 = {a1:.2f}*{e1} + {a3:.2f}*{e3} = {e2:.4f}")
```

真实运行输出：

```text
a1=0.7500, a3=0.2500, a1+a3=1.0000
e2 = 0.75*2.0 + 0.25*6.0 = 3.0000
```

看输出理解什么：权重和为 1，保证常数场插值后还是常数（若 $e_{y1}=e_{y3}=c$，则 $e_{y2}=c$）；隐藏点离左点近，所以结果 3 更靠近左值 2 而不是中点 4。可以把 `dx1` 改成 3、`dx2` 改成 1 再运行，结果应变成 5。

### 2.2 插值矩阵 $D$ 的构造算法

把所有保留—隐藏关系堆成矩阵：

$$
\mathbf e\approx D\mathbf u,\qquad
D\in\mathbb R^{N_L\times N_{L0}},\quad N_{L0}\le N_L.
$$

分量形式是 $e_i=\sum_{j=1}^{N_{L0}}D_{ij}u_j$：自由指标 $i$ 是原始棱边编号，哑指标 $j$ 是保留自由度编号。$D$ 逐行构造的规则只有两条：

1. **保留行**：若第 $i$ 条棱边被保留、对应保留自由度编号为 $j$，则 $D_{ij}=1$，该行其余元素为 0（单位行，自己就是自己）；
2. **隐藏行**：若第 $i$ 条棱边被隐藏、由保留自由度 $j_1,j_3$ 插值，则 $D_{ij_1}=a_1$、$D_{ij_3}=a_3$，该行其余元素为 0。

所以 $D$ 每行至多两个非零元，是实矩阵且非常稀疏；每行元素之和为 1（保留行是 1，隐藏行是 $a_1+a_3=1$）。$D$ 的列也有意义：第 $j$ 列表示“第 $j$ 个保留自由度取 1、其余取 0 时，插值恢复出的全场形状”，即降维子空间的一组基向量。

一维版构造代码（脚本 `build_interp_matrix`）把逐行规则写成了循环：

```python
def build_interp_matrix(n, stride):
    # 每 stride 个节点保留 1 个；返回插值矩阵 D 和保留节点下标
    kept = list(range(0, n, stride))     # 保留下标：0, stride, 2*stride, ...
    if kept[-1] != n - 1:
        kept.append(n - 1)               # 末尾节点必须保留，否则没有右邻居
    kept = np.array(kept)
    col_of = {idx: j for j, idx in enumerate(kept)}  # 节点下标 -> D 的列号
    D = np.zeros((n, len(kept)))
    for i in range(n):                   # 逐行填 D：第 i 行说明 e_i 怎么由 u 拼出
        if i in col_of:
            D[i, col_of[i]] = 1.0        # 保留行：单位行
        else:
            left = kept[kept < i][-1]    # 左边最近的保留节点
            right = kept[kept > i][0]    # 右边最近的保留节点
            w_right = (i - left) / (right - left)  # 离右点越近，右权重越大
            D[i, col_of[left]] = 1.0 - w_right
            D[i, col_of[right]] = w_right
    return D, kept
```

看代码理解什么：三维 SSDR 的 $D$ 构造逻辑与此相同，只是“左右邻居”换成网格中同方向相邻的保留棱边、距离换成单元边长。

### 2.3 Galerkin 投影与残差正交性

代入原系统得原文式（5）：$KD\mathbf u=\mathbf b$。但这有 $N_L$ 个方程、只有 $N_{L0}$ 个未知数，一般无精确解——就像用 2 个旋钮去满足 3 个条件，通常做不到。原文式（6）左乘 $D^T$：

$$
A\mathbf u=\mathbf y,\qquad A=D^TKD,\quad \mathbf y=D^T\mathbf b.
$$

**为什么左乘 $D^T$？** 这是 Galerkin 投影，和 1.2 节弱形式是同一个思想：不要求每个方程都精确满足，只要求残差 $\mathbf r=\mathbf b-KD\mathbf u$ 与保留子空间中的每个向量正交。证明只有一步：降维方程 $D^TKD\mathbf u=D^T\mathbf b$ 移项即

$$
D^T(\mathbf b-KD\mathbf u)=\mathbf 0.
$$

写成分量形式：第 $j$ 行是 $\sum_{i=1}^{N_L}D_{ij}r_i=0$（自由指标 $j$，哑指标 $i$），即残差与 $D$ 的第 $j$ 列内积为零，对每个保留自由度都成立。几何意义：$D$ 的列张成降维子空间 $\operatorname{Range}(D)$，残差垂直于这个子空间。换句话说，在子空间能表达的所有场里，$D\mathbf u$ 是使残差“在子空间方向上无分量”的那个——误差被全部推到子空间之外的方向，而那些方向正是插值表达不了的场弯曲部分。这也解释了 2.4 节手算中误差为何集中在隐藏分量上。

维度核对：$D^T$ 是 $N_{L0}\times N_L$，$K$ 是 $N_L\times N_L$，$D$ 是 $N_L\times N_{L0}$，故 $A$ 是 $N_{L0}\times N_{L0}$，系统变小了。注意 $A$ 仍对称：$A^T=(D^TKD)^T=D^TK^TD=D^TKD=A$（用了 $K$ 对称），对称性在投影下保持。

与 NI-RB 一章对照：POD 降阶也是把解限制在低维子空间 $\bar{\mathbf f}+\boldsymbol\Psi\mathbf a$ 里，区别只在基的来源——POD 的 $\boldsymbol\Psi$ 由快照 SVD 学出来，SSDR 的 $D$ 由几何插值手工构造，不需要训练样本，但也只适用于场变化平缓的区域。

### 2.4 手算例子：$3\times3$ 变 $2\times2$

设三条棱边中中间一条被隐藏，权重同 2.1 节例子：

$$
D=\begin{bmatrix}1&0\\0.75&0.25\\0&1\end{bmatrix},\qquad
K=\begin{bmatrix}4&-1&0\\-1&4&-1\\0&-1&4\end{bmatrix}.
$$

先算 $KD$（$K$ 的列按 $D$ 的权重组合；分量上 $(KD)_{ij}=\sum_kK_{ik}D_{kj}$，哑指标 $k$）：

$$
KD=\begin{bmatrix}3.25&-0.25\\2&0\\-0.75&3.75\end{bmatrix},
$$

再左乘 $D^T$（$A_{ij}=\sum_kD_{ki}(KD)_{kj}$，相当于 $KD$ 的行按 $D$ 权重组合）：

$$
A=D^TKD=\begin{bmatrix}4.75&-0.25\\-0.25&3.75\end{bmatrix}.
$$

若 $\mathbf b=(2,1,0)^\top$，则 $\mathbf y=D^T\mathbf b=(2.75,\,0.25)^\top$，解得 $\mathbf u\approx(0.585,\,0.106)^\top$，恢复全场

$$
\mathbf e_{\mathrm{SSDR}}=D\mathbf u\approx(0.585,\,0.465,\,0.106)^\top,
$$

而原系统精确解为 $(0.607,\,0.429,\,0.107)^\top$。误差主要出现在被隐藏的中间分量上：真实场在该点偏离了两端线性插值。这正是 SSDR 误差的来源——**隐藏电场被迫服从线性插值，真实场的弯曲和电导率突变都会造成偏差**。

#### 代码实操 (b)：复现手算并验证正交性

```python
D = np.array([[1.0, 0.0],
              [0.75, 0.25],
              [0.0, 1.0]])
K = np.array([[4.0, -1.0, 0.0],
              [-1.0, 4.0, -1.0],
              [0.0, -1.0, 4.0]])
b = np.array([2.0, 1.0, 0.0])
A = D.T @ K @ D                  # 降维系统矩阵（@ 是矩阵乘法）
u = np.linalg.solve(A, D.T @ b)  # 解 A u = D^T b
e_ssdr = D @ u                   # 恢复全场
e_exact = np.linalg.solve(K, b)  # 原系统精确解
print("u =", np.round(u, 4))
print("e_ssdr  =", np.round(e_ssdr, 4))
print("e_exact =", np.round(e_exact, 4))
print("残差 b - K e_ssdr =", np.round(b - K @ e_ssdr, 4))
print("D^T (b - K D u) =", np.round(D.T @ (b - K @ e_ssdr), 10))
```

真实运行输出：

```text
u = [0.5845 0.1056]
e_ssdr  = [0.5845 0.4648 0.1056]
e_exact = [0.6071 0.4286 0.1071]
残差 b - K e_ssdr = [ 0.1268 -0.169   0.0423]
D^T (b - K D u) = [-0.  0.]
```

看输出理解什么：残差本身不是零（近似解不精确满足原方程），但 $D^T$ 乘残差是零向量——残差与保留子空间正交，这正是 2.3 节证明的数值验证。误差 $[{-0.0226},\,0.0362,\,-0.0015]$ 最大处在中间隐藏分量，与手算判断一致。

因此作者只在空气层和网格扩展区实施 SSDR，核心研究区不降维。远离目标区、场变化平缓的地方才敢抽稀；测点附近和异常体附近必须保留全部自由度。

论文中的降维幅度：DTM1 正演模型自由度减少 $34.01\%$；棋盘反演模型减少 $29.1\%$；地热模型减少 $31.9\%$；大别山实测数据减少 $25.5\%$。注意这只是自由度减少比例，求解时间与内存的收益通常更大，因为直接求解器的代价随规模超线性增长。

### 2.5 代码实操 (c)(d)：一维系统上隐藏一半，以及权衡曲线

把 1.5 节的 41 节点一维系统每 2 个保留 1 个（隐藏 20 个），比较精确解与 SSDR 重构：

```python
x, K, b = build_1d_system()                  # 41 节点一维扩散型系统
e_exact = np.linalg.solve(K, b)              # 精确解
D, kept = build_interp_matrix(len(x), stride=2)  # 每 2 个保留 1 个
A = D.T @ K @ D                              # 投影组装降维系统
u = np.linalg.solve(A, D.T @ b)              # 解保留自由度
e_ssdr = D @ u                               # 插值恢复全场
rel = np.linalg.norm(e_ssdr - e_exact) / np.linalg.norm(e_exact)
print(f"原始自由度 N={len(x)}，保留 {len(kept)}，隐藏 {len(x) - len(kept)}")
print(f"相对误差 = {rel:.4%}")
```

真实运行输出：

```text
原始自由度 N=41，保留 21，隐藏 20
相对误差 ||e_ssdr-e_exact||/||e_exact|| = 0.6796%
最大逐点误差 = 0.004425
残差正交性 ||D^T(b-K D u)|| = 4.875e-16（应接近机器零）
```

![精确解与 SSDR 重构对比及逐点误差](../assets/ssdr-reconstruction.svg)

图 2：上图精确解（实线）、保留节点（圆点）与 SSDR 重构（虚线）几乎重合；下图逐点误差呈锯齿状，峰值出现在隐藏节点处、保留节点附近误差小——误差的空间分布直接暴露了“隐藏处靠插值”的机制。

再把抽稀程度从不隐藏扫到隐藏约 $88\%$，得到权衡数据（脚本例子 (d)）：

```text
stride= 1  保留 41/41  隐藏比例  0.00%  相对误差 0.0000%
stride= 2  保留 21/41  隐藏比例 48.78%  相对误差 0.6796%
stride= 3  保留 15/41  隐藏比例 63.41%  相对误差 1.2244%
stride= 4  保留 11/41  隐藏比例 73.17%  相对误差 1.9939%
stride= 5  保留  9/41  隐藏比例 78.05%  相对误差 2.9460%
stride= 8  保留  6/41  隐藏比例 85.37%  相对误差 7.5218%
stride=10  保留  5/41  隐藏比例 87.80%  相对误差 11.2684%
```

![隐藏比例与相对误差的权衡曲线](../assets/ssdr-tradeoff.svg)

图 3：隐藏比例—相对误差权衡。看图理解什么：误差随隐藏比例超线性增长，前半段很便宜（隐藏近一半只付 $0.68\%$ 误差），后段迅速变贵。论文只降维 $25\%$–$34\%$ 且只在扩展区，正是停留在曲线便宜的那一段；场越平缓，这段越长。

## 3 MDIHS：复系统变实系统 + 预条件

降维后仍是复系统 $A\mathbf u=\mathbf y$。记 $A=A_r+iA_i$，其中

$$
A_r=D^TSD,\qquad A_i=\omega\mu_0D^TM_\sigma D,
$$

两者都是实对称矩阵（$S,M_\sigma$ 对称，投影保持对称，理由同 2.3 节）。为什么要把复系统变成实系统？因为成熟的实对称直接求解器（如 MUMPS 的实数模式）更快、更省内存，且预条件子 $B=A_r+A_i$ 是实矩阵。

### 3.1 逐步展开：实部方程与虚部方程

设未知数与右端都拆成实部加 $i$ 乘虚部：$\mathbf u=\mathbf u_r+i\mathbf u_i$，$\mathbf y=\mathbf y_r+i\mathbf y_i$，其中 $\mathbf u_r,\mathbf u_i,\mathbf y_r,\mathbf y_i$ 全是实向量。代入并展开乘积（用 $i^2=-1$）：

$$
(A_r+iA_i)(\mathbf u_r+i\mathbf u_i)
=\underbrace{(A_r\mathbf u_r-A_i\mathbf u_i)}_{\text{实部}}
+i\underbrace{(A_i\mathbf u_r+A_r\mathbf u_i)}_{\text{虚部}}
=\mathbf y_r+i\mathbf y_i.
$$

两个复向量相等当且仅当实部、虚部分别相等，于是得到两个实方程：

$$
A_r\mathbf u_r-A_i\mathbf u_i=\mathbf y_r,\qquad
A_i\mathbf u_r+A_r\mathbf u_i=\mathbf y_i.
$$

分量形式看耦合：第 $j$ 行第一式是 $\sum_k(A_r)_{jk}(u_r)_k-\sum_k(A_i)_{jk}(u_i)_k=(y_r)_j$（自由指标 $j$，哑指标 $k$）——实部未知数与虚部未知数通过 $A_i$ 互相耦合，不能分开解。把两个方程堆成一个 $2N_{L0}$ 维实系统，原文式（7）把第二行乘以 $-1$，写成

$$
\begin{bmatrix}A_r&-A_i\\-A_i&-A_r\end{bmatrix}
\begin{bmatrix}\mathbf u_r\\\mathbf u_i\end{bmatrix}
=
\begin{bmatrix}\mathbf y_r\\-\mathbf y_i\end{bmatrix}.
$$

乘 $-1$ 的目的是让系数矩阵对称：左上块 $A_r$、右下块 $-A_r$、非对角块都是 $-A_i$，转置后不变。对称系统可以用更快的求解与预条件策略。维度核对：块矩阵是 $2N_{L0}\times2N_{L0}$，未知向量 $[\mathbf u_r;\mathbf u_i]$ 长 $2N_{L0}$——规模翻倍但全是实数，存储与运算量与复系统相当（一个复数本就存两个实数）。

然后构造块对角预条件子（原文式（8））：

$$
P=\begin{bmatrix}B&0\\0&B\end{bmatrix},\qquad B=A_r+A_i,
$$

并引用已有结果：预条件后系统的条件数不超过 2。求解策略是外层 FGMRES 迭代、内层用 MUMPS 直接求解同阶的实对称系统 $B$。预条件的意思是先用 $P^{-1}$ 左乘方程，把系数矩阵“掰”得接近单位阵，迭代法就收敛得快；条件数不超过 2 意味着迭代步数很少且与规模基本无关。

为什么 $B=A_r+A_i$ 是好预条件子？$A_r$ 对应旋度刚度能量，$A_i$ 对应电导损耗能量，$B$ 同时包含两部分，是原复系统模长意义下的实部近似；用 $P^{-1}$ 预处理后，迭代法看到的系统接近单位阵，收敛就快。“多右端”指多频率、双极化、伪正演产生的大量右端项可以共享 $B$ 的直接分解。频率之间彼此独立，作者还用 Julia 多进程按频率并行。

### 3.2 代码实操 (g)：验证复系统与实分块系统等价

```python
rng = np.random.default_rng(1)               # 固定种子，结果可复现
Ar = rng.normal(size=(3, 3)); Ar = Ar + Ar.T  # 对称化，模仿刚度部分
Ai = rng.normal(size=(3, 3)); Ai = Ai + Ai.T  # 对称化，模仿损耗部分
A = Ar + 1j * Ai + 5 * np.eye(3)              # 加对角保证可逆
Ar, Ai = A.real, A.imag
y = rng.normal(size=3) + 1j * rng.normal(size=3)
u_complex = np.linalg.solve(A, y)             # 直接解复系统
M = np.block([[Ar, -Ai], [-Ai, -Ar]])         # 拼实分块矩阵
rhs = np.concatenate([y.real, -y.imag])       # 右端：实部在上、负虚部在下
sol = np.linalg.solve(M, rhs)
u_block = sol[:3] + 1j * sol[3:]              # 前半实部、后半虚部拼回复数
print(f"两者之差的模 = {np.linalg.norm(u_complex - u_block):.3e}")
```

真实运行输出：

```text
复系统解   u = [-0.129576-0.018992j -0.059062+0.145444j -0.024814+0.167766j]
实分块解   u = [-0.129576-0.018992j -0.059062+0.145444j -0.024814+0.167766j]
两者之差的模 = 9.342e-17
```

看输出理解什么：两种解法逐分量一致，差在机器精度量级。实分块不是近似，而是恒等变形；近似只发生在 SSDR 降维和迭代求解的截断上。

## 4 反演目标函数与 Gauss–Newton 步

### 4.1 Tikhonov 目标函数

原文式（9）—（13）：

$$
\min_{\mathbf m}\Phi(\mathbf m)=\phi_d(\mathbf m)+\lambda\phi_m(\mathbf m),
$$

$$
\phi_d(\mathbf m)=\frac12\big\|W_d\big(F(\mathbf m)-\mathbf d_{\mathrm{obs}}\big)\big\|^2,\qquad
\phi_m(\mathbf m)=\frac12(\mathbf m-\mathbf m_{\mathrm{ref}})^TC_m^{-1}(\mathbf m-\mathbf m_{\mathrm{ref}}),
$$

$$
W_d=\operatorname{diag}\left[\frac{1}{\delta_r|\mathbf d_{\mathrm{obs}}|+\varepsilon}\right],\qquad
C_m^{-1}=W_m^TW_m=\alpha_xD_x^TD_x+\alpha_yD_y^TD_y+\alpha_zD_z^TD_z.
$$

逐项读：$\|W_d(F(\mathbf m)-\mathbf d_{\mathrm{obs}})\|^2=\sum_i\big[(F_i(\mathbf m)-d_{\mathrm{obs},i})/(\delta_r|d_{\mathrm{obs},i}|+\varepsilon)\big]^2$（哑指标 $i$ 遍历数据），即每个数据残差先除以它自己的误差尺度再平方求和，量纲被消掉；前面的 $1/2$ 是为了求导时与平方的 2 约掉，纯属方便。$\phi_m$ 中 $D_x$ 是 $x$ 方向差分矩阵，$(D_x\mathbf m)$ 的分量是相邻单元参数之差，$\|D_x\mathbf m\|^2$ 惩罚跳变。

- $W_d$ 是数据权重：误差越大权重越小，$\varepsilon$ 是误差下限，防止小数据被过度拟合；
- $D_x,D_y,D_z$ 是三方向一阶差分矩阵，$\|D_x\mathbf m\|^2$ 惩罚相邻单元模型参数的跳变，即“最光滑模型”正则化；
- $\alpha_x,\alpha_y,\alpha_z$ 控制各方向光滑强度，$\lambda$ 平衡数据拟合与模型光滑，用松弛法逐步减小。

概率读法：$\phi_d$ 是高斯似然的负对数，$\lambda\phi_m$ 是高斯光滑先验的负对数，$\Phi$ 就是负对数后验（差常数）。Gauss–Newton 找的是后验众数附近的一个点；下一章的跨维贝叶斯则把整个后验采样出来。

### 4.2 线性化与逐项求导

在当前模型 $\mathbf m_k$ 处线性化正演：

$$
F(\mathbf m_k+\delta\mathbf m)\approx F(\mathbf m_k)+J_k\delta\mathbf m,\qquad
J_k=\frac{\partial F}{\partial\mathbf m}.
$$

$J_k$ 的分量是 $(J_k)_{ij}=\partial F_i/\partial m_j$：第 $i$ 个数据对第 $j$ 个参数的灵敏度，形状 $N_d\times N_m$。记当前残差 $\mathbf r=F(\mathbf m_k)-\mathbf d_{\mathrm{obs}}$、当前偏差 $\mathbf s=\mathbf m_k-\mathbf m_{\mathrm{ref}}$，代回目标函数得到关于增量 $\delta\mathbf m$ 的二次函数：

$$
\Phi\approx\frac12\|W_d(\mathbf r+J_k\delta\mathbf m)\|^2
+\frac{\lambda}{2}\|W_m(\mathbf s+\delta\mathbf m)\|^2.
$$

对 $\delta\mathbf m$ 的第 $j$ 个分量逐项求导。用链式法则：第一项展开为 $\frac12\sum_i\big[\sum_l(W_d)_{il}(r_l+\sum_t(J_k)_{lt}\delta m_t)\big]^2$，对 $\delta m_j$ 求导时只有含 $\delta m_j$ 的因子贡献，结果整理成矩阵形式就是 $[J_k^TW_d^TW_d(\mathbf r+J_k\delta\mathbf m)]_j$；第二项同理得 $\lambda[W_m^TW_m(\mathbf s+\delta\mathbf m)]_j$。令梯度为零并把含 $\delta\mathbf m$ 的项收集到左边，得到原文式（14）—（16）：

$$
H_k\delta\mathbf m_k=-\mathbf g_k,
$$

$$
\mathbf g_k=J_k^TW_d^TW_d\big[F(\mathbf m_k)-\mathbf d_{\mathrm{obs}}\big]
+\lambda W_m^TW_m(\mathbf m_k-\mathbf m_{\mathrm{ref}}),
$$

$$
H_k\approx J_k^TW_d^TW_dJ_k+\lambda W_m^TW_m.
$$

读法：$\mathbf g_k$ 是目标函数在 $\delta\mathbf m=0$ 处的梯度（最陡上升方向），$H_k$ 是二阶导数矩阵（曲率）。方程 $H_k\delta\mathbf m_k=-\mathbf g_k$ 的意思是：沿负梯度方向走，但步长和方向被曲率修正——曲率大的方向少走，曲率小的方向多走。这正是 Newton 法解“梯度为零”的线性化版本。$H_k$ 是 Gauss–Newton 近似 Hessian：精确 Hessian 还含残差乘 $F$ 的二阶导数项，GN 把它丢掉，所以 $H_k$ 半正定，步长方向稳定。GN 用完整的近似 Hessian，收敛接近二次；代价是每步都要处理灵敏度矩阵 $J_k$——这正是 SSDR 要加速的地方。

维度核对：$J_k^TW_d^TW_d\mathbf r$ 是 $(N_m\times N_d)(N_d\times N_d)(N_d\times N_d)(N_d)$，结果长 $N_m$，与 $\mathbf g_k$、$\delta\mathbf m$ 一致；$H_k$ 是 $N_m\times N_m$ 方阵。

### 4.3 手算例子：2 参数 GN 步

设

$$
J=\begin{bmatrix}1&0\\0&2\\1&1\end{bmatrix},\quad
F(\mathbf m_k)-\mathbf d_{\mathrm{obs}}=\begin{bmatrix}0.3\\-0.4\\0.1\end{bmatrix},\quad
\lambda=0.1,\quad
\mathbf m_k-\mathbf m_{\mathrm{ref}}=\begin{bmatrix}0.2\\-0.1\end{bmatrix},
$$

并取 $W_d=W_m=I$。梯度：

$$
\mathbf g=J^T\mathbf r+0.1(\mathbf m_k-\mathbf m_{\mathrm{ref}})
=\begin{bmatrix}0.4\\-0.7\end{bmatrix}
+\begin{bmatrix}0.02\\-0.01\end{bmatrix}
=\begin{bmatrix}0.42\\-0.71\end{bmatrix}.
$$

其中 $J^T\mathbf r$ 逐分量算：$(J^T\mathbf r)_1=1\times0.3+0\times(-0.4)+1\times0.1=0.4$，$(J^T\mathbf r)_2=0\times0.3+2\times(-0.4)+1\times0.1=-0.7$。近似 Hessian：

$$
H=J^TJ+0.1I=\begin{bmatrix}2.1&1\\1&5.1\end{bmatrix}.
$$

解 $H\delta\mathbf m=-\mathbf g$：

$$
\delta\mathbf m\approx\begin{bmatrix}-0.294\\0.197\end{bmatrix}.
$$

读法：数据残差说“第一个参数减小、第二个增大”，正则项把步长往参考模型拉回一点，$H$ 的非对角元决定两个方向如何耦合。若 $\lambda$ 增大，步长整体变小且更偏向光滑方向。

#### 代码实操 (e)：GN 一步与目标函数等高线

```python
J = np.array([[1.0, 0.0],
              [0.0, 2.0],
              [1.0, 1.0]])           # 灵敏度矩阵：3 个数据对 2 个参数的导数
r = np.array([0.3, -0.4, 0.1])      # 当前残差 F(m_k) - d_obs
lam = 0.1                            # 正则化权重
dm_ref = np.array([0.2, -0.1])       # 当前模型与参考模型之差
g = J.T @ r + lam * dm_ref           # 梯度（W_d = W_m = I 的简化版）
H = J.T @ J + lam * np.eye(2)        # Gauss-Newton 近似 Hessian
step = np.linalg.solve(H, -g)        # 解 H step = -g 得到更新步长

def phi(dm):
    # 线性化后的目标函数：数据项 + 正则项，dm 是待求的模型增量
    return 0.5 * np.sum((r + J @ dm) ** 2) + 0.5 * lam * np.sum((dm_ref + dm) ** 2)

print("g =", np.round(g, 4), " step =", np.round(step, 4))
print(f"步前 Phi(0)={phi(np.zeros(2)):.4f}，步后 Phi(step)={phi(step):.4f}")
```

真实运行输出：

```text
g = J^T r + lam*(m_k-m_ref) = [ 0.42 -0.71]
H = J^T J + lam*I =
 [[2.1 1. ]
 [1.  5.1]]
step = -H^{-1} g = [-0.2937  0.1968]
目标函数：步前 Phi(0)=0.1325，步后 Phi(step)=0.0010
```

![目标函数等高线与一步 Gauss-Newton 更新](../assets/ssdr-gn-contour.svg)

图 4：横纵轴是两个参数增量，等高线是线性化目标函数 $\Phi(\delta\mathbf m)$。圆点是当前模型（增量为零），星号是 GN 步落点，恰在等高线中心——因为线性化后目标是二次函数，GN 一步就到最低点；真实反演中 $F$ 非线性，每步后要重新算 $J$ 再走下一步。等高线椭圆拉长方向就是曲率小的方向，GN 步沿它走得更远，这正是 $H^{-1}$ 修正梯度的几何效果。

## 5 不显式算 $J$：伪正演与伴随

### 5.1 隐函数求导

对正演方程 $K(\mathbf m)\mathbf e=\mathbf b$ 关于模型参数 $m_j$ 求导（$\mathbf b$ 与 $\mathbf m$ 无关，乘积法则作用在 $K\mathbf e$ 上）：

$$
K\frac{\partial\mathbf e}{\partial m_j}
+\frac{\partial K}{\partial m_j}\mathbf e=\mathbf 0
\quad\Longrightarrow\quad
\frac{\partial\mathbf e}{\partial m_j}
=-K^{-1}\frac{\partial K}{\partial m_j}\mathbf e.
$$

读法：参数 $m_j$ 变一点，$K$ 跟着变，电场必须跟着调整以维持方程成立；调整量由同型的系统 $K\mathbf x=$ 等效源决定。注意 $\partial K/\partial m_j=i\omega\mu_0\,\partial M_\sigma/\partial m_j$ 只涉及第 $j$ 个单元附近的棱边，是稀疏的。阻抗是场量的比值，原文附录 A 用商法则把 $\partial Z/\partial\mathbf e$ 收集成行向量 $G$（符号吸收进 $G$ 的定义），得到

$$
\frac{\partial Z_{xx}}{\partial m_j}
=G_{xx1}K^{-1}\left(\frac{\partial K}{\partial m_j}\mathbf u_1\right)
+G_{xx2}K^{-1}\left(\frac{\partial K}{\partial m_j}\mathbf u_2\right),
$$

其余阻抗分量同理，$\mathbf u_1,\mathbf u_2$ 是两种极化的电场解。若逐个 $j$ 算，上式要对每个模型单元解一次系统，不可行；下面两个技巧绕开它。

### 5.2 伴随恒等式与 PCG 为什么只需 $J\mathbf p$、$J^T\mathbf q$

先证明恒等式。对任意参数方向 $\mathbf p\in\mathbb R^{N_m}$ 与数据向量 $\mathbf q\in\mathbb R^{N_d}$：

$$
\langle J\mathbf p,\mathbf q\rangle
=\sum_i\Big(\sum_jJ_{ij}p_j\Big)q_i
=\sum_jp_j\Big(\sum_iJ_{ij}q_i\Big)
=\langle\mathbf p,J^T\mathbf q\rangle.
$$

中间一步只是交换求和顺序（哑指标 $i,j$ 都被加掉）；注意 $(J^T\mathbf q)_j=\sum_iJ_{ij}q_i$，下标位置互换正是转置的定义。这个恒等式说：**先把参数扰动推到数据空间再与 $\mathbf q$ 内积，等于先把 $\mathbf q$ 拉回参数空间再与 $\mathbf p$ 内积**。梯度 $\mathbf g$ 里出现的 $J^T(\text{加权残差})$ 就是后一种用法：不需要知道 $J$ 的每个元素，只需要会算“$J^T$ 乘任意数据向量”。

用预条件共轭梯度（PCG）解 $H\delta\mathbf m=-\mathbf g$ 时，每步只需要 Hessian 与向量的乘积

$$
H\mathbf p=J^TW_d^TW_d(J\mathbf p)+\lambda W_m^TW_m\mathbf p,
$$

于是只需会算 $J\mathbf p$ 和 $J^T\mathbf q$ 两种动作，从不需要把 $J$ 整体组装出来。原文式（18）—（19）：

$$
J\mathbf p=G_1K^{-1}\left(\frac{\partial K}{\partial\mathbf m}\mathbf u_1\right)\mathbf p
+G_2K^{-1}\left(\frac{\partial K}{\partial\mathbf m}\mathbf u_2\right)\mathbf p,
$$

$$
J^T\mathbf q=\left(\frac{\partial K}{\partial\mathbf m}\mathbf u_1\right)^T K^{-1}G_1^T\mathbf q_1
+\left(\frac{\partial K}{\partial\mathbf m}\mathbf u_2\right)^T K^{-1}G_2^T\mathbf q_2.
$$

物理读法：

- $J\mathbf p$：$\left(\frac{\partial K}{\partial\mathbf m}\mathbf u\right)\mathbf p=\sum_jp_j\frac{\partial K}{\partial m_j}\mathbf u$ 是“按方向 $\mathbf p$ 扰动电导率后，在原电场中产生的等效源”；解一次 $K\mathbf x=$ 等效源得场扰动，再用 $G$ 把场扰动变成阻抗扰动。这是**正向灵敏度**。
- $J^T\mathbf q$：数据残差权重 $\mathbf q$ 先经 $G^T$ 变成测点处的等效源，解伴随系统，再与正演场通过 $\partial K/\partial\mathbf m$ 相关，得到每个模型单元的梯度贡献。这是**伴随灵敏度**。

两者都归结为原文式（20）的同型系统 $K\mathbf x=\mathbf y$，称为伪正演（quasi-forward）。**SSDR 的真正贡献在这里**：不只是正演，GN-PCG 每一步的伪正演系统也全部降维求解。PCG 的预条件子取 $M=W_m^TW_m$（注意与质量矩阵同名不同物）。

计数感受：每个 GN 外迭代内，PCG 最多 10 步，每步每频率每极化要解正向与伴随两个伪正演系统——这就是为什么降维 $25\%$–$34\%$ 的自由度能换来数倍的整体加速。

#### 代码实操 (f)：数值验证伴随恒等式

```python
rng = np.random.default_rng(0)       # 固定随机种子，结果可复现
J = rng.normal(size=(4, 3))          # 4 个数据、3 个参数的随机灵敏度矩阵
p = rng.normal(size=3)               # 参数空间方向（长度 = 参数个数）
q = rng.normal(size=4)               # 数据空间向量（长度 = 数据个数）
left = float((J @ p) @ q)            # 左边：先 Jp 到数据空间，再与 q 内积
right = float(p @ (J.T @ q))         # 右边：先 J^T q 回参数空间，再与 p 内积
print(f"<Jp, q>   = {left:.10f}")
print(f"<p, J^T q> = {right:.10f}")
```

真实运行输出：

```text
J 形状: (4, 3)  p 形状: (3,)  q 形状: (4,)
<Jp, q>   = 3.0845306117
<p, J^T q> = 3.0845306117
两者之差 = 4.441e-16（机器精度量级，恒等式成立）
```

看输出理解什么：两条计算路径给出同一个数。实际反演中 $J$ 大到无法组装，但恒等式保证“$J\mathbf p$ 路径”和“$J^T\mathbf q$ 路径”可以互相替代，PCG 只需各实现一次伪正演求解。

## 6 数值结果与实测应用

- **正演验证（DTM1）**：$60\times60\times54$ 网格，21 个频率，XY/YX 分量与已有文献相对误差不超过 $2\%$。
- **棋盘模型**：$48\times48\times64$ 网格，121 个测点，5 个频率。MDIHS+SSDR 相对 MUMPS 直接求解快约 9 倍、内存少 $46\%$，反演切片与真模型吻合，RMS 收敛不受影响。
- **地热模型**：盖层低阻与两侧高阻恢复良好，中深部热通道受上覆低阻盖层屏蔽，恢复较差——这是 MT 本身的灵敏度限制，不是求解器的问题。
- **大别山实测**：98 个测点，$52\times100\times78$ 网格，8 个频率，30 次迭代耗时 14.2 小时，RMS 从 9.72 降到 2.85（目标 1.5，未达到）。解释出深部低阻异常 C1（推断为热储）与两侧高阻侵入体，并做了灵敏度测试验证 C1 的可靠性。

## 7 适用边界与批判性阅读

1. **SSDR 是近似，误差不进目标函数**。降维误差没有被量化进数据权重或不确定性估计；靠“只在扩展区降维”把误差压在远场。若扩展区太小或异常体靠近边界，误差会污染核心区。
2. **最光滑正则化抹平界面**。$\|D\mathbf m\|^2$ 先验天然偏好渐变模型，尖锐电性边界会被涂抹；$\lambda$ 松弛策略带经验性。
3. **只给一个确定性模型**。没有后验不确定性，无法回答“这个低阻体有多可信、位置能挪多远”。灵敏度测试是事后补救。
4. **加速有上限**。核心区不降维，自由度只降约四分之一到三分之一；网格越大、扩展区占比越高，收益越大。
5. **RMS 未达目标要如实读**。实测 RMS 2.85 对目标 1.5，说明数据误差估计、静态位移或三维畸变仍有未建模部分；加速解决“算得起”，不自动解决拟合与解释唯一性。

与时域去噪项目的联系：SSDR 的误差控制意识可迁移——只在信号平缓、可预测的区域做压缩或抽稀，在异常与边界处保留全分辨率；并且近似误差必须进入后续评价，否则精度报告是假的精确。

## 8 自检题

1. 为什么 $KD\mathbf u=\mathbf b$ 不能直接求解、必须左乘 $D^T$？左乘后方程的物理含义是什么？
2. $dx_1=2$、$dx_2=2$、$e_{y1}=1$、$e_{y3}=5$ 时 $e_{y2}$ 等于多少？权重为什么相等？
3. $A_r$ 与 $A_i$ 分别来自 $K$ 的哪一部分？频率升高时哪一部分占比变大？
4. $J\mathbf p$ 中等效源 $\left(\frac{\partial K}{\partial\mathbf m}\mathbf u\right)\mathbf p$ 的每一项 $p_j\frac{\partial K}{\partial m_j}\mathbf u$ 表示什么？
5. 若把 SSDR 也用进核心研究区，自由度降得更多，为什么作者不这么做？
6. 在代码例子 (d) 中把源项换成高频成分更强的函数，权衡曲线会怎么变？为什么？（提示：场弯曲程度与插值误差的关系。）
7. 用分量形式写出 $(D^T\mathbf r)_j$，并说明它为零为什么等价于残差与 $D$ 的第 $j$ 列正交。

## 9 代码与图片索引

- 完整脚本：[ssdr_examples.py](../examples/ssdr_examples.py)，运行 `python ssdr_examples.py` 依次执行例子 (a)–(g) 并重新生成全部图片；只依赖 numpy 与 matplotlib。
- 图 1 插值示意：`assets/ssdr-interpolation.svg`（2.1 节）。
- 图 2 精确解与 SSDR 重构：`assets/ssdr-reconstruction.svg`（2.5 节）。
- 图 3 隐藏比例—误差权衡：`assets/ssdr-tradeoff.svg`（2.5 节）。
- 图 4 目标函数等高线与 GN 步：`assets/ssdr-gn-contour.svg`（4.3 节）。

> 参考：Hu, X., Bai, N., Han, B., Peng, R., Zhou, J., Zhu, D., & Huang, G. (2025). 3D inversion algorithm of magnetotelluric data based on the solution space dimensionality reduction technique. *Geophysics*, 90(3), E91–E104. SSDR 原始方案见 Bai et al. (2023, *IEEE TGRS*) 的各向异性三维 MT 正演高效求解。
