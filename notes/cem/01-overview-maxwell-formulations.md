# 第1章 总纲：七本书的知识地图与 Maxwell 方程的数学表述

> 一句话：**七本书其实只讲一件事——怎样把电磁场满足的偏微分方程，变成计算机能解的代数方程组**。数学物理方程三本书给出方程的分类与解析解法，计算电磁学一本书给出三大数值方法的总览，有限元与时域有限差分两本书把其中两条支路讲透。本章先把这张地图画出来，再把出发点——Maxwell 方程组的各种数学表述——逐式说清，最后用一个数量级计算说明：为什么大地电磁（MT）里电磁波不像波、而像扩散。
>
> 本章全部代码在 [cem01_examples.py](../examples/cem01_examples.py)（只依赖 numpy 与 matplotlib，中文注释），运行 `python cem01_examples.py` 会打印正文所有数值并重新生成本章 3 张图。书中内容均用自己的话重构，书名只在末尾作参考文献列出。

## 初学者路线与符号表

### 阅读顺序

只需要三样前置知识：**偏导数**（知道 $u_x$ 表示固定其他变量、只对 $x$ 求导）、**矢量的散度与旋度**（知道 $\nabla\cdot\mathbf E$、$\nabla\times\mathbf E$ 的符号长相即可，物理含义本章会讲）、**复数与指数**（知道 $e^{i\omega t}$ 的导数是 $i\omega e^{i\omega t}$）。

建议顺序：第 1 节先看懂七本书如何拼成一条主线、哪些内容可以跳过；第 2 节学二阶偏微分方程的分类，这是后面所有方程的「户口本」；第 3 节是 Maxwell 方程组的完整表述；第 4 节亲手推导一遍电场波动方程；第 5 节做数量级计算，得到 MT 的扩散近似；第 6 节简述势函数；第 7、8 节预览三大数值方法并落到大地电磁。

全章沿用站内约定：公式先写**分量形式**（带下标求和），再打包成矢量或矩阵形式。等式左边出现的指标叫**自由指标**，决定这是哪一个分量；只在求和号里出现、被加掉的指标叫**哑指标**。例如 $(\nabla\times\mathbf E)_i=\sum_{j,k}\varepsilon_{ijk}\partial_j E_k$ 中 $i$ 是自由指标，$j,k$ 是哑指标；$\varepsilon_{ijk}$ 是 Levi-Civita 符号，$(i,j,k)$ 为偶置换时取 $+1$、奇置换取 $-1$、有重复取 $0$。维度核对就是检查：自由指标的取值个数（这里是 3）与左边向量的长度是否一致。

### 符号表

| 符号 | 含义 | 维度/单位 |
|---|---|---|
| $u(x,y,t)$ | 标量未知函数（温度、位移、电势等） | 依问题而定 |
| $a,b,c$ | 二阶线性 PDE 主部的系数 | 标量 |
| $D=b^2-4ac$ | 分类判别式 | 标量 |
| $\mathbf E$，$\mathbf H$ | 电场强度、磁场强度 | V/m，A/m；均为 $3\times1$ |
| $\mathbf D$，$\mathbf B$ | 电位移、磁感应强度 | C/m$^2$，T；均为 $3\times1$ |
| $\mathbf J$，$\rho_q$ | 电流密度、电荷密度（下标 $q$ 区别于电阻率） | A/m$^2$，C/m$^3$ |
| $\varepsilon$，$\mu$，$\sigma$ | 介电常数、磁导率、电导率 | F/m，H/m，S/m |
| $\rho=1/\sigma$ | 电阻率（MT 中最常用） | $\Omega\cdot$m |
| $\omega=2\pi f$ | 角频率，$f$ 为频率 | rad/s，Hz |
| $\varphi$，$\mathbf A$ | 标量势、矢量势 | V，T·m |
| $\delta$ | 趋肤深度 | m |
| $\nabla$ | 梯度算子 $(\partial_x,\partial_y,\partial_z)^T$ | 1/m |
| $\mathbf n$ | 区域边界的外法向单位矢量 | 无量纲，$3\times1$ |

贯穿全章的手算例子只有一组数字：**均匀大地，电阻率 $\rho=100\ \Omega\cdot$m（即 $\sigma=0.01$ S/m），相对介电常数 $\varepsilon_r=10$**。第 5 节所有数量级都从这组数字算起，代码里也是同一组。

## 1 七本书如何拼成一条主线

### 1.1 书目与定位

| 文件 | 书名（参考文献见章末） | 页数 | 在主线中的位置 |
|---|---|---|---|
| 15304180(1).pdf | 《数学物理方程》第四版，谷超豪等 | 269 | PDE 理论主干：三类方程、分类、广义函数、数值解 |
| 工程数学--数学物理方程与特殊函数（第五版）_9787040512373.pdf | 《工程数学——数学物理方程与特殊函数》第五版，王元明 | 208 | 工程速成版 PDE：分离变量、Green 函数、Bessel、Legendre |
| 数学物理方程 第2版_9787040587418_15178266_.pdf | 《数学物理方程》第 2 版 | 待核 | 与上两本大面积重叠，作对照与习题来源 |
| 9787030573698.pdf | 《计算电磁学要论》第三版，盛新庆 | 234 | 总纲：Maxwell 表述、矩量法、有限元、FDTD、混合法 |
| 10831333(1).pdf | 《电磁场有限元方法》，金建铭 | 329 | 有限元支路放大：变分原理、棱边元、混合法、本征值 |
| 电磁波时域有限差分方法 第3版_12980239.pdf | 《电磁波时域有限差分方法》第三版，葛德彪、闫玉波 | 464 | FDTD 支路放大：Yee 网格、稳定性、吸收边界、色散介质 |
| 15340992.pdf | 《电磁场理论与计算》第二版，金建铭著、尹家贤等译 | 558 | 理论与计算大全：Maxwell 理论源头 + 三大方法与快速方法的查阅型总参考 |

### 1.2 重叠在哪里，取舍怎么做

三本数学物理方程讲的是同一套东西：三类典型方程、分离变量、积分变换、Green 函数、特殊函数、变分与差分近似。**只需以一本为主线**——谷超豪第四版理论最完整，王元明第五版例题与工程表述更顺手、适合速查，第三本作对照。把同一内容读三遍，收益远不如把省下的时间用来做代码实验。

第七本《电磁场理论与计算》第二版与有限元专著同为金建铭所著，定位是理论与计算的大全：前半是电磁场理论源头，后半覆盖三大数值方法与快速方法，与本系列大面积重叠，适合当查阅型总参考——某个公式或方法想看更完整的讲法时去查它，不必从头通读；其中平面波、波导、散射等高频内容对大地电磁直接价值低，本系列已压缩。

计算电磁学那一本是总纲：它用五章串起「电磁规律的数学表述 → 矩量法 → 有限元法 → 时域有限差分法 → 混合法」。有限元与 FDTD 两本专著，分别是这条链上两节的放大版。所以整条主线是：

$$
\text{PDE 基础}\;\longrightarrow\;\text{Maxwell 方程的数学表述}\;\longrightarrow\;
\text{三大数值方法（MoM / FEM / FDTD）}\;\longrightarrow\;\text{混合法}.
$$

取舍标准是你的大地电磁主线。MT 是低频扩散场（第 5 节算给你看），所以：热传导/扩散型方程、变分原理与弱形式、交错网格有限差分、Green 函数与积分方程，是必须吃透的；天线辐射、远区散射、高频吸收边界的细节，懂思想即可，不必逐式推导。本系列 8 章的安排见第 7 节路线图，每章末尾都把内容接回 MT。

## 2 二阶线性 PDE 的分类：先给方程上户口

### 2.1 一般形式与主部

两个自变量的二阶线性偏微分方程写成

$$
a\,u_{xx}+b\,u_{xy}+c\,u_{yy}+d\,u_x+e\,u_y+g\,u=f,
$$

其中系数可以是 $x,y$ 的函数。只含二阶导数的部分 $a u_{xx}+b u_{xy}+c u_{yy}$ 叫**主部**（principal part）。为什么分类只看主部？因为高频、短波长行为由最高阶导数主导：解在一点附近「长什么样、信息往哪传」，先由主部决定，低阶项只是修正。这和常微分方程里特征方程只看最高阶项是同一个道理。

### 2.2 判别式从哪里来

把主部系数排成一个 $2\times2$ 对称矩阵。混合项 $b u_{xy}$ 要拆一半给两个非对角元，因为矩阵二次型 $\sum_{i,j}M_{ij}\xi_i\xi_j$ 中 $M_{12}\xi_1\xi_2+M_{21}\xi_2\xi_1=2M_{12}\xi_1\xi_2$（用了对称性 $M_{12}=M_{21}$）：

$$
\mathbf M=\begin{bmatrix}a & b/2\\ b/2 & c\end{bmatrix},
\qquad
\det\mathbf M=ac-\frac{b^2}{4}=-\frac{D}{4},
\qquad D:=b^2-4ac.
$$

自由指标在这里是矩阵的行、列号；$\det\mathbf M$ 是标量。为什么行列式的符号决定类型？做坐标旋转可以把 $\mathbf M$ 对角化成 $\mathrm{diag}(\lambda_1,\lambda_2)$，主部变成 $\lambda_1 u_{\xi\xi}+\lambda_2 u_{\eta\eta}$，而 $\lambda_1\lambda_2=\det\mathbf M$。于是只有三种可能：

| $\det\mathbf M$ | $D=b^2-4ac$ | $\lambda_1,\lambda_2$ | 类型 | 典型方程 |
|---|---|---|---|---|
| $>0$ | $<0$ | 同号 | **椭圆型** | Laplace 方程 $u_{xx}+u_{yy}=0$ |
| $=0$ | $=0$ | 一个为零 | **抛物型** | 热传导方程 $u_t-a u_{xx}=0$ |
| $<0$ | $>0$ | 异号 | **双曲型** | 波动方程 $u_{tt}-c^2u_{xx}=0$ |

这正是中学里二次曲线 $ax^2+bxy+cy^2$ 分成椭圆、抛物线、双曲线的判别式——不是巧合，PDE 的分类就是借用了二次型的分类。

### 2.3 手算例子（与代码逐行对应）

逐个代入 $D=b^2-4ac$：

- Laplace 方程 $u_{xx}+u_{yy}=0$：$a=1,b=0,c=1$，$D=0-4=-4<0$，椭圆型。
- 热传导方程 $u_{xx}-u_t=0$（自变量取 $(x,t)$）：二阶项只有 $u_{xx}$，$a=1,b=0,c=0$，$D=0$，抛物型。注意 $u_t$ 是一阶项，不进主部——这正是抛物型的标志：时间只出现一阶。
- 波动方程 $u_{tt}-u_{xx}=0$（自变量 $(x,t)$，$a$ 对应 $u_{xx}$、$c$ 对应 $u_{tt}$）：$a=-1,b=0,c=1$，$D=0-4\times(-1)\times1=4>0$，双曲型。
- $u_{xx}+2u_{xy}+u_{yy}=0$：$D=4-4=0$，抛物型。其实左边就是 $(\partial_x+\partial_y)^2u$，沿 $x-y$ 方向没有二阶变化。
- $u_{xx}+4u_xy+u_{yy}=0$：$D=16-4=12>0$，双曲型。
- $u_{xx}+u_{xy}+u_{yy}=0$：$D=1-4=-3<0$，椭圆型。

一个常见坑：有些教材把方程写成 $a u_{xx}+2b u_{xy}+c u_{yy}$（混合项系数先提出一个 2），此时判别式是 $b^2-ac$。两种写法等价，但**代入前必须先确认混合项系数里有没有那个 2**，否则符号可能判反。

![判别式符号决定 PDE 类型](../assets/cem01-classification.svg)

### 2.4 三种类型的物理脾气

分类不是贴标签，它预言解的行为，第 2 章会逐个验证：

- **椭圆型**（调和方程）：没有时间，解在区域内部处处被边界「拽住」，内部不出现极值（极值原理），信息瞬间传遍全域。静电势、稳恒温度场属于此类。
- **抛物型**（热传导/扩散）：时间一阶、空间二阶。扰动瞬间传到无穷远但幅度指数衰减，解被磨平、不可逆——把时间倒放，方程立刻变得不适定。**MT 的扩散场属于此类**。
- **双曲型**（波动）：时间、空间都是二阶。扰动以有限速度 $c$ 沿特征线传播，有清晰的波前，可逆。声波、电磁波（高频）属于此类。

## 3 Maxwell 方程组的数学表述

### 3.1 微分形式与分量形式

时域 Maxwell 方程组（微分形式）是四条：

$$
\nabla\times\mathbf E=-\frac{\partial\mathbf B}{\partial t},\qquad
\nabla\times\mathbf H=\mathbf J+\frac{\partial\mathbf D}{\partial t},\qquad
\nabla\cdot\mathbf D=\rho_q,\qquad
\nabla\cdot\mathbf B=0.
$$

逐条读：变化的磁场产生涡旋电场（法拉第定律）；电流与变化的电场产生涡旋磁场（安培定律，$\partial\mathbf D/\partial t$ 是位移电流，第 5 节的主角）；电荷是电位移的源；磁场无源（没有磁单极）。

把第一条写成分量形式，自由指标 $i=1,2,3$：

$$
(\nabla\times\mathbf E)_i=\sum_{j=1}^{3}\sum_{k=1}^{3}\varepsilon_{ijk}\,\partial_j E_k
=-\frac{\partial B_i}{\partial t}.
$$

以 $i=3$（$z$ 分量）为例，求和里只有 $(j,k)=(1,2)$ 与 $(2,1)$ 两项非零：$\varepsilon_{312}=+1$、$\varepsilon_{321}=-1$，于是 $(\nabla\times\mathbf E)_z=\partial_xE_y-\partial_yE_x$。手算验证：取 $\mathbf E=(0,x^2,0)^T$，则 $(\nabla\times\mathbf E)_z=2x$，在 $x=3$ 处等于 $6$ V/m$^2$。其余分量同理轮换下标。散度同理：$\nabla\cdot\mathbf D=\sum_{i=1}^3\partial_iD_i$，这里没有自由指标，结果是标量。

### 3.2 积分形式：微分形式从哪里来

对任意曲面 $S$（边界曲线 $\partial S$）和任意体积 $V$（边界曲面 $\partial V$），积分形式是

$$
\oint_{\partial S}\mathbf E\cdot d\mathbf l=-\frac{d}{dt}\int_S\mathbf B\cdot d\mathbf S,\qquad
\oint_{\partial S}\mathbf H\cdot d\mathbf l=\int_S\Big(\mathbf J+\frac{\partial\mathbf D}{\partial t}\Big)\cdot d\mathbf S,
$$

$$
\oint_{\partial V}\mathbf D\cdot d\mathbf S=\int_V\rho_q\,dV,\qquad
\oint_{\partial V}\mathbf B\cdot d\mathbf S=0.
$$

两种形式靠两个定理互译：Stokes 定理 $\oint_{\partial S}\mathbf F\cdot d\mathbf l=\int_S(\nabla\times\mathbf F)\cdot d\mathbf S$ 把线积分变面积分，散度定理 $\oint_{\partial V}\mathbf F\cdot d\mathbf S=\int_V\nabla\cdot\mathbf F\,dV$ 把面积分变体积分。为什么要保留积分形式？因为它在介质分界面上（场不连续、导数不存在）仍然成立，边界条件正是从它推出来的；数值方法里有限体积法、矩量法的弱形式也都从积分形式出发。

### 3.3 本构关系：把四个场量减到两个

方程组里有 $\mathbf E,\mathbf H,\mathbf D,\mathbf B$ 四个未知场量（共 12 个标量分量），但独立方程只有 8 个标量方程（两个旋度方程各 3 个、两个散度方程各 1 个；而且散度方程可由旋度方程加电荷守恒推出，独立性还要打折）。缺口由介质的**本构关系**补上。最简单的线性各向同性介质：

$$
\mathbf D=\varepsilon\mathbf E,\qquad \mathbf B=\mu\mathbf H,\qquad \mathbf J=\sigma\mathbf E.
$$

分量形式就是 $D_i=\varepsilon E_i$（自由指标 $i$，无求和）。各向异性介质里 $\varepsilon$ 变成 $3\times3$ 张量，$D_i=\sum_j\varepsilon_{ij}E_j$，哑指标 $j$ 出现——MT 中电性各向异性（例如层状沉积的水平/垂直电阻率不同）正是这种情形。代入本构关系后，未知量只剩 $\mathbf E,\mathbf H$ 两个场。

### 3.4 边界条件分类

在两种介质的分界面上，积分形式给出四条衔接条件（$\mathbf n$ 为界面法向，$\mathbf J_s$、$\rho_s$ 为面电流、面电荷密度）：

$$
\mathbf n\times(\mathbf E_2-\mathbf E_1)=\mathbf 0,\qquad
\mathbf n\times(\mathbf H_2-\mathbf H_1)=\mathbf J_s,\qquad
\mathbf n\cdot(\mathbf D_2-\mathbf D_1)=\rho_s,\qquad
\mathbf n\cdot(\mathbf B_2-\mathbf B_1)=0.
$$

读法：电场切向分量连续；磁场切向分量跳跃量等于面电流；电位移法向跳跃等于面电荷；磁感应法向连续。两个极端情形最常用：

- **理想电导体（PEC）表面**：导体内部场为零，于是 $\mathbf n\times\mathbf E=\mathbf 0$（电场切向为零）、$\mathbf n\cdot\mathbf B=0$。这是第 2 章要讲的 Dirichlet 型边界条件在电磁场里的样子。
- **理想磁导体（PMC）表面**：对偶地 $\mathbf n\times\mathbf H=\mathbf 0$、$\mathbf n\cdot\mathbf D=0$。

计算区域不可能取无穷大，截断边界上还要加**吸收边界条件**（如 FDTD 的 Mur 条件、PML 完全匹配层），目的是让外行波穿出去不反射——这是 FDTD 专著用整章讲的内容，本系列第 6 章只取其思想。

### 3.5 时谐形式：把时间导数变成乘法

MT 观测的是单一频率的稳态响应，雷达与天线也多在频域分析。设所有场量按 $e^{i\omega t}$ 随时间变化（本系列统一用 $e^{+i\omega t}$ 约定；有些文献用 $e^{-i\omega t}$，公式里 $i$ 的符号会整体翻转，读论文时先确认约定），即 $\mathbf E(\mathbf r,t)=\mathrm{Re}\{\tilde{\mathbf E}(\mathbf r)e^{i\omega t}\}$，则 $\partial/\partial t$ 变成乘以 $i\omega$，方程组化为只含空间变量的复数方程（略去波浪号）：

$$
\nabla\times\mathbf E=-i\omega\mu\mathbf H,\qquad
\nabla\times\mathbf H=(\sigma+i\omega\varepsilon)\mathbf E+\mathbf J_s,
$$

其中 $\mathbf J_s$ 是外加源电流。注意传导电流 $\sigma\mathbf E$ 与位移电流 $i\omega\varepsilon\mathbf E$ 被合并成一个复电导率 $\sigma+i\omega\varepsilon$——两者谁大谁小，直接决定方程是扩散型还是波动型，这正是第 5 节要算的比值。

## 4 消去 H：电场波动方程的逐步推导

两个一阶旋度方程耦合着 $\mathbf E$ 与 $\mathbf H$。数值方法常希望只剩一个未知场，下面把 $\mathbf H$ 消掉，全程在均匀介质（$\varepsilon,\mu,\sigma$ 为常数）、无外加源（$\mathbf J_s=\mathbf 0$）下进行，每一步都注明依据。

**第 1 步**：对法拉第定律 $\nabla\times\mathbf E=-i\omega\mu\mathbf H$ 两边取旋度：

$$
\nabla\times\nabla\times\mathbf E=-i\omega\mu\,\nabla\times\mathbf H.
$$

为什么可以这样做：等式两边是同一个矢量场，对它施加同一个线性算子 $\nabla\times$，等式仍成立。$\mu$ 是常数，可以提到旋度号外；介质不均匀时这一步要保留 $\nabla\times(\mu\mathbf H)$ 的展开，这是非均匀介质公式更繁的根源。

**第 2 步**：把安培定律 $\nabla\times\mathbf H=(\sigma+i\omega\varepsilon)\mathbf E$ 代入右端：

$$
\nabla\times\nabla\times\mathbf E=-i\omega\mu(\sigma+i\omega\varepsilon)\mathbf E
=\big(\omega^2\mu\varepsilon-i\omega\mu\sigma\big)\mathbf E.
$$

**第 3 步**：展开左端的双重旋度。用矢量恒等式 $\nabla\times\nabla\times\mathbf E=\nabla(\nabla\cdot\mathbf E)-\nabla^2\mathbf E$。这个恒等式用分量形式验证最放心：左端第 $i$ 个分量是 $\sum_{j,k,l,m}\varepsilon_{ijk}\varepsilon_{klm}\partial_j\partial_lE_m$，用 $\varepsilon$ 符号的收缩恒等式化简后恰好得到 $\partial_i(\sum_j\partial_jE_j)-\sum_j\partial_j^2E_i$，即右端第 $i$ 个分量。这里 $\nabla^2\mathbf E$ 表示对每个分量分别取拉普拉斯：$(\nabla^2\mathbf E)_i=\sum_{j=1}^3\partial_j^2E_i$。

**第 4 步**：无源均匀介质中 $\nabla\cdot\mathbf D=\varepsilon\nabla\cdot\mathbf E=0$，故 $\nabla\cdot\mathbf E=0$，恒等式第一项消失，得到**电场波动方程**（亥姆霍兹型）：

$$
\boxed{\;\nabla^2\mathbf E+\big(\omega^2\mu\varepsilon-i\omega\mu\sigma\big)\mathbf E=\mathbf 0\;}
$$

逐项读：$\nabla^2\mathbf E$ 是空间扩散/波动项；$\omega^2\mu\varepsilon\mathbf E$ 来自位移电流，是波动性的来源；$-i\omega\mu\sigma\mathbf E$ 来自传导电流，是衰减与扩散性的来源。两个系数谁大，方程的脾气就随谁——这把第 2 节的分类与第 5 节的数量级直接接上了。真空或绝缘介质中 $\sigma=0$，方程化为 $\nabla^2\mathbf E+\omega^2\mu\varepsilon\mathbf E=\mathbf 0$，平面波解的波速 $c=1/\sqrt{\mu\varepsilon}$，真空中即光速 $3\times10^8$ m/s。

有外加源时右端不再为零，而是与源电流的旋度成正比；非均匀介质中 $\nabla\cdot\mathbf E\neq0$ 且 $\varepsilon,\mu,\sigma$ 不能提出微分号外，方程变成 $\nabla\times(\mu^{-1}\nabla\times\mathbf E)+i\omega(\sigma+i\omega\varepsilon)\mathbf E=-i\omega\mathbf J_s$ 这类形式——这正是有限元弱形式（第 5 章）和 ModEM 正演方程的出发点，先记住它的长相。

## 5 数量级例子：为什么 MT 是扩散、雷达是波动

### 5.1 位移电流与传导电流之比

时谐场中两种电流的幅度分别是 $|\mathbf J_c|=\sigma|\mathbf E|$ 与 $|\mathbf J_d|=\omega\varepsilon|\mathbf E|$，比值与场强无关：

$$
\frac{|\mathbf J_d|}{|\mathbf J_c|}=\frac{\omega\varepsilon}{\sigma}
=\frac{2\pi f\,\varepsilon_r\varepsilon_0}{\sigma}.
$$

代入手算例子的数字：$\sigma=0.01$ S/m，$\varepsilon_r=10$，$\varepsilon_0=8.854\times10^{-12}$ F/m。

- **MT 频段**，$f=1$ Hz：比值 $=2\pi\times1\times10\times8.854\times10^{-12}/0.01=5.56\times10^{-8}$。位移电流只有传导电流的约两千万分之一，完全可以扔掉。
- **MT 高频端**，$f=1000$ Hz：比值 $=5.56\times10^{-5}$，仍然可以忽略。
- **雷达频段**，$f=10^9$ Hz、同样电导率的土壤：比值 $=55.6$，位移电流反过来占主导，场表现为波。
- 两者相等（比值 $=1$）的交界频率 $f=\sigma/(2\pi\varepsilon)=1.80\times10^7$ Hz，约 18 MHz。MT 常用频段（约 $10^{-4}$–$10^4$ Hz）离交界还差三个数量级以上。

![位移电流与传导电流之比随频率的变化](../assets/cem01-current-ratio.svg)

### 5.2 扩散近似与趋肤深度

扔掉位移电流后，安培定律变成 $\nabla\times\mathbf H=\sigma\mathbf E$，第 4 节的方程化为

$$
\nabla^2\mathbf E-i\omega\mu\sigma\mathbf E=\mathbf 0.
$$

它与第 2 章的热传导方程同族（抛物型）：没有波前，只有衰减。均匀半空间中场随深度 $z$ 按 $e^{-(1+i)z/\delta}$ 衰减并滞后相位，其中**趋肤深度**

$$
\delta=\sqrt{\frac{2}{\omega\mu\sigma}}\approx503\sqrt{\frac{\rho}{f}}\ \text{m}
\qquad(\rho\ \text{单位}\ \Omega\cdot\text{m},\ f\ \text{单位 Hz}).
$$

手算：$\rho=100\ \Omega\cdot$m、$f=1$ Hz 时 $\delta=503\times\sqrt{100}=5030$ m（代码精确值 5032.9 m，503 是四舍五入的系数）。频率升到 100 Hz，$\delta$ 缩到 503 m；电阻率升到 $1000\ \Omega\cdot$m、$f=1$ Hz，$\delta$ 涨到约 15.9 km。这就是 MT 的基本工作方式：**频率越低，探测越深**，且深度尺度由 $\sqrt{\rho/f}$ 控制。反演时网格深度、测点频段的选择，全都从这个公式出发。

![趋肤深度随频率与电阻率的变化](../assets/cem01-skin-depth.svg)

### 5.3 代码实操

[cem01_examples.py](../examples/cem01_examples.py) 依次打印：第 2.3 节的判别式小表、第 5.1 节的电流比与交界频率、第 5.2 节的趋肤深度表，并生成本章 3 张图。建议亲手改两个数字再运行：把电阻率改成 $10\ \Omega\cdot$m，看交界频率如何移动；把 $\varepsilon_r$ 改成 80（水的量级），看 MT 频段的比值是否仍然可以忽略。

## 6 势函数表述与规范（简述）

由 $\nabla\cdot\mathbf B=0$，存在矢量势 $\mathbf A$ 使 $\mathbf B=\nabla\times\mathbf A$（散度为零的场必是某个场的旋度，这是矢量分析的基本事实）。代入法拉第定律得 $\nabla\times(\mathbf E+i\omega\mathbf A)=\mathbf 0$，旋度为零的场必是梯度场，于是存在标量势 $\varphi$ 使

$$
\mathbf E=-\nabla\varphi-i\omega\mathbf A,\qquad \mathbf B=\nabla\times\mathbf A.
$$

好处：未知量从 $\mathbf E,\mathbf H$ 的 6 个分量减到 $\mathbf A,\varphi$ 的 4 个，且两个散度方程自动满足。代价：势不唯一——把 $\mathbf A$ 换成 $\mathbf A+\nabla\chi$、同时 $\varphi$ 换成 $\varphi-i\omega\chi$（$\chi$ 为任意标量函数），$\mathbf E,\mathbf B$ 不变，这叫**规范自由度**。要让方程可解，必须再加一条规范条件，常用洛伦兹规范 $\nabla\cdot\mathbf A+i\omega\mu\varepsilon\varphi=0$（让 $\mathbf A,\varphi$ 各自满足波动方程）或库仑规范 $\nabla\cdot\mathbf A=0$。数值方法里规范处理不当会产生伪解，有限元棱边元（第 5 章）正是为绕开这类麻烦而设计的；MT 正演中也常见只用矢量势或只用电场的表述，第 8 章再展开。

## 7 三大数值方法预览与系列路线图

三大方法解的是同一个 Maxwell 方程组，区别只在「把连续方程变成代数方程组的方式」：

- **矩量法（MoM）**：先用 Green 函数把微分方程改写成积分方程，再把未知电流展开成基函数的叠加、逐个检验，得到稠密矩阵方程组。未知量只在物体表面或异常体内，天然满足无穷远条件。
- **有限元法（FEM）**：把区域剖分成小单元，在每个单元内用低阶多项式近似场，靠变分原理（弱形式）组装成稀疏矩阵方程组。几何适应性最强，是复杂地形与非均匀介质的主力。
- **时域有限差分法（FDTD）**：把空间与时间都切成网格（Yee 交错网格），用中心差分代替导数，电场与磁场交替向前推进。实现最简单，一次运行得到宽频响应，但受稳定性条件约束。

混合法则是把它们拼起来用，例如有限元处理复杂内部、积分方程处理无穷外部。本系列 8 章的路线是：

| 章 | 内容 | 主要对应书 |
|---|---|---|
| 1 | 总纲、PDE 分类、Maxwell 表述（本章） | 计算电磁学要论第 1 章 |
| 2 | 三类典型方程与定解问题、适定性 | 数学物理方程三本 |
| 3 | 分离变量与特殊函数 | 数学物理方程三本 |
| 4 | Green 函数与积分方程、矩量法 | 计算电磁学要论第 2 章 |
| 5 | 变分原理与有限元 | 电磁场有限元方法、计算电磁学要论第 3 章 |
| 6 | 有限差分与 FDTD | 电磁波时域有限差分方法、计算电磁学要论第 4 章 |
| 7 | 三大方法对比与混合法 | 计算电磁学要论第 5 章 |
| 8 | 落到大地电磁：扩散方程正演 | 综合，连接 ModEM/SSDR/NI-RB |

## 8 与大地电磁的连接

本章对 MT 最重要的三条结论：其一，MT 频段位移电流可忽略，正演方程是抛物型扩散方程 $\nabla\times(\mu^{-1}\nabla\times\mathbf E)+i\omega\sigma\mathbf E=-i\omega\mathbf J_s$，求解它（有限差分或有限元离散）就是 ModEM 等反演程序的正演引擎；其二，探测深度由趋肤深度 $\delta\approx503\sqrt{\rho/f}$ m 控制，频段选择与网格设计都从这里出发；其三，地面观测的阻抗张量来自地表电、磁场的比值，边界条件（地表近似绝缘的空气层、深部与侧向的截断条件）直接决定正演精度。下一章先把三类典型方程的来历与定解问题讲透，扩散方程的脾气会在那里完全显形。

## 自检题

1. 方程 $u_{xx}-6u_{xy}+9u_{yy}=0$ 是什么类型？判别式 $D$ 等于多少？
2. 某教材把方程写成 $a u_{xx}+2b u_{xy}+c u_{yy}$，其中 $a=1,b=2,c=1$。它与正文写法下的哪组 $(a,b,c)$ 等价？是什么类型？
3. 电阻率 $10\ \Omega\cdot$m、$\varepsilon_r=10$ 的地层中，交界频率（位移与传导电流相等）约为多少？MT 的 100 Hz 信号在此地层中位移电流可否忽略？
4. $\rho=100\ \Omega\cdot$m 时，$f=0.01$ Hz 与 $f=100$ Hz 的趋肤深度各约多少？频率差 $10^4$ 倍，深度差多少倍？
5. 为什么消去 $\mathbf H$ 的推导第 3 步中 $\nabla(\nabla\cdot\mathbf E)$ 一项在均匀无源介质中消失？介质不均匀时它还在吗？

**答案要点**：1. $D=36-36=0$，抛物型（左边是 $(\partial_x-3\partial_y)^2u$）。2. 等价于正文 $a=1,b=4,c=1$，$D=16-4=12>0$，双曲型；若误把 $b=2$ 直接代入 $b^2-4ac$ 会得到 $0$ 而判错。3. $\sigma=0.1$ S/m，交界频率约 $1.8\times10^8$ Hz；100 Hz 处比值约 $5.6\times10^{-7}$，可忽略。4. 约 50.3 km 与 503 m，相差 100 倍，即 $\sqrt{10^4}$ 倍。5. 因为 $\nabla\cdot\mathbf D=\varepsilon\nabla\cdot\mathbf E=0$ 且 $\varepsilon$ 为常数；不均匀时 $\nabla\cdot\mathbf E=-\mathbf E\cdot\nabla\varepsilon/\varepsilon\neq0$，该项保留，这正是非均匀介质中电场方程更复杂的原因。

## 参考文献

- 谷超豪、李大潜、陈恕行、郑宋穆、谭永基：《数学物理方程》第四版，高等教育出版社。
- 王元明：《工程数学——数学物理方程与特殊函数》第五版，高等教育出版社，2019。
- 《数学物理方程》第 2 版，高等教育出版社（ISBN 9787040587418）。
- 盛新庆：《计算电磁学要论》第三版，科学出版社，2018。
- 金建铭著，王建国译：《电磁场有限元方法》，西安电子科技大学出版社，1998。
- 葛德彪、闫玉波：《电磁波时域有限差分方法》第三版，西安电子科技大学出版社，2011。
- 金建铭著，尹家贤、周东明、丁亮、刘继斌、黄贤俊、杨成译：《电磁场理论与计算》第二版，电子工业出版社。
