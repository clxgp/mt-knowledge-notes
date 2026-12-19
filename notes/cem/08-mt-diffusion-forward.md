# 第8章 落到大地电磁：扩散方程、交错网格正演与反演接口

> 一句话：**大地电磁（MT）是 Maxwell 方程在「位移电流可忽略」极限下的扩散问题**。场不以波的形式传播，而是像热量一样向地下扩散、衰减，穿透深度由趋肤深度 $\delta\approx503\sqrt{\rho T}$ 米决定；正演就是在交错网格上逐周期求解稀疏线性方程组 $\mathbf K\mathbf e=\mathbf b$，反演则是在正演外面套一层带正则化的优化。这一章把前七章的工具全部回收到 MT 上。
>
> 本章是系列的收官章：第 1 章的方程分类、第 2 章的热传导方程、第 3 章的分离变量、第 4 章的 Green 函数、第 5 章的弱形式、第 6 章的交错网格、第 7 章的选型结论，都会在下面某个具体步骤里被用到，章末有回收表。全部代码在 [cem08_examples.py](../examples/cem08_examples.py)（只依赖 numpy 与 matplotlib，中文注释），运行 `python cem08_examples.py` 会打印正文所有数值并重新生成本章 3 张图。

## 初学者路线与符号表

### 阅读顺序

前置知识：**Maxwell 旋度方程长什么样**（本章会写出，不要求背）、**复数与相位**（知道 $i$ 对应 90 度相位旋转）、**第 7 章的选型结论**（MT 用频域稀疏路线）。不需要预先懂 MT 勘探。

建议顺序：第 1 节从 Maxwell 方程推到扩散方程和趋肤深度，这是全章的地基，数值例子请跟着算；第 2 节一维层状大地解析解，递推公式逐步推、两层模型手算一遍，这是理解视电阻率曲线的钥匙；第 3 节二维/三维正演离散，看 $\mathbf K\mathbf e=\mathbf b$ 从哪来；第 4 节边界条件；第 5 节正演到反演的接口；第 6 节七本书回收表与全系列自检清单。

约定先说清（符号错位是 MT 公式最常见的坑）：

- **时间因子取 $e^{i\omega t}$**。于是 $\partial/\partial t\to i\omega$。另一派文献取 $e^{-i\omega t}$，所有 $i$ 的符号相反、相位取负，物理结论不变，但公式不能混用。
- **$z$ 轴向下为正**（地质习惯，与物理学 $z$ 向上相反）。
- 阻抗定义 $Z=E_x/H_y$，均匀半空间的相位是 $+45$ 度。看到相位为 $-45$ 度的文献，是时间因子约定不同。

自由指标与哑指标沿用全系列约定：$y_i=\sum_j A_{ij}x_j$ 中 $i$ 是自由指标（决定哪一行），$j$ 是哑指标（被求和加掉）。

### 符号表

| 符号 | 含义 | 维度/单位 |
|---|---|---|
| $\mathbf E,\mathbf H$ | 电场强度、磁场强度 | V/m，A/m |
| $\sigma$，$\rho=1/\sigma$ | 电导率、电阻率 | S/m，$\Omega\cdot$m |
| $\mu_0=4\pi\times10^{-7}$ | 真空磁导率（岩石近似取此值） | H/m |
| $\varepsilon$ | 介电常数 | F/m |
| $\omega=2\pi/T$，$T$，$f$ | 角频率、周期、频率 | rad/s，s，Hz |
| $\delta$ | 趋肤深度，场衰减到 $1/e$ 的深度 | m |
| $k=(1+i)/\delta$ | 扩散方程的传播常数（复数） | 1/m |
| $Z=E_x/H_y$ | 地表阻抗（复数） | $\Omega$ |
| $\rho_a=\lvert Z\rvert^2/(\omega\mu_0)$ | 视电阻率 | $\Omega\cdot$m |
| $\phi=\arg Z$ | 阻抗相位 | 度 |
| $h_j$，$\rho_j$ | 第 $j$ 层厚度、电阻率 | m，$\Omega\cdot$m |
| $\mathbf K,\mathbf e,\mathbf b$ | 正演稀疏矩阵、棱边电场未知向量、右端源项 | $N\times N$，$N\times1$，$N\times1$ |
| $\mathbf m$ | 反演模型向量（通常是各格子 $\log\rho$） | $M\times1$ |
| $\mathbf d$ | 观测数据向量（视电阻率/相位或阻抗） | $D\times1$ |
| $\mathbf J$ | 雅可比矩阵，$J_{pq}=\partial d_p/\partial m_q$ | $D\times M$ |

## 1 从 Maxwell 方程到 MT 扩散方程

### 1.1 准静态近似：扔掉位移电流

时谐形式（$e^{i\omega t}$）的 Maxwell 旋度方程是

$$
\nabla\times\mathbf E=-i\omega\mu\mathbf H,\qquad
\nabla\times\mathbf H=\sigma\mathbf E+i\omega\varepsilon\mathbf E.
$$

第二式右边两项：$\sigma\mathbf E$ 是传导电流，$i\omega\varepsilon\mathbf E$ 是位移电流。谁大谁小，看比值 $\omega\varepsilon/\sigma$。代入 MT 的典型数字：取周期 $T=1$ s（$\omega=2\pi\approx6.28$ rad/s）、岩石 $\varepsilon\approx10\varepsilon_0\approx8.85\times10^{-11}$ F/m、电阻率 $\rho=100\ \Omega\cdot$m 即 $\sigma=0.01$ S/m：

$$
\frac{\omega\varepsilon}{\sigma}=\frac{6.28\times8.85\times10^{-11}}{0.01}\approx5.6\times10^{-8}.
$$

位移电流比传导电流小约八个数量级。即使周期短到 $T=0.01$ s、电阻率高到 $1000\ \Omega\cdot$m，比值也只有约 $5.6\times10^{-5}$。所以在 MT 频段，位移电流可以放心扔掉，这叫**准静态近似**（quasi-static approximation）：

$$
\nabla\times\mathbf E=-i\omega\mu\mathbf H,\qquad
\nabla\times\mathbf H=\sigma\mathbf E.
$$

物理含义要说清：扔掉位移电流，等于扔掉了电磁波的传播机制（波的传播靠电场与磁场通过位移电流互相激发）。剩下的场不再「跑」，而是「渗」——这正是第 7 章说 MT 是扩散问题、不用 FDTD 的根源。

### 1.2 消元：得到扩散方程

对第一式取旋度，把 $\mathbf H$ 消掉。逐步来：

第一步，对 $\nabla\times\mathbf E=-i\omega\mu\mathbf H$ 两边取旋度：

$$
\nabla\times\nabla\times\mathbf E=-i\omega\mu\,\nabla\times\mathbf H.
$$

第二步，把第二式 $\nabla\times\mathbf H=\sigma\mathbf E$ 代入右边（$\sigma$ 先当常数，变系数情形见第 3 节）：

$$
\nabla\times\nabla\times\mathbf E=-i\omega\mu\sigma\mathbf E.
$$

第三步，用矢量恒等式 $\nabla\times\nabla\times\mathbf E=\nabla(\nabla\cdot\mathbf E)-\nabla^2\mathbf E$。在均匀介质中，由 $\nabla\cdot(\sigma\mathbf E)=\nabla\cdot(\nabla\times\mathbf H)=0$ 得 $\nabla\cdot\mathbf E=0$，于是

$$
-\nabla^2\mathbf E=-i\omega\mu\sigma\mathbf E
\qquad\Longrightarrow\qquad
\boxed{\;\nabla^2\mathbf E=i\omega\mu\sigma\mathbf E\;}.
$$

这就是 MT 的控制方程。把它和第 2 章的方程对照：波动方程是 $\nabla^2 u=(1/c^2)\partial^2 u/\partial t^2$，热传导方程是 $\nabla^2 u=(1/\kappa)\partial u/\partial t$。时谐形式下 $\partial/\partial t\to i\omega$，热传导方程变成 $\nabla^2 u=(i\omega/\kappa)u$——与上式同形，只是系数 $1/\kappa$ 对应 $\mu\sigma$。**MT 方程是抛物型（扩散型），不是双曲型（波动型）**，这与第 1 章的分类完全对应：系数是 $i\omega$ 的一次方而不是 $\omega^2$，解的行为是衰减扩散而不是等幅传播。

同样的消元对 $\mathbf H$ 做一遍，得到 $\nabla^2\mathbf H=i\omega\mu\sigma\mathbf H$（均匀介质中）。

### 1.3 一维解与趋肤深度推导

先看最简单情形：均匀半空间，场只随深度 $z$ 变（平面波垂直入射的 MT 理想化）。方程退化为常微分方程

$$
\frac{d^2E_x}{dz^2}=i\omega\mu\sigma E_x.
$$

设试探解 $E_x=Ae^{-kz}$，代入得 $k^2=i\omega\mu\sigma$。注意 $\sqrt{i}=(1+i)/\sqrt{2}$，所以

$$
k=\sqrt{i\omega\mu\sigma}=(1+i)\sqrt{\frac{\omega\mu\sigma}{2}}=\frac{1+i}{\delta},
\qquad\text{其中}\qquad
\boxed{\;\delta=\sqrt{\frac{2}{\omega\mu\sigma}}\;}.
$$

于是 $E_x=Ae^{-z/\delta}e^{-iz/\delta}$：实部指数 $e^{-z/\delta}$ 表示振幅随深度衰减，深度 $z=\delta$ 处振幅降到地表的 $1/e\approx37\%$；虚部指数 $e^{-iz/\delta}$ 表示相位随深度滞后，$z=\delta$ 处滞后 1 弧度（约 57 度）。$\delta$ 就叫**趋肤深度**（skin depth），它是 MT 探测深度的标尺：周期越长、电阻率越高，场渗得越深。

把 $\delta$ 化成工程公式。用 $\omega=2\pi/T$、$\sigma=1/\rho$、$\mu\approx\mu_0$：

$$
\delta=\sqrt{\frac{2}{\omega\mu_0\sigma}}
=\sqrt{\frac{\rho T}{\pi\mu_0}}
=\frac{1}{\sqrt{\pi\mu_0}}\sqrt{\rho T}
\approx503\sqrt{\rho T}\ \text{米},
$$

系数核对：$1/\sqrt{\pi\times4\pi\times10^{-7}}=1/\sqrt{3.95\times10^{-6}}\approx503.3$（代码打印 503.3）。记住这个公式的读法：$\rho$ 单位 $\Omega\cdot$m、$T$ 单位秒，$\delta$ 单位米；$\rho T$ 乘 100，$\delta$ 乘 10。

数值例子（代码打印的趋肤深度表）：

| 周期 $T$ (s) | $\rho=10$ | $\rho=100$ | $\rho=1000$ |
|---|---|---|---|
| 0.01 | 159 m | 503 m | 1,592 m |
| 0.1 | 503 m | 1,592 m | 5,033 m |
| 1 | 1,592 m | 5,033 m | 15,915 m |
| 10 | 5,033 m | 15,915 m | 50,329 m |
| 100 | 15,915 m | 50,329 m | 159,155 m |
| 1000 | 50,329 m | 159,155 m | 503,292 m |

读表感受量级：$\rho=100\ \Omega\cdot$m 的地层，$T=1$ s 时 $\delta=5{,}033$ m，已经超过 2 km 勘探深度；要精细分辨浅部 2 km 以内，靠的是 $T=0.01$–$1$ s 的短周期段。反过来，导电覆盖层（$\rho=10$）会把场「挡」在浅部：同样 $T=1$ s，$\delta$ 只有 1,592 m——这就是 MT 里「高阻层透视、低阻层屏蔽」的定量来源。

![趋肤深度随周期与电阻率的变化](../assets/cem08-skin-depth.svg)

### 1.4 阻抗与视电阻率：地表能测什么

地表能测的是电场和磁场。由 $\nabla\times\mathbf E=-i\omega\mu\mathbf H$ 的 $y$ 分量（$z$ 向下、场只随 $z$ 变）：$dE_x/dz=-i\omega\mu H_y$。对解 $E_x=Ae^{-kz}$ 求导，$dE_x/dz=-kE_x$，于是

$$
H_y=\frac{k}{i\omega\mu}E_x
\qquad\Longrightarrow\qquad
Z\equiv\frac{E_x}{H_y}=\frac{i\omega\mu}{k}=\sqrt{i\omega\mu\rho}.
$$

$Z$ 叫**地表阻抗**。$\sqrt{i}=(1+i)/\sqrt{2}$，所以均匀半空间的 $Z$ 模为 $\sqrt{\omega\mu\rho}$、相位恰好 $45$ 度。反过来由测得的 $Z$ 定义**视电阻率**与**相位**：

$$
\rho_a=\frac{|Z|^2}{\omega\mu_0},\qquad \phi=\arg Z.
$$

均匀半空间时 $\rho_a=\rho$、$\phi=45$ 度（代码核对：$\rho=100$、$T=1$ s 时 $\rho_a=100.0$、相位 $45.0$ 度）。地层不均匀时，$\rho_a$ 是「等效均匀半空间的电阻率」，随周期变化的 $\rho_a(T)$ 曲线和 $\phi(T)$ 曲线就是 MT 数据的基本形态。相位偏离 45 度的方向有直接含义：$\phi>45$ 度说明深部比浅部更导电（电阻率随深度减小），$\phi<45$ 度说明深部更高阻。下一节的两层模型会把这句话算成数字。

## 2 一维层状大地：递推阻抗公式

### 2.1 每一层里的解

层状大地：第 $j$ 层电阻率 $\rho_j$、厚度 $h_j$，最后一层是无限厚的半空间。每一层内方程 $d^2E_x/dz^2=k_j^2E_x$ 的通解是下行衰减波与上行衰减波的叠加（第 3 章分离变量在一维的形态）：

$$
E_x^{(j)}(z)=A_je^{-k_jz}+B_je^{+k_jz},\qquad k_j=\frac{1+i}{\delta_j},
$$

其中 $z$ 是层内局部深度。$A_j$ 项随深度衰减（从地表渗下去的场），$B_j$ 项随深度增长（从深部界面反射回来的场）；最底层半空间没有反射来源，$B_{\text{last}}=0$。界面条件是切向电场与切向磁场连续，即 $E_x$ 与 $H_y$ 在界面两侧相等，等价于阻抗 $Z=E_x/H_y$ 在界面连续。

### 2.2 递推公式逐步推

直接解全部 $A_j,B_j$ 是 $2\times$层数个未知数的方程组，但有更聪明的递推：**只追踪阻抗**。定义第 $j$ 层顶面的阻抗 $Z_j$（界面连续性保证它等于上一层底面的阻抗），目标是由 $Z_{j+1}$ 算出 $Z_j$，从最底层往上递推到地表。

在第 $j$ 层内，由 $H_y=-(1/(i\omega\mu))dE_x/dz$（注意符号：$dE_x/dz=-i\omega\mu H_y$）和通解求导：

$$
E_x=Ae^{-kz}+Be^{kz},\qquad
H_y=\frac{k}{i\omega\mu}\left(Ae^{-kz}-Be^{kz}\right),
$$

（省略层下标 $j$。）在层顶 $z=0$：$E_x=A+B$，$H_y=\frac{k}{i\omega\mu}(A-B)$；在层底 $z=h$：$E_x=Ae^{-kh}+Be^{kh}$，$H_y=\frac{k}{i\omega\mu}(Ae^{-kh}-Be^{kh})$。记本征阻抗 $Z_0=i\omega\mu/k=\sqrt{i\omega\mu\rho}$（该层若为半空间时的阻抗），则顶、底阻抗分别是

$$
Z_{\text{top}}=Z_0\,\frac{A+B}{A-B},\qquad
Z_{\text{bottom}}=Z_0\,\frac{Ae^{-kh}+Be^{kh}}{Ae^{-kh}-Be^{kh}}=Z_{j+1}.
$$

两个式子消去比值 $B/A$（把第二式解出 $B/A$ 代入第一式，用 $\tanh$ 的定义整理指数），得到递推公式：

$$
\boxed{\;Z_j=Z_{0j}\,
\frac{Z_{j+1}+Z_{0j}\tanh(k_jh_j)}{Z_{0j}+Z_{j+1}\tanh(k_jh_j)}\;},
\qquad Z_{0j}=\sqrt{i\omega\mu\rho_j},\quad k_j=\frac{1+i}{\delta_j}.
$$

用两个极限检查它对不对（初学者必须养成的习惯）：

- 层很厚 $h_j\gg\delta_j$：$\tanh(k_jh_j)\to1$，$Z_j\to Z_{0j}(Z_{j+1}+Z_{0j})/(Z_{0j}+Z_{j+1})=Z_{0j}$。物理上场在到达层底前已衰减殆尽，地表只看见这一层，正确。
- 层很薄 $h_j\to0$：$\tanh(k_jh_j)\to0$，$Z_j\to Z_{0j}\cdot Z_{j+1}/Z_{0j}=Z_{j+1}$。薄层不存在，阻抗直接透传，正确。

递推起点是最底层半空间：$Z_{\text{last}}=Z_{0,\text{last}}=\sqrt{i\omega\mu\rho_{\text{last}}}$。逐层往上算到地表得 $Z_1$，再算 $\rho_a=|Z_1|^2/(\omega\mu_0)$ 与 $\phi=\arg Z_1$。这就是一维 MT 正演的全部——没有矩阵、没有迭代，一个复数递推。

### 2.3 两层模型手算一例

模型：第一层 $\rho_1=100\ \Omega\cdot$m、厚 $h_1=1000$ m，第二层半空间 $\rho_2=10\ \Omega\cdot$m（导电基底），周期 $T=10$ s。逐步算（代码逐项打印核对）：

第一步，角频率与趋肤深度：$\omega=2\pi/T=0.6283$ rad/s；$\delta_1=503\sqrt{\rho_1T}=503\sqrt{1000}\approx15{,}915$ m。注意 $h_1/\delta_1=0.063$，第一层远薄于趋肤深度，场大部分穿透到第二层——预期视电阻率接近 $\rho_2=10$。

第二步，传播常数与双曲正切：$k_1h_1=(1+i)h_1/\delta_1=0.0628+0.0628i$；$\tanh(k_1h_1)=0.0630+0.0627i$（小宗量时 $\tanh w\approx w$，这里确实接近）。

第三步，本征阻抗：$Z_{01}=\sqrt{i\omega\mu_0\rho_1}=0.006283+0.006283i\ \Omega$（模 $0.008886$，相位 $45.0$ 度；注意实部虚部相等正是 $\sqrt{i}$ 的特征）。第二层顶面阻抗 $Z_2=\sqrt{i\omega\mu_0\rho_2}=0.001987+0.001987i\ \Omega$。

第四步，代入递推公式：

$$
Z_1=Z_{01}\frac{Z_2+Z_{01}\tanh(k_1h_1)}{Z_{01}+Z_2\tanh(k_1h_1)}
=0.002002+0.002683i\ \Omega.
$$

第五步，视电阻率与相位：$\rho_a=|Z_1|^2/(\omega\mu_0)=14.2\ \Omega\cdot$m，$\phi=\arg Z_1=53.3$ 度。

结果解读：$\rho_a=14.2$ 接近基底的 $10$ 但还没到底（第一层仍有影响），相位 $53.3$ 度大于 $45$ 度，与「深部更导电」的判据一致。两个极限周期核对（代码打印）：$T=0.001$ s 时 $\delta_1=503\sqrt{0.1}\approx159$ m，远小于层厚，$\rho_a=100.0$、相位 $45.0$ 度，只看见第一层；$T=1000$ s 时 $\rho_a=10.4$、相位 $46.0$ 度，几乎只看见基底。**视电阻率曲线就是这样随周期增长，从浅层电阻率过渡到深层电阻率**，过渡发生的周期位置由 $h_1$ 与 $\delta_1$ 的相对大小决定，这正是 MT 用周期换深度的原理。

![两层模型视电阻率与相位曲线](../assets/cem08-two-layer-curves.svg)

图中实线是导电基底（$100/10$），虚线是高阻基底（$100/1000$）：视电阻率分别向 $10$ 和 $1000$ 过渡，相位分别冲到 $45$ 度以上和跌到 $45$ 度以下。手算点 $T=10$ s、$\rho_a=14.2$、相位 $53.3$ 度已在图上标出。

## 3 二维/三维正演：交错网格与 $\mathbf K\mathbf e=\mathbf b$

### 3.1 为什么一维不够

真实地层横向变化：断层、矿体、起伏界面都让电阻率同时依赖 $x$（甚至 $y$）和 $z$。此时 $\sigma=\sigma(x,z)$，第 1 节消元时「$\sigma$ 是常数」的假设失效，方程变成变系数形式。回到一阶方程组更方便：

$$
\nabla\times\mathbf E=-i\omega\mu\mathbf H,\qquad
\nabla\times\mathbf H=\sigma(x,z)\mathbf E.
$$

消去 $\mathbf H$：由第一式 $\mathbf H=(\nabla\times\mathbf E)/(-i\omega\mu)$，代入第二式取旋度形式，得到只含 $\mathbf E$ 的方程

$$
\nabla\times\nabla\times\mathbf E+i\omega\mu\sigma\mathbf E=\mathbf 0
$$

（符号核对：$\nabla\times\mathbf H=\frac{1}{-i\omega\mu}\nabla\times\nabla\times\mathbf E=\sigma\mathbf E$，两边乘 $-i\omega\mu$ 得 $\nabla\times\nabla\times\mathbf E=-i\omega\mu\sigma\mathbf E$，移项即上式；均匀情形下 $\nabla\times\nabla\times\mathbf E=-\nabla^2\mathbf E$，上式化为 $\nabla^2\mathbf E=i\omega\mu\sigma\mathbf E$，与第 1 节一致）。这正是第 5 章弱形式处理过的矢量波动方程的扩散版：把 $-k^2$ 换成 $+i\omega\mu\sigma$ 而已。

### 3.2 交错网格：未知量放在棱边上

离散采用第 6 章的交错网格思想，但这里是频域求解而不是时域推进（第 7 章的结论）。二维情形（构造走向为 $y$ 方向）有两种极化模式，先看 TE 模式：电场沿走向 $E_y(x,z)$，磁场在 $x$-$z$ 平面内。方程退化为标量方程

$$
-\frac{\partial}{\partial x}\left(\frac{1}{i\omega\mu}\frac{\partial E_y}{\partial x}\right)
-\frac{\partial}{\partial z}\left(\frac{1}{i\omega\mu}\frac{\partial E_y}{\partial z}\right)
+\sigma E_y=0,
$$

这与第 2 章的椭圆型方程同形，差分或有限元都好离散。三维情形没有这种退化，必须解完整的矢量方程，未知量是三个方向棱边上的电场分量：$E_x$ 放在 $x$ 方向棱边中点，$E_y$、$E_z$ 类推；磁场分量放在格子面心；电阻率（模型参数）放在格子中心。

![交错网格示意](../assets/cem08-staggered-grid.svg)

为什么这样放？三个理由，都与前几章呼应：

- **切向连续自动满足**：棱边上的电场分量被相邻格子共用，界面切向连续性由未知量共享保证，这正是第 5 章棱边元的思想在差分网格上的对应物，也避开了第 7 章说的伪解问题。
- **旋度差分自然**：面心磁场由环绕该面的四条棱边电场差分得到（离散的 Stokes 定理），棱边电场更新又由环绕棱边的面心磁场差分得到，离散格式保持 $\nabla\cdot(\nabla\times\cdot)=0$ 的结构。
- **模型与场分离**：电阻率在格子中心、场在棱边上，反演时改模型不改网格拓扑，第 5 节的雅可比计算因此结构清晰。

### 3.3 从差分格式到 $\mathbf K\mathbf e=\mathbf b$

把所有棱边电场未知量排成向量 $\mathbf e$（$e_j$ 是第 $j$ 条棱边上的电场分量，自由指标 $j$ 编号棱边）。对每条棱边写一条离散方程：旋度-旋度项给出与相邻棱边的耦合，$i\omega\mu\sigma$ 项给出与自身成正比的项。分量形式是

$$
\sum_{j} K_{ij}e_j=b_i,\qquad i=1,\dots,N,
$$

哑指标 $j$ 只跑遍与第 $i$ 条棱边相邻的少数棱边（其余 $K_{ij}=0$），这正是第 7 章说的稀疏结构。堆成矩阵形式就是

$$
\boxed{\;\mathbf K\mathbf e=\mathbf b\;},
$$

其中 $\mathbf K$ 是复数稀疏矩阵（旋度-旋度部分实对称、$i\omega\mu\sigma$ 部分纯虚对角占优），$\mathbf b$ 来自边界条件（第 4 节）。每个周期、每个极化方向解一次这个方程组，得到全空间电场，再由 $\mathbf H=(\nabla\times\mathbf E)/(-i\omega\mu)$ 差分出磁场，在测点处算阻抗张量 $\mathbf Z$（三维时 $E_x=Z_{xx}H_x+Z_{xy}H_y$、$E_y=Z_{yx}H_x+Z_{yy}H_y$，两个极化方向各解一次凑齐两列）。

这就是 SSDR 章里 $\mathbf K\mathbf e=\mathbf b$ 的来历：那里的降维（解空间投影）作用在这个方程组上；NI-RB 章的弱形式则是同一方程的有限元离散版本。**正演的全部计算量，就是反复解这个稀疏复数方程组**——反演每迭代一步、每个周期、每个极化都要解一次，所以求解器效率（直接法分解复用、迭代法预条件）直接决定反演能做多大。

量级感受：三维网格 $100\times100\times50=500{,}000$ 个格子，棱边未知量约 $3\times500{,}000=1{,}500{,}000$。$\mathbf K$ 每行约 13 个非零元，非零元约 $2\times10^7$ 个，存储约 $2\times10^7\times20$ 字节 $=400$ MB 量级（按第 7 章的存储约定）。直接法分解的填充会把这个数字放大数倍到数十倍，这正是大规模三维 MT 反演要在直接法与迭代法之间仔细权衡的原因。

## 4 边界条件：远边界上的一维场

计算域有限，边界上给什么条件？MT 的源是远处电离层/磁层电流产生的近似平面波，入射场本身未知，做法是**把源等效到边界上**：

- 计算域要取得足够大，横向边界远离异常区（通常数倍于勘探深度），垂向底部深到场已衰减殆尽（数倍趋肤深度）。
- 在边界上，假设地层是横向均匀的层状结构，场就是第 2 节的一维解析解。把一维解的电场值作为 Dirichlet 条件加在边界棱边上，右端项 $\mathbf b$ 由此产生：内部方程中与边界未知量耦合的项移到右端。
- 两个极化方向分别用对应的一维场作边界条件。

这套做法的误差来源很清楚：边界取得太近，异常体的散射场还没衰减就碰到边界，被一维条件「按住」产生假反射；底部太浅，长周期场被截断。实际操作中要做网格外扩（边界附近格子逐渐放大，用很少的格子换取很大的计算域）并复算检验——与第 7 章 FEM 截断边界的自检动作完全同理。地表以上是空气层，电导率近似为零，方程在空气中退化为 $\nabla\times\nabla\times\mathbf E=\mathbf 0$，网格要包含一层空气或用地表边界条件等效处理，地形起伏时这一层必须认真剖分。

## 5 正演到反演的接口

### 5.1 反演在解什么问题

正演是映射 $\mathbf d=\mathbf F(\mathbf m)$：给模型 $\mathbf m$（各格子的 $\log\rho$，取对数保证电阻率恒正），算出数据 $\mathbf d$（各测点、各周期的视电阻率与相位，或阻抗分量）。反演是逆着走：给定观测数据 $\mathbf d^{\text{obs}}$，找 $\mathbf m$ 使 $\mathbf F(\mathbf m)$ 拟合观测。MT 反演是病态的：许多模型都能拟合数据（等值性），必须加正则化。ModEM 采用的目标函数形式是

$$
\Phi(\mathbf m)=\underbrace{\left\|\mathbf W_d\left(\mathbf F(\mathbf m)-\mathbf d^{\text{obs}}\right)\right\|^2}_{\text{数据拟合项}}
+\lambda\underbrace{\left\|\mathbf W_m\left(\mathbf m-\mathbf m_{\text{ref}}\right)\right\|^2}_{\text{模型正则化项}},
$$

$\mathbf W_d$ 是数据权重（通常取观测误差的倒数），$\mathbf W_m$ 是模型粗糙度算子（惩罚相邻格子电阻率的剧烈跳变），$\lambda$ 是权衡参数。这与贝叶斯章的后验形式完全对应：数据拟合项是高斯似然的负对数，正则化项是高斯先验的负对数，$\lambda$ 对应先验与似然的相对权重——**正则化反演就是最大后验估计**，这是七本书之外、与你的贝叶斯学习主线接上的地方。

### 5.2 雅可比与伴随：梯度怎么算

优化 $\Phi(\mathbf m)$ 需要梯度，梯度需要雅可比矩阵 $\mathbf J$，$J_{pq}=\partial d_p/\partial m_q$（自由指标 $p$ 编号数据，$q$ 编号模型格子）。朴素算法是对每个模型格子扰动一次、重算正演，模型有 $5\times10^5$ 个格子就要算 $5\times10^5$ 次正演，不可行。

伴随方法（adjoint method）把账翻过来：数据拟合项对模型的梯度可以写成

$$
\nabla_{\mathbf m}\Phi_d=\mathbf J^T\mathbf r,
$$

其中 $\mathbf r$ 是加权数据残差。关键事实是 $\mathbf J^T\mathbf r$ 不需要显式构造 $\mathbf J$：它等于一次「伴随正演」的解与正演场的内积。具体地，正演解 $\mathbf e$ 满足 $\mathbf K(\mathbf m)\mathbf e=\mathbf b$；伴随场 $\hat{\mathbf e}$ 满足 $\mathbf K^T\hat{\mathbf e}=\mathbf s$，其中 $\mathbf s$ 由数据残差在测点处注入；梯度在每个格子上的分量正比于该格子内正演场与伴随场的乘积（物理上是「正演场与伴随场在该处同时强，说明该处电阻率对数据影响大」）。于是**每个周期、每个极化，只需一次正演加一次伴随求解，就得到全部 $5\times10^5$ 个模型参数的梯度**。这与第 4 章 Green 函数的互易性是同一件事：伴随场就是以测点为源、反向传播的 Green 函数。

有了梯度，Gauss-Newton 或拟牛顿（L-BFGS）迭代就能推进：每步解线性化子问题更新模型，$\lambda$ 逐步减小让数据拟合到噪声水平为止。SSDR 章的解空间降维、EFDO 章的跨维贝叶斯，都是在这个「正演+梯度」骨架上的加速或不确定性扩展。

## 6 七本书知识回收表与全系列自检清单

### 6.1 每本书在本章哪一步被用到

| 书 | 本章用到的具体步骤 |
|---|---|
| 谷超豪等《数学物理方程》第四版 | 第 1 节方程分类（扩散型 vs 波动型）、第 2 章热传导方程与 MT 方程同形、第 3 节标量方程的椭圆型结构 |
| 王元明《工程数学》第五版 | 第 2 节分离变量的一维解形态、特殊函数背景、差分近似的工程处理 |
| 《数学物理方程》第 2 版 | 与上两本对照：定解问题提法、变分方法与弱形式的另一讲法 |
| 盛新庆《计算电磁学要论》第三版 | 第 7 章选型总纲、本章频域稀疏路线的定位、积分方程法在 MT 的位置 |
| 金建铭《电磁场有限元方法》 | 第 3 节棱边未知量与伪解规避、弱形式离散 $\mathbf K\mathbf e=\mathbf b$、混合法思想 |
| 葛德彪、闫玉波《电磁波时域有限差分方法》第三版 | 第 3 节交错网格的放法、第 7 章 CFL 条件与 MT 不用 FDTD 的定量理由 |
| 金建铭《电磁场理论与计算》第二版 | 第 1 节 Maxwell 方程与准静态近似的理论源头、第 3 节频域离散与第 7 章快速方法的完整讲法查阅处 |

### 6.2 全系列自检清单

学完八章，下面每条都应能独立推导或计算（合上书、拿纸笔）：

**方程与分类**
- [ ] 写出三类典型方程，说明判别式如何决定双曲/抛物/椭圆型，各举一个物理例子。
- [ ] 由 Maxwell 方程在准静态近似下消元得到 MT 扩散方程，并说明扔掉位移电流的量级理由。

**解析方法**
- [ ] 分离变量解有界弦振动或杆热传导，写出特征值与级数解。
- [ ] 说清 Bessel、Legendre 函数分别在什么坐标分离变量时出现。
- [ ] 写出一维 Green 函数的构造步骤，说明它与矩量法积分方程的关系。
- [ ] 推导趋肤深度 $\delta=\sqrt{2/(\omega\mu\sigma)}\approx503\sqrt{\rho T}$，估算任意 $\rho,T$ 的探测深度。
- [ ] 推导两层大地递推阻抗公式，手算一个周期的视电阻率与相位并解释相位偏离 45 度的方向。

**数值方法**
- [ ] 由弱形式推导一维有限元单元矩阵，说明棱边元为什么能避免伪解。
- [ ] 写出 Yee 网格更新公式与 CFL 条件，估算数值色散的相位误差量级。
- [ ] 给定电尺寸，估算 MoM/FEM/FDTD 的未知量与存储，判断哪种方法先爆内存。
- [ ] 说清内谐振、低频崩溃、截断反射各自的成因与修法。
- [ ] 画出 FEM-BI 的分块方程结构，说明接口耦合条件是什么。

**落到 MT**
- [ ] 说明交错网格上 $E$、$H$、$\rho$ 各放在哪里、为什么。
- [ ] 写出 MT 正演 $\mathbf K\mathbf e=\mathbf b$ 中 $\mathbf K$、$\mathbf b$ 的来源（离散与边界条件）。
- [ ] 写出 ModEM 目标函数，指出它与贝叶斯后验的对应关系。
- [ ] 说明伴随方法为什么一次伴随求解就能得到全部模型参数的梯度。

## 自检题

1. $\rho=100\ \Omega\cdot$m、$T=0.1$ s 时趋肤深度是多少？想探测 2 km 深的目标，周期至少要多长（同电阻率）？
2. 均匀半空间的阻抗相位为什么恰好 45 度？相位大于 45 度说明什么？
3. 递推公式在 $h_j\gg\delta_j$ 与 $h_j\to0$ 两个极限下分别给出什么？物理含义是什么？
4. 两层模型 $\rho_1=100$、$h_1=1000$ m、$\rho_2=10$，$T=10$ s 时 $\rho_a=14.2$、相位 $53.3$ 度。若 $\rho_2$ 改为 $1000$，相位会大于还是小于 45 度？
5. 交错网格里电场为什么放在棱边上而不是格子中心？
6. 正演方程 $\mathbf K\mathbf e=\mathbf b$ 中，$\mathbf b$ 从哪来？$\mathbf K$ 为什么稀疏？
7. 伴随方法为什么能把梯度计算从「每个参数一次正演」降到「一次正演加一次伴随」？

**答案要点**：1. $\delta=503\sqrt{100\times0.1}\approx1{,}592$ m；$\delta=2000$ m 需 $\sqrt{100T}=2000/503\approx3.98$，$T\approx0.16$ s。2. $Z=\sqrt{i\omega\mu\rho}$，$\sqrt{i}$ 相位 45 度；相位大于 45 度说明深部电阻率低于浅部。3. 分别趋于 $Z_{0j}$（场衰减殆尽、只看见本层）与 $Z_{j+1}$（薄层透传）。4. 小于 45 度（高阻基底，见曲线图虚线）。5. 棱边未知量被相邻格子共用，自动满足切向连续、避免伪解，且旋度差分结构自然。6. $\mathbf b$ 来自远边界一维场 Dirichlet 条件移项；每条棱边只与相邻棱边耦合，非零元每行约十几个。7. 梯度 $\mathbf J^T\mathbf r$ 等于伴随场与正演场的内积，伴随方程的源由全部数据残差一次注入，一次求解同时给出所有参数的灵敏度。

## 参考文献

- 谷超豪、李大潜、陈恕行、郑宋穆、谭永基，《数学物理方程》（第四版），高等教育出版社（方程分类、热传导与调和方程）。
- 王元明，《工程数学——数学物理方程与特殊函数》（第五版），高等教育出版社，2019（分离变量与特殊函数）。
- 盛新庆，《计算电磁学要论》（第三版），科学出版社，2018（三大数值方法与混合法总纲）。
- 金建铭著，王建国译，《电磁场有限元方法》，西安电子科技大学出版社，1998（棱边元与弱形式）。
- 葛德彪、闫玉波，《电磁波时域有限差分方法》（第三版），西安电子科技大学出版社，2011（交错网格与稳定性条件）。
