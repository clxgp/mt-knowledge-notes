# 扩展傅里叶 DeepONet 与二维跨维贝叶斯大地电磁反演

> 本章对象是 Liao et al.（*Geophysical Journal International* 2026，246(1): ggag134，DOI [10.1093/gji/ggag134](https://doi.org/10.1093/gji/ggag134)）的 *Efficient 2-D trans-dimensional Bayesian inversion of MT data using an extended Fourier DeepONet Network*，EFDO 网络本身见其前作 Liao et al.（*Geophysics* 2025，90(2): F11–F25）。一句话：**用神经算子代替有限体积正演，用可增删节点的 Delaunay 参数化表示模型，用 RJMCMC 采样后验，输出一大批模型及其不确定性**。
>
> 本章配套可运行代码：[efdo_examples.py](../examples/efdo_examples.py)（只依赖 numpy 与 matplotlib，随机种子固定）。文中每个「代码实操」小节的代码都摘自该脚本，写出的运行输出都是真实运行结果，可以自己跑一遍逐个对照。

## 初学者路线与符号表

### 先说清这章在干什么

大地电磁（MT）反演的问题是：地表测到视电阻率和相位，想推断地下电阻率长什么样。传统做法是反复“猜一个地下模型 → 算它在地表的响应（正演）→ 和观测比 → 改模型”。贝叶斯做法更进一步：不只要一个模型，而要**所有与数据相容的模型各自有多可信**，这需要采样上百万个模型、每个都做一次正演，正演太慢就做不了。本章的三块拼图就是为解决这个矛盾：EFDO 让正演快约 300 倍，Delaunay 参数化让模型复杂度可变，RJMCMC 让采样能在不同维度之间跳。

### 阅读顺序与前置知识

建议按节顺序读，每节末尾都有代码实操，先跑代码、看图，再回头读公式会容易得多。需要的前置知识只有三样，都只需要直觉：

- **概率密度**：$p(x)$ 不是概率本身，而是“概率的密度”；$x$ 落在小区间 $[x,x+dx]$ 的概率约等于 $p(x)\,dx$。均匀分布的密度是常数 $1/\text{区间宽度}$，高斯分布的密度是钟形曲线。本章第 4 节会从头推。
- **傅里叶变换直觉**：任何信号都可以拆成不同波长的正弦/余弦波的叠加；傅里叶变换就是求“每个波长成分有多少”，逆变换是把它们加回去。第 2.3 节用 4 个点的信号把矩阵完整写出来手算。
- **矩阵乘法**：$(A\mathbf x)_i=\sum_jA_{ij}x_j$，即结果的第 $i$ 个分量是 $A$ 的第 $i$ 行与 $\mathbf x$ 逐分量相乘再求和。内积 $\mathbf a\cdot\mathbf b=\sum_ka_kb_k$ 是它的特例。

### 符号表

| 符号 | 含义 | 类型 / 维度 |
|---|---|---|
| $\mathbf E,\mathbf H$ | 电场、磁场 | 三维向量场，随空间位置变化 |
| $\sigma$ | 电导率（$\mathrm{S/m}$），$\sigma=1/\rho$ | 标量场或标量 |
| $\rho$ | 电阻率（$\Omega\cdot\mathrm m$） | 标量场或标量 |
| $\omega=2\pi f$ | 角频率，$f$ 是频率（Hz） | 标量 |
| $\mu_0$ | 真空磁导率，$4\pi\times10^{-7}\ \mathrm{H/m}$ | 常数 |
| $y,z$ | 剖面水平坐标、深度坐标（$z$ 向下） | 标量 |
| $\mathcal G$ | EFDO 神经算子（正演的替身） | 函数到函数的映射 |
| $R$ | 输入的二维电阻率模型 | $n_y\times n_z$ 矩阵 |
| $u$ | 输出的 MT 响应（视电阻率/相位） | $n_{\mathrm{Freq}}\times n_{\mathrm{Site}}$ 矩阵 |
| $\mathbf b,\mathbf t$ | DeepONet 的 branch、trunk 输出 | 长度 $p$ 的向量 |
| $\mathbf v_l$ | Fourier 层第 $l$ 层的特征场 | 空间网格上的向量/张量 |
| $R_\phi$ | 可学习谱乘子（$\phi$ 是网络参数） | 每个傅里叶模态一个复数 |
| $\theta_k$ | 一个跨维模型（全部未知量打包） | 维度 $3k$ |
| $k$ | Delaunay 节点个数，本身是未知数 | 整数，$k_{\min}\le k\le k_{\max}$ |
| $\mathbf c_i=(y_i,z_i)$ | 第 $i$ 个节点的位置 | 二维向量 |
| $\rho_i$ | 第 $i$ 个节点的电阻率值 | 标量 |
| $\mathbf d$ | 观测数据向量 | 长度 $N_d$（频率数 $\times$ 测点数 $\times$ 分量数） |
| $\sigma_i$ | 第 $i$ 个数据的噪声标准差（注意与电导率同名不同物） | 标量 |
| $\Phi(\theta_k)$ | 数据拟合泛函，越小拟合越好 | 标量，$\ge0$ |
| $p(\cdot\mid\cdot)$ | 条件概率密度，“给定右边时左边的密度” | 函数 |
| $q(\theta'\mid\theta)$ | 提议分布：当前在 $\theta$ 时提议 $\theta'$ 的密度 | 函数 |
| $\alpha$ | 接受概率 | 标量，$0\le\alpha\le1$ |
| $A$ | 节点位置可取的区域面积 | 标量 |
| $\Delta$ | 节点 $\log_{10}\rho$ 先验区间的宽度 | 标量 |

一个反复出现的记号约定：带撇号的量（如 $\theta'$、$\Phi'$）表示**提议的新模型**，不带撇号的是**当前模型**。

## 一句话主线

$$
\boxed{\;p(k,\mathbf c,\boldsymbol\rho\mid\mathbf d)\propto
\underbrace{e^{-\Phi(k,\mathbf c,\boldsymbol\rho)}}_{\text{似然：EFDO 正演}}
\underbrace{p(k)\,p(\mathbf c\mid k)\,p(\boldsymbol\rho\mid k)}_{\text{先验：节点数、位置、电阻率}}\;}
$$

逐符号读这条式子：左边 $p(k,\mathbf c,\boldsymbol\rho\mid\mathbf d)$ 是**后验密度**——看到数据 $\mathbf d$ 之后，节点数 $k$、节点位置集合 $\mathbf c$、节点电阻率集合 $\boldsymbol\rho$ 取各组值的可信程度。右边第一项 $e^{-\Phi}$ 是**似然**：模型预测与数据越接近，$\Phi$ 越小，这一项越大。第二组三项是**先验**：看数据之前对节点数、位置、电阻率的设定。符号 $\propto$ 读作“正比于”，意思是右边还差一个与模型无关的归一化常数（第 4.1 节解释为什么可以丢）。

三块拼图各解决一个问题：

- **EFDO** 解决“正演太贵”：贝叶斯采样要上百万次正演，网络前向比有限体积求解器快约 300 倍；
- **Delaunay 参数化** 解决“模型怎么表示”：节点数可变，复杂处自动加密、简单处自动平滑；
- **RJMCMC** 解决“维度可变时怎么采样”：birth/death 移动让链在不同参数维度之间跳跃。

与上一章 SSDR 对照：SSDR 是数值线性代数的降维，物理方程仍被真实求解，只给一个确定性模型；本章是算子学习 + 参数化降维，给后验分布，但结论依赖训练分布与先验设定。

## 1 物理层：二维正演的两个标量方程

### 1.1 从 Maxwell 方程组出发

取剖面为 $y$–$z$ 平面、走向为 $x$，即地下电阻率只随 $y,z$ 变、沿 $x$ 方向不变（二维假设）。时间因子取 $e^{i\omega t}$（场量随时间按 $e^{i\omega t}$ 振荡，$\partial/\partial t$ 换成乘 $i\omega$），忽略位移电流（MT 频段内传导电流远大于位移电流）。Maxwell 方程组化为

$$
\nabla\times\mathbf E=-i\omega\mu_0\mathbf H,\qquad
\nabla\times\mathbf H=\sigma\mathbf E.
$$

逐符号读：$\nabla\times$ 是旋度，度量场的“旋转/环流”；第一式是法拉第定律（磁场变化感生电场），第二式是安培定律（电流产生磁场，这里电流密度 $=\sigma\mathbf E$，即欧姆定律）。正演问题就是：给定 $\sigma(y,z)$ 和地表入射场，解这两式，求地表的 $\mathbf E,\mathbf H$，再算视电阻率与相位。

### 1.2 TE 模式：只剩一个标量 $E_x$

二维情形下场可以拆成两个互不耦合的模式。TE 模式（电场沿走向）只有 $E_x(y,z)$ 非零，磁场在剖面内：$\mathbf E=(E_x,0,0)$，$\mathbf H=(0,H_y,H_z)$。逐步代入：

第一步，对法拉第式取旋度，并用安培式替换 $\nabla\times\mathbf H$：

$$
\nabla\times\nabla\times\mathbf E
=-i\omega\mu_0\nabla\times\mathbf H
=-i\omega\mu_0\sigma\mathbf E.
$$

第二步，用恒等式 $\nabla\times\nabla\times\mathbf E=\nabla(\nabla\cdot\mathbf E)-\nabla^2\mathbf E$。TE 模式下 $\mathbf E$ 只有 $x$ 分量且不随 $x$ 变，所以 $\nabla\cdot\mathbf E=\partial E_x/\partial x=0$，只剩 $-\nabla^2\mathbf E$。代回并移项，取 $x$ 分量：

$$
\nabla^2E_x-i\omega\mu_0\sigma E_x=0,
\qquad\text{即}\qquad
\frac{\partial^2E_x}{\partial y^2}+\frac{\partial^2E_x}{\partial z^2}=i\omega\mu_0\sigma E_x.
$$

这是一个标量扩散方程：左边是 $E_x$ 的空间弯曲（拉普拉斯），右边正比于 $\omega\sigma E_x$。直觉上，$\omega$ 或 $\sigma$ 越大，场随深度衰减越快——这就是趋肤效应。衰减的特征深度叫趋肤深度 $\delta=\sqrt{2/(\omega\mu_0\sigma)}$，用 $\rho=1/\sigma$、$\omega=2\pi f$ 改写就是 MT 里常用的经验式 $\delta\approx503\sqrt{\rho/f}$（米）。

### 1.3 TM 模式：只剩一个标量 $H_x$，但 $\rho$ 在散度里面

TM 模式（磁场沿走向）只有 $H_x(y,z)$ 非零，电场在剖面内。由安培式 $\mathbf E=\rho\nabla\times\mathbf H$（$\rho=1/\sigma$），代入法拉第式 $\nabla\times\mathbf E=-i\omega\mu_0\mathbf H$，取 $x$ 分量并展开旋度的分量形式，得到

$$
\nabla\cdot\big(\rho\nabla H_x\big)-i\omega\mu_0H_x=0,
\qquad\text{即}\qquad
\frac{\partial}{\partial y}\left(\rho\frac{\partial H_x}{\partial y}\right)
+\frac{\partial}{\partial z}\left(\rho\frac{\partial H_x}{\partial z}\right)
=i\omega\mu_0H_x.
$$

与 TE 式对照，差别一目了然：TE 式里 $\sigma$ 只是乘在 $E_x$ 前的系数；TM 式里 $\rho$ 在散度内部、夹在两个导数之间。展开第一项用乘积法则：$\rho\,\partial^2H_x/\partial y^2+(\partial\rho/\partial y)(\partial H_x/\partial y)$，多出的 $(\partial\rho/\partial y)$ 项意味着**电阻率的横向突变（界面）直接进入方程**——这就是 TM 模式对横向电性边界更敏感、也更容易受静态位移影响的方程根源。

维度核对：$\omega\mu_0\sigma$ 的量纲是 $(\mathrm{rad/s})(\mathrm{H/m})(\mathrm{S/m})=\mathrm{m^{-2}}$，与 $\nabla^2$ 的 $\mathrm{m^{-2}}$ 一致；TM 式中 $\rho\nabla H_x$ 是电场量纲，再取散度与 $\omega\mu_0H_x$ 同量纲，两式都自洽。

### 1.4 离散后为什么贵

有限体积/有限差分离散后，两式都变成线性系统 $K(\sigma)\mathbf u=\mathbf b$：$K$ 是 $N\times N$ 稀疏矩阵（$N$ 是网格节点数，可达数万），$\mathbf u$ 是待求场量，$\mathbf b$ 由边界条件（入射场）形成。解一次不算贵，但贝叶斯采样要对每个提议模型、每个频率、两个模式各解一次，总量上百万次——这就是瓶颈，也是 EFDO 存在的理由。

### 代码实操 1：趋肤深度

```python
import numpy as np

mu0 = 4 * np.pi * 1e-7          # 真空磁导率
for f in [0.1, 1, 10, 100]:     # 频率（Hz）：从低到高
    rho = 100.0                 # 均匀大地电阻率 100 ohm-m
    delta = np.sqrt(2 / ((2 * np.pi * f) * mu0 / rho))  # 趋肤深度公式
    print(f, round(delta, 1))   # 打印频率与趋肤深度（米）
```

运行输出：

```text
0.1 15915.5
1 5032.9
10 1591.5
100 503.3
```

看输出理解什么：频率每升高 10 倍，趋肤深度缩小到约 $1/\sqrt{10}\approx0.32$ 倍；100 Hz 只能“看见”约 500 米深，0.1 Hz 能看到约 16 公里。这解释了为什么 MT 数据里高频约束浅部、低频约束深部，也解释了第 2 节 EFDO 为什么必须把频率作为输入——同一地下模型在不同频率下的响应完全不同。

## 2 EFDO：学习正演算子本身

### 2.1 算子映射：函数进，函数出

原文式（1）把 EFDO 写成

$$
\mathcal G:\big(R(n_y,n_z),\,f\big)\longmapsto u(n_{\mathrm{Freq}},\,n_{\mathrm{Site}}),
$$

逐符号读：$\mathcal G$ 是要学的映射；输入 $R$ 是二维电阻率模型，离散在 $n_y\times n_z$ 网格上（水平 $n_y$ 个、深度 $n_z$ 个格点）；$f$ 是频率；输出 $u$ 是响应矩阵，行是频率（$n_{\mathrm{Freq}}$ 个）、列是测点（$n_{\mathrm{Site}}$ 个），元素是视电阻率、相位或两者。注意学的不是“某一个模型的响应”，而是**从电阻率函数到响应函数的算子**——输入本身是一个函数（整个地下模型），这正是 DeepONet/FNO 类神经算子与普通回归网络的区别：普通网络学 $\mathbb R^n\to\mathbb R^m$，算子网络学“函数 $\to$ 函数”，离散网格只是函数的采样。

维度感受：一个具体设置中，训练模型核心区 $48\times56$ 网格（输入 2688 个数），输出 TE/TM 视电阻率与相位，16 个频率、39 个测点（输出 $16\times39\times4=2496$ 个数）；块状异常数据 30000 个训练样本、6000 个测试样本，标签由 Julia 编写的二维 MT 有限体积求解器计算。也就是说，离线先用真求解器算 30000 次，换在线每次预测只做一次网络前向。

### 2.2 Branch/Trunk：DeepONet 的骨架与内积展开

经典 DeepONet 把算子写成

$$
\mathcal G(\sigma)(y)\approx\sum_{k=1}^{p}b_k(\sigma)\,t_k(y),
$$

逐符号读：$\sigma$ 是输入函数（电导率/电阻率模型），$y$ 是查询点（这里可理解为某个频率+测点组合）；$b_k(\sigma)$ 是 branch 网的第 $k$ 个输出，只依赖输入函数；$t_k(y)$ 是 trunk 网的第 $k$ 个输出，只依赖查询点；$p$ 是模板个数。把求和号展开，就是内积的逐分量形式：

$$
\mathcal G(\sigma)(y)\approx b_1t_1+b_2t_2+\cdots+b_pt_p=\mathbf b\cdot\mathbf t.
$$

直觉：trunk 网给出 $p$ 个“基函数模板”在查询点 $y$ 的取值，branch 网根据输入模型给出每个模板的权重，预测就是模板的加权和——和傅里叶级数“系数 $\times$ 基函数再求和”是同一种结构，只不过模板是学出来的。

手算（$p=3$）：$\mathbf b=(0.5,-1,2)$、$\mathbf t=(3,0.2,0.1)$，逐分量乘积为 $(1.5,-0.2,0.2)$，求和得 $1.5-0.2+0.2=1.5$。其理论依据是算子万有逼近定理：足够宽的 branch/trunk 可以逼近紧集上的连续算子。

EFDO 的做法是把电阻率模型与频率分别经线性变换升维，

$$
\mathbf a=\operatorname{Branch}(Rho),\qquad
\mathbf b=\operatorname{Trunk}(Freq),
$$

再逐元素相乘融合（$\mathbf a\odot\mathbf b$，第 $k$ 个分量是 $a_kb_k$）——频率特征去调制电阻率特征，因为同一电阻率结构在不同频率下被“看见”的深度完全不同（回想趋肤深度）。融合后不直接输出，而是送入 Fourier 层继续处理整个空间特征场。

### 代码实操 2：内积与逐元素融合

```python
import numpy as np

b = np.array([0.5, -1.0, 2.0])   # branch 输出：编码输入模型
t = np.array([3.0, 0.2, 0.1])    # trunk 输出：编码查询点
print("逐分量乘积 =", b * t)      # 对应手算的 (1.5, -0.2, 0.2)
print("内积 =", np.dot(b, t))     # 逐分量乘积求和，应为 1.5
a = np.array([1.0, 2.0, 3.0])         # 电阻率特征（示意）
freq = np.array([0.5, 0.5, 2.0])      # 频率特征（示意）
print("逐元素融合 =", a * freq)        # 应为 [0.5, 1.0, 6.0]
```

运行输出（脚本例子 a）：逐分量乘积 `[1.5, -0.2, 0.2]`，内积 `1.5`，逐元素融合 `[0.5, 1.0, 6.0]`。看输出理解什么：内积把两个长度 $p$ 的向量压成一个数——DeepONet 每预测一个查询点就做一次这样的内积；逐元素融合则保持向量长度不变，是“调制”而不是“汇总”。

### 2.3 Fourier 层：谱卷积 = 全局积分

FNO 型谱卷积层为

$$
\mathbf v_{l+1}
=\varsigma\Bigl(W\mathbf v_l+
\mathcal F^{-1}\big(R_\phi\cdot\mathcal F(\mathbf v_l)\big)\Bigr),
$$

逐符号读：$\mathbf v_l$ 是第 $l$ 层的特征场（空间网格上每个点一个特征向量）；$\mathcal F$ 是傅里叶变换，把空间信号换成各波长成分的复振幅；$R_\phi$ 是可学习谱乘子，每个模态乘一个学出来的复数（只保留低频模态，高频直接丢弃）；$\mathcal F^{-1}$ 变回空间域；$W\mathbf v_l$ 是局域线性通路（逐点矩阵乘法）；$\varsigma$ 是非线性激活函数（如 ReLU）。括号里两条通路相加：一条管全局平滑作用，一条管局域细节。

物理对应：MT 场是扩散场，一个深部导体在地表的响应是宽缓的，低频谱模态正好表达这种长程平滑作用；截断高频模态相当于强制响应平滑；$W$ 通路保留局域细节，防止浅部小异常被谱截断抹掉。

#### 把傅里叶变换写成矩阵：4 点手算

初学者最容易卡在“傅里叶变换到底算了什么”。对 4 个采样点 $\mathbf v=(v_0,v_1,v_2,v_3)$，离散傅里叶变换（DFT）就是一次矩阵乘法 $\mathbf V=F\mathbf v$，其中 $F_{mn}=e^{-2\pi i mn/4}$（$m$ 是模态编号，$n$ 是采样点编号）。把 $e^{-2\pi i/4}=-i$ 代入，矩阵显式为

$$
F=\begin{bmatrix}
1&1&1&1\\
1&-i&-1&i\\
1&-1&1&-1\\
1&i&-1&-i
\end{bmatrix}.
$$

逐行读：第一行全是 1，所以 $V_0=v_0+v_1+v_2+v_3$ 是信号总和（直流模态，即平均值的 4 倍）；第二行是波长为 4 个采样点的波（一阶模态）；第三行 $1,-1,1,-1$ 是逐点正负交替的最快振荡（最高频模态）；第四行是第二行的共轭。对实信号 $V_3=\overline{V_1}$，信息重复，所以 numpy 的 `rfft` 只返回前 3 个。

手算 $\mathbf v=(1,2,3,4)$：

$$
V_0=1+2+3+4=10,\qquad
V_1=1-2i-3+4i=-2+2i,\qquad
V_2=1-2+3-4=-2.
$$

设谱乘子把直流模态乘 $0.5$、一阶模态乘 $0.5i$（复数乘法 = 旋转相位并缩放幅度）、最高频模态截断为 0：

$$
V_0'=5,\qquad
V_1'=(-2+2i)\times0.5i=-i+i^2=-1-i,\qquad
V_2'=0.
$$

逆变换公式是 $v_n=\frac14\big[V_0+2\operatorname{Re}\big(V_1e^{i\pi n/2}\big)+V_2(-1)^n\big]$（系数 2 来自共轭模态的合并）。逐点代入：

- $n=0$：$\frac14[5+2\operatorname{Re}(-1-i)+0]=\frac14(5-2)=0.75$；
- $n=1$：$(-1-i)e^{i\pi/2}=(-1-i)i=1-i$，实部 1，$\frac14(5+2)=1.75$；
- $n=2$：$(-1-i)e^{i\pi}=1+i$，实部 1，$\frac14(5+2)=1.75$；
- $n=3$：$(-1-i)e^{3i\pi/2}=-1+i$，实部 $-1$，$\frac14(5-2)=0.75$。

得到 $(0.75,\ 1.75,\ 1.75,\ 0.75)$。观察发生了什么：原信号单调上升 $(1,2,3,4)$，处理后变成中间隆起、两端低的平滑形状——直流减半压低了整体水平，一阶模态的相位旋转把峰值位置挪到了中间，高频截断去掉了逐点跳变的成分。这就是谱卷积的全部动作：在频域里改每个波长成分的幅度和相位，再变回空间域。它等价于一个全局卷积核，所以一层就能让每个输出位置感受到全域电阻率——这是普通小卷积核 CNN 需要堆很多层才能做到的。

### 代码实操 3：谱卷积与手算对照

```python
import numpy as np

v = np.array([1.0, 2.0, 3.0, 4.0])       # 输入信号：4 个采样点
V = np.fft.rfft(v)                        # 实信号傅里叶变换：4 个实数 -> 3 个复数
print("rfft(v) =", V)                     # 应为 [10, -2+2j, -2]，与手算一致
multiplier = np.array([0.5, 0.5j, 0.0])   # 谱乘子：直流减半、一阶旋转相位、高频截断
V_filtered = V * multiplier               # 频域逐模态相乘
print("乘子作用后 =", V_filtered)          # 应为 [5, -1-1j, 0]
v_out = np.fft.irfft(V_filtered, n=4)     # 逆变换回空间域，n=4 是原信号长度
print("irfft 结果 =", v_out)              # 应为 [0.75, 1.75, 1.75, 0.75]
```

运行输出（脚本例子 b）：`rfft(v) = [10.+0.j -2.+2.j -2.+0.j]`，乘子作用后 `[5.+0.j -1.-1.j -0.+0.j]`，`irfft 结果 = [0.75 1.75 1.75 0.75]`，与上面手算逐项一致。脚本还画了下图。

![谱卷积前后对比：左图信号形状，右图各傅里叶模态幅值](../assets/efdo-spectral-convolution.svg)

图注：左图蓝线是输入信号 $(1,2,3,4)$，橙线是谱卷积后 $(0.75,1.75,1.75,0.75)$；右图是三个模态的幅值 $|V|$ 变换前后——直流模态从 10 降到 5，一阶模态从约 2.83 降到约 1.41，最高频模态从 2 截断为 0。看图理解什么：谱卷积不是逐点修改信号，而是先把信号拆成波长成分、逐个调整、再拼回去；每个输出点都用到了全部输入点的信息（全局性）。

### 2.4 U-Fourier 与输出映射

U-Fourier 层把 UNet 的下采样/上采样与谱卷积结合：下采样看大尺度背景与深部趋势，上采样恢复浅部局域异常，跳跃连接把细节带回来。MT 响应同时受浅部小异常和深部大构造控制，单尺度网络难以兼顾。

最后映射层 $Q$ 与位置网络 $Loc$ 把特征场变换到目标维度：$n_{\mathrm{Freq}}\times n_{\mathrm{Site}}$ 的响应矩阵。

### 2.5 训练数据：块状异常与高斯随机场

训练样本有两类：

- **块状异常**：均匀背景中嵌入随机大小、位置、电阻率的矩形异常体，代表尖锐边界的地质模型；
- **高斯随机场（GRF）**：

$$
\log\rho(\mathbf x)=\mu+\sum_kA_k\cos\big(\mathbf k\cdot\mathbf x+\varphi_k\big),
$$

逐符号读：$\mathbf x=(y,z)$ 是空间位置；$\mu$ 是平均 $\log\rho$；求和遍历一组波矢 $\mathbf k$（方向和波长各异的平面波）；$A_k$ 是随机振幅、$\varphi_k$ 是随机相位，两者的统计规律由功率谱密度决定。相关长度控制异常尺度：谱越集中于低波数（长波长），模型越平滑、异常越大。GRF 代表连续变化的地质介质。注意这里对 $\log\rho$ 建模而不是 $\rho$ 本身，因为电阻率跨数量级变化（$1$ 到 $10^4\ \Omega\cdot\mathrm m$），取对数后数值范围压缩到 $[0,4]$，网络更容易学。

训练是监督学习（形式示意，原文损失权重以论文为准）：

$$
\min_\theta\sum_s\big\|\mathcal G_\theta(R^{(s)},f)-u_{\mathrm{FV}}^{(s)}\big\|^2,
$$

逐符号读：$\theta$ 是全部网络参数；$s$ 遍历训练样本；$R^{(s)}$ 是第 $s$ 个电阻率模型；$u_{\mathrm{FV}}^{(s)}$ 是有限体积求解器算出的真响应（标签）；$\|\cdot\|^2$ 是所有输出元素误差平方和。训练就是调 $\theta$ 让网络输出尽量贴近真求解器。

本质是**成本摊销**：离线用有限体积求解器算几万个模型训练网络，在线反演时只做网络前向。作者报告 EFDO 预测误差在 $5\%$ 内、相对有限体积求解器约 300 倍加速（2025 年前作报告约 200 倍）。

代价同样清楚：网格、测点、频率几何固定，模型类型必须落在训练分布内。作者明确指出 EFDO 主要在平滑变化模型上训练，尖锐电阻率对比需要专门数据集；跨域实验（用 GRF 训练、反演块状模型等）正是用来检验这种分布外（OOD）风险。

## 3 Delaunay 参数化：维度本身成为未知数

### 3.1 模型长什么样

一个跨维模型写成

$$
\theta_k=\big\{k,\ \mathbf c_i=(y_i,z_i),\ \rho_i\big\}_{i=1}^{k},
$$

逐符号读：$k$ 是节点个数；第 $i$ 个节点有位置 $\mathbf c_i=(y_i,z_i)$（2 个数）和电阻率值 $\rho_i$（1 个数）；下标 $i=1,\dots,k$ 表示这样的节点有 $k$ 个。总参数维度是 $3k$，而 $k$ 本身未知——这就是“跨维”（trans-dimensional）：未知量的个数也是未知量。操作流程：

1. 节点在核心区随机生成并赋电阻率；
2. Delaunay 三角剖分，三角形内线性插值到细网格；
3. 每个正演网格单元的电阻率取其重叠细网格的加权平均；
4. 得到的电阻率网格送入 EFDO 算响应。

为什么这样参数化？固定网格参数化（如 $48\times56=2688$ 个单元各一个电阻率）维度太高，采样混不动，且每个单元都被迫“有话说”；节点参数化只在需要的地方放节点：结构复杂处节点密（能表达细节），结构简单处节点疏（自动平滑），复杂度由数据决定而不是人事先定死。

### 3.2 重心坐标：插值权重从哪来

三角形内任意一点的电阻率是三个顶点值的加权平均，权重叫重心坐标。权重不是拍脑袋定的，而是解一个线性方程组：设三角形顶点为 $\mathbf p_1,\mathbf p_2,\mathbf p_3$，待插值点为 $\mathbf x$，权重 $w_1,w_2,w_3$ 满足

$$
w_1\mathbf p_1+w_2\mathbf p_2+w_3\mathbf p_3=\mathbf x,\qquad
w_1+w_2+w_3=1.
$$

第一式是二维向量方程（$y$、$z$ 两个分量各一个方程），加上权重和为 1，共 3 个方程、3 个未知数，恰好可解。权重和为 1 保证：若三个顶点值都等于常数 $c$，插值结果也是 $c$。点在三角形内部时三个权重都在 $[0,1]$ 内，且离哪个顶点越近、对应权重越大。

手算：三角形节点 $(0,0)$、$(10,0)$、$(0,10)$，$\log_{10}\rho$ 分别为 $1,2,3$，待插值点 $(2,3)$。方程组逐分量写开：

$$
\begin{cases}
0\cdot w_1+10w_2+0\cdot w_3=2 & (y\text{ 分量})\\
0\cdot w_1+0\cdot w_2+10w_3=3 & (z\text{ 分量})\\
w_1+w_2+w_3=1 & (\text{权重和})
\end{cases}
$$

由第一式 $w_2=0.2$，第二式 $w_3=0.3$，第三式 $w_1=1-0.2-0.3=0.5$。于是

$$
\log_{10}\rho=0.5\times1+0.2\times2+0.3\times3=1.8,\qquad
\rho=10^{1.8}\approx63\ \Omega\cdot\mathrm m.
$$

注意插值是在 $\log_{10}\rho$ 上做的（节点值按 $\log_{10}$ 归一化），所以结果是几何平均意义的加权，而不是电阻率本身的算术平均。

与 Voronoi 参数化对比：Voronoi 单元内电阻率恒定、边界跳变，适合尖锐界面；Delaunay 节点值连续插值，模型天然平滑，与 GRF 型先验和 EFDO 的平滑训练分布更一致。作者因此在所有算例中统一用 Delaunay，包括本有尖锐对比的模型——这是为网络一致性付出的表达代价，要意识到。

合成算例先验：节点数 $k\in[30,200]$，电阻率 $\rho\in[1,10^4]\ \Omega\cdot\mathrm m$，节点位置 $y\in[-4800,4800]\ \mathrm m$、$z\in[0,6000]\ \mathrm m$，坐标按千米归一化、电阻率按 $\log_{10}$ 归一化。

### 代码实操 4：重心权重与 Delaunay 电阻率图

```python
import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation

# 手算例子：解线性方程组求重心权重
vertices = np.array([[0.0, 10.0, 0.0],    # 三个顶点的 y 坐标
                     [0.0, 0.0, 10.0]])   # 三个顶点的 z 坐标
A = np.vstack([vertices, np.ones(3)])     # 系数矩阵：前两行是坐标，第三行全 1
rhs = np.array([2.0, 3.0, 1.0])           # 右端项：待插值点 (2,3) 与权重和 1
w = np.linalg.solve(A, rhs)               # 解方程组
print("重心权重 w =", w)                   # 应为 [0.5, 0.2, 0.3]
print("插值 log10(rho) =", w @ np.array([1.0, 2.0, 3.0]))  # 应为 1.8

# 二维例子：40 个随机节点 -> Delaunay 剖分 -> 细网格插值
rng = np.random.default_rng(20261219)     # 固定种子
y = rng.uniform(-4800, 4800, 40)          # 节点水平位置（米）
z = rng.uniform(0, 6000, 40)              # 节点深度（米）
triang = Triangulation(y / 1000, z / 1000)  # 三角剖分（统一用千米）
print("节点数 = 40，三角形数 =", len(triang.triangles))
```

运行输出（脚本例子 c）：重心权重 `[0.5, 0.2, 0.3]`，插值 $\log_{10}\rho$ 为 `1.8`（浮点显示 1.7999999999999998），$\rho\approx63.1\ \Omega\cdot\mathrm m$；40 个节点剖分出 70 个三角形。脚本给节点赋了“背景 $\log_{10}\rho=2$ 加一个深部低阻异常”的值，插值成细网格后画出下图。

![Delaunay 三角剖分插值的 log10 电阻率剖面](../assets/efdo-delaunay-resistivity.svg)

图注：黑点是 40 个节点，白线是 Delaunay 三角形边，颜色是插值得到的 $\log_{10}\rho$（黄色低阻、深紫高阻），纵轴深度向下。看图理解什么：颜色在每个三角形内线性渐变、跨三角形边连续但斜率突变；低阻异常中心偏离预设位置，是因为异常附近恰好节点稀疏——节点疏密直接决定模型能表达的细节，这正是跨维采样要让数据来决定节点分布的原因。图边缘白色缺口是节点凸包之外没有三角形覆盖、无法插值的区域。

## 4 后验分布：似然与三层先验

### 4.1 贝叶斯公式从条件概率定义推导

先把地基打牢。条件概率的定义是

$$
p(\theta\mid\mathbf d)=\frac{p(\theta,\mathbf d)}{p(\mathbf d)},
$$

读法：“已知数据 $\mathbf d$ 时模型 $\theta$ 的密度”等于“模型与数据的联合密度”除以“数据的边缘密度”。联合密度又可以按链式法则拆成 $p(\theta,\mathbf d)=p(\mathbf d\mid\theta)p(\theta)$（先抽模型、再由模型生成数据），代入得贝叶斯公式

$$
p(\theta\mid\mathbf d)=\frac{p(\mathbf d\mid\theta)\,p(\theta)}{p(\mathbf d)},
\qquad
p(\mathbf d)=\int p(\mathbf d\mid\theta)p(\theta)\,d\theta.
$$

分母 $p(\mathbf d)$ 是对所有模型积分的归一化常数，只依赖数据、不依赖具体模型 $\theta$。采样时我们只需要比较不同模型的后验密度之比，分母在比值中约掉，所以可以写成正比形式

$$
p(\theta\mid\mathbf d)\propto p(\mathbf d\mid\theta)\,p(\theta)
=\text{似然}\times\text{先验}.
$$

这不是偷懒：$p(\mathbf d)$ 的积分在跨维空间里根本算不出来（要对所有 $k$ 和所有节点构型积分），而 MCMC 采样恰恰只需要未归一化的密度——这是第 5 节整套方法的出发点。

把 $\theta=(k,\mathbf c,\boldsymbol\rho)$ 代入，并按链式法则拆先验 $p(k,\mathbf c,\boldsymbol\rho)=p(k)p(\mathbf c\mid k)p(\boldsymbol\rho\mid k)$（先定节点数，再定位置，再定电阻率），得跨维后验

$$
p(k,\mathbf c,\boldsymbol\rho\mid\mathbf d)
\propto p(\mathbf d\mid k,\mathbf c,\boldsymbol\rho)\,
p(k)\,p(\mathbf c\mid k)\,p(\boldsymbol\rho\mid k).
$$

### 4.2 三层先验逐项读

原文把先验拆成节点数、节点电阻率、节点位置三部分。节点数先验在 $[k_{\min},k_{\max}]$ 上均匀（原文式（8））：

$$
p(k)=\begin{cases}\dfrac{1}{k_{\max}-k_{\min}}=\dfrac{1}{\Delta k},&k_{\min}\le k\le k_{\max}\\[4pt]0,&\text{其他},\end{cases}
$$

读法：区间内每个 $k$ 同等可信，区间外概率为零（硬约束）。合成算例 $k\in[30,200]$，$\Delta k=170$，$p(k)=1/170\approx0.00588$。（严格说 $k$ 是整数、均匀分布应为 $1/171$，但 birth/death 接受率里只用到 $p(k+1)/p(k)=1$，这个常数不影响采样。）

节点电阻率先验同样均匀。单个节点的密度是 $1/(\rho_{\max}-\rho_{\min})$，$k$ 个节点相互独立，联合密度连乘：

$$
p(\boldsymbol\rho\mid k)=\prod_{i=1}^{k}\frac{1}{\rho_{\max}-\rho_{\min}}
=\left(\frac{1}{\rho_{\max}-\rho_{\min}}\right)^k
=\frac{1}{(\Delta\rho)^k}.
$$

注意指数 $k$：每多一个节点，先验密度就多乘一个 $1/\Delta\rho$ 因子——这是跨维模型自动受罚的来源之一（见第 5 节）。位置先验 $p(\mathbf c\mid k)$ 同理：节点在面积 $A$ 的区域内均匀分布，单个节点密度 $1/A$；节点无序时还要乘组合因子 $k!$（$k$ 个节点的排列方式数），即 $p(\mathbf c\mid k)=k!/A^k$，第 5.3 节会用到。

### 4.3 高斯似然与 $\Phi$ 的来历

假设观测 = 模型预测 + 高斯噪声，各数据独立：第 $i$ 个数据的噪声标准差为 $\sigma_i$，则

$$
p(d_i\mid\theta_k)=\frac{1}{\sqrt{2\pi}\sigma_i}
\exp\left[-\frac{\big(d_i-F_i(\theta_k)\big)^2}{2\sigma_i^2}\right],
$$

逐符号读：$F_i(\theta_k)$ 是 EFDO 对模型 $\theta_k$ 预测的第 $i$ 个响应；$d_i-F_i$ 是残差；残差除以 $\sigma_i$ 是标准化残差（“差了几个标准差”）；指数里的负二次型让残差越大密度越小；前面的 $1/(\sqrt{2\pi}\sigma_i)$ 是归一化常数，保证密度积分等于 1。$N_d$ 个数据独立，似然连乘，取对数把连乘变连加：

$$
\log p(\mathbf d\mid\theta_k)
=-\sum_i\log(\sqrt{2\pi}\sigma_i)
-\frac12\sum_i\left(\frac{d_i-F_i(\theta_k)}{\sigma_i}\right)^2.
$$

第一项与模型无关（$\sigma_i$ 是事先给定的误差水平），定义第二项的求和为数据拟合泛函

$$
\Phi(\theta_k)=\frac12\sum_i
\left(\frac{d_i-F_{\mathrm{EFDO},i}(\theta_k)}{\sigma_i}\right)^2,
\qquad\text{于是}\qquad
p(\mathbf d\mid\theta_k)\propto e^{-\Phi(\theta_k)}.
$$

数值感受：若每个标准化残差都约等于 1（拟合到噪声水平），$\Phi\approx N_d/2$。手算小例子：3 个数据，残差 $(0.1,-0.1,0.2)$，$\sigma=(0.1,0.1,0.2)$，标准化残差恰为 $(1,-1,1)$，$\Phi=\frac12(1+1+1)=1.5$，似然正比于 $e^{-1.5}\approx0.223$。

合成数据加 $5\%$ 视电阻率噪声、$2\%$ 相位噪声；COPROD2 实测数据经试算选误差下限为视电阻率 $10\%$、相位 $5\%$。$\sigma_i$ 取多大直接决定 $\Phi$ 的尺度、进而决定后验宽窄，这是第 7 节批判的重点之一。

与 SSDR 章对照：那里的目标函数 $\phi_d+\lambda\phi_m$ 是高斯似然加高斯光滑先验的负对数后验，Gauss–Newton 找众数点；这里先验换成“节点数 + 位置 + 电阻率”的均匀先验，且要采样整个后验。正则化参数 $\lambda$ 消失了，但先验边界（$k$ 范围、电阻率范围、误差下限）接替它成为人为设定的关键量。

### 代码实操 5：$\Phi$ 的逐项计算

```python
import numpy as np

d = np.array([2.1, 1.9, 3.2])        # 3 个观测数据（示意）
pred = np.array([2.0, 2.0, 3.0])     # 模型预测（真实流程中由 EFDO 给出）
sigma = np.array([0.1, 0.1, 0.2])    # 每个数据的噪声标准差
resid = d - pred                     # 残差
std_resid = resid / sigma            # 标准化残差：差了几个标准差
phi = 0.5 * np.sum(std_resid ** 2)   # 数据拟合泛函
print("残差 =", resid)                # 应为 [0.1, -0.1, 0.2]
print("标准化残差 =", std_resid)      # 应为 [1., -1., 1.]
print("Phi =", phi)                  # 应为 1.5
print("似然正比于 exp(-Phi) =", np.exp(-phi))  # 约 0.2231
```

运行输出：残差 `[0.1, -0.1, 0.2]`，标准化残差 `[1., -1., 1.]`，`Phi = 1.5`，$e^{-\Phi}\approx0.2231$。看输出理解什么：$\Phi$ 只看标准化残差——同样是差 0.2，$\sigma=0.2$ 的数据只贡献 $\frac12$，若 $\sigma=0.1$ 则贡献 $\frac12\times2^2=2$，是 4 倍。误差水平 $\sigma_i$ 设得越小，数据对模型的约束越苛刻。

## 5 RJMCMC：birth / death / move / change

### 5.1 四种提议

采样中节点数、位置、电阻率按 birth-death-move-change 规则更新，每次更新后重新插值成电阻率网格并做 EFDO 正演：

- **birth**：新增一个节点，$k\to k+1$，维度 $3k\to3k+3$；
- **death**：删掉一个节点，$k\to k-1$；
- **move**：移动一个节点位置，维度不变；
- **change**：改变一个节点电阻率，维度不变。

直觉上这像在编辑一份节点清单：加一行、删一行、改一行位置、改一行数值。每编辑一次就用接受率决定“这次编辑算不算数”，算数的编辑让模型分布逐渐变成后验分布。

### 5.2 先懂普通 MH：细致平衡为什么保证采样正确

先看同维度的 Metropolis–Hastings（MH）。目标是构造一条马尔可夫链，使它长期停留在各状态的时间比例正比于后验密度 $p(\theta\mid\mathbf d)$。保证这一点的充分条件叫细致平衡：任意两状态 $\theta,\theta'$ 之间，正向与反向的概率流相等，

$$
p(\theta\mid\mathbf d)\,P(\theta\to\theta')
=p(\theta'\mid\mathbf d)\,P(\theta'\to\theta),
$$

其中转移概率 $P(\theta\to\theta')=q(\theta'\mid\theta)\alpha(\theta\to\theta')$（先按提议分布 $q$ 提议，再以概率 $\alpha$ 接受）。把后验写成未归一化形式 $p(\theta\mid\mathbf d)\propto\pi(\theta)$（$\pi=$ 似然 $\times$ 先验），细致平衡要求

$$
\frac{\alpha(\theta\to\theta')}{\alpha(\theta'\to\theta)}
=\frac{\pi(\theta')\,q(\theta\mid\theta')}{\pi(\theta)\,q(\theta'\mid\theta)}.
$$

取 $\alpha=\min\{1,\text{右端比值}\}$ 恰好满足：若比值 $r\ge1$，正向必接受（$\alpha=1$）、反向以概率 $1/r$ 接受，比值关系成立；若 $r<1$ 则反之。于是 MH 接受率

$$
\alpha=\min\left\{1,\;
\frac{p(\mathbf d\mid\theta')}{p(\mathbf d\mid\theta)}
\cdot\frac{p(\theta')}{p(\theta)}
\cdot\frac{q(\theta\mid\theta')}{q(\theta'\mid\theta)}\right\}.
$$

注意归一化常数 $p(\mathbf d)$ 在比值中约掉——这就是 4.1 节说“分母可丢”的兑现处。

### 5.3 跨维推广：可逆跳跃接受率四项逐项读

普通 MH 只能在同维度空间提议。跨维时用 Green 的可逆跳跃接受率，多出一项雅可比：

$$
\alpha=\min\left\{1,\;
\underbrace{\frac{p(\mathbf d\mid\theta')}{p(\mathbf d\mid\theta)}}_{\text{似然比}}
\cdot\underbrace{\frac{p(\theta')}{p(\theta)}}_{\text{先验比}}
\cdot\underbrace{\frac{q(\theta\mid\theta')}{q(\theta'\mid\theta)}}_{\text{提议比}}
\cdot\underbrace{|J|}_{\text{雅可比}}\right\},
$$

四项逐项读：

- **似然比**：新模型拟合数据的程度相对旧模型的变化，高斯似然下等于 $e^{-(\Phi'-\Phi)}$；
- **先验比**：新模型在先验下的密度相对旧模型的变化，节点增删时主要来自 $1/\Delta\rho$、$k!/A^k$ 这类因子；
- **提议比**：反向提议密度除以正向提议密度，修正“提议机制本身不对称”带来的偏差——例如 birth 时新节点从先验抽、death 时随机删一个，两边抽法不同，必须用这一项对齐；
- **雅可比 $|J|$**：维度变换时体积元的缩放因子。birth/death 直接增删参数（新参数就是新节点的位置与值，不做变量替换）时通常 $|J|=1$。

这个公式的来历仍是细致平衡：链从 $\theta$ 跳到 $\theta'$ 的概率流，要等于反向跳跃的概率流，维度不同时靠提议比和雅可比把两边的“体积元”对齐。

### 5.4 手算：奥卡姆剃刀从哪来（birth 抵消的逐步代数）

设定提议规则：birth 时新节点位置在面积 $A$ 上均匀抽（密度 $1/A$）、$\log_{10}\rho$ 在宽度 $\Delta$ 上均匀抽（密度 $1/\Delta$）；death 时从 $k+1$ 个节点中等概率删一个（概率 $1/(k+1)$）；两种移动被选中的概率相同（在提议比中约掉）。节点无序，位置先验 $p(\mathbf c\mid k)=k!/A^k$，电阻率先验（在 $\log_{10}\rho$ 尺度）$p(\boldsymbol\rho\mid k)=1/\Delta^k$，节点数先验比 $p(k+1)/p(k)=1$。

第一步，先验比。birth 后 $k\to k+1$：

$$
\frac{p(\theta')}{p(\theta)}
=\frac{p(k+1)}{p(k)}
\cdot\frac{(k+1)!/A^{k+1}}{k!/A^k}
\cdot\frac{1/\Delta^{k+1}}{1/\Delta^k}
=1\cdot\frac{k+1}{A}\cdot\frac{1}{\Delta}
=\frac{k+1}{A\Delta}.
$$

其中 $(k+1)!/k!=k+1$，$A^k/A^{k+1}=1/A$，$\Delta^k/\Delta^{k+1}=1/\Delta$。

第二步，提议比。正向 birth 的提议密度是 $(1/A)(1/\Delta)$；反向 death 的提议概率是 $1/(k+1)$：

$$
\frac{q(\theta\mid\theta')}{q(\theta'\mid\theta)}
=\frac{1/(k+1)}{(1/A)(1/\Delta)}
=\frac{A\Delta}{k+1}.
$$

第三步，两者相乘恰好抵消（$(k+1)/(A\Delta)\times A\Delta/(k+1)=1$），雅可比为 1，接受率只剩似然比：

$$
\alpha_{\mathrm{birth}}=\min\big\{1,\ e^{-(\Phi'-\Phi)}\big\}.
$$

death 是 birth 的逆操作，同理可得 $\alpha_{\mathrm{death}}=\min\{1,e^{-(\Phi'-\Phi)}\}$。抵消的关键前提是**新节点从先验抽**：提议密度恰好等于先验密度，两者互为倒数。若新节点电阻率改从当前模型附近的高斯抽，提议比不再与先验比抵消，必须把高斯密度算进公式。

数值感受：新增节点让 $\Phi$ 从 60 降到 55，似然比 $e^5\approx148$，必接受；若 $\Phi$ 反而升高 2，接受概率 $e^{-2}\approx0.135$；升高 5 则只有 $e^{-5}\approx0.0067$。

那“自动偏好简单模型”体现在哪？不在单步接受率里，而在链的停留时间里：多一个节点就多一份先验体积，随机加的节点通常不能持续改善拟合，链很快会通过 death 把它删掉；只有真正被数据需要的结构附近，节点才能长期存活。于是 $k$ 的后验分布偏向“够用但不过剩”的复杂度。但要强调：这依赖 $k\in[30,200]$ 等先验边界，并非完全由数据决定——先验范围设错，后验 $k$ 就被截断。

move/change 若用对称高斯提议且不越界，先验比与提议比都是 1，接受率同样只剩 $\min\{1,e^{-\Delta\Phi}\}$。越界提议直接拒绝（先验为零）。

### 代码实操 6：接受率曲线

```python
import numpy as np

for dphi in [-5.0, -2.0, 0.0, 2.0, 5.0]:   # DeltaPhi：负=拟合变好，正=变差
    alpha = min(1.0, np.exp(-dphi))          # 接受概率公式
    print(f"DeltaPhi = {dphi:+.1f} -> alpha = {alpha:.4f}")
```

运行输出（脚本例子 d）：

```text
DeltaPhi = -5.0 -> alpha = 1.0000
DeltaPhi = -2.0 -> alpha = 1.0000
DeltaPhi = +0.0 -> alpha = 1.0000
DeltaPhi = +2.0 -> alpha = 0.1353
DeltaPhi = +5.0 -> alpha = 0.0067
```

![birth 接受概率随 DeltaPhi 的变化曲线](../assets/efdo-birth-acceptance.svg)

图注：横轴 $\Delta\Phi=\Phi'-\Phi$，纵轴接受概率。$\Delta\Phi\le0$（拟合不变差）时必接受；$\Delta\Phi>0$ 时接受概率按指数衰减。看图理解什么：链不是贪心爬山——变差的提议也以一定概率接受，这正是采样能探索整个后验、而不是卡在单个最优模型的原因；变差越多，接受概率衰减越快。

## 6 后验怎么读：从样本到统计量

### 6.1 估计量公式：一切都是样本平均

RJMCMC 的产出是一串模型样本 $\theta^{(1)},\dots,\theta^{(S)}$（丢弃 burn-in，即链还没“忘掉”初始模型的前段）。不同样本的 $k$ 不同、节点位置不同，没法直接对节点求平均；做法是把每个样本模型插值到同一固定网格，得到每个网格单元 $j$ 的一串电阻率值 $\rho_j^{(1)},\dots,\rho_j^{(S)}$，再逐单元统计：

后验均值（整体电性结构）：

$$
\bar\rho_j=\frac1S\sum_{s=1}^{S}\rho_j^{(s)}.
$$

后验标准差（哪里被数据约束、哪里基本靠先验）：

$$
s_j=\sqrt{\frac1S\sum_{s=1}^{S}\big(\rho_j^{(s)}-\bar\rho_j\big)^2}.
$$

低阻概率图（低阻体存在的概率，而不是“有没有”的二值判断）：

$$
\Pr(\rho_j<\rho_{\mathrm{thresh}}\mid\mathbf d)
\approx\frac1S\sum_{s=1}^{S}\mathbf 1\big[\rho_j^{(s)}<\rho_{\mathrm{thresh}}\big],
$$

其中 $\mathbf 1[\cdot]$ 是指示函数，条件成立取 1、否则取 0——概率估计就是“满足条件的样本占比”。同理，$k$ 的后验分布是 $\Pr(k=m\mid\mathbf d)\approx\frac1S\sum_s\mathbf 1[k^{(s)}=m]$，即直方图；RMS–$k$ 联合分布、预测响应分布也都是对样本做同样的计数/平均。

为什么样本平均能估计后验期望？因为链的停留比例正比于后验密度（细致平衡保证的），样本平均 $\frac1S\sum_sg(\theta^{(s)})$ 随 $S$ 增大收敛到后验期望 $\int g(\theta)p(\theta\mid\mathbf d)d\theta$。这就是 MCMC 的全部魔法：算不出的积分，用“在后验里散步并数人头”代替。

注意后验均值模型通常比任何单个采样模型都平滑，它是后验期望，不是某一个真实采样模型；拿它再做正演，响应不等于采样响应的均值（正演非线性）。

COPROD2 应用：先验域 $y\in[-180,240]\ \mathrm{km}$、$z\in[0,60]\ \mathrm{km}$，共生成 150 万个样本（含 $30\%$ burn-in），耗时约 4.95 小时。没有 EFDO 的 300 倍加速，这个采样量用有限体积正演是不可行的——这正是本章方法组合的意义。

### 6.2 代码实操 7：极简 1D 跨维玩具采样

把整套方法缩小到一维亲手跑一遍：模型是 $k$ 个节点（位置 $c_i$、值 $v_i$），节点间线性插值（1D 版 Delaunay 插值）；数据是曲线 $1+1.5\exp[-((x-0.65)/0.08)^2]$（背景 1 加一个隆起，真峰值 2.5 在 $x=0.65$）在 25 个点上的观测，噪声标准差 $\sigma=0.05$。先验：$k\in[2,12]$，$c_i\in[0,1]$，$v_i\in[0,3]$。birth 时新节点从先验抽，于是四种移动的接受率都化简为 $\min\{1,e^{-\Delta\Phi}\}$（第 5.4 节的抵消）。核心代码如下（完整版见配套脚本例子 e）：

```python
import numpy as np

rng = np.random.default_rng(42)                    # 固定种子，结果可复现
x_data = np.linspace(0.05, 0.95, 25)               # 25 个观测点
true_curve = lambda x: 1.0 + 1.5 * np.exp(-((x - 0.65) / 0.08) ** 2)
sigma = 0.05                                       # 已知噪声标准差
d_obs = true_curve(x_data) + rng.normal(0, sigma, len(x_data))  # 合成观测

def predict(c, v, x):
    order = np.argsort(c)                          # 节点无序，插值前先排序
    return np.interp(x, c[order], v[order])        # 线性插值（区间外取端点值）

def phi(c, v):
    resid = (d_obs - predict(c, v, x_data)) / sigma  # 标准化残差
    return 0.5 * np.sum(resid ** 2)                  # 数据拟合泛函

c = np.array([0.1, 0.5, 0.9])   # 初始节点位置
v = np.array([1.0, 1.2, 1.0])   # 初始节点值
phi_cur = phi(c, v)
for it in range(60000):         # RJMCMC 主循环
    move = rng.choice(["birth", "death", "move", "change"])  # 四种移动等概率
    c_new, v_new = c.copy(), v.copy()
    # ... 按移动类型构造提议（birth 从先验抽新节点，death 随机删，
    #     move/change 对称高斯扰动，越界则拒绝），细节见配套脚本 ...
    phi_new = phi(c_new, v_new)
    alpha = min(1.0, np.exp(-(phi_new - phi_cur)))   # 接受概率
    if rng.uniform() < alpha:                        # 抛硬币决定接受与否
        c, v, phi_cur = c_new, v_new, phi_new
```

运行输出（脚本例子 e，约 4 秒跑完全部例子）：

```text
初始 k = 3 初始 Phi = 970.37
保存样本数 = 10000
birth 接受率 = 472/15026 = 0.031
death 接受率 = 472/14897 = 0.032
move 接受率 = 2212/15120 = 0.146
change 接受率 = 3047/14957 = 0.204
k 后验分布（k: 占比）: {3: 0.627, 4: 0.288, 5: 0.068, 6: 0.016, 7: 0.001, 8: 0.0}
k 后验均值 = 3.48
后验均值峰值 = 2.533，出现在 x = 0.65（真峰值 2.5 在 x = 0.65）
x=0.65 处后验均值 = 2.533，标准差 = 0.041
x=0.20 处后验均值 = 0.994，标准差 = 0.014
```

逐项读输出：初始模型离数据很远，$\Phi=970$；采样后 birth 与 death 各被接受 472 次——**次数相等不是巧合**，链长期运行中加节点的次数必然等于删节点的次数（否则 $k$ 会漂移到边界），这是细致平衡的直接体现。birth/death 接受率只有约 $3\%$，因为随机加/删节点大多破坏拟合；move/change 接受率 $15\%$–$20\%$，是链精细调整模型的主力。$k$ 的后验集中在 3–4（均值 3.48）：背景—隆起—背景三个节点已能拟合数据，多余节点被奥卡姆剃刀压制。后验均值峰值 2.533、位置 $x=0.65$，与真值 2.5、0.65 接近；峰值处标准差 0.041 大于背景处 0.014——隆起的高度比背景更不确定，这正是后验带要传达的信息。

![1D 跨维玩具采样的后验带与 k 的后验直方图](../assets/efdo-toy-posterior.svg)

图注：左图黑点是带噪观测，橙虚线是真曲线，蓝实线是后验均值，浅蓝带是后验均值 $\pm2$ 倍标准差；右图是节点数 $k$ 的后验分布。看图理解什么：后验均值几乎贴合真曲线，但带宽在隆起两侧和右端明显变宽——数据约束弱的地方不确定性自动变大；右图 $k=3$ 占 $62.7\%$、$k=4$ 占 $28.8\%$，复杂度由数据决定。把这张图放大到二维、把线性插值换成 Delaunay、把 `predict` 换成 EFDO，就是论文的完整流程。

## 7 适用边界与批判性阅读

1. **EFDO 误差被当作不存在**。似然里只有数据噪声，没有网络预测误差项。若 EFDO 有系统性偏差（误差在 $5\%$ 内但可能相关），后验会过窄甚至偏离。严格做法应把代理模型误差协方差加进似然：$\sigma_i^2\to\sigma_i^2+\sigma_{\mathrm{EFDO},i}^2$，且要考虑误差相关性。
2. **训练分布是隐式先验**。Delaunay 先验说模型可以怎样，EFDO 训练集决定它能准确认识怎样的模型；两者不一致时，后验被训练分布悄悄塑造。跨域实验就是为暴露这一风险设计的，读结果时要重点看。
3. **加速不含训练成本**。300 倍是训练后单次预测速度；生成 30000 个有限体积训练样本与多 GPU 训练的成本，在换测区、换测点几何、换频率组时要重新付出。
4. **误差下限靠试算**。COPROD2 的 $10\%/5\%$ 是看 RMS 与拟合后选的，这一步带经验调节，削弱了“贝叶斯自动决定”的叙事；误差下限取得越大，后验越宽、结构越平滑。
5. **先验边界是硬约束**。$k\le200$、$\rho\le10^4\ \Omega\cdot\mathrm m$ 之外的模型概率为零；真实结构若需要更多节点或更大对比度，后验只能在边界内妥协。
6. **二维与畸变问题不因采样而消失**。三维效应、静态位移若未建模，会被后验“认真地”解释成二维结构，不确定性再完整也只是错误模型内的不确定性。
7. **混合效率**。高维跨维空间里随机游走式提议混合慢，150 万样本的有效样本量远小于名义值；读论文时应看多链一致性与 burn-in 后 RMS、$k$ 是否平稳。

与时域去噪项目的联系有两条：一是 EFDO 的教训——代理/去噪模型的误差必须进入后续反演的似然，否则不确定性是假的精确；二是 GRF + 块状异常的训练集设计，与去噪项目“训练集生成是最关键一环”的判断完全一致，分布覆盖决定泛化上限。

## 8 自检题

1. EFDO 学的是函数还是算子？输入输出各是什么函数？
2. 谱卷积为什么适合 MT 扩散场？截断高频模态相当于对响应做了什么假设？
3. Delaunay 与 Voronoi 参数化在界面表达上有何区别？作者为什么统一用 Delaunay？
4. birth 接受率中先验比与提议比为什么能抵消？若新节点电阻率不是从先验抽、而是从当前模型附近的高斯抽，公式哪一项变？
5. 后验均值模型为什么比单个采样模型平滑？它能直接拿来做地质解释吗？
6. 若 EFDO 预测有 $3\%$ 系统偏差而似然只含 $5\%$ 数据噪声，后验会出什么问题？
7. 用配套脚本把玩具采样的噪声改成 $\sigma=0.15$ 再跑，$k$ 的后验分布和后验带宽会怎么变？为什么？
8. TE 与 TM 方程中，电阻率分别以什么形式进入？这如何解释 TM 对横向界面的敏感性？

> 参考：Liao, W., Peng, R., Chen, B., Lin, H., Liu, H., & Hu, X. (2026). Efficient 2-D trans-dimensional Bayesian inversion of MT data using an extended Fourier DeepONet Network. *Geophysical Journal International*, 246(1), ggag134. EFDO 前作：Liao et al. (2025), *Geophysics*, 90(2), F11–F25。跨维采样原理见 Green (1995) 可逆跳跃 MCMC 与 Malinverno (2002) 的地球物理应用；二维跨维 MT 先行工作见 Blatter et al. (2021) 的高斯过程参数化方案。配套代码：[efdo_examples.py](../examples/efdo_examples.py)。
