# 论文中 NI-RB 的数学物理原理

> 本章以 ChatGPT/Codex 对话「解析论文中 NI-RB 的数学物理公式」原文为准，完整保留四轮讲解：论文整体剖析、从弱形式开始的有限元推导、POD 约化基、以及剩余阶段（高斯过程、复数处理、敏感性分析与反演应用）。仅做公式定界符与标题层级的网页适配，不删减推导。

## 对话原文：解析论文中NI-RB的数学物理公式


> **我的提问**：对这篇论文[Sensitivity analysis using physics-based machine learning: an example from surrogate modelling for magnetotellurics](https://doi.org/10.1093/gji/ggaf166)  中非侵入式约化基方法（NI-RB）详细剖析背后数学物理公式


## 一、这篇论文的 NI-RB 方法究竟在做什么？

论文 [Sensitivity analysis using physics-based machine learning: an example from surrogate modelling for magnetotellurics](https://academic.oup.com/gji/article/242/1/ggaf166/8129699)（Lindner et al., 2025，GJI）的核心思想，可以概括为：

**利用少量高精度大地电磁数值正演结果，通过本征正交分解提取电磁响应的低维基函数，再利用机器学习建立地下电性参数与基函数系数之间的映射，从而实现快速大地电磁正演。**

这里的 NI-RB 全称为 Non-Intrusive Reduced Basis Method，即非侵入式约化基方法。

整篇论文最核心的数学公式是原文式（2）：

$$
\boxed{
u_L(\boldsymbol{x};\boldsymbol{\eta})
=
\sum_{l=1}^{L}
u_{\mathrm{rb}}^{(l)}(\boldsymbol{\eta})
\psi_l(\boldsymbol{x})
}
$$

这条公式实际上融合了三个领域的数学理论：

- **电磁场理论**：Maxwell 方程组与大地电磁正演。
- **降阶模型理论**：POD 本征正交分解与 SVD 奇异值分解。
- **机器学习理论**：高斯过程回归或者神经网络。

对于从事大地电磁正反演研究的人来说，真正值得研究的是这三个部分如何通过数学公式连接起来。

下面按照完整的数学逻辑，从 Maxwell 方程一直推导到 NI-RB 快速正演、灵敏度分析以及进一步应用于大地电磁反演的可能性。

其中，原论文明确给出的公式会标注原文编号，其余公式属于对论文方法的补充推导。

---

## 二、NI-RB 的整体数学框架

首先建立一个整体认识。

传统大地电磁正演可以表示为

$$
\boldsymbol{m}
\xrightarrow{\text{Maxwell PDE}}
\boldsymbol{u}
\xrightarrow{\text{观测算子}}
\boldsymbol{d}
$$

其中

$$
\boldsymbol{m}
=
\begin{bmatrix}
\sigma_1\\
\sigma_2\\
\vdots\\
\sigma_p
\end{bmatrix}
$$

表示地下电导率模型参数。

$$
\boldsymbol{u}
=
\begin{bmatrix}
E_x&E_y&E_z&H_x&H_y&H_z
\end{bmatrix}^{T}
$$

表示电磁场状态变量。

$$
\boldsymbol{d}
=
\begin{bmatrix}
Z_{xy}\\
Z_{yx}\\
\rho_{xy}^{a}\\
\rho_{yx}^{a}\\
\phi_{xy}\\
\phi_{yx}
\end{bmatrix}
$$

表示可以选取的大地电磁观测响应。

传统正演本质上是计算非线性映射

$$
\boxed{
\boldsymbol{d}=\mathcal F(\boldsymbol{m})
}
$$

而 NI-RB 将这个复杂映射近似分解为

$$
\boxed{
\mathcal F(\boldsymbol{m})
\approx
\boldsymbol{\Psi}_r
\mathcal G_\theta(\boldsymbol{m})
}
$$

其中暂时省略数据标准化及其逆变换。

- $\boldsymbol{\Psi}_r$ 是通过物理正演快照提取的约化基矩阵。
- $\mathcal G_\theta$ 是机器学习模型。
- $r$ 是保留的基函数数量。
- $\mathcal G_\theta(\boldsymbol m)$ 输出低维基函数系数。

整个流程如下。

```text
                    离线阶段 Offline
┌────────────────────────────────────────────┐
│                                            │
│       地下电导率模型参数空间                 │
│                   │                        │
│            拉丁超立方采样 LHS               │
│                   ↓                        │
│          多组地下电导率模型                  │
│                   │                        │
│             GoFEM 数值正演                  │
│                   ↓                        │
│             MT 响应快照矩阵 S                │
│                   │                        │
│                POD / SVD                   │
│              ↙           ↘                 │
│        约化基 Ψ             系数矩阵 A       │
│                              │             │
│          电导率参数 ───────→ GP / NN        │
│                              │             │
│                        训练完成的模型        │
└────────────────────────────────────────────┘
                     │
                     ↓
                    在线阶段 Online
┌────────────────────────────────────────────┐
│                                            │
│           新的地下电导率模型                 │
│                     ↓                      │
│              GP / NN 预测系数               │
│                     ↓                      │
│                  a(m)                      │
│                     ↓                      │
│               d ≈ Ψ a(m)                   │
│                     ↓                      │
│            快速获得 MT 正演响应              │
│                                            │
└────────────────────────────────────────────┘
```

这里最重要的是将**空间响应模式**和**地下模型参数依赖关系**分离。

这也是理解 NI-RB 的关键。

---

## 三、第一部分：从 Maxwell 方程建立物理正演模型

### 3.1 频率域 Maxwell 方程组

论文采用二维大地电磁正演模型。

在频率域中，采用与论文一致的时间因子

$$
e^{-i\omega t}
$$

Maxwell 方程组为

$$
\nabla\times\boldsymbol E
=
i\omega\mu\boldsymbol H
$$

$$
\nabla\times\boldsymbol H
=
(\sigma-i\omega\varepsilon)\boldsymbol E
$$

在大地电磁测深常用的准静态近似下，忽略位移电流，即

$$
\sigma\gg\omega\varepsilon
$$

可以得到

$$
\boxed{
\nabla\times\boldsymbol E
=
i\omega\mu_0\boldsymbol H
}
$$

$$
\boxed{
\nabla\times\boldsymbol H
=
\sigma\boldsymbol E
}
$$

其中：

| 符号 | 物理意义 | 单位 |
|---|---|---|
| $\boldsymbol E$ | 电场强度 | V/m |
| $\boldsymbol H$ | 磁场强度 | A/m |
| $\sigma$ | 电导率 | S/m |
| $\rho=1/\sigma$ | 电阻率 | Ω·m |
| $\omega=2\pi f$ | 角频率 | rad/s |
| $\mu_0$ | 真空磁导率 | H/m |
| $i$ | 虚数单位 | — |

假设地下电性结构沿 $x$ 方向无限延伸，电导率满足

$$
\sigma=\sigma(y,z)
$$

因此

$$
\frac{\partial}{\partial x}=0
$$

三维 Maxwell 方程组可以解耦为两个独立的二维极化模式。

- TE 模式，沿走向电场 $E_x$。
- TM 模式，沿走向磁场 $H_x$。

---

### 3.2 TE 模式控制方程推导

TE 模式包含

$$
\boldsymbol E=(E_x,0,0)
$$

$$
\boldsymbol H=(0,H_y,H_z)
$$

根据论文式（6）—（8），有

$$
\frac{\partial H_z}{\partial y}
-
\frac{\partial H_y}{\partial z}
=
\sigma E_x
\tag{6}
$$

$$
\frac{\partial E_x}{\partial z}
=
i\omega\mu_0H_y
\tag{7}
$$

$$
-\frac{\partial E_x}{\partial y}
=
i\omega\mu_0H_z
\tag{8}
$$

由式（7）、（8）可以得到

$$
H_y=
\frac{1}{i\omega\mu_0}
\frac{\partial E_x}{\partial z}
$$

$$
H_z=
-\frac{1}{i\omega\mu_0}
\frac{\partial E_x}{\partial y}
$$

将其代入式（6）。

$$
-\frac{1}{i\omega\mu_0}
\frac{\partial^2E_x}{\partial y^2}
-
\frac{1}{i\omega\mu_0}
\frac{\partial^2E_x}{\partial z^2}
=
\sigma E_x
$$

整理得到

$$
\boxed{
\frac{\partial^2E_x}{\partial y^2}
+
\frac{\partial^2E_x}{\partial z^2}
+
i\omega\mu_0\sigma E_x=0
}
$$

即论文式（9）：

$$
\boxed{
\nabla^2 E_x+k^2E_x=0
}
\tag{9}
$$

其中

$$
k^2=i\omega\mu_0\sigma
$$

是复波数平方。

#### 物理含义

在 TE 模式中，地下电导率通过

$$
i\omega\mu_0\sigma E_x
$$

这一项影响电场的空间分布。

当地下电导率变化时，电磁场的衰减速度、相位延迟以及地表测点上的电场响应都会变化。

NI-RB 要学习的正是这些地下电导率变化所产生的响应变化规律。

---

### 3.3 TM 模式控制方程推导

TM 模式包含

$$
\boldsymbol H=(H_x,0,0)
$$

$$
\boldsymbol E=(0,E_y,E_z)
$$

按照论文式（3）—（5）：

$$
\frac{\partial E_z}{\partial y}
-
\frac{\partial E_y}{\partial z}
=
i\omega\mu_0H_x
\tag{3}
$$

$$
\frac{\partial H_x}{\partial z}
=
\sigma E_y
\tag{4}
$$

$$
-\frac{\partial H_x}{\partial y}
=
\sigma E_z
\tag{5}
$$

因此

$$
E_y=\frac{1}{\sigma}
\frac{\partial H_x}{\partial z}
$$

$$
E_z=-\frac{1}{\sigma}
\frac{\partial H_x}{\partial y}
$$

代入式（3）：

$$
-\frac{\partial}{\partial y}
\left(
\frac{1}{\sigma}
\frac{\partial H_x}{\partial y}
\right)
-
\frac{\partial}{\partial z}
\left(
\frac{1}{\sigma}
\frac{\partial H_x}{\partial z}
\right)
=
i\omega\mu_0H_x
$$

整理得到论文式（10）：

$$
\boxed{
\nabla\cdot
\left(
\sigma^{-1}\nabla H_x
\right)
+i\omega\mu_0H_x=0
}
\tag{10}
$$

或者写成电阻率形式

$$
\boxed{
\nabla\cdot
\left(
\rho\nabla H_x
\right)
+i\omega\mu_0H_x=0
}
$$

#### TE 与 TM 控制方程的本质区别

| 对比项目 | TE 模式 | TM 模式 |
|---|---|---|
| 主未知量 | $E_x$ | $H_x$ |
| 控制方程 | $\nabla^2E_x+i\omega\mu_0\sigma E_x=0$ | $\nabla\cdot(\rho\nabla H_x)+i\omega\mu_0H_x=0$ |
| 电性参数位置 | 零阶项 | 微分算子内部 |
| 参数直接依赖 | 电导率 | 电阻率 |
| 电性界面影响 | 通过场分布体现 | 直接影响通量连续条件 |

特别需要注意，在电阻率空间变化的情况下，

$$
\nabla\cdot(\rho\nabla H_x)
=
\rho\nabla^2H_x+
\nabla\rho\cdot\nabla H_x
$$

因此，TM 模式对电性界面和横向电阻率变化具有不同于 TE 模式的响应机制。在不连续界面处应通过弱形式和界面条件理解这一关系。

这也是论文分别对 TE 和 TM 建立代理模型的重要物理原因。

---

### 3.4 从地下电磁场获得地表阻抗

求解上述 PDE 后，在地表测点计算阻抗：

$$
\boxed{
Z_{\mathrm{TE}}=
\frac{E_x}{H_y}
}
$$

$$
\boxed{
Z_{\mathrm{TM}}=
\frac{E_y}{H_x}
}
$$

进一步得到

$$
Z_{\mathrm{TE}}
=
i\omega\mu_0
\frac{E_x}
{\partial E_x/\partial z}
$$

$$
Z_{\mathrm{TM}}
=
\frac{1}{\sigma H_x}
\frac{\partial H_x}{\partial z}
$$

具体阻抗符号和相位象限还需要与正演程序采用的坐标方向及时间约定保持一致。

令复阻抗为

$$
Z=Z_R+iZ_I
$$

则论文式（11）、（12）给出视电阻率与相位关系。

$$
\boxed{
\rho_a=
\frac{|Z|^2}{\omega\mu_0}
=
\frac{Z_R^2+Z_I^2}{\omega\mu_0}
}
\tag{11}
$$

$$
\boxed{
\phi=
\tan^{-1}\left(
\frac{Z_I}{Z_R}
\right)
}
\tag{12}
$$

实际数值计算推荐使用

$$
\phi=\operatorname{atan2}(Z_I,Z_R)
$$

以正确处理相位象限。

至此，传统大地电磁正演的完整物理映射已经建立：

$$
\boxed{
\sigma(y,z)
\longrightarrow
(E,H)
\longrightarrow
Z
\longrightarrow
(\rho_a,\phi)
}
$$

NI-RB 的任务就是快速逼近这个映射。

原文物理方程见[论文第 2.2 节](https://academic.oup.com/gji/article/242/1/ggaf166/8129699)。

---

## 四、第二部分：为什么大地电磁正演能够进行降阶？

这是整篇论文最值得深入思考的数学问题之一。

### 4.1 有限元离散后的矩阵形式

以 TE 模式为例，其控制方程为

$$
-\nabla^2E_x-i\omega\mu_0\sigma E_x=0
$$

取测试函数 $v$，进行有限元弱形式积分。

$$
\int_\Omega
\nabla \overline v\cdot\nabla E_x\,d\Omega
-
i\omega\mu_0
\int_\Omega
\sigma\overline vE_x\,d\Omega
=
\int_{\partial\Omega}
\overline v
\frac{\partial E_x}{\partial n}
\,d\Gamma
$$

采用有限元基函数展开

$$
E_x(y,z)
\approx
\sum_{j=1}^{N_h}
e_jN_j(y,z)
$$

得到离散方程

$$
\boxed{
\left[
\boldsymbol K
-i\omega\mu_0\boldsymbol M_\sigma
\right]\boldsymbol e
=
\boldsymbol b
}
$$

其中刚度矩阵

$$
K_{ij}
=
\int_\Omega
\nabla N_i\cdot\nabla N_j\,d\Omega
$$

电导率加权质量矩阵

$$
(M_\sigma)_{ij}
=
\int_\Omega
\sigma N_iN_j\,d\Omega
$$

类似地，TM 模式可以写成

$$
\boxed{
\left[
\boldsymbol K_\rho
-i\omega\mu_0\boldsymbol M
\right]\boldsymbol h
=
\boldsymbol b
}
$$

其中

$$
(K_\rho)_{ij}
=
\int_\Omega
\rho\nabla N_i\cdot\nabla N_j\,d\Omega
$$

统一写成

$$
\boxed{
\boldsymbol A(\boldsymbol{\eta},\omega)
\boldsymbol u(\boldsymbol{\eta},\omega)
=
\boldsymbol b(\boldsymbol{\eta},\omega)
}
$$

因此

$$
\boldsymbol u(\boldsymbol{\eta},\omega)
=
\boldsymbol A^{-1}(\boldsymbol{\eta},\omega)
\boldsymbol b(\boldsymbol{\eta},\omega)
$$

这里的逆矩阵表示数学上的求解过程，实际数值程序通常通过线性方程组求解器计算。

地表观测数据为

$$
\boldsymbol d=
\mathcal H(\boldsymbol u,\boldsymbol\eta)
$$

最终得到

$$
\boxed{
\boldsymbol d(\boldsymbol{\eta})
=
\mathcal H
\left[
\boldsymbol A^{-1}(\boldsymbol\eta)
\boldsymbol b(\boldsymbol\eta),
\boldsymbol\eta
\right]
}
$$

这就是 NI-RB 背后需要近似的高保真物理正演算子。

以上有限元弱形式是对论文 PDE 的补充推导，用来说明其降阶数学基础。

---

### 4.2 高维电磁场背后可能存在低维结构

假设有限元模型具有

$$
N_h=100000
$$

个自由度。

那么每次正演需要求解一个十万维的复数线性方程组。

但是，论文所研究的地下模型只有四个独立变化的电性参数：

$$
\boldsymbol\eta=
\begin{bmatrix}
\sigma_{\mathrm{SR}}\\
\sigma_{\mathrm{CC}}\\
\sigma_{\mathrm{UZ}}\\
\sigma_{\mathrm{HS}}
\end{bmatrix}
\in\mathbb R^4
$$

虽然电磁场具有十万维自由度，但电磁场变化受到这四个参数的控制。

定义解流形

$$
\mathcal M_u=
\left\{
\boldsymbol u(\boldsymbol\eta):
\boldsymbol\eta\in\mathcal P
\right\}
\subset\mathbb C^{N_h}
$$

以及观测响应流形

$$
\mathcal M_d=
\left\{
\boldsymbol d(\boldsymbol\eta):
\boldsymbol\eta\in\mathcal P
\right\}
\subset\mathbb C^{N_d}
$$

如果这些响应之间具有较强的相关性，就有可能找到一个低维线性子空间

$$
V_r=
\operatorname{span}
\left\{
\boldsymbol\psi_1,\ldots,
\boldsymbol\psi_r
\right\}
$$

使得

$$
\boldsymbol d(\boldsymbol\eta)
\approx
\sum_{l=1}^{r}
a_l(\boldsymbol\eta)\boldsymbol\psi_l
$$

且

$$
r\ll N_d
$$

这就是降阶模型成立的数学基础。

需要注意，四个输入参数并不意味着四个基函数一定足够。非线性响应流形即使内在维度很低，也可能需要较多线性基函数进行逼近。

---

### 4.3 从 Taylor 展开理解低秩性

对于大地电磁正演算子，在参考模型 $\boldsymbol\eta_0$ 附近展开：

$$
\boldsymbol d(\boldsymbol\eta)
\approx
\boldsymbol d(\boldsymbol\eta_0)
+
\boldsymbol J_0
(\boldsymbol\eta-\boldsymbol\eta_0)
+
\mathcal O(\|\Delta\boldsymbol\eta\|^2)
$$

其中

$$
\boldsymbol J_0
=
\left[
\frac{\partial\boldsymbol d}{\partial\eta_1},
\frac{\partial\boldsymbol d}{\partial\eta_2},
\frac{\partial\boldsymbol d}{\partial\eta_3},
\frac{\partial\boldsymbol d}{\partial\eta_4}
\right]
$$

进一步展开

$$
\boldsymbol d(\boldsymbol\eta)
\approx
\boldsymbol d_0+
\Delta\eta_1\boldsymbol j_1+
\Delta\eta_2\boldsymbol j_2+
\Delta\eta_3\boldsymbol j_3+
\Delta\eta_4\boldsymbol j_4
$$

在局部线性近似下，所有响应变化均位于四个灵敏度向量张成的子空间内。

$$
\Delta\boldsymbol d
\in
\operatorname{span}
\{\boldsymbol j_1,\boldsymbol j_2,
\boldsymbol j_3,\boldsymbol j_4\}
$$

如果进一步考虑二阶项

$$
\boldsymbol d(\boldsymbol\eta)
\approx
\boldsymbol d_0+
\boldsymbol J_0\Delta\boldsymbol\eta
+
\frac12
\sum_{i,j}
\boldsymbol h_{ij}
\Delta\eta_i\Delta\eta_j
$$

则会产生新的空间变化模式。

这为论文只需要约 4～6 个基函数提供了一种直观解释。

**POD 可以理解为通过大量正演结果，自动提取参数变化引起的主要响应方向，其中可以包含高阶非线性效应。**

---

## 五、第三部分：论文如何构造 Snapshot 快照矩阵？

### 5.1 论文的地下电性参数化方式

论文采用一个简化的二维岩浆型地热系统，包括围岩、黏土盖层、上升流体区和深部热源。

根据原文 Table 1：

| 地质单元 | 参数 | 电导率范围（S/m） | 对应电阻率（Ω·m） |
|---|---|---:|---:|
| 空气层 | $\sigma_{\mathrm{air}}$ | $10^{-12}$ | $10^{12}$ |
| 围岩 | $\sigma_{\mathrm{SR}}$ | 0.001～0.02 | 50～1000 |
| 黏土盖层 | $\sigma_{\mathrm{CC}}$ | 0.5～2 | 0.5～2 |
| 上升流体区 | $\sigma_{\mathrm{UZ}}$ | 0.001～0.5 | 2～1000 |
| 深部热源 | $\sigma_{\mathrm{HS}}$ | 0.2～0.5 | 2～5 |

空气层电导率固定，因此实际变化的是四个参数。

论文采用：

- 150 组拉丁超立方采样训练模型。
- 30 组随机采样测试模型。
- GoFEM 高精度数值正演。
- 固定地下几何结构。
- 六个频率，分别为 0.001、0.01、0.1、1、10 和 100 Hz。
- 后续主要灵敏度分析集中于 1 Hz。

见[论文第 2.1.1 节及 Table 1](https://academic.oup.com/gji/article/242/1/ggaf166/8129699)。

---

### 5.2 快照的数学定义

假设地表存在 $N_s$ 个测点。

对于第 $j$ 组地下模型

$$
\boldsymbol\eta^{(j)}
=
\begin{bmatrix}
\sigma_{\mathrm{SR}}^{(j)}\\
\sigma_{\mathrm{CC}}^{(j)}\\
\sigma_{\mathrm{UZ}}^{(j)}\\
\sigma_{\mathrm{HS}}^{(j)}
\end{bmatrix}
$$

通过 GoFEM 得到某一固定频率下的 TE 视电阻率：

$$
\boldsymbol d^{(j)}
=
\begin{bmatrix}
\rho_a(y_1;\boldsymbol\eta^{(j)})\\
\rho_a(y_2;\boldsymbol\eta^{(j)})\\
\vdots\\
\rho_a(y_{N_s};\boldsymbol\eta^{(j)})
\end{bmatrix}
$$

这一个完整的响应向量就是一个 Snapshot。

将所有训练模型的响应按列排列：

$$
\boxed{
\boldsymbol S=
\begin{bmatrix}
|&|&&|\\
\boldsymbol d^{(1)}
&
\boldsymbol d^{(2)}
&
\cdots
&
\boldsymbol d^{(150)}
\\
|&|&&|
\end{bmatrix}
}
$$

展开为

$$
\boldsymbol S=
\begin{bmatrix}
d_1^{(1)}&d_1^{(2)}&\cdots&d_1^{(150)}\\
d_2^{(1)}&d_2^{(2)}&\cdots&d_2^{(150)}\\
\vdots&\vdots&\ddots&\vdots\\
d_{N_s}^{(1)}&d_{N_s}^{(2)}&\cdots&d_{N_s}^{(150)}
\end{bmatrix}
$$

因此

$$
\boldsymbol S\in\mathbb R^{N_s\times150}
$$

如果采用复阻抗，则

$$
\boldsymbol S_Z\in\mathbb C^{N_s\times150}
$$

这里理解论文时有一个非常关键的地方：

**论文直接对地表 MT 传递函数进行降阶，所使用的快照是阻抗、视电阻率和相位等观测响应。**

这意味着论文主要构造的是观测响应空间中的降阶代理模型，没有要求保存整个地下有限元网格上的电磁场。

这一点对后续复现非常重要。

---

### 5.3 数据归一化与标准化

论文在 POD 之前对快照进行了缩放处理。

常用的 Min-Max 归一化为

$$
\widetilde d=
\frac{d-d_{\min}}
{d_{\max}-d_{\min}}
$$

使得

$$
\widetilde d\in[0,1]
$$

视电阻率还采用均值和标准差进行标准化：

$$
\widetilde\rho_a=
\frac{\rho_a-\mu_{\rho}}
{s_{\rho}}
$$

其中

$$
\mu_\rho=
\frac{1}{N}\sum_{j=1}^{N}\rho_a^{(j)}
$$

$$
s_\rho=
\sqrt{
\frac{1}{N}
\sum_{j=1}^{N}
(\rho_a^{(j)}-\mu_\rho)^2
}
$$

更一般地，可以将数据变换写为

$$
\widetilde{\boldsymbol d}
=
\boldsymbol D^{-1}
(\boldsymbol d-\boldsymbol c)
$$

预测完成后再恢复到物理空间

$$
\boxed{
\boldsymbol d=
\boldsymbol c+
\boldsymbol D\widetilde{\boldsymbol d}
}
$$

具体缩放维度和操作顺序需要结合作者公开代码确定。

#### 为什么归一化对 POD 特别重要？

因为 POD 最小化的是平方误差。

假设两个测点的视电阻率分别为

$$
\rho_1=1000\ \Omega\cdot m
$$

$$
\rho_2=1\ \Omega\cdot m
$$

即使两者相对误差都是 1%，绝对平方误差分别为

$$
(1000\times0.01)^2=100
$$

$$
(1\times0.01)^2=10^{-4}
$$

两者相差一百万倍。

直接进行 SVD 时，大幅值响应容易主导基函数提取过程。

如果将这个方法应用于实际复杂 MT 模型，我更建议进一步测试

$$
d_\rho=\log_{10}\rho_a
$$

因为大地电磁视电阻率往往跨越数个数量级。

这是对论文的扩展建议。

---

## 六、第四部分：POD 本征正交分解的数学本质

这是 NI-RB 方法中最核心的降阶步骤。

### 6.1 POD 到底要求解什么问题？

现在已经有了 $N$ 个快照

$$
\boldsymbol s_1,
\boldsymbol s_2,\ldots,
\boldsymbol s_N
$$

希望找到一组正交基函数

$$
\boldsymbol\psi_1,
\boldsymbol\psi_2,\ldots,
\boldsymbol\psi_r
$$

满足

$$
\boldsymbol\psi_i^T\boldsymbol\psi_j
=
\delta_{ij}
$$

使得每一个快照都能表示为

$$
\boldsymbol s_j
\approx
\sum_{l=1}^{r}
a_l^{(j)}\boldsymbol\psi_l
$$

由于基函数正交归一，投影系数为

$$
a_l^{(j)}
=
\boldsymbol\psi_l^T\boldsymbol s_j
$$

因此 POD 的优化目标是

$$
\boxed{
\min_{\boldsymbol\Psi_r^T\boldsymbol\Psi_r=\boldsymbol I}
\sum_{j=1}^{N}
\left\|
\boldsymbol s_j-
\boldsymbol\Psi_r
\boldsymbol\Psi_r^T
\boldsymbol s_j
\right\|_2^2
}
$$

矩阵形式为

$$
\boxed{
\min_{\boldsymbol\Psi_r^T\boldsymbol\Psi_r=\boldsymbol I}
\left\|
\boldsymbol S-
\boldsymbol\Psi_r
\boldsymbol\Psi_r^T
\boldsymbol S
\right\|_F^2
}
$$

其中 Frobenius 范数为

$$
\|\boldsymbol S\|_F^2
=
\sum_i\sum_j|S_{ij}|^2
$$

物理意义非常明确：

**在所有可能的 $r$ 维线性子空间中，找到一个能够最大程度保留已有大地电磁响应信息的子空间。**

---

### 6.2 从最优化问题推导 POD 特征值方程

首先考虑只保留一个基函数

$$
r=1
$$

优化问题变为

$$
\min_{\|\boldsymbol\psi\|=1}
\sum_{j=1}^{N}
\left\|
\boldsymbol s_j-
(\boldsymbol\psi^T\boldsymbol s_j)
\boldsymbol\psi
\right\|_2^2
$$

利用正交投影性质

$$
\left\|
\boldsymbol s_j-
(\boldsymbol\psi^T\boldsymbol s_j)
\boldsymbol\psi
\right\|_2^2
=
\|\boldsymbol s_j\|_2^2
-
|\boldsymbol\psi^T\boldsymbol s_j|^2
$$

由于第一项与基函数无关，原问题等价于

$$
\max_{\|\boldsymbol\psi\|=1}
\sum_{j=1}^{N}
|\boldsymbol\psi^T\boldsymbol s_j|^2
$$

写成矩阵形式

$$
\max_{\boldsymbol\psi^T\boldsymbol\psi=1}
\boldsymbol\psi^T
\boldsymbol S\boldsymbol S^T
\boldsymbol\psi
$$

引入拉格朗日乘子

$$
\mathcal L=
\boldsymbol\psi^T
\boldsymbol S\boldsymbol S^T
\boldsymbol\psi
-
\lambda(\boldsymbol\psi^T\boldsymbol\psi-1)
$$

对 $\boldsymbol\psi$ 求导

$$
\frac{\partial\mathcal L}
{\partial\boldsymbol\psi}
=
2\boldsymbol S\boldsymbol S^T
\boldsymbol\psi
-
2\lambda\boldsymbol\psi
=0
$$

因此

$$
\boxed{
\boldsymbol S\boldsymbol S^T
\boldsymbol\psi=
\lambda\boldsymbol\psi
}
$$

这就是 POD 对应的特征值问题。

第一个 POD 基函数对应最大特征值的特征向量。

第二个 POD 基函数对应第二大特征值的特征向量。

依次类推。

因此，POD 本质上是从响应快照中提取最主要的正交变化模式。

---

### 6.3 利用 SVD 求解 POD 基函数

对快照矩阵进行奇异值分解

$$
\boxed{
\boldsymbol S=
\boldsymbol U
\boldsymbol\Sigma
\boldsymbol V^T
}
$$

其中

$$
\boldsymbol U=
\begin{bmatrix}
\boldsymbol u_1&
\boldsymbol u_2&
\cdots&
\boldsymbol u_q
\end{bmatrix}
$$

$$
\boldsymbol\Sigma=
\begin{bmatrix}
\xi_1&0&\cdots&0\\
0&\xi_2&\cdots&0\\
\vdots&\vdots&\ddots&\vdots\\
0&0&\cdots&\xi_q
\end{bmatrix}
$$

奇异值满足

$$
\xi_1\geq\xi_2\geq\cdots\geq\xi_q\geq0
$$

且

$$
q=\min(N_s,N)
$$

进一步有

$$
\boldsymbol S\boldsymbol S^T
=
\boldsymbol U
\boldsymbol\Sigma^2
\boldsymbol U^T
$$

因此

$$
\boxed{
\lambda_l=\xi_l^2
}
$$

$$
\boxed{
\boldsymbol\psi_l=\boldsymbol u_l
}
$$

即快照矩阵的左奇异向量就是 POD 基函数。

保留前 $r$ 个基函数：

$$
\boxed{
\boldsymbol\Psi_r=
\boldsymbol U_r
=
\begin{bmatrix}
\boldsymbol u_1&
\boldsymbol u_2&
\cdots&
\boldsymbol u_r
\end{bmatrix}
}
$$

则

$$
\boldsymbol S
\approx
\boldsymbol U_r
\boldsymbol\Sigma_r
\boldsymbol V_r^T
$$

令

$$
\boldsymbol A_r=
\boldsymbol\Sigma_r\boldsymbol V_r^T
$$

最终得到

$$
\boxed{
\boldsymbol S
\approx
\boldsymbol\Psi_r
\boldsymbol A_r
}
$$

这是整篇 NI-RB 方法最重要的矩阵分解。

---

### 6.4 如何确定保留多少个基函数？

这里需要特别注意原论文的式（1）。

论文网页原式写为

$$
\frac{\sum_{i=1}^{r}\xi_i^2}
{\sum_{i=1}^{N}\xi_i^2}
\leq\varepsilon
\tag{原文1}
$$

按照论文对奇异值降序保留及容差的文字描述，这个公式存在明显的不一致，可能是排版或表达错误。

标准 POD 截断判据应当考虑被舍弃的能量比例。

$$
\boxed{
\varepsilon_{\mathrm{POD}}
=
\frac{
\sum_{i=r+1}^{q}\xi_i^2
}{
\sum_{i=1}^{q}\xi_i^2
}
\leq\varepsilon
}
$$

等价地

$$
\boxed{
\frac{
\sum_{i=1}^{r}\xi_i^2
}{
\sum_{i=1}^{q}\xi_i^2
}
\geq1-\varepsilon
}
$$

论文设定

$$
\varepsilon=10^{-4}
$$

如果采用上述平方能量截断定义，则意味着保留至少

$$
99.99\%
$$

的快照平方能量。

根据 Eckart–Young 定理，最优低秩逼近误差满足

$$
\boxed{
\|\boldsymbol S-\boldsymbol S_r\|_F^2
=
\sum_{i=r+1}^{q}\xi_i^2
}
$$

因此

$$
\frac{
\|\boldsymbol S-\boldsymbol S_r\|_F
}{
\|\boldsymbol S\|_F
}
\leq
\sqrt{10^{-4}}
=
1\%
$$

注意这里是训练快照整体的相对 Frobenius 范数误差。

它不能直接保证：

- 每个测点误差小于 1%。
- 每组新模型误差小于 1%。
- 机器学习系数预测误差小于 1%。
- 灵敏度计算误差小于 1%。

论文也确实观察到了复阻抗局部误差超过 2.5% 的情况。

原式及容差描述见[论文第 2.1.2 节和第 3 节](https://academic.oup.com/gji/article/242/1/ggaf166/8129699)。

---

## 七、第五部分：POD 基函数究竟具有怎样的物理意义？

假设有 100 个地表测点和 150 个训练模型，经过 POD 后保留 4 个基函数。

矩阵维度变化为

$$
\underbrace{
\boldsymbol S
}_{100\times150}
\approx
\underbrace{
\boldsymbol\Psi_4
}_{100\times4}
\underbrace{
\boldsymbol A_4
}_{4\times150}
$$

对于任意一个地下模型，其视电阻率曲线可以写成

$$
\boxed{
\begin{aligned}
\rho_a(y;\boldsymbol\eta)\approx{}&
a_1(\boldsymbol\eta)\psi_1(y)\\
&+a_2(\boldsymbol\eta)\psi_2(y)\\
&+a_3(\boldsymbol\eta)\psi_3(y)\\
&+a_4(\boldsymbol\eta)\psi_4(y)
\end{aligned}
}
$$

这里为了直观展示，省略了缩放和逆缩放。

可以将其理解为：

| 基函数 | 可能表达的响应特征 |
|---|---|
| $\psi_1(y)$ | 整体背景响应或者主要变化趋势 |
| $\psi_2(y)$ | 大尺度横向电性变化导致的响应差异 |
| $\psi_3(y)$ | 局部异常结构导致的响应变化 |
| $\psi_4(y)$ | 更细微的空间变化及非线性效应 |

上述物理解释属于示意，具体含义需要将实际基函数绘制出来，并结合地下参数扰动实验进行分析。

尤其不能直接认为

$$
\psi_1=\text{围岩}
$$

$$
\psi_2=\text{盖层}
$$

$$
\psi_3=\text{上升流体区}
$$

因为 POD 提取的是全体快照中能量最大的正交响应模式，多个地质体的影响可能混合在同一个基函数中。

此外，这里的“能量”是数据矩阵的平方范数，通常不等于实际电磁场能量。

---

## 八、第六部分：机器学习究竟学习了什么？

这是论文 NI-RB 与普通深度学习正演最重要的区别之一。

### 8.1 计算约化基系数

已知

$$
\boldsymbol S
\approx
\boldsymbol\Psi_r\boldsymbol A_r
$$

利用基函数正交性

$$
\boldsymbol\Psi_r^T\boldsymbol\Psi_r
=
\boldsymbol I
$$

左乘 $\boldsymbol\Psi_r^T$，得到

$$
\boxed{
\boldsymbol A_r
=
\boldsymbol\Psi_r^T\boldsymbol S
}
$$

同时根据 SVD

$$
\boldsymbol A_r=
\boldsymbol\Sigma_r\boldsymbol V_r^T
$$

对于第 $j$ 个地下电性模型

$$
\boxed{
\boldsymbol a^{(j)}
=
\boldsymbol\Psi_r^T
\boldsymbol s^{(j)}
}
$$

因此训练数据变为

$$
\mathcal D=
\left\{
\left(
\boldsymbol\eta^{(j)},
\boldsymbol a^{(j)}
\right)
\right\}_{j=1}^{150}
$$

原本机器学习需要拟合

$$
\mathbb R^4\rightarrow\mathbb R^{100}
$$

现在只需要拟合

$$
\boxed{
\mathbb R^4\rightarrow\mathbb R^4
}
$$

或者

$$
\mathbb R^4\rightarrow\mathbb R^6
$$

这极大降低了机器学习输出空间的复杂度。

---

### 8.2 论文采用的高斯过程回归 GPR

论文比较了两种机器学习方法：

- Gaussian Process Regression，GPR。
- Neural Networks，NN。

由于该研究中参数数量和基函数数量均较少，作者最终主要采用高斯过程回归。

对某一个 POD 系数建立模型：

$$
a_l(\boldsymbol\eta)
=
g_l(\boldsymbol\eta)+\epsilon_n
$$

假设

$$
g_l(\boldsymbol\eta)
\sim
\mathcal{GP}
\left(
m_l(\boldsymbol\eta),
k(\boldsymbol\eta,\boldsymbol\eta')
\right)
$$

其中：

- $m_l$ 为均值函数。
- $k$ 为协方差核函数。
- $\epsilon_n$ 为噪声或数值正则项。

对于训练数据，构造参数矩阵

$$
\boldsymbol X=
\begin{bmatrix}
(\boldsymbol\eta^{(1)})^T\\
(\boldsymbol\eta^{(2)})^T\\
\vdots\\
(\boldsymbol\eta^{(150)})^T
\end{bmatrix}
\in\mathbb R^{150\times4}
$$

以及第 $l$ 个基函数的训练系数

$$
\boldsymbol y_l=
\begin{bmatrix}
a_l^{(1)}\\
a_l^{(2)}\\
\vdots\\
a_l^{(150)}
\end{bmatrix}
$$

定义核矩阵

$$
K_{ij}
=
k(\boldsymbol\eta^{(i)},
\boldsymbol\eta^{(j)})
$$

---

### 8.3 Matérn 核函数的数学形式

根据论文给出的各向异性长度尺度及平滑参数 $\nu=2.5$，下面采用对应的标准 Matérn-$5/2$ 核进行推导。

定义参数距离

$$
R=
\sqrt{
\sum_{j=1}^{4}
\frac{
(\eta_j-\eta_j')^2
}{
\ell_j^2
}
}
$$

其中

$$
\ell_j
$$

表示第 $j$ 个地下电性参数的特征长度尺度。

Matérn-$5/2$ 核为

$$
\boxed{
k(\boldsymbol\eta,\boldsymbol\eta')
=
\sigma_f^2
\left(
1+\sqrt5R+\frac53R^2
\right)
\exp(-\sqrt5R)
}
$$

该核函数用于描述两个地下模型之间的 POD 系数相关性。

如果两个地下模型电导率非常接近：

$$
R\rightarrow0
$$

则

$$
k\rightarrow\sigma_f^2
$$

如果两个地下模型差异很大：

$$
R\rightarrow\infty
$$

则

$$
k\rightarrow0
$$

论文使用的 GP 参数包括：

| 超参数 | 设置 |
|---|---|
| 初始长度尺度 | 1 |
| 长度尺度优化范围 | $10^{-5}\sim10^5$ |
| 平滑参数 $\nu$ | 2.5 |
| 优化算法 | L-BFGS-B |
| 优化器重启次数 | 0 |

见[论文 Table 2 及复阻抗代理模型部分](https://academic.oup.com/gji/article/242/1/ggaf166/8129699)。

---

### 8.4 GPR 预测公式推导

对于新的地下模型

$$
\boldsymbol\eta_*
$$

计算其与所有训练模型之间的核函数

$$
\boldsymbol k_*=
\begin{bmatrix}
k(\boldsymbol\eta^{(1)},\boldsymbol\eta_*)\\
k(\boldsymbol\eta^{(2)},\boldsymbol\eta_*)\\
\vdots\\
k(\boldsymbol\eta^{(150)},\boldsymbol\eta_*)
\end{bmatrix}
$$

假设均值已经中心化为零。

根据联合高斯分布

$$
\begin{bmatrix}
\boldsymbol y_l\\
a_l^*
\end{bmatrix}
\sim
\mathcal N
\left(
0,
\begin{bmatrix}
\boldsymbol K+\sigma_n^2\boldsymbol I&
\boldsymbol k_*\\
\boldsymbol k_*^T&
k_{**}
\end{bmatrix}
\right)
$$

根据条件高斯分布得到预测均值

$$
\boxed{
\widehat a_l(\boldsymbol\eta_*)
=
\boldsymbol k_*^T
(\boldsymbol K+\sigma_n^2\boldsymbol I)^{-1}
\boldsymbol y_l
}
$$

预测方差为

$$
\boxed{
s_l^2(\boldsymbol\eta_*)
=
k_{**}
-
\boldsymbol k_*^T
(\boldsymbol K+\sigma_n^2\boldsymbol I)^{-1}
\boldsymbol k_*
}
$$

因此对于一个新地下模型，GPR 能够预测每一个基函数系数及其回归不确定性。

如果所有输出共享相同的核矩阵，可定义

$$
\boldsymbol B=
(\boldsymbol K+\sigma_n^2\boldsymbol I)^{-1}
\boldsymbol A_r^T
$$

得到

$$
\boxed{
\widehat{\boldsymbol a}(\boldsymbol\eta_*)
=
\boldsymbol B^T\boldsymbol k_*
}
$$

进一步结合 POD 基函数：

$$
\boxed{
\widehat{\boldsymbol d}(\boldsymbol\eta_*)
=
\boldsymbol c+
\boldsymbol D
\boldsymbol\Psi_r
\boldsymbol B^T
\boldsymbol k_*
}
$$

**这就是将整篇论文 NI-RB 方法展开后得到的完整快速正演数学公式之一。**

当不同系数采用独立核超参数时，应分别预测每个系数，再进行矩阵重构。

---

## 九、第七部分：为什么叫“非侵入式”约化基方法？

这个问题需要与传统侵入式约化基方法进行比较。

### 9.1 传统侵入式 RB 方法

考虑原始有限元控制方程

$$
\boldsymbol A(\boldsymbol\eta)
\boldsymbol u(\boldsymbol\eta)
=
\boldsymbol b(\boldsymbol\eta)
$$

对整个电磁场状态进行降阶：

$$
\boldsymbol u
\approx
\boldsymbol V_r\boldsymbol a
$$

代入原方程

$$
\boldsymbol A
\boldsymbol V_r\boldsymbol a
\approx
\boldsymbol b
$$

定义残差

$$
\boldsymbol R=
\boldsymbol b-
\boldsymbol A\boldsymbol V_r\boldsymbol a
$$

使用 Galerkin 投影，令

$$
\boldsymbol V_r^H\boldsymbol R=0
$$

于是

$$
\boldsymbol V_r^H
\boldsymbol A
\boldsymbol V_r
\boldsymbol a
=
\boldsymbol V_r^H\boldsymbol b
$$

定义降阶矩阵

$$
\boldsymbol A_r=
\boldsymbol V_r^H
\boldsymbol A
\boldsymbol V_r
$$

$$
\boldsymbol b_r=
\boldsymbol V_r^H\boldsymbol b
$$

得到

$$
\boxed{
\boldsymbol A_r(\boldsymbol\eta)
\boldsymbol a(\boldsymbol\eta)
=
\boldsymbol b_r(\boldsymbol\eta)
}
$$

其在线阶段仍需求解降阶线性方程组。

这种方法一般需要访问正演程序内部的：

- 有限元刚度矩阵。
- 质量矩阵。
- 边界条件。
- 方程组组装过程。
- 电磁场自由度。

因而称为侵入式方法。

---

### 9.2 非侵入式 NI-RB 方法

NI-RB 直接通过机器学习获得

$$
\boxed{
\boldsymbol a(\boldsymbol\eta)
\approx
\mathcal G_\theta(\boldsymbol\eta)
}
$$

然后

$$
\boxed{
\widehat{\boldsymbol d}
=
\boldsymbol\Psi_r
\mathcal G_\theta(\boldsymbol\eta)
}
$$

在论文的实现中，只需要获取正演结果即可进行训练。

因此从方法上可以直接使用：

- GoFEM。
- ModEM。
- FEMTIC。
- SimPEG。
- 自己开发的有限元或有限差分正演程序。

无需修改这些程序的内部矩阵求解过程。

| 对比项目 | Intrusive RB | NI-RB |
|---|---|---|
| 基函数来源 | 物理正演快照 | 物理正演快照 |
| 系数获得方式 | Galerkin 投影求解 | 机器学习预测 |
| 访问 PDE 内部矩阵 | 通常需要 | 无需 |
| 在线求解降阶 PDE | 需要 | 无需 |
| 物理约束 | 投影残差约束 | 物理快照及其子空间约束 |
| 非线性问题 | 可能需要额外降阶技术 | 可使用非线性回归 |
| 现有正演程序复用 | 相对复杂 | 方便 |

---

### 9.3 NI-RB 究竟是不是物理约束机器学习？

这是评价这篇论文时值得认真区分的地方。

传统 PINN 的损失函数可以写成

$$
\mathcal L=
\lambda_d\mathcal L_{\mathrm{data}}
+
\lambda_p\mathcal L_{\mathrm{PDE}}
+
\lambda_b\mathcal L_{\mathrm{BC}}
$$

其中例如

$$
\mathcal L_{\mathrm{PDE}}
=
\left\|
\nabla^2E_x+
i\omega\mu_0\sigma E_x
\right\|^2
$$

而论文 NI-RB 的机器学习训练目标主要是约化系数的预测精度。

物理信息通过

$$
\boldsymbol\Psi_r=
\operatorname{POD}
\left(
\mathcal F_{\mathrm{Maxwell}}
(\boldsymbol\eta^{(1)}),\ldots,
\mathcal F_{\mathrm{Maxwell}}
(\boldsymbol\eta^{(N)})
\right)
$$

进入代理模型。

因此预测结果受到已学习的物理响应子空间限制。

但需要严格指出：

$$
\widehat{\boldsymbol d}
\in\operatorname{span}(\boldsymbol\Psi_r)
$$

并不能保证存在一个满足对应地下模型 Maxwell 方程的精确电磁场，恰好产生该响应。

即使每一个快照都满足

$$
\boldsymbol A(\boldsymbol\eta_j)
\boldsymbol u_j=\boldsymbol b_j
$$

任意线性组合

$$
\widehat{\boldsymbol u}=
\sum_jc_j\boldsymbol u_j
$$

通常也不能保证

$$
\boldsymbol A(\boldsymbol\eta_*)
\widehat{\boldsymbol u}
=
\boldsymbol b_*
$$

因此，这篇论文的物理基础更准确地说是**利用物理正演快照构造受限的低维响应空间**。它没有显式强制每次预测的 PDE 残差为零。

---

## 十、第八部分：论文最有特色的复阻抗 NI-RB

论文除了分别对视电阻率、相位进行建模，还研究了直接对复阻抗进行降阶建模。

这一部分对大地电磁反演尤其有价值。

### 10.1 为什么直接学习复阻抗？

大地电磁阻抗满足

$$
Z=Z_R+iZ_I
$$

并且

$$
\rho_a=
\frac{Z_R^2+Z_I^2}{\omega\mu_0}
$$

$$
\phi=
\operatorname{atan2}(Z_I,Z_R)
$$

如果分别训练视电阻率和相位代理模型，每个频率需要建立四个模型：

$$
\rho_a^{TE},\quad
\phi^{TE},\quad
\rho_a^{TM},\quad
\phi^{TM}
$$

直接预测复阻抗则能够在同一个复数表示中保留幅值与相位的耦合关系。

预测完成后，再利用物理公式计算视电阻率与相位。

---

### 10.2 复数 POD 分解

构造复阻抗快照矩阵

$$
\boldsymbol S_Z
=
\boldsymbol S_R+
i\boldsymbol S_I
$$

对其进行复数 SVD：

$$
\boxed{
\boldsymbol S_Z=
\boldsymbol U
\boldsymbol\Sigma
\boldsymbol V^H
}
$$

此处

$$
\boldsymbol V^H=
\overline{\boldsymbol V}^{T}
$$

代表共轭转置。

复数正交性满足

$$
\boldsymbol\Psi_r^H\boldsymbol\Psi_r
=
\boldsymbol I
$$

因此复数 POD 系数为

$$
\boxed{
\boldsymbol A_Z=
\boldsymbol\Psi_r^H\boldsymbol S_Z
}
$$

预测重构为

$$
\boxed{
\widehat{\boldsymbol Z}
=
\boldsymbol\Psi_r
\widehat{\boldsymbol a}_Z
}
$$

这里必须注意，复数情况下使用共轭转置 $H$，直接使用普通转置 $T$ 一般会得到错误的投影系数。

---

### 10.3 原文式（13）的复数实矩阵表示

由于常规机器学习算法主要使用实数运算，作者将复矩阵映射到实数空间。

对于

$$
\boldsymbol W=
\boldsymbol W_R+i\boldsymbol W_I
$$

定义

$$
\boxed{
\mathcal R(\boldsymbol W)
=
\begin{bmatrix}
\boldsymbol W_R&-\boldsymbol W_I\\
\boldsymbol W_I&\boldsymbol W_R
\end{bmatrix}
}
\tag{13}
$$

如果

$$
\boldsymbol W\in\mathbb C^{m\times n}
$$

则

$$
\mathcal R(\boldsymbol W)
\in\mathbb R^{2m\times2n}
$$

为什么能够这样转换？

考虑一个复数矩阵乘法

$$
\boldsymbol y=\boldsymbol W\boldsymbol x
$$

其中

$$
\boldsymbol x=\boldsymbol x_R+i\boldsymbol x_I
$$

展开得到

$$
\boldsymbol y=
(\boldsymbol W_R\boldsymbol x_R-
\boldsymbol W_I\boldsymbol x_I)
+
i(\boldsymbol W_I\boldsymbol x_R+
\boldsymbol W_R\boldsymbol x_I)
$$

因此

$$
\boxed{
\begin{bmatrix}
\boldsymbol y_R\\
\boldsymbol y_I
\end{bmatrix}
=
\begin{bmatrix}
\boldsymbol W_R&-\boldsymbol W_I\\
\boldsymbol W_I&\boldsymbol W_R
\end{bmatrix}
\begin{bmatrix}
\boldsymbol x_R\\
\boldsymbol x_I
\end{bmatrix}
}
$$

这种映射保持复数乘法的代数结构。

$$
\mathcal R(\boldsymbol A\boldsymbol B)
=
\mathcal R(\boldsymbol A)
\mathcal R(\boldsymbol B)
$$

论文特别强调，POD 和基函数投影在复数域完成，进入机器学习步骤时再进行实数转换，预测后恢复复数系数并进行重构。

详细流程见[论文式（13）及 Fig. 9](https://academic.oup.com/gji/article/242/1/ggaf166/8129699)。

---

### 10.4 复阻抗误差如何传递到视电阻率和相位？

这一部分是对论文的进一步数学推导。

令预测阻抗为

$$
\widehat Z=Z+\delta Z
$$

视电阻率误差为

$$
\delta\rho_a
=
\frac{
|Z+\delta Z|^2-|Z|^2
}{
\omega\mu_0
}
$$

展开得到

$$
\delta\rho_a=
\frac{
2\operatorname{Re}(\overline Z\delta Z)
+
|\delta Z|^2
}{
\omega\mu_0
}
$$

忽略二阶小量

$$
\boxed{
\frac{\delta\rho_a}{\rho_a}
\approx
2\operatorname{Re}
\left(
\frac{\delta Z}{Z}
\right)
}
$$

相位满足

$$
\phi=\arg Z
$$

因此一阶扰动为

$$
\boxed{
\delta\phi
\approx
\operatorname{Im}
\left(
\frac{\delta Z}{Z}
\right)
}
$$

这里相位单位为弧度。

假设阻抗相对误差为 1%，则一阶意义下可能产生接近 2% 的视电阻率相对误差，或者约 $0.573^\circ$ 的相位误差，具体取决于误差方向。

这说明直接学习复阻抗具有明确的物理优势，同时也要求在评价模型精度时分别检查其派生响应。

---

## 十一、第九部分：NI-RB 的误差究竟来源于哪里？

这是复现和改进该论文时非常重要的一部分。

设真实的标准化响应为

$$
\boldsymbol s
$$

其精确 POD 投影系数为

$$
\boldsymbol a=
\boldsymbol\Psi_r^H\boldsymbol s
$$

机器学习预测系数为

$$
\widehat{\boldsymbol a}
$$

最终预测结果为

$$
\widehat{\boldsymbol s}
=
\boldsymbol\Psi_r
\widehat{\boldsymbol a}
$$

则总误差为

$$
\boldsymbol e=
\boldsymbol s-
\boldsymbol\Psi_r
\widehat{\boldsymbol a}
$$

引入真实投影系数：

$$
\boldsymbol e=
\underbrace{
\boldsymbol s-
\boldsymbol\Psi_r\boldsymbol a
}_{\text{POD截断误差}}
+
\underbrace{
\boldsymbol\Psi_r
(\boldsymbol a-\widehat{\boldsymbol a})
}_{\text{机器学习回归误差}}
$$

由于 POD 投影残差与保留子空间正交：

$$
\boldsymbol\Psi_r^H
(\boldsymbol s-\boldsymbol\Psi_r\boldsymbol a)=0
$$

因此可以得到严格的误差分解

$$
\boxed{
\begin{aligned}
\|\boldsymbol s-\widehat{\boldsymbol s}\|_2^2
={}&
\|(\boldsymbol I-
\boldsymbol\Psi_r\boldsymbol\Psi_r^H)
\boldsymbol s\|_2^2\\
&+
\|\boldsymbol a-\widehat{\boldsymbol a}\|_2^2
\end{aligned}
}
$$

即

$$
\boxed{
E_{\mathrm{total}}^2
=
E_{\mathrm{POD}}^2+
E_{\mathrm{ML}}^2
}
$$

该等式成立于相同的标准化空间和正交内积下。

它直接给出了模型优化方向。

| 误差来源 | 原因 | 改进方式 |
|---|---|---|
| POD 截断误差 | 保留基函数过少 | 增加基函数数量 |
| 子空间泛化误差 | 训练模型无法覆盖测试结构 | 增加快照多样性 |
| ML 回归误差 | 系数预测不准确 | 改进 GP、NN 或训练样本 |
| 局部响应误差 | 高梯度区域表示不足 | 加权 POD、局部 POD |
| 数值正演误差 | 网格或求解器精度不足 | 提高高保真正演精度 |

如果你后续准备复现论文，我建议一定单独计算测试集上的 POD 投影误差和机器学习误差。

单独关注最终正演误差，很难判断应该增加基函数数量，还是应该改进机器学习模型。

---

## 十二、第十部分：论文的实验结果说明了什么？

根据原论文 Table 2，在 1 Hz 条件下，高斯过程回归模型获得如下结果。

| 响应类型 | POD 基函数数量 | 全局训练误差 | 全局验证误差 | 最大局部误差 |
|---|---:|---:|---:|---:|
| TE 相位 | 6 | $8.22\times10^{-9}$ | $9.54\times10^{-7}$ | 0.34% |
| TE 视电阻率 | 4 | $1.96\times10^{-9}$ | $9.07\times10^{-8}$ | 0.21% |
| TM 相位 | 6 | $4.64\times10^{-9}$ | $3.45\times10^{-8}$ | 0.18% |
| TM 视电阻率 | 4 | $3.19\times10^{-9}$ | $1.54\times10^{-8}$ | 0.11% |

复阻抗模型采用了 4 个复数基函数，最大局部误差略高于 2.5%。

论文报告的单频在线计算成本为：

| 方法 | 单频计算时间 | 加速倍数，约 |
|---|---:|---:|
| GoFEM | 6740 ms | 1 |
| NI-RB 相位 | 0.213 ms | 31643 |
| NI-RB 视电阻率 | 0.212 ms | 31792 |
| NI-RB 复阻抗 | 0.572 ms | 11783 |

数据来源为[原论文 Table 2、Table 3 及 Fig. 10](https://academic.oup.com/gji/article/242/1/ggaf166/8129699)。

这些结果表明，在该固定结构、低维参数化地热模型中，地表 MT 响应具有非常明显的低秩特征。

不过这些加速倍数对应训练完成之后的在线阶段，并未包含生成训练集及训练模型所需要的全部时间。

---

## 十三、第十一部分：NI-RB 如何实现全局灵敏度分析？

论文后半部分主要讨论使用 NI-RB 进行 Sobol 全局灵敏度分析。

### 13.1 传统局部灵敏度

大地电磁反演中常用的灵敏度矩阵为

$$
\boxed{
J_{ij}=
\frac{\partial d_i}{\partial m_j}
}
$$

矩阵表示为

$$
\boldsymbol J=
\begin{bmatrix}
\frac{\partial d_1}{\partial m_1}&
\cdots&
\frac{\partial d_1}{\partial m_p}\\
\vdots&\ddots&\vdots\\
\frac{\partial d_{N_d}}{\partial m_1}&
\cdots&
\frac{\partial d_{N_d}}{\partial m_p}
\end{bmatrix}
$$

局部灵敏度描述的是某个参考模型附近的响应变化：

$$
\Delta\boldsymbol d
\approx
\boldsymbol J(\boldsymbol m_0)
\Delta\boldsymbol m
$$

但地球物理正演往往具有明显非线性。

因此不同参考模型对应的 Jacobian 可能明显不同。

---

### 13.2 Sobol 全局灵敏度分析的数学基础

取一个标量响应，例如某测点的视电阻率

$$
Y=f(\eta_1,\eta_2,\eta_3,\eta_4)
$$

将输入参数视为相互独立的随机变量。

Sobol 函数分解为

$$
\begin{aligned}
f(\boldsymbol\eta)
={}&f_0+
\sum_i f_i(\eta_i)\\
&+\sum_{i<j}f_{ij}(\eta_i,\eta_j)\\
&+\sum_{i<j<k}f_{ijk}(\eta_i,\eta_j,\eta_k)\\
&+\cdots
\end{aligned}
$$

其中

$$
f_0=\mathbb E[Y]
$$

在相应的正交分解条件下，响应方差满足

$$
\boxed{
\operatorname{Var}(Y)
=
\sum_iV_i+
\sum_{i<j}V_{ij}
+
\cdots+
V_{1,2,\ldots,p}
}
$$

一阶方差为

$$
V_i=
\operatorname{Var}_{\eta_i}
\left[
\mathbb E(Y|\eta_i)
\right]
$$

因此一阶 Sobol 指数为

$$
\boxed{
S_i=
\frac{
\operatorname{Var}_{\eta_i}
[\mathbb E(Y|\eta_i)]
}{
\operatorname{Var}(Y)
}
}
$$

它描述单独改变第 $i$ 个地下参数能够解释多少响应方差。

---

### 13.3 总效应 Sobol 指数

总效应指数包括该参数自身及其与其他参数的交互作用。

$$
\boxed{
S_{T_i}
=
1-
\frac{
\operatorname{Var}_{\boldsymbol\eta_{\sim i}}
\left[
\mathbb E(Y|\boldsymbol\eta_{\sim i})
\right]
}{
\operatorname{Var}(Y)
}
}
$$

等价地

$$
S_{T_i}
=
\frac{
\mathbb E_{\boldsymbol\eta_{\sim i}}
[
\operatorname{Var}_{\eta_i}
(Y|\boldsymbol\eta_{\sim i})
]
}{
\operatorname{Var}(Y)
}
$$

其中

$$
\boldsymbol\eta_{\sim i}
$$

表示除第 $i$ 个参数外的其他所有参数。

于是

$$
\boxed{
S_{T_i}-S_i
}
$$

反映了该参数参与的高阶交互效应。

例如

$$
S_{\mathrm{CC}}=0.30
$$

$$
S_{T,\mathrm{CC}}=0.65
$$

意味着黏土盖层自身可以解释 30% 的响应方差，而包含其交互作用的全部贡献达到 65%。

这里的数值仅用于示例。

需要区分，Sobol 交互作用描述的是模型输出对多个参数联合变化的依赖，不能直接等同于输入参数之间的统计相关性。

---

### 13.4 为什么需要 NI-RB？

论文采用

$$
N=2^{17}=131072
$$

作为基础采样数量。

在四个参数且包含二阶采样设计的条件下，常见 Saltelli 采样所需计算次数为

$$
N_{\mathrm{eval}}
=
N(2p+2)
$$

因此

$$
N_{\mathrm{eval}}
=
131072(2\times4+2)
$$

$$
\boxed{
N_{\mathrm{eval}}=1310720
}
$$

约 131 万次正演。

如果按照论文报告的 GoFEM 单频时间估算，串行计算需要

$$
1310720\times6.74
\approx8.83\times10^6\ \mathrm{s}
$$

约为

$$
102.25\ \mathrm{天}
$$

而使用单次约 0.212 ms 的视电阻率代理模型，按逐样本时间简单估算为

$$
1310720\times0.000212
\approx278\ \mathrm{s}
$$

约 4.6 分钟。

批量矩阵预测还可能进一步降低实际运行时间。

这正是 NI-RB 对全局灵敏度分析的价值。

---

### 13.5 论文得到的地球物理认识

作者采用

$$
S_{\mathrm{threshold}}=10^{-2}
$$

作为判定参数具有明显影响的阈值。

研究发现：

1. 当四个地下电性参数同时变化时，围岩电导率对 MT 响应具有较强影响。
2. 固定围岩电导率之后，黏土盖层的重要性更加突出。
3. TM 模式对上升流体区的影响表现出与 TE 模式不同的敏感性。
4. 深部热源的可探测性受到其他电性单元参数变化的影响。
5. 固定部分已知参数可以改变剩余参数的灵敏度排序。

详细分析见[原论文全局灵敏度分析部分](https://academic.oup.com/gji/article/242/1/ggaf166/8129699)。

这些结论受到模型结构、频率、采样分布和参数范围的限制，不能直接推广到任意地热系统。

---

## 十四、第十二部分：进一步推导 NI-RB 的解析 Jacobian

**如果你的研究方向是大地电磁反演，我认为这一部分比原论文的 Sobol 分析更值得进一步研究。**

论文主要进行全局灵敏度分析，但 NI-RB 实际上还可以用于快速计算局部灵敏度矩阵。

以下是基于论文方法的扩展推导。

### 14.1 从 NI-RB 正演公式求导

考虑正演代理模型

$$
\widehat{\boldsymbol d}(\boldsymbol m)
=
\boldsymbol c+
\boldsymbol D
\boldsymbol\Psi_r
\boldsymbol a(\boldsymbol m)
$$

由于离线阶段训练完成之后

$$
\boldsymbol\Psi_r
$$

保持不变，因此

$$
\frac{\partial\widehat{\boldsymbol d}}
{\partial m_j}
=
\boldsymbol D
\boldsymbol\Psi_r
\frac{\partial\boldsymbol a}
{\partial m_j}
$$

整个 Jacobian 为

$$
\boxed{
\boldsymbol J_{\mathrm{NI-RB}}
=
\boldsymbol D
\boldsymbol\Psi_r
\boldsymbol J_a
}
$$

其中

$$
\boldsymbol J_a=
\frac{\partial\boldsymbol a}
{\partial\boldsymbol m}
$$

矩阵维度为

$$
\underbrace{
\boldsymbol J_{\mathrm{NI-RB}}
}_{N_d\times p}
=
\underbrace{
\boldsymbol D\boldsymbol\Psi_r
}_{N_d\times r}
\underbrace{
\boldsymbol J_a
}_{r\times p}
$$

也就是说，只要计算低维基函数系数对地下模型参数的导数，就可以得到整个地表响应的代理 Jacobian。

---

### 14.2 高斯过程的解析导数

根据之前的 GPR 预测公式

$$
\widehat a_l(\boldsymbol m)
=
\boldsymbol k(\boldsymbol m)^T
\boldsymbol\alpha_l
$$

其中

$$
\boldsymbol\alpha_l=
(\boldsymbol K+\sigma_n^2\boldsymbol I)^{-1}
\boldsymbol y_l
$$

对第 $j$ 个参数求偏导：

$$
\boxed{
\frac{\partial\widehat a_l}
{\partial m_j}
=
\left(
\frac{\partial\boldsymbol k}
{\partial m_j}
\right)^T
\boldsymbol\alpha_l
}
$$

对于 Matérn-$5/2$ 核

$$
k=
\sigma_f^2
\left(
1+\sqrt5R+\frac53R^2
\right)e^{-\sqrt5R}
$$

有

$$
\boxed{
\frac{\partial k}
{\partial m_j}
=
-\frac{5\sigma_f^2}{3}
(1+\sqrt5R)e^{-\sqrt5R}
\frac{m_j-m_j'}{\ell_j^2}
}
$$

因此可以直接解析计算系数导数。

这意味着训练完成之后，可以通过核函数求导快速获得代理模型的 Jacobian，无需针对每个参数重新执行高保真有限差分正演。

如果采用神经网络预测系数，则可以通过 PyTorch 自动微分获取

$$
\boldsymbol J_a
=
\frac{\partial\mathcal G_\theta}
{\partial\boldsymbol m}
$$

---

### 14.3 复阻抗 Jacobian 向视电阻率和相位 Jacobian 转换

假设已经得到

$$
\frac{\partial Z}{\partial m_j}
$$

由于

$$
\rho_a=
\frac{|Z|^2}{\omega\mu_0}
$$

因此

$$
\boxed{
\frac{\partial\rho_a}{\partial m_j}
=
\frac{2}{\omega\mu_0}
\operatorname{Re}
\left(
\overline Z
\frac{\partial Z}{\partial m_j}
\right)
}
$$

相位导数为

$$
\boxed{
\frac{\partial\phi}{\partial m_j}
=
\operatorname{Im}
\left(
\frac{1}{Z}
\frac{\partial Z}{\partial m_j}
\right)
}
$$

如果采用对数视电阻率

$$
d_\rho=\log_{10}\rho_a
$$

则

$$
\boxed{
\frac{\partial\log_{10}\rho_a}
{\partial m_j}
=
\frac{2}{\ln10}
\operatorname{Re}
\left(
\frac1Z
\frac{\partial Z}{\partial m_j}
\right)
}
$$

上述公式可以直接连接大地电磁反演中的数据灵敏度计算。

---

## 十五、如何将 NI-RB 应用到大地电磁反演？

采用标准正则化反演目标函数

$$
\boxed{
\Phi(\boldsymbol m)
=
\frac12
\left\|
\boldsymbol W_d
[
\mathcal F(\boldsymbol m)
-\boldsymbol d_{\mathrm{obs}}
]
\right\|_2^2
+
\frac{\lambda}{2}
\left\|
\boldsymbol W_m
(\boldsymbol m-\boldsymbol m_{\mathrm{ref}})
\right\|_2^2
}
$$

将 NI-RB 代理正演代入

$$
\mathcal F(\boldsymbol m)
\approx
\boldsymbol c+
\boldsymbol D
\boldsymbol\Psi_r
\mathcal G_\theta(\boldsymbol m)
$$

则目标函数梯度为

$$
\boxed{
\begin{aligned}
\nabla\Phi
={}&
\boldsymbol J_a^T
\boldsymbol\Psi_r^T
\boldsymbol D^T
\boldsymbol W_d^T\boldsymbol W_d
(\widehat{\boldsymbol d}-\boldsymbol d_{\mathrm{obs}})\\
&+
\lambda
\boldsymbol W_m^T\boldsymbol W_m
(\boldsymbol m-\boldsymbol m_{\mathrm{ref}})
\end{aligned}
}
$$

这里假设采用实数数据向量。

进一步使用 Gauss–Newton 方法：

$$
\boxed{
\begin{aligned}
[
\boldsymbol J^T\boldsymbol W_d^T
\boldsymbol W_d\boldsymbol J
+
\lambda\boldsymbol W_m^T\boldsymbol W_m
]
\Delta\boldsymbol m
=
-\nabla\Phi
\end{aligned}
}
$$

模型更新

$$
\boldsymbol m_{k+1}
=
\boldsymbol m_k+\alpha_k\Delta\boldsymbol m
$$

这样可以得到一个 NI-RB 辅助的大地电磁快速反演框架。

但是这里存在非常重要的秩限制：

$$
\boxed{
\operatorname{rank}
(\boldsymbol J_{\mathrm{NI-RB}})
\leq r
}
$$

如果一个代理模型只保留 4 个实数基函数，那么由它产生的单组响应 Jacobian 最多具有 4 个独立方向。

对于论文的四参数地热模型，这是合理的。

对于包含数万乃至数十万个未知电阻率单元的二维、三维反演，这种低秩限制可能导致严重的信息损失。不同频率与极化模式联合使用可以增加可表示的方向，但仍然需要专门验证。

此外，正演误差很小也不保证 Jacobian 误差很小。因此实际反演中还需要进行导数验证、高保真正演校正以及训练域检查。

---

## 十六、NI-RB 与 FNO、EFDO、DeepONet 的数学联系

结合大地电磁深度学习正演研究，这篇论文还可以从神经算子的角度理解。

### 16.1 NI-RB 的数学形式

$$
\boxed{
\widehat d(x;\boldsymbol m)
=
\sum_{l=1}^{r}
a_l(\boldsymbol m)\psi_l(x)
}
$$

其中

$$
a_l(\boldsymbol m)=\mathcal G_{\theta,l}(\boldsymbol m)
$$

基函数 $\psi_l(x)$ 通过 POD 获得。

### 16.2 DeepONet 的数学形式

典型 DeepONet 可以写成

$$
\boxed{
\widehat d(x;\boldsymbol m)
=
\sum_{l=1}^{r}
b_l(\boldsymbol m)t_l(x)+b_0
}
$$

其中：

- Branch Net 学习模型参数到系数的映射。
- Trunk Net 学习坐标到基函数值的映射。

二者存在非常明显的对应关系。

| NI-RB | DeepONet |
|---|---|
| POD 基函数 $\psi_l(x)$ | Trunk Net 输出 $t_l(x)$ |
| GP/NN 系数 $a_l(\boldsymbol m)$ | Branch Net 输出 $b_l(\boldsymbol m)$ |
| SVD 提前确定基函数 | 网络训练确定基函数 |
| 基函数正交归一 | 通常没有显式正交约束 |
| 主要适合固定输出离散位置 | 可以学习连续坐标查询 |

因此，使用神经网络替代 GPR 的 NI-RB，可以看成一种固定 POD 基函数的 DeepONet 类模型，与 POD-DeepONet 的思想高度接近。

---

### 16.3 与 FNO 的联系

FNO 的典型频域积分层为

$$
\boldsymbol v_{l+1}(x)
=
\sigma\left[
\boldsymbol W_l\boldsymbol v_l(x)
+
\mathcal F^{-1}
\left(
\boldsymbol R_l(k)
\mathcal F(\boldsymbol v_l)(k)
\right)
\right]
$$

它利用 Fourier 基函数

$$
\psi_k(x)=e^{ikx}
$$

进行特征表示。

而 POD 通过实际正演数据获得

$$
\psi_l(x)
=
\operatorname{SVD}(\boldsymbol S)_l
$$

两者都涉及低维或截断的模式表示，但截断对象不同。

| 对比项目 | NI-RB | FNO |
|---|---|---|
| 基函数 | 数据自适应 POD 基 | Fourier 基 |
| 降阶空间 | 输出响应空间 | 网络中间特征空间 |
| 物理信息来源 | 正演快照 | 训练数据及可选物理约束 |
| 网络复杂度 | 低至中等 | 通常较高 |
| 高维地下模型输入 | 需要合适编码器 | 可直接处理规则网格场 |
| 可解释性 | 可直接分析 POD 模式 | 需要分析网络特征 |

---

### 16.4 一个适合大地电磁研究的改进方向

如果你正在研究复杂二维或三维大地电磁神经算子正演，可以考虑将 NI-RB 与 FNO、EFDO 或 U-Net 的编码器结合。

例如建立

$$
\boxed{
\widehat{\boldsymbol Z}
=
\boldsymbol\Psi_Z
\mathcal G_{\mathrm{FNO}}
(\log_{10}\boldsymbol\rho,\log_{10}f)
}
$$

整体结构可以设计为

```text
       二维或三维地下电阻率模型
                    │
                    ↓
             log10 电阻率
                    │
                    ↓
           FNO / EFDO / U-Net
                    │
          频率编码 ──┤
                    ↓
               特征提取
                    │
                    ↓
          预测复数 POD 系数
                    │
                    ↓
            固定复数 POD 基
                    │
                    ↓
             重构复阻抗 Z
                  ↙   ↘
              视电阻率  相位
```

可以构建联合损失函数

$$
\boxed{
\mathcal L=
\lambda_1\mathcal L_a+
\lambda_2\mathcal L_Z+
\lambda_3\mathcal L_{\rho}+
\lambda_4\mathcal L_\phi
}
$$

其中

$$
\mathcal L_a=
\|\widehat{\boldsymbol a}
-\boldsymbol a\|_2^2
$$

$$
\mathcal L_Z=
\frac{
\|\widehat{\boldsymbol Z}-\boldsymbol Z\|_2^2
}{
\|\boldsymbol Z\|_2^2+\epsilon
}
$$

$$
\mathcal L_\rho=
\|\log_{10}\widehat{\boldsymbol\rho}_a
-\log_{10}\boldsymbol\rho_a\|_2^2
$$

$$
\mathcal L_\phi=
\sum_j
\left[
1-\cos(\widehat\phi_j-\phi_j)
\right]
$$

这样可以同时约束低维系数、复阻抗、视电阻率和相位。

这一结构属于我基于论文提出的扩展研究方案，原论文没有进行上述神经算子实验。

---

## 十七、如何用 Python 实现论文的核心数学过程？

以下代码展示实数响应情况下 NI-RB 的核心逻辑。

假设已有150组训练模型和对应的 MT 正演数据。

```python
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

## X_train.shape = (150, 4)
## Y_train.shape = (150, n_receivers)

## ========================================
## 1. 参数和正演响应标准化
## ========================================

x_scaler = StandardScaler()
y_scaler = StandardScaler()

X = x_scaler.fit_transform(X_train)
Y = y_scaler.fit_transform(Y_train)

## ========================================
## 2. 构造快照矩阵
## ========================================

S = Y.T

## S.shape = (n_receivers, 150)

## ========================================
## 3. POD / SVD
## ========================================

U, singular_values, Vh = np.linalg.svd(
    S,
    full_matrices=False
)

## ========================================
## 4. 根据累计能量确定基函数数量
## ========================================

energy = singular_values ** 2

energy_ratio = np.cumsum(energy) / np.sum(energy)

tol = 1e-4

r = np.searchsorted(
    energy_ratio,
    1.0 - tol
) + 1

print("Number of POD modes:", r)

## ========================================
## 5. 提取 POD 基函数
## ========================================

Psi = U[:, :r]

## ========================================
## 6. 投影得到真实 POD 系数
## ========================================

A = Psi.T @ S

## A.shape = (r, 150)

## ========================================
## 7. 训练高斯过程回归
## ========================================

kernel = Matern(
    length_scale=np.ones(X.shape[1]),
    length_scale_bounds=(1e-5, 1e5),
    nu=2.5
)

gp = GaussianProcessRegressor(
    kernel=kernel,
    alpha=1e-10,
    normalize_y=True,
    n_restarts_optimizer=0
)

gp.fit(X, A.T)

## ========================================
## 8. 在线快速正演
## ========================================

def ni_rb_forward(X_new):

    X_new = np.atleast_2d(X_new)

    X_scaled = x_scaler.transform(X_new)

    # 预测低维基函数系数
    A_pred = gp.predict(X_scaled)
    A_pred = A_pred.reshape(len(X_new), r)

    # POD 重构
    Y_scaled = A_pred @ Psi.T

    # 恢复物理量
    Y_pred = y_scaler.inverse_transform(Y_scaled)

    return Y_pred
```

其核心计算实际上可以浓缩为四行：

```python
U, s, Vh = np.linalg.svd(S, full_matrices=False)

Psi = U[:, :r]

A = Psi.T @ S

S_pred = Psi @ gp.predict(X_new).T
```

对于复阻抗，只需要将核心投影改为

```python
A_complex = Psi.conj().T @ S_complex
```

再将复数系数转换成实数训练目标，例如

```python
A_real = np.concatenate(
    [A_complex.real, A_complex.imag],
    axis=0
)
```

预测完成后恢复复数：

```python
A_pred_complex = (
    A_pred_real[:r, :]
    + 1j * A_pred_real[r:, :]
)

Z_pred = Psi @ A_pred_complex
```

这里使用的是简洁的实虚部拼接实现，便于理解复数系数回归，与原论文式（13）的完整分块矩阵表示存在实现差异。以上属于教学示例，尚未使用原论文数据进行运行验证。

---

## 十八、对这篇论文的综合评价

### 18.1 最重要的创新价值

我认为这篇论文对大地电磁研究最有价值的地方包括以下四点。

#### 第一，将大地电磁正演转化为低维系数预测问题

$$
\mathcal F:
\boldsymbol m\rightarrow\boldsymbol d
$$

被分解为

$$
\boldsymbol m
\rightarrow
\boldsymbol a
\rightarrow
\boldsymbol d
$$

降低了机器学习任务的复杂度。

#### 第二，能够充分复用已有数值正演代码

只需输出快照，无需深入修改 ModEM、GoFEM、FEMTIC 或 SimPEG 的求解器。

#### 第三，支持复数电磁传递函数降阶

通过复数 POD 保留阻抗实虚部的联合表示，为阻抗域正反演提供了有价值的思路。

#### 第四，使大规模全局灵敏度分析成为可能

百万次正演需求可以由训练完成的代理模型承担，大幅降低计算成本。

---

### 18.2 原论文存在的局限性

| 局限性 | 对实际 MT 正反演的影响 |
|---|---|
| 只有四个可变电性参数 | 难以直接证明适用于高维网格反演 |
| 几何形态固定 | 无法直接预测任意异常体形态 |
| 不同频率分别训练 | 跨频率泛化能力尚未充分验证 |
| 没有显式 PDE 残差约束 | 难以严格保证预测物理一致性 |
| 全局 POD 截断 | 对局部突变及移动异常体可能不够有效 |
| 未充分验证代理 Jacobian | 正演精度不能直接代表反演梯度精度 |
| 采用简化二维模型 | 复杂三维地形和电性模型仍需验证 |

其中最关键的是，原论文的快速正演建立在固定几何结构、少量变化参数的前提之下。

如果改为数万个独立变化的地下电阻率单元，其快照矩阵的奇异值衰减规律可能完全不同，所需基函数数量、训练模型数量和回归难度也会显著增加。

---

## 十九、最终总结：用五个公式理解整篇论文

#### 公式一：高保真大地电磁物理正演

$$
\boxed{
\boldsymbol A(\boldsymbol m,\omega)
\boldsymbol u=
\boldsymbol b
}
$$

#### 公式二：建立正演响应快照矩阵

$$
\boxed{
\boldsymbol S=
\left[
\mathcal F(\boldsymbol m_1),
\ldots,
\mathcal F(\boldsymbol m_N)
\right]
}
$$

#### 公式三：POD 提取低维物理响应基函数

$$
\boxed{
\boldsymbol S
=
\boldsymbol U\boldsymbol\Sigma\boldsymbol V^H
\approx
\boldsymbol\Psi_r\boldsymbol A_r
}
$$

#### 公式四：机器学习预测基函数系数

$$
\boxed{
\boldsymbol a(\boldsymbol m)
=
\boldsymbol\Psi_r^H
\boldsymbol s(\boldsymbol m)
\approx
\mathcal G_\theta(\boldsymbol m)
}
$$

#### 公式五：重构大地电磁正演响应

$$
\boxed{
\widehat{\boldsymbol d}(\boldsymbol m)
=
\boldsymbol c+
\boldsymbol D
\boldsymbol\Psi_r
\mathcal G_\theta(\boldsymbol m)
}
$$

---

**整篇论文的数学本质，就是对参数化 Maxwell 方程产生的观测响应流形进行低秩逼近，通过 POD 提取空间基函数，通过机器学习逼近参数相关的低维坐标，最终实现高维非线性大地电磁正演算子的快速近似。**

如果从你后续开展大地电磁深度学习正反演研究的角度考虑，我最建议深入研究下面两个公式：

$$
\boxed{
\widehat{\boldsymbol Z}(\boldsymbol m,\omega)
=
\boldsymbol\Psi_Z
\mathcal G_\theta(\boldsymbol m,\omega)
}
$$

以及

$$
\boxed{
\frac{\partial\widehat{\boldsymbol Z}}
{\partial\boldsymbol m}
=
\boldsymbol\Psi_Z
\frac{\partial\mathcal G_\theta}
{\partial\boldsymbol m}
}
$$

前者对应**复阻抗快速神经算子正演**，后者对应**低维解析或自动微分灵敏度计算**。将二者结合，并针对复杂电性模型验证降阶误差和梯度精度，是这篇论文向大地电磁快速反演拓展时很有研究价值的方向。


> **我的提问**：里面的数学公式我还是有点不太理解，能否从4.1弱形式开始讲解推导公式，很多公式你都是直接给出，默认我会


可以。上一轮我的推导确实跳过了很多重要的中间步骤，尤其是从偏微分方程到弱形式、从弱形式到有限元矩阵，以及从有限元解到 POD 降阶这一系列过程。如果没有系统学习过泛函分析、有限元理论和矩阵分析，很容易出现每个符号都认识，但不知道为什么要这样计算的情况。

这一次我们把它当作一门**从零开始的大地电磁有限元与降阶模型课程**来学习。

我会尽量做到每引入一个公式，都解释四个问题：

1. 这个公式是从哪里来的？
2. 为什么要进行这一步数学操作？
3. 每个符号具体代表什么？
4. 这一步与大地电磁正演、NI-RB 有什么关系？

我们先集中解决最基础、也是最关键的部分。

```text
Maxwell 方程
     ↓
二维 TE 模式偏微分方程
     ↓
强形式 Strong Form
     ↓
弱形式 Weak Form
     ↓
有限元形函数
     ↓
单元刚度矩阵和质量矩阵
     ↓
全局有限元矩阵
     ↓
求解地下电磁场
     ↓
计算地表阻抗
     ↓
构建 Snapshot 快照矩阵
     ↓
POD 降阶
```

下面不会默认你已经掌握有限元知识。

---

## 第一章 从偏微分方程开始理解

### 1.1 我们究竟要求解一个什么问题？

上一轮已经推导出二维大地电磁 TE 模式的控制方程，即论文式（9）：

$$
\boxed{
\nabla^2E_x+i\omega\mu_0\sigma E_x=0
}
$$

先不着急进行任何数学变换。

我们把它完全展开：

$$
\boxed{
\frac{\partial^2E_x}{\partial y^2}
+
\frac{\partial^2E_x}{\partial z^2}
+
i\omega\mu_0\sigma(y,z)E_x(y,z)
=0
}
$$

这里的地下模型可以简单表示为：

```text
                  y 方向 →
        0                         L
        ┌──────────────────────────┐
        │       σ₁ = 0.01 S/m      │
        │                          │
        │      ┌────────────┐      │
        │      │            │      │
   z    │      │ σ₂ = 1 S/m │      │
   ↓    │      │            │      │
        │      └────────────┘      │
        │                          │
        │       σ₁ = 0.01 S/m      │
        └──────────────────────────┘
```

对于这个地下模型，我们已经知道：

- 每个位置的电导率 $\sigma(y,z)$。
- 当前计算频率 $f$。
- 角频率 $\omega=2\pi f$。
- 磁导率 $\mu_0$。
- 给定的边界条件。

我们唯一要求解的未知函数是

$$
E_x(y,z)
$$

也就是说，希望知道地下每一个位置的电场值。

需要注意的是，频率域电场是一个复数：

$$
E_x(y,z)=E_R(y,z)+iE_I(y,z)
$$

其中：

- $E_R$ 为电场实部。
- $E_I$ 为电场虚部。
- 二者共同决定电场的振幅与相位。

为了简化后续推导，我们先将

$$
E_x(y,z)
$$

简写为

$$
u(y,z)
$$

再将

$$
i\omega\mu_0\sigma(y,z)
$$

简写为

$$
q(y,z)
$$

于是控制方程变成

$$
\boxed{
\frac{\partial^2u}{\partial y^2}
+
\frac{\partial^2u}{\partial z^2}
+
qu=0
}
$$

或者

$$
\boxed{
\nabla^2u+qu=0
}
$$

从现在开始，先把它当作一个普通的数学方程，等推导结束后再把电磁场的物理参数代回来。

---

### 1.2 什么是梯度、散度和拉普拉斯算子？

这几个数学符号在后面会反复出现，因此必须先理解。

#### （1）梯度 Gradient

对于一个二维标量函数

$$
u=u(y,z)
$$

其梯度定义为

$$
\boxed{
\nabla u=
\begin{bmatrix}
\displaystyle\frac{\partial u}{\partial y}\\\[6pt]
\displaystyle\frac{\partial u}{\partial z}
\end{bmatrix}
}
$$

它表示函数在不同空间方向上的变化率。

举一个简单例子。

假设

$$
u(y,z)=y^2+3z^2
$$

分别对 $y$、$z$ 求偏导：

$$
\frac{\partial u}{\partial y}=2y
$$

$$
\frac{\partial u}{\partial z}=6z
$$

因此

$$
\nabla u=
\begin{bmatrix}
2y\\
6z
\end{bmatrix}
$$

在点 $(1,2)$ 处：

$$
\nabla u(1,2)=
\begin{bmatrix}
2\\
12
\end{bmatrix}
$$

说明这个位置的函数沿 $z$ 方向变化得更快。

对于大地电磁场来说，梯度反映的是电场在空间上的变化。

而根据 Maxwell 方程，

$$
H_y=\frac{1}{i\omega\mu_0}
\frac{\partial E_x}{\partial z}
$$

因此，电场的空间导数还直接关系到磁场的计算。

---

#### （2）散度 Divergence

假设有一个二维向量场

$$
\boldsymbol F=
\begin{bmatrix}
F_y\\
F_z
\end{bmatrix}
$$

散度定义为

$$
\boxed{
\nabla\cdot\boldsymbol F
=
\frac{\partial F_y}{\partial y}
+
\frac{\partial F_z}{\partial z}
}
$$

梯度将一个标量函数变成向量。

散度将一个向量场变成标量。

---

#### （3）拉普拉斯算子 Laplacian

如果我们令

$$
\boldsymbol F=\nabla u
$$

那么

$$
\nabla\cdot\boldsymbol F
=
\nabla\cdot(\nabla u)
$$

将梯度定义代进去：

$$
=
\frac{\partial}{\partial y}
\left(
\frac{\partial u}{\partial y}
\right)
+
\frac{\partial}{\partial z}
\left(
\frac{\partial u}{\partial z}
\right)
$$

所以

$$
\boxed{
\nabla^2u
=
\nabla\cdot(\nabla u)
=
\frac{\partial^2u}{\partial y^2}
+
\frac{\partial^2u}{\partial z^2}
}
$$

仍然使用前面的例子：

$$
u=y^2+3z^2
$$

则

$$
\frac{\partial^2u}{\partial y^2}=2
$$

$$
\frac{\partial^2u}{\partial z^2}=6
$$

因此

$$
\nabla^2u=8
$$

从直观上可以把拉普拉斯算子理解为函数在某个位置附近的弯曲程度的一种度量。

现在再看 MT 方程

$$
\nabla^2u+i\omega\mu_0\sigma u=0
$$

它也可以写成

$$
\nabla^2u=-i\omega\mu_0\sigma u
$$

说明电场在空间中的弯曲程度受到电场自身、频率和地下电导率共同控制。

---

## 第二章 为什么需要弱形式？

### 2.1 什么是强形式 Strong Form？

我们目前有

$$
\nabla^2u+qu=0
$$

这要求在计算区域内，每一个满足经典求导条件的点都满足这个微分方程。

例如：

$$
\nabla^2u(1,1)+q(1,1)u(1,1)=0
$$

$$
\nabla^2u(1,2)+q(1,2)u(1,2)=0
$$

$$
\nabla^2u(2,1)+q(2,1)u(2,1)=0
$$

以此类推。

这种直接要求微分方程逐点成立的表达方式称为强形式。

问题在于，地下区域包含无穷多个空间点，计算机无法直接存储一个处处连续的未知函数。

所以我们必须进行离散化。

---

### 2.2 有限元如何近似一个连续函数？

先看一个一维问题。

假设真实电场曲线为

$$
u(y)=y^2
$$

我们只在三个节点上保存电场值。

| 节点 | 坐标 $y$ | 电场 $u$ |
|---|---:|---:|
| 1 | 0 | 0 |
| 2 | 1 | 1 |
| 3 | 2 | 4 |

然后用直线连接相邻节点。

得到一个分段线性函数：

$$
u_h(y)=
\begin{cases}
y,&0\leq y\leq1\\
3y-2,&1\leq y\leq2
\end{cases}
$$

这里的下标 $h$ 表示离散后的近似解。

对它求一阶导数：

$$
\frac{du_h}{dy}=
\begin{cases}
1,&0<y<1\\
3,&1<y<2
\end{cases}
$$

可以看到，在节点 $y=1$ 处，左边的斜率是 1，右边的斜率是 3。

一阶导数在这里发生了跳变。

再求二阶导数：

$$
\frac{d^2u_h}{dy^2}=0
$$

在每个单元内部均为零，而在节点处经典二阶导数不存在。

但真实函数为

$$
u=y^2
$$

其二阶导数明明是

$$
\frac{d^2u}{dy^2}=2
$$

这就产生了一个根本问题。

**如果我们采用最简单的线性有限元近似电场，就无法直接将这个分段线性函数代入含有二阶导数的强形式方程。**

怎么办？

想办法通过数学变换，将二阶导数降低为一阶导数。

这就是引入弱形式最直接的原因。

---

## 第三章 从一维问题逐步推导弱形式

直接推导二维问题容易被梯度、散度、边界积分等符号干扰。

我们先用一维方程完整推导一次。

### 3.1 从一个简单的二阶微分方程开始

假设

$$
-\frac{d^2u}{dy^2}=f(y)
$$

定义域为

$$
0\leq y\leq L
$$

并给定边界条件

$$
u(0)=0,\qquad u(L)=0
$$

其中：

- $u(y)$ 为未知函数。
- $f(y)$ 为已知函数。
- $L$ 为计算区域长度。

简写为

$$
-u''=f
$$

我们希望将其中的二阶导数 $u''$ 转换为一阶导数 $u'$。

---

### 3.2 第一步，为什么要乘一个测试函数？

定义一个函数

$$
v(y)
$$

称为测试函数（Test Function），也叫权函数。

将原方程两边同时乘以 $v(y)$：

$$
-u''(y)v(y)=f(y)v(y)
$$

这是最普通的等式变换。

既然原方程成立，那么乘以相同的函数之后仍然成立。

然后对整个计算区域积分：

$$
\boxed{
-\int_0^L u''(y)v(y)\,dy
=
\int_0^L f(y)v(y)\,dy
}
$$

你可能会疑惑，为什么突然引入一个没有物理意义的 $v$？

我们从残差的角度理解。

假设当前有一个近似解 $u_h$，定义

$$
R(y)=-u_h''(y)-f(y)
$$

这个 $R(y)$ 代表当前近似解没有满足方程的程度，称为残差。

对于精确解，希望

$$
R(y)=0
$$

但近似解可能无法做到每一点都完全满足。

于是我们考虑

$$
\int_0^L R(y)v(y)\,dy=0
$$

通过改变 $v(y)$，可以检查不同位置上的方程残差。

例如：

- 第一个测试函数主要关注左侧区域。
- 第二个测试函数主要关注中间区域。
- 第三个测试函数主要关注右侧区域。

如果只要求

$$
\int_0^L R(y)\,dy=0
$$

可能出现左边残差为正、右边残差为负，二者正好抵消。

引入多个测试函数，可以对残差施加更多独立约束。

在连续弱形式中，需要对所有允许的测试函数成立。在有限元离散之后，我们只选取有限个线性独立的测试函数。

这就是测试函数的作用。

---

### 3.3 第二步，回顾分部积分公式

大学高等数学中有一个公式：

$$
\int_a^b f(x)g'(x)\,dx
=
[f(x)g(x)]_a^b
-
\int_a^b f'(x)g(x)\,dx
$$

这个公式又是如何来的？

从乘积求导法则出发：

$$
\frac{d}{dx}[f(x)g(x)]
=
f'(x)g(x)+f(x)g'(x)
$$

对两边积分：

$$
\int_a^b
\frac{d}{dx}[f(x)g(x)]\,dx
=
\int_a^b f'(x)g(x)\,dx
+
\int_a^b f(x)g'(x)\,dx
$$

根据微积分基本定理：

$$
[f(x)g(x)]_a^b
=
\int_a^b f'(x)g(x)\,dx+
\int_a^b f(x)g'(x)\,dx
$$

移项：

$$
\boxed{
\int_a^b f(x)g'(x)\,dx
=
[f(x)g(x)]_a^b
-
\int_a^b f'(x)g(x)\,dx
}
$$

它最重要的作用是可以把一个函数上的导数转移到另一个函数上。

这正是我们需要的。

---

### 3.4 第三步，将分部积分应用到微分方程

刚才得到

$$
-\int_0^L u''v\,dy
=
\int_0^L fv\,dy
$$

注意

$$
u''=(u')'
$$

因此

$$
-\int_0^L v(u')'\,dy
=
\int_0^L fv\,dy
$$

令分部积分公式中的

$$
f(x)\longrightarrow v(y)
$$

$$
g(x)\longrightarrow u'(y)
$$

那么

$$
g'(x)\longrightarrow u''(y)
$$

代入分部积分公式：

$$
\int_0^L vu''\,dy
=
[vu']_0^L
-
\int_0^L v'u'\,dy
$$

由于原式前面还有负号：

$$
-\int_0^L vu''\,dy
=
-[vu']_0^L
+
\int_0^L v'u'\,dy
$$

代回原方程：

$$
-[vu']_0^L+
\int_0^L v'u'\,dy
=
\int_0^L vf\,dy
$$

将边界项移到右边：

$$
\boxed{
\int_0^L v'u'\,dy
=
\int_0^L vf\,dy
+
[vu']_0^L
}
$$

请仔细观察这个变化。

原来的表达式中有

$$
u''
$$

现在变成了

$$
v'u'
$$

一个二阶导数被转换成了两个函数各自的一阶导数。

这就是弱形式推导的关键。

---

### 3.5 第四步，边界项为什么可以消失？

现在我们有边界项

$$
[vu']_0^L
$$

展开就是

$$
v(L)u'(L)-v(0)u'(0)
$$

原问题给定

$$
u(0)=0,\qquad u(L)=0
$$

这称为 Dirichlet 边界条件，也叫第一类边界条件。

由于这两个位置的未知函数值已经指定，我们要求测试函数满足

$$
v(0)=0,\qquad v(L)=0
$$

为什么？

可以把测试函数理解为对当前候选解进行的一种微小扰动。

假设我们将解改变为

$$
u_\epsilon=u+\epsilon v
$$

为了保持边界条件：

$$
u_\epsilon(0)=0
$$

那么

$$
u(0)+\epsilon v(0)=0
$$

因为已经知道

$$
u(0)=0
$$

所以必须有

$$
v(0)=0
$$

同理

$$
v(L)=0
$$

因此

$$
[vu']_0^L=0
$$

最终得到：

$$
\boxed{
\int_0^L
\frac{dv}{dy}
\frac{du}{dy}
\,dy
=
\int_0^L vf\,dy
}
$$

这就是一维问题的弱形式。

---

### 3.6 强形式与弱形式对比

| 强形式 | 弱形式 |
|---|---|
| $-u''=f$ | $\displaystyle\int_0^L v'u'\,dy=\int_0^L vf\,dy$ |
| 包含二阶导数 | 只包含一阶导数 |
| 逐点满足微分方程 | 对所有允许的测试函数满足积分方程 |
| 对经典解的光滑性要求较高 | 允许较低的光滑性 |
| 直接使用分段线性函数存在困难 | 可以采用分段线性有限元 |

“弱”这个字指的是对未知函数求导能力的要求降低了。

它并不意味着物理规律变弱或者方程一定变得不精确。

---

## 第四章 正式推导二维大地电磁 TE 模式弱形式

接下来把刚才的一维推导推广到真正的大地电磁方程。

### 4.1 第一步，整理原始方程

原始 TE 控制方程为

$$
\nabla^2E_x+
i\omega\mu_0\sigma E_x=0
$$

两边同时乘以 $-1$：

$$
\boxed{
-\nabla^2E_x-
i\omega\mu_0\sigma E_x=0
}
$$

为什么要乘以 $-1$？

因为这样通过分部积分之后，梯度项前面会出现正号，更方便构造常规的有限元刚度矩阵。

两种写法在数学上完全等价。

---

### 4.2 第二步，乘以测试函数并积分

定义地下计算区域为

$$
\Omega
$$

计算区域的外边界为

$$
\partial\Omega
$$

例如：

```text
                ∂Ω 顶部
          ┌──────────────────┐
          │                  │
          │                  │
   ∂Ω     │        Ω         │    ∂Ω
   左侧   │    地下计算区域   │    右侧
          │                  │
          │                  │
          └──────────────────┘
                ∂Ω 底部
```

为了便于理解，先采用实值测试函数 $v(y,z)$。

将控制方程乘以 $v$：

$$
-v\nabla^2E_x-
i\omega\mu_0\sigma vE_x=0
$$

对整个地下区域积分：

$$
\int_\Omega
\left(
-v\nabla^2E_x-
i\omega\mu_0\sigma vE_x
\right)d\Omega=0
$$

利用积分的线性性质：

$$
\boxed{
-\int_\Omega v\nabla^2E_x\,d\Omega
-
i\omega\mu_0
\int_\Omega\sigma vE_x\,d\Omega
=0
}
$$

这里

$$
d\Omega=dy\,dz
$$

实际上就是高等数学中的二重积分。

对于矩形区域：

$$
\int_\Omega g(y,z)\,d\Omega
=
\int_0^{L_z}\int_0^{L_y}
g(y,z)\,dy\,dz
$$

此时只有第一项含有二阶导数，我们只需要处理第一项。

---

### 4.3 第三步，二维分部积分公式如何得到？

我们需要处理的是

$$
-\int_\Omega
v\nabla^2E_x\,d\Omega
$$

将拉普拉斯算子展开：

$$
=
-\int_\Omega
v\left(
\frac{\partial^2E_x}{\partial y^2}
+
\frac{\partial^2E_x}{\partial z^2}
\right)d\Omega
$$

拆分为两项：

$$
=
\underbrace{
-\int_\Omega
v\frac{\partial^2E_x}{\partial y^2}
\,d\Omega
}_{I_y}
+
\underbrace{
-\int_\Omega
v\frac{\partial^2E_x}{\partial z^2}
\,d\Omega
}_{I_z}
$$

#### 先处理 $y$ 方向

假设计算区域为矩形。

$$
I_y=
-\int_0^{L_z}
\int_0^{L_y}
v
\frac{\partial^2E_x}{\partial y^2}
\,dy\,dz
$$

先把 $z$ 看作常数，对内部的 $y$ 积分进行分部积分。

与刚才的一维公式完全相同：

$$
\begin{aligned}
I_y={}&
-\int_0^{L_z}
\left[
v\frac{\partial E_x}{\partial y}
\right]_{0}^{L_y}
dz\\
&+
\int_0^{L_z}\int_0^{L_y}
\frac{\partial v}{\partial y}
\frac{\partial E_x}{\partial y}
\,dy\,dz
\end{aligned}
$$

写得简洁一些：

$$
\boxed{
I_y=
\int_\Omega
\frac{\partial v}{\partial y}
\frac{\partial E_x}{\partial y}
\,d\Omega
-
\text{左右边界项}
}
$$

#### 再处理 $z$ 方向

同样有

$$
I_z=
-\int_0^{L_y}
\int_0^{L_z}
v\frac{\partial^2E_x}{\partial z^2}
\,dz\,dy
$$

分部积分：

$$
\begin{aligned}
I_z={}&
-\int_0^{L_y}
\left[
v\frac{\partial E_x}{\partial z}
\right]_0^{L_z}
dy\\
&+
\int_0^{L_y}
\int_0^{L_z}
\frac{\partial v}{\partial z}
\frac{\partial E_x}{\partial z}
\,dz\,dy
\end{aligned}
$$

因此

$$
\boxed{
I_z=
\int_\Omega
\frac{\partial v}{\partial z}
\frac{\partial E_x}{\partial z}
\,d\Omega
-
\text{上下边界项}
}
$$

#### 最后将两个方向合并

$$
\begin{aligned}
I_y+I_z={}&
\int_\Omega
\left(
\frac{\partial v}{\partial y}
\frac{\partial E_x}{\partial y}
+
\frac{\partial v}{\partial z}
\frac{\partial E_x}{\partial z}
\right)d\Omega\\
&-\text{全部边界项}
\end{aligned}
$$

观察括号中的表达式。

我们知道

$$
\nabla v=
\begin{bmatrix}
\displaystyle\frac{\partial v}{\partial y}\\\[4pt]
\displaystyle\frac{\partial v}{\partial z}
\end{bmatrix}
$$

$$
\nabla E_x=
\begin{bmatrix}
\displaystyle\frac{\partial E_x}{\partial y}\\\[4pt]
\displaystyle\frac{\partial E_x}{\partial z}
\end{bmatrix}
$$

根据向量点乘定义

$$
\begin{bmatrix}a\\b\end{bmatrix}
\cdot
\begin{bmatrix}c\\d\end{bmatrix}
=ac+bd
$$

所以

$$
\nabla v\cdot\nabla E_x
=
\frac{\partial v}{\partial y}
\frac{\partial E_x}{\partial y}
+
\frac{\partial v}{\partial z}
\frac{\partial E_x}{\partial z}
$$

于是刚才的面积积分可以简写为

$$
\int_\Omega
\nabla v\cdot\nabla E_x\,d\Omega
$$

---

### 4.4 边界项中的法向导数是怎么来的？

刚才分部积分产生了四条边界上的积分。

为了把它们统一起来，需要引入单位外法向量

$$
\boldsymbol n=
\begin{bmatrix}
n_y\\
n_z
\end{bmatrix}
$$

假设 $z$ 轴向下为正，则：

```text
                   n = (0,-1)
                       ↑
              ┌────────────────┐
              │                │
 n = (-1,0) ← │       Ω        │ → n = (1,0)
              │                │
              └────────────────┘
                       ↓
                   n = (0,1)
```

定义电场沿外法线方向的导数：

$$
\boxed{
\frac{\partial E_x}{\partial n}
=
\nabla E_x\cdot\boldsymbol n
}
$$

展开：

$$
\frac{\partial E_x}{\partial n}
=
n_y\frac{\partial E_x}{\partial y}
+
n_z\frac{\partial E_x}{\partial z}
$$

那么：

| 边界 | 外法向量 | 法向导数 |
|---|---|---|
| 左边界 | $(-1,0)$ | $-\partial E_x/\partial y$ |
| 右边界 | $(1,0)$ | $\partial E_x/\partial y$ |
| 上边界 | $(0,-1)$ | $-\partial E_x/\partial z$ |
| 下边界 | $(0,1)$ | $\partial E_x/\partial z$ |

因此全部边界项可以统一写成

$$
\int_{\partial\Omega}
v\frac{\partial E_x}{\partial n}
\,d\Gamma
$$

其中 $d\Gamma$ 表示边界上的微小长度。

我们终于得到了完整的二维分部积分公式：

$$
\boxed{
\begin{aligned}
-\int_\Omega v\nabla^2E_x\,d\Omega
={}&
\int_\Omega
\nabla v\cdot\nabla E_x\,d\Omega\\
&-
\int_{\partial\Omega}
v\frac{\partial E_x}{\partial n}
\,d\Gamma
\end{aligned}
}
$$

这就是经常在有限元教材中出现的第一格林公式的一种写法。

它背后的原理就是刚才分别沿 $y$、$z$ 两个方向做分部积分。

---

### 4.5 第四步，得到最终的 TE 弱形式

回到之前的积分方程：

$$
-\int_\Omega v\nabla^2E_x\,d\Omega
-
i\omega\mu_0
\int_\Omega\sigma vE_x\,d\Omega
=0
$$

将刚刚推导出来的公式代入第一项：

$$
\begin{aligned}
&\int_\Omega
\nabla v\cdot\nabla E_x\,d\Omega\\
&-
\int_{\partial\Omega}
v\frac{\partial E_x}{\partial n}\,d\Gamma\\
&-
i\omega\mu_0
\int_\Omega\sigma vE_x\,d\Omega
=0
\end{aligned}
$$

将边界项移动到右侧：

$$
\boxed{
\begin{aligned}
&\int_\Omega
\nabla v\cdot\nabla E_x\,d\Omega\\
&-
i\omega\mu_0
\int_\Omega
\sigma vE_x\,d\Omega\\
&=
\int_{\partial\Omega}
v\frac{\partial E_x}{\partial n}
\,d\Gamma
\end{aligned}
}
$$

到这里，我们就完整推导出了上一轮回答中直接给出的弱形式。

如果允许测试函数也是复数，通常采用共轭测试函数 $\overline v$，于是写成

$$
\boxed{
\begin{aligned}
&\int_\Omega
\nabla\overline v\cdot\nabla E_x\,d\Omega\\
&-
i\omega\mu_0
\int_\Omega
\sigma\overline v E_x\,d\Omega\\
&=
\int_{\partial\Omega}
\overline v
\frac{\partial E_x}{\partial n}
\,d\Gamma
\end{aligned}
}
$$

复数共轭的引入主要是为了符合复数内积的定义。例如 $v=a+ib$ 时，

$$
\overline v v=(a-ib)(a+ib)=a^2+b^2
$$

后面我们采用实数有限元形函数，所以

$$
\overline v=v
$$

暂时无需担心共轭符号。

---

## 第五章 从弱形式到有限元形函数

到目前为止，我们得到的依然是一个关于未知函数 $E_x(y,z)$ 的积分方程。

计算机还不能直接求解。

接下来要把一个未知函数的问题转换成求解有限个未知数字的问题。

### 5.1 什么是有限元网格？

将整个地下区域划分为若干个小三角形：

```text
     1────────2────────3────────4
     │╲       │╲       │╲       │
     │  ╲     │  ╲     │  ╲     │
     │    ╲   │    ╲   │    ╲   │
     │      ╲ │      ╲ │      ╲ │
     5────────6────────7────────8
     │╲       │╲       │╲       │
     │  ╲     │  ╲     │  ╲     │
     │    ╲   │    ╲   │    ╲   │
     │      ╲ │      ╲ │      ╲ │
     9────────10───────11───────12
```

这个模型拥有：

- 12 个节点。
- 12 个三角形单元。

现在我们只保存节点位置上的电场：

$$
e_1,e_2,e_3,\ldots,e_{12}
$$

组成未知向量

$$
\boldsymbol e=
\begin{bmatrix}
e_1\\
e_2\\
\vdots\\
e_{12}
\end{bmatrix}
$$

其中

$$
e_j=E_x(y_j,z_j)
$$

问题来了。

如果只知道三个顶点的电场，三角形内部任意一点的电场怎么计算？

这就需要引入形函数。

---

### 5.2 先理解一维线性形函数

假设有两个节点：

```text
     节点1                        节点2
       ●──────────────────────────●
      y=0                        y=L
      e₁                         e₂
```

假设两个节点之间电场线性变化：

$$
u_h(y)=a+by
$$

已知第一个节点：

$$
u_h(0)=e_1
$$

所以

$$
a=e_1
$$

第二个节点：

$$
u_h(L)=e_2
$$

所以

$$
e_1+bL=e_2
$$

解得

$$
b=\frac{e_2-e_1}{L}
$$

代回：

$$
u_h(y)
=
e_1+
\frac{e_2-e_1}{L}y
$$

整理：

$$
u_h(y)
=
e_1\left(1-\frac yL\right)
+
e_2\frac yL
$$

定义两个函数

$$
N_1(y)=1-\frac yL
$$

$$
N_2(y)=\frac yL
$$

于是

$$
\boxed{
u_h(y)=N_1(y)e_1+N_2(y)e_2
}
$$

这就是线性有限元插值公式。

其中 $N_1,N_2$ 就是形函数。

看看它们在两个节点上的取值。

| 位置 | $N_1$ | $N_2$ |
|---|---:|---:|
| $y=0$ | 1 | 0 |
| $y=L/2$ | 0.5 | 0.5 |
| $y=L$ | 0 | 1 |

假设

$$
e_1=10,\qquad e_2=20
$$

那么中点位置：

$$
u_h(L/2)=0.5\times10+0.5\times20=15
$$

所以形函数可以理解为每一个节点的电场值对某个空间位置的贡献权重。

---

### 5.3 二维三角形形函数如何推导？

考虑一个最简单的三角形单元。为方便手算，采用归一化坐标，两个直角边长度都等于 1。

```text
             y →
       ①────────────②
     (0,0)         (1,0)
       │          ╱
       │        ╱
       │      ╱
       │    ╱
       │  ╱
       ③
     (0,1)
       ↓ z
```

三个节点的电场分别为

$$
e_1,\quad e_2,\quad e_3
$$

假设三角形内部电场按照一个平面变化：

$$
u_h(y,z)=a+by+cz
$$

我们需要确定 $a,b,c$。

#### 代入节点 1

节点 1 坐标为 $(0,0)$。

$$
u_h(0,0)=a=e_1
$$

所以

$$
a=e_1
$$

#### 代入节点 2

节点 2 坐标为 $(1,0)$。

$$
u_h(1,0)=a+b=e_2
$$

因此

$$
b=e_2-e_1
$$

#### 代入节点 3

节点 3 坐标为 $(0,1)$。

$$
u_h(0,1)=a+c=e_3
$$

因此

$$
c=e_3-e_1
$$

将这三个结果代回去：

$$
u_h(y,z)
=
e_1+(e_2-e_1)y+(e_3-e_1)z
$$

展开：

$$
=
e_1+e_2y-e_1y+e_3z-e_1z
$$

按照节点电场值重新组合：

$$
\boxed{
u_h(y,z)
=
(1-y-z)e_1+
ye_2+
ze_3
}
$$

因此定义

$$
\boxed{
\begin{aligned}
N_1(y,z)&=1-y-z\\
N_2(y,z)&=y\\
N_3(y,z)&=z
\end{aligned}
}
$$

于是

$$
\boxed{
u_h(y,z)=
N_1e_1+N_2e_2+N_3e_3
}
$$

这就是最简单的二维三角形线性有限元形函数。

三个形函数还满足

$$
N_1+N_2+N_3=1
$$

以及

$$
N_i(y_j,z_j)=
\begin{cases}
1,&i=j\\
0,&i\neq j
\end{cases}
$$

这表示每一个形函数在自己的节点上等于 1，在其他节点上等于 0。

---

### 5.4 举一个实际插值的例子

假设三个节点电场分别为

$$
e_1=10,\quad e_2=20,\quad e_3=30
$$

现在希望计算三角形内部一点

$$
P=(0.2,0.3)
$$

的电场。

首先计算三个形函数：

$$
N_1=1-0.2-0.3=0.5
$$

$$
N_2=0.2
$$

$$
N_3=0.3
$$

所以

$$
u_h(P)=
0.5\times10+
0.2\times20+
0.3\times30
$$

得到

$$
\boxed{u_h(P)=18}
$$

只要知道三个节点的值，就可以得到整个三角形内部的近似电场。

---

### 5.5 推广到整个地下计算区域

如果整个地下网格包含 $N_h$ 个节点，就可以写成

$$
\boxed{
E_x^h(y,z)
=
\sum_{j=1}^{N_h}
e_jN_j(y,z)
}
$$

展开就是

$$
E_x^h=
e_1N_1+
e_2N_2+
e_3N_3+
\cdots+
e_{N_h}N_{N_h}
$$

这里要明确区分两个东西：

| 符号 | 含义 | 是否已知 |
|---|---|---|
| $N_j(y,z)$ | 由网格决定的形函数 | 已知 |
| $e_j$ | 第 $j$ 个节点的电场值 | 未知 |

**有限元方法的核心，就是用一组已知的空间函数，将未知连续函数转换成有限个未知系数。**

记住这句话，后面你会发现 POD 降阶方法与它在数学结构上非常相似。

---

## 第六章 将有限元形函数代入弱形式

这是上一轮回答中跳跃最大的一步。

我们现在逐项来算。

### 6.1 已经得到的弱形式

$$
\begin{aligned}
&\int_\Omega
\nabla v\cdot\nabla E_x\,d\Omega\\
&-
i\omega\mu_0
\int_\Omega
\sigma vE_x\,d\Omega\\
&=
\int_{\partial\Omega}
v\frac{\partial E_x}{\partial n}
\,d\Gamma
\end{aligned}
$$

下面使用有限元近似：

$$
E_x^h=\sum_{j=1}^{N_h}e_jN_j
$$

并选择测试函数

$$
v=N_i
$$

为什么这样选？

因为我们已经有了一组能够表示空间变化的形函数 $N_1,\ldots,N_{N_h}$，可以依次用它们检查近似解在不同位置附近是否满足弱形式。

采用同一组函数作为近似解的基函数与测试函数，这种方法称为 Galerkin 方法。

具体来说：

- 选择 $v=N_1$，得到第一个方程。
- 选择 $v=N_2$，得到第二个方程。
- 选择 $v=N_3$，得到第三个方程。

以此类推。已规定电场值的边界节点需要单独处理。

---

### 6.2 先处理弱形式中的第一项

第一项为

$$
I_1=
\int_\Omega
\nabla v\cdot\nabla E_x\,d\Omega
$$

代入

$$
v=N_i
$$

以及

$$
E_x^h=\sum_{j=1}^{N_h}e_jN_j
$$

得到

$$
I_1=
\int_\Omega
\nabla N_i\cdot
\nabla
\left(
\sum_{j=1}^{N_h}e_jN_j
\right)d\Omega
$$

先看这里的梯度：

$$
\nabla
\left(
\sum_{j=1}^{N_h}e_jN_j
\right)
$$

展开：

$$
=
\nabla(e_1N_1+e_2N_2+\cdots+e_{N_h}N_{N_h})
$$

由于 $e_j$ 代表固定节点上的未知数字，它本身不随当前积分坐标 $y,z$ 改变。

所以可以将它提到梯度外面：

$$
=
e_1\nabla N_1+
e_2\nabla N_2+
\cdots+
e_{N_h}\nabla N_{N_h}
$$

重新写成求和形式：

$$
\boxed{
\nabla E_x^h=
\sum_{j=1}^{N_h}e_j\nabla N_j
}
$$

代回积分：

$$
I_1=
\int_\Omega
\nabla N_i\cdot
\left(
\sum_{j=1}^{N_h}
e_j\nabla N_j
\right)d\Omega
$$

利用点乘和积分的线性性质：

$$
I_1=
\sum_{j=1}^{N_h}
e_j
\int_\Omega
\nabla N_i\cdot\nabla N_j
\,d\Omega
$$

观察这里的积分：

$$
\int_\Omega
\nabla N_i\cdot\nabla N_j\,d\Omega
$$

由于 $N_i,N_j$ 都已经知道，所以这是一个可以计算出来的数字。

我们把这个数字命名为

$$
\boxed{
K_{ij}
=
\int_\Omega
\nabla N_i\cdot\nabla N_j
\,d\Omega
}
$$

于是

$$
\boxed{
I_1=
\sum_{j=1}^{N_h}
K_{ij}e_j
}
$$

这就是刚度矩阵的来源。

刚度矩阵中的每一个数字，都来自两个形函数梯度的点乘积分。

---

### 6.3 再处理弱形式中的第二项

第二项为

$$
I_2=
-i\omega\mu_0
\int_\Omega
\sigma vE_x\,d\Omega
$$

代入形函数和测试函数：

$$
I_2=
-i\omega\mu_0
\int_\Omega
\sigma N_i
\left(
\sum_{j=1}^{N_h}e_jN_j
\right)d\Omega
$$

展开求和：

$$
\begin{aligned}
I_2=-i\omega\mu_0\Bigg[
&e_1\int_\Omega\sigma N_iN_1\,d\Omega\\
+&e_2\int_\Omega\sigma N_iN_2\,d\Omega\\
+&\cdots\\
+&e_{N_h}\int_\Omega\sigma N_iN_{N_h}\,d\Omega
\Bigg]
\end{aligned}
$$

整理为

$$
I_2=
-i\omega\mu_0
\sum_{j=1}^{N_h}
e_j
\int_\Omega
\sigma N_iN_j\,d\Omega
$$

同样，里面的积分可以提前计算。

定义

$$
\boxed{
(M_\sigma)_{ij}
=
\int_\Omega
\sigma N_iN_j\,d\Omega
}
$$

它称为电导率加权质量矩阵。

于是

$$
\boxed{
I_2=
-i\omega\mu_0
\sum_{j=1}^{N_h}
(M_\sigma)_{ij}e_j
}
$$

你现在应该可以看到地下电导率是如何进入有限元矩阵的。

当地下电阻率模型发生变化时：

$$
\rho(y,z)\rightarrow\sigma(y,z)=\frac1{\rho(y,z)}
$$

进而引起

$$
\boldsymbol M_\sigma
$$

发生变化，最终改变整个方程组的解。

---

### 6.4 最后处理右侧边界项

右侧为

$$
\int_{\partial\Omega}
v\frac{\partial E_x}{\partial n}\,d\Gamma
$$

如果某一部分边界给定法向导数

$$
\frac{\partial E_x}{\partial n}=g
$$

称为 Neumann 边界条件。

那么

$$
\boxed{
b_i=
\int_{\Gamma_N}
N_ig\,d\Gamma
}
$$

这里的 $\Gamma_N$ 代表规定法向导数的边界。

在规定电场值的 Dirichlet 边界上，测试函数为零，因此相应边界积分消失。

不过，非零 Dirichlet 边界值仍然会通过消去已知节点进入方程右端。

这个地方很重要，后面会专门举例。

---

### 6.5 合并三个部分

第一项：

$$
I_1=\sum_jK_{ij}e_j
$$

第二项：

$$
I_2=-i\omega\mu_0
\sum_j(M_\sigma)_{ij}e_j
$$

右端项：

$$
b_i
$$

所以

$$
\sum_jK_{ij}e_j
-
i\omega\mu_0
\sum_j(M_\sigma)_{ij}e_j
=b_i
$$

合并求和：

$$
\boxed{
\sum_{j=1}^{N_h}
\left[
K_{ij}
-i\omega\mu_0(M_\sigma)_{ij}
\right]e_j
=b_i
}
$$

令

$$
A_{ij}=
K_{ij}
-i\omega\mu_0(M_\sigma)_{ij}
$$

则

$$
\sum_{j=1}^{N_h}A_{ij}e_j=b_i
$$

当 $i=1$：

$$
A_{11}e_1+A_{12}e_2+\cdots+A_{1N_h}e_{N_h}=b_1
$$

当 $i=2$：

$$
A_{21}e_1+A_{22}e_2+\cdots+A_{2N_h}e_{N_h}=b_2
$$

依次写下去，就得到线性方程组。

$$
\begin{bmatrix}
A_{11}&A_{12}&\cdots&A_{1N_h}\\
A_{21}&A_{22}&\cdots&A_{2N_h}\\
\vdots&\vdots&\ddots&\vdots\\
A_{N_h1}&A_{N_h2}&\cdots&A_{N_hN_h}
\end{bmatrix}
\begin{bmatrix}
e_1\\
e_2\\
\vdots\\
e_{N_h}
\end{bmatrix}
=
\begin{bmatrix}
b_1\\
b_2\\
\vdots\\
b_{N_h}
\end{bmatrix}
$$

其中规定电场值的节点对应的方程需要用边界约束替换，或者直接消去。

最后简写为

$$
\boxed{
\boldsymbol A\boldsymbol e=\boldsymbol b
}
$$

也就是上一轮给出的公式：

$$
\boxed{
\left(
\boldsymbol K-
i\omega\mu_0\boldsymbol M_\sigma
\right)
\boldsymbol e
=
\boldsymbol b
}
$$

现在应该能够看明白，这个矩阵方程是如何从 Maxwell 方程一步一步推导出来的了。

---

## 第七章 亲手计算一个三角形单元的刚度矩阵

前面虽然推导出了矩阵元素公式，但如果没有亲手计算一次，很难真正理解。

下面我们直接手算。

### 7.1 三角形单元及其形函数

继续采用前面的单位直角三角形。

```text
       ①────────────②
     (0,0)         (1,0)
       │          ╱
       │        ╱
       │      ╱
       │    ╱
       │  ╱
       ③
     (0,1)
```

三角形面积为

$$
S_T=\frac12\times1\times1=\frac12
$$

三个形函数为

$$
N_1=1-y-z
$$

$$
N_2=y
$$

$$
N_3=z
$$

---

### 7.2 计算三个形函数的梯度

第一个形函数：

$$
N_1=1-y-z
$$

分别求偏导：

$$
\frac{\partial N_1}{\partial y}=-1
$$

$$
\frac{\partial N_1}{\partial z}=-1
$$

因此

$$
\boxed{
\nabla N_1=
\begin{bmatrix}
-1\\
-1
\end{bmatrix}
}
$$

第二个形函数：

$$
N_2=y
$$

得到

$$
\boxed{
\nabla N_2=
\begin{bmatrix}
1\\
0
\end{bmatrix}
}
$$

第三个形函数：

$$
N_3=z
$$

得到

$$
\boxed{
\nabla N_3=
\begin{bmatrix}
0\\
1
\end{bmatrix}
}
$$

由于我们采用的是线性形函数，因此它们的梯度在整个单元内部都是常数。

这使得刚度矩阵非常容易计算。

---

### 7.3 计算第一个矩阵元素 $K_{11}$

根据刚刚推导的公式

$$
K_{ij}=
\int_T
\nabla N_i\cdot\nabla N_j\,d\Omega
$$

令 $i=1,j=1$。

$$
K_{11}=
\int_T
\nabla N_1\cdot\nabla N_1\,d\Omega
$$

代入梯度：

$$
=
\int_T
\begin{bmatrix}
-1\\-1
\end{bmatrix}
\cdot
\begin{bmatrix}
-1\\-1
\end{bmatrix}
d\Omega
$$

向量点乘：

$$
(-1)(-1)+(-1)(-1)=2
$$

所以

$$
K_{11}=\int_T2\,d\Omega
$$

常数的面积积分就是常数乘面积：

$$
K_{11}=2\times\frac12
$$

因此

$$
\boxed{K_{11}=1}
$$

---

### 7.4 计算 $K_{12}$

$$
K_{12}=
\int_T
\nabla N_1\cdot\nabla N_2\,d\Omega
$$

代入：

$$
=
\int_T
\begin{bmatrix}
-1\\-1
\end{bmatrix}
\cdot
\begin{bmatrix}
1\\0
\end{bmatrix}
d\Omega
$$

点乘：

$$
(-1)\times1+(-1)\times0=-1
$$

所以

$$
K_{12}=-1\times\frac12
$$

得到

$$
\boxed{K_{12}=-\frac12}
$$

同理

$$
K_{13}=-\frac12
$$

---

### 7.5 计算剩余元素

例如

$$
K_{22}
=
\int_T
(1\times1+0\times0)\,d\Omega
=
\frac12
$$

$$
K_{23}
=
\int_T
(1\times0+0\times1)\,d\Omega
=0
$$

$$
K_{33}
=
\int_T
(0\times0+1\times1)\,d\Omega
=
\frac12
$$

又因为

$$
\nabla N_i\cdot\nabla N_j
=
\nabla N_j\cdot\nabla N_i
$$

所以

$$
K_{ij}=K_{ji}
$$

最终得到整个三角形单元的刚度矩阵：

$$
\boxed{
\boldsymbol K^{(T)}
=
\begin{bmatrix}
1&-\frac12&-\frac12\\\[4pt]
-\frac12&\frac12&0\\\[4pt]
-\frac12&0&\frac12
\end{bmatrix}
}
$$

或者提取公因子：

$$
\boxed{
\boldsymbol K^{(T)}
=
\frac12
\begin{bmatrix}
2&-1&-1\\
-1&1&0\\
-1&0&1
\end{bmatrix}
}
$$

这就是一个真正可以放进有限元正演程序中的单元刚度矩阵。

---

### 7.6 刚度矩阵具有什么物理意义？

假设三个节点电场完全相同：

$$
\boldsymbol e=
\begin{bmatrix}
1\\1\\1
\end{bmatrix}
$$

那么

$$
\boldsymbol K^{(T)}\boldsymbol e
=
\frac12
\begin{bmatrix}
2&-1&-1\\
-1&1&0\\
-1&0&1
\end{bmatrix}
\begin{bmatrix}
1\\1\\1
\end{bmatrix}
$$

得到

$$
=
\frac12
\begin{bmatrix}
2-1-1\\
-1+1\\
-1+1
\end{bmatrix}
=
\begin{bmatrix}
0\\0\\0
\end{bmatrix}
$$

为什么恰好等于零？

因为三个节点电场完全相同，整个三角形内部的电场就是常数。

于是

$$
\nabla E_x=0
$$

刚度矩阵描述的正是电场在空间上的变化及节点之间的耦合。

这是一个很好的数学与物理对应关系。

---

## 第八章 亲手推导质量矩阵

### 8.1 从质量矩阵定义出发

前面得到

$$
(M_\sigma)_{ij}
=
\int_T\sigma N_iN_j\,d\Omega
$$

假设这个三角形单元内部的电导率为常数

$$
\sigma=\sigma_T
$$

那么

$$
(M_\sigma)_{ij}
=
\sigma_T
\int_T N_iN_j\,d\Omega
$$

先计算普通质量矩阵

$$
M_{ij}=\int_T N_iN_j\,d\Omega
$$

最后乘以电导率即可。

三角形的积分区域满足

$$
0\leq y\leq1
$$

$$
0\leq z\leq1-y
$$

所以

$$
\int_Tg(y,z)\,d\Omega
=
\int_0^1\int_0^{1-y}
g(y,z)\,dz\,dy
$$

---

### 8.2 计算 $M_{11}$

由于

$$
N_1=1-y-z
$$

所以

$$
M_{11}
=
\int_0^1\int_0^{1-y}
(1-y-z)^2\,dz\,dy
$$

先对 $z$ 积分：

$$
\int(1-y-z)^2\,dz
=
-\frac{(1-y-z)^3}{3}
$$

代入上下限：

$$
\begin{aligned}
\int_0^{1-y}(1-y-z)^2\,dz
&=
\left[
-\frac{(1-y-z)^3}{3}
\right]_0^{1-y}\\
&=
0+\frac{(1-y)^3}{3}
\end{aligned}
$$

因此

$$
M_{11}
=
\frac13\int_0^1(1-y)^3\,dy
$$

继续积分：

$$
=
\frac13
\left[
-\frac{(1-y)^4}{4}
\right]_0^1
$$

得到

$$
\boxed{
M_{11}=\frac1{12}
}
$$

---

### 8.3 计算 $M_{12}$

$$
M_{12}=
\int_TN_1N_2\,d\Omega
$$

由于

$$
N_1=1-y-z,\qquad N_2=y
$$

所以

$$
M_{12}
=
\int_0^1\int_0^{1-y}
y(1-y-z)\,dz\,dy
$$

首先对 $z$ 积分：

$$
=
\int_0^1
y\left[
(1-y)z-\frac{z^2}{2}
\right]_0^{1-y}
dy
$$

代入上下限：

$$
=
\int_0^1
y\left[
(1-y)^2-\frac{(1-y)^2}{2}
\right]dy
$$

化简：

$$
=
\frac12\int_0^1y(1-y)^2dy
$$

展开平方：

$$
=
\frac12\int_0^1
(y-2y^2+y^3)dy
$$

积分：

$$
=
\frac12
\left[
\frac{y^2}{2}
-\frac{2y^3}{3}
+\frac{y^4}{4}
\right]_0^1
$$

最终：

$$
=
\frac12
\left(
\frac12-\frac23+\frac14
\right)
$$

$$
\boxed{
M_{12}=\frac1{24}
}
$$

---

### 8.4 得到完整质量矩阵

类似地可以计算：

$$
M_{22}=M_{33}=\frac1{12}
$$

$$
M_{13}=M_{23}=\frac1{24}
$$

于是

$$
\boxed{
\boldsymbol M^{(T)}
=
\frac1{24}
\begin{bmatrix}
2&1&1\\
1&2&1\\
1&1&2
\end{bmatrix}
}
$$

乘上电导率：

$$
\boxed{
\boldsymbol M_\sigma^{(T)}
=
\frac{\sigma_T}{24}
\begin{bmatrix}
2&1&1\\
1&2&1\\
1&1&2
\end{bmatrix}
}
$$

对任意面积为 $S_T$ 的线性三角形单元，普通质量矩阵的一般形式为

$$
\boxed{
\boldsymbol M^{(T)}
=
\frac{S_T}{12}
\begin{bmatrix}
2&1&1\\
1&2&1\\
1&1&2
\end{bmatrix}
}
$$

刚才的三角形面积为 $1/2$，所以前面的系数恰好是 $1/24$。

---

## 第九章 得到真正的大地电磁有限元方程

现在我们已经分别算出了刚度矩阵和质量矩阵。

把它们代入

$$
\boldsymbol A^{(T)}
=
\boldsymbol K^{(T)}
-i\omega\mu_0\boldsymbol M_\sigma^{(T)}
$$

得到

$$
\boxed{
\begin{aligned}
\boldsymbol A^{(T)}
={}&
\frac12
\begin{bmatrix}
2&-1&-1\\
-1&1&0\\
-1&0&1
\end{bmatrix}\\
&-
\frac{i\omega\mu_0\sigma_T}{24}
\begin{bmatrix}
2&1&1\\
1&2&1\\
1&1&2
\end{bmatrix}
\end{aligned}
}
$$

这是一个 $3\times3$ 的复数矩阵。

下面进行一次完整的数值求解。

### 9.1 设置一个简单的教学模型

为了避免非常小的物理常数影响手算，我们采用无量纲坐标。

设实际单元边长为 $L$，定义无量纲组合

$$
\beta=\omega\mu_0\sigma_TL^2
$$

为了方便计算，假设

$$
\beta=3
$$

于是

$$
\boldsymbol A^{(T)}
=
\frac12
\begin{bmatrix}
2&-1&-1\\
-1&1&0\\
-1&0&1
\end{bmatrix}
-
\frac{i}{8}
\begin{bmatrix}
2&1&1\\
1&2&1\\
1&1&2
\end{bmatrix}
$$

展开为

$$
\boldsymbol A^{(T)}
=
\begin{bmatrix}
1-\frac i4&
-\frac12-\frac i8&
-\frac12-\frac i8\\\[4pt]
-\frac12-\frac i8&
\frac12-\frac i4&
-\frac i8\\\[4pt]
-\frac12-\frac i8&
-\frac i8&
\frac12-\frac i4
\end{bmatrix}
$$

---

### 9.2 给定边界条件

假设顶部两个节点的归一化电场已知：

$$
e_1=1
$$

$$
e_2=1
$$

剩余两条边采用齐次自然边界条件，即规定法向导数为零。

现在只需要求解第三个节点：

$$
e_3=?
$$

```text
         e₁=1             e₂=1
           ①──────────────②
           │            ╱
           │          ╱
           │        ╱
           │      ╱
           │    ╱
           │  ╱
           ③
          e₃=?
```

由于第一个和第二个节点的电场已经知道，我们只需要保留第三行对应的未知量方程。

第三行方程为

$$
\left(-\frac12-\frac i8\right)e_1
-\frac i8e_2
+
\left(\frac12-\frac i4\right)e_3
=0
$$

代入

$$
e_1=e_2=1
$$

得到

$$
-\frac12-\frac i8-\frac i8+
\left(\frac12-\frac i4\right)e_3
=0
$$

整理：

$$
\left(\frac12-\frac i4\right)e_3
=
\frac12+\frac i4
$$

两边同时乘以 4：

$$
(2-i)e_3=2+i
$$

于是

$$
e_3=\frac{2+i}{2-i}
$$

分子分母同时乘以分母的共轭复数：

$$
e_3=
\frac{(2+i)(2+i)}
{(2-i)(2+i)}
$$

展开：

$$
=
\frac{4+4i+i^2}{4-i^2}
$$

由于

$$
i^2=-1
$$

所以

$$
e_3=\frac{3+4i}{5}
$$

最终

$$
\boxed{
e_3=0.6+0.8i
}
$$

至此，我们已经通过有限元方法求出了一个地下节点的复数电场。

你可以在下面拖动第三个节点的实部和虚部，观察三角形内部电场变化。初始状态下三个节点的电场都为 1，虽然空间梯度为零，但并不满足完整的电磁场方程。点击“代入有限元解”后，观察方程残差如何变为零。


这里的三角形和边界条件是为讲解有限元而设计的简化算例，并非论文实际地热模型的正演结果。

---

### 9.3 为什么原始微分方程右边为零，矩阵方程右边却出现了 $\boldsymbol b$？

这个问题非常重要。

原始方程为

$$
\nabla^2E_x+
i\omega\mu_0\sigma E_x=0
$$

右边为零。

刚才计算得到

$$
\left(\frac12-\frac i4\right)e_3
=
\frac12+\frac i4
$$

右端却不为零。

这是因为我们把已经知道的边界节点电场移动到了右侧。

一般地，将未知节点和已知边界节点分开：

$$
\begin{bmatrix}
\boldsymbol A_{ff}&\boldsymbol A_{fb}\\
\boldsymbol A_{bf}&\boldsymbol A_{bb}
\end{bmatrix}
\begin{bmatrix}
\boldsymbol e_f\\
\boldsymbol e_b
\end{bmatrix}
=
\begin{bmatrix}
\boldsymbol b_f\\
\boldsymbol b_b
\end{bmatrix}
$$

其中：

- $f$ 表示自由节点。
- $b$ 表示已知边界节点。

只取自由节点对应的方程：

$$
\boldsymbol A_{ff}\boldsymbol e_f+
\boldsymbol A_{fb}\boldsymbol e_b
=
\boldsymbol b_f
$$

将已知量移动到右边：

$$
\boxed{
\boldsymbol A_{ff}\boldsymbol e_f
=
\boldsymbol b_f-
\boldsymbol A_{fb}\boldsymbol e_b
}
$$

因此，即使最初

$$
\boldsymbol b_f=0
$$

也可能得到

$$
\boldsymbol A_{ff}\boldsymbol e_f
=
-\boldsymbol A_{fb}\boldsymbol e_b
$$

右侧已经不再为零。

在大地电磁正演中，外部电磁激励可以通过边界条件引入计算区域，这就是方程右端项的一个重要来源。

---

## 第十章 从单元矩阵到整个地下模型矩阵

真实的大地电磁模型包含成千上万个网格单元。

每个单元都有自己的刚度矩阵和质量矩阵。

如何将它们组合在一起？

### 10.1 考虑两个三角形单元

```text
       ①────────────②
       │╲           │
       │  ╲   T₁    │
       │    ╲       │
       │      ╲     │
       │  T₂    ╲   │
       │          ╲ │
       ③────────────④
```

两个单元的节点编号分别是

$$
T_1=[1,2,4]
$$

$$
T_2=[1,3,4]
$$

对于第一个三角形，有局部矩阵

$$
\boldsymbol A^{(1)}=
\begin{bmatrix}
a_{11}&a_{12}&a_{13}\\
a_{21}&a_{22}&a_{23}\\
a_{31}&a_{32}&a_{33}
\end{bmatrix}
$$

对于第二个三角形，有局部矩阵

$$
\boldsymbol A^{(2)}=
\begin{bmatrix}
b_{11}&b_{12}&b_{13}\\
b_{21}&b_{22}&b_{23}\\
b_{31}&b_{32}&b_{33}
\end{bmatrix}
$$

第一个单元对应全局节点 $1,2,4$，所以将它放入全局矩阵：

$$
\begin{bmatrix}
a_{11}&a_{12}&0&a_{13}\\
a_{21}&a_{22}&0&a_{23}\\
0&0&0&0\\
a_{31}&a_{32}&0&a_{33}
\end{bmatrix}
$$

第二个单元对应全局节点 $1,3,4$，所以放入：

$$
\begin{bmatrix}
b_{11}&0&b_{12}&b_{13}\\
0&0&0&0\\
b_{21}&0&b_{22}&b_{23}\\
b_{31}&0&b_{32}&b_{33}
\end{bmatrix}
$$

将两个矩阵相加：

$$
\boxed{
\boldsymbol A=
\begin{bmatrix}
a_{11}+b_{11}&a_{12}&b_{12}&a_{13}+b_{13}\\
a_{21}&a_{22}&0&a_{23}\\
b_{21}&0&b_{22}&b_{23}\\
a_{31}+b_{31}&a_{32}&b_{32}&a_{33}+b_{33}
\end{bmatrix}
}
$$

这个过程就称为有限元矩阵组装（Assembly）。

为什么共享节点对应的矩阵元素要相加？

因为整个计算区域上的积分，本来就等于各个单元上的积分之和：

$$
\int_\Omega g\,d\Omega
=
\sum_{k=1}^{N_T}
\int_{T_k}g\,d\Omega
$$

所以在共享节点处，不同单元的贡献自然需要累加。

还可以看到，全局矩阵中第 2 个节点和第 3 个节点之间的矩阵元素为零。

原因是它们没有共享同一个三角形，相关形函数在单元内部没有共同的非零区域。

这也是有限元矩阵具有稀疏性的原因。

---

## 第十一章 求解电场之后，如何得到 MT 阻抗？

经过上面的过程，我们得到了

$$
\boldsymbol A(\sigma,\omega)
\boldsymbol e=
\boldsymbol b
$$

求解这个复数线性方程组后：

$$
\boldsymbol e=
\begin{bmatrix}
e_1\\
e_2\\
\vdots\\
e_{N_h}
\end{bmatrix}
$$

现在已经知道了全部节点的电场值。

但是大地电磁实际观测的通常是阻抗、视电阻率和相位。

所以还需要进行一次转换。

### 11.1 先计算测点位置的电场

设某一个测点位于

$$
P=(y_p,z_p)
$$

那么

$$
\boxed{
E_x(P)=
\sum_j e_jN_j(P)
}
$$

如果这个测点恰好位于节点 $j$，就有

$$
E_x(P)=e_j
$$

---

### 11.2 再计算磁场

由 Maxwell 方程：

$$
\frac{\partial E_x}{\partial z}
=
i\omega\mu_0H_y
$$

因此

$$
H_y=
\frac1{i\omega\mu_0}
\frac{\partial E_x}{\partial z}
$$

根据有限元表达式：

$$
E_x^h=
\sum_j e_jN_j
$$

对 $z$ 求导：

$$
\frac{\partial E_x^h}{\partial z}
=
\sum_je_j\frac{\partial N_j}{\partial z}
$$

于是

$$
\boxed{
H_y(P)=
\frac1{i\omega\mu_0}
\sum_je_j
\frac{\partial N_j(P)}{\partial z}
}
$$

这里使用的是直接由有限元形函数求导的表达式。实际正演程序还可能使用更精细的场恢复处理，因为线性单元的梯度在单元之间可能不连续。

---

### 11.3 最后计算阻抗

TE 模式阻抗定义为

$$
Z_{\mathrm{TE}}=\frac{E_x}{H_y}
$$

代入上面两个表达式：

$$
\boxed{
Z_{\mathrm{TE}}(P)
=
i\omega\mu_0
\frac{
\displaystyle\sum_je_jN_j(P)
}{
\displaystyle\sum_je_j
\frac{\partial N_j(P)}{\partial z}
}
}
$$

至此，我们已经建立了从地下电导率到地表阻抗的完整数学关系：

$$
\boxed{
\sigma
\longrightarrow
\boldsymbol M_\sigma
\longrightarrow
\boldsymbol A
\longrightarrow
\boldsymbol e
\longrightarrow
(E_x,H_y)
\longrightarrow
Z_{\mathrm{TE}}
}
$$

之后再计算

$$
\rho_a=
\frac{|Z|^2}{\omega\mu_0}
$$

$$
\phi=\operatorname{atan2}
(\operatorname{Im}Z,\operatorname{Re}Z)
$$

就完成了一次大地电磁 TE 模式正演。

---

## 第十二章 到这里，终于可以理解 NI-RB 为什么要降阶了

现在回到论文。

假设我们有一个地下模型，包含 100000 个有限元自由度。

一次正演需要构造并求解

$$
\underbrace{
\boldsymbol A
}_{100000\times100000}
\underbrace{
\boldsymbol e
}_{100000\times1}
=
\underbrace{
\boldsymbol b
}_{100000\times1}
$$

虽然矩阵具有稀疏性，但求解仍然需要一定时间。

如果只计算一次，这没有太大问题。

然而，假设我们需要改变地下电导率进行灵敏度分析。

第一次模型：

$$
\boldsymbol\sigma^{(1)}
$$

对应

$$
\boldsymbol A^{(1)}
\boldsymbol e^{(1)}
=
\boldsymbol b^{(1)}
$$

第二次模型：

$$
\boldsymbol\sigma^{(2)}
$$

对应

$$
\boldsymbol A^{(2)}
\boldsymbol e^{(2)}
=
\boldsymbol b^{(2)}
$$

第三次模型：

$$
\boldsymbol\sigma^{(3)}
$$

对应

$$
\boldsymbol A^{(3)}
\boldsymbol e^{(3)}
=
\boldsymbol b^{(3)}
$$

每次地下电导率发生改变，质量矩阵也会发生改变。

$$
\boldsymbol M_{\sigma^{(1)}}
\neq
\boldsymbol M_{\sigma^{(2)}}
$$

因此通常需要重新求解方程组。

如果灵敏度分析需要一百万次正演，就需要面对一百万次高维方程组的求解成本。

论文提出的 NI-RB 试图解决的正是这个问题。

---

## 第十三章 有限元基函数与 POD 基函数之间的关系

理解了前面的有限元方法之后，我们可以用非常自然的方式理解 NI-RB。

### 13.1 有限元是如何表示电场的？

前面我们推导出了

$$
\boxed{
E_x(y,z)
\approx
\sum_{j=1}^{N_h}
e_jN_j(y,z)
}
$$

其中：

- $N_j(y,z)$ 是已知的有限元形函数。
- $e_j$ 是未知节点电场系数。
- 系数通过求解 Maxwell 离散方程获得。

假设有十万个自由度：

$$
E_x(y,z)
\approx
e_1N_1+
e_2N_2+
\cdots+
e_{100000}N_{100000}
$$

---

### 13.2 NI-RB 是如何表示地表响应的？

论文式（2）：

$$
\boxed{
u_L(x;\boldsymbol\eta)
=
\sum_{l=1}^{L}
u_{\mathrm{rb}}^{(l)}(\boldsymbol\eta)
\psi_l(x)
}
$$

我们把它换成更熟悉的大地电磁表达方式。

假设研究的是某个频率下的地表视电阻率：

$$
\boxed{
\rho_a(y;\boldsymbol\eta)
\approx
\sum_{l=1}^{r}
a_l(\boldsymbol\eta)\psi_l(y)
}
$$

为方便比较，此处暂时省略数据缩放。

如果只保留 4 个基函数：

$$
\begin{aligned}
\rho_a(y;\boldsymbol\eta)
\approx{}&
a_1(\boldsymbol\eta)\psi_1(y)\\
&+a_2(\boldsymbol\eta)\psi_2(y)\\
&+a_3(\boldsymbol\eta)\psi_3(y)\\
&+a_4(\boldsymbol\eta)\psi_4(y)
\end{aligned}
$$

你会发现它与有限元插值公式具有非常相似的数学结构。

| 对比项目 | 有限元 FEM | 非侵入式约化基 NI-RB |
|---|---|---|
| 表示公式 | $\sum e_jN_j$ | $\sum a_l\psi_l$ |
| 表示对象 | 地下电磁场 | 本文中的地表 MT 响应 |
| 基函数来源 | 网格及插值多项式 | 大量物理正演响应 |
| 基函数特征 | 通常局部非零 | 通常覆盖整条测线 |
| 未知系数 | 节点电场值 $e_j$ | 约化系数 $a_l$ |
| 系数求解方式 | 求解有限元方程 | GP 或神经网络预测 |
| 基函数数量 | 可能数万至数百万 | 论文算例中约 4～6 个 |

两者共同的数学思想是：

$$
\boxed{
\text{复杂函数}
\approx
\text{已知基函数}
\times
\text{待确定系数}
}
$$

这也是为什么我建议先掌握有限元形函数，再去学习约化基方法。

---

## 第十四章 用一个极其简单的例子理解 POD 降阶

先不引入 SVD、特征值和协方差矩阵。

我们直接观察有限元正演结果。

假设一条测线上只有四个测点，进行了三次不同地下模型的正演。

得到以下示意响应数据：

| 测点 | 模型1 | 模型2 | 模型3 |
|---|---:|---:|---:|
| 1 | 10 | 20 | 30 |
| 2 | 20 | 40 | 60 |
| 3 | 30 | 60 | 90 |
| 4 | 40 | 80 | 120 |

构建快照矩阵：

$$
\boldsymbol S=
\begin{bmatrix}
10&20&30\\
20&40&60\\
30&60&90\\
40&80&120
\end{bmatrix}
$$

每一列代表一次完整的正演结果。

现在观察这三列：

$$
\boldsymbol s_1=
\begin{bmatrix}
10\\20\\30\\40
\end{bmatrix}
$$

$$
\boldsymbol s_2=
\begin{bmatrix}
20\\40\\60\\80
\end{bmatrix}
$$

$$
\boldsymbol s_3=
\begin{bmatrix}
30\\60\\90\\120
\end{bmatrix}
$$

容易发现

$$
\boldsymbol s_2=2\boldsymbol s_1
$$

$$
\boldsymbol s_3=3\boldsymbol s_1
$$

说明三次正演结果虽然数值不同，但它们具有完全相同的空间变化形态。

因此我们可以定义一个基函数：

$$
\boldsymbol\psi_1=
\begin{bmatrix}
1\\2\\3\\4
\end{bmatrix}
$$

于是

$$
\boldsymbol s_1=10\boldsymbol\psi_1
$$

$$
\boldsymbol s_2=20\boldsymbol\psi_1
$$

$$
\boldsymbol s_3=30\boldsymbol\psi_1
$$

因此整个快照矩阵可以表示为

$$
\boxed{
\begin{bmatrix}
10&20&30\\
20&40&60\\
30&60&90\\
40&80&120
\end{bmatrix}
=
\begin{bmatrix}
1\\2\\3\\4
\end{bmatrix}
\begin{bmatrix}
10&20&30
\end{bmatrix}
}
$$

也就是

$$
\boxed{
\boldsymbol S=
\boldsymbol\Psi\boldsymbol A
}
$$

这就是最简单的降阶。

原来每一次正演需要预测四个测点的响应值。

现在只需要预测一个系数：

$$
a(\boldsymbol\eta)
$$

如果机器学习根据新的地下电导率预测出

$$
a(\boldsymbol\eta_*)=25
$$

那么直接得到

$$
\widehat{\boldsymbol s}_*
=
25
\begin{bmatrix}
1\\2\\3\\4
\end{bmatrix}
$$

即

$$
\boxed{
\widehat{\boldsymbol s}_*
=
\begin{bmatrix}
25\\50\\75\\100
\end{bmatrix}
}
$$

甚至不需要再构造有限元刚度矩阵和质量矩阵。

严格的 POD 还会将基函数归一化。例如上述基函数长度为

$$
\|\boldsymbol\psi_1\|
=
\sqrt{1^2+2^2+3^2+4^2}
=
\sqrt{30}
$$

归一化后

$$
\widetilde{\boldsymbol\psi}_1=
\frac1{\sqrt{30}}
\begin{bmatrix}
1\\2\\3\\4
\end{bmatrix}
$$

相应地，系数变成

$$
\widetilde{\boldsymbol A}
=
\sqrt{30}
\begin{bmatrix}
10&20&30
\end{bmatrix}
$$

最终重构的响应保持不变。

这就是 POD 降阶最直观的数学原理。

真实的大地电磁响应当然不会这么简单，不同正演结果之间通常不会恰好成倍数关系。因此需要利用 SVD 自动寻找最合适的几个基函数。

---

## 第十五章 把今天推导的所有公式串联起来

现在我们回过头来总结整个推导过程。

**第一步，从 Maxwell 方程获得控制方程。**

$$
\boxed{
\nabla^2E_x+i\omega\mu_0\sigma E_x=0
}
$$

**第二步，乘测试函数、积分、分部积分，得到弱形式。**

$$
\boxed{
\begin{aligned}
\int_\Omega\nabla v\cdot\nabla E_x\,d\Omega
-
i\omega\mu_0\int_\Omega\sigma vE_x\,d\Omega
=
\int_{\partial\Omega}v
\frac{\partial E_x}{\partial n}\,d\Gamma
\end{aligned}
}
$$

**第三步，利用形函数表示未知连续电场。**

$$
\boxed{
E_x^h=\sum_je_jN_j
}
$$

**第四步，选择测试函数并代入弱形式。**

$$
\boxed{
K_{ij}=\int_\Omega
\nabla N_i\cdot\nabla N_j\,d\Omega
}
$$

$$
\boxed{
(M_\sigma)_{ij}=
\int_\Omega\sigma N_iN_j\,d\Omega
}
$$

**第五步，组装矩阵、处理边界条件并求解节点电场。**

$$
\boxed{
(\boldsymbol K-i\omega\mu_0\boldsymbol M_\sigma)
\boldsymbol e=\boldsymbol b
}
$$

**第六步，从节点电场计算地表阻抗。**

$$
\boxed{
Z_{\mathrm{TE}}=
i\omega\mu_0
\frac{E_x}{\partial E_x/\partial z}
}
$$

**第七步，改变地下电性参数，重复正演，构造快照。**

$$
\boxed{
\boldsymbol S=
[\boldsymbol d^{(1)},
\boldsymbol d^{(2)},\ldots,
\boldsymbol d^{(N)}]
}
$$

**第八步，从大量正演响应中提取公共空间基函数。**

$$
\boxed{
\boldsymbol S\approx
\boldsymbol\Psi_r\boldsymbol A_r
}
$$

**第九步，机器学习预测低维系数，实现快速正演。**

$$
\boxed{
\widehat{\boldsymbol d}(\boldsymbol\eta)
=
\boldsymbol\Psi_r
\mathcal G_\theta(\boldsymbol\eta)
}
$$

---

最后，我希望你现阶段先真正理解下面两个公式之间的联系。

有限元方法：

$$
\boxed{
E_x(y,z)
\approx
\sum_{j=1}^{N_h}
\underbrace{e_j}_{\text{方程求解}}
\underbrace{N_j(y,z)}_{\text{网格决定}}
}
$$

非侵入式约化基方法：

$$
\boxed{
d(y;\boldsymbol\eta)
\approx
\sum_{l=1}^{r}
\underbrace{a_l(\boldsymbol\eta)}_{\text{机器学习预测}}
\underbrace{\psi_l(y)}_{\text{物理快照提取}}
}
$$

**有限元使用大量简单的局部形函数描述复杂电磁场，NI-RB 使用少量从正演结果中提取的空间基函数描述复杂观测响应。**

至于下一阶段最关键的数学问题，就是如何面对一个没有明显倍数关系的真实快照矩阵，自动寻找这几个最优基函数。它涉及向量投影、正交归一、最小二乘法、拉格朗日乘子、特征值分解和 SVD。

这些内容应当按照刚才手算有限元矩阵的方式，从一个具体的数值矩阵逐步推导，才能真正理解论文式（1）和式（2）的数学来源。


> **我的提问**：你讲的非常好，继续论文下一阶段讲解


上一阶段，我们已经从 Maxwell 方程出发，经过弱形式、有限元形函数、刚度矩阵、质量矩阵的推导，最终得到了大地电磁正演方程：

$$
\boxed{
\left(
\boldsymbol K-i\omega\mu_0\boldsymbol M_\sigma
\right)
\boldsymbol e
=
\boldsymbol b
}
$$

并且通过求解地下电磁场，获得了地表阻抗、视电阻率和相位。

那么接下来，我们正式进入这篇论文最核心的数学理论之一：

## 第二阶段：POD 本征正交分解与约化基方法的完整数学推导

这一阶段涉及的数学知识包括：

- 向量与向量内积。
- 向量的正交投影。
- 最小二乘法。
- 矩阵的秩。
- 特征值与特征向量。
- 拉格朗日乘子法。
- 奇异值分解（SVD）。
- 本征正交分解（POD）。
- 约化基系数计算。
- 降阶误差与截断准则。

我们仍然采用上一阶段的讲解方式，**每一个重要公式都从最基础的数学关系开始推导，并且使用同一个具体的大地电磁数值算例贯穿整个过程。**

本阶段的目标是彻底理解原论文第 2.1.2 节以及式（1）、式（2）。

---

## 第一章 从大地电磁有限元正演结果开始

### 1.1 回顾上一阶段的物理正演过程

假设我们已经编写好了一个二维大地电磁有限元正演程序。

输入地下电导率模型：

$$
\boldsymbol m=
\begin{bmatrix}
\sigma_1\\
\sigma_2\\
\sigma_3\\
\sigma_4
\end{bmatrix}
$$

经过有限元计算，得到

$$
\boldsymbol A(\boldsymbol m)
\boldsymbol e(\boldsymbol m)
=
\boldsymbol b(\boldsymbol m)
$$

求解电场：

$$
\boldsymbol e(\boldsymbol m)
=
\boldsymbol A^{-1}(\boldsymbol m)
\boldsymbol b(\boldsymbol m)
$$

计算磁场：

$$
H_y=
\frac{1}{i\omega\mu_0}
\frac{\partial E_x}{\partial z}
$$

计算阻抗：

$$
Z_{\mathrm{TE}}=
\frac{E_x}{H_y}
$$

计算视电阻率：

$$
\rho_a=
\frac{|Z_{\mathrm{TE}}|^2}
{\omega\mu_0}
$$

最终得到地表所有测点的视电阻率响应：

$$
\boldsymbol d=
\begin{bmatrix}
\rho_a(y_1)\\
\rho_a(y_2)\\
\vdots\\
\rho_a(y_{N_s})
\end{bmatrix}
$$

我们可以将整个复杂的正演过程简写成一个函数：

$$
\boxed{
\boldsymbol d=\mathcal F(\boldsymbol m)
}
$$

这里的 $\mathcal F$ 就代表刚才所有有限元求解过程。

---

### 1.2 改变地下电阻率模型会发生什么？

假设现在固定地下几何结构，只改变地下电性参数。

为了手算方便，我们只设置两个地表测点，分别为 P1、P2。

```text
            P1                 P2
             ▼                  ▼
    ─────────●──────────────────●─────────
    │                                    │
    │            围岩                     │
    │                                    │
    │    ┌─────────┐    ┌─────────┐      │
    │    │         │    │         │      │
    │    │   σ₁    │    │   σ₂    │      │
    │    │         │    │         │      │
    │    └─────────┘    └─────────┘      │
    │                                    │
    └────────────────────────────────────┘
```

固定频率为 1 Hz。

改变地下电导率，分别进行三次正演，得到以下教学示例数据。

| 地下模型 | 测点 P1 响应 | 测点 P2 响应 |
|---|---:|---:|
| 模型 A | 3 | 1 |
| 模型 B | 2 | 2 |
| 模型 C | 1 | 3 |

这里假设数据已经进行适当缩放，数值专门为手算设计，不是原论文实际的正演数据。

于是第一次正演结果为

$$
\boldsymbol s_1=
\begin{bmatrix}
3\\
1
\end{bmatrix}
$$

第二次正演结果为

$$
\boldsymbol s_2=
\begin{bmatrix}
2\\
2
\end{bmatrix}
$$

第三次正演结果为

$$
\boldsymbol s_3=
\begin{bmatrix}
1\\
3
\end{bmatrix}
$$

论文中将每一次完整的正演结果称为一个 Snapshot，即快照。

---

### 1.3 构建快照矩阵 Snapshot Matrix

将三次正演结果按照列排列：

$$
\boldsymbol S=
\begin{bmatrix}
\boldsymbol s_1&
\boldsymbol s_2&
\boldsymbol s_3
\end{bmatrix}
$$

代入数据：

$$
\boxed{
\boldsymbol S=
\begin{bmatrix}
3&2&1\\
1&2&3
\end{bmatrix}
}
$$

这个矩阵非常重要，后面所有数学推导都围绕它展开。

我们先理解矩阵中每一行和每一列的物理意义。

$$
\boldsymbol S=
\begin{bmatrix}
3&2&1\\
1&2&3
\end{bmatrix}
$$

- 第一行代表测点 P1 在不同地下模型下的响应。
- 第二行代表测点 P2 在不同地下模型下的响应。
- 第一列代表地下模型 A 的全部测点响应。
- 第二列代表地下模型 B 的全部测点响应。
- 第三列代表地下模型 C 的全部测点响应。

如果真实模型中有 100 个测点、150 个训练模型，则

$$
\boldsymbol S\in\mathbb R^{100\times150}
$$

一般情况下写为

$$
\boxed{
\boldsymbol S\in\mathbb R^{N_s\times N}
}
$$

其中：

- $N_s$ 是地表测点数量。
- $N$ 是训练模型数量。

---

## 第二章 为什么要对快照矩阵进行降阶？

### 2.1 回顾上一阶段最简单的降阶例子

上一阶段我们采用了下面这个矩阵：

$$
\boldsymbol S=
\begin{bmatrix}
10&20&30\\
20&40&60\\
30&60&90\\
40&80&120
\end{bmatrix}
$$

我们发现它可以写成

$$
\boldsymbol S=
\begin{bmatrix}
1\\2\\3\\4
\end{bmatrix}
\begin{bmatrix}
10&20&30
\end{bmatrix}
$$

因为

$$
\boldsymbol s_2=2\boldsymbol s_1
$$

$$
\boldsymbol s_3=3\boldsymbol s_1
$$

三个正演结果具有完全相同的空间变化模式，只是幅值不同。

因此，只需要一个基函数，就能准确表示所有响应。

---

### 2.2 如果不同正演结果之间没有倍数关系怎么办？

现在考虑我们的新矩阵：

$$
\boldsymbol S=
\begin{bmatrix}
3&2&1\\
1&2&3
\end{bmatrix}
$$

显然

$$
\begin{bmatrix}
2\\2
\end{bmatrix}
\neq
c
\begin{bmatrix}
3\\1
\end{bmatrix}
$$

因为如果第一行满足：

$$
2=3c
$$

则

$$
c=\frac23
$$

而第二行要求：

$$
2=c
$$

两个结果互相矛盾。

说明这两个向量之间不存在简单的倍数关系。

此时，如果我们仍然只想保留一个基函数

$$
\boldsymbol\psi=
\begin{bmatrix}
\psi_1\\
\psi_2
\end{bmatrix}
$$

希望

$$
\boldsymbol s_1\approx a_1\boldsymbol\psi
$$

$$
\boldsymbol s_2\approx a_2\boldsymbol\psi
$$

$$
\boldsymbol s_3\approx a_3\boldsymbol\psi
$$

那么只能进行近似。

于是产生了两个核心数学问题：

**问题一：假设基函数已经知道，如何确定每个快照对应的最优系数？**

**问题二：基函数本身也不知道，如何寻找一个对全部快照都最合适的基函数？**

第一个问题由正交投影解决。

第二个问题由 POD 解决。

我们先解决第一个问题。

---

## 第三章 从向量内积开始理解正交投影

### 3.1 什么是向量？

对于一次正演结果

$$
\boldsymbol s_1=
\begin{bmatrix}
3\\1
\end{bmatrix}
$$

我们完全可以把它看成二维坐标系中的一个向量。

```text
      测点 P2 的响应
              ↑
            4 │
              │
            3 │     ● C(1,3)
              │
            2 │          ● B(2,2)
              │
            1 │               ● A(3,1)
              │
              └────────────────────────→
              0     1    2    3    4
                          测点 P1 的响应
```

这里需要特别注意。

这个坐标系已经不再代表地下空间中的 $y,z$ 坐标。

横轴是第一个测点的响应值，纵轴是第二个测点的响应值。

它叫作**响应空间（Response Space）**。

如果有 100 个地表测点，那么每一次正演结果就是一个 100 维空间中的向量。

如果有 150 次正演，就相当于在 100 维响应空间中获得了 150 个点。

POD 所做的事情，就是在这个响应空间中寻找能够最好描述这些点的低维子空间。

---

### 3.2 什么是向量的长度？

对于二维向量

$$
\boldsymbol x=
\begin{bmatrix}
x_1\\x_2
\end{bmatrix}
$$

根据勾股定理：

$$
\|\boldsymbol x\|_2
=
\sqrt{x_1^2+x_2^2}
$$

例如

$$
\boldsymbol s_1=
\begin{bmatrix}
3\\1
\end{bmatrix}
$$

则

$$
\|\boldsymbol s_1\|_2
=
\sqrt{3^2+1^2}
=
\sqrt{10}
$$

对于三维向量：

$$
\|\boldsymbol x\|_2
=
\sqrt{x_1^2+x_2^2+x_3^2}
$$

推广到 $n$ 维：

$$
\boxed{
\|\boldsymbol x\|_2
=
\sqrt{\sum_{i=1}^{n}x_i^2}
}
$$

这种长度称为欧几里得范数，也叫二范数。

如果将其平方：

$$
\boxed{
\|\boldsymbol x\|_2^2
=
\sum_{i=1}^{n}x_i^2
}
$$

以后看到论文中出现的

$$
\|\boldsymbol s-\widehat{\boldsymbol s}\|_2^2
$$

实际上就是把每个测点的预测误差平方之后加起来。

例如真实响应为

$$
\boldsymbol s=
\begin{bmatrix}
3\\1
\end{bmatrix}
$$

预测响应为

$$
\widehat{\boldsymbol s}=
\begin{bmatrix}
2\\2
\end{bmatrix}
$$

那么

$$
\boldsymbol s-\widehat{\boldsymbol s}
=
\begin{bmatrix}
1\\-1
\end{bmatrix}
$$

因此

$$
\|\boldsymbol s-\widehat{\boldsymbol s}\|_2^2
=
1^2+(-1)^2=2
$$

---

### 3.3 什么是向量内积？

假设有两个向量：

$$
\boldsymbol x=
\begin{bmatrix}
x_1\\x_2
\end{bmatrix}
$$

$$
\boldsymbol y=
\begin{bmatrix}
y_1\\y_2
\end{bmatrix}
$$

定义它们的内积为

$$
\boxed{
\boldsymbol x^T\boldsymbol y
=
x_1y_1+x_2y_2
}
$$

这里的上标 $T$ 表示矩阵转置。

原来的列向量

$$
\boldsymbol x=
\begin{bmatrix}
x_1\\x_2
\end{bmatrix}
$$

转置之后变为行向量：

$$
\boldsymbol x^T=
\begin{bmatrix}
x_1&x_2
\end{bmatrix}
$$

通过矩阵乘法：

$$
\boldsymbol x^T\boldsymbol y
=
\begin{bmatrix}
x_1&x_2
\end{bmatrix}
\begin{bmatrix}
y_1\\y_2
\end{bmatrix}
$$

所以

$$
\boldsymbol x^T\boldsymbol y
=
x_1y_1+x_2y_2
$$

特别地，一个向量与自身的内积为

$$
\boldsymbol x^T\boldsymbol x
=
x_1^2+x_2^2
$$

因此

$$
\boxed{
\|\boldsymbol x\|_2^2=
\boldsymbol x^T\boldsymbol x
}
$$

这个关系后面会反复使用。

---

### 3.4 内积为什么能够判断两个向量是否垂直？

假设两个向量之间的夹角为 $\theta$。

根据余弦定理：

$$
\|\boldsymbol x-\boldsymbol y\|^2
=
\|\boldsymbol x\|^2+
\|\boldsymbol y\|^2
-
2\|\boldsymbol x\|\|\boldsymbol y\|\cos\theta
$$

另一方面，从坐标计算：

$$
\|\boldsymbol x-\boldsymbol y\|^2
=
(x_1-y_1)^2+(x_2-y_2)^2
$$

展开：

$$
=x_1^2+x_2^2+y_1^2+y_2^2
-2(x_1y_1+x_2y_2)
$$

也就是

$$
=
\|\boldsymbol x\|^2+
\|\boldsymbol y\|^2
-2\boldsymbol x^T\boldsymbol y
$$

比较两个公式，得到

$$
\boxed{
\boldsymbol x^T\boldsymbol y
=
\|\boldsymbol x\|
\|\boldsymbol y\|
\cos\theta
}
$$

如果两个非零向量互相垂直：

$$
\theta=90^\circ
$$

由于

$$
\cos90^\circ=0
$$

所以

$$
\boxed{
\boldsymbol x^T\boldsymbol y=0
}
$$

这就是数学中的正交。

例如

$$
\boldsymbol x=
\begin{bmatrix}
1\\1
\end{bmatrix}
$$

$$
\boldsymbol y=
\begin{bmatrix}
1\\-1
\end{bmatrix}
$$

内积：

$$
\boldsymbol x^T\boldsymbol y
=
1\times1+1\times(-1)=0
$$

因此两个向量正交。

---

### 3.5 什么是正交归一化？

假设两个向量

$$
\boldsymbol\psi_1=
\begin{bmatrix}
1\\1
\end{bmatrix}
$$

$$
\boldsymbol\psi_2=
\begin{bmatrix}
1\\-1
\end{bmatrix}
$$

我们已经知道它们互相正交。

但是它们的长度为

$$
\|\boldsymbol\psi_1\|
=
\sqrt{1^2+1^2}
=
\sqrt2
$$

$$
\|\boldsymbol\psi_2\|=\sqrt2
$$

为了让每个向量的长度等于 1，将它们分别除以自己的长度：

$$
\boxed{
\boldsymbol\psi_1=
\frac1{\sqrt2}
\begin{bmatrix}
1\\1
\end{bmatrix}
}
$$

$$
\boxed{
\boldsymbol\psi_2=
\frac1{\sqrt2}
\begin{bmatrix}
1\\-1
\end{bmatrix}
}
$$

此时：

$$
\boldsymbol\psi_1^T\boldsymbol\psi_1=1
$$

$$
\boldsymbol\psi_2^T\boldsymbol\psi_2=1
$$

$$
\boldsymbol\psi_1^T\boldsymbol\psi_2=0
$$

将两个向量组成矩阵：

$$
\boldsymbol\Psi=
\frac1{\sqrt2}
\begin{bmatrix}
1&1\\
1&-1
\end{bmatrix}
$$

那么：

$$
\boldsymbol\Psi^T\boldsymbol\Psi
=
\frac12
\begin{bmatrix}
1&1\\
1&-1
\end{bmatrix}
\begin{bmatrix}
1&1\\
1&-1
\end{bmatrix}
$$

逐项计算：

$$
=
\frac12
\begin{bmatrix}
2&0\\
0&2
\end{bmatrix}
$$

因此

$$
\boxed{
\boldsymbol\Psi^T\boldsymbol\Psi
=
\begin{bmatrix}
1&0\\
0&1
\end{bmatrix}
=
\boldsymbol I
}
$$

$\boldsymbol I$ 就是单位矩阵。

这就是论文中 POD 基函数需要满足的正交归一条件。

---

## 第四章 如何计算一个快照在基函数上的最优系数？

现在进入第一个真正的降阶数学问题。

### 4.1 假设我们已经知道一个基函数

为方便理解，先假设基函数为

$$
\boldsymbol\psi=
\frac1{\sqrt2}
\begin{bmatrix}
1\\1
\end{bmatrix}
$$

真实的第一次正演结果为

$$
\boldsymbol s_1=
\begin{bmatrix}
3\\1
\end{bmatrix}
$$

希望使用一个系数 $a$ 来近似它：

$$
\boldsymbol s_1\approx a\boldsymbol\psi
$$

即

$$
\begin{bmatrix}
3\\1
\end{bmatrix}
\approx
a
\frac1{\sqrt2}
\begin{bmatrix}
1\\1
\end{bmatrix}
$$

现在的问题是：

$a$ 究竟应该取多少？

如果取

$$
a=\sqrt2
$$

得到

$$
\widehat{\boldsymbol s}_1=
\begin{bmatrix}
1\\1
\end{bmatrix}
$$

如果取

$$
a=2\sqrt2
$$

得到

$$
\widehat{\boldsymbol s}_1=
\begin{bmatrix}
2\\2
\end{bmatrix}
$$

如果取

$$
a=3\sqrt2
$$

得到

$$
\widehat{\boldsymbol s}_1=
\begin{bmatrix}
3\\3
\end{bmatrix}
$$

哪个结果最合理？

我们用误差来判断。

---

### 4.2 建立最小二乘目标函数

定义误差向量：

$$
\boldsymbol e=
\boldsymbol s_1-a\boldsymbol\psi
$$

希望这个误差尽可能小。

因此定义误差平方：

$$
\boxed{
J(a)=
\|\boldsymbol s_1-a\boldsymbol\psi\|_2^2
}
$$

这个公式用普通数字写出来就是：

$$
J(a)=
\left(
3-\frac a{\sqrt2}
\right)^2
+
\left(
1-\frac a{\sqrt2}
\right)^2
$$

展开第一项：

$$
\left(
3-\frac a{\sqrt2}
\right)^2
=
9-\frac{6a}{\sqrt2}+\frac{a^2}{2}
$$

第二项：

$$
\left(
1-\frac a{\sqrt2}
\right)^2
=
1-\frac{2a}{\sqrt2}+\frac{a^2}{2}
$$

相加：

$$
J(a)
=
10-\frac{8a}{\sqrt2}+a^2
$$

因为

$$
\frac8{\sqrt2}=4\sqrt2
$$

所以

$$
J(a)=a^2-4\sqrt2a+10
$$

这是一个开口向上的二次函数。

要求最小值，只需对 $a$ 求导：

$$
\frac{dJ}{da}=2a-4\sqrt2
$$

令其为零：

$$
2a-4\sqrt2=0
$$

得到

$$
\boxed{
a=2\sqrt2
}
$$

由于

$$
\frac{d^2J}{da^2}=2>0
$$

因此这个位置确实是最小值。

将最优系数代回去：

$$
\widehat{\boldsymbol s}_1
=
2\sqrt2
\frac1{\sqrt2}
\begin{bmatrix}
1\\1
\end{bmatrix}
$$

最终：

$$
\boxed{
\widehat{\boldsymbol s}_1=
\begin{bmatrix}
2\\2
\end{bmatrix}
}
$$

对应误差：

$$
\boldsymbol e=
\begin{bmatrix}
3\\1
\end{bmatrix}
-
\begin{bmatrix}
2\\2
\end{bmatrix}
=
\begin{bmatrix}
1\\-1
\end{bmatrix}
$$

误差平方：

$$
J_{\min}=1^2+(-1)^2=2
$$

---

### 4.3 从具体数字推导一般投影公式

现在将具体数字换成一般变量。

设真实快照为

$$
\boldsymbol s
$$

基函数为

$$
\boldsymbol\psi
$$

目标函数：

$$
J(a)=
\|\boldsymbol s-a\boldsymbol\psi\|_2^2
$$

根据之前讲过的公式

$$
\|\boldsymbol x\|_2^2=
\boldsymbol x^T\boldsymbol x
$$

所以

$$
J(a)
=
(\boldsymbol s-a\boldsymbol\psi)^T
(\boldsymbol s-a\boldsymbol\psi)
$$

展开括号：

$$
\begin{aligned}
J(a)={}&
\boldsymbol s^T\boldsymbol s\\
&-a\boldsymbol s^T\boldsymbol\psi\\
&-a\boldsymbol\psi^T\boldsymbol s\\
&+a^2\boldsymbol\psi^T\boldsymbol\psi
\end{aligned}
$$

对于实数向量：

$$
\boldsymbol s^T\boldsymbol\psi
=
\boldsymbol\psi^T\boldsymbol s
$$

因此

$$
J(a)
=
\boldsymbol s^T\boldsymbol s
-
2a\boldsymbol\psi^T\boldsymbol s
+
a^2\boldsymbol\psi^T\boldsymbol\psi
$$

对 $a$ 求导：

$$
\frac{dJ}{da}
=
-2\boldsymbol\psi^T\boldsymbol s
+
2a\boldsymbol\psi^T\boldsymbol\psi
$$

令导数等于零：

$$
-2\boldsymbol\psi^T\boldsymbol s
+
2a\boldsymbol\psi^T\boldsymbol\psi=0
$$

移项：

$$
a\boldsymbol\psi^T\boldsymbol\psi
=
\boldsymbol\psi^T\boldsymbol s
$$

所以

$$
\boxed{
a=
\frac{
\boldsymbol\psi^T\boldsymbol s
}{
\boldsymbol\psi^T\boldsymbol\psi
}
}
$$

如果基函数已经归一化：

$$
\boldsymbol\psi^T\boldsymbol\psi=1
$$

那么最终得到

$$
\boxed{
a=\boldsymbol\psi^T\boldsymbol s
}
$$

这就是约化基投影系数的来源。

上一轮回答中直接给出的

$$
\boldsymbol A_r=\boldsymbol\Psi_r^T\boldsymbol S
$$

本质上就是从这个最小二乘问题推导出来的。

---

### 4.4 为什么叫正交投影？

刚才得到

$$
\boldsymbol e=
\boldsymbol s-a\boldsymbol\psi
$$

用基函数与误差向量进行内积：

$$
\boldsymbol\psi^T\boldsymbol e
=
\boldsymbol\psi^T
(\boldsymbol s-a\boldsymbol\psi)
$$

展开：

$$
=
\boldsymbol\psi^T\boldsymbol s
-
a\boldsymbol\psi^T\boldsymbol\psi
$$

代入

$$
a=\boldsymbol\psi^T\boldsymbol s
$$

以及

$$
\boldsymbol\psi^T\boldsymbol\psi=1
$$

得到：

$$
\boldsymbol\psi^T\boldsymbol e
=
\boldsymbol\psi^T\boldsymbol s-
\boldsymbol\psi^T\boldsymbol s=0
$$

因此

$$
\boxed{
\boldsymbol\psi^T\boldsymbol e=0
}
$$

说明误差向量与基函数互相垂直。

```text
            原始快照 s
                 ●
                /│
               / │
              /  │ 误差 e
             /   │
            /    │
           /     │
          O──────●──────── 基函数 ψ
                 aψ
               投影结果
```

从几何上说，一个点到一条直线的最短距离就是垂直距离。

最小二乘法和正交投影在这里描述的是同一件事情。

---

## 第五章 POD 是如何寻找最优基函数的？

前面我们假设已经知道基函数

$$
\boldsymbol\psi=
\frac1{\sqrt2}
\begin{bmatrix}
1\\1
\end{bmatrix}
$$

但在实际大地电磁问题中，我们并不知道最合适的基函数是什么。

现在我们要解决第二个问题。

**如何从所有可能的基函数中，找到使全部正演快照重构误差最小的那个方向？**

这就是 POD 的核心数学问题。

---

### 5.1 先通过交互图理解 POD

仍然采用三个正演结果：

$$
\boldsymbol s_1=
\begin{bmatrix}3\\1\end{bmatrix},
\quad
\boldsymbol s_2=
\begin{bmatrix}2\\2\end{bmatrix},
\quad
\boldsymbol s_3=
\begin{bmatrix}1\\3\end{bmatrix}
$$

在下面的图中，你可以拖动滑块改变基函数方向。

- 实心圆代表原始有限元正演快照。
- 蓝色直线代表当前选取的基函数张成的空间。
- 空心方块代表投影重构结果。
- 虚线代表原始正演结果与投影结果之间的误差。


你会发现，当基函数方向为 $45^\circ$ 时，三个快照的误差平方和最小。

POD 的任务就是通过数学计算自动找到这个方向，即使响应空间有几百维甚至几十万维，也不需要人为尝试每一个方向。

---

### 5.2 建立全部快照的总误差函数

对于第一个快照

$$
\boldsymbol s_1
$$

已知最优投影系数

$$
a_1=\boldsymbol\psi^T\boldsymbol s_1
$$

因此投影重构结果为

$$
\widehat{\boldsymbol s}_1
=
a_1\boldsymbol\psi
$$

代入系数：

$$
\widehat{\boldsymbol s}_1
=
\boldsymbol\psi
(\boldsymbol\psi^T\boldsymbol s_1)
$$

矩阵乘法满足结合律，因此也可以写成

$$
\boxed{
\widehat{\boldsymbol s}_1
=
\boldsymbol\psi\boldsymbol\psi^T
\boldsymbol s_1
}
$$

其中

$$
\boldsymbol P=
\boldsymbol\psi\boldsymbol\psi^T
$$

称为投影矩阵。

第一个快照的误差平方为

$$
J_1=
\|\boldsymbol s_1-
\boldsymbol\psi\boldsymbol\psi^T
\boldsymbol s_1\|^2
$$

第二个快照同理：

$$
J_2=
\|\boldsymbol s_2-
\boldsymbol\psi\boldsymbol\psi^T
\boldsymbol s_2\|^2
$$

第三个快照：

$$
J_3=
\|\boldsymbol s_3-
\boldsymbol\psi\boldsymbol\psi^T
\boldsymbol s_3\|^2
$$

将它们相加：

$$
J=J_1+J_2+J_3
$$

推广到 $N$ 个快照：

$$
\boxed{
J(\boldsymbol\psi)=
\sum_{j=1}^{N}
\left\|
\boldsymbol s_j-
\boldsymbol\psi\boldsymbol\psi^T
\boldsymbol s_j
\right\|_2^2
}
$$

我们希望找到最合适的 $\boldsymbol\psi$，使得

$$
\boxed{
\min_{\boldsymbol\psi^T\boldsymbol\psi=1}
J(\boldsymbol\psi)
}
$$

这就是 POD 的原始最优化问题。

---

### 5.3 为什么最小误差可以转换成最大能量？

这是后续推导中特别关键的一步。

根据前面讲过的正交投影性质：

$$
\boldsymbol s_j
=
\widehat{\boldsymbol s}_j+
\boldsymbol e_j
$$

其中

$$
\widehat{\boldsymbol s}_j
\perp\boldsymbol e_j
$$

根据勾股定理：

$$
\|\boldsymbol s_j\|^2
=
\|\widehat{\boldsymbol s}_j\|^2
+
\|\boldsymbol e_j\|^2
$$

将误差项单独提出来：

$$
\|\boldsymbol e_j\|^2
=
\|\boldsymbol s_j\|^2
-
\|\widehat{\boldsymbol s}_j\|^2
$$

而投影结果为

$$
\widehat{\boldsymbol s}_j
=
a_j\boldsymbol\psi
$$

所以

$$
\|\widehat{\boldsymbol s}_j\|^2
=
a_j^2\|\boldsymbol\psi\|^2
$$

由于基函数单位归一化：

$$
\|\boldsymbol\psi\|^2=1
$$

因此

$$
\|\widehat{\boldsymbol s}_j\|^2=a_j^2
$$

又因为

$$
a_j=\boldsymbol\psi^T\boldsymbol s_j
$$

所以

$$
\boxed{
\|\boldsymbol e_j\|^2=
\|\boldsymbol s_j\|^2-
(\boldsymbol\psi^T\boldsymbol s_j)^2
}
$$

对所有快照求和：

$$
\boxed{
J(\boldsymbol\psi)
=
\sum_{j=1}^{N}
\|\boldsymbol s_j\|^2
-
\sum_{j=1}^{N}
(\boldsymbol\psi^T\boldsymbol s_j)^2
}
$$

仔细观察右侧的两项。

第一项

$$
\sum_{j=1}^{N}
\|\boldsymbol s_j\|^2
$$

只与原始正演数据有关。

正演数据已经固定，因此它是一个常数。

第二项

$$
\sum_{j=1}^{N}
(\boldsymbol\psi^T\boldsymbol s_j)^2
$$

会随着基函数方向的改变而改变。

假设总平方能量为 100：

| 保留平方能量 | 损失平方能量 |
|---:|---:|
| 60 | 40 |
| 80 | 20 |
| 95 | 5 |
| 99 | 1 |

因此，最小化误差就等价于最大化被基函数保留的平方能量。

于是原来的问题

$$
\min J(\boldsymbol\psi)
$$

可以转换为

$$
\boxed{
\max_{\boldsymbol\psi^T\boldsymbol\psi=1}
\sum_{j=1}^{N}
(\boldsymbol\psi^T\boldsymbol s_j)^2
}
$$

这就是 POD 中经常出现的最大能量准则。

这里的能量指快照数据的平方范数，与真实电磁场的物理能量需要区分。

---

## 第六章 为什么 POD 会产生特征值问题？

现在我们已经得到了优化目标：

$$
\max
\sum_{j=1}^{N}
(\boldsymbol\psi^T\boldsymbol s_j)^2
$$

下面逐步将它变成特征值方程。

### 6.1 将多个快照的投影系数写成矩阵形式

快照矩阵为

$$
\boldsymbol S=
\begin{bmatrix}
\boldsymbol s_1&
\boldsymbol s_2&
\cdots&
\boldsymbol s_N
\end{bmatrix}
$$

因此

$$
\boldsymbol\psi^T\boldsymbol S
=
\begin{bmatrix}
\boldsymbol\psi^T\boldsymbol s_1&
\boldsymbol\psi^T\boldsymbol s_2&
\cdots&
\boldsymbol\psi^T\boldsymbol s_N
\end{bmatrix}
$$

这实际上就是所有快照的投影系数：

$$
=
\begin{bmatrix}
a_1&a_2&\cdots&a_N
\end{bmatrix}
$$

那么所有系数平方之和可以写为

$$
a_1^2+a_2^2+\cdots+a_N^2
$$

即

$$
=
\begin{bmatrix}
a_1&a_2&\cdots&a_N
\end{bmatrix}
\begin{bmatrix}
a_1\\a_2\\\vdots\\a_N
\end{bmatrix}
$$

代入矩阵表达式：

$$
=
(\boldsymbol\psi^T\boldsymbol S)
(\boldsymbol\psi^T\boldsymbol S)^T
$$

根据矩阵转置法则：

$$
(\boldsymbol A\boldsymbol B)^T
=
\boldsymbol B^T\boldsymbol A^T
$$

所以

$$
(\boldsymbol\psi^T\boldsymbol S)^T
=
\boldsymbol S^T\boldsymbol\psi
$$

于是

$$
\boxed{
\sum_{j=1}^{N}
(\boldsymbol\psi^T\boldsymbol s_j)^2
=
\boldsymbol\psi^T
\boldsymbol S\boldsymbol S^T
\boldsymbol\psi
}
$$

因此 POD 优化问题变为

$$
\boxed{
\max_{\boldsymbol\psi^T\boldsymbol\psi=1}
\boldsymbol\psi^T
\boldsymbol S\boldsymbol S^T
\boldsymbol\psi
}
$$

为了简化符号，定义

$$
\boldsymbol C=
\boldsymbol S\boldsymbol S^T
$$

得到

$$
\boxed{
\max_{\boldsymbol\psi^T\boldsymbol\psi=1}
\boldsymbol\psi^T
\boldsymbol C
\boldsymbol\psi
}
$$

其中 $\boldsymbol C$ 是快照的未中心化相关矩阵。若先减去各测点均值，再除以相应样本数量，就可以得到通常意义下的协方差矩阵。

---

### 6.2 亲手计算快照相关矩阵

我们的快照矩阵为

$$
\boldsymbol S=
\begin{bmatrix}
3&2&1\\
1&2&3
\end{bmatrix}
$$

转置：

$$
\boldsymbol S^T=
\begin{bmatrix}
3&1\\
2&2\\
1&3
\end{bmatrix}
$$

相乘：

$$
\boldsymbol C=
\begin{bmatrix}
3&2&1\\
1&2&3
\end{bmatrix}
\begin{bmatrix}
3&1\\
2&2\\
1&3
\end{bmatrix}
$$

第一行第一列：

$$
C_{11}=3\times3+2\times2+1\times1=14
$$

第一行第二列：

$$
C_{12}=3\times1+2\times2+1\times3=10
$$

第二行第一列：

$$
C_{21}=1\times3+2\times2+3\times1=10
$$

第二行第二列：

$$
C_{22}=1\times1+2\times2+3\times3=14
$$

最终得到

$$
\boxed{
\boldsymbol C=
\begin{bmatrix}
14&10\\
10&14
\end{bmatrix}
}
$$

于是我们的优化问题变成

$$
\max
\begin{bmatrix}
x&y
\end{bmatrix}
\begin{bmatrix}
14&10\\
10&14
\end{bmatrix}
\begin{bmatrix}
x\\y
\end{bmatrix}
$$

其中

$$
\boldsymbol\psi=
\begin{bmatrix}
x\\y
\end{bmatrix}
$$

并满足约束条件

$$
x^2+y^2=1
$$

注意这里的 $x,y$ 只是基向量的两个分量。

---

### 6.3 将矩阵优化问题完全展开

先计算

$$
\begin{bmatrix}
14&10\\
10&14
\end{bmatrix}
\begin{bmatrix}
x\\y
\end{bmatrix}
=
\begin{bmatrix}
14x+10y\\
10x+14y
\end{bmatrix}
$$

再左乘

$$
\begin{bmatrix}
x&y
\end{bmatrix}
$$

得到

$$
F(x,y)
=
x(14x+10y)+y(10x+14y)
$$

展开：

$$
F(x,y)=14x^2+20xy+14y^2
$$

所以问题变为

$$
\boxed{
\max F(x,y)=14x^2+20xy+14y^2
}
$$

约束条件为

$$
\boxed{x^2+y^2=1}
$$

其实这个具体例子甚至不需要高等数学就能求解。

因为

$$
14x^2+14y^2=14
$$

所以

$$
F(x,y)=14+20xy
$$

而根据

$$
(x-y)^2\geq0
$$

展开：

$$
x^2-2xy+y^2\geq0
$$

因此

$$
2xy\leq x^2+y^2=1
$$

即

$$
xy\leq\frac12
$$

所以

$$
F(x,y)\leq14+20\times\frac12
$$

最终得到

$$
\boxed{F_{\max}=24}
$$

什么情况下取到最大值？

当

$$
x=y
$$

同时满足

$$
x^2+y^2=1
$$

所以

$$
2x^2=1
$$

得到

$$
x=y=\frac1{\sqrt2}
$$

因此最优基函数就是

$$
\boxed{
\boldsymbol\psi_1=
\frac1{\sqrt2}
\begin{bmatrix}
1\\1
\end{bmatrix}
}
$$

它与横轴的夹角正好是

$$
45^\circ
$$

这就从数学上证明了刚才交互图中观察到的现象。

整个向量同时取负号也表示相同的基方向，此时对应系数同时变号即可。

---

## 第七章 利用拉格朗日乘子推导一般特征值方程

前面的二维例子可以直接求解。

但是如果我们有 100 个测点：

$$
\boldsymbol\psi=
\begin{bmatrix}
x_1\\x_2\\\vdots\\x_{100}
\end{bmatrix}
$$

就无法像刚才一样简单地使用不等式找到最优解。

这时需要使用拉格朗日乘子法。

### 7.1 什么是带约束的优化问题？

我们需要最大化

$$
F(\boldsymbol\psi)=
\boldsymbol\psi^T\boldsymbol C\boldsymbol\psi
$$

同时要求

$$
\boldsymbol\psi^T\boldsymbol\psi=1
$$

为什么一定需要这个约束？

假设没有单位长度约束。

那么将基向量放大 10 倍：

$$
\widetilde{\boldsymbol\psi}
=
10\boldsymbol\psi
$$

目标函数就变成

$$
\widetilde{\boldsymbol\psi}^T
\boldsymbol C
\widetilde{\boldsymbol\psi}
=
100\boldsymbol\psi^T
\boldsymbol C\boldsymbol\psi
$$

它可以通过不断放大向量而无限增长。

所以我们必须限制基函数的长度，只允许改变方向。

这就是

$$
\boldsymbol\psi^T\boldsymbol\psi=1
$$

的意义。

---

### 7.2 为什么要引入拉格朗日乘子？

仍然考虑二维情况。

目标函数为

$$
F(x,y)=14x^2+20xy+14y^2
$$

约束条件定义为

$$
G(x,y)=x^2+y^2-1=0
$$

这个约束条件表示一个单位圆。

我们只能在单位圆上寻找目标函数的最大值。

在最优位置，如果沿着圆的切线方向移动一个极小距离，目标函数的一阶变化必须为零。否则还能继续沿某个方向移动，让函数变得更大。

因此在最优位置，目标函数的梯度和约束函数的梯度都垂直于圆的切线，它们必然互相平行：

$$
\nabla F=\lambda\nabla G
$$

其中 $\lambda$ 表示两个梯度向量之间的比例。

移项：

$$
\nabla F-\lambda\nabla G=0
$$

于是构建拉格朗日函数

$$
\boxed{
\mathcal L(x,y,\lambda)
=
F(x,y)-\lambda G(x,y)
}
$$

代入我们的例子：

$$
\mathcal L=
14x^2+20xy+14y^2
-
\lambda(x^2+y^2-1)
$$

---

### 7.3 分别对每个变量求偏导

对 $x$ 求偏导：

$$
\frac{\partial\mathcal L}{\partial x}
=
28x+20y-2\lambda x
$$

令其等于零：

$$
28x+20y-2\lambda x=0
$$

两边除以 2：

$$
14x+10y=\lambda x
$$

对 $y$ 求偏导：

$$
\frac{\partial\mathcal L}{\partial y}
=
20x+28y-2\lambda y
$$

令其为零：

$$
10x+14y=\lambda y
$$

对 $\lambda$ 求偏导：

$$
\frac{\partial\mathcal L}{\partial\lambda}
=
-(x^2+y^2-1)=0
$$

因此最终得到三条方程：

$$
\begin{cases}
14x+10y=\lambda x\\
10x+14y=\lambda y\\
x^2+y^2=1
\end{cases}
$$

前两条方程写成矩阵形式：

$$
\begin{bmatrix}
14&10\\
10&14
\end{bmatrix}
\begin{bmatrix}
x\\y
\end{bmatrix}
=
\lambda
\begin{bmatrix}
x\\y
\end{bmatrix}
$$

也就是

$$
\boxed{
\boldsymbol C\boldsymbol\psi
=
\lambda\boldsymbol\psi
}
$$

由于

$$
\boldsymbol C=
\boldsymbol S\boldsymbol S^T
$$

最终得到

$$
\boxed{
\boldsymbol S\boldsymbol S^T
\boldsymbol\psi
=
\lambda\boldsymbol\psi
}
$$

这就是 POD 的特征值方程。

你现在应该已经能够看明白，为什么一个最小化正演响应误差的问题，最后会变成求解特征值和特征向量的问题。

---

## 第八章 亲手求解特征值和特征向量

### 8.1 什么是特征值与特征向量？

我们已经得到了

$$
\boldsymbol C\boldsymbol\psi
=
\lambda\boldsymbol\psi
$$

其几何含义是，某个向量经过矩阵 $\boldsymbol C$ 作用后，仍然沿着原来的直线方向，只发生倍数变化，或者被映射到零。

例如：

$$
\boldsymbol C=
\begin{bmatrix}
14&10\\
10&14
\end{bmatrix}
$$

取向量

$$
\boldsymbol x=
\begin{bmatrix}
1\\1
\end{bmatrix}
$$

矩阵乘法得到

$$
\boldsymbol C\boldsymbol x=
\begin{bmatrix}
24\\24
\end{bmatrix}
$$

即

$$
\boldsymbol C\boldsymbol x=
24
\begin{bmatrix}
1\\1
\end{bmatrix}
$$

所以 $\boldsymbol x$ 是一个特征向量，24 是对应的特征值。

但是现在我们要解决的是如何系统地把所有特征值求出来。

---

### 8.2 为什么需要计算行列式？

从

$$
\boldsymbol C\boldsymbol\psi
=
\lambda\boldsymbol\psi
$$

移项：

$$
\boldsymbol C\boldsymbol\psi-
\lambda\boldsymbol\psi=0
$$

引入单位矩阵：

$$
\lambda\boldsymbol\psi=
\lambda\boldsymbol I\boldsymbol\psi
$$

所以

$$
\boxed{
(\boldsymbol C-\lambda\boldsymbol I)
\boldsymbol\psi=0
}
$$

代入具体矩阵：

$$
\begin{bmatrix}
14-\lambda&10\\
10&14-\lambda
\end{bmatrix}
\begin{bmatrix}
x\\y
\end{bmatrix}
=
\begin{bmatrix}
0\\0
\end{bmatrix}
$$

展开：

$$
\begin{cases}
(14-\lambda)x+10y=0\\
10x+(14-\lambda)y=0
\end{cases}
$$

对于普通的二元线性方程组

$$
\begin{cases}
ax+by=0\\
cx+dy=0
\end{cases}
$$

第一条方程乘以 $d$，第二条方程乘以 $b$：

$$
adx+bdy=0
$$

$$
bcx+bdy=0
$$

两式相减：

$$
(ad-bc)x=0
$$

同理可以得到

$$
(ad-bc)y=0
$$

如果

$$
ad-bc\neq0
$$

那么只能有

$$
x=y=0
$$

但我们要求

$$
x^2+y^2=1
$$

因此不能取零向量。

所以必须满足

$$
ad-bc=0
$$

而

$$
ad-bc=
\det
\begin{bmatrix}
a&b\\c&d
\end{bmatrix}
$$

就是二阶矩阵的行列式。

因此，要使特征向量存在非零解，必须满足

$$
\boxed{
\det(\boldsymbol C-\lambda\boldsymbol I)=0
}
$$

---

### 8.3 计算两个特征值

代入我们的矩阵：

$$
\det
\begin{bmatrix}
14-\lambda&10\\
10&14-\lambda
\end{bmatrix}
=0
$$

展开：

$$
(14-\lambda)^2-10\times10=0
$$

因此

$$
(14-\lambda)^2=100
$$

开平方：

$$
14-\lambda=\pm10
$$

第一种情况：

$$
14-\lambda=10
$$

得到

$$
\lambda=4
$$

第二种情况：

$$
14-\lambda=-10
$$

得到

$$
\lambda=24
$$

按照从大到小排列：

$$
\boxed{
\lambda_1=24,\qquad\lambda_2=4
}
$$

---

### 8.4 求解第一个特征向量

将

$$
\lambda_1=24
$$

代入特征值方程：

$$
\begin{bmatrix}
14-24&10\\
10&14-24
\end{bmatrix}
\begin{bmatrix}
x\\y
\end{bmatrix}
=
0
$$

于是

$$
\begin{cases}
-10x+10y=0\\
10x-10y=0
\end{cases}
$$

得到

$$
x=y
$$

所以可以取

$$
\boldsymbol\psi_1=
\begin{bmatrix}
1\\1
\end{bmatrix}
$$

进行归一化：

$$
\boxed{
\boldsymbol\psi_1=
\frac1{\sqrt2}
\begin{bmatrix}
1\\1
\end{bmatrix}
}
$$

---

### 8.5 求解第二个特征向量

将

$$
\lambda_2=4
$$

代入：

$$
\begin{bmatrix}
14-4&10\\
10&14-4
\end{bmatrix}
\begin{bmatrix}
x\\y
\end{bmatrix}
=
0
$$

所以

$$
10x+10y=0
$$

得到

$$
x=-y
$$

归一化之后：

$$
\boxed{
\boldsymbol\psi_2=
\frac1{\sqrt2}
\begin{bmatrix}
1\\-1
\end{bmatrix}
}
$$

最终我们获得了两个 POD 基函数。

| 基函数 | 特征向量 | 特征值 |
|---|---|---:|
| 第一模态 | $\frac1{\sqrt2}[1,1]^T$ | 24 |
| 第二模态 | $\frac1{\sqrt2}[1,-1]^T$ | 4 |

---

## 第九章 为什么最大特征值对应最重要的 POD 基函数？

我们现在已经知道

$$
\boldsymbol C\boldsymbol\psi_i
=
\lambda_i\boldsymbol\psi_i
$$

还记得我们最开始希望最大化的目标函数吗？

$$
F(\boldsymbol\psi_i)
=
\boldsymbol\psi_i^T
\boldsymbol C
\boldsymbol\psi_i
$$

代入特征值方程：

$$
F(\boldsymbol\psi_i)
=
\boldsymbol\psi_i^T
(\lambda_i\boldsymbol\psi_i)
$$

由于 $\lambda_i$ 是一个数字，可以直接提出：

$$
F(\boldsymbol\psi_i)
=
\lambda_i
\boldsymbol\psi_i^T
\boldsymbol\psi_i
$$

因为特征向量已经归一化：

$$
\boldsymbol\psi_i^T\boldsymbol\psi_i=1
$$

因此

$$
\boxed{
F(\boldsymbol\psi_i)=\lambda_i
}
$$

而之前我们已经证明

$$
F(\boldsymbol\psi_i)=
\sum_{j=1}^{N}
(\boldsymbol\psi_i^T\boldsymbol s_j)^2
$$

所以

$$
\boxed{
\lambda_i=
\sum_{j=1}^{N}
(\boldsymbol\psi_i^T\boldsymbol s_j)^2
}
$$

也就是说，**每个特征值恰好等于所有快照在对应基函数上投影系数的平方和。**

第一个基函数保留的平方能量是

$$
\lambda_1=24
$$

第二个基函数保留的平方能量是

$$
\lambda_2=4
$$

总平方能量：

$$
\lambda_1+\lambda_2=28
$$

因此第一基函数的贡献比例：

$$
\frac{24}{28}=85.71\%
$$

第二基函数的贡献比例：

$$
\frac4{28}=14.29\%
$$

所以在只能保留一个基函数时，应该优先保留第一个。

---

## 第十章 POD 基函数在大地电磁中的物理意义

我们现在看一下刚才计算的两个基函数。

第一个基函数：

$$
\boldsymbol\psi_1=
\frac1{\sqrt2}
\begin{bmatrix}
1\\1
\end{bmatrix}
$$

第二个基函数：

$$
\boldsymbol\psi_2=
\frac1{\sqrt2}
\begin{bmatrix}
1\\-1
\end{bmatrix}
$$

对应测点的空间响应形式：

```text
第一基函数 ψ₁              第二基函数 ψ₂

响应                       响应
 ↑                          ↑
 │                          │
 │   ●────────●             │   ●
 │                          │     ╲
 ├────────────────→         ├───────╲────────→
 │                          │         ╲
 │                          │           ●
     P1       P2                P1      P2
```

### 10.1 第一基函数代表什么？

$$
\boldsymbol\psi_1=
\begin{bmatrix}
0.7071\\
0.7071
\end{bmatrix}
$$

两个测点的符号相同，幅值相同。

如果增加这个基函数的系数：

$$
a_1\uparrow
$$

那么两个测点的响应同时增加。

因此，在这个教学算例中，第一个模式描述的是测线整体的共同响应水平。

---

### 10.2 第二基函数代表什么？

$$
\boldsymbol\psi_2=
\begin{bmatrix}
0.7071\\
-0.7071
\end{bmatrix}
$$

两个测点的符号相反。

如果增加第二基函数的系数：

$$
a_2\uparrow
$$

那么：

- 测点 P1 响应增加。
- 测点 P2 响应降低。

因此第二个模式描述两个测点之间的横向响应差异。

对于大地电磁问题，这种模式可能与横向电性结构变化有关。

但实际模型中的 POD 模态需要结合具体正演数据与参数扰动进一步解释，不能简单地将某个基函数直接对应到某一个地下异常体。

尤其值得注意，在这个例子中，第二模态虽然能量只有 14.29%，却包含了区分三个地下模型的全部变化信息。

这对后续灵敏度分析和反演非常重要。

---

## 第十一章 现在正式推导 SVD 奇异值分解

论文中提到 POD 主要通过 SVD 实现。

为什么我们前面讲的是特征值，现在又出现了奇异值？

两者到底有什么关系？

### 11.1 特征值分解存在一个限制

我们的原始快照矩阵为

$$
\boldsymbol S=
\begin{bmatrix}
3&2&1\\
1&2&3
\end{bmatrix}
$$

它是一个 $2\times3$ 的矩阵。

如果直接建立特征值方程

$$
\boldsymbol S\boldsymbol x
=
\lambda\boldsymbol x
$$

就会出现维度问题。

为了使左侧矩阵乘法成立：

$$
\underbrace{\boldsymbol S}_{2\times3}
\underbrace{\boldsymbol x}_{3\times1}
=
\underbrace{\boldsymbol y}_{2\times1}
$$

而右边：

$$
\lambda\boldsymbol x
$$

仍然是一个 $3\times1$ 向量。

左侧两维，右侧三维，无法相等。

所以普通特征值分解要求矩阵必须是方阵。

SVD 可以处理任意形状的矩阵。

---

### 11.2 SVD 的基本思想

既然原始矩阵无法直接进行特征值分解，我们可以构建两个方阵：

$$
\boldsymbol S\boldsymbol S^T
$$

和

$$
\boldsymbol S^T\boldsymbol S
$$

观察维度：

$$
(2\times3)(3\times2)=2\times2
$$

$$
(3\times2)(2\times3)=3\times3
$$

第一个矩阵的特征值方程：

$$
\boldsymbol S\boldsymbol S^T\boldsymbol u_i
=
\lambda_i\boldsymbol u_i
$$

我们已经求解过了。

现在定义一个新的数字

$$
\boxed{
\xi_i=\sqrt{\lambda_i}
}
$$

称为奇异值。

为什么可以开平方？

因为

$$
\boldsymbol x^T
\boldsymbol S\boldsymbol S^T
\boldsymbol x
=
(\boldsymbol S^T\boldsymbol x)^T
(\boldsymbol S^T\boldsymbol x)
$$

即

$$
=
\|\boldsymbol S^T\boldsymbol x\|^2\geq0
$$

所以矩阵 $\boldsymbol S\boldsymbol S^T$ 的所有特征值都不会小于零。

对于正奇异值，再定义

$$
\boxed{
\boldsymbol v_i=
\frac{\boldsymbol S^T\boldsymbol u_i}{\xi_i}
}
$$

下面证明为什么要这样定义。

---

### 11.3 左奇异向量与右奇异向量的关系

从

$$
\boldsymbol v_i=
\frac{\boldsymbol S^T\boldsymbol u_i}{\xi_i}
$$

两边同时左乘 $\boldsymbol S$：

$$
\boldsymbol S\boldsymbol v_i
=
\frac{
\boldsymbol S\boldsymbol S^T\boldsymbol u_i
}{\xi_i}
$$

根据特征值方程：

$$
\boldsymbol S\boldsymbol S^T\boldsymbol u_i
=
\lambda_i\boldsymbol u_i
$$

所以

$$
\boldsymbol S\boldsymbol v_i
=
\frac{\lambda_i}{\xi_i}
\boldsymbol u_i
$$

又因为

$$
\lambda_i=\xi_i^2
$$

因此

$$
\boxed{
\boldsymbol S\boldsymbol v_i
=
\xi_i\boldsymbol u_i
}
$$

另一方面，由定义直接有

$$
\boxed{
\boldsymbol S^T\boldsymbol u_i
=
\xi_i\boldsymbol v_i
}
$$

这就是 SVD 最基本的两个关系式。

其中：

- $\boldsymbol u_i$ 为左奇异向量。
- $\boldsymbol v_i$ 为右奇异向量。
- $\xi_i$ 为奇异值。

进一步可以证明：

$$
\boldsymbol S^T\boldsymbol S\boldsymbol v_i
=
\boldsymbol S^T(\xi_i\boldsymbol u_i)
$$

$$
=
\xi_i\boldsymbol S^T\boldsymbol u_i
$$

$$
=
\xi_i^2\boldsymbol v_i
$$

即

$$
\boxed{
\boldsymbol S^T\boldsymbol S\boldsymbol v_i
=
\lambda_i\boldsymbol v_i
}
$$

因此两个方阵具有相同的非零特征值。

---

### 11.4 如何得到最终的 SVD 矩阵公式？

将所有非零奇异值对应的左奇异向量排列起来：

$$
\boldsymbol U=
\begin{bmatrix}
\boldsymbol u_1&
\boldsymbol u_2&
\cdots&
\boldsymbol u_q
\end{bmatrix}
$$

右奇异向量：

$$
\boldsymbol V=
\begin{bmatrix}
\boldsymbol v_1&
\boldsymbol v_2&
\cdots&
\boldsymbol v_q
\end{bmatrix}
$$

这里 $q$ 为快照矩阵的秩，即独立响应方向的个数。

定义对角矩阵

$$
\boldsymbol\Sigma=
\begin{bmatrix}
\xi_1&0&\cdots&0\\
0&\xi_2&\cdots&0\\
\vdots&\vdots&\ddots&\vdots\\
0&0&\cdots&\xi_q
\end{bmatrix}
$$

根据刚才得到的

$$
\boldsymbol S^T\boldsymbol u_i
=
\xi_i\boldsymbol v_i
$$

可以同时写成

$$
\boldsymbol S^T\boldsymbol U=
\boldsymbol V\boldsymbol\Sigma
$$

两边转置：

$$
\boldsymbol U^T\boldsymbol S=
\boldsymbol\Sigma\boldsymbol V^T
$$

两边左乘 $\boldsymbol U$：

$$
\boldsymbol U\boldsymbol U^T\boldsymbol S
=
\boldsymbol U\boldsymbol\Sigma\boldsymbol V^T
$$

由于 $\boldsymbol U$ 包含了快照矩阵中所有独立的空间方向，因此每一个快照都可以由它完整表示：

$$
\boldsymbol U\boldsymbol U^T\boldsymbol S
=
\boldsymbol S
$$

最终得到

$$
\boxed{
\boldsymbol S=
\boldsymbol U
\boldsymbol\Sigma
\boldsymbol V^T
}
$$

这就是奇异值分解。

---

## 第十二章 完整手算一次 SVD

现在我们把之前计算过的所有结果连接起来。

原始快照矩阵：

$$
\boldsymbol S=
\begin{bmatrix}
3&2&1\\
1&2&3
\end{bmatrix}
$$

### 12.1 第一步，计算左奇异向量矩阵 U

之前已经得到：

$$
\boldsymbol u_1=
\frac1{\sqrt2}
\begin{bmatrix}
1\\1
\end{bmatrix}
$$

$$
\boldsymbol u_2=
\frac1{\sqrt2}
\begin{bmatrix}
1\\-1
\end{bmatrix}
$$

因此

$$
\boxed{
\boldsymbol U=
\frac1{\sqrt2}
\begin{bmatrix}
1&1\\
1&-1
\end{bmatrix}
}
$$

在论文的 NI-RB 中，这个矩阵的列向量就是 POD 基函数。

---

### 12.2 第二步，计算奇异值矩阵

已知特征值：

$$
\lambda_1=24
$$

$$
\lambda_2=4
$$

奇异值为

$$
\xi_1=\sqrt{24}=2\sqrt6
$$

$$
\xi_2=\sqrt4=2
$$

所以

$$
\boxed{
\boldsymbol\Sigma=
\begin{bmatrix}
2\sqrt6&0\\
0&2
\end{bmatrix}
}
$$

---

### 12.3 第三步，计算第一个右奇异向量

使用之前推导的公式：

$$
\boldsymbol v_1=
\frac{\boldsymbol S^T\boldsymbol u_1}{\xi_1}
$$

代入：

$$
\boldsymbol v_1=
\frac1{2\sqrt6}
\begin{bmatrix}
3&1\\
2&2\\
1&3
\end{bmatrix}
\frac1{\sqrt2}
\begin{bmatrix}
1\\1
\end{bmatrix}
$$

矩阵相乘：

$$
=
\frac1{2\sqrt{12}}
\begin{bmatrix}
4\\4\\4
\end{bmatrix}
$$

由于

$$
2\sqrt{12}=4\sqrt3
$$

所以

$$
\boxed{
\boldsymbol v_1=
\frac1{\sqrt3}
\begin{bmatrix}
1\\1\\1
\end{bmatrix}
}
$$

---

### 12.4 第四步，计算第二个右奇异向量

$$
\boldsymbol v_2=
\frac{\boldsymbol S^T\boldsymbol u_2}{\xi_2}
$$

代入：

$$
=
\frac1{2\sqrt2}
\begin{bmatrix}
3&1\\
2&2\\
1&3
\end{bmatrix}
\begin{bmatrix}
1\\-1
\end{bmatrix}
$$

得到

$$
=
\frac1{2\sqrt2}
\begin{bmatrix}
2\\0\\-2
\end{bmatrix}
$$

因此

$$
\boxed{
\boldsymbol v_2=
\frac1{\sqrt2}
\begin{bmatrix}
1\\0\\-1
\end{bmatrix}
}
$$

最终

$$
\boldsymbol V^T=
\begin{bmatrix}
\frac1{\sqrt3}&\frac1{\sqrt3}&\frac1{\sqrt3}\\\[5pt]
\frac1{\sqrt2}&0&-\frac1{\sqrt2}
\end{bmatrix}
$$

---

### 12.5 完整的 SVD 分解结果

现在得到

$$
\boxed{
\begin{aligned}
\begin{bmatrix}
3&2&1\\
1&2&3
\end{bmatrix}
={}&
\underbrace{
\frac1{\sqrt2}
\begin{bmatrix}
1&1\\
1&-1
\end{bmatrix}
}_{\boldsymbol U}\\\[6pt]
&\times
\underbrace{
\begin{bmatrix}
2\sqrt6&0\\
0&2
\end{bmatrix}
}_{\boldsymbol\Sigma}\\\[6pt]
&\times
\underbrace{
\begin{bmatrix}
\frac1{\sqrt3}&\frac1{\sqrt3}&\frac1{\sqrt3}\\\[4pt]
\frac1{\sqrt2}&0&-\frac1{\sqrt2}
\end{bmatrix}
}_{\boldsymbol V^T}
\end{aligned}
}
$$

到这里，我们已经没有借助任何 NumPy 程序，完整手算了一次奇异值分解。

---

## 第十三章 SVD 为什么可以实现降阶？

这是将前面的数学知识应用于论文的关键。

### 13.1 将 SVD 写成多个矩阵之和

SVD 公式为

$$
\boldsymbol S=
\boldsymbol U\boldsymbol\Sigma\boldsymbol V^T
$$

对于当前两个非零奇异值的情况：

$$
\boldsymbol S=
\begin{bmatrix}
\boldsymbol u_1&\boldsymbol u_2
\end{bmatrix}
\begin{bmatrix}
\xi_1&0\\
0&\xi_2
\end{bmatrix}
\begin{bmatrix}
\boldsymbol v_1^T\\
\boldsymbol v_2^T
\end{bmatrix}
$$

先进行前两个矩阵乘法：

$$
=
\begin{bmatrix}
\xi_1\boldsymbol u_1&
\xi_2\boldsymbol u_2
\end{bmatrix}
\begin{bmatrix}
\boldsymbol v_1^T\\
\boldsymbol v_2^T
\end{bmatrix}
$$

继续相乘：

$$
\boxed{
\boldsymbol S=
\xi_1\boldsymbol u_1\boldsymbol v_1^T
+
\xi_2\boldsymbol u_2\boldsymbol v_2^T
}
$$

这意味着原始复杂快照矩阵可以拆分成多个简单空间模式的叠加。

---

### 13.2 计算第一模态代表的响应

第一模态矩阵：

$$
\boldsymbol S^{[1]}
=
\xi_1\boldsymbol u_1\boldsymbol v_1^T
$$

代入：

$$
=
2\sqrt6
\frac1{\sqrt2}
\begin{bmatrix}
1\\1
\end{bmatrix}
\frac1{\sqrt3}
\begin{bmatrix}
1&1&1
\end{bmatrix}
$$

常数部分：

$$
\frac{2\sqrt6}{\sqrt2\sqrt3}=2
$$

所以

$$
\boldsymbol S^{[1]}
=
2
\begin{bmatrix}
1\\1
\end{bmatrix}
\begin{bmatrix}
1&1&1
\end{bmatrix}
$$

最终得到

$$
\boxed{
\boldsymbol S^{[1]}=
\begin{bmatrix}
2&2&2\\
2&2&2
\end{bmatrix}
}
$$

它提取了整体共同响应。

---

### 13.3 计算第二模态代表的响应

第二模态矩阵：

$$
\boldsymbol S^{[2]}
=
\xi_2\boldsymbol u_2\boldsymbol v_2^T
$$

代入：

$$
=
2
\frac1{\sqrt2}
\begin{bmatrix}
1\\-1
\end{bmatrix}
\frac1{\sqrt2}
\begin{bmatrix}
1&0&-1
\end{bmatrix}
$$

得到

$$
\boxed{
\boldsymbol S^{[2]}=
\begin{bmatrix}
1&0&-1\\
-1&0&1
\end{bmatrix}
}
$$

该模态提取了不同地下模型导致的测点响应差异。

---

### 13.4 将两个模态重新叠加

$$
\boldsymbol S=
\boldsymbol S^{[1]}+
\boldsymbol S^{[2]}
$$

也就是

$$
\boxed{
\begin{bmatrix}
3&2&1\\
1&2&3
\end{bmatrix}
=
\underbrace{
\begin{bmatrix}
2&2&2\\
2&2&2
\end{bmatrix}
}_{\text{共同响应}}
+
\underbrace{
\begin{bmatrix}
1&0&-1\\
-1&0&1
\end{bmatrix}
}_{\text{差异响应}}
}
$$

这是本阶段最值得仔细观察的一个公式。

原来复杂的响应矩阵经过 SVD 后，被分解成若干个具有不同空间特征、不同贡献程度的模态。

如果后面某些模态贡献特别小，就可以将它们舍弃。

这种操作就称为截断奇异值分解（Truncated SVD）。

---

## 第十四章 论文式（1）中的误差容差如何理解？

原论文使用 POD 容差

$$
\varepsilon=10^{-4}
$$

确定保留多少个基函数。

现在我们来完整推导它的数学来源。

### 14.1 什么是矩阵的 Frobenius 范数？

之前我们定义了向量二范数：

$$
\|\boldsymbol x\|_2^2
=
\sum_i x_i^2
$$

对于矩阵，将所有元素平方后求和：

$$
\boxed{
\|\boldsymbol S\|_F^2
=
\sum_i\sum_j S_{ij}^2
}
$$

这就是矩阵 Frobenius 范数的平方。

对于我们的快照：

$$
\boldsymbol S=
\begin{bmatrix}
3&2&1\\
1&2&3
\end{bmatrix}
$$

所以

$$
\|\boldsymbol S\|_F^2
=
3^2+2^2+1^2+
1^2+2^2+3^2
$$

得到

$$
\boxed{
\|\boldsymbol S\|_F^2=28
}
$$

再看看之前的奇异值：

$$
\xi_1=2\sqrt6
$$

$$
\xi_2=2
$$

平方之后相加：

$$
\xi_1^2+\xi_2^2=24+4=28
$$

为什么恰好相等？

---

### 14.2 为什么总平方能量等于所有奇异值的平方和？

前面我们证明了

$$
\lambda_i=
\sum_{j=1}^{N}
(\boldsymbol u_i^T\boldsymbol s_j)^2
$$

以及

$$
\lambda_i=\xi_i^2
$$

对于一个快照，如果使用全部基函数：

$$
\boldsymbol s_j
=
a_{1j}\boldsymbol u_1+
a_{2j}\boldsymbol u_2+
\cdots+
a_{qj}\boldsymbol u_q
$$

由于各个基函数互相正交，利用勾股定理：

$$
\|\boldsymbol s_j\|^2
=
a_{1j}^2+
a_{2j}^2+
\cdots+
a_{qj}^2
$$

将所有快照相加：

$$
\|\boldsymbol S\|_F^2
=
\sum_{j=1}^{N}
\sum_{i=1}^{q}
a_{ij}^2
$$

交换求和顺序：

$$
=
\sum_{i=1}^{q}
\sum_{j=1}^{N}
a_{ij}^2
$$

而每个模态的系数平方和正好等于对应特征值：

$$
\sum_{j=1}^{N}a_{ij}^2=\lambda_i
$$

因此

$$
\|\boldsymbol S\|_F^2
=
\sum_{i=1}^{q}\lambda_i
$$

最终：

$$
\boxed{
\|\boldsymbol S\|_F^2
=
\sum_{i=1}^{q}\xi_i^2
}
$$

这就是论文使用奇异值平方进行能量统计的理论依据。

---

### 14.3 只保留前 $r$ 个基函数会损失多少信息？

完整快照矩阵可以表示为

$$
\boldsymbol S=
\sum_{i=1}^{q}
\xi_i\boldsymbol u_i\boldsymbol v_i^T
$$

假设只保留前 $r$ 个模态：

$$
\boxed{
\boldsymbol S_r=
\sum_{i=1}^{r}
\xi_i\boldsymbol u_i\boldsymbol v_i^T
}
$$

那么误差矩阵为

$$
\boldsymbol S-\boldsymbol S_r
=
\sum_{i=r+1}^{q}
\xi_i\boldsymbol u_i\boldsymbol v_i^T
$$

由于这些模态互相正交，因此损失的平方能量为

$$
\boxed{
\|\boldsymbol S-\boldsymbol S_r\|_F^2
=
\sum_{i=r+1}^{q}\xi_i^2
}
$$

相对平方误差为

$$
\boxed{
\varepsilon_r=
\frac{
\|\boldsymbol S-\boldsymbol S_r\|_F^2
}{
\|\boldsymbol S\|_F^2
}
=
\frac{
\sum_{i=r+1}^{q}\xi_i^2
}{
\sum_{i=1}^{q}\xi_i^2
}
}
$$

也可以写成

$$
\boxed{
\varepsilon_r=
1-
\frac{
\sum_{i=1}^{r}\xi_i^2
}{
\sum_{i=1}^{q}\xi_i^2
}
}
$$

这就是最常见的 POD 平方能量截断准则。

---

### 14.4 对我们的例子进行误差计算

如果只保留第一个模态：

$$
\boldsymbol S_1=
\begin{bmatrix}
2&2&2\\
2&2&2
\end{bmatrix}
$$

误差为

$$
\boldsymbol S-\boldsymbol S_1=
\begin{bmatrix}
1&0&-1\\
-1&0&1
\end{bmatrix}
$$

误差平方和：

$$
\|\boldsymbol S-\boldsymbol S_1\|_F^2
=
1+0+1+1+0+1=4
$$

相对平方误差：

$$
\varepsilon_1=
\frac4{28}=14.29\%
$$

保留平方能量：

$$
1-\varepsilon_1=85.71\%
$$

相对 Frobenius 范数误差为

$$
\frac{
\|\boldsymbol S-\boldsymbol S_1\|_F
}{
\|\boldsymbol S\|_F
}
=
\sqrt{\frac4{28}}
$$

即

$$
\boxed{37.80\%}
$$

注意 14.29% 与 37.80% 是两个不同的误差定义。

如果采用论文中的 $10^{-4}$ 作为舍弃平方能量比例容差，本示例必须保留两个基函数才能满足要求。

---

### 14.5 原论文式（1）需要注意的问题

[原论文式（1）](https://academic.oup.com/gji/article/242/1/ggaf166/8129699)网页中显示为

$$
\frac{\sum_{i=1}^{r}\xi_i^2}
{\sum_{i=1}^{N}\xi_i^2}
\leq\varepsilon
$$

但按照我们刚才的完整推导，左边代表的是已经保留的平方能量。

随着 $r$ 增加，这个比例会越来越大。

因此，按照标准 POD 舍弃能量判据，应当使用

$$
\boxed{
1-
\frac{\sum_{i=1}^{r}\xi_i^2}
{\sum_{i=1}^{q}\xi_i^2}
\leq\varepsilon
}
$$

或者

$$
\boxed{
\frac{\sum_{i=1}^{r}\xi_i^2}
{\sum_{i=1}^{q}\xi_i^2}
\geq1-\varepsilon
}
$$

原文公式与其文字描述的选基规律存在不一致，可能是公式表达或排版问题。作者程序实际采用的容差定义仍需要结合公开代码进一步核实。

---

## 第十五章 论文为什么只需要 4～6 个基函数？

现在我们假设有一个更接近实际研究规模的快照矩阵：

$$
\boldsymbol S\in\mathbb R^{100\times150}
$$

经过 SVD 后，假设得到以下奇异值。

以下数值用于教学分析。

| 模态 | 奇异值 $\xi_i$ | 平方能量 $\xi_i^2$ |
|---|---:|---:|
| 1 | 100 | 10000 |
| 2 | 30 | 900 |
| 3 | 10 | 100 |
| 4 | 3 | 9 |
| 5 | 0.5 | 0.25 |
| 6 | 0.1 | 0.01 |
| 7 | 0.01 | 0.0001 |

总平方能量为

$$
E_{\mathrm{total}}=11009.2601
$$

如果保留前三个基函数：

$$
E_3=11000
$$

舍弃能量比例：

$$
\varepsilon_3=
\frac{9.2601}{11009.2601}
\approx8.41\times10^{-4}
$$

还没有满足

$$
10^{-4}
$$

如果保留前四个基函数：

$$
E_4=11009
$$

则

$$
\varepsilon_4=
\frac{0.2601}{11009.2601}
\approx2.36\times10^{-5}
$$

已经满足要求。

因此选择

$$
\boxed{r=4}
$$

用数值表示降阶过程：

$$
\underbrace{
\boldsymbol S
}_{100\times150}
\approx
\underbrace{
\boldsymbol U_r
}_{100\times4}
\underbrace{
\boldsymbol\Sigma_r
}_{4\times4}
\underbrace{
\boldsymbol V_r^T
}_{4\times150}
$$

这意味着每一组由 100 个测点组成的响应，都可以通过四个系数来近似表示。

原论文在 1 Hz 条件下实际报告的基函数数量为：

| 代理模型 | POD 基函数数量 |
|---|---:|
| TE 模式视电阻率 | 4 |
| TE 模式相位 | 6 |
| TM 模式视电阻率 | 4 |
| TM 模式相位 | 6 |
| 复阻抗算例 | 4 个复数基函数 |

来源为[原论文 Table 2 及复阻抗建模部分](https://academic.oup.com/gji/article/242/1/ggaf166/8129699)。

这说明论文研究的固定几何结构、低维电性参数模型所生成的 MT 响应具有明显的低秩特性。

---

## 第十六章 一个非常容易忽略的问题：快照为什么需要中心化？

这一节对你以后自己复现 NI-RB 非常重要。

刚才的快照矩阵：

$$
\boldsymbol S=
\begin{bmatrix}
3&2&1\\
1&2&3
\end{bmatrix}
$$

第一个基函数提取的是：

$$
\begin{bmatrix}
2&2&2\\
2&2&2
\end{bmatrix}
$$

第二个基函数提取的是：

$$
\begin{bmatrix}
1&0&-1\\
-1&0&1
\end{bmatrix}
$$

假设我们关心的是地下模型发生变化时，地表响应究竟如何变化。

那么三个地下模型共有的背景响应其实可以提前去掉。

### 16.1 计算所有快照的平均值

第一个测点的平均响应：

$$
\overline{s}_1=
\frac{3+2+1}{3}=2
$$

第二个测点的平均响应：

$$
\overline{s}_2=
\frac{1+2+3}{3}=2
$$

因此平均快照为

$$
\boxed{
\overline{\boldsymbol s}=
\begin{bmatrix}
2\\2
\end{bmatrix}
}
$$

---

### 16.2 从每一个快照减去平均快照

$$
\boldsymbol s'_j=
\boldsymbol s_j-
\overline{\boldsymbol s}
$$

因此

$$
\boldsymbol S'=
\begin{bmatrix}
3-2&2-2&1-2\\
1-2&2-2&3-2
\end{bmatrix}
$$

得到

$$
\boxed{
\boldsymbol S'=
\begin{bmatrix}
1&0&-1\\
-1&0&1
\end{bmatrix}
}
$$

此时可以直接发现：

$$
\boldsymbol S'=
\begin{bmatrix}
1\\-1
\end{bmatrix}
\begin{bmatrix}
1&0&-1
\end{bmatrix}
$$

这个矩阵只需要一个独立基函数就可以完整表示。

所以

$$
\boxed{
\boldsymbol s_j=
\overline{\boldsymbol s}
+
a_j\boldsymbol\psi
}
$$

其中

$$
\boldsymbol\psi=
\frac1{\sqrt2}
\begin{bmatrix}
1\\-1
\end{bmatrix}
$$

三个系数分别为

$$
a_1=\sqrt2
$$

$$
a_2=0
$$

$$
a_3=-\sqrt2
$$

结果对比：

| 处理方式 | 所需基函数 | 重构误差 |
|---|---:|---:|
| 不中心化，保留一个模态 | 1 | 37.80% 相对范数误差 |
| 不中心化，保留两个模态 | 2 | 0 |
| 中心化，保存均值并保留一个模态 | 1 | 0 |

为什么中心化之后会有这么大的区别？

因为我们提前将所有模型共同具有的背景响应单独保存了，POD 只需要学习随地下模型参数变化而产生的响应差异。

对于实际大地电磁正演，我建议特别关注以下三种数据处理方式的区别：

$$
\boldsymbol S
$$

$$
\boldsymbol S-\overline{\boldsymbol s}\boldsymbol 1^T
$$

$$
\log_{10}\boldsymbol\rho_a-
\overline{\log_{10}\boldsymbol\rho_a}\boldsymbol 1^T
$$

它们可能产生完全不同的奇异值衰减规律和基函数空间形态。

这是基于论文方法的进一步分析。具体复现时，仍应以作者采用的数据缩放流程为依据。

---

## 第十七章 正式得到论文中的约化基系数矩阵

这一步将 POD 和机器学习联系起来。

### 17.1 将 SVD 写成两个矩阵相乘

前面得到

$$
\boldsymbol S
\approx
\boldsymbol U_r
\boldsymbol\Sigma_r
\boldsymbol V_r^T
$$

定义

$$
\boxed{
\boldsymbol\Psi_r=\boldsymbol U_r
}
$$

再定义

$$
\boxed{
\boldsymbol A_r=
\boldsymbol\Sigma_r\boldsymbol V_r^T
}
$$

于是

$$
\boxed{
\boldsymbol S\approx
\boldsymbol\Psi_r\boldsymbol A_r
}
$$

这里的 $\boldsymbol A_r$ 表示快照的约化系数矩阵，与上一阶段有限元系统矩阵 $\boldsymbol A$ 含义不同。

为了避免混淆，后面也可以将约化系数矩阵记为 $\boldsymbol C_{\mathrm{rb}}$。

---

### 17.2 为什么系数矩阵等于基函数转置乘快照？

根据投影关系：

$$
\boldsymbol S=
\boldsymbol\Psi_r\boldsymbol A_r+
\boldsymbol E_r
$$

其中

$$
\boldsymbol E_r
$$

是被舍弃模态产生的残差矩阵。

在等式两边左乘

$$
\boldsymbol\Psi_r^T
$$

得到

$$
\boldsymbol\Psi_r^T\boldsymbol S=
\boldsymbol\Psi_r^T\boldsymbol\Psi_r\boldsymbol A_r+
\boldsymbol\Psi_r^T\boldsymbol E_r
$$

由于基函数正交归一化：

$$
\boldsymbol\Psi_r^T\boldsymbol\Psi_r=
\boldsymbol I
$$

由于投影残差与保留基函数正交：

$$
\boldsymbol\Psi_r^T\boldsymbol E_r=0
$$

所以

$$
\boldsymbol\Psi_r^T\boldsymbol S=
\boldsymbol I\boldsymbol A_r
$$

最终

$$
\boxed{
\boldsymbol A_r=
\boldsymbol\Psi_r^T\boldsymbol S
}
$$

这就是 NI-RB 离线训练阶段用来生成机器学习训练标签的关键公式。

---

### 17.3 手算我们例子中的约化基系数矩阵

为了完整展示两个模式，这里使用未中心化快照并保留两个基函数。

$$
\boldsymbol\Psi=
\frac1{\sqrt2}
\begin{bmatrix}
1&1\\
1&-1
\end{bmatrix}
$$

原始快照：

$$
\boldsymbol S=
\begin{bmatrix}
3&2&1\\
1&2&3
\end{bmatrix}
$$

所以

$$
\boldsymbol A=
\boldsymbol\Psi^T\boldsymbol S
$$

代入：

$$
=
\frac1{\sqrt2}
\begin{bmatrix}
1&1\\
1&-1
\end{bmatrix}
\begin{bmatrix}
3&2&1\\
1&2&3
\end{bmatrix}
$$

矩阵相乘：

$$
=
\frac1{\sqrt2}
\begin{bmatrix}
4&4&4\\
2&0&-2
\end{bmatrix}
$$

最终结果：

$$
\boxed{
\boldsymbol A=
\begin{bmatrix}
2\sqrt2&2\sqrt2&2\sqrt2\\
\sqrt2&0&-\sqrt2
\end{bmatrix}
}
$$

现在我们得到了下面这张非常重要的训练数据表：

| 地下模型 | 测点 P1 | 测点 P2 | 基函数系数 $a_1$ | 基函数系数 $a_2$ |
|---|---:|---:|---:|---:|
| A | 3 | 1 | $2\sqrt2$ | $\sqrt2$ |
| B | 2 | 2 | $2\sqrt2$ | 0 |
| C | 1 | 3 | $2\sqrt2$ | $-\sqrt2$ |

这张表已经能够直接用于机器学习。

---

## 第十八章 从 POD 过渡到论文的 NI-RB 核心公式

假设我们已经知道地下模型 A、B、C 的输入电导率参数：

$$
\boldsymbol\eta^{(1)}
=
\begin{bmatrix}
\sigma_{\mathrm{SR}}^{(1)}\\
\sigma_{\mathrm{CC}}^{(1)}\\
\sigma_{\mathrm{UZ}}^{(1)}\\
\sigma_{\mathrm{HS}}^{(1)}
\end{bmatrix}
$$

其对应的 POD 系数为

$$
\boldsymbol a^{(1)}
=
\begin{bmatrix}
2\sqrt2\\
\sqrt2
\end{bmatrix}
$$

那么就可以训练一个机器学习模型：

$$
\mathcal G_\theta:
\boldsymbol\eta^{(1)}
\rightarrow
\boldsymbol a^{(1)}
$$

推广到所有训练模型：

$$
\boxed{
\mathcal G_\theta:
\boldsymbol\eta^{(j)}
\rightarrow
\boldsymbol a^{(j)}
}
$$

训练结束后，对于一个全新的地下电性模型：

$$
\boldsymbol\eta_*
$$

机器学习模型预测出

$$
\widehat{\boldsymbol a}_*
=
\mathcal G_\theta(\boldsymbol\eta_*)
$$

假设预测结果为

$$
\widehat{\boldsymbol a}_*
=
\begin{bmatrix}
2\sqrt2\\
\frac1{\sqrt2}
\end{bmatrix}
$$

此时只需要进行一次简单矩阵乘法：

$$
\widehat{\boldsymbol s}_*
=
\boldsymbol\Psi
\widehat{\boldsymbol a}_*
$$

代入：

$$
=
\frac1{\sqrt2}
\begin{bmatrix}
1&1\\
1&-1
\end{bmatrix}
\begin{bmatrix}
2\sqrt2\\
\frac1{\sqrt2}
\end{bmatrix}
$$

第一行：

$$
\frac1{\sqrt2}
\left(
2\sqrt2+\frac1{\sqrt2}
\right)=2.5
$$

第二行：

$$
\frac1{\sqrt2}
\left(
2\sqrt2-\frac1{\sqrt2}
\right)=1.5
$$

最终预测结果：

$$
\boxed{
\widehat{\boldsymbol s}_*=
\begin{bmatrix}
2.5\\1.5
\end{bmatrix}
}
$$

此时无需重新进行有限元正演。

当然，这个预测结果是否足够准确，还需要用独立的高保真正演结果验证。

---

### 18.1 现在重新理解原论文式（2）

论文的核心公式为

$$
\boxed{
u_L(x;\boldsymbol\eta)=
\sum_{l=1}^{L}
u_{\mathrm{rb}}^{(l)}(\boldsymbol\eta)
\psi_l(x)
}
\tag{2}
$$

经过今天的所有推导，我们终于可以逐个理解其中的符号。

| 原论文符号 | 我们推导中的符号 | 具体含义 |
|---|---|---|
| $x$ | 测点位置 | 地表空间坐标 |
| $\boldsymbol\eta$ | $\boldsymbol m$ | 地下电性参数 |
| $L$ | $r$ | 保留的 POD 基函数数量 |
| $\psi_l(x)$ | $\boldsymbol u_l$ | 第 $l$ 个左奇异向量 |
| $u_{\mathrm{rb}}^{(l)}$ | $a_l$ | 第 $l$ 个基函数的权重系数 |
| $u_L$ | $\widehat{\boldsymbol s}$ | 降阶重构的正演响应 |

从矩阵角度，它就是

$$
\boxed{
\widehat{\boldsymbol s}
=
\boldsymbol\Psi_r
\widehat{\boldsymbol a}
}
$$

再考虑机器学习：

$$
\boxed{
\widehat{\boldsymbol s}(\boldsymbol\eta)
=
\boldsymbol\Psi_r
\mathcal G_\theta(\boldsymbol\eta)
}
$$

如果进行了均值中心化和标准化，还需要恢复原始物理量：

$$
\boxed{
\widehat{\boldsymbol d}(\boldsymbol\eta)
=
\overline{\boldsymbol d}
+
\boldsymbol D
\boldsymbol\Psi_r
\mathcal G_\theta(\boldsymbol\eta)
}
$$

其中 $\boldsymbol D$ 是相应的逆缩放矩阵。

这就是完整的 NI-RB 代理正演表达式。

---

## 第十九章 用 Python 验证今天所有手算结果

下面的代码逐步对应我们刚才推导的每一个公式。这里给出可复现的教学代码，未在本次对话中实际运行。

```python
import numpy as np

np.set_printoptions(precision=6, suppress=True)

## ==========================================
## 1. 构建正演快照矩阵
## ==========================================

S = np.array([
    [3.0, 2.0, 1.0],
    [1.0, 2.0, 3.0]
])

print("原始快照矩阵 S")
print(S)

## ==========================================
## 2. 构建快照相关矩阵
## C = S @ S.T
## ==========================================

C = S @ S.T

print("相关矩阵 C")
print(C)

## ==========================================
## 3. 求解特征值与特征向量
## ==========================================

eigenvalues, eigenvectors = np.linalg.eigh(C)

## 按照特征值从大到小排序
idx = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

print("特征值")
print(eigenvalues)

print("特征向量")
print(eigenvectors)

## ==========================================
## 4. 奇异值分解
## ==========================================

U, singular_values, Vt = np.linalg.svd(
    S,
    full_matrices=False
)

print("左奇异向量 U")
print(U)

print("奇异值")
print(singular_values)

print("右奇异向量转置 Vt")
print(Vt)

## ==========================================
## 5. 验证奇异值平方等于特征值
## ==========================================

print("奇异值平方")
print(singular_values ** 2)

assert np.allclose(
    singular_values ** 2,
    eigenvalues
)

## ==========================================
## 6. 验证正交归一性
## ==========================================

print("U.T @ U")
print(U.T @ U)

## ==========================================
## 7. 计算每个 POD 模态的能量贡献
## ==========================================

energy = singular_values ** 2

energy_ratio = energy / np.sum(energy)

cumulative_energy = np.cumsum(energy_ratio)

print("每个模态能量贡献比例")
print(energy_ratio)

print("累计能量比例")
print(cumulative_energy)

## ==========================================
## 8. 保留第一个基函数
## ==========================================

r = 1

Psi = U[:, :r]

print("约化基函数")
print(Psi)

## ==========================================
## 9. 投影计算约化基系数
## ==========================================

A = Psi.T @ S

print("约化基系数矩阵")
print(A)

## ==========================================
## 10. 重构快照矩阵
## ==========================================

S_reconstruction = Psi @ A

print("重构快照")
print(S_reconstruction)

## ==========================================
## 11. 计算截断误差
## ==========================================

error = S - S_reconstruction

relative_error = (
    np.linalg.norm(error, "fro")
    / np.linalg.norm(S, "fro")
)

print("相对范数误差")
print(relative_error)

print("相对平方误差")
print(relative_error ** 2)

## ==========================================
## 12. 验证 POD 误差公式
## ==========================================

truncation_error = (
    np.sum(singular_values[r:] ** 2)
    / np.sum(singular_values ** 2)
)

assert np.allclose(
    relative_error ** 2,
    truncation_error
)

## ==========================================
## 13. 对快照进行中心化
## ==========================================

S_mean = np.mean(S, axis=1, keepdims=True)

S_centered = S - S_mean

Uc, sc, Vtc = np.linalg.svd(
    S_centered,
    full_matrices=False
)

Psi_c = Uc[:, :1]

A_c = Psi_c.T @ S_centered

S_recovered = S_mean + Psi_c @ A_c

print("中心化后的重构结果")
print(S_recovered)

assert np.allclose(S, S_recovered)
```

理论上应得到的关键结果为：

| 计算项目 | 结果 |
|---|---|
| 特征值 | $24,\ 4$ |
| 奇异值 | $4.898979,\ 2$ |
| 第一模态平方能量占比 | 85.7143% |
| 第二模态平方能量占比 | 14.2857% |
| 保留一个基函数的相对范数误差 | 37.7964% |
| 中心化后快照矩阵的秩 | 1 |
| 中心化后保留一个基函数的理论重构误差 | 0 |

Python 计算得到的奇异向量可能与手算结果整体相差一个负号，这是正常现象。基函数和对应系数同时变号，不会改变重构结果。

---

## 第二十章 本阶段最重要的总结

把今天推导的所有公式浓缩到一起：

#### 第一步，通过有限元正演获得快照

$$
\boxed{
\boldsymbol S=
[\boldsymbol s_1,\ldots,\boldsymbol s_N]
}
$$

#### 第二步，建立最优低维空间的数学问题

$$
\boxed{
\min_{\boldsymbol\Psi_r^T\boldsymbol\Psi_r=\boldsymbol I}
\|\boldsymbol S-
\boldsymbol\Psi_r\boldsymbol\Psi_r^T
\boldsymbol S\|_F^2
}
$$

#### 第三步，将最小重构误差转换为最大投影能量问题

$$
\boxed{
\max_{\boldsymbol\psi^T\boldsymbol\psi=1}
\boldsymbol\psi^T
\boldsymbol S\boldsymbol S^T
\boldsymbol\psi
}
$$

#### 第四步，通过拉格朗日乘子得到特征值方程

$$
\boxed{
\boldsymbol S\boldsymbol S^T\boldsymbol\psi_i
=
\lambda_i\boldsymbol\psi_i
}
$$

#### 第五步，通过 SVD 得到 POD 基函数

$$
\boxed{
\boldsymbol S=
\boldsymbol U
\boldsymbol\Sigma
\boldsymbol V^T
}
$$

$$
\boxed{
\boldsymbol\Psi_r=\boldsymbol U[:,1:r]
}
$$

这里数学下标表示取前 $r$ 列。在 Python 中对应 `U[:, :r]`。

#### 第六步，利用奇异值确定保留模态数量

$$
\boxed{
\frac{
\sum_{i=r+1}^{q}\xi_i^2
}{
\sum_{i=1}^{q}\xi_i^2
}
\leq\varepsilon
}
$$

#### 第七步，得到机器学习训练标签

$$
\boxed{
\boldsymbol A_r=
\boldsymbol\Psi_r^T\boldsymbol S
}
$$

#### 第八步，利用机器学习预测系数并重构响应

$$
\boxed{
\widehat{\boldsymbol d}
=
\overline{\boldsymbol d}
+
\boldsymbol D
\boldsymbol\Psi_r
\mathcal G_\theta(\boldsymbol m)
}
$$

---

## 下一阶段我们将学习什么？

目前，我们已经完成了这篇论文三个核心理论模块中的前两个。

| 阶段 | 主要数学内容 | 当前进度 |
|---|---|---|
| 第一阶段 | Maxwell 方程、弱形式、有限元矩阵 | 已讲解 |
| 第二阶段 | 正交投影、POD、特征值、SVD | 已讲解 |
| 第三阶段 | 高斯过程回归 GPR | 下一阶段 |
| 第四阶段 | 复阻抗的复数 POD 与实数映射 | 后续 |
| 第五阶段 | Sobol 全局灵敏度分析 | 后续 |
| 第六阶段 | NI-RB 解析 Jacobian 与 MT 反演 | 扩展研究 |

第三阶段将重点解决这样一个问题：

假设我们已经通过 150 次大地电磁有限元正演获得了 150 组地下模型参数：

$$
\boldsymbol X=
\begin{bmatrix}
\sigma_{11}&\sigma_{12}&\sigma_{13}&\sigma_{14}\\
\sigma_{21}&\sigma_{22}&\sigma_{23}&\sigma_{24}\\
\vdots&\vdots&\vdots&\vdots\\
\sigma_{150,1}&\sigma_{150,2}&\sigma_{150,3}&\sigma_{150,4}
\end{bmatrix}
$$

通过本阶段的 POD 获得了 150 组约化基系数：

$$
\boldsymbol Y=
\begin{bmatrix}
a_{11}&a_{12}&a_{13}&a_{14}\\
a_{21}&a_{22}&a_{23}&a_{24}\\
\vdots&\vdots&\vdots&\vdots\\
a_{150,1}&a_{150,2}&a_{150,3}&a_{150,4}
\end{bmatrix}
$$

现在给定第 151 个全新的地下电导率模型，如何在不进行有限元正演的情况下，预测它对应的四个 POD 系数？

这就涉及论文采用的**高斯过程回归（Gaussian Process Regression，GPR）**。

下一阶段需要从概率密度、正态分布、均值、方差、协方差、联合高斯分布、条件概率和贝叶斯公式开始，逐步推导出：

$$
\boxed{
\widehat a_l(\boldsymbol\eta_*)
=
\boldsymbol k_*^T
(\boldsymbol K+\sigma_n^2\boldsymbol I)^{-1}
\boldsymbol y_l
}
$$

这个公式将真正解释为什么论文只需要少量高精度物理正演样本，就能够预测新的地下电性模型所对应的大地电磁响应。


> **我的提问**：请你将剩下的四个阶段讲完


好，接下来我们把这篇论文剩余的四个阶段全部讲完。仍然延续前两次的方式，从基础数学知识出发，逐步推导每一个重要公式，并通过具体数字进行计算。

为了方便你后续学习和复现，我还将本次讲解中的数值算例整理成了 Python 程序和 Jupyter Notebook，已经运行并通过数值验证。

- [Jupyter Notebook 完整教学算例（含运行结果）](C:/Users/hyj/Documents/Codex/2026-07-09/new-chat/outputs/ni_rb_lessons.ipynb)
- [Python 完整教学代码（中文注释）](C:/Users/hyj/Documents/Codex/2026-07-09/new-chat/outputs/ni_rb_lessons.py)

两个文件只依赖 NumPy，采用人工构造的教学数据，方便逐行理解数学公式，尚未调用 GoFEM 复现论文实验。

---

## 整篇论文的数学知识体系

我们先回顾一下目前的学习进度。

| 阶段 | 主要内容 | 核心数学理论 |
|---|---|---|
| 第一阶段 | Maxwell 方程与有限元正演 | 偏微分方程、弱形式、有限元 |
| 第二阶段 | POD 提取约化基 | 正交投影、特征值、SVD |
| **第三阶段** | **高斯过程回归 GPR** | **概率论、贝叶斯理论、核函数** |
| **第四阶段** | **复阻抗降阶** | **复数内积、复数 SVD、实矩阵映射** |
| **第五阶段** | **Sobol 全局灵敏度分析** | **方差分解、条件期望、蒙特卡洛采样** |
| **第六阶段** | **NI-RB 快速反演** | **矩阵求导、Jacobian、Gauss–Newton** |

其中第三、第四、第五阶段是围绕[原论文](https://academic.oup.com/gji/article/242/1/ggaf166/8129699)展开的详细数学推导，第六阶段是进一步面向大地电磁反演的研究扩展，原论文没有完成这一部分的反演实验。

---

## 第三阶段：高斯过程回归 GPR 的完整数学推导

### 第一章 为什么 POD 之后还需要机器学习？

上一阶段，我们已经获得了快照矩阵：

$$
\boldsymbol S=
\begin{bmatrix}
3&2&1\\
1&2&3
\end{bmatrix}
$$

三个地下模型分别对应三次大地电磁正演。

经过均值中心化：

$$
\overline{\boldsymbol s}
=
\begin{bmatrix}
2\\2
\end{bmatrix}
$$

得到

$$
\boldsymbol S'=
\begin{bmatrix}
1&0&-1\\
-1&0&1
\end{bmatrix}
$$

通过 POD 提取出一个基函数：

$$
\boldsymbol\psi=
\frac1{\sqrt2}
\begin{bmatrix}
1\\-1
\end{bmatrix}
$$

相应的基函数系数为：

$$
\boldsymbol A=
\begin{bmatrix}
\sqrt2&0&-\sqrt2
\end{bmatrix}
$$

所以所有正演结果都可以表示为

$$
\boxed{
\boldsymbol s(\boldsymbol m)=
\overline{\boldsymbol s}
+
\boldsymbol\psi a(\boldsymbol m)
}
$$

现在为方便手算，假设地下只有一个变化的标准化电性参数 $x$。

这里 $x$ 代表模型参数，不代表地表测点位置；标准化之后允许出现负值。

| 地下模型 | 输入参数 $x$ | 测点 P1 | 测点 P2 | POD 系数 $a$ |
|---|---:|---:|---:|---:|
| A | -1 | 3 | 1 | $\sqrt2$ |
| B | 0 | 2 | 2 | 0 |
| C | 1 | 1 | 3 | $-\sqrt2$ |
| D | 0.5 | ？ | ？ | ？ |

现在的问题是，给定一个新的地下模型：

$$
x_*=0.5
$$

应该如何预测它的 POD 系数？

如果获得了这个系数：

$$
a_*=a(0.5)
$$

那么立刻可以进行正演响应重构：

$$
\widehat{\boldsymbol s}_*=
\begin{bmatrix}
2\\2
\end{bmatrix}
+
\frac1{\sqrt2}
\begin{bmatrix}
1\\-1
\end{bmatrix}
a_*
$$

所以，整个大地电磁快速正演问题已经转换为一个函数拟合问题：

$$
\boxed{
x\longrightarrow a(x)
}
$$

论文主要采用高斯过程回归 Gaussian Process Regression，简称 GPR，完成这一映射。

---

## 第二章 从最基础的概率论开始

### 2.1 什么是随机变量？

假设我们有一个函数：

$$
y=f(x)
$$

例如

$$
y=2x+1
$$

当

$$
x=3
$$

可以准确得到

$$
y=7
$$

但是在机器学习中，我们通常不知道真实函数 $f(x)$ 的具体表达式。

我们只知道几个训练数据：

$$
(-1,\sqrt2),\quad(0,0),\quad(1,-\sqrt2)
$$

那么对于

$$
x_*=0.5
$$

理论上可能存在许多条不同的函数曲线，都能够通过这三个训练点。

例如：

$$
f_1(x)=-\sqrt2x
$$

以及

$$
f_2(x)=-\sqrt2x+x(x-1)(x+1)
$$

这两个函数在三个训练点上的取值完全相同。

但在 $x=0.5$ 时：

$$
f_1(0.5)=-0.7071
$$

$$
f_2(0.5)=-1.0821
$$

说明只知道有限的训练数据，还不能唯一确定未知位置的函数值。

高斯过程回归采用概率论来描述这种不确定性。

对于未知位置 $x_*$，它会给出一个概率分布：

$$
p(a_*|\text{已有训练数据})
$$

通过这个分布可以同时获得：

- 最可能的预测水平。
- 预测的不确定程度。

这里的随机性主要描述我们对未知函数的认知不确定性。给定完整物理模型和边界条件后，有限元正演依然可以是确定性的。

---

### 2.2 什么是数学期望？

假设某个未知 POD 系数可能出现三个结果：

| 系数值 | 概率 |
|---:|---:|
| 1 | 0.2 |
| 2 | 0.5 |
| 3 | 0.3 |

那么数学期望就是按照概率计算加权平均值：

$$
\mathbb E[X]
=
1\times0.2+
2\times0.5+
3\times0.3
$$

得到：

$$
\boxed{\mathbb E[X]=2.1}
$$

一般形式为

$$
\boxed{
\mu=\mathbb E[X]=\sum_i x_ip_i
}
$$

对于连续随机变量，求和变成积分：

$$
\boxed{
\mu=\int_{-\infty}^{+\infty}
xp(x)\,dx
}
$$

其中：

- $p(x)$ 为概率密度函数。
- $\mu$ 为均值。

数学期望描述的是随机变量的平均水平。

---

### 2.3 什么是方差？

假设现在有两组数据。

第一组：

$$
[9,10,11]
$$

第二组：

$$
[1,10,19]
$$

它们的均值都是

$$
\mu=10
$$

但是第二组数据明显更加分散。

因此需要一个数学量来描述数据围绕平均值的波动程度。

定义方差：

$$
\boxed{
\operatorname{Var}(X)
=
\mathbb E[(X-\mu)^2]
}
$$

对于等概率的第一组数据：

$$
\operatorname{Var}(X_1)
=
\frac{
(9-10)^2+
(10-10)^2+
(11-10)^2
}{3}
$$

得到

$$
\operatorname{Var}(X_1)=\frac23
$$

第二组：

$$
\operatorname{Var}(X_2)
=
\frac{
(1-10)^2+
(10-10)^2+
(19-10)^2
}{3}
$$

得到

$$
\operatorname{Var}(X_2)=54
$$

方差越大，说明数据分散程度越高。

方差开平方后称为标准差：

$$
\boxed{
\sigma_X=\sqrt{\operatorname{Var}(X)}
}
$$

注意这里的标准差 $\sigma_X$ 与大地电磁中的电导率 $\sigma$ 含义不同。

---

### 2.4 什么是协方差？

方差描述一个随机变量自身的波动。

协方差描述两个随机变量是否具有共同变化趋势。

定义：

$$
\boxed{
\operatorname{Cov}(X,Y)=
\mathbb E[(X-\mu_X)(Y-\mu_Y)]
}
$$

假设有两组等概率数据：

$$
X=[1,2,3]
$$

$$
Y=[2,4,6]
$$

平均值分别为

$$
\mu_X=2,\qquad \mu_Y=4
$$

计算协方差：

$$
\begin{aligned}
\operatorname{Cov}(X,Y)
=\frac13[
&(1-2)(2-4)\\
+&(2-2)(4-4)\\
+&(3-2)(6-4)]
\end{aligned}
$$

因此

$$
=\frac13(2+0+2)
$$

得到

$$
\boxed{
\operatorname{Cov}(X,Y)=\frac43
}
$$

结果为正，说明两个变量具有同向变化趋势。

如果

$$
Y=[6,4,2]
$$

那么协方差就会变成

$$
-\frac43
$$

说明它们具有相反的变化趋势。

| 协方差 | 含义 |
|---|---|
| 大于零 | 倾向于同向变化 |
| 小于零 | 倾向于反向变化 |
| 等于零 | 不存在线性相关性，但仍可能存在非线性依赖 |

高斯过程的核心，就是利用协方差描述不同地下模型所对应的函数值之间的联系。

---

## 第三章 从正态分布到高斯过程

### 3.1 一维高斯分布

高斯分布也叫正态分布。

其概率密度函数为

$$
\boxed{
p(y)=
\frac1{\sqrt{2\pi\sigma^2}}
\exp\left[
-\frac{(y-\mu)^2}{2\sigma^2}
\right]
}
$$

其中：

- $\mu$ 决定分布中心。
- $\sigma^2$ 决定分布宽度。
- $\exp(x)=e^x$。

可以简写为

$$
Y\sim\mathcal N(\mu,\sigma^2)
$$

假设 GPR 给出一个预测：

$$
a_*\sim\mathcal N(2,0.01)
$$

那么：

$$
\mu=2
$$

$$
\sigma=\sqrt{0.01}=0.1
$$

在高斯分布假设下，约 95% 的概率质量位于

$$
2\pm1.96\times0.1
$$

即

$$
[1.804,2.196]
$$

这就是高斯过程能够提供预测不确定性的基础。

---

### 3.2 二维联合高斯分布

假设在两个不同地下模型位置上，对应的 POD 系数为

$$
a_1=f(x_1)
$$

$$
a_2=f(x_2)
$$

将其组成向量：

$$
\boldsymbol a=
\begin{bmatrix}
a_1\\a_2
\end{bmatrix}
$$

均值组成均值向量：

$$
\boldsymbol\mu=
\begin{bmatrix}
\mu_1\\\mu_2
\end{bmatrix}
$$

方差和协方差组成协方差矩阵：

$$
\boxed{
\boldsymbol K=
\begin{bmatrix}
\operatorname{Var}(a_1)&
\operatorname{Cov}(a_1,a_2)\\
\operatorname{Cov}(a_2,a_1)&
\operatorname{Var}(a_2)
\end{bmatrix}
}
$$

例如：

$$
\boldsymbol K=
\begin{bmatrix}
1&0.9\\
0.9&1
\end{bmatrix}
$$

说明两个变量分别具有单位方差，并且具有很强的正相关关系。

联合高斯分布写成

$$
\boxed{
\begin{bmatrix}
a_1\\a_2
\end{bmatrix}
\sim
\mathcal N
\left(
\begin{bmatrix}
\mu_1\\\mu_2
\end{bmatrix},
\begin{bmatrix}
1&0.9\\
0.9&1
\end{bmatrix}
\right)
}
$$

如果推广到 $N$ 个训练点，就得到多元高斯分布。

---

### 3.3 什么是高斯过程？

假设地下参数与基函数系数之间存在一个未知函数：

$$
a=f(\boldsymbol\eta)
$$

选择任意多个地下电性模型：

$$
\boldsymbol\eta_1,\ldots,\boldsymbol\eta_N
$$

如果对应的函数值组成的向量

$$
\begin{bmatrix}
f(\boldsymbol\eta_1)\\
f(\boldsymbol\eta_2)\\
\vdots\\
f(\boldsymbol\eta_N)
\end{bmatrix}
$$

服从多元高斯分布，并且这一性质对任意有限个输入位置都成立，那么这个随机函数就称为高斯过程。

数学表示为

$$
\boxed{
f(\boldsymbol\eta)
\sim
\mathcal{GP}
\left(
m(\boldsymbol\eta),
k(\boldsymbol\eta,\boldsymbol\eta')
\right)
}
$$

其中均值函数为

$$
m(\boldsymbol\eta)=
\mathbb E[f(\boldsymbol\eta)]
$$

协方差函数为

$$
\boxed{
k(\boldsymbol\eta,\boldsymbol\eta')
=
\mathbb E[
(f(\boldsymbol\eta)-m(\boldsymbol\eta))
(f(\boldsymbol\eta')-m(\boldsymbol\eta'))
]
}
$$

这里的 $k$ 就叫作核函数（Kernel Function）。

高斯过程回归的详细理论可以参考经典教材 [Gaussian Processes for Machine Learning，第 2 章](https://gaussianprocess.org/gpml/chapters/RW2.pdf)。

---

## 第四章 核函数如何表达地下电性模型之间的相似性？

### 4.1 从一个简单的距离公式开始

假设存在两个地下模型：

$$
\boldsymbol\eta=
\begin{bmatrix}
\sigma_1\\\sigma_2
\end{bmatrix}
$$

$$
\boldsymbol\eta'=
\begin{bmatrix}
\sigma'_1\\\sigma'_2
\end{bmatrix}
$$

它们之间的欧几里得距离为

$$
R=
\sqrt{
(\sigma_1-\sigma'_1)^2+
(\sigma_2-\sigma'_2)^2
}
$$

如果两个地下模型完全相同：

$$
R=0
$$

如果差异很大：

$$
R\gg0
$$

我们希望构造一个函数，使得：

- 地下参数越接近，预测函数值之间的相关性通常越高。
- 地下参数差异越大，相关性逐渐降低。

最简单的一类核函数是平方指数核：

$$
\boxed{
k(\boldsymbol\eta,\boldsymbol\eta')
=
\sigma_f^2
\exp\left(
-\frac{R^2}{2\ell^2}
\right)
}
$$

其中：

- $\sigma_f^2$ 控制函数变化幅度。
- $\ell$ 称为长度尺度。

---

### 4.2 长度尺度究竟有什么作用？

假设

$$
\sigma_f^2=1,\qquad\ell=1
$$

则有

$$
k(R)=e^{-R^2/2}
$$

| 参数距离 $R$ | 核函数值 |
|---:|---:|
| 0 | 1.0000 |
| 0.5 | 0.8825 |
| 1 | 0.6065 |
| 2 | 0.1353 |
| 3 | 0.0111 |

当长度尺度非常小时，参数发生轻微变化，相关性就会迅速下降。

当长度尺度较大时，模型允许相隔较远的训练点仍然具有较强联系。

因此长度尺度决定了高斯过程认为未知函数应该变化得多快。

---

### 4.3 论文中的各向异性核函数

论文的输入包括四个变化的电性参数：

$$
\boldsymbol\eta=
\begin{bmatrix}
\sigma_{\mathrm{SR}}\\
\sigma_{\mathrm{CC}}\\
\sigma_{\mathrm{UZ}}\\
\sigma_{\mathrm{HS}}
\end{bmatrix}
$$

显然，不同地质单元的电导率变化范围不同，其对响应的影响也不同。

因此可以为每个参数分别设置长度尺度：

$$
\boldsymbol\ell=
\begin{bmatrix}
\ell_1\\\ell_2\\\ell_3\\\ell_4
\end{bmatrix}
$$

将参数距离重新定义为

$$
\boxed{
R=
\sqrt{
\sum_{j=1}^{4}
\frac{(\eta_j-\eta'_j)^2}{\ell_j^2}
}
}
$$

展开：

$$
R=
\sqrt{
\frac{(\sigma_{\mathrm{SR}}-\sigma'_{\mathrm{SR}})^2}{\ell_1^2}
+
\cdots+
\frac{(\sigma_{\mathrm{HS}}-\sigma'_{\mathrm{HS}})^2}{\ell_4^2}
}
$$

这就是各向异性核函数中距离的计算方式。

在输入尺度可比的情况下，较小的 $\ell_j$ 通常表示拟合函数在该参数方向上能够更快变化。

但长度尺度受到数据缩放、样本分布和其他参数的共同影响，不能直接当作严格的物理灵敏度指数。

---

### 4.4 Matérn 核函数为什么会出现 2.5？

原论文给定了核函数平滑参数

$$
\nu=2.5
$$

下面采用与此配置相对应的标准 Matérn-$5/2$ 核进行推导。

一般 Matérn 核为

$$
k(R)=
\sigma_f^2
\frac{2^{1-\nu}}{\Gamma(\nu)}
(\sqrt{2\nu}R)^\nu
K_\nu(\sqrt{2\nu}R)
$$

这里：

- $\Gamma$ 是伽马函数。
- $K_\nu$ 是第二类修正贝塞尔函数。
- $\nu$ 控制随机函数的平滑程度。

当

$$
\nu=\frac52
$$

时，令

$$
t=\sqrt5R
$$

利用半整数阶贝塞尔函数的表达式：

$$
K_{5/2}(t)
=
\sqrt{\frac{\pi}{2t}}
e^{-t}
\left(
1+\frac3t+\frac3{t^2}
\right)
$$

以及

$$
\Gamma\left(\frac52\right)
=
\frac{3\sqrt\pi}{4}
$$

代入一般公式，将系数和幂次整理：

$$
k(R)=
\sigma_f^2
\left(
1+t+\frac{t^2}{3}
\right)e^{-t}
$$

再代回

$$
t=\sqrt5R
$$

得到

$$
\boxed{
k(R)=
\sigma_f^2
\left(
1+\sqrt5R+\frac53R^2
\right)e^{-\sqrt5R}
}
$$

这就是我们后面实际使用的核函数。

标准 Matérn 核公式见 [Rasmussen 与 Williams，式（4.17）](https://gaussianprocess.org/gpml/chapters/RW.pdf#page=103)。

原论文给出的 GP 配置包括：

| 参数 | 设置 |
|---|---|
| 初始长度尺度 | 1 |
| 长度尺度搜索范围 | $10^{-5}\sim10^5$ |
| 平滑参数 | 2.5 |
| 优化器 | L-BFGS-B |
| 额外优化重启次数 | 0 |

见[原论文 Table 2 和复阻抗建模部分](https://academic.oup.com/gji/article/242/1/ggaf166/8129699)。

---

## 第五章 从贝叶斯公式推导 GPR 预测公式

这是整个第三阶段最重要的一章。

### 5.1 贝叶斯公式是怎么来的？

假设存在两个事件 $A$ 和 $B$。

根据条件概率定义：

$$
P(A|B)=\frac{P(A\cap B)}{P(B)}
$$

同样：

$$
P(B|A)=\frac{P(A\cap B)}{P(A)}
$$

因此

$$
P(A\cap B)=P(B|A)P(A)
$$

代入第一个公式：

$$
\boxed{
P(A|B)=
\frac{P(B|A)P(A)}{P(B)}
}
$$

这就是贝叶斯公式。

在机器学习中，我们可以理解为

$$
\boxed{
p(f|\boldsymbol y)=
\frac{
p(\boldsymbol y|f)p(f)
}{
p(\boldsymbol y)
}
}
$$

其中：

| 数学项 | 名称 | 含义 |
|---|---|---|
| $p(f)$ | 先验 | 看到训练数据之前对函数的认识 |
| $p(\boldsymbol y|f)$ | 似然 | 给定函数时产生训练数据的概率模型 |
| $p(f|\boldsymbol y)$ | 后验 | 结合已有数据后更新的函数分布 |
| $p(\boldsymbol y)$ | 边缘似然 | 训练数据在当前模型下的总体概率密度 |

高斯过程的训练和预测就是利用已有数据更新未知函数的概率分布。

---

### 5.2 先推导只有一个训练点的情况

假设已知训练点的函数值为 $Y$，希望预测新位置的函数值 $F$。

假设它们具有零均值联合高斯分布：

$$
\begin{bmatrix}
Y\\F
\end{bmatrix}
\sim
\mathcal N
\left(
\begin{bmatrix}
0\\0
\end{bmatrix},
\begin{bmatrix}
k_{11}&k_{1*}\\
k_{1*}&k_{**}
\end{bmatrix}
\right)
$$

其中：

$$
k_{11}=\operatorname{Var}(Y)
$$

$$
k_{**}=\operatorname{Var}(F)
$$

$$
k_{1*}=\operatorname{Cov}(Y,F)
$$

我们希望利用已知的 $Y$ 来预测 $F$。

最简单的预测方式是

$$
\widehat F=wY
$$

现在需要求最合适的权重 $w$。

定义预测均方误差：

$$
J(w)=\mathbb E[(F-wY)^2]
$$

展开：

$$
J(w)=
\mathbb E[F^2]
-2w\mathbb E[FY]
+w^2\mathbb E[Y^2]
$$

由于均值为零：

$$
\mathbb E[F^2]=k_{**}
$$

$$
\mathbb E[Y^2]=k_{11}
$$

$$
\mathbb E[FY]=k_{1*}
$$

所以

$$
J(w)=
k_{**}-2wk_{1*}+w^2k_{11}
$$

对 $w$ 求导：

$$
\frac{dJ}{dw}
=
-2k_{1*}+2wk_{11}
$$

令导数为零：

$$
-2k_{1*}+2wk_{11}=0
$$

得到

$$
\boxed{
w=\frac{k_{1*}}{k_{11}}
}
$$

因此最佳预测结果：

$$
\boxed{
\widehat F=
\frac{k_{1*}}{k_{11}}Y
}
$$

这就说明了为什么训练点与新位置的协方差越大，该训练点通常越能帮助预测新位置的函数值。

---

### 5.3 推导预测方差

将最优权重

$$
w=\frac{k_{1*}}{k_{11}}
$$

代入误差公式：

$$
J(w)=
k_{**}-2wk_{1*}+w^2k_{11}
$$

得到

$$
J_{\min}=
k_{**}
-
2\frac{k_{1*}^2}{k_{11}}
+
\frac{k_{1*}^2}{k_{11}}
$$

整理：

$$
\boxed{
J_{\min}=
k_{**}
-
\frac{k_{1*}^2}{k_{11}}
}
$$

在联合高斯条件下，这就是条件分布的预测方差。

因为最优残差与 $Y$ 的协方差为

$$
\operatorname{Cov}(F-wY,Y)
=
k_{1*}-wk_{11}=0
$$

联合高斯变量之间的不相关意味着独立，所以在给定 $Y$ 后，这个残差的分布不再改变。

最终：

$$
\boxed{
F|Y
\sim
\mathcal N
\left(
\frac{k_{1*}}{k_{11}}Y,
k_{**}-\frac{k_{1*}^2}{k_{11}}
\right)
}
$$

这就是最简单的高斯过程回归。

---

### 5.4 推广到多个训练点

假设现在有 $N$ 组训练数据：

$$
\boldsymbol y=
\begin{bmatrix}
a^{(1)}\\
a^{(2)}\\
\vdots\\
a^{(N)}
\end{bmatrix}
$$

希望通过这些训练数据的加权组合预测新模型对应的 POD 系数：

$$
\widehat a_*=
w_1a^{(1)}
+
w_2a^{(2)}
+\cdots+
w_Na^{(N)}
$$

矩阵形式：

$$
\boxed{
\widehat a_*=\boldsymbol w^T\boldsymbol y
}
$$

定义核矩阵：

$$
\boldsymbol K=
\begin{bmatrix}
k_{11}&k_{12}&\cdots&k_{1N}\\
k_{21}&k_{22}&\cdots&k_{2N}\\
\vdots&\vdots&\ddots&\vdots\\
k_{N1}&k_{N2}&\cdots&k_{NN}
\end{bmatrix}
$$

其中：

$$
K_{ij}=k(\boldsymbol\eta_i,\boldsymbol\eta_j)
$$

新模型与所有训练模型之间的协方差向量为

$$
\boldsymbol k_*=
\begin{bmatrix}
k(\boldsymbol\eta_1,\boldsymbol\eta_*)\\
k(\boldsymbol\eta_2,\boldsymbol\eta_*)\\
\vdots\\
k(\boldsymbol\eta_N,\boldsymbol\eta_*)
\end{bmatrix}
$$

如果训练系数还存在独立噪声：

$$
\boldsymbol y=\boldsymbol f+\boldsymbol\epsilon
$$

$$
\boldsymbol\epsilon\sim
\mathcal N(0,\sigma_n^2\boldsymbol I)
$$

那么

$$
\operatorname{Cov}(\boldsymbol y)
=
\boldsymbol K+\sigma_n^2\boldsymbol I
$$

简写为

$$
\boldsymbol C=
\boldsymbol K+\sigma_n^2\boldsymbol I
$$

---

### 5.5 对多维情况进行最小均方误差推导

定义预测误差：

$$
J(\boldsymbol w)=
\mathbb E[
(a_*-\boldsymbol w^T\boldsymbol y)^2
]
$$

展开：

$$
\begin{aligned}
J(\boldsymbol w)
={}&
\mathbb E[a_*^2]\\
&-2\boldsymbol w^T
\mathbb E[\boldsymbol y a_*]\\
&+\boldsymbol w^T
\mathbb E[\boldsymbol y\boldsymbol y^T]
\boldsymbol w
\end{aligned}
$$

假设已经减去均值，因此

$$
\mathbb E[a_*^2]=k_{**}
$$

$$
\mathbb E[\boldsymbol y a_*]=\boldsymbol k_*
$$

$$
\mathbb E[\boldsymbol y\boldsymbol y^T]=\boldsymbol C
$$

代入：

$$
J(\boldsymbol w)=
k_{**}
-
2\boldsymbol w^T\boldsymbol k_*
+
\boldsymbol w^T\boldsymbol C\boldsymbol w
$$

对 $\boldsymbol w$ 求导。

这里用到对称矩阵的一个求导关系：

$$
\frac{\partial}{\partial\boldsymbol w}
(\boldsymbol w^T\boldsymbol C\boldsymbol w)
=
2\boldsymbol C\boldsymbol w
$$

为什么？

以二维矩阵为例：

$$
\boldsymbol C=
\begin{bmatrix}
a&b\\b&c
\end{bmatrix}
$$

则

$$
\boldsymbol w^T\boldsymbol C\boldsymbol w
=
aw_1^2+2bw_1w_2+cw_2^2
$$

分别求偏导：

$$
\frac{\partial J}{\partial w_1}
=
2aw_1+2bw_2
$$

$$
\frac{\partial J}{\partial w_2}
=
2bw_1+2cw_2
$$

将两个结果合并：

$$
2
\begin{bmatrix}
a&b\\
b&c
\end{bmatrix}
\begin{bmatrix}
w_1\\w_2
\end{bmatrix}
=
2\boldsymbol C\boldsymbol w
$$

因此原目标函数的导数为

$$
\frac{\partial J}{\partial\boldsymbol w}
=
-2\boldsymbol k_*+
2\boldsymbol C\boldsymbol w
$$

令导数等于零：

$$
\boldsymbol C\boldsymbol w=
\boldsymbol k_*
$$

所以

$$
\boldsymbol w=
\boldsymbol C^{-1}\boldsymbol k_*
$$

代入预测式：

$$
\widehat a_*=
\boldsymbol w^T\boldsymbol y
$$

由于 $\boldsymbol C$ 为实对称矩阵：

$$
\boxed{
\widehat a_*=
\boldsymbol k_*^T
(\boldsymbol K+\sigma_n^2\boldsymbol I)^{-1}
\boldsymbol y
}
$$

终于得到了 GPR 的核心预测公式。

同样将最优权重代回均方误差函数：

$$
\boxed{
\operatorname{Var}(a_*|\boldsymbol y)
=
k_{**}
-
\boldsymbol k_*^T
(\boldsymbol K+\sigma_n^2\boldsymbol I)^{-1}
\boldsymbol k_*
}
$$

这是潜在函数值的预测方差。当预测的是额外带噪声的观测时，还需要加上相应的观测噪声方差。

---

## 第六章 亲手计算一次高斯过程代理正演

这次使用第二阶段得到的 POD 系数：

$$
\boldsymbol X=
\begin{bmatrix}
-1\\0\\1
\end{bmatrix}
$$

$$
\boldsymbol y=
\begin{bmatrix}
\sqrt2\\0\\-\sqrt2
\end{bmatrix}
$$

### 6.1 构建核函数

为了手算简单，取

$$
\sigma_f^2=1
$$

$$
\ell=\frac{\sqrt5}{2}
$$

不考虑训练噪声。

于是 Matérn-$5/2$ 核变成

$$
\boxed{
k(x,x')=
\left(
1+2d+\frac43d^2
\right)e^{-2d}
}
$$

其中

$$
d=|x-x'|
$$

当距离为 0：

$$
k(0)=1
$$

当距离为 1：

$$
k(1)=
\left(
1+2+\frac43
\right)e^{-2}
$$

得到

$$
k(1)=0.586453
$$

当距离为 2：

$$
k(2)=
\left(
1+4+\frac{16}{3}
\right)e^{-4}
$$

得到

$$
k(2)=0.189262
$$

---

### 6.2 构建核矩阵

三个训练点之间的距离矩阵为

$$
\boldsymbol D=
\begin{bmatrix}
0&1&2\\
1&0&1\\
2&1&0
\end{bmatrix}
$$

将每个距离代入核函数：

$$
\boxed{
\boldsymbol K=
\begin{bmatrix}
1&0.586453&0.189262\\
0.586453&1&0.586453\\
0.189262&0.586453&1
\end{bmatrix}
}
$$

离线阶段需要计算

$$
\boldsymbol\alpha=
\boldsymbol K^{-1}\boldsymbol y
$$

实际计算采用求解线性方程组：

$$
\boldsymbol K\boldsymbol\alpha=
\boldsymbol y
$$

由于这个例子的对称性，可以假设

$$
\boldsymbol\alpha=
\begin{bmatrix}
c\\0\\-c
\end{bmatrix}
$$

代入第一行：

$$
c-0.189262c=\sqrt2
$$

所以

$$
c=\frac{\sqrt2}{1-0.189262}
$$

得到

$$
\boxed{
\boldsymbol\alpha=
\begin{bmatrix}
1.744353\\
0\\
-1.744353
\end{bmatrix}
}
$$

这个向量可以提前计算并保存。

---

### 6.3 预测一个新的地下电性参数

新模型：

$$
x_*=0.5
$$

它与三个训练点之间的距离为

$$
|0.5-(-1)|=1.5
$$

$$
|0.5-0|=0.5
$$

$$
|0.5-1|=0.5
$$

代入核函数得到

$$
\boldsymbol k_*=
\begin{bmatrix}
0.348509\\
0.858385\\
0.858385
\end{bmatrix}
$$

根据 GPR 预测公式：

$$
\widehat a_*=
\boldsymbol k_*^T\boldsymbol\alpha
$$

代入：

$$
\begin{aligned}
\widehat a_*={}&
0.348509\times1.744353\\
&+0.858385\times0\\
&-0.858385\times1.744353
\end{aligned}
$$

最终得到

$$
\boxed{
\widehat a_*=-0.889403
}
$$

预测方差为

$$
\boxed{
s_*^2=0.062920
}
$$

---

### 6.4 使用 POD 基函数重构大地电磁响应

现在已经获得了新模型的 POD 系数。

代入重构公式：

$$
\widehat{\boldsymbol s}_*=
\overline{\boldsymbol s}
+
\boldsymbol\psi\widehat a_*
$$

得到

$$
=
\begin{bmatrix}
2\\2
\end{bmatrix}
+
\frac1{\sqrt2}
\begin{bmatrix}
1\\-1
\end{bmatrix}
(-0.889403)
$$

所以

$$
\boxed{
\widehat{\boldsymbol s}_*=
\begin{bmatrix}
1.371097\\
2.628903
\end{bmatrix}
}
$$

最终得到两个测点的预测响应。

至此，你已经完整地手算了一次：

$$
\boxed{
\text{地下模型}
\rightarrow
\text{GPR}
\rightarrow
\text{POD系数}
\rightarrow
\text{MT响应}
}
$$

这里还可以观察到一个重要现象。在本算例中，三个训练点恰好满足一个线性关系，但采用上述固定参数的 Matérn 核后，预测结果并不等同于线性插值。核函数及其参数确实会影响泛化结果。

---

## 第七章 GPR 中的超参数如何自动确定？

前面的长度尺度是我们人为指定的。

论文使用 L-BFGS-B 优化核函数参数。

它的优化目标通常是最大化对数边缘似然。

### 7.1 从多元高斯概率密度开始

对于零均值多元高斯分布：

$$
\boldsymbol y\sim\mathcal N(0,\boldsymbol C)
$$

其概率密度为

$$
p(\boldsymbol y|\theta)=
\frac{
\exp\left(
-\frac12
\boldsymbol y^T\boldsymbol C^{-1}\boldsymbol y
\right)
}{
(2\pi)^{N/2}
|\boldsymbol C|^{1/2}
}
$$

其中

$$
\boldsymbol C=
\boldsymbol K_\theta+\sigma_n^2\boldsymbol I
$$

$\theta$ 包括长度尺度、信号方差等核函数参数。

为了方便求导并避免大量小数相乘造成数值下溢，两边取自然对数：

$$
\begin{aligned}
\log p(\boldsymbol y|\theta)
={}&
-\frac12
\boldsymbol y^T\boldsymbol C^{-1}\boldsymbol y\\
&-\frac12\log|\boldsymbol C|\\
&-\frac N2\log(2\pi)
\end{aligned}
$$

最终：

$$
\boxed{
\log p(\boldsymbol y|\theta)=
-\frac12\boldsymbol y^T\boldsymbol C^{-1}\boldsymbol y
-\frac12\log|\boldsymbol C|
-\frac N2\log(2\pi)
}
$$

这三个部分分别反映：

| 数学项 | 作用 |
|---|---|
| 数据二次型 | 衡量训练数据与当前协方差模型的匹配程度 |
| 对数行列式 | 调节模型复杂度 |
| 常数项 | 与样本数量有关 |

优化器不断改变

$$
\ell_1,\ell_2,\ldots,\ell_p
$$

使训练数据在当前概率模型下具有更高的边缘似然。

因此，GPR 同样存在训练过程，只是它主要优化核函数参数。

---

## 第四阶段：复数阻抗的 NI-RB 数学推导

这一阶段对于大地电磁正演研究尤其重要。

论文在前面的实数视电阻率和相位建模之外，还构造了直接预测复数阻抗的代理模型。

---

## 第八章 为什么直接预测复阻抗具有优势？

### 8.1 回顾阻抗的物理定义

对于 TE 模式：

$$
Z_{\mathrm{TE}}=\frac{E_x}{H_y}
$$

由于频率域电磁场具有幅值和相位：

$$
E_x=E_R+iE_I
$$

$$
H_y=H_R+iH_I
$$

所以阻抗也是复数：

$$
Z=Z_R+iZ_I
$$

阻抗的模为

$$
|Z|=\sqrt{Z_R^2+Z_I^2}
$$

视电阻率：

$$
\boxed{
\rho_a=
\frac{Z_R^2+Z_I^2}
{\omega\mu_0}
}
$$

相位：

$$
\boxed{
\phi=\operatorname{atan2}(Z_I,Z_R)
}
$$

从这个关系可以看到，视电阻率和相位都来自同一个物理量 $Z$。

因此直接预测复阻抗，可以让视电阻率和相位通过同一组预测结果计算出来。

---

### 8.2 手算一次复阻抗转换

假设频率为

$$
f=1\ \mathrm{Hz}
$$

因此

$$
\omega=2\pi
$$

假设测得的 $E/H$ 阻抗为

$$
Z=0.01+0.01i\ \Omega
$$

阻抗模平方：

$$
|Z|^2=
0.01^2+0.01^2
$$

得到

$$
|Z|^2=0.0002
$$

于是

$$
\rho_a=
\frac{0.0002}
{2\pi\times4\pi\times10^{-7}}
$$

得到

$$
\boxed{
\rho_a=25.3303\ \Omega\cdot\mathrm m
}
$$

相位：

$$
\phi=
\tan^{-1}\frac{0.01}{0.01}
$$

所以

$$
\boxed{
\phi=45^\circ
}
$$

这个结果已通过配套程序验证。

实际使用 EDI 或 ModEM 阻抗数据时，需要先确认其单位及磁场定义，不能将 $\mathrm{mV/km/nT}$ 单位的数值直接代入上述以欧姆为单位的公式。

---

## 第九章 复数向量为什么必须采用共轭转置？

上一阶段我们推导了实数 POD 系数：

$$
\boldsymbol a=
\boldsymbol\Psi^T\boldsymbol s
$$

现在变成复阻抗后：

$$
\boldsymbol Z\in\mathbb C^{N_s}
$$

原来的公式需要进行修改。

### 9.1 普通转置会出现什么问题？

假设一个复数向量：

$$
\boldsymbol z=
\begin{bmatrix}
1\\i
\end{bmatrix}
$$

按照实数情况下的长度公式计算：

$$
\boldsymbol z^T\boldsymbol z
=
\begin{bmatrix}
1&i
\end{bmatrix}
\begin{bmatrix}
1\\i
\end{bmatrix}
$$

得到

$$
=1+i^2
$$

由于

$$
i^2=-1
$$

因此

$$
\boldsymbol z^T\boldsymbol z=0
$$

但这个向量明显不是零向量。

说明普通转置无法正确构造复数空间中的长度。

---

### 9.2 引入复数共轭

对于复数

$$
z=a+ib
$$

定义它的共轭为

$$
\overline z=a-ib
$$

两者相乘：

$$
\overline z z=(a-ib)(a+ib)
$$

展开：

$$
=a^2-i^2b^2
$$

所以

$$
\boxed{
\overline z z=a^2+b^2=|z|^2
}
$$

这个结果一定是非负实数。

对于复数向量，定义共轭转置：

$$
\boxed{
\boldsymbol z^H=
\overline{\boldsymbol z}^{\,T}
}
$$

因此

$$
\boldsymbol z=
\begin{bmatrix}
1\\i
\end{bmatrix}
$$

对应

$$
\boldsymbol z^H=
\begin{bmatrix}
1&-i
\end{bmatrix}
$$

重新计算：

$$
\boldsymbol z^H\boldsymbol z
=
1+(-i)i
$$

得到

$$
\boxed{
\boldsymbol z^H\boldsymbol z=2
}
$$

所以在复数空间中，正确的范数为

$$
\boxed{
\|\boldsymbol z\|_2^2=
\boldsymbol z^H\boldsymbol z
}
$$

---

### 9.3 重新推导复数 POD 投影系数

设复数基函数 $\boldsymbol\psi$ 已经归一化：

$$
\boldsymbol\psi^H\boldsymbol\psi=1
$$

希望找到复数系数 $a$，使

$$
\boldsymbol z\approx a\boldsymbol\psi
$$

根据正交投影原理，误差应该与基函数正交：

$$
\boldsymbol\psi^H
(\boldsymbol z-a\boldsymbol\psi)=0
$$

展开：

$$
\boldsymbol\psi^H\boldsymbol z
-
a\boldsymbol\psi^H\boldsymbol\psi=0
$$

由于

$$
\boldsymbol\psi^H\boldsymbol\psi=1
$$

所以

$$
\boxed{
a=\boldsymbol\psi^H\boldsymbol z
}
$$

推广到多个基函数：

$$
\boxed{
\boldsymbol A_Z=
\boldsymbol\Psi_Z^H\boldsymbol S_Z
}
$$

复数 SVD 则为

$$
\boxed{
\boldsymbol S_Z=
\boldsymbol U\boldsymbol\Sigma\boldsymbol V^H
}
$$

---

### 9.4 亲手验证一次复数 POD 投影

假设复阻抗的归一化空间模式为

$$
\boldsymbol\psi=
\frac1{\sqrt2}
\begin{bmatrix}
1\\i
\end{bmatrix}
$$

某一次复阻抗快照为

$$
\boldsymbol z=
\begin{bmatrix}
1+i\\
-1+i
\end{bmatrix}
$$

首先使用错误的普通转置：

$$
a_{\mathrm{wrong}}
=
\boldsymbol\psi^T\boldsymbol z
$$

代入：

$$
=
\frac1{\sqrt2}
\left[
(1+i)+i(-1+i)
\right]
$$

展开：

$$
=
\frac1{\sqrt2}(1+i-i-1)=0
$$

得到错误的系数 0。

现在使用共轭转置：

$$
a=
\boldsymbol\psi^H\boldsymbol z
$$

$$
=
\frac1{\sqrt2}
\left[
(1+i)-i(-1+i)
\right]
$$

因为

$$
-i(-1+i)=i+1
$$

所以

$$
a=
\frac{2+2i}{\sqrt2}
$$

得到

$$
\boxed{
a=\sqrt2+\sqrt2i
}
$$

重新构建阻抗：

$$
\widehat{\boldsymbol z}
=
\boldsymbol\psi a
$$

代入：

$$
=
\frac1{\sqrt2}
\begin{bmatrix}
1\\i
\end{bmatrix}
(\sqrt2+\sqrt2i)
$$

得到

$$
\boxed{
\widehat{\boldsymbol z}
=
\begin{bmatrix}
1+i\\
-1+i
\end{bmatrix}
}
$$

与原始复阻抗完全一致。

因此在 Python 中必须使用：

```python
A_complex = Psi.conj().T @ Z
```

直接使用下面的写法可能产生严重错误：

```python
A_complex = Psi.T @ Z
```

---

## 第十章 原论文式（13）为什么要将复数转换成实矩阵？

论文中的式（13）是：

$$
\boxed{
\mathcal R(\boldsymbol W)=
\begin{bmatrix}
\boldsymbol W_R&-\boldsymbol W_I\\
\boldsymbol W_I&\boldsymbol W_R
\end{bmatrix}
}
\tag{13}
$$

初次看到这个公式很容易觉得奇怪。

为什么虚部要出现两次？

为什么右上角有一个负号？

下面从最简单的复数乘法开始。

---

### 10.1 从两个复数相乘开始

假设

$$
w=a+ib
$$

$$
x=c+id
$$

那么

$$
y=wx
$$

代入：

$$
y=(a+ib)(c+id)
$$

展开：

$$
y=ac+iad+ibc+i^2bd
$$

根据

$$
i^2=-1
$$

整理：

$$
y=(ac-bd)+i(bc+ad)
$$

因此实部为

$$
y_R=ac-bd
$$

虚部为

$$
y_I=bc+ad
$$

将两个方程组合成矩阵形式：

$$
\boxed{
\begin{bmatrix}
y_R\\y_I
\end{bmatrix}
=
\begin{bmatrix}
a&-b\\
b&a
\end{bmatrix}
\begin{bmatrix}
c\\d
\end{bmatrix}
}
$$

这就是原文式（13）的来源。

右上角负号来自复数乘法中的

$$
i^2=-1
$$

---

### 10.2 举一个具体数字例子

假设

$$
w=2+3i
$$

$$
x=4+5i
$$

直接复数乘法：

$$
wx=(2+3i)(4+5i)
$$

展开：

$$
=8+10i+12i-15
$$

得到

$$
\boxed{wx=-7+22i}
$$

换成实矩阵：

$$
\begin{bmatrix}
2&-3\\
3&2
\end{bmatrix}
\begin{bmatrix}
4\\5
\end{bmatrix}
$$

得到

$$
=
\begin{bmatrix}
8-15\\
12+10
\end{bmatrix}
$$

即

$$
\boxed{
\begin{bmatrix}
-7\\22
\end{bmatrix}
}
$$

两种计算结果完全一致。

---

### 10.3 推广到复数矩阵

设

$$
\boldsymbol W=
\boldsymbol W_R+i\boldsymbol W_I
$$

$$
\boldsymbol X=
\boldsymbol X_R+i\boldsymbol X_I
$$

两个复数矩阵相乘：

$$
\boldsymbol Y=\boldsymbol W\boldsymbol X
$$

展开：

$$
\begin{aligned}
\boldsymbol Y={}&
\boldsymbol W_R\boldsymbol X_R-
\boldsymbol W_I\boldsymbol X_I\\
&+i(
\boldsymbol W_I\boldsymbol X_R+
\boldsymbol W_R\boldsymbol X_I)
\end{aligned}
$$

于是

$$
\boxed{
\begin{bmatrix}
\boldsymbol Y_R\\
\boldsymbol Y_I
\end{bmatrix}
=
\begin{bmatrix}
\boldsymbol W_R&-\boldsymbol W_I\\
\boldsymbol W_I&\boldsymbol W_R
\end{bmatrix}
\begin{bmatrix}
\boldsymbol X_R\\
\boldsymbol X_I
\end{bmatrix}
}
$$

这种实数矩阵表示满足：

$$
\mathcal R(\boldsymbol W\boldsymbol X)
=
\mathcal R(\boldsymbol W)\mathcal R(\boldsymbol X)
$$

所以可以通过实数矩阵运算保持复数乘法的代数关系。

---

### 10.4 原论文复阻抗代理模型的完整流程

[原论文 Fig. 9](https://academic.oup.com/gji/article/242/1/ggaf166/8129699) 特别指出，POD 在复数域进行，约化系数在机器学习阶段转换为实数表示，预测后再恢复为复数。

```text
             地下电导率模型
                     │
                     ↓
               GoFEM 正演
                     │
                     ↓
          复数阻抗快照矩阵 S_Z
                     │
                     ↓
               复数 SVD
                     │
                     ↓
         复数基函数 Ψ_Z 和系数 A_Z
                     │
                     ↓
             实数分块矩阵表示
                     │
                     ↓
                GPR / NN
                     │
                     ↓
              预测实数系数
                     │
                     ↓
              恢复复数系数
                     │
                     ↓
              Z_pred = Ψ_Z a
                  ↙     ↘
                ρ_a      φ
```

需要注意，4 个复数基函数对应的系数一般具有 8 个独立实数分量。式（13）的完整分块表示包含重复和符号约束，实现时应保持这种结构。

---

## 第十一章 复阻抗预测误差如何传播？

这一章属于进一步的数学分析。

假设真实阻抗为

$$
Z
$$

预测阻抗为

$$
\widehat Z=Z+\delta Z
$$

其中 $\delta Z$ 是阻抗预测误差。

### 11.1 视电阻率误差推导

真实视电阻率：

$$
\rho_a=\frac{|Z|^2}{\omega\mu_0}
$$

预测视电阻率：

$$
\widehat\rho_a=
\frac{|Z+\delta Z|^2}{\omega\mu_0}
$$

由于

$$
|Z+\delta Z|^2
=
(\overline Z+\overline{\delta Z})(Z+\delta Z)
$$

展开：

$$
=
|Z|^2+
\overline Z\delta Z+
Z\overline{\delta Z}+
|\delta Z|^2
$$

中间两项互为共轭，因此

$$
\overline Z\delta Z+
Z\overline{\delta Z}
=
2\operatorname{Re}(\overline Z\delta Z)
$$

得到

$$
\delta\rho_a=
\frac{
2\operatorname{Re}(\overline Z\delta Z)
+
|\delta Z|^2
}{
\omega\mu_0
}
$$

两边除以真实视电阻率：

$$
\frac{\delta\rho_a}{\rho_a}
=
2\operatorname{Re}\left(\frac{\delta Z}{Z}\right)
+
\left|\frac{\delta Z}{Z}\right|^2
$$

如果相对误差较小，忽略平方项：

$$
\boxed{
\frac{\delta\rho_a}{\rho_a}
\approx
2\operatorname{Re}\left(\frac{\delta Z}{Z}\right)
}
$$

---

### 11.2 相位误差推导

令

$$
Z=x+iy
$$

相位：

$$
\phi=\arctan\left(\frac yx\right)
$$

在相位连续的局部区间内，根据全微分：

$$
d\phi=
\frac{\partial\phi}{\partial x}dx+
\frac{\partial\phi}{\partial y}dy
$$

利用反正切求导公式：

$$
\frac{d}{du}\arctan u=\frac1{1+u^2}
$$

可以得到

$$
\frac{\partial\phi}{\partial x}
=
-\frac{y}{x^2+y^2}
$$

$$
\frac{\partial\phi}{\partial y}
=
\frac{x}{x^2+y^2}
$$

因此

$$
d\phi=
\frac{x\,dy-y\,dx}{x^2+y^2}
$$

另一方面：

$$
\frac{dZ}{Z}
=
\frac{dx+i\,dy}{x+iy}
$$

分子分母同时乘以 $x-iy$：

$$
=
\frac{
x\,dx+y\,dy+i(x\,dy-y\,dx)
}{
x^2+y^2
}
$$

取虚部：

$$
\boxed{
d\phi=
\operatorname{Im}\left(\frac{dZ}{Z}\right)
}
$$

所以

$$
\boxed{
\delta\phi
\approx
\operatorname{Im}
\left(\frac{\delta Z}{Z}\right)
}
$$

这里相位以弧度表示。

例如，如果阻抗相对误差的模为 1%，则一阶近似下：

- 视电阻率相对误差最大约为 2%。
- 相位绝对误差最大约为 $0.573^\circ$。

两种最大误差对应不同的复数误差方向。

这也是为什么原论文复阻抗模型需要单独评价实部、虚部以及最终的物理响应。

---

## 第五阶段：Sobol 全局灵敏度分析的完整推导

这是原论文题目中真正的研究目标。

前面的 Maxwell 正演、POD 降阶、GPR 回归都是为了构造一个足够快的代理模型，从而能够进行大规模灵敏度计算。

---

## 第十二章 首先理解什么是灵敏度

### 12.1 局部灵敏度

假设一个简单函数

$$
y=x^2
$$

对 $x$ 求导：

$$
\frac{dy}{dx}=2x
$$

当

$$
x=1
$$

有

$$
\frac{dy}{dx}=2
$$

当

$$
x=10
$$

有

$$
\frac{dy}{dx}=20
$$

同一个函数，在不同位置上具有不同的灵敏度。

在大地电磁问题中：

$$
\boldsymbol d=\mathcal F(\boldsymbol m)
$$

局部灵敏度定义为

$$
\boxed{
J_{ij}=
\frac{\partial d_i}{\partial m_j}
}
$$

例如

$$
\frac{\partial\rho_a(y_1)}
{\partial\sigma_{\mathrm{HS}}}
$$

表示深部热源电导率发生微小改变时，第一个测点视电阻率的变化速度。

它依赖于当前参考地下模型。

---

### 12.2 全局灵敏度

假设我们希望回答下列问题：

- 围岩电导率在整个可能范围内变化，对视电阻率的影响有多大？
- 盖层和深部热源哪个更加重要？
- 如果围岩电阻率已经通过其他地球物理方法确定，深部热源是否更容易被识别？
- 两个异常体同时变化时，是否会产生额外影响？

这些问题需要考虑整个参数空间。

因此，将地下参数视为随机变量：

$$
X_1=\sigma_{\mathrm{SR}}
$$

$$
X_2=\sigma_{\mathrm{CC}}
$$

$$
X_3=\sigma_{\mathrm{UZ}}
$$

$$
X_4=\sigma_{\mathrm{HS}}
$$

选取一个标量响应：

$$
Y=f(X_1,X_2,X_3,X_4)
$$

比如某个测点的视电阻率。

现在研究：

$$
\boxed{
\text{输出 }Y\text{ 的变化中，有多少比例来自各个输入参数？}
}
$$

Sobol 灵敏度分析通过分解输出方差来回答这个问题。

---

## 第十三章 Sobol 方差分解的推导

### 13.1 先考虑两个地下参数

为了避免一开始就面对四维积分，我们先考虑：

$$
Y=f(X_1,X_2)
$$

假设 $X_1,X_2$ 相互独立。

我们尝试把这个复杂函数分解为：

$$
\boxed{
f(X_1,X_2)=
f_0+
f_1(X_1)+
f_2(X_2)+
f_{12}(X_1,X_2)
}
$$

其中：

- $f_0$ 表示整体平均水平。
- $f_1$ 表示参数 1 单独产生的影响。
- $f_2$ 表示参数 2 单独产生的影响。
- $f_{12}$ 表示两个参数共同作用产生的额外影响。

这叫作 Sobol 函数分解，也属于函数型 ANOVA 分解。

这些函数究竟怎么计算？

---

### 13.2 第一步，计算整体平均值

定义

$$
\boxed{
f_0=\mathbb E[Y]
}
$$

如果两个参数均服从 $[0,1]$ 上的独立均匀分布，那么

$$
f_0=
\int_0^1\int_0^1
f(x_1,x_2)\,dx_1dx_2
$$

它代表整个参数空间内的平均响应。

---

### 13.3 第二步，计算单个参数的贡献

假设固定

$$
X_1=x_1
$$

只让 $X_2$ 发生变化。

对所有可能的 $X_2$ 求平均：

$$
\mathbb E[Y|X_1=x_1]
=
\int_0^1 f(x_1,x_2)\,dx_2
$$

这个量叫作条件期望。

它表示当参数 1 已知时，响应平均是多少。

为了只保留参数 1 引起的偏离整体平均值的部分，定义：

$$
\boxed{
f_1(X_1)=
\mathbb E[Y|X_1]-f_0
}
$$

同样：

$$
\boxed{
f_2(X_2)=
\mathbb E[Y|X_2]-f_0
}
$$

由于减去了均值：

$$
\mathbb E[f_1]=0
$$

$$
\mathbb E[f_2]=0
$$

---

### 13.4 第三步，计算两个参数的交互作用

原函数为

$$
Y=f_0+f_1+f_2+f_{12}
$$

所以

$$
\boxed{
f_{12}=
Y-f_0-f_1-f_2
}
$$

把前面的结果代入：

$$
\boxed{
f_{12}=
Y-
\mathbb E[Y|X_1]
-
\mathbb E[Y|X_2]
+
\mathbb E[Y]
}
$$

交互作用表示仅通过两个参数分别产生的效应，无法解释的那部分输出变化。

---

### 13.5 第四步，为什么方差可以直接相加？

根据方差定义：

$$
\operatorname{Var}(Y)=
\mathbb E[(Y-f_0)^2]
$$

由于

$$
Y-f_0=f_1+f_2+f_{12}
$$

代入：

$$
\operatorname{Var}(Y)=
\mathbb E[(f_1+f_2+f_{12})^2]
$$

展开：

$$
\begin{aligned}
\operatorname{Var}(Y)
={}&\mathbb E[f_1^2]
+\mathbb E[f_2^2]
+\mathbb E[f_{12}^2]\\
&+2\mathbb E[f_1f_2]\\
&+2\mathbb E[f_1f_{12}]\\
&+2\mathbb E[f_2f_{12}]
\end{aligned}
$$

在输入相互独立的条件下：

$$
\mathbb E[f_1f_2]
=
\mathbb E[f_1]\mathbb E[f_2]=0
$$

再看

$$
\mathbb E[f_1f_{12}]
$$

我们先计算给定 $X_1$ 时的条件期望：

$$
\mathbb E[f_{12}|X_1]
=
\mathbb E[Y|X_1]-f_0-f_1-\mathbb E[f_2|X_1]
$$

由于输入独立：

$$
\mathbb E[f_2|X_1]=\mathbb E[f_2]=0
$$

又因为

$$
f_1=\mathbb E[Y|X_1]-f_0
$$

所以

$$
\mathbb E[f_{12}|X_1]=0
$$

因此

$$
\begin{aligned}
\mathbb E[f_1f_{12}]
&=
\mathbb E\left[
f_1\mathbb E[f_{12}|X_1]
\right]\\
&=0
\end{aligned}
$$

同理：

$$
\mathbb E[f_2f_{12}]=0
$$

于是所有交叉项都消失：

$$
\boxed{
\operatorname{Var}(Y)=
\mathbb E[f_1^2]+
\mathbb E[f_2^2]+
\mathbb E[f_{12}^2]
}
$$

定义

$$
V_1=\mathbb E[f_1^2]
$$

$$
V_2=\mathbb E[f_2^2]
$$

$$
V_{12}=\mathbb E[f_{12}^2]
$$

最终：

$$
\boxed{
V=V_1+V_2+V_{12}
}
$$

你会发现这里与上一阶段的 POD 有相似之处。

POD 分解中，由于空间基函数正交，各个模态平方能量可以相加。

Sobol 分解中，由于函数分量在概率内积下正交，各个参数的方差贡献可以相加。

---

## 第十四章 一阶 Sobol 指数与总效应指数

### 14.1 一阶灵敏度指数

第一个参数单独产生的方差：

$$
V_1=
\mathbb E[f_1^2]
$$

根据之前定义：

$$
f_1=\mathbb E[Y|X_1]-\mathbb E[Y]
$$

所以

$$
V_1=
\operatorname{Var}_{X_1}
\left(
\mathbb E[Y|X_1]
\right)
$$

除以总方差：

$$
\boxed{
S_1=
\frac{
\operatorname{Var}_{X_1}
(\mathbb E[Y|X_1])
}{
\operatorname{Var}(Y)
}
}
$$

推广到任意参数：

$$
\boxed{
S_i=
\frac{
\operatorname{Var}_{X_i}
(\mathbb E[Y|X_i])
}{
\operatorname{Var}(Y)
}
}
$$

如果

$$
S_i=0.6
$$

表示该参数自身可以解释输出总方差的 60%。

---

### 14.2 二阶灵敏度指数

对于两个参数的交互作用：

$$
\boxed{
S_{12}=\frac{V_{12}}{V}
}
$$

因此两个输入情况下：

$$
S_1+S_2+S_{12}=1
$$

对于四个输入参数，还会存在：

$$
S_{12},S_{13},S_{14},S_{23},S_{24},S_{34}
$$

以及三阶、四阶交互项。

因此，一阶指数之和通常不一定等于 1。

---

### 14.3 总效应指数

假设只有两个参数：

$$
V=V_1+V_2+V_{12}
$$

参数 1 的全部贡献包括：

$$
V_1+V_{12}
$$

因此

$$
S_{T_1}=
\frac{V_1+V_{12}}{V}
$$

因为

$$
V_1+V_{12}=V-V_2
$$

所以

$$
S_{T_1}=1-\frac{V_2}{V}
$$

即

$$
S_{T_1}
=
1-
\frac{
\operatorname{Var}_{X_2}
(\mathbb E[Y|X_2])
}{V}
$$

推广到多个参数：

$$
\boxed{
S_{T_i}=
1-
\frac{
\operatorname{Var}_{X_{\sim i}}
(\mathbb E[Y|X_{\sim i}])
}{
\operatorname{Var}(Y)
}
}
$$

其中

$$
X_{\sim i}
$$

表示除 $X_i$ 外的所有其他参数。

利用全方差公式，还可以写成

$$
\boxed{
S_{T_i}=
\frac{
\mathbb E_{X_{\sim i}}
[\operatorname{Var}_{X_i}(Y|X_{\sim i})]
}{
\operatorname{Var}(Y)
}
}
$$

它的直观理解是：

保持其他参数不变，只改变第 $i$ 个参数，观察输出方差，然后对所有其他参数组合求平均。

因此：

$$
\boxed{
S_{T_i}-S_i
}
$$

代表该参数所参与的全部高阶交互贡献。

这里应区分参数交互和参数统计相关性。标准 Sobol 分解通常假定输入参数相互独立，交互项来自正演函数的联合依赖。

---

## 第十五章 手算一次完整的 Sobol 全局灵敏度分析

这是理解论文 Fig. 11、Fig. 12 的关键。

### 15.1 建立一个简化的大地电磁响应函数

假设两个标准化参数分别代表：

$$
X=\text{围岩电导率参数}
$$

$$
Y=\text{盖层电导率参数}
$$

二者都可以取

$$
-1,\quad1
$$

并且相互独立、等概率。

定义一个人工构造的标量响应函数：

$$
\boxed{
F(X,Y)=10+2X+Y+XY
}
$$

其中：

- 10 代表背景响应。
- $2X$ 代表围岩单独产生的影响。
- $Y$ 代表盖层单独产生的影响。
- $XY$ 代表两者交互作用。

---

### 15.2 计算所有可能的响应

第一种情况：

$$
X=-1,\quad Y=-1
$$

$$
F=10-2-1+1=8
$$

第二种情况：

$$
X=-1,\quad Y=1
$$

$$
F=10-2+1-1=8
$$

第三种情况：

$$
X=1,\quad Y=-1
$$

$$
F=10+2-1-1=10
$$

第四种情况：

$$
X=1,\quad Y=1
$$

$$
F=10+2+1+1=14
$$

得到响应表：

| 围岩参数 $X$ | 盖层参数 $Y=-1$ | 盖层参数 $Y=1$ | 行平均 |
|---|---:|---:|---:|
| -1 | 8 | 8 | 8 |
| 1 | 10 | 14 | 12 |
| 列平均 | 9 | 11 | 10 |

---

### 15.3 计算总方差

平均值：

$$
\overline F=
\frac{8+8+10+14}{4}=10
$$

总方差：

$$
V=
\frac{
(8-10)^2+
(8-10)^2+
(10-10)^2+
(14-10)^2
}{4}
$$

因此

$$
V=\frac{4+4+0+16}{4}
$$

得到

$$
\boxed{V=6}
$$

---

### 15.4 计算围岩的一阶指数

固定 $X=-1$，对盖层参数取平均：

$$
\mathbb E[F|X=-1]=\frac{8+8}{2}=8
$$

固定 $X=1$：

$$
\mathbb E[F|X=1]=\frac{10+14}{2}=12
$$

所以条件均值为

$$
[8,12]
$$

计算方差：

$$
V_X=
\frac{
(8-10)^2+
(12-10)^2
}{2}
$$

得到

$$
V_X=4
$$

因此

$$
\boxed{
S_X=\frac46=66.67\%
}
$$

---

### 15.5 计算盖层的一阶指数

固定 $Y=-1$：

$$
\mathbb E[F|Y=-1]=\frac{8+10}{2}=9
$$

固定 $Y=1$：

$$
\mathbb E[F|Y=1]=\frac{8+14}{2}=11
$$

条件均值为

$$
[9,11]
$$

方差：

$$
V_Y=
\frac{
(9-10)^2+
(11-10)^2
}{2}=1
$$

所以

$$
\boxed{
S_Y=\frac16=16.67\%
}
$$

---

### 15.6 计算交互作用

根据方差分解：

$$
V=V_X+V_Y+V_{XY}
$$

代入：

$$
6=4+1+V_{XY}
$$

得到

$$
V_{XY}=1
$$

所以

$$
\boxed{
S_{XY}=\frac16=16.67\%
}
$$

---

### 15.7 计算总效应指数

围岩总效应：

$$
S_{T_X}=
\frac{V_X+V_{XY}}{V}
$$

$$
\boxed{
S_{T_X}=\frac56=83.33\%
}
$$

盖层总效应：

$$
S_{T_Y}=
\frac{V_Y+V_{XY}}{V}
$$

$$
\boxed{
S_{T_Y}=\frac26=33.33\%
}
$$

最终结果：

| 地下参数 | 一阶灵敏度 | 总效应灵敏度 | 交互贡献 |
|---|---:|---:|---:|
| 围岩 | 66.67% | 83.33% | 16.67% |
| 盖层 | 16.67% | 33.33% | 16.67% |

```text
围岩一阶   ████████████████████          66.67%
围岩总效应 █████████████████████████     83.33%

盖层一阶   █████                         16.67%
盖层总效应 ██████████                    33.33%
```

为什么总效应指数之和超过了 100%？

因为两个参数的总效应都包含共同的交互项：

$$
S_{T_X}+S_{T_Y}
=
S_X+S_Y+2S_{XY}
$$

交互贡献被分别计入两个参数。

所以总效应指数之和可以超过 1。

现在再看原论文 Fig. 11 和 Fig. 12 中的一阶指数和总效应指数，你应该能够理解每根柱子的数学含义了。

---

## 第十六章 实际中如何计算百万次 Sobol 灵敏度？

前面我们只有两个参数，每个参数只有两种取值，因此可以直接穷举。

但是论文具有四个连续变化的电导率参数。

如果每个参数取 100 个数值，穷举需要

$$
100^4=100000000
$$

即一亿次正演。

因此必须采用数值采样方法。

---

### 16.1 构建两个采样矩阵

设地下模型有 $p$ 个参数，每次基础采样数量为 $N$。

构建两组采样矩阵：

$$
\boldsymbol A=
\begin{bmatrix}
a_{11}&a_{12}&\cdots&a_{1p}\\
a_{21}&a_{22}&\cdots&a_{2p}\\
\vdots&\vdots&\ddots&\vdots\\
a_{N1}&a_{N2}&\cdots&a_{Np}
\end{bmatrix}
$$

$$
\boldsymbol B=
\begin{bmatrix}
b_{11}&b_{12}&\cdots&b_{1p}\\
b_{21}&b_{22}&\cdots&b_{2p}\\
\vdots&\vdots&\ddots&\vdots\\
b_{N1}&b_{N2}&\cdots&b_{Np}
\end{bmatrix}
$$

注意这里的 A、B 是采样矩阵，与前面的有限元矩阵和 POD 系数矩阵没有关系。

假设参数数量为 3。

对于第一组样本：

$$
A_j=[a_1,a_2,a_3]
$$

$$
B_j=[b_1,b_2,b_3]
$$

如果我们希望研究第二个参数的作用，就将 A 中第二列替换为 B 中第二列：

$$
\boxed{
A_{B,j}^{(2)}=
[a_1,b_2,a_3]
}
$$

于是两组模型：

$$
[a_1,a_2,a_3]
$$

$$
[a_1,b_2,a_3]
$$

只有第二个参数不同。

通过比较它们的正演响应，就可以研究第二个参数对输出的影响。

---

### 16.2 总效应指数的采样公式如何推导？

假设其他参数已经固定，只改变参数 $X_i$，独立地取两次响应：

$$
Y_1=f(X_{\sim i},X_i)
$$

$$
Y_2=f(X_{\sim i},X_i')
$$

两者具有相同的条件均值和条件方差。

计算差值平方的条件期望：

$$
\mathbb E[(Y_1-Y_2)^2|X_{\sim i}]
$$

展开：

$$
=
\mathbb E[Y_1^2|X_{\sim i}]
+
\mathbb E[Y_2^2|X_{\sim i}]
-
2\mathbb E[Y_1Y_2|X_{\sim i}]
$$

由于在给定其他参数后两次采样独立：

$$
\mathbb E[Y_1Y_2|X_{\sim i}]
=
\mathbb E[Y_1|X_{\sim i}]^2
$$

所以：

$$
\mathbb E[(Y_1-Y_2)^2|X_{\sim i}]
=
2\operatorname{Var}(Y|X_{\sim i})
$$

两边再对其他参数求平均：

$$
\boxed{
\mathbb E[\operatorname{Var}(Y|X_{\sim i})]
=
\frac12\mathbb E[(Y_1-Y_2)^2]
}
$$

因此总效应指数可以数值估算为：

$$
\boxed{
\widehat S_{T_i}
=
\frac{
\displaystyle\frac1{2N}
\sum_{j=1}^{N}
\left[
f(A_j)-f(A_{B,j}^{(i)})
\right]^2
}{
\widehat{\operatorname{Var}}(Y)
}
}
$$

一阶指数的一种常用估计式为

$$
\boxed{
\widehat S_i=
\frac{
\displaystyle\frac1N
\sum_{j=1}^{N}
f(B_j)
\left[
f(A_{B,j}^{(i)})-f(A_j)
\right]
}{
\widehat{\operatorname{Var}}(Y)
}
}
$$

论文采用的 SALib 库中可以查看对应的[一阶及总效应指数计算实现](https://salib.readthedocs.io/en/latest/_modules/SALib/analyze/sobol.html)。

---

### 16.3 原论文为什么需要 131 万次正演？

论文采用基础采样量

$$
N=2^{17}=131072
$$

参数数量

$$
p=4
$$

当采用包含二阶采样矩阵的 Saltelli 设计时：

$$
N_{\mathrm{eval}}=N(2p+2)
$$

其中：

- 两组基础矩阵 A、B。
- $p$ 组从 A 替换对应参数的混合矩阵。
- $p$ 组从 B 替换对应参数的混合矩阵。

所以

$$
N_{\mathrm{eval}}
=
131072(2\times4+2)
$$

得到

$$
\boxed{
N_{\mathrm{eval}}=1310720
}
$$

论文报告采用有限元模型估算需要约 106 个计算日，而使用 NI-RB 可以在其测试设备上不到 17 秒完成整个全局灵敏度分析。

这里补充修正前面一次讲解中的时间理解。我之前根据单样本预测时间简单相乘，得到约 4.6 分钟，这是逐样本调用的粗略估算。论文实际报告的完整批量灵敏度分析时间低于 17 秒，评价论文性能时应优先采用其报告的实际结果。

详见[论文全局灵敏度分析部分](https://academic.oup.com/gji/article/242/1/ggaf166/8129699)。

---

## 第十七章 如何理解原论文得到的地球物理结果？

论文设置的地下电导率范围如下。

| 地质单元 | 电导率范围（S/m） | 电阻率范围（Ω·m） |
|---|---:|---:|
| 围岩 SR | 0.001～0.02 | 50～1000 |
| 黏土盖层 CC | 0.5～2 | 0.5～2 |
| 上升流体区 UZ | 0.001～0.5 | 2～1000 |
| 深部热源 HS | 0.2～0.5 | 2～5 |

影响阈值为

$$
S_{\mathrm{threshold}}=0.01
$$

从原文 Fig. 11 和 Fig. 12 可得到以下认识。

#### 17.1 为什么围岩的灵敏度最大？

围岩占据较大的地下体积，而且靠近地表测点。

当围岩电导率改变时，电磁场的整体传播、衰减及电流分布都会发生变化。

从第一阶段的有限元表达式：

$$
\boldsymbol A=
\boldsymbol K-i\omega\mu_0\boldsymbol M_\sigma
$$

可以看到：

$$
(M_\sigma)_{ij}
=
\int_\Omega\sigma N_iN_j\,d\Omega
$$

大范围围岩电导率的改变会影响许多单元的矩阵元素，因此可能产生明显的整体响应变化。

#### 17.2 为什么固定围岩之后其他异常体的重要性会提高？

考虑一个简化的方差分解：

$$
V_{\mathrm{total}}=
V_{\mathrm{SR}}+
V_{\mathrm{CC}}+
V_{\mathrm{UZ}}+
V_{\mathrm{HS}}+
V_{\mathrm{interaction}}
$$

如果围岩贡献非常大，其他参数的相对贡献就会受到总方差分母的影响。

固定围岩之后，需要在新的条件参数空间中重新计算方差。

此时剩余参数的相对贡献可能显著提高，同时交互项也可能改变。

#### 17.3 为什么导电围岩会降低深部热源的可探测性？

可以从大地电磁趋肤深度做定性理解：

$$
\delta=
\sqrt{\frac{2\rho}{\omega\mu_0}}
$$

代入

$$
\omega=2\pi f
$$

得到常用的近似表达式：

$$
\boxed{
\delta\approx503\sqrt{\frac{\rho}{f}}
\ \mathrm m
}
$$

在论文重点分析的 1 Hz 条件下：

| 围岩电导率 | 电阻率 | 均匀半空间趋肤深度 |
|---|---:|---:|
| 0.001 S/m | 1000 Ω·m | 15.91 km |
| 0.005 S/m | 200 Ω·m | 7.11 km |
| 0.02 S/m | 50 Ω·m | 3.56 km |

论文的深部热源位于约 6 km 的深度。

因此，当围岩电导率较高时，电磁场对深部结构的响应可能受到更强衰减。

这与原论文 TE 模式中，当围岩电导率提高到 $0.02\ \mathrm{S/m}$ 后，黏土盖层成为主要影响单元的结果具有一致的物理解释。

需要注意，趋肤深度来自均匀半空间模型，在复杂二维地热系统中只能作为定性参考。

---

## 第六阶段：NI-RB 快速 Jacobian 与大地电磁反演

**这一阶段是我认为对你后续大地电磁研究最有价值的扩展方向。**

论文已经完成了快速正演代理模型和全局灵敏度分析。

但对于实际的 ModEM、FEMTIC 或 SimPEG 反演研究，我们还希望获得：

$$
\boxed{
\boldsymbol J=
\frac{\partial\boldsymbol d}
{\partial\boldsymbol m}
}
$$

下面从传统有限元 Jacobian 开始，一直推导到 NI-RB 的解析 Jacobian 和 Gauss–Newton 反演。

---

## 第十八章 传统大地电磁有限元 Jacobian 如何推导？

### 18.1 从有限元方程开始

第一阶段已经得到：

$$
\boxed{
\boldsymbol A(\boldsymbol m)
\boldsymbol u(\boldsymbol m)
=
\boldsymbol b(\boldsymbol m)
}
$$

其中：

- $\boldsymbol A$ 为有限元系统矩阵。
- $\boldsymbol u$ 为地下电磁场。
- $\boldsymbol b$ 为激励及边界贡献。
- $\boldsymbol m$ 为地下电性模型参数。

现在我们希望知道：

如果改变第 $j$ 个地下模型参数，整个地下电磁场会发生怎样的变化？

即求：

$$
\frac{\partial\boldsymbol u}{\partial m_j}
$$

---

### 18.2 对有限元方程两边求导

原式：

$$
\boldsymbol A\boldsymbol u=\boldsymbol b
$$

由于 $\boldsymbol A$ 和 $\boldsymbol u$ 都依赖参数 $m_j$，根据乘积求导法则：

$$
\frac{\partial}{\partial m_j}
(\boldsymbol A\boldsymbol u)
=
\frac{\partial\boldsymbol A}{\partial m_j}
\boldsymbol u
+
\boldsymbol A
\frac{\partial\boldsymbol u}{\partial m_j}
$$

因此

$$
\frac{\partial\boldsymbol A}{\partial m_j}
\boldsymbol u
+
\boldsymbol A
\frac{\partial\boldsymbol u}{\partial m_j}
=
\frac{\partial\boldsymbol b}{\partial m_j}
$$

移项：

$$
\boldsymbol A
\frac{\partial\boldsymbol u}{\partial m_j}
=
\frac{\partial\boldsymbol b}{\partial m_j}
-
\frac{\partial\boldsymbol A}{\partial m_j}
\boldsymbol u
$$

所以

$$
\boxed{
\frac{\partial\boldsymbol u}{\partial m_j}
=
\boldsymbol A^{-1}
\left(
\frac{\partial\boldsymbol b}{\partial m_j}
-
\frac{\partial\boldsymbol A}{\partial m_j}
\boldsymbol u
\right)
}
$$

如果右端激励与模型参数无关：

$$
\frac{\partial\boldsymbol b}{\partial m_j}=0
$$

则

$$
\boxed{
\frac{\partial\boldsymbol u}{\partial m_j}
=
-\boldsymbol A^{-1}
\frac{\partial\boldsymbol A}{\partial m_j}
\boldsymbol u
}
$$

这就是传统有限元正演灵敏度方程的基本形式。

---

### 18.3 系统矩阵关于电导率的导数如何计算？

考虑 TE 模式：

$$
\boldsymbol A=
\boldsymbol K-i\omega\mu_0\boldsymbol M_\sigma
$$

假设模型由 $p$ 个电性单元组成：

$$
\sigma(y,z)=
\sum_{j=1}^{p}
\sigma_j\chi_j(y,z)
$$

其中

$$
\chi_j(y,z)=
\begin{cases}
1,&(y,z)\in\Omega_j\\
0,&(y,z)\notin\Omega_j
\end{cases}
$$

这个 $\chi_j$ 称为示性函数，用于标明第 $j$ 个地下区域的位置。

将电导率表达式代入质量矩阵：

$$
(M_\sigma)_{kl}
=
\int_\Omega
\left(
\sum_{j=1}^{p}
\sigma_j\chi_j
\right)N_kN_l\,d\Omega
$$

交换求和与积分：

$$
=
\sum_{j=1}^{p}
\sigma_j
\int_{\Omega_j}N_kN_l\,d\Omega
$$

定义

$$
(M_j)_{kl}
=
\int_{\Omega_j}N_kN_l\,d\Omega
$$

于是

$$
\boxed{
\boldsymbol M_\sigma=
\sum_{j=1}^{p}
\sigma_j\boldsymbol M_j
}
$$

有限元矩阵变成

$$
\boldsymbol A=
\boldsymbol K-
i\omega\mu_0
\sum_{j=1}^{p}
\sigma_j\boldsymbol M_j
$$

现在对某一个电导率 $\sigma_j$ 求偏导：

$$
\boxed{
\frac{\partial\boldsymbol A}
{\partial\sigma_j}
=
-i\omega\mu_0\boldsymbol M_j
}
$$

因此当右端与参数无关时：

$$
\frac{\partial\boldsymbol u}{\partial\sigma_j}
=
-\boldsymbol A^{-1}
(-i\omega\mu_0\boldsymbol M_j)
\boldsymbol u
$$

得到

$$
\boxed{
\frac{\partial\boldsymbol u}
{\partial\sigma_j}
=
i\omega\mu_0
\boldsymbol A^{-1}
\boldsymbol M_j
\boldsymbol u
}
$$

通过每一个参数直接进行这种计算，通常需要大量线性方程组求解。

传统反演程序还会使用伴随法、矩阵分解复用等技术降低计算成本。

---

## 第十九章 NI-RB 的 Jacobian 如何计算？

### 19.1 从 NI-RB 正演公式出发

前面我们已经得到：

$$
\widehat{\boldsymbol d}(\boldsymbol m)
=
\overline{\boldsymbol d}
+
\boldsymbol D
\boldsymbol\Psi_r
\boldsymbol a(\boldsymbol m)
$$

其中：

- $\overline{\boldsymbol d}$ 是训练响应均值。
- $\boldsymbol D$ 是数据逆缩放矩阵。
- $\boldsymbol\Psi_r$ 是离线计算好的 POD 基函数矩阵。
- $\boldsymbol a(\boldsymbol m)$ 是机器学习预测的系数。

对于固定训练好的代理模型，前三者都是固定的。

因此只需要对最后一个系数向量求导。

对第 $j$ 个参数求偏导：

$$
\frac{\partial\widehat{\boldsymbol d}}
{\partial m_j}
=
\frac{\partial}{\partial m_j}
\left[
\overline{\boldsymbol d}
+
\boldsymbol D\boldsymbol\Psi_r
\boldsymbol a(\boldsymbol m)
\right]
$$

常数项求导等于零：

$$
\frac{\partial\overline{\boldsymbol d}}
{\partial m_j}=0
$$

所以

$$
\boxed{
\frac{\partial\widehat{\boldsymbol d}}
{\partial m_j}
=
\boldsymbol D\boldsymbol\Psi_r
\frac{\partial\boldsymbol a}
{\partial m_j}
}
$$

将所有参数放在一起：

$$
\boxed{
\boldsymbol J_{\mathrm{NI-RB}}
=
\boldsymbol D\boldsymbol\Psi_r
\boldsymbol J_a
}
$$

其中

$$
\boldsymbol J_a=
\begin{bmatrix}
\frac{\partial a_1}{\partial m_1}&
\cdots&
\frac{\partial a_1}{\partial m_p}\\
\vdots&\ddots&\vdots\\
\frac{\partial a_r}{\partial m_1}&
\cdots&
\frac{\partial a_r}{\partial m_p}
\end{bmatrix}
$$

---

### 19.2 从矩阵维度理解它的优势

假设：

- 地表响应数量为 1000。
- 地下模型参数数量为 100。
- 保留 POD 基函数数量为 10。

那么

$$
\underbrace{
\boldsymbol J_{\mathrm{NI-RB}}
}_{1000\times100}
=
\underbrace{
\boldsymbol D\boldsymbol\Psi_r
}_{1000\times10}
\underbrace{
\boldsymbol J_a
}_{10\times100}
$$

只要获得 10 个 POD 系数对 100 个模型参数的导数，就可以通过基函数映射到整个数据空间。

这意味着机器学习导数计算可以集中在较低维的系数空间中。

---

## 第二十章 手推 Matérn 核函数的解析导数

这部分直接决定能否将论文 GPR 代理模型用于梯度反演。

### 20.1 从 GPR 预测公式开始

训练结束后：

$$
\widehat a_l(\boldsymbol m)
=
\boldsymbol k(\boldsymbol m)^T
\boldsymbol\alpha_l
$$

其中

$$
\boldsymbol\alpha_l=
(\boldsymbol K+\sigma_n^2\boldsymbol I)^{-1}
\boldsymbol y_l
$$

已经在离线阶段计算完成。

将预测公式展开：

$$
\widehat a_l(\boldsymbol m)
=
\sum_{n=1}^{N}
\alpha_{nl}
k(\boldsymbol m,\boldsymbol m_n)
$$

因为 $\alpha_{nl}$ 与新输入参数无关：

$$
\boxed{
\frac{\partial\widehat a_l}
{\partial m_j}
=
\sum_{n=1}^{N}
\alpha_{nl}
\frac{\partial k(\boldsymbol m,\boldsymbol m_n)}
{\partial m_j}
}
$$

现在只需要求核函数的导数。

---

### 20.2 第一步，对距离函数求导

定义：

$$
R=
\sqrt{
\sum_{p=1}^{P}
\frac{(m_p-m_p')^2}{\ell_p^2}
}
$$

两边平方：

$$
R^2=
\sum_{p=1}^{P}
\frac{(m_p-m_p')^2}{\ell_p^2}
$$

对 $m_j$ 求偏导：

$$
2R\frac{\partial R}{\partial m_j}
=
\frac{2(m_j-m_j')}{\ell_j^2}
$$

因此对于 $R>0$：

$$
\boxed{
\frac{\partial R}{\partial m_j}
=
\frac{m_j-m_j'}{\ell_j^2R}
}
$$

---

### 20.3 第二步，对 Matérn 核函数求导

核函数：

$$
k(R)=
\sigma_f^2
\left(
1+\sqrt5R+\frac53R^2
\right)e^{-\sqrt5R}
$$

为了方便，定义

$$
A(R)=1+\sqrt5R+\frac53R^2
$$

$$
B(R)=e^{-\sqrt5R}
$$

所以

$$
k(R)=\sigma_f^2A(R)B(R)
$$

根据乘积求导：

$$
\frac{dk}{dR}
=
\sigma_f^2(A'B+AB')
$$

分别计算：

$$
A'(R)=\sqrt5+\frac{10}{3}R
$$

$$
B'(R)=-\sqrt5e^{-\sqrt5R}
$$

代入：

$$
\begin{aligned}
\frac{dk}{dR}
=\sigma_f^2e^{-\sqrt5R}
\Bigg[
&\sqrt5+\frac{10}{3}R\\
&-\sqrt5
\left(
1+\sqrt5R+\frac53R^2
\right)
\Bigg]
\end{aligned}
$$

展开括号：

$$
=
\sigma_f^2e^{-\sqrt5R}
\left[
\sqrt5+\frac{10}{3}R
-\sqrt5-5R-\frac{5\sqrt5}{3}R^2
\right]
$$

常数项抵消：

$$
=
\sigma_f^2e^{-\sqrt5R}
\left[
-\frac53R-\frac{5\sqrt5}{3}R^2
\right]
$$

提取公因子：

$$
\boxed{
\frac{dk}{dR}
=
-\frac{5\sigma_f^2}{3}
R(1+\sqrt5R)e^{-\sqrt5R}
}
$$

---

### 20.4 第三步，利用链式法则

根据链式法则：

$$
\frac{\partial k}{\partial m_j}
=
\frac{dk}{dR}
\frac{\partial R}{\partial m_j}
$$

代入刚才两个公式：

$$
\frac{\partial k}{\partial m_j}
=
-\frac{5\sigma_f^2}{3}
R(1+\sqrt5R)e^{-\sqrt5R}
\frac{m_j-m_j'}{\ell_j^2R}
$$

分子分母中的 $R$ 抵消：

$$
\boxed{
\frac{\partial k}{\partial m_j}
=
-\frac{5\sigma_f^2}{3}
(1+\sqrt5R)e^{-\sqrt5R}
\frac{m_j-m_j'}{\ell_j^2}
}
$$

当两个参数位置重合时，上式通过连续延拓得到导数为零。

这就是 Matérn-$5/2$ 核函数的解析导数。

---

### 20.5 得到完整 NI-RB 解析 Jacobian

将核函数导数代入 POD 系数：

$$
\frac{\partial a_l}{\partial m_j}
=
-\frac{5\sigma_f^2}{3}
\sum_{n=1}^{N}
\alpha_{nl}
(1+\sqrt5R_n)e^{-\sqrt5R_n}
\frac{m_j-m_{nj}}{\ell_j^2}
$$

再代入 POD 基函数重构：

$$
\boxed{
\frac{\partial\widehat d_i}{\partial m_j}
=
D_{ii}
\sum_{l=1}^{r}
\psi_{il}
\frac{\partial a_l}{\partial m_j}
}
$$

这里假设输出缩放矩阵为对角矩阵。

如果输入也进行了归一化：

$$
\widetilde m_j=
\frac{m_j-\mu_j}{s_j}
$$

还需要继续使用链式法则：

$$
\boxed{
\frac{\partial\widehat d_i}{\partial m_j}
=
\frac{\partial\widehat d_i}
{\partial\widetilde m_j}
\frac1{s_j}
}
$$

这一步在实际编程中很容易遗漏。

---

## 第二十一章 解析求导如何验证？

继续使用第三阶段的高斯过程模型。

我们已经求得：

$$
\widehat{\boldsymbol d}(0.5)=
\begin{bmatrix}
1.3710969\\
2.6289031
\end{bmatrix}
$$

对相同的高斯过程使用上述核函数解析导数，得到：

$$
\boxed{
\boldsymbol J(0.5)=
\begin{bmatrix}
-1.0962876\\
1.0962876
\end{bmatrix}
}
$$

如何检查这个导数是否正确？

采用中心有限差分法：

$$
\boxed{
\frac{df}{dx}
\approx
\frac{f(x+h)-f(x-h)}{2h}
}
$$

这个公式可以通过 Taylor 展开得到。

$$
f(x+h)=
f(x)+hf'(x)+\frac{h^2}{2}f''(x)
+\frac{h^3}{6}f'''(x)+\cdots
$$

$$
f(x-h)=
f(x)-hf'(x)+\frac{h^2}{2}f''(x)
-\frac{h^3}{6}f'''(x)+\cdots
$$

两式相减：

$$
f(x+h)-f(x-h)
=
2hf'(x)+\frac{h^3}{3}f'''(x)+\cdots
$$

两边除以 $2h$：

$$
\frac{f(x+h)-f(x-h)}{2h}
=
f'(x)+\mathcal O(h^2)
$$

因此中心差分的截断误差为二阶。

我已经实际运行配套程序，得到以下结果：

| 差分步长 $h$ | 解析 Jacobian 与数值 Jacobian 最大绝对差 |
|---:|---:|
| $10^{-2}$ | $4.03\times10^{-5}$ |
| $10^{-3}$ | $4.03\times10^{-7}$ |
| $10^{-4}$ | $4.03\times10^{-9}$ |
| $10^{-5}$ | $3.31\times10^{-11}$ |

步长减小 10 倍，误差在该范围内大约减小 100 倍，与二阶中心差分的理论结果一致。

这里验证的是**代理模型解析导数的正确性**。后续还需要将其与有限元正演计算的真实物理 Jacobian 对比。

---

## 第二十二章 复阻抗 Jacobian 如何转换为视电阻率和相位 Jacobian？

假设通过复数 NI-RB 已经获得：

$$
\frac{\partial Z}{\partial m_j}
$$

我们希望得到反演中常用的

$$
\frac{\partial\log_{10}\rho_a}{\partial m_j}
$$

和

$$
\frac{\partial\phi}{\partial m_j}
$$

### 22.1 视电阻率 Jacobian

根据

$$
\rho_a=
\frac{Z_R^2+Z_I^2}{\omega\mu_0}
$$

两边对模型参数求偏导：

$$
\frac{\partial\rho_a}{\partial m_j}
=
\frac1{\omega\mu_0}
\left(
2Z_R\frac{\partial Z_R}{\partial m_j}
+
2Z_I\frac{\partial Z_I}{\partial m_j}
\right)
$$

整理：

$$
\boxed{
\frac{\partial\rho_a}{\partial m_j}
=
\frac2{\omega\mu_0}
\operatorname{Re}
\left(
\overline Z
\frac{\partial Z}{\partial m_j}
\right)
}
$$

---

### 22.2 对数视电阻率 Jacobian

由于

$$
\log_{10}\rho_a=
\frac{\ln\rho_a}{\ln10}
$$

求导：

$$
\frac{\partial\log_{10}\rho_a}{\partial m_j}
=
\frac1{\rho_a\ln10}
\frac{\partial\rho_a}{\partial m_j}
$$

代入之前的视电阻率导数：

$$
=
\frac{2}{\rho_a\omega\mu_0\ln10}
\operatorname{Re}
\left(
\overline Z
\frac{\partial Z}{\partial m_j}
\right)
$$

因为

$$
\rho_a\omega\mu_0=|Z|^2
$$

所以

$$
=
\frac2{\ln10}
\operatorname{Re}
\left(
\frac{\overline Z}{|Z|^2}
\frac{\partial Z}{\partial m_j}
\right)
$$

又因为

$$
\frac{\overline Z}{|Z|^2}=\frac1Z
$$

最终

$$
\boxed{
\frac{\partial\log_{10}\rho_a}{\partial m_j}
=
\frac2{\ln10}
\operatorname{Re}
\left(
\frac1Z\frac{\partial Z}{\partial m_j}
\right)
}
$$

---

### 22.3 相位 Jacobian

第四阶段已经推导过：

$$
d\phi=
\operatorname{Im}\left(\frac{dZ}{Z}\right)
$$

所以

$$
\boxed{
\frac{\partial\phi}{\partial m_j}
=
\operatorname{Im}
\left(
\frac1Z\frac{\partial Z}{\partial m_j}
\right)
}
$$

如果反演程序采用角度：

$$
\boxed{
\frac{\partial\phi_{\mathrm{deg}}}{\partial m_j}
=
\frac{180}{\pi}
\operatorname{Im}
\left(
\frac1Z\frac{\partial Z}{\partial m_j}
\right)
}
$$

---

### 22.4 电导率 Jacobian 与电阻率 Jacobian 的转换

实际大地电磁反演又经常采用

$$
m_j=\log_{10}\rho_j
$$

因为

$$
\rho_j=10^{m_j}
$$

所以

$$
\sigma_j=\frac1{\rho_j}=10^{-m_j}
$$

求导：

$$
\frac{\partial\sigma_j}{\partial m_j}
=
-\ln10\cdot10^{-m_j}
$$

即

$$
\boxed{
\frac{\partial\sigma_j}{\partial m_j}
=
-\ln10\cdot\sigma_j
}
$$

根据链式法则：

$$
\boxed{
\frac{\partial Z}{\partial\log_{10}\rho_j}
=
-\ln10\cdot\sigma_j
\frac{\partial Z}{\partial\sigma_j}
}
$$

如果使用自然对数电阻率

$$
m_j=\ln\rho_j
$$

则

$$
\boxed{
\frac{\partial Z}{\partial\ln\rho_j}
=
-\sigma_j
\frac{\partial Z}{\partial\sigma_j}
}
$$

这是将论文电导率参数化方法移植到实际电阻率反演程序时必须注意的关系。

---

## 第二十三章 从最小二乘法推导 Gauss–Newton 反演

### 23.1 正演与反演的区别

正演：

$$
\boxed{
\boldsymbol m
\longrightarrow
\mathcal F(\boldsymbol m)
=
\boldsymbol d
}
$$

已知地下电阻率，计算地表响应。

反演：

$$
\boxed{
\boldsymbol d_{\mathrm{obs}}
\longrightarrow
\boldsymbol m
}
$$

已知地表观测数据，希望恢复地下电阻率。

由于反问题具有非唯一性和不适定性，我们通常构造一个目标函数，通过优化逐步寻找合理的地下模型。

---

### 23.2 从最简单的反演目标函数开始

假设观测数据为

$$
\boldsymbol d_{\mathrm{obs}}
$$

当前地下模型的预测数据为

$$
\boldsymbol d_{\mathrm{pred}}
=
\mathcal F(\boldsymbol m)
$$

定义数据残差：

$$
\boxed{
\boldsymbol r(\boldsymbol m)
=
\mathcal F(\boldsymbol m)-
\boldsymbol d_{\mathrm{obs}}
}
$$

定义目标函数：

$$
\boxed{
\Phi_d(\boldsymbol m)
=
\frac12
\|\boldsymbol r(\boldsymbol m)\|_2^2
}
$$

为什么前面加 $1/2$？

因为后面求导将产生一个系数 2，二者可以抵消，使公式更简洁。

---

### 23.3 推导数据目标函数的梯度

展开目标函数：

$$
\Phi_d=
\frac12
\sum_{i=1}^{N_d}
\left[
F_i(\boldsymbol m)-d_i^{\mathrm{obs}}
\right]^2
$$

对第 $j$ 个参数求偏导：

$$
\frac{\partial\Phi_d}{\partial m_j}
=
\frac12
\sum_i
2(F_i-d_i^{\mathrm{obs}})
\frac{\partial F_i}{\partial m_j}
$$

得到

$$
\frac{\partial\Phi_d}{\partial m_j}
=
\sum_i r_iJ_{ij}
$$

按照矩阵乘法的定义：

$$
\boxed{
\nabla\Phi_d=
\boldsymbol J^T\boldsymbol r
}
$$

这就是反演梯度的来源。

如果考虑不同测点的数据误差，定义数据权重矩阵：

$$
\boldsymbol W_d=
\begin{bmatrix}
1/\epsilon_1&0&\cdots\\
0&1/\epsilon_2&\cdots\\
\vdots&\vdots&\ddots
\end{bmatrix}
$$

其中 $\epsilon_i$ 是对应数据的不确定性尺度。

目标函数变成

$$
\Phi_d=
\frac12\|\boldsymbol W_d\boldsymbol r\|^2
$$

相应梯度：

$$
\boxed{
\nabla\Phi_d=
\boldsymbol J^T
\boldsymbol W_d^T
\boldsymbol W_d
\boldsymbol r
}
$$

---

### 23.4 为什么还需要模型正则化？

假设有两个地下模型：

$$
\boldsymbol m_1,\quad\boldsymbol m_2
$$

虽然它们电阻率分布差异很大，却可能产生十分接近的地表响应：

$$
\mathcal F(\boldsymbol m_1)
\approx
\mathcal F(\boldsymbol m_2)
$$

仅依靠数据拟合，可能无法确定哪个模型更合理。

因此引入模型正则化项：

$$
\Phi_m=
\frac12
\|\boldsymbol W_m
(\boldsymbol m-\boldsymbol m_{\mathrm{ref}})
\|^2
$$

其中：

- $\boldsymbol m_{\mathrm{ref}}$ 为参考模型。
- $\boldsymbol W_m$ 可以描述模型偏离程度或空间粗糙度。

例如一维情况下：

$$
\boldsymbol W_m=
\begin{bmatrix}
-1&1&0\\
0&-1&1
\end{bmatrix}
$$

对于

$$
\boldsymbol m=
\begin{bmatrix}
m_1\\m_2\\m_3
\end{bmatrix}
$$

有

$$
\boldsymbol W_m\boldsymbol m=
\begin{bmatrix}
m_2-m_1\\
m_3-m_2
\end{bmatrix}
$$

平方求和：

$$
\|\boldsymbol W_m\boldsymbol m\|^2
=
(m_2-m_1)^2+(m_3-m_2)^2
$$

因此该项会惩罚相邻网格之间过大的差异。

完整反演目标函数：

$$
\boxed{
\begin{aligned}
\Phi(\boldsymbol m)
={}&
\frac12
\|\boldsymbol W_d[
\mathcal F(\boldsymbol m)-
\boldsymbol d_{\mathrm{obs}}
]\|^2\\
&+
\frac{\lambda}{2}
\|\boldsymbol W_m
(\boldsymbol m-\boldsymbol m_{\mathrm{ref}})
\|^2
\end{aligned}
}
$$

其中

$$
\lambda
$$

控制数据拟合和模型约束之间的权衡。

---

### 23.5 利用 Taylor 展开将非线性问题线性化

假设当前模型为

$$
\boldsymbol m_k
$$

希望计算一个模型修正量

$$
\Delta\boldsymbol m
$$

使得更新后的模型为

$$
\boldsymbol m_{k+1}=
\boldsymbol m_k+\Delta\boldsymbol m
$$

对正演函数进行一阶 Taylor 展开：

$$
\boxed{
\mathcal F(\boldsymbol m_k+\Delta\boldsymbol m)
\approx
\mathcal F(\boldsymbol m_k)
+
\boldsymbol J_k\Delta\boldsymbol m
}
$$

因此新的残差近似为

$$
\boldsymbol r_{k+1}
\approx
\boldsymbol r_k+
\boldsymbol J_k\Delta\boldsymbol m
$$

代入目标函数：

$$
\begin{aligned}
\Phi(\Delta\boldsymbol m)
\approx{}&
\frac12
\|\boldsymbol W_d
(\boldsymbol r_k+\boldsymbol J_k\Delta\boldsymbol m)
\|^2\\
&+
\frac{\lambda}{2}
\|\boldsymbol W_m
(\boldsymbol m_k+
\Delta\boldsymbol m-
\boldsymbol m_{\mathrm{ref}})
\|^2
\end{aligned}
$$

现在未知量已经变成了

$$
\Delta\boldsymbol m
$$

---

### 23.6 求解最优模型更新量

对模型修正量求导：

$$
\begin{aligned}
\frac{\partial\Phi}
{\partial\Delta\boldsymbol m}
={}&
\boldsymbol J_k^T\boldsymbol W_d^T\boldsymbol W_d
(\boldsymbol r_k+\boldsymbol J_k\Delta\boldsymbol m)\\
&+
\lambda\boldsymbol W_m^T\boldsymbol W_m
(\boldsymbol m_k+
\Delta\boldsymbol m-
\boldsymbol m_{\mathrm{ref}})
\end{aligned}
$$

令其等于零。

将含有 $\Delta\boldsymbol m$ 的项放在左边：

$$
\boxed{
\begin{aligned}
&\left[
\boldsymbol J_k^T
\boldsymbol W_d^T\boldsymbol W_d
\boldsymbol J_k
+
\lambda\boldsymbol W_m^T\boldsymbol W_m
\right]\Delta\boldsymbol m\\
={}&
-\boldsymbol J_k^T
\boldsymbol W_d^T\boldsymbol W_d
\boldsymbol r_k\\
&-
\lambda\boldsymbol W_m^T\boldsymbol W_m
(\boldsymbol m_k-\boldsymbol m_{\mathrm{ref}})
\end{aligned}
}
$$

这就是正则化 Gauss–Newton 反演方程。

简写为：

$$
\boxed{
\boldsymbol H_{\mathrm{GN}}
\Delta\boldsymbol m
=
-\boldsymbol g
}
$$

其中：

$$
\boldsymbol H_{\mathrm{GN}}
=
\boldsymbol J^T\boldsymbol W_d^T
\boldsymbol W_d\boldsymbol J
+
\lambda\boldsymbol W_m^T\boldsymbol W_m
$$

称为 Gauss–Newton 近似 Hessian 矩阵。

最后更新：

$$
\boxed{
\boldsymbol m_{k+1}
=
\boldsymbol m_k+
\alpha_k\Delta\boldsymbol m
}
$$

其中 $\alpha_k$ 是步长，可以通过线搜索确定。

---

## 第二十四章 亲手完成一次 NI-RB 反演迭代

现在我们将第三阶段训练好的 GPR 模型与第六阶段的反演理论结合。

这是整个教学过程中最完整的一次应用。

### 24.1 给定观测数据

假设两个测点的观测数据为

$$
\boldsymbol d_{\mathrm{obs}}=
\begin{bmatrix}
1.3\\2.7
\end{bmatrix}
$$

初始地下参数为

$$
x_0=0.5
$$

第三阶段已经通过 NI-RB 得到：

$$
\widehat{\boldsymbol d}(x_0)=
\begin{bmatrix}
1.371097\\
2.628903
\end{bmatrix}
$$

残差为

$$
\boldsymbol r=
\begin{bmatrix}
1.371097-1.3\\
2.628903-2.7
\end{bmatrix}
$$

所以

$$
\boxed{
\boldsymbol r=
\begin{bmatrix}
0.071097\\
-0.071097
\end{bmatrix}
}
$$

---

### 24.2 计算解析 Jacobian

前面已经计算得：

$$
\boldsymbol J=
\begin{bmatrix}
-1.096288\\
1.096288
\end{bmatrix}
$$

假设：

$$
W_d=I
$$

$$
W_m=1
$$

$$
\lambda=0.02
$$

$$
x_{\mathrm{ref}}=0
$$

此时 Gauss–Newton 更新公式为

$$
\boxed{
\Delta x=
-
\frac{
\boldsymbol J^T\boldsymbol r+
\lambda(x_0-x_{\mathrm{ref}})
}{
\boldsymbol J^T\boldsymbol J+\lambda
}
}
$$

---

### 24.3 计算分子

$$
\boldsymbol J^T\boldsymbol r=
(-1.096288)(0.071097)
+
(1.096288)(-0.071097)
$$

约等于

$$
-0.155886
$$

加入正则化梯度：

$$
\lambda(x_0-x_{\mathrm{ref}})
=
0.02\times0.5=0.01
$$

所以分子约为

$$
-0.145886
$$

---

### 24.4 计算分母

$$
\boldsymbol J^T\boldsymbol J
=
(-1.096288)^2+
(1.096288)^2
$$

约等于

$$
2.40369
$$

加入正则化：

$$
2.40369+0.02=2.42369
$$

---

### 24.5 计算模型更新量

所以

$$
\Delta x\approx
-\frac{-0.145886}{2.42369}
$$

得到

$$
\boxed{
\Delta x\approx0.060191
}
$$

更新地下参数：

$$
x_1=x_0+\Delta x
$$

因此

$$
\boxed{
x_1=0.560191
}
$$

---

### 24.6 重新使用 NI-RB 进行正演

将新的地下模型参数输入 GPR：

$$
x_1=0.560191
$$

重新预测 POD 系数并重构响应。

实际运行计算得到：

$$
\boxed{
\widehat{\boldsymbol d}(x_1)=
\begin{bmatrix}
1.307036\\
2.692964
\end{bmatrix}
}
$$

对比结果：

| 项目 | 初始模型 | 一次反演更新后 | 观测数据 |
|---|---:|---:|---:|
| 地下参数 | 0.500000 | 0.560191 | 未知 |
| 测点 P1 | 1.371097 | 1.307036 | 1.300000 |
| 测点 P2 | 2.628903 | 2.692964 | 2.700000 |
| 正则化目标函数 | 0.007555 | 0.003188 | — |

数据残差明显降低，正则化目标函数降低约 57.8%。

**到这里，我们已经从有限元物理正演出发，经过 POD、GPR、代理正演、解析 Jacobian，完整走通了一次代理模型辅助的 Gauss–Newton 反演迭代。**

---

## 第二十五章 将 NI-RB 引入真实二维、三维 MT 反演需要解决什么问题？

这一部分尤其关系到你后续的科研工作。

### 25.1 第一个问题：Jacobian 的秩限制

前面推导过：

$$
\boldsymbol J_{\mathrm{NI-RB}}
=
\boldsymbol D
\boldsymbol\Psi_r
\boldsymbol J_a
$$

矩阵乘积具有下面的性质：

$$
\operatorname{rank}(AB)
\leq
\min(\operatorname{rank}(A),\operatorname{rank}(B))
$$

为什么？

因为 $AB$ 中的每一列都是矩阵 $A$ 各列的线性组合，所以它能够表示的独立方向数量不会超过 $A$ 的列空间维数。

因此

$$
\boxed{
\operatorname{rank}
(\boldsymbol J_{\mathrm{NI-RB}})
\leq r
}
$$

假设实际二维 MT 模型包含：

$$
N_m=10000
$$

个未知电阻率单元，观测数据数量为

$$
N_d=2000
$$

如果将所有实数响应共同压缩到

$$
r=10
$$

个基函数，那么

$$
\operatorname{rank}(\boldsymbol J)\leq10
$$

这意味着数据项最多只能直接约束 10 个独立的模型扰动方向。

如果采用 $r$ 个复数基函数，并将复数输出转换为实部和虚部联合反演，则相应实数 Jacobian 的秩上限一般是 $2r$。

不同频率、极化模式使用独立的 POD 基后，联合 Jacobian 可以获得更多独立方向。

因此实际高维反演中，基函数保留数量必须同时考虑正演精度和可分辨的模型扰动方向。

---

### 25.2 第二个问题：正演误差小，是否代表灵敏度误差小？

假设真实正演函数为

$$
F(m)=m
$$

代理正演函数为

$$
\widehat F(m)=m+0.001\sin(1000m)
$$

两者最大绝对误差为

$$
|\widehat F-F|\leq0.001
$$

看起来正演预测已经非常准确。

但求导：

$$
F'(m)=1
$$

而

$$
\widehat F'(m)=
1+0.001\times1000\cos(1000m)
$$

即

$$
\boxed{
\widehat F'(m)=1+\cos(1000m)
}
$$

导数在 0 到 2 之间变化。

最大导数误差为

$$
|\widehat F'-F'|=1
$$

相对于真实导数，误差可以达到 100%。

因此：

$$
\boxed{
\text{正演预测精度高}
\;\not\Rightarrow\;
\text{Jacobian预测精度高}
}
$$

这也是将神经网络正演代理模型直接用于梯度反演时需要重点解决的数学问题。

---

### 25.3 第三个问题：POD 可能舍弃重要的深部异常信息

回顾第二阶段的例子：

$$
\boldsymbol S=
\begin{bmatrix}
3&2&1\\
1&2&3
\end{bmatrix}
$$

第一模态：

$$
\boldsymbol S^{[1]}=
\begin{bmatrix}
2&2&2\\
2&2&2
\end{bmatrix}
$$

第二模态：

$$
\boldsymbol S^{[2]}=
\begin{bmatrix}
1&0&-1\\
-1&0&1
\end{bmatrix}
$$

第一模态能量最大，却不包含区分三个地下模型的变化。

第二模态能量更小，却包含了所有模型差异。

对于实际大地电磁，浅部背景电性产生的强响应可能占据较大平方能量，深部热源、隐伏导电体等结构产生的弱响应可能只占据很小的一部分。

如果完全根据奇异值能量进行截断，可能恰好舍弃了对目标异常体敏感的模态。

因此可以考虑引入灵敏度增强 POD：

$$
\boxed{
\boldsymbol S_{\mathrm{aug}}
=
\left[
\boldsymbol S,\,
\gamma_1\boldsymbol J^{(1)},\,
\gamma_2\boldsymbol J^{(2)},\ldots
\right]
}
$$

通过将适当缩放的灵敏度快照共同加入基函数提取过程，使得基函数既能够描述响应本身，也能够描述模型参数扰动引起的响应变化。

这属于进一步研究方案，尚需针对 MT 算例进行验证。

---

### 25.4 第四个问题：如何将 GP 不确定性传播到正演结果？

高斯过程可以给出约化基系数的均值和协方差：

$$
\boldsymbol a\sim
\mathcal N(\boldsymbol\mu_a,\boldsymbol C_a)
$$

根据 NI-RB：

$$
\boldsymbol d=
\overline{\boldsymbol d}+
\boldsymbol D\boldsymbol\Psi_r\boldsymbol a
$$

令

$$
\boldsymbol B=\boldsymbol D\boldsymbol\Psi_r
$$

则

$$
\boldsymbol d=
\overline{\boldsymbol d}+\boldsymbol B\boldsymbol a
$$

计算期望：

$$
\mathbb E[\boldsymbol d]
=
\overline{\boldsymbol d}+
\boldsymbol B\boldsymbol\mu_a
$$

偏离均值的部分：

$$
\boldsymbol d-\mathbb E[\boldsymbol d]
=
\boldsymbol B(\boldsymbol a-\boldsymbol\mu_a)
$$

根据协方差定义：

$$
\boldsymbol C_d=
\mathbb E[
(\boldsymbol d-\mathbb E[\boldsymbol d])
(\boldsymbol d-\mathbb E[\boldsymbol d])^T
]
$$

代入：

$$
\boldsymbol C_d=
\boldsymbol B
\mathbb E[
(\boldsymbol a-\boldsymbol\mu_a)
(\boldsymbol a-\boldsymbol\mu_a)^T
]
\boldsymbol B^T
$$

最终得到

$$
\boxed{
\boldsymbol C_d=
\boldsymbol D
\boldsymbol\Psi_r
\boldsymbol C_a
\boldsymbol\Psi_r^T
\boldsymbol D^T
}
$$

如果代理预测误差与观测误差相互独立，可以考虑构造：

$$
\boxed{
\boldsymbol C_{\mathrm{total}}
=
\boldsymbol C_{\mathrm{obs}}
+
\boldsymbol C_{\mathrm{surrogate}}
}
$$

从而使代理模型的不确定性进入反演权重。

不过，GP 给出的回归方差通常不能完整覆盖 POD 截断误差、训练域之外的误差以及物理模型误差，这些分量需要额外估计和验证。

---

## 第二十六章 如果结合你目前的大地电磁深度学习研究，如何进一步改进？

原论文使用低维参数：

$$
\boldsymbol\eta=
\begin{bmatrix}
\sigma_{\mathrm{SR}}\\
\sigma_{\mathrm{CC}}\\
\sigma_{\mathrm{UZ}}\\
\sigma_{\mathrm{HS}}
\end{bmatrix}
$$

这种参数化非常适合高斯过程。

如果你后续研究的是二维电阻率网格输入，例如

$$
\boldsymbol m\in\mathbb R^{128\times128}
$$

直接将其展开为

$$
\boldsymbol m\in\mathbb R^{16384}
$$

再输入传统 GPR，往往会面对高维参数空间采样和核函数优化困难。

此时可以将 NI-RB 与深度学习编码器结合。

### 26.1 构建 Deep NI-RB 网络

```text
             二维地下电阻率模型
                 128 × 128
                      │
                      ↓
                log10 标准化
                      │
                      ↓
         ┌────────────────────────┐
         │  U-Net Encoder / FNO   │
         │  EFDO / Fourier Block  │
         └────────────────────────┘
                      │
                地下模型特征
                      │
        频率编码 ──────┤
                      ↓
                 全连接网络
                      │
                      ↓
               复数 POD 系数
                      │
            ┌─────────┴─────────┐
            ↓                   ↓
         系数实部             系数虚部
            └─────────┬─────────┘
                      ↓
               复数 POD 基重构
                      │
                      ↓
                复阻抗 Zxy、Zyx
                    ↙    ↘
                  ρa      φ
```

数学表达式：

$$
\boxed{
\widehat{\boldsymbol Z}(\boldsymbol m,f)
=
\overline{\boldsymbol Z}
+
\boldsymbol\Psi_Z
\mathcal G_\theta(\boldsymbol m,f)
}
$$

其中：

$$
\mathcal G_\theta=
\text{FNO、EFDO 或 U-Net 编码器}
$$

这样就把论文中的 GPR 替换成适合高维模型输入的深度学习方法。

---

### 26.2 构建系数与物理响应联合损失函数

第一部分，系数损失：

$$
\mathcal L_a=
\|\widehat{\boldsymbol a}-
\boldsymbol a\|_2^2
$$

第二部分，阻抗损失：

$$
\mathcal L_Z=
\frac{
\|\widehat{\boldsymbol Z}-\boldsymbol Z\|_2^2
}{
\|\boldsymbol Z\|_2^2+\epsilon
}
$$

第三部分，视电阻率损失：

$$
\mathcal L_\rho=
\|
\log_{10}\widehat{\boldsymbol\rho}_a
-
\log_{10}\boldsymbol\rho_a
\|_2^2
$$

第四部分，相位损失：

$$
\mathcal L_\phi=
\sum_i
\left[
1-\cos(\widehat\phi_i-\phi_i)
\right]
$$

这里使用以弧度表示的周期性相位差，可以避免相位跨越 $360^\circ$ 时产生虚假的巨大误差。

第五部分，灵敏度损失：

$$
\mathcal L_J=
\frac{
\|\widehat{\boldsymbol J}-\boldsymbol J_{\mathrm{FEM}}\|_F^2
}{
\|\boldsymbol J_{\mathrm{FEM}}\|_F^2+\epsilon
}
$$

组合：

$$
\boxed{
\mathcal L=
\lambda_a\mathcal L_a+
\lambda_Z\mathcal L_Z+
\lambda_\rho\mathcal L_\rho+
\lambda_\phi\mathcal L_\phi+
\lambda_J\mathcal L_J
}
$$

如果真实的完整 Jacobian 计算成本太高，可以选择随机模型扰动方向 $\boldsymbol v$，比较方向导数：

$$
\boxed{
\mathcal L_{\mathrm{JVP}}
=
\mathbb E_{\boldsymbol v}
\left[
\|
\widehat{\boldsymbol J}\boldsymbol v
-
\boldsymbol J_{\mathrm{FEM}}\boldsymbol v
\|_2^2
\right]
}
$$

利用有限差分或者切线方程得到真实模型的方向导数。

这为构建同时适合快速正演和梯度反演的神经算子提供了一种可研究的方案。

---

## 第二十七章 整篇论文所有公式之间的最终联系

经过六个阶段的学习，我们已经可以把这篇论文背后的全部核心数学逻辑连接起来。

### 第一层：电磁场物理规律

$$
\boxed{
\nabla\times\boldsymbol E=i\omega\mu_0\boldsymbol H
}
$$

$$
\boxed{
\nabla\times\boldsymbol H=\sigma\boldsymbol E
}
$$

↓

### 第二层：有限元离散

$$
\boxed{
(\boldsymbol K-i\omega\mu_0\boldsymbol M_\sigma)
\boldsymbol u=\boldsymbol b
}
$$

↓

### 第三层：获得地表响应

$$
\boxed{
Z=\frac EH,\qquad
\rho_a=\frac{|Z|^2}{\omega\mu_0},
\qquad \phi=\arg Z
}
$$

↓

### 第四层：构造快照矩阵

$$
\boxed{
\boldsymbol S=
[\mathcal F(\boldsymbol m_1),\ldots,
\mathcal F(\boldsymbol m_N)]
}
$$

↓

### 第五层：POD/SVD 降阶

$$
\boxed{
\boldsymbol S=
\boldsymbol U\boldsymbol\Sigma\boldsymbol V^H
}
$$

$$
\boxed{
\boldsymbol\Psi_r=\boldsymbol U_r
}
$$

↓

### 第六层：计算约化基系数

$$
\boxed{
\boldsymbol A_r=
\boldsymbol\Psi_r^H\boldsymbol S
}
$$

↓

### 第七层：GPR 学习模型与系数之间的关系

$$
\boxed{
\widehat a_l(\boldsymbol m_*)
=
\boldsymbol k_*^T
(\boldsymbol K_{\mathrm{GP}}+
\sigma_n^2\boldsymbol I)^{-1}
\boldsymbol y_l
}
$$

↓

### 第八层：快速重构正演响应

$$
\boxed{
\widehat{\boldsymbol d}(\boldsymbol m_*)
=
\overline{\boldsymbol d}
+
\boldsymbol D\boldsymbol\Psi_r
\widehat{\boldsymbol a}(\boldsymbol m_*)
}
$$

这里的投影训练数据应与采用的中心化及缩放方式保持一致。

↓

### 第九层：Sobol 全局灵敏度分析

$$
\boxed{
S_i=
\frac{
\operatorname{Var}(\mathbb E[Y|X_i])
}{
\operatorname{Var}(Y)
}
}
$$

$$
\boxed{
S_{T_i}=
1-
\frac{
\operatorname{Var}(\mathbb E[Y|X_{\sim i}])
}{
\operatorname{Var}(Y)
}
}
$$

↓

### 第十层：代理模型快速 Jacobian

$$
\boxed{
\boldsymbol J_{\mathrm{NI-RB}}
=
\boldsymbol D\boldsymbol\Psi_r
\frac{\partial\mathcal G_\theta}
{\partial\boldsymbol m}
}
$$

↓

### 第十一层：大地电磁快速反演

$$
\boxed{
\boldsymbol H_{\mathrm{GN}}
\Delta\boldsymbol m
=
-\nabla\Phi
}
$$

$$
\boxed{
\boldsymbol m_{k+1}
=
\boldsymbol m_k+
\alpha_k\Delta\boldsymbol m
}
$$

---

## 最后的总结：我认为这篇论文最值得你掌握的三个思想

### 一、物理正演结果具有可利用的低维结构

虽然大地电磁有限元方程可能具有几十万个自由度，但对于特定的参数化模型，其观测响应可能只需要少量主导空间模式来表示。

因此可以研究：

$$
\boldsymbol d(\boldsymbol m)
\approx
\sum_{l=1}^{r}
a_l(\boldsymbol m)\boldsymbol\psi_l
$$

这是降阶模型的基础。

### 二、可以将机器学习集中在低维系数预测上

物理正演样本负责确定主要空间模式。

机器学习负责预测地下模型参数变化时，各个空间模式应该具有多大的权重。

其本质为：

$$
\boxed{
\underbrace{\boldsymbol d}_{\text{高维响应}}
\approx
\underbrace{\boldsymbol\Psi_r}_{\text{物理快照提取}}
\underbrace{\mathcal G_\theta(\boldsymbol m)}_{\text{机器学习预测}}
}
$$

这也是 NI-RB、POD-DeepONet 等方法之间最重要的数学联系。

### 三、快速正演只是第一步，可靠的灵敏度才是快速反演的关键

从实际科研角度，我更建议你后续重点研究以下三个问题：

1. **复杂地下电阻率模型的复阻抗是否仍然具有明显低秩特性？**
2. **高能量 POD 模态能否同时保留深部异常体的灵敏度信息？**
3. **如何保证神经算子的 Jacobian 与 Maxwell 数值正演的真实 Jacobian 一致？**

如果这三个问题能够得到解决，就可以形成一个比较完整的研究方向：

> **基于复数本征正交分解与灵敏度约束神经算子的大地电磁快速正反演方法。**

对应的英文研究题目可以表述为：

*Fast Magnetotelluric Forward Modelling and Inversion Using Complex-Valued Proper Orthogonal Decomposition and Sensitivity-Constrained Neural Operators.*

这个方向结合了传统数值电磁场理论、降阶模型、机器学习和梯度反演。其潜在研究价值尤其体现在如何保留深部弱异常的响应与灵敏度，以及如何提高代理模型用于反演时的可靠性。
