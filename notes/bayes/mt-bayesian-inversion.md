# 电磁贝叶斯反演及基础原理

> 本章由 ChatGPT/Codex 对话「推导高斯分布密度公式」「梳理大地电磁贝叶斯反演」整理而成：从条件概率、麦克斯韦方程到三维成像与神经网络。

**贯穿问题**　一个测点提示地下可能有低阻体。它有多深？多厚？是否连续？哪些判断主要来自数据，哪些依赖先验？本讲义先解决能手算的情形，再逐步放开均匀、分层、沿走向不变等假设。

**阅读约定**　粗体小写为列向量，粗体大写通常为矩阵，场向量也用粗体大写。上标 $T$ 为转置，$^{-1}$ 为逆，$|\mathbf C|$ 为行列式，$|Z|$ 为复数模，$\|\mathbf v\|_2^2=\mathbf v^T\mathbf v$ 为实向量平方范数。$\ln$ 为自然对数，$\exp$ 为自然指数，$\propto$ 表示相差与当前未知量无关的正因子。$\mathbb R^n$ 为 $n$ 维实空间。以下用 $p$ 统称概率密度或离散概率质量，由括号内变量区分。所有推断都以选定的物理假设、测点位置和频率为条件，记号中省略这些固定条件。

## 1　条件概率如何变成反演

设 $A,B$ 为两个事件，$P$ 表示概率，$\cap$ 表示同时发生。若二者概率均为正，则

$$
P(A\mid B)=\frac{P(A\cap B)}{P(B)},\qquad
P(B\mid A)=\frac{P(A\cap B)}{P(A)}.
$$

消去共同分子得 $P(A\mid B)=P(B\mid A)P(A)/P(B)$。对连续变量，由联合密度的两种分解，

$$
p(\mathbf m,\mathbf d)=p(\mathbf d\mid\mathbf m)p(\mathbf m)
=p(\mathbf m\mid\mathbf d)p(\mathbf d).
$$

令 $\mathbf m\in\mathbb R^M$ 为 $M$ 个地下参数，$\mathbf d\in\mathbb R^N$ 为 $N$ 个实观测量。对模型积分得到数据的边缘密度，代回即得

$$
\boxed{p(\mathbf m\mid\mathbf d)=
\frac{p(\mathbf d\mid\mathbf m)p(\mathbf m)}
{\int p(\mathbf d\mid\mathbf u)p(\mathbf u)\,\mathrm d\mathbf u}}. \tag{1}
$$

$\mathbf u$ 是遍历模型空间的积分变量，$\mathrm d\mathbf u$ 是体积元。分母 $p(\mathbf d)$ 称为证据，假定有限且为正。$p(\mathbf m)$ 是观测之前的先验，$p(\mathbf d\mid\mathbf m)$ 固定模型时为数据分布，固定数据后作为模型的函数称为似然。左边是更新后的后验。对同一问题比较两个模型点时证据抵消，比较不同模型类别时一般不能消掉各自的证据。

如果要判断事件 $A$，例如指定深度电阻率小于某个阈值，则

$$
P(A\mid\mathbf d)=\int \mathbf 1_A(\mathbf m)p(\mathbf m\mid\mathbf d)\,\mathrm d\mathbf m .
$$

$\mathbf 1_A$ 是指示函数，事件成立取 1，否则取 0。这一步把模型概率转成地质问题的答案。

## 2　从地下电阻率到观测量

### 2.1　参数和场方程

采用各向同性、非磁性地下介质，令空间位置 $\mathbf r=(x,y,z)$，$x,y$ 水平，$z$ 向下，三轴组成右手系。电阻率 $\rho$ 单位为欧姆米，电导率 $\sigma$ 单位为西门子每米。取固定参考值 $\rho_*=1\,\Omega\,\mathrm m$，定义

$$
m(\mathbf r)=\ln\frac{\rho(\mathbf r)}{\rho_*},\qquad
\rho=\rho_*e^m,\qquad \sigma=\rho_*^{-1}e^{-m}.
$$

对数的自变量无量纲，任何实数 $m$ 都给出正电阻率。离散后 $m_j$ 为第 $j$ 个单元或地层的对数电阻率。若用常用对数，则对应参数为 $m_j/\ln 10$，先验标准差也要同步换算。

取时间因子 $e^{i\omega t}$，其中 $i^2=-1$，$t$ 为时间，$\omega=2\pi f$ 为角频率，$f$ 为频率，$\pi$ 为圆周率。$\mathbf E,\mathbf H$ 是电场和磁场强度的复振幅，$\mu_0$ 为真空磁导率，$\epsilon$ 为介电常数，$\nabla\times$ 表示旋度。在无外加体电流的地下区域，

$$
\nabla\times\mathbf E=-i\omega\mu_0\mathbf H,\qquad
\nabla\times\mathbf H=(\sigma+i\omega\epsilon)\mathbf E.
$$

当 $\omega\epsilon\ll\sigma$ 时忽略位移电流。将第一式除以 $\mu_0$ 后取旋度，再代入第二式，

$$
\boxed{\nabla\times(\mu_0^{-1}\nabla\times\mathbf E)
+i\omega\sigma\mathbf E=0.} \tag{2}
$$

这是地下的扩散方程。还需指定入射场、边界及界面条件才能求解。下文采用平面波源，内部界面无面电流时切向电场和磁场连续。若改用负指数时间约定，应一致修改虚部及相位符号。[一维频域方程与递推](https://www.sciencedirect.com/science/article/pii/S0098300498001101)

### 2.2　阻抗、视电阻率和相位

在同一测点、同一频率，水平场满足

$$
\begin{bmatrix}E_x\\E_y\end{bmatrix}=
\underbrace{\begin{bmatrix}Z_{xx}&Z_{xy}\\Z_{yx}&Z_{yy}\end{bmatrix}}_{\mathbf Z}
\begin{bmatrix}H_x\\H_y\end{bmatrix}.
$$

下标表示场分量，$Z_{ab}$ 表示水平磁场 $b$ 分量对电场 $a$ 分量的传递系数，$a,b\in\{x,y\}$。对选定的非零阻抗分量 $Z$，

$$
\rho_a=\frac{|Z|^2}{\mu_0\omega},\qquad
\phi=\operatorname{atan2}(\operatorname{Im}Z,\operatorname{Re}Z).
$$

这里 $\rho_a$ 的下标表示“视”，$\phi$ 是相位，$\operatorname{Re},\operatorname{Im}$ 分别取实部、虚部，$\operatorname{atan2}$ 是区分象限的反正切，输出弧度。公式使用国际单位制的 $E/H$，阻抗单位为欧姆。若文件给出 $E/B$，其中 $B=\mu_0 H$ 是磁感应强度，应先统一单位并乘以 $\mu_0$ 转成 $E/H$。

将每个选用分量的实部和虚部依次排成实向量，便得到正演映射 $\mathbf F:\mathbb R^M\to\mathbb R^N$。也可改用 $\ln(\rho_a/\rho_*)$ 和 $\phi$，此时误差模型也要变换。若 $Z=u+iv$，$u,v$ 为实数，则局部误差传播矩阵为

$$
\mathbf D=\frac{1}{u^2+v^2}
\begin{bmatrix}2u&2v\\-v&u\end{bmatrix},\qquad
\mathbf C_{\rm new}\approx\mathbf D\mathbf C_{uv}\mathbf D^T.
$$

第一行由 $\ln(u^2+v^2)$ 求导，第二行由相位求导。$\mathbf C_{uv}$ 是实虚部协方差，$\mathbf C_{\rm new}$ 是变换后协方差。近零阻抗或相位跨分支时线性近似可能失效。相位差应按所选周期折回，不能将同一阻抗和它派生的视电阻率、相位作为独立数据重复计入。

## 3　由误差分布推导似然

写成 $\mathbf d=\mathbf F(\mathbf m)+\boldsymbol\eta$，其中 $\boldsymbol\eta$ 为误差。令残差 $\mathbf r_d=\mathbf d-\mathbf F(\mathbf m)$。若各项独立且第 $k$ 项服从均值为零、标准差为 $s_k>0$ 的高斯分布，则联合密度为各项密度的乘积，

$$
p(\mathbf d\mid\mathbf m)=\prod_{k=1}^N
\frac{1}{\sqrt{2\pi}s_k}\exp\left[-\frac{(d_k-F_k(\mathbf m))^2}{2s_k^2}\right].
$$

$d_k,F_k$ 为观测和预测的第 $k$ 项。若有相关误差，设 $\boldsymbol\eta\sim\mathcal N(\mathbf 0,\mathbf C_d)$，$\sim$ 表示服从，$\mathcal N$ 的两个参数依次为均值和协方差，$\mathbf 0$ 为零向量，$\mathbf C_d$ 为对称正定的 $N\times N$ 误差协方差矩阵。将其分解为 $\mathbf C_d=\mathbf L_d\mathbf L_d^T$，$\mathbf L_d$ 是对角元为正的下三角矩阵。白化残差 $\mathbf L_d^{-1}\mathbf r_d$ 具有单位协方差。由变量变换，密度需乘 $1/|\mathbf L_d|=|\mathbf C_d|^{-1/2}$，得到

$$
p(\mathbf d\mid\mathbf m)=
(2\pi)^{-N/2}|\mathbf C_d|^{-1/2}
\exp\left(-\frac12\mathbf r_d^T\mathbf C_d^{-1}\mathbf r_d\right). \tag{3}
$$

独立情形正好对应对角元为 $s_k^2$ 的对角矩阵。若噪声尺度也未知，例如 $\mathbf C_d=s^2\mathbf I_N$，$s>0$，$\mathbf I_N$ 为 $N$ 阶单位矩阵，则负对数似然含 $N\ln s+\|\mathbf r_d\|_2^2/(2s^2)$。遗漏第一项会让无限放大误差变得有利。联合推断还需为 $s$ 指定先验。

## 4　先验、正则化与最大后验

令 $\mathbf m\sim\mathcal N(\mathbf m_0,\mathbf C_m)$，其中 $\mathbf m_0$ 为先验均值，$\mathbf C_m$ 为正定先验协方差，$\mathbf Q=\mathbf C_m^{-1}$ 称为精度矩阵。将高斯先验和式 (3) 代入式 (1)，对固定协方差取负对数并略去常数，得到

$$
\boxed{\Phi(\mathbf m)=\tfrac12\mathbf r_d^T\mathbf C_d^{-1}\mathbf r_d+
\tfrac12(\mathbf m-\mathbf m_0)^T\mathbf Q(\mathbf m-\mathbf m_0).} \tag{4}
$$

$\Phi$ 为负对数后验去掉常数后的目标函数。最大后验估计 $\mathbf m_{\rm MAP}=\arg\min_{\mathbf m}\Phi(\mathbf m)$，$\arg\min$ 表示使函数最小的参数。取

$$
\mathbf Q=\alpha\mathbf I_M+\sum_{b\in\mathcal B}\lambda_b\mathbf L_b^T\mathbf L_b ,
$$

其中 $\mathcal B$ 为参与平滑的坐标方向集合，$\mathbf L_b$ 为沿方向 $b$ 的差分矩阵，$\lambda_b\ge0$ 为平滑权重，$\alpha>0$ 约束整体偏离并保证正定。令 $\mathbf v=\mathbf m-\mathbf m_0$，则 $\mathbf v^T\mathbf Q\mathbf v=\alpha\|\mathbf v\|_2^2+\sum_b\lambda_b\|\mathbf L_b\mathbf v\|_2^2$。这解释了二次正则化的概率含义。仅用一阶差分时常数背景落在零空间，需另行约束。非均匀网格应考虑距离和单元体积。若反演平滑权重，先验归一化因子 $|\mathbf Q|^{1/2}$ 也要保留。

**参数化有代价。** 对单元电阻率变量 $\rho$，密度变换为 $p_\rho(\rho\mid\mathbf d)=p_m(\ln(\rho/\rho_*)\mid\mathbf d)/\rho$，下标标记密度所用变量。因此对数域众数取指数通常不等于物理域众数。

## 5　先把线性问题完整解一遍

令 $\mathbf F(\mathbf m)=\mathbf G\mathbf m$，$\mathbf G$ 是已知的 $N\times M$ 矩阵。设噪声和模型独立。把式 (4) 中两个平方项展开并合并同次项，

$$
2\Phi=\mathbf m^T\mathbf A\mathbf m-2\mathbf m^T\mathbf b+c,\qquad
\mathbf A=\mathbf G^T\mathbf C_d^{-1}\mathbf G+\mathbf Q,\quad
\mathbf b=\mathbf G^T\mathbf C_d^{-1}\mathbf d+\mathbf Q\mathbf m_0.
$$

$c$ 收集与模型无关的常数。因 $\mathbf A$ 对称正定，令 $\bar{\mathbf m}=\mathbf A^{-1}\mathbf b$，配方得到

$$
2\Phi=(\mathbf m-\bar{\mathbf m})^T\mathbf A(\mathbf m-\bar{\mathbf m})
+c-\mathbf b^T\mathbf A^{-1}\mathbf b.
$$

对照高斯密度可读出

$$
\boxed{\mathbf m\mid\mathbf d\sim\mathcal N(\bar{\mathbf m},\mathbf C_{\rm post}),
\quad\mathbf C_{\rm post}=\mathbf A^{-1},\quad
\bar{\mathbf m}=\mathbf m_0+\mathbf C_{\rm post}\mathbf G^T\mathbf C_d^{-1}
(\mathbf d-\mathbf G\mathbf m_0).} \tag{5}
$$

最后一步用 $\mathbf b-\mathbf A\mathbf m_0=\mathbf G^T\mathbf C_d^{-1}(\mathbf d-\mathbf G\mathbf m_0)$。后验均值和 MAP 此时重合。沿任一模型扰动 $\mathbf v$，数据贡献的精度为 $\|\mathbf L_d^{-1}\mathbf G\mathbf v\|_2^2$。若 $\mathbf G\mathbf v=\mathbf 0$，数据无法直接区分沿该方向的改变，先验相关性仍可能间接影响其边缘分布。

## 6　一维 MT 从场方程到可手算的后验

### 6.1　均匀半空间

令 $\sigma$ 为常数，只保留 $E_x(z),H_y(z)$。以撇号表示对深度求导。旋度方程给出

$$
E_x'=-i\omega\mu_0 H_y,\qquad H_y'=-\sigma E_x
\quad\Longrightarrow\quad E_x''=i\omega\mu_0\sigma E_x .
$$

取 $k=\sqrt{i\omega\mu_0\sigma}$ 的正实部支，$k$ 是复传播常数，单位为每米。地下无穷远衰减要求 $E_x=E_0e^{-kz}$，$E_0$ 是地表电场复振幅。于是

$$
H_y=\frac{k}{i\omega\mu_0}E_x,\qquad
Z_{xy}=\frac{i\omega\mu_0}{k}=\sqrt{i\omega\mu_0\rho}
=(1+i)\sqrt{\omega\mu_0\rho/2}.
$$

因此 $\rho_a=\rho$，$\phi=\pi/4$。在此特例中相位对电阻率无灵敏度。场振幅降为地表的 $1/e$ 时深度为 $\delta=1/\operatorname{Re} k=\sqrt{2\rho/(\omega\mu_0)}$，称为趋肤深度。它给出扩散尺度，不能直接当作分层模型的界面深度。

### 6.2　手算贝叶斯更新

设无噪声视电阻率等于真实电阻率，以观测视电阻率 $\rho_a^{\rm obs}$ 构造 $d=\ln(\rho_a^{\rm obs}/\rho_*)$。假设 $d=m+\eta$，$\eta\sim\mathcal N(0,s^2)$，$m\sim\mathcal N(m_0,\tau^2)$，$s,\tau$ 分别为数据和先验在自然对数域的标准差。式 (5) 取单参数、单数据、$G=1$，得后验方差 $v$ 和均值 $\mu$，

$$
v=(s^{-2}+\tau^{-2})^{-1},\qquad
\mu=v(d/s^2+m_0/\tau^2).
$$

教学设定为先验电阻率中位数 $100\,\Omega\,\mathrm m$，观测 $25\,\Omega\,\mathrm m$，$s=\tau=0.4$。于是 $\mu=(\ln100+\ln25)/2=\ln50$，$v=0.08$。物理域结果为

| 后验统计量 | 公式 | 数值（欧姆米） |
|---|---|---:|
| 中位数 | $\rho_*e^\mu$ | 50.00 |
| 均值 | $\rho_*e^{\mu+v/2}$ | 52.04 |
| 众数 | $\rho_*e^{\mu-v}$ | 46.16 |
| 95% 等尾可信区间 | $[\rho_*e^{\mu-1.96\sqrt v},\rho_*e^{\mu+1.96\sqrt v}]$ | 28.72 至 87.04 |

这里 1.96 是标准正态分布的约 97.5% 分位数。均值公式来自对 $e^m$ 乘高斯密度配方，众数公式来自对 $\ln p_\rho$ 关于 $m$ 求导，令 $-(m-\mu)/v-1=0$。当 $s$ 趋近零时后验集中到观测，当 $s$ 很大时后验趋近先验。

### 6.3　分层地球的阻抗递推

设 $K$ 层，前 $K-1$ 层厚度为 $h_j>0$，末层为半空间。第 $j$ 层电阻率为 $\rho_j$，令 $k_j=\sqrt{i\omega\mu_0/\rho_j}$，特征阻抗 $\zeta_j=i\omega\mu_0/k_j$。以 $\xi$ 表示从本层顶向下量的距离。本层通解为

$$
E_x=a_je^{-k_j\xi}+b_je^{k_j\xi},\qquad
H_y=(a_je^{-k_j\xi}-b_je^{k_j\xi})/\zeta_j.
$$

$a_j,b_j$ 是两个复振幅。将 $\xi=0,h_j$ 代入并消去振幅，可将层底场传至层顶，

$$
\begin{bmatrix}E_x(0)\\H_y(0)\end{bmatrix}=
\begin{bmatrix}c_j&\zeta_j w_j\\w_j/\zeta_j&c_j\end{bmatrix}
\begin{bmatrix}E_x(h_j)\\H_y(h_j)\end{bmatrix},\qquad
c_j=\cosh(k_jh_j),\quad w_j=\sinh(k_jh_j).
$$

令 $Z_j$ 表示从该层顶向下看的阻抗。由切向场连续，层底场比为 $Z_{j+1}$。两行相除，再同除以 $c_j$ 得

$$
\boxed{Z_K=\zeta_K,\qquad
Z_j=\zeta_j\frac{Z_{j+1}+\zeta_j\tanh(k_jh_j)}
{\zeta_j+Z_{j+1}\tanh(k_jh_j)},\quad j=K-1,\ldots,1.} \tag{6}
$$

$\cosh,\sinh,\tanh$ 分别为双曲余弦、正弦和正切。$h_j\to0$ 时 $Z_j\to Z_{j+1}$，厚度趋于无穷时 $Z_j\to\zeta_j$。逐频率计算地表 $Z_1$ 即得 $\mathbf F$。多层时即便使用对数电阻率，正演一般仍非线性。

若层数未知，令 $\mathbf m_K$ 包含 $K$ 个对数电阻率及 $K-1$ 个对数厚度 $\ln(h_j/h_*)$，$h_*$ 是参考长度。则

$$
p(K,\mathbf m_K\mid\mathbf d)\propto
p(\mathbf d\mid K,\mathbf m_K)p(\mathbf m_K\mid K)p(K).
$$

$p(K)$ 是层数先验。对 $\mathbf m_K$ 积分得层数后验。不同层数的样本应先投影到共同深度再统计。薄导层在一定频带内可能主要约束纵向电导 $S=h/\rho$，其中 $h$ 是层厚，$S$ 单位为西门子。此时厚度和电阻率可能同增同减，须查看联合后验。[一维可逆跳跃 MCMC 研究](https://doi.org/10.1016/j.cageo.2018.01.011)

## 7　非线性问题如何求解

### 7.1　高斯–牛顿迭代与局部后验

在第 $n$ 次迭代的模型 $\mathbf m_n$ 附近，以 $\Delta\mathbf m$ 表示模型增量，作一阶展开，

$$
\mathbf F(\mathbf m_n+\Delta\mathbf m)\approx
\mathbf F(\mathbf m_n)+\mathbf J_n\Delta\mathbf m,\qquad
(\mathbf J_n)_{kj}=\left.\frac{\partial F_k}{\partial m_j}\right|_{\mathbf m_n}.
$$

$\mathbf J_n$ 为雅可比矩阵，$\partial$ 表示偏导。记 $\mathbf r_n=\mathbf d-\mathbf F(\mathbf m_n)$。将线性化残差 $\mathbf r_n-\mathbf J_n\Delta\mathbf m$ 代入式 (4)，对增量求导并令其为零，

$$
-\mathbf J_n^T\mathbf C_d^{-1}(\mathbf r_n-\mathbf J_n\Delta\mathbf m)
+\mathbf Q(\mathbf m_n+\Delta\mathbf m-\mathbf m_0)=\mathbf0.
$$

整理得到

$$
(\mathbf J_n^T\mathbf C_d^{-1}\mathbf J_n+\mathbf Q)\Delta\mathbf m
=\mathbf J_n^T\mathbf C_d^{-1}\mathbf r_n-\mathbf Q(\mathbf m_n-\mathbf m_0). \tag{7}
$$

取步长 $0<\gamma_n\le1$，令 $\mathbf m_{n+1}=\mathbf m_n+\gamma_n\Delta\mathbf m$，用真实目标函数检查下降。收敛到局部极小点 $\hat{\mathbf m}$ 后，若目标二阶可微且海森矩阵正定，二阶泰勒展开给出拉普拉斯近似

$$
p(\mathbf m\mid\mathbf d)\approx\mathcal N(\hat{\mathbf m},\mathbf H_\Phi^{-1}),\quad
\mathbf H_\Phi=
\mathbf J^T\mathbf C_d^{-1}\mathbf J+\mathbf Q-
\sum_{k=1}^N(\mathbf C_d^{-1}\mathbf r_d)_k\nabla_{\mathbf m}^2 F_k.
$$

右侧各项在 $\hat{\mathbf m}$ 计算，$\mathbf J$ 为该点雅可比，$\nabla_{\mathbf m}^2$ 表示模型参数的二阶偏导矩阵。高斯–牛顿近似忽略最后的残差加权曲率项。局部协方差不能揭示远处的其他峰。

### 7.2　直接采样

令 $\pi(\mathbf m)=p(\mathbf d\mid\mathbf m)p(\mathbf m)$ 为未归一化目标密度。给定当前模型 $\mathbf m$，按提议密度 $q(\mathbf m'\mid\mathbf m)$ 产生候选 $\mathbf m'$。Metropolis–Hastings 接受概率为

$$
a(\mathbf m,\mathbf m')=\min\left(1,
\frac{\pi(\mathbf m')q(\mathbf m\mid\mathbf m')}
{\pi(\mathbf m)q(\mathbf m'\mid\mathbf m)}\right).
$$

因为正向概率流 $\pi(\mathbf m)q(\mathbf m'\mid\mathbf m)a(\mathbf m,\mathbf m')$ 等于正向与反向提议流量中的较小值，交换新旧状态后不变，满足细致平衡。拒绝时保留当前状态。对称提议下比值化为 $\exp[\Phi(\mathbf m)-\Phi(\mathbf m')]$。跨维跳跃还要考虑出生与死亡提议、辅助变量及维度匹配变换的雅可比行列式，不能直接套固定维对称公式。

实际要检查多链轨迹、链间一致性、有效样本量及关键地质事件的混合情况。大量高度相关的样本仍可能只探索一个峰。

## 8　二维反演如何同时利用 TE 和 TM

设 $x$ 为地质走向，$y$ 为测线方向，$\sigma=\sigma(y,z)$ 且 $\partial_x=0$，其中 $\partial_b$ 表示对坐标 $b$ 求偏导。以下为地下区域方程。

**TE 模式**　电场沿走向。由法拉第定律，

$$
H_y=-\frac{\partial_z E_x}{i\omega\mu_0},\qquad
H_z=\frac{\partial_y E_x}{i\omega\mu_0}.
$$

代入 $\partial_yH_z-\partial_zH_y=\sigma E_x$，得到

$$
(\partial_y^2+\partial_z^2)E_x-i\omega\mu_0\sigma E_x=0,\qquad
Z_{\rm TE}=E_x/H_y=Z_{xy}.
$$

**TM 模式**　磁场沿走向。由安培定律，

$$
E_y=\rho\,\partial_z H_x,\qquad E_z=-\rho\,\partial_y H_x.
$$

代入 $\partial_yE_z-\partial_zE_y=-i\omega\mu_0H_x$，得到

$$
\partial_y(\rho\,\partial_y H_x)+\partial_z(\rho\,\partial_z H_x)
-i\omega\mu_0H_x=0,\qquad Z_{\rm TM}=E_y/H_x=Z_{yx}.
$$

$\partial_b^2$ 表示二阶导。TM 中空间变化的 $\rho$ 必须保留在导数内。在本坐标约定下，均匀半空间 $Z_{yx}=-Z_{xy}$，有些软件展示 $-Z_{yx}$ 的相位，应对齐数据和正演。二维近似要求走向合理，逐站独立一维反演拼接不能描述上述横向导数。[二维模式与坐标约定](https://academic.oup.com/gji/article/226/2/1250/6225806)

将两种模式下各测点和频率的实数据分别堆叠为 $\mathbf d_{\rm TE},\mathbf d_{\rm TM}$。若模式间误差独立，令 $b$ 在此处表示模式，$\mathbf r_b=\mathbf d_b-\mathbf F_b(\mathbf m)$，$\mathbf C_b$ 为对应协方差，则

$$
\Phi_{\rm 2D}=\frac12\sum_{b\in\{\rm TE,TM\}}\mathbf r_b^T\mathbf C_b^{-1}\mathbf r_b+
\frac12(\mathbf m-\mathbf m_0)^T\mathbf Q_{\rm 2D}(\mathbf m-\mathbf m_0).
$$

$\mathbf Q_{\rm 2D}$ 为第 4 节取 $y,z$ 两方向的精度矩阵。若有跨模式误差相关，使用式 (3) 的完整协方差。也可用少量位置、数量均可变的控制点，通过高斯过程插值得到网格电阻率。[二维跨维高斯过程研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC8102138/)将这一思路与 MARE2DEM 有限元正演、并行回火采样结合，验证了合成和实测剖面。

**解释示例**　若两低阻区之间的通道只在部分样本出现，应逐个样本按同一阈值和网格邻接规则判断两区是否连通，最后统计比例。直接对后验均值做连通分析，可能合并位置不同的异常体。

## 9　三维反演从两组源到高维后验

当 $\sigma=\sigma(x,y,z)$ 时，一般需解式 (2) 的矢量问题。对两个独立入射极化 $\ell=1,2$，在同一频率离散为

$$
\mathbf A_\omega(\mathbf m)\mathbf e^{(\ell)}=\mathbf b^{(\ell)}_\omega,\qquad
\mathbf A_\omega=\mathbf K+i\omega\mathbf M_\sigma.
$$

$\mathbf e^{(\ell)}$ 是离散电场自由度，$\mathbf b^{(\ell)}_\omega$ 表示源或边界激励，$\mathbf K$ 来自含磁导率的旋度项，$\mathbf M_\sigma$ 是电导率加权质量矩阵。此处写出一种常见离散形式，边界贡献按具体方法处理。从电场旋度恢复磁场。在每个测点将两次求解的水平场作为两列，

$$
\mathbf E_h=\begin{bmatrix}E_x^{(1)}&E_x^{(2)}\\ E_y^{(1)}&E_y^{(2)}\end{bmatrix},\qquad
\mathbf H_h=\begin{bmatrix}H_x^{(1)}&H_x^{(2)}\\ H_y^{(1)}&H_y^{(2)}\end{bmatrix}.
$$

下标 $h$ 表示水平。由 $\mathbf E_h=\mathbf Z\mathbf H_h$，当 $\mathbf H_h$ 可逆时，

$$
\mathbf Z=\mathbf E_h\mathbf H_h^{-1}.
$$

数值上宜解线性方程并检查条件数。若有 $N_s$ 个测点、$N_f$ 个频率，四个复阻抗分量均有效，则 $N=8N_sN_f$。缺测项应剔除或掩蔽。三维先验可取第 4 节的三个方向，似然仍为式 (3)。

**为何计算昂贵**　略去频率和极化下标。对 $\mathbf A\mathbf e=\mathbf b$ 关于 $m_j$ 求导，

$$
\mathbf A\frac{\partial\mathbf e}{\partial m_j}
=\frac{\partial\mathbf b}{\partial m_j}
-\frac{\partial\mathbf A}{\partial m_j}\mathbf e .
$$

若逐单元求导会产生大量右端项。对实值数据失配 $\Phi_d$，定义复向量 $\mathbf g$ 使场扰动 $\delta\mathbf e$ 引起 $\delta\Phi_d=\operatorname{Re}(\mathbf g^H\delta\mathbf e)$，上标 $H$ 表示共轭转置，$\delta$ 表示一阶变化。假定数据映射只经电场依赖模型，解伴随方程 $\mathbf A^H\boldsymbol\lambda=\mathbf g$，其中 $\boldsymbol\lambda$ 是伴随场。用 $\mathbf g^H=\boldsymbol\lambda^H\mathbf A$ 代入即得

$$
\frac{\partial\Phi_d}{\partial m_j}=
\operatorname{Re}\left[\boldsymbol\lambda^H
\left(\frac{\partial\mathbf b}{\partial m_j}
-\frac{\partial\mathbf A}{\partial m_j}\mathbf e\right)\right].
$$

多频多源时把各项贡献相加，再加先验梯度 $\mathbf Q(\mathbf m-\mathbf m_0)$。若数据映射显式依赖模型，还要加直接偏导。伴随法能用有限次场求解计算一个标量目标的全梯度，不能一次得到完整后验协方差。

**两种已发表路线**　[三维降阶 MCMC](https://academic.oup.com/gji/article/223/3/1837/5900140)通过降阶代理降低重复正演成本。[三维 Stein 变分梯度下降研究](https://doi.org/10.1093/gji/ggag353)使用一组相互作用的模型粒子近似后验，并应用于中国东北五大连池火山区实测数据。变分粒子的离散程度受优化和近似方法影响，需要独立校验。

## 10　神经网络到底学什么

### 10.1　直接预测一个模型

令 $g_\theta$ 为权重和偏置统记为 $\theta$ 的反演网络。用先验抽取模型，再用正演和噪声生成数据。平方损失为

$$
\mathcal L_{\rm mse}(\theta)=
\mathbb E_{\mathbf m,\mathbf d}\|\mathbf m-g_\theta(\mathbf d)\|_2^2 .
$$

$\mathbb E$ 表示对下标所示分布求期望。固定 $\mathbf d$，令 $\boldsymbol\mu_d=\mathbb E[\mathbf m\mid\mathbf d]$，$\mathbf a$ 为任意预测。加减条件均值后展开，交叉项因条件残差均值为零而消失，

$$
\mathbb E[\|\mathbf m-\mathbf a\|_2^2\mid\mathbf d]
=\mathbb E[\|\mathbf m-\boldsymbol\mu_d\|_2^2\mid\mathbf d]
+\|\boldsymbol\mu_d-\mathbf a\|_2^2.
$$

因此在总体损失、容量充分、优化充分的条件下，最优预测为训练分布下的条件均值。若异常体可能在左侧或右侧，均值可能显示两个偏弱异常。要判断两种解释各有多大概率，需要更多分布信息。

### 10.2　学习正演，保留贝叶斯采样

用 $\widehat{\mathbf F}_\theta(\mathbf m)$ 近似数值正演。令 $\boldsymbol\Delta=\mathbf F-\widehat{\mathbf F}_\theta$ 为代理误差。若独立验证表明在目标区域内可近似取 $\boldsymbol\Delta\sim\mathcal N(\mathbf b_e,\mathbf C_e)$，且与观测噪声独立，则

$$
\mathbf d=\widehat{\mathbf F}_\theta(\mathbf m)+\boldsymbol\Delta+\boldsymbol\eta,\qquad
\mathbf d\mid\mathbf m\ \dot\sim\
\mathcal N(\widehat{\mathbf F}_\theta(\mathbf m)+\mathbf b_e,\mathbf C_d+\mathbf C_e).
$$

$\mathbf b_e,\mathbf C_e$ 分别为代理偏差均值与协方差，$\dot\sim$ 表示近似服从。固定网络对固定模型的误差是确定的，这一步是统计建模假设。若偏差随结构明显改变，应建模其条件分布或用精确正演校正。[二维 EFDO 与可逆跳跃采样论文](https://doi.org/10.1093/gji/ggag134)展示了扩展傅里叶 DeepONet 在二维跨维 MT 中的正演代理用途。

**如何校正**　对固定维数，令 $\tilde\pi$ 为代理目标，$\pi$ 为精确目标，在精确目标的支撑上要求代理为正。记 $R$ 为第 7 节接受公式中取最小值前的比值，$\tilde R$ 为将其中 $\pi$ 换成 $\tilde\pi$ 的比值。先以 $\min(1,\tilde R)$ 筛选，通过后再以 $\min(1,R/\tilde R)$ 接受。正反方向总接受概率之比为 $\tilde R(R/\tilde R)=R$，从而保持精确目标的细致平衡。此法称为延迟接受。

### 10.3　直接学习条件后验

令 $q_\theta(\mathbf m\mid\mathbf d)$ 为归一化的条件密度网络。对 $B$ 对独立模拟样本 $(\mathbf m^{(b)},\mathbf d^{(b)})$，其中 $b$ 是样本编号，上标括号表示样本，最小化

$$
\mathcal L_{\rm NPE}=-\frac1B\sum_{b=1}^B
\ln q_\theta(\mathbf m^{(b)}\mid\mathbf d^{(b)}).
$$

为说明原因，定义 $D_{\rm KL}(p\|q)=\int p(\mathbf u)\ln[p(\mathbf u)/q(\mathbf u)]\,\mathrm d\mathbf u$ 为相对熵。由联合分布分解，在期望中加减真实后验的对数，

$$
\mathbb E_{\mathbf m,\mathbf d}[-\ln q_\theta(\mathbf m\mid\mathbf d)]
=\mathbb E_{\mathbf d}D_{\rm KL}
\big(p(\mathbf m\mid\mathbf d)\|q_\theta(\mathbf m\mid\mathbf d)\big)
+\mathbb E_{\mathbf m,\mathbf d}[-\ln p(\mathbf m\mid\mathbf d)].
$$

最后一项与网络无关。相对熵非负，分布相同时取零。因此该目标在模拟数据分布上平均逼近真实条件后验。训练先验、频率、测点布局、缺测和噪声都影响适用范围。

一种实现是条件归一化流。取基变量 $\mathbf u\sim\mathcal N(\mathbf0,\mathbf I_M)$，令 $\mathbf m=T_\theta(\mathbf u\mid\mathbf d)$，其中 $T_\theta$ 对固定数据是可微可逆映射。概率质量守恒给出

$$
\ln q_\theta(\mathbf m\mid\mathbf d)
=\ln p_0(\mathbf u)-
\ln\left|\det\frac{\partial T_\theta(\mathbf u\mid\mathbf d)}{\partial\mathbf u}\right|,
\qquad \mathbf u=T_\theta^{-1}(\mathbf m\mid\mathbf d).
$$

$p_0$ 是基分布密度，$\det$ 是行列式，外侧竖线取绝对值。预测时重复抽取基变量并通过网络，即得近似后验样本。普通固定维可逆流不能直接改变层数。可以先学 $q_\theta(K\mid\mathbf d)$，再对每个层数分别学习条件密度。

### 10.4　针对一组实测数据做变分推断

固定 $\mathbf d$，选可计算密度 $q_\theta(\mathbf m)$，将式 (1) 代入反向相对熵，

$$
D_{\rm KL}(q_\theta\|p(\mathbf m\mid\mathbf d))
=\ln p(\mathbf d)-
\underbrace{\left[
\mathbb E_{q_\theta}\ln p(\mathbf d\mid\mathbf m)
-D_{\rm KL}(q_\theta\|p(\mathbf m))\right]}_{\mathcal L_{\rm ELBO}}.
$$

$\mathcal L_{\rm ELBO}$ 称为证据下界，最大化它等价于最小化左侧。与上一节相比，相对熵方向和训练范围都变了。若近似族表达能力不足，可能漏掉某个峰或低估不确定性。

### 10.5　贝叶斯神经网络的权重后验

令 $\mathbf w$ 为网络权重，$\mathcal D$ 为训练集。若权重也有先验，则

$$
p(\mathbf w\mid\mathcal D)\propto p(\mathcal D\mid\mathbf w)p(\mathbf w),\qquad
p(\mathbf m\mid\mathbf d,\mathcal D)=
\int p(\mathbf m\mid\mathbf d,\mathbf w)p(\mathbf w\mid\mathcal D)\,\mathrm d\mathbf w.
$$

此处假设给定权重和输入后，输出不再显式依赖训练集。第一式表达网络权重的不确定性，第二式还需指定条件输出分布。只统计不同权重预测均值的波动，可能遗漏同一条 MT 曲线对应多个模型的歧义。第 10.3 节即使使用固定权重，也能输出地下模型的条件分布。

## 11　如何判断得到的概率是否可信

有 $L$ 个等权后验样本 $\mathbf m^{(l)}$，$l=1,\ldots,L$。第 $j$ 个单元的电阻率为 $\rho_j^{(l)}=\rho_*e^{m_j^{(l)}}$。对给定低阻阈值 $\rho_c$，

$$
P(\rho_j<\rho_c\mid\mathbf d)\approx
\frac1L\sum_{l=1}^L\mathbf1\{\rho_j^{(l)}<\rho_c\}.
$$

花括号内条件为真时指示函数取 1。逐单元取 2.5% 和 97.5% 样本分位数得到点态 95% 可信区间。整幅图同时落在逐点区间内的概率一般不同于 95%。

1. **后验预测检查。** 对每个样本重新用高精度正演，加入一次独立观测噪声，生成重复观测 $\mathbf d_{\rm rep}$。其分布为 $p(\mathbf d_{\rm rep}\mid\mathbf d)=\int p(\mathbf d_{\rm rep}\mid\mathbf m)p(\mathbf m\mid\mathbf d)\,\mathrm d\mathbf m$。按测点、频率、模式查看系统残差。若噪声参数也未知，须一并抽取。
2. **模拟校准。** 在独立的先验预测测试集上，统计标称 90% 区间包含真值的比例是否接近 90%，并检查真值在后验样本中的秩。整体覆盖率不能保证某一次实测解释正确。
3. **先验敏感性。** 改变相关长度、背景、层数先验与误差底限，比较目标事件的概率。若差异大，应报告该依赖。
4. **维度与物理误差。** 检查一维分层或二维走向假设是否成立。静态位移、地形、近地表畸变等系统影响可能使窄后验也偏离真实结构。

**建议复现实验**　先用第 6.2 节检验采样均值和方差，再对三层模型用式 (6) 生成含噪数据，比较厚度与电阻率的联合分布。二维阶段在同一批模型上比较数值正演与网络代理，三维阶段选小规模基准问题比较局部近似和粒子方法。全程保留相同的数据单位、先验和误差约定，便于定位差异来源。

