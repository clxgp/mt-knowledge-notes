# 解空间降维（SSDR）三维大地电磁反演：数学原理与手算

> 本章对象是 Hu et al.（*Geophysics* 2025，90(3): E91–E104，DOI [10.1190/geo2024-0252.1](https://doi.org/10.1190/geo2024-0252.1)）的 *3D inversion algorithm of magnetotelluric data based on the solution space dimensionality reduction technique*。一句话：**模型网格不变、反演参数不变，只把正演电场未知数的一部分隐藏起来，用插值关系表示，让每一次线性方程求解变小**。

## 一句话主线

$$
\boxed{\;\mathbf e\approx D\mathbf u,\qquad D^TK D\,\mathbf u=D^T\mathbf b\;}
$$

原来的大型稀疏系统 $K\mathbf e=\mathbf b$ 被限制在一个由插值矩阵 $D$ 张成的子空间里求解。Gauss–Newton 反演中反复出现的正演与伪正演系统，全部走这条降维通道，再用多右端直接—迭代混合求解器（MDIHS）求解。

先分清三个“维数”，这是本章最容易混的地方：

- **模型维数**：地下电阻率单元个数，反演参数 $\mathbf m$ 的长度，SSDR 不动它；
- **解空间维数**：棱边电场自由度个数 $N_L$，SSDR 把它降到 $N_{L0}\le N_L$；
- **数据维数**：测点数 $\times$ 频率数 $\times$ 阻抗分量数，SSDR 也不动它。

所以 SSDR 不是模型压缩（如小波域反演），也不是数据空间反演，它是**场量求解空间的压缩**。

## 1 物理层：从 Maxwell 方程到 $K\mathbf e=\mathbf b$

### 1.1 旋度—旋度方程

取时间因子 $e^{i\omega t}$，忽略位移电流：

$$
\nabla\times\mathbf E=-i\omega\mu_0\mathbf H,\qquad
\nabla\times\mathbf H=\sigma\mathbf E.
$$

对第一式取旋度并代入第二式：

$$
\nabla\times\nabla\times\mathbf E
=-i\omega\mu_0\nabla\times\mathbf H
=-i\omega\mu_0\sigma\mathbf E,
$$

即原文式（1）：

$$
\nabla\times\nabla\times\mathbf E+i\omega\mu_0\sigma\mathbf E=\mathbf 0.
$$

读法：左边第一项是电场的空间弯曲（感应），第二项是传导损耗；$\omega$ 越大、$\sigma$ 越大，损耗项越强，场衰减越快——这就是趋肤效应在方程里的位置。

### 1.2 棱边有限元离散

研究区用六面体网格剖分，电场用棱边基函数展开：

$$
\mathbf E_h(\mathbf x)=\sum_{j=1}^{N_L}e_j\mathbf N_j(\mathbf x),
$$

$e_j$ 是第 $j$ 条棱边上的电场自由度，$N_L$ 是棱边总数。用 $\mathbf N_i$ 作检验函数（Galerkin 法）并在全域积分，得到原文式（2）：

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

求出 $\mathbf e$ 后，在测点插值得到两种极化下的 $E_x,E_y,H_x,H_y$，由

$$
\begin{bmatrix}E_x^{(1)}&E_x^{(2)}\\E_y^{(1)}&E_y^{(2)}\end{bmatrix}
=
\begin{bmatrix}Z_{xx}&Z_{xy}\\Z_{yx}&Z_{yy}\end{bmatrix}
\begin{bmatrix}H_x^{(1)}&H_x^{(2)}\\H_y^{(1)}&H_y^{(2)}\end{bmatrix}
$$

解出阻抗张量 $\mathbf Z$。把所有测点、频率、阻抗分量排成向量，就是正演算子 $F(\mathbf m)$。

**计算贵在哪里？** 不是组装一次 $K$，而是反演每迭代一次、每个频率、每种极化都要解一次这种大型稀疏复系统；算灵敏度时还要解同规模的伪正演系统（见第 5 节）。SSDR 加速的正是这一串重复求解。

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

$dx_1,dx_2$ 是相邻单元在 $x$ 方向的边长。

手算：设 $dx_1=1$、$dx_2=3$，即隐藏点距左点 1、距右点 3；若 $e_{y1}=2$、$e_{y3}=6$，线性插值应为

$$
e_{y2}=2+\frac{1}{1+3}(6-2)=3.
$$

用原文权重：$a_1=3/4$、$a_3=1/4$，$0.75\times2+0.25\times6=3$，一致。**离谁近，谁的权重就大**，所以权重分子是对方一侧的距离。

再往外一层，原文式（4）把 $e_{y3}$ 本身也写成更远保留点的插值，相当于连续两次“抽稀”：

$$
e_{y3}=a_1e_{y1}+a_5e_{y5}.
$$

抽稀越狠，自由度越少，插值误差越大，这是 SSDR 的核心权衡。

### 2.2 插值矩阵 $D$ 与 Galerkin 投影

把所有保留—隐藏关系堆成矩阵：

$$
\mathbf e\approx D\mathbf u,\qquad
D\in\mathbb R^{N_L\times N_{L0}},\quad N_{L0}\le N_L.
$$

$D$ 的每一行要么是某个保留自由度的单位行（该棱边被保留），要么是一组插值权重（该棱边被隐藏）。$D$ 是实矩阵且非常稀疏。

代入原系统得原文式（5）：$KD\mathbf u=\mathbf b$。但这有 $N_L$ 个方程、只有 $N_{L0}$ 个未知数，一般无精确解。原文式（6）左乘 $D^T$：

$$
A\mathbf u=\mathbf y,\qquad A=D^TKD,\quad \mathbf y=D^T\mathbf b.
$$

**为什么左乘 $D^T$？** 这是 Galerkin 投影：只要求残差在保留检验函数张成的子空间上为零，

$$
D^T(\mathbf b-KD\mathbf u)=\mathbf 0.
$$

换句话说，把电场解限制在子空间 $\operatorname{Range}(D)$ 里，找该子空间内“最满足原方程”的近似解。维度核对：$D^T$ 是 $N_{L0}\times N_L$，$K$ 是 $N_L\times N_L$，$D$ 是 $N_L\times N_{L0}$，故 $A$ 是 $N_{L0}\times N_{L0}$，系统变小了。

与 NI-RB 一章对照：POD 降阶也是把解限制在低维子空间 $\bar{\mathbf f}+\boldsymbol\Psi\mathbf a$ 里，区别只在基的来源——POD 的 $\boldsymbol\Psi$ 由快照 SVD 学出来，SSDR 的 $D$ 由几何插值手工构造，不需要训练样本，但也只适用于场变化平缓的区域。

### 2.3 手算例子：$3\times3$ 变 $2\times2$

设三条棱边中中间一条被隐藏，权重同上例：

$$
D=\begin{bmatrix}1&0\\0.75&0.25\\0&1\end{bmatrix},\qquad
K=\begin{bmatrix}4&-1&0\\-1&4&-1\\0&-1&4\end{bmatrix}.
$$

先算 $KD$（$K$ 的列按 $D$ 的权重组合）：

$$
KD=\begin{bmatrix}3.25&-0.25\\2&0\\-0.75&3.75\end{bmatrix},
$$

再左乘 $D^T$：

$$
A=D^TKD=\begin{bmatrix}4.75&-0.25\\-0.25&3.75\end{bmatrix}.
$$

若 $\mathbf b=(2,1,0)^\top$，则 $\mathbf y=D^T\mathbf b=(2.75,\,0.25)^\top$，解得 $\mathbf u\approx(0.585,\,0.106)^\top$，恢复全场

$$
\mathbf e_{\mathrm{SSDR}}=D\mathbf u\approx(0.585,\,0.465,\,0.106)^\top,
$$

而原系统精确解为 $(0.607,\,0.429,\,0.107)^\top$。误差主要出现在被隐藏的中间分量上：真实场在该点偏离了两端线性插值。这正是 SSDR 误差的来源——**隐藏电场被迫服从线性插值，真实场的弯曲和电导率突变都会造成偏差**。

因此作者只在空气层和网格扩展区实施 SSDR，核心研究区不降维。远离目标区、场变化平缓的地方才敢抽稀；测点附近和异常体附近必须保留全部自由度。

论文中的降维幅度：DTM1 正演模型自由度减少 $34.01\%$；棋盘反演模型减少 $29.1\%$；地热模型减少 $31.9\%$；大别山实测数据减少 $25.5\%$。注意这只是自由度减少比例，求解时间与内存的收益通常更大，因为直接求解器的代价随规模超线性增长。

## 3 MDIHS：复系统变实系统 + 预条件

降维后仍是复系统 $A\mathbf u=\mathbf y$。记 $A=A_r+iA_i$，其中

$$
A_r=D^TSD,\qquad A_i=\omega\mu_0D^TM_\sigma D,
$$

两者都是实对称矩阵。展开 $\mathbf u=\mathbf u_r+i\mathbf u_i$、$\mathbf y=\mathbf y_r+i\mathbf y_i$ 的实部与虚部：

$$
A_r\mathbf u_r-A_i\mathbf u_i=\mathbf y_r,\qquad
A_i\mathbf u_r+A_r\mathbf u_i=\mathbf y_i.
$$

原文式（7）把第二行乘以 $-1$，写成

$$
\begin{bmatrix}A_r&-A_i\\-A_i&-A_r\end{bmatrix}
\begin{bmatrix}\mathbf u_r\\\mathbf u_i\end{bmatrix}
=
\begin{bmatrix}\mathbf y_r\\-\mathbf y_i\end{bmatrix}.
$$

然后构造块对角预条件子（原文式（8））：

$$
P=\begin{bmatrix}B&0\\0&B\end{bmatrix},\qquad B=A_r+A_i,
$$

并引用已有结果：预条件后系统的条件数不超过 2。求解策略是外层 FGMRES 迭代、内层用 MUMPS 直接求解同阶的实对称系统 $B$。

为什么 $B=A_r+A_i$ 是好预条件子？$A_r$ 对应旋度刚度能量，$A_i$ 对应电导损耗能量，$B$ 同时包含两部分，是原复系统模长意义下的实部近似；用 $P^{-1}$ 预处理后，迭代法看到的系统接近单位阵，收敛就快。“多右端”指多频率、双极化、伪正演产生的大量右端项可以共享 $B$ 的直接分解。

频率之间彼此独立，作者还用 Julia 多进程按频率并行。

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

- $W_d$ 是数据权重：误差越大权重越小，$\varepsilon$ 是误差下限，防止小数据被过度拟合；
- $D_x,D_y,D_z$ 是三方向一阶差分矩阵，$\|D_x\mathbf m\|^2$ 惩罚相邻单元模型参数的跳变，即“最光滑模型”正则化；
- $\alpha_x,\alpha_y,\alpha_z$ 控制各方向光滑强度，$\lambda$ 平衡数据拟合与模型光滑，用松弛法逐步减小。

概率读法：$\phi_d$ 是高斯似然的负对数，$\lambda\phi_m$ 是高斯光滑先验的负对数，$\Phi$ 就是负对数后验（差常数）。Gauss–Newton 找的是后验众数附近的一个点；下一章的跨维贝叶斯则把整个后验采样出来。

### 4.2 线性化与正规方程

在当前模型 $\mathbf m_k$ 处线性化正演：

$$
F(\mathbf m_k+\delta\mathbf m)\approx F(\mathbf m_k)+J_k\delta\mathbf m,\qquad
J_k=\frac{\partial F}{\partial\mathbf m}.
$$

代回目标函数，对 $\delta\mathbf m$ 求导并令其为零，得原文式（14）—（16）：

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

$H_k$ 是 Gauss–Newton 近似 Hessian：丢掉了残差乘二阶导数的项，所以它半正定，步长方向稳定。GN 用完整的近似 Hessian，收敛接近二次；代价是每步都要处理灵敏度矩阵 $J_k$——这正是 SSDR 要加速的地方。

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

近似 Hessian：

$$
H=J^TJ+0.1I=\begin{bmatrix}2.1&1\\1&5.1\end{bmatrix}.
$$

解 $H\delta\mathbf m=-\mathbf g$：

$$
\delta\mathbf m\approx\begin{bmatrix}-0.294\\0.197\end{bmatrix}.
$$

读法：数据残差说“第一个参数减小、第二个增大”，正则项把步长往参考模型拉回一点，$H$ 的非对角元决定两个方向如何耦合。若 $\lambda$ 增大，步长整体变小且更偏向光滑方向。

## 5 不显式算 $J$：伪正演与伴随

### 5.1 隐函数求导

对正演方程 $K(\mathbf m)\mathbf e=\mathbf b$ 关于模型参数 $m_j$ 求导（$\mathbf b$ 与 $\mathbf m$ 无关）：

$$
K\frac{\partial\mathbf e}{\partial m_j}
+\frac{\partial K}{\partial m_j}\mathbf e=\mathbf 0
\quad\Longrightarrow\quad
\frac{\partial\mathbf e}{\partial m_j}
=-K^{-1}\frac{\partial K}{\partial m_j}\mathbf e.
$$

注意 $\partial K/\partial m_j=i\omega\mu_0\,\partial M_\sigma/\partial m_j$ 只涉及第 $j$ 个单元附近的棱边，是稀疏的。阻抗是场量的比值，原文附录 A 用商法则把 $\partial Z/\partial\mathbf e$ 收集成行向量 $G$（符号吸收进 $G$ 的定义），得到

$$
\frac{\partial Z_{xx}}{\partial m_j}
=G_{xx1}K^{-1}\left(\frac{\partial K}{\partial m_j}\mathbf u_1\right)
+G_{xx2}K^{-1}\left(\frac{\partial K}{\partial m_j}\mathbf u_2\right),
$$

其余阻抗分量同理，$\mathbf u_1,\mathbf u_2$ 是两种极化的电场解。

### 5.2 PCG 只需要 $J\mathbf p$ 与 $J^T\mathbf q$

显式组装 $J$ 要对每个模型单元解一次系统，不可行。用预条件共轭梯度（PCG）解 $H\delta\mathbf m=-\mathbf g$ 时，每步只需要 Hessian 与向量的乘积

$$
H\mathbf p=J^TW_d^TW_d(J\mathbf p)+\lambda W_m^TW_m\mathbf p,
$$

于是只需会算 $J\mathbf p$ 和 $J^T\mathbf q$。原文式（18）—（19）：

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

两者都归结为原文式（20）的同型系统 $K\mathbf x=\mathbf y$，称为伪正演（quasi-forward）**。SSDR 的真正贡献在这里**：不只是正演，GN-PCG 每一步的伪正演系统也全部降维求解。PCG 的预条件子取 $M=W_m^TW_m$（注意与质量矩阵同名不同物）。

计数感受：每个 GN 外迭代内，PCG 最多 10 步，每步每频率每极化要解正向与伴随两个伪正演系统——这就是为什么降维 $25\%$–$34\%$ 的自由度能换来数倍的整体加速。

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

> 参考：Hu, X., Bai, N., Han, B., Peng, R., Zhou, J., Zhu, D., & Huang, G. (2025). 3D inversion algorithm of magnetotelluric data based on the solution space dimensionality reduction technique. *Geophysics*, 90(3), E91–E104. SSDR 原始方案见 Bai et al. (2023, *IEEE TGRS*) 的各向异性三维 MT 正演高效求解。
