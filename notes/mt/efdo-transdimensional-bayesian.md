# 扩展傅里叶 DeepONet 与二维跨维贝叶斯大地电磁反演

> 本章对象是 Liao et al.（*Geophysical Journal International* 2026，246(1): ggag134，DOI [10.1093/gji/ggag134](https://doi.org/10.1093/gji/ggag134)）的 *Efficient 2-D trans-dimensional Bayesian inversion of MT data using an extended Fourier DeepONet Network*，EFDO 网络本身见其前作 Liao et al.（*Geophysics* 2025，90(2): F11–F25）。一句话：**用神经算子代替有限体积正演，用可增删节点的 Delaunay 参数化表示模型，用 RJMCMC 采样后验，输出一大批模型及其不确定性。**

## 一句话主线

$$
\boxed{\;p(k,\mathbf c,\boldsymbol\rho\mid\mathbf d)\propto
\underbrace{e^{-\Phi(k,\mathbf c,\boldsymbol\rho)}}_{\text{似然：EFDO 正演}}
\underbrace{p(k)\,p(\mathbf c\mid k)\,p(\boldsymbol\rho\mid k)}_{\text{先验：节点数、位置、电阻率}}\;}
$$

三块拼图各解决一个问题：

- **EFDO** 解决“正演太贵”：贝叶斯采样要上百万次正演，网络前向比有限体积求解器快约 300 倍；
- **Delaunay 参数化** 解决“模型怎么表示”：节点数可变，复杂处自动加密、简单处自动平滑；
- **RJMCMC** 解决“维度可变时怎么采样”：birth/death 移动让链在不同参数维度之间跳跃。

与上一章 SSDR 对照：SSDR 是数值线性代数的降维，物理方程仍被真实求解，只给一个确定性模型；本章是算子学习 + 参数化降维，给后验分布，但结论依赖训练分布与先验设定。

## 1 物理层：二维正演的两个标量方程

取剖面为 $y$–$z$ 平面、走向为 $x$，时间因子 $e^{i\omega t}$，忽略位移电流。

TE 模式只有走向电场 $E_x(y,z)$，由旋度—旋度方程化简为

$$
\nabla^2E_x-i\omega\mu_0\sigma E_x=0.
$$

TM 模式只有走向磁场 $H_x(y,z)$，电阻率 $\rho=1/\sigma$ 进入散度项：

$$
\nabla\cdot\big(\rho\nabla H_x\big)-i\omega\mu_0H_x=0.
$$

两式差别值得注意：TE 方程里 $\sigma$ 只是乘在 $E_x$ 前的系数，TM 方程里 $\rho$ 在散度内部，界面上 $\rho$ 的跳变直接影响电流的法向连续性——这就是 TM 模式对横向电性边界更敏感、也更容易受静态位移影响的方程根源。

有限体积离散后仍是线性系统 $K(\sigma)\mathbf u=\mathbf b$，再由地表场量算视电阻率与相位。传统贝叶斯反演的瓶颈就在这里：每次提议一个新模型就要解一次这样的系统，而采样需要上百万次。

## 2 EFDO：学习正演算子本身

### 2.1 算子映射

原文式（1）把 EFDO 写成

$$
\mathcal G:\big(R(n_y,n_z),\,f\big)\longmapsto u(n_{\mathrm{Freq}},\,n_{\mathrm{Site}}),
$$

输入是二维电阻率函数 $R$（定义在 $n_y\times n_z$ 网格上）和频率 $f$，输出是各频率、各测点的 MT 响应（视电阻率、相位或两者）。注意学的不是“某一个模型的响应”，而是**从电阻率函数到响应函数的算子**——这正是 DeepONet/FNO 类神经算子与普通回归网络的区别。

一个具体设置：训练模型核心区 $48\times56$ 网格，输出 TE/TM 视电阻率与相位，16 个频率、39 个测点；块状异常数据 30000 个训练样本、6000 个测试样本，标签由 Julia 编写的二维 MT 有限体积求解器计算。

### 2.2 Branch/Trunk：DeepONet 的骨架

经典 DeepONet 把算子写成

$$
\mathcal G(\sigma)(y)\approx\sum_{k=1}^{p}b_k(\sigma)\,t_k(y),
$$

branch 网编码输入函数 $\sigma$，trunk 网编码查询位置/频率 $y$，最后内积组合。手算：$\mathbf b=(0.5,-1,2)$、$\mathbf t=(3,0.2,0.1)$，输出 $=0.5\times3-1\times0.2+2\times0.1=1.5$。其理论依据是算子万有逼近定理：足够宽的 branch/trunk 可以逼近紧集上的连续算子。

EFDO 的做法是把电阻率模型与频率分别经线性变换升维，

$$
\mathbf a=\operatorname{Branch}(Rho),\qquad
\mathbf b=\operatorname{Trunk}(Freq),
$$

再逐元素相乘融合——频率特征去调制电阻率特征，因为同一电阻率结构在不同频率下被“看见”的深度完全不同。融合后不直接输出，而是送入 Fourier 层继续处理整个空间特征场。

### 2.3 Fourier 层：谱卷积 = 全局积分

FNO 型谱卷积层为

$$
\mathbf v_{l+1}
=\varsigma\Bigl(W\mathbf v_l+
\mathcal F^{-1}\big(R_\phi\cdot\mathcal F(\mathbf v_l)\big)\Bigr),
$$

$\mathcal F$ 是傅里叶变换，$R_\phi$ 是可学习谱乘子（只保留低频模态），$W$ 是局域线性通路，$\varsigma$ 是非线性激活。

物理对应：MT 场是扩散场，一个深部导体在地表的响应是宽缓的，低频谱模态正好表达这种长程平滑作用；截断高频模态相当于强制响应平滑；$W$ 通路保留局域细节，防止浅部小异常被谱截断抹掉。

手算一维例子：$\mathbf v=(1,2,3,4)$ 的实傅里叶变换为 $(10,\,-2+2i,\,-2)$。设谱乘子把直流模态乘 $0.5$、一阶模态乘 $0.5i$（旋转相位）、高频模态截断为 0，逆变换得

$$
(0.75,\ 1.75,\ 1.75,\ 0.75).
$$

这就是谱卷积的全部动作：在频域里改每个波长成分的幅度和相位，再变回空间域。它等价于一个全局卷积核，所以一层就能让每个输出位置感受到全域电阻率——这是普通小卷积核 CNN 需要堆很多层才能做到的。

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

随机振幅与相位由功率谱密度决定，相关长度控制异常尺度：谱越集中于低波数，模型越平滑、异常越大。GRF 代表连续变化的地质介质。

训练是监督学习（形式示意，原文损失权重以论文为准）：

$$
\min_\theta\sum_s\big\|\mathcal G_\theta(R^{(s)},f)-u_{\mathrm{FV}}^{(s)}\big\|^2.
$$

本质是**成本摊销**：离线用有限体积求解器算几万个模型训练网络，在线反演时只做网络前向。作者报告 EFDO 预测误差在 $5\%$ 内、相对有限体积求解器约 300 倍加速（2025 年前作报告约 200 倍）。

代价同样清楚：网格、测点、频率几何固定，模型类型必须落在训练分布内。作者明确指出 EFDO 主要在平滑变化模型上训练，尖锐电阻率对比需要专门数据集；跨域实验（用 GRF 训练、反演块状模型等）正是用来检验这种分布外（OOD）风险。

## 3 Delaunay 参数化：维度本身成为未知数

一个跨维模型写成

$$
\theta_k=\big\{k,\ \mathbf c_i=(y_i,z_i),\ \rho_i\big\}_{i=1}^{k},
$$

$k$ 个节点，每个节点有位置与电阻率，总参数维度 $3k$，而 $k$ 本身未知。操作流程：

1. 节点在核心区随机生成并赋电阻率；
2. Delaunay 三角剖分，三角形内线性插值到细网格；
3. 每个正演网格单元的电阻率取其重叠细网格的加权平均；
4. 得到的电阻率网格送入 EFDO 算响应。

手算重心插值：三角形节点 $(0,0)$、$(10,0)$、$(0,10)$，$\log_{10}\rho$ 分别为 $1,2,3$。点 $(2,3)$ 的重心权重满足 $10w_2=2$、$10w_3=3$、$w_1+w_2+w_3=1$，得 $(w_1,w_2,w_3)=(0.5,0.2,0.3)$，于是

$$
\log_{10}\rho=0.5\times1+0.2\times2+0.3\times3=1.8,\qquad
\rho=10^{1.8}\approx63\ \Omega\cdot\mathrm m.
$$

与 Voronoi 参数化对比：Voronoi 单元内电阻率恒定、边界跳变，适合尖锐界面；Delaunay 节点值连续插值，模型天然平滑，与 GRF 型先验和 EFDO 的平滑训练分布更一致。作者因此在所有算例中统一用 Delaunay，包括本有尖锐对比的模型——这是为网络一致性付出的表达代价，要意识到。

合成算例先验：节点数 $k\in[30,200]$，电阻率 $\rho\in[1,10^4]\ \Omega\cdot\mathrm m$，节点位置 $y\in[-4800,4800]\ \mathrm m$、$z\in[0,6000]\ \mathrm m$，坐标按千米归一化、电阻率按 $\log_{10}$ 归一化。

## 4 后验分布：似然与三层先验

跨维后验为

$$
p(k,\mathbf c,\boldsymbol\rho\mid\mathbf d)
\propto p(\mathbf d\mid k,\mathbf c,\boldsymbol\rho)\,
p(k)\,p(\mathbf c\mid k)\,p(\boldsymbol\rho\mid k).
$$

原文把先验拆成节点数、节点电阻率、节点位置三部分。节点数先验在 $[k_{\min},k_{\max}]$ 上均匀（原文式（8））：

$$
p(k)=\begin{cases}\dfrac{1}{k_{\max}-k_{\min}}=\dfrac{1}{\Delta k},&k_{\min}\le k\le k_{\max}\\[4pt]0,&\text{其他},\end{cases}
$$

节点电阻率先验同样均匀：

$$
p(\boldsymbol\rho\mid k)=\left(\frac{1}{\rho_{\max}-\rho_{\min}}\right)^k
=\frac{1}{(\Delta\rho)^k}.
$$

注意指数 $k$：每多一个节点，先验密度就多乘一个 $1/\Delta\rho$ 因子——这是跨维模型自动受罚的来源之一（见第 5 节）。

似然取高斯噪声形式。记 EFDO 预测为 $F_{\mathrm{EFDO}}(\theta_k)$，定义数据拟合泛函

$$
\Phi(\theta_k)=\frac12\sum_i
\left(\frac{d_i-F_{\mathrm{EFDO},i}(\theta_k)}{\sigma_i}\right)^2,\qquad
p(\mathbf d\mid\theta_k)\propto e^{-\Phi(\theta_k)}.
$$

合成数据加 $5\%$ 视电阻率噪声、$2\%$ 相位噪声；COPROD2 实测数据经试算选误差下限为视电阻率 $10\%$、相位 $5\%$。

与 SSDR 章对照：那里的目标函数 $\phi_d+\lambda\phi_m$ 是高斯似然加高斯光滑先验的负对数后验，Gauss–Newton 找众数点；这里先验换成“节点数 + 位置 + 电阻率”的均匀先验，且要采样整个后验。正则化参数 $\lambda$ 消失了，但先验边界（$k$ 范围、电阻率范围、误差下限）接替它成为人为设定的关键量。

## 5 RJMCMC：birth / death / move / change

### 5.1 四种提议

采样中节点数、位置、电阻率按 birth-death-move-change 规则更新，每次更新后重新插值成电阻率网格并做 EFDO 正演：

- **birth**：新增一个节点，$k\to k+1$，维度 $3k\to3k+3$；
- **death**：删掉一个节点，$k\to k-1$；
- **move**：移动一个节点位置，维度不变；
- **change**：改变一个节点电阻率，维度不变。

### 5.2 可逆跳跃接受率

普通 Metropolis–Hastings 只能在同维度空间提议。跨维时用 Green 的可逆跳跃接受率：

$$
\alpha=\min\left\{1,\;
\frac{p(\mathbf d\mid\theta')}{p(\mathbf d\mid\theta)}
\cdot\frac{p(\theta')}{p(\theta)}
\cdot\frac{q(\theta\mid\theta')}{q(\theta'\mid\theta)}
\cdot|J|\right\},
$$

四项依次是似然比、先验比、提议比、维度变换的雅可比行列式。birth/death 直接增删参数时通常 $|J|=1$。这个公式的来历是细致平衡：链从 $\theta$ 跳到 $\theta'$ 的概率流，要等于反向跳跃的概率流，维度不同时靠提议比和雅可比把两边的“体积元”对齐。

### 5.3 手算：奥卡姆剃刀从哪来

设 birth 时新节点位置在面积 $A$ 上均匀抽、$\log_{10}\rho$ 在宽度 $\Delta$ 上均匀抽；death 时从 $k+1$ 个节点中等概率删一个；两种移动被选中的概率相同。若节点无序，位置先验 $p(\mathbf c\mid k)=k!/A^k$，则 birth 的先验比为

$$
\frac{p(\theta')}{p(\theta)}
=\frac{(k+1)!/A^{k+1}}{k!/A^k}\cdot\frac{1}{\Delta}
=\frac{k+1}{A\Delta},
$$

提议比为

$$
\frac{q(\theta\mid\theta')}{q(\theta'\mid\theta)}
=\frac{1/(k+1)}{(1/A)(1/\Delta)}
=\frac{A\Delta}{k+1}.
$$

两者恰好抵消，接受率简化为只剩似然比：

$$
\alpha_{\mathrm{birth}}=\min\big\{1,\ e^{-(\Phi'-\Phi)}\big\}.
$$

数值感受：新增节点让 $\Phi$ 从 60 降到 55，似然比 $e^5\approx148$，必接受；若 $\Phi$ 反而升高 2，接受概率 $e^{-2}\approx0.135$。

那“自动偏好简单模型”体现在哪？不在单步接受率里，而在链的停留时间里：多一个节点就多一份先验体积，随机加的节点通常不能持续改善拟合，链很快会通过 death 把它删掉；只有真正被数据需要的结构附近，节点才能长期存活。于是 $k$ 的后验分布偏向“够用但不过剩”的复杂度。但要强调：这依赖 $k\in[30,200]$ 等先验边界，并非完全由数据决定——先验范围设错，后验 $k$ 就被截断。

move/change 若用对称高斯提议且不越界，先验比与提议比都是 1，接受率同样只剩 $\min\{1,e^{-\Delta\Phi}\}$。越界提议直接拒绝（先验为零）。

## 6 后验怎么读

丢弃 burn-in 后，把每个采样模型映射到同一固定网格，逐单元统计：

- 后验均值/中位数模型：整体电性结构；
- 标准差或可信区间宽度：哪里被数据约束、哪里基本靠先验；
- $\Pr(\rho<\rho_{\mathrm{thresh}})$ 概率图：低阻体存在的概率，而不是“有没有”的二值判断；
- $k$ 的直方图与 RMS–$k$ 联合分布：数据实际需要的模型复杂度；
- 预测响应分布：拟合是否在噪声水平内。

注意后验均值模型通常比任何单个采样模型都平滑，它是后验期望，不是某一个真实采样模型；拿它再做正演，响应不等于采样响应的均值（正演非线性）。

COPROD2 应用：先验域 $y\in[-180,240]\ \mathrm{km}$、$z\in[0,60]\ \mathrm{km}$，共生成 150 万个样本（含 $30\%$ burn-in），耗时约 4.95 小时。没有 EFDO 的 300 倍加速，这个采样量用有限体积正演是不可行的——这正是本章方法组合的意义。

## 7 适用边界与批判性阅读

1. **EFDO 误差被当作不存在。**似然里只有数据噪声，没有网络预测误差项。若 EFDO 有系统性偏差（误差在 $5\%$ 内但可能相关），后验会过窄甚至偏离。严格做法应把代理模型误差协方差加进似然：$\sigma_i^2\to\sigma_i^2+\sigma_{\mathrm{EFDO},i}^2$，且要考虑误差相关性。
2. **训练分布是隐式先验。**Delaunay 先验说模型可以怎样，EFDO 训练集决定它能准确认识怎样的模型；两者不一致时，后验被训练分布悄悄塑造。跨域实验就是为暴露这一风险设计的，读结果时要重点看。
3. **加速不含训练成本。**300 倍是训练后单次预测速度；生成 30000 个有限体积训练样本与多 GPU 训练的成本，在换测区、换测点几何、换频率组时要重新付出。
4. **误差下限靠试算。**COPROD2 的 $10\%/5\%$ 是看 RMS 与拟合后选的，这一步带经验调节，削弱了“贝叶斯自动决定”的叙事；误差下限取得越大，后验越宽、结构越平滑。
5. **先验边界是硬约束。**$k\le200$、$\rho\le10^4\ \Omega\cdot\mathrm m$ 之外的模型概率为零；真实结构若需要更多节点或更大对比度，后验只能在边界内妥协。
6. **二维与畸变问题不因采样而消失。**三维效应、静态位移若未建模，会被后验“认真地”解释成二维结构，不确定性再完整也只是错误模型内的不确定性。
7. **混合效率。**高维跨维空间里随机游走式提议混合慢，150 万样本的有效样本量远小于名义值；读论文时应看多链一致性与 burn-in 后 RMS、$k$ 是否平稳。

与时域去噪项目的联系有两条：一是 EFDO 的教训——代理/去噪模型的误差必须进入后续反演的似然，否则不确定性是假的精确；二是 GRF + 块状异常的训练集设计，与去噪项目“训练集生成是最关键一环”的判断完全一致，分布覆盖决定泛化上限。

## 8 自检题

1. EFDO 学的是函数还是算子？输入输出各是什么函数？
2. 谱卷积为什么适合 MT 扩散场？截断高频模态相当于对响应做了什么假设？
3. Delaunay 与 Voronoi 参数化在界面表达上有何区别？作者为什么统一用 Delaunay？
4. birth 接受率中先验比与提议比为什么能抵消？若新节点电阻率不是从先验抽、而是从当前模型附近的高斯抽，公式哪一项变？
5. 后验均值模型为什么比单个采样模型平滑？它能直接拿来做地质解释吗？
6. 若 EFDO 预测有 $3\%$ 系统偏差而似然只含 $5\%$ 数据噪声，后验会出什么问题？

> 参考：Liao, W., Peng, R., Chen, B., Lin, H., Liu, H., & Hu, X. (2026). Efficient 2-D trans-dimensional Bayesian inversion of MT data using an extended Fourier DeepONet Network. *Geophysical Journal International*, 246(1), ggag134. EFDO 前作：Liao et al. (2025), *Geophysics*, 90(2), F11–F25。跨维采样原理见 Green (1995) 可逆跳跃 MCMC 与 Malinverno (2002) 的地球物理应用；二维跨维 MT 先行工作见 Blatter et al. (2021) 的高斯过程参数化方案。
