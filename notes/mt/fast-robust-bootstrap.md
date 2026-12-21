# 快速稳健自助法在大地电磁传递函数不确定性分析中的应用

**原文**：Usui, Y. et al. (2025). Application of the fast and robust bootstrap method to the uncertainty analysis of the magnetotelluric transfer function. *Geophysical Journal International*, 242(1). DOI: 10.1093/gji/ggaf162。原文为 CC BY 4.0 开放获取，本文为中文译述与推导讲解，并注明出处。

**一句话**：稳健估计器给出的阻抗 $\hat{\mathbf Z}$ 需要误差棒；普通自助法准但慢且会被异常段带偏，固定权重自助法快但系统性低估误差；本文把固定权重近似用不动点方程的一阶泰勒展开校正回来，得到与普通自助法相当的标准误、与固定权重法相当的速度。

---

## 1 逐节译述

### 1.1 引言：问题从哪里来

MT 在频域的基本关系是式 (1)：

$$\mathbf E=\mathbf Z\mathbf B,\qquad \mathbf E=\begin{pmatrix}E_x\\E_y\end{pmatrix},\ \mathbf B=\begin{pmatrix}B_x\\B_y\end{pmatrix},\ \mathbf Z=\begin{pmatrix}Z_{xx}&Z_{xy}\\Z_{yx}&Z_{yy}\end{pmatrix}$$

$\mathbf E\in\mathbb C^2$（mV/km），$\mathbf B\in\mathbb C^2$（nT），$\mathbf Z\in\mathbb C^{2\times2}$ 是传递函数（阻抗张量），是反演的输入数据。文化噪声（直流电气化铁路、电力线、车辆）和非均匀源会畸变观测。两条常规防线是：(1) 远参考法——在噪声与本地不相干的远处台站同步记录磁场，用本地场与参考场的互功率谱代替本地磁场自功率谱，避免本地磁场噪声自功率带来的偏差；(2) 稳健加权——迭代重加权最小二乘（IRLS）压低异常数据段的权重。

关键转折：传递函数是**估计量**，必然有不确定性，标准误（SE）必须估准。反演中人们常用误差下限（error floor）人为调整 SE，但噪声造成的 SE 可能大于误差下限，这不是估不准的借口；在概率反演里 SE 不准会直接让电阻率置信区间过宽或过窄。

已有三条路各有毛病：

- **参数化方法**：假设数据分布已知。MT 数据的随机分布难以准确推断，Chave & Thomson 因此质疑其有效性；对稳健远参考法只有近似公式，Eisel & Egbert (2001) 证明该近似可能给错不确定性。
- **普通自助法**：非参数，从原数据段有放回重抽样、每次完整重算估计，用重算值的散布估标准误。毛病一是慢：稳健估计本身要迭代，再乘上成千上万次重抽样，长时高采样率数据可能算到不现实。毛病二是**不稳健**：原数据里异常段占比即使低于稳健估计的容忍上限，某次重抽样里异常段被重复抽中、占比被放大，就可能超过容忍上限，那一次的估计被异常段显著拉偏，污染标准误推断。
- **固定权重自助法**：把原始数据算出的自适应权重冻住，重抽样时只用预定权重重算估计。快，也不会被异常段带偏（异常段始终是低权重）；但权重被当作已知常数，估计的变异性被系统性低估。Eisel & Egbert 用固定权重刀切法（jackknife）也观察到同样的低估。

Salibián-Barrera & Zamar (2002) 在统计学中提出的**快速稳健自助法（FRB）**正是为补这个缺口：用稳健估计器不动点方程的线性近似，校正固定权重近似。本文首次把 FRB 系统地用于 MT 传递函数的 SE 估计，用合成与实测数据验证。

### 1.2 方法：两个估计器 + FRB 校正

作者把 FRB 用在两个稳健远参考估计器上：M 估计器远参考法（Chave & Thomson 路线）和作者团队 2024 年提出的 RRMS 估计器（稳健远参考多元回归 S 估计器）。数据段用重叠分段平均（section averaging）得到频谱系数，下标 $i=1,\dots,n$ 是数据段编号。

#### 1.2.1 M 估计器远参考法（式 2–8）

非稳健远参考估计按行写（式 2、3，以 $x$ 行为例）：

$$\hat{\mathbf Z}_x=[\hat Z_{xx}\ \hat Z_{xy}]=\left(\sum_{i=1}^{n}E_{x,i}\mathbf B_{r,i}^{H}\right)\left(\sum_{i=1}^{n}\mathbf B_i\mathbf B_{r,i}^{H}\right)^{-1}$$

读法：分子是电场与参考磁场的互谱（$1\times2$ 行向量），分母是本地磁场与参考磁场的互谱（$2\times2$ 矩阵），上标 $H$ 是共轭转置。为什么这样能消偏差：本地磁场 $\mathbf B_i=\mathbf B_i^{\text{信号}}+\mathbf B_i^{\text{噪声}}$，若用自谱 $\sum\mathbf B_i\mathbf B_i^H$，噪声自功率 $\sum\mathbf B_i^{\text{噪声}}(\mathbf B_i^{\text{噪声}})^H$ 不消失，分母被抬高、阻抗被压低；换成与参考场 $\mathbf B_{r,i}$ 的互谱后，本地噪声与参考场不相干，期望为零，只剩信号项。

稳健化就是给每段加自适应权重 $w_i$（式 4）：

$$\hat{\mathbf Z}_j=\left(\sum_i w_i E_{j,i}\mathbf B_{r,i}^{H}\right)\left(\sum_i w_i\mathbf B_i\mathbf B_{r,i}^{H}\right)^{-1},\qquad j=x,y$$

权重用 Tukey 双权函数（式 5、6）。先定义 $\rho$ 函数：

$$\rho(x)=\begin{cases}\dfrac{x^2}{2}-\dfrac{x^4}{2c^2}+\dfrac{x^6}{6c^4},&|x|\le c\\[6pt]\dfrac{c^2}{6},&|x|>c\end{cases}$$

再由导数得到权重 $w(|R_i|,s)=\rho'(|R_i|/s)\big/(|R_i|/s)$，其中 $R_i$ 是回归残差（如 $E_{x,i}-\hat{\mathbf Z}_x\mathbf B_i$），$s$ 是尺度参数，$c$ 是降权阈值常数。推导一下 $\rho'$：对第一段求导，$\rho'(x)=x-\dfrac{2x^3}{c^2}+\dfrac{x^5}{c^4}=x\left(1-\dfrac{x^2}{c^2}\right)^2$；代入 $x=|R_i|/s$ 再除以 $|R_i|/s$，得到教科书形式的双权权重：

$$w_i=\left(1-\left(\frac{|R_i|}{cs}\right)^2\right)^2\ \text{（}|R_i|\le cs\text{）},\qquad w_i=0\ \text{（}|R_i|>cs\text{）}$$

物理含义：残差远小于 $cs$ 的段权重≈1（正常参与）；残差接近 $cs$ 时权重平滑降到 0；超过 $cs$ 的段被完全剔除。$\rho$ 在 $|x|>c$ 后变平（导数为零）正是“再大的异常也不再增加影响”的数学表达，这叫 redescending（再下降）权重。

尺度 $s$ 必须可微，FRB 才能对它求偏导，所以作者用 M 尺度估计（式 7、8）：

$$s=\sqrt{\frac{1}{nb_0}\sum_{i=1}^{n}\nu(|R_i|,s)},\qquad \nu(|R_i|,s)=\frac{\rho(|R_i|/s)}{(|R_i|/s)^2}\,s^2\ \text{（}|R_i|\ne0\text{）}$$

$b_0$ 由假设 $x$ 服从 Rayleigh 分布时 $\rho(x)$ 的期望确定（复残差模长在高斯假设下服从 Rayleigh 分布，这是选它的原因）。注意式 (7) 两边都有 $s$，它本身也是不动点方程，要迭代求解。每行方程的实未知数共 5 个：阻抗一行的 2 个复数 = 4 个实数，加尺度 $s$ 1 个。这个数字 5 后面决定雅可比矩阵是 $5\times5$。

#### 1.2.2 RRMS 估计器（式 9–18）

M 估计器远参考法有个已知弱点：它只看电场残差，本地**磁场**里的异常段压不住。RRMS 的想法是把本地电磁场整体作为因变量、参考磁场作为自变量，做两输入多输出的稳健多元回归（式 9）：

$$\begin{pmatrix}\mathbf E_i\\\mathbf B_i\end{pmatrix}=\begin{pmatrix}\hat{\mathbf U}\\\hat{\mathbf V}\end{pmatrix}\mathbf B_{r,i}+\text{残差}$$

$\hat{\mathbf U},\hat{\mathbf V}\in\mathbb C^{2\times2}$ 是本地场与参考场之间的台站间传递函数（ISTF）。阻抗由式 (10) 得到：$\hat{\mathbf Z}=\hat{\mathbf U}\hat{\mathbf V}^{-1}$。为什么等价于远参考：$\mathbf E=\mathbf Z\mathbf B$ 且 $\mathbf E=\mathbf U\mathbf B_r$、$\mathbf B=\mathbf V\mathbf B_r$，消去 $\mathbf B_r$ 得 $\mathbf U=\mathbf Z\mathbf V$，故 $\mathbf Z=\mathbf U\mathbf V^{-1}$。

稳健化用 S 估计器：权重不再只看单个残差模长，而看四维残差向量 $\mathbf R_i=(\mathbf E_i-\hat{\mathbf U}\mathbf B_{r,i};\ \mathbf B_i-\hat{\mathbf V}\mathbf B_{r,i})$（式 18）的马氏距离（式 14）：

$$\delta_i=\sqrt{\mathbf R_i^{H}\mathbf C^{-1}\mathbf R_i}$$

$\mathbf C=\mathrm{diag}(\sigma_1^2,\sigma_2^2,\sigma_3^2,\sigma_4^2)$ 是对角协方差阵，约束 $|\mathbf C|=1$（式 12 的归一化 $\mathbf C\leftarrow\mathbf C/\det(\mathbf C)^{1/4}$），整体尺度由 $s$ 单独承担（式 13，与式 7 同型）。权重 $w(\delta_i,s)$ 与 $\nu(\delta_i,s)$ 见式 (16)、(17)，形式与式 (5)、(8) 相同，只是自变量换成马氏距离。协方差更新式 (15)：

$$\mathbf C=\frac{\sum_i w(\delta_i,s)\,D(\mathbf R_i\mathbf R_i^{H})}{\sum_i w(\delta_i,s)\,(\delta_i/s)^2/4}$$

$D(\cdot)$ 是提取对角元的算子。分母里的 $/4$ 来自残差维数 4。关键点：因为 $\delta_i$ 混合了电场和磁场四个分量的残差，本地磁场出现异常时 $\delta_i$ 同样变大、权重同样被压低——这正是 RRMS 相对 M 估计器的增益。未知数总数：$\hat{\mathbf U},\hat{\mathbf V}$ 共 16 个实数 + 4 个归一化方差 + 尺度 $s$ = 21 个；因 $|\mathbf C|=1$ 约束去掉 1 个自由度，FRB 里参数向量取 20 维。

#### 1.2.3 FRB 核心推导（式 19–25）

这是全篇的心脏，逐步推。

**第 0 步：把稳健估计看成不动点。** IRLS 的每一步是“用当前参数算权重 → 加权回归得新参数”。收敛时参数不再变，即（式 19）：

$$\hat{\boldsymbol\theta}=G(\hat{\boldsymbol\theta})$$

$\hat{\boldsymbol\theta}$ 是未知参数排成的实向量（M 估计器 5 维，RRMS 20 维），$G$ 是“更新一步”的映射（M 估计器对应式 4–8，RRMS 对应式 11–17）。

**第 1 步：普通自助法的贵在哪里。** 每个重抽样样本 $\#$ 都要解自己的不动点 $\hat{\boldsymbol\theta}^{\#}=G^{\#}(\hat{\boldsymbol\theta}^{\#})$（式 20），即把整个 IRLS 迭代重跑一遍。

**第 2 步：固定权重近似 = 只走一步。** 从原估计出发，在新样本上只更新一次（式 21）：

$$\hat{\boldsymbol\theta}^{1,\#}=G^{\#}(\hat{\boldsymbol\theta})$$

这正是固定权重自助法：权重由原参数 $\hat{\boldsymbol\theta}$ 决定（冻结），只重算加权公式。它低估变异性的原因：真实的 $\hat{\boldsymbol\theta}^{\#}$ 还要继续迭代，权重随参数一起动；一步近似把这部分反馈砍掉了。

**第 3 步：泰勒展开补回反馈。** 对原不动点方程在真值 $\boldsymbol\theta$ 附近一阶展开（式 22）：

$$\hat{\boldsymbol\theta}\approx G(\boldsymbol\theta)+\nabla G(\boldsymbol\theta)\,(\hat{\boldsymbol\theta}-\boldsymbol\theta)$$

$\nabla G$ 是 $G$ 的雅可比矩阵（$\partial G_a/\partial\theta_b$，$a$ 是自由指标=输出分量，$b$ 是哑指标=求和/求导分量）。移项：$\hat{\boldsymbol\theta}-\boldsymbol\theta\approx G(\boldsymbol\theta)-\boldsymbol\theta+\nabla G(\boldsymbol\theta)(\hat{\boldsymbol\theta}-\boldsymbol\theta)$，把含 $\hat{\boldsymbol\theta}-\boldsymbol\theta$ 的项合并：

$$\big[\mathbf I-\nabla G(\boldsymbol\theta)\big](\hat{\boldsymbol\theta}-\boldsymbol\theta)\approx G(\boldsymbol\theta)-\boldsymbol\theta$$

两边乘 $\sqrt n$ 并左乘逆矩阵，得式 (23)：

$$\sqrt n\,(\hat{\boldsymbol\theta}-\boldsymbol\theta)\ \overset{d}{\approx}\ \big[\mathbf I-\nabla G(\hat{\boldsymbol\theta})\big]^{-1}\sqrt n\,\big(G(\boldsymbol\theta)-\boldsymbol\theta\big)$$

（$\nabla G(\boldsymbol\theta)$ 用 $\nabla G(\hat{\boldsymbol\theta})$ 近似。）读法：估计误差 = 一步更新的波动 $G(\boldsymbol\theta)-\boldsymbol\theta$，再被矩阵 $[\mathbf I-\nabla G]^{-1}$ 放大。这个放大矩阵就是反馈的几何级数 $\mathbf I+\nabla G+(\nabla G)^2+\cdots$ 的闭式：参数动一点 → 权重变 → 估计再同向动一点 → ……固定权重法只取级数的第一项 $\mathbf I$，所以低估。

**第 4 步：把渐近分布搬到自助世界。** 自助法原理：$\hat{\boldsymbol\theta}^{\#}-\hat{\boldsymbol\theta}$ 的分布近似 $\hat{\boldsymbol\theta}-\boldsymbol\theta$ 的分布，$G^{\#}(\hat{\boldsymbol\theta})-\hat{\boldsymbol\theta}$ 的分布近似 $G(\boldsymbol\theta)-\boldsymbol\theta$ 的分布。代入式 (23) 得式 (24)，再用式 (21) 的记号整理，得到 FRB 校正公式（式 25）：

$$\boxed{\ \hat{\boldsymbol\theta}^{R,\#}=\hat{\boldsymbol\theta}+\big[\mathbf I-\nabla G(\hat{\boldsymbol\theta})\big]^{-1}\big(\hat{\boldsymbol\theta}^{1,\#}-\hat{\boldsymbol\theta}\big)\ }$$

计算结构一目了然：雅可比 $\nabla G(\hat{\boldsymbol\theta})$ 和校正矩阵只依赖原始数据，**算一次**；每个自助样本只算便宜的一步近似 $\hat{\boldsymbol\theta}^{1,\#}$，再乘校正矩阵。所以速度≈固定权重法。稳健性也一目了然：异常段在重抽样中出现再多次，它在一步近似里用的仍是原估计给的低权重，不会因被重复抽中而“洗白”，所以避免普通自助法的误差高估。

**标量小例子**（配套代码 [frb_examples.py](../examples/frb_examples.py) 实测）：$\hat\theta=10$、一步近似 10.3、导数 $g'=0.4$ 时，校正因子 $1/(1-0.4)\approx1.67$，偏差由 +0.3 校正为 +0.5。代码里 200 段含 10% 异常的标量稳健回归：$\hat\theta=1.9898$（真值 2），$g'=0.1756$，校正因子 1.2131；2000 次重抽样下普通自助法标准误 0.0234、固定权重 0.0191（低估约 18%）、FRB 0.0232（与普通法差 <1%）；普通法总迭代 24393 步，FRB 只需 2000 步一步更新加 1 次导数。

![三种自助法标准误对比与自助分布宽度](../assets/frb-se-comparison.svg)

左图：固定权重法标准误明显偏低，FRB 校正后与普通法几乎重合。右图：FRB 的自助分布比固定权重法宽，宽出的部分正是权重反馈贡献的变异性。

**第 5 步：两个估计器的具体参数向量（式 26–35）。** M 估计器：固定权重近似式 (26)、(27) 就是把式 (4)、(7) 中的数据换成重抽样数据、权重中的残差用原估计计算；参数向量 $\mathbf u=(\mathrm{Re}\hat Z_{xx},\mathrm{Im}\hat Z_{xx},\mathrm{Re}\hat Z_{xy},\mathrm{Im}\hat Z_{xy})^\top\in\mathbb R^4$ 加 $s$，雅可比是分块的 $5\times5$ 矩阵（式 28）：

$$\nabla G(\hat{\boldsymbol\theta})=\begin{pmatrix}\partial\mathbf z/\partial\mathbf u^\top & \partial\mathbf z/\partial s\\ \partial s/\partial\mathbf u^\top & \partial s/\partial s\end{pmatrix}$$

RRMS：固定权重近似式 (29)–(34)，雅可比 $20\times20$ 分块（式 35），块对应 $\mathbf t$（$\hat{\mathbf U},\hat{\mathbf V}$ 的 16 个实部/虚部）、$\boldsymbol\varsigma$（$\mathbf C$ 对角元去掉最小者后剩 3 个）、$s$。偏导的解析表达式在附录 A。校正后由 $\hat{\mathbf U}^{R,\#}(\hat{\mathbf V}^{R,\#})^{-1}$ 得该重抽样的阻抗。

**第 6 步：由重抽样散布算标准误（式 36、37）。** 对每个阻抗分量 $i\in\{xx,xy,yx,yy\}$，$m$ 次重抽样（本文 $m=10000$）：

$$\delta|Z_i|=\sqrt{\frac{1}{2(m-2)}\sum_{j=1}^{m}\big|Z_{i,j}^{R,\#}-\bar Z_i^{R,\#}\big|^2}$$

分母 $2(m-2)$ 的来历：复数分量有实、虚两个自由度，$|Z_{i,j}-\bar Z_i|^2$ 是实部偏差平方与虚部偏差平方之和；除以 2 是把两者合并（pooled）成单个标准误，隐含假设实部与虚部方差相等。视电阻率与相位的误差棒再由一阶误差传播从阻抗 SE 换算。

对照组还有参数化方法（式 38、39，Eisel & Egbert 公式）：协方差正比于 $\sum w_i^2|R_i|^2\big/\big(\sum\psi'(|R_i|,s)\big)^2$ 再夹互谱矩阵的逆，$\psi$ 是 Tukey 权重的影响函数。RRMS 的阻抗 SE 还要再经一层误差传播。

### 1.3 结果与讨论

验证指标先说清：合成数据有真值，用归一化均方根 NRMS（式 40）评判 SE 是否估准：

$$\mathrm{NRMS}=\sqrt{\frac{1}{8n_f}\sum_{i=1}^{n_f}\sum_{\text{四分量}}\frac{|\hat Z(f_i)-Z(f_i)|^2}{\delta|Z(f_i)|^2}}$$

若 SE 准确且实/虚部近似高斯，NRMS≈1；NRMS≪1 说明 SE 高估，NRMS≫1 说明低估。分母 $8n_f$ = 每频率 4 分量 × 实虚 2 自由度。

**合成数据**：32 Hz 采样、3 天，由正演真值传递函数生成，本地与参考站都加了时变幅度的高斯噪声和概率 $10^{-4}$ 的尖峰噪声；周期 <30 s 时磁场噪声功率大于信号，电场噪声在周期 <~100 s 都压过信号。结果：

- 参数化方法 SE 明显高估，NRMS 仅 0.40（M 估计器）和 0.15（RRMS）。
- 固定权重法 SE 系统性偏低：M 估计器在周期 >100 s 时只有普通自助法的约 0.5 倍；RRMS 则在短周期低估更甚。
- FRB 与普通自助法的 SE 之比在绝大多数周期≈1，NRMS≈1；$Z_{xy}$ 重抽样散点图形状与普通法几乎一致，固定权重法的散布则明显更小。
- 计算时间（Xeon Gold 6326，10000 次重抽样）：周期 2 s 时普通自助法 M 估计器 1543 s、RRMS 2584 s；FRB 分别 28 s 和 80 s，与固定权重法（28 s、81 s）几乎相同。周期越短数据段越多，差距越大。
- **失效情形**：最短两个周期（1 s、1.3 s）FRB 之比明显偏离 1。此时 $Z_{xy}$ 的 SE 超过其模长的 15%，重抽样估计离原估计太远，泰勒展开的高阶项不可忽略，线性校正补不回来。同时普通自助法在 1 s 出现一个极端离群的重抽样估计（异常段占比被放大、稳健降权失效），把误差棒撑大——这正是普通法不稳健的现场证据；固定权重与 FRB 没有这个离群点。

**实测数据**：日本东北 KTM221（草地，中等噪声）与 KTM205（小水电站与林道旁，噪声大），32 Hz、3 天，参考站距本地 150 km 以上。结论与合成一致：参数化高估、固定权重低估（个别周期不到普通法的一半）、FRB 多数周期与普通法相当。两个细节值得注意：其一，KTM205 上 M 估计器的测深曲线不连续（压不住磁场异常，车辆噪声），RRMS 曲线平滑、误差棒小——这是估计器本身的差别，不是 SE 方法的差别；即便如此 FRB 给的 SE 仍比固定权重更接近普通法。其二，KTM221 的 $Z_{yx}$ 在 8 s 与 10.7 s 周期 SE 超过模长 30%，FRB 散点形状与普通法明显不同，再次印证“SE 大时线性校正不完美”。

### 1.4 结论

作者结论：FRB 多数情况下以固定权重法的速度给出与普通自助法相当的 SE，还能避免普通法因异常数据高估误差；SE 大时校正不完美，但优势大于局限，是计算 MT 传递函数标准误的有效实用方法。展望：本文两个估计器都能解析求偏导；对难以解析求导的稳健估计器，可用 delta 方法数值求偏导，FRB 仍可推广。

---

## 2 分析：这篇到底贡献了什么、边界在哪

**贡献定位**：FRB 本身是 2002 年的统计学方法，本文的贡献是把它正确移植到 MT 两个稳健远参考估计器上——难点在把估计器写成不动点方程并解析求出雅可比（附录 A），以及用有真值的合成数据（NRMS）+ 实测数据双重验证。这是“成熟工具的正确落地”型创新，不夸张但极实用，且已并入开源 TRACMT。

**三条边界，读的时候要带在身上**：

1. **SE 大时失效有明确阈值感**：文中两个失效例都是 SE 超过分量模长 15%（合成 1–1.3 s）和 30%（KTM221 $Z_{yx}$）。实用判据：SE/|Z| ≳ 15% 的频点，FRB 误差棒只能当量级参考，最好对这些频点单独跑普通自助法或干脆降权/剔除。
2. **自助法的前提是数据段可交换**。重叠分段平均让相邻段本身相关；若噪声有长相关（如小时级慢漂移），段间相关性会让所有自助法（包括普通法）的 SE 偏乐观。FRB 修的是权重反馈，不修相关性。
3. **合并标准误假设实/虚部等方差**（式 36 的除以 2）。强各向异性或源极化时这个假设未必成立，此时应保留复协方差而不是单个 $\delta|Z|$。

**对你的工作**：你的数据无远参考，两个估计器不能直接套；但不动点校正思想对单站稳健估计同样成立，雅可比可用 delta 法数值求。更重要的是一个检查项：深度学习去噪会压低数据段间散布，去噪后用任何自助法算的 SE 都可能被系统性低估，进而让反演过度拟合。评估去噪增益时应同时报告去噪前后 SE 的变化，并用 NRMS 式思路（与独立估计对照）核查误差棒是否诚实。
