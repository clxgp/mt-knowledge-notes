# 快速稳健自助法在大地电磁传递函数不确定性分析中的应用（精读稿）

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

**标量小例子**（配套代码 `toy_examples.py` 实测）：$\hat\theta=10$、一步近似 10.3、导数 $g'=0.4$ 时，校正因子 $1/(1-0.4)\approx1.67$，偏差由 +0.3 校正为 +0.5。代码里 200 段含 10% 异常的标量稳健回归：$\hat\theta=1.9898$（真值 2），$g'=0.1756$，校正因子 1.2131；2000 次重抽样下普通自助法标准误 0.0234、固定权重 0.0191（低估约 18%）、FRB 0.0232（与普通法差 <1%）；普通法总迭代 24393 步，FRB 只需 2000 步一步更新加 1 次导数。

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

## 上传前补充（2026-12-27）：公式补桥与逻辑修正

> 本节为上传学习网站时对原精读稿的逐式审计补充：补符号定义、维度与量纲、推导跳步和逻辑链缺口，并修正个别表述。补充均为原理说明或示意验算，不冒充论文报告的做法或数值；标注「须核原文」处表示原稿未报告、复现前应回原文确认。与正文表述冲突处以本节为准。

### F1. 锚点：1.2.1 M 估计器远参考法（式 2–8）

> 式 (2) 不是最小二乘的正规方程，而是**工具变量（instrumental variables）估计方程**：要求参考场与残差不相关，
> $$\sum_{i=1}^n\big(E_{x,i}-\hat{\mathbf Z}_x\mathbf B_i\big)\mathbf B_{r,i}^{H}=0
> \;\Longrightarrow\;
> \hat{\mathbf Z}_x\Big(\sum_i\mathbf B_i\mathbf B_{r,i}^{H}\Big)=\sum_i E_{x,i}\mathbf B_{r,i}^{H},$$
> 右乘逆矩阵即得式 (2)。注意分母 $\sum_i\mathbf B_i\mathbf B_{r,i}^{H}$ 一般**不是 Hermite 矩阵**（本地场与参考场不对称），可逆条件是它与参考场张成的两个极化方向都有足够相干信号；参考场若只有一个极化方向占优，该矩阵接近奇异，$\hat{\mathbf Z}_x$ 的方差会爆炸——这与权重无关，FRB 也救不了。标量小例子：真值 $Z=2$，本地磁场信号方差 1、噪声方差 1 且与信号独立，电场 $E=2B^{\text{信号}}+$ 独立噪声。用自谱估计 $\mathbb E[B^*E]/\mathbb E|B|^2=2/2=1$，被压低一半；用与本地噪声独立的参考场 $B_r$，$\mathbb E[B_r^*E]/\mathbb E[B_r^*B]=2/1=2$，无偏。电场自身噪声与 $B_r$ 不相关，所以不产生偏差，只增大方差——远参考消的是磁场噪声的偏差，不是全部噪声。

### F2. 锚点：1.2.1 权重与尺度（式 5–8）

> 两处 $0/0$ 都要用极限理解。$|R_i|\to0$ 时 $\rho(x)\approx x^2/2$，故 $w_i=(1-(|R_i|/cs)^2)^2\to1$（残差为零的段权重最大，合理）；$\nu(|R_i|,s)=\rho(|R_i|/s)s^4/|R_i|^2\to s^2/2$。量纲检查：$s$ 与残差 $R_i$ 同量纲（电场量纲），$\nu$ 是 $s^2$ 量纲，式 (7) 两边都是 $s^2$，$b_0$ 无量纲；把式 (7) 改写为 $\frac1n\sum_i\nu(|R_i|,s)/s^2=b_0$ 可见 $b_0$ 的作用是「校准」：当残差模长服从假定的 Rayleigh 分布时，左端期望恰为 $b_0$，于是 $s$ 估的是该分布的尺度。$c$ 无量纲，阈值是 $cs$ 即「几个尺度以外算异常」。**精读稿未报告 $c$ 与 $b_0$ 的具体数值**（原文应有），复现权重前须回原文核对，不能套用实数回归的常用 $c=4.685$——那是实高斯残差的校准，复残差模长（Rayleigh）不同。

### F3. 锚点：1.2.3 第 5 步 M 估计器参数向量（式 26–28）

> 把一步更新映射写成 $G(\boldsymbol\theta)=(G_{\mathbf z}(\mathbf u,s),\,G_s(\mathbf u,s))$：$G_{\mathbf z}\in\mathbb R^4$ 是用当前权重重算的阻抗行（实部/虚部），$G_s\in\mathbb R$ 是用式 (7) 重算的尺度。式 (28) 的 $\partial\mathbf z/\partial\mathbf u^\top$ 应读作 $\partial G_{\mathbf z}/\partial\mathbf u^\top$（$4\times4$），$\partial\mathbf z/\partial s$ 是 $4\times1$，$\partial s/\partial\mathbf u^\top$ 是 $1\times4$，$\partial s/\partial s$ 是标量 $\partial G_s/\partial s$——分子是「更新后的 $s$」、分母是「输入的 $s$」，是两个不同的量。还要注意：$x$ 行与 $y$ 行各有一套 $(\mathbf u,s)$，即每个频点跑**两次** 5 维 FRB；两行之间的误差相关性（$\hat Z_{xy}$ 与 $\hat Z_{yx}$ 的协方差）不在这个框架内，合并成单个 $\delta|Z|$ 时默认丢弃。

### F4. 锚点：1.2.2 RRMS 估计器（式 9–18）

> 与式 (4) 同型，$\hat{\mathbf U},\hat{\mathbf V}$ 的一步更新应是四维因变量 $\mathbf Y_i=(\mathbf E_i;\mathbf B_i)$ 对参考场的加权工具变量回归（原理补充，具体符号以原文式 11 为准）：
> $$\begin{pmatrix}\hat{\mathbf U}\\\hat{\mathbf V}\end{pmatrix}=\Big(\sum_i w_i\mathbf Y_i\mathbf B_{r,i}^{H}\Big)\Big(\sum_i w_i\mathbf B_{r,i}\mathbf B_{r,i}^{H}\Big)^{-1},\qquad w_i=w(\delta_i,s).$$
> 式 (15) 的 $/4$ 可由迹恒等式看清：分子矩阵记 $\mathbf A=\sum_i w_i D(\mathbf R_i\mathbf R_i^H)$，则 $\mathrm{tr}(\mathbf C^{-1}\mathbf A)=\sum_i w_i\delta_i^2$（因为 $\delta_i^2=\sum_k|R_{ik}|^2/C_{kk}$）；除以分母 $\sum_i w_i(\delta_i/s)^2/4$ 后 $\mathrm{tr}(\mathbf C^{-1}\mathbf C_{\text{新}})=4s^2$，即归一化使四个分量的平均马氏距离平方等于 $s^2$，$/4$ 正是「对 4 个复分量取平均」。量纲上 $\mathbf C$ 经 $|\mathbf C|=1$ 归一化后对角元不再是各分量方差本身，$\delta_i$ 与 $s$ 单独看量纲不干净，但权重只用无量纲比值 $\delta_i/s$，结论不受影响。另外 $\delta_i$ 是 4 维复残差（8 个实自由度）的模长，高斯假设下服从 $\chi_8$ 型分布而非 M 估计器的 Rayleigh（$\chi_2$），校准常数 $b_0$ 原则上应随维数改变；精读稿未说明 RRMS 的 $b_0$ 取法，须核原文。

### F5. 锚点：1.2.3 第 3–4 步泰勒展开与自助搬运（式 22–25）

> 式 (22) 的来历是把 $G(\hat{\boldsymbol\theta})$ 在真值 $\boldsymbol\theta$ 处展开，再用不动点条件 $G(\hat{\boldsymbol\theta})=\hat{\boldsymbol\theta}$ 替换左端：
> $$\hat{\boldsymbol\theta}=G(\hat{\boldsymbol\theta})\approx G(\boldsymbol\theta)+\nabla G(\boldsymbol\theta)(\hat{\boldsymbol\theta}-\boldsymbol\theta).$$
> 注意 $G$ 本身依赖数据，$G(\boldsymbol\theta)$ 是「拿同一批数据、从真值出发走一步」的结果，它的随机性来自数据。从自助世界看，校正公式 (25) 正是对方程 $F^{\#}(\boldsymbol\theta)=\boldsymbol\theta-G^{\#}(\boldsymbol\theta)=0$ 从 $\hat{\boldsymbol\theta}$ 出发走**一步牛顿法**，只是把牛顿法需要的雅可比 $\nabla G^{\#}(\hat{\boldsymbol\theta})$（每个重抽样都要算）换成原始数据的 $\nabla G(\hat{\boldsymbol\theta})$（只算一次）：
> $$\hat{\boldsymbol\theta}-[\mathbf I-\nabla G(\hat{\boldsymbol\theta})]^{-1}\big(\hat{\boldsymbol\theta}-G^{\#}(\hat{\boldsymbol\theta})\big)=\hat{\boldsymbol\theta}+[\mathbf I-\nabla G(\hat{\boldsymbol\theta})]^{-1}\big(\hat{\boldsymbol\theta}^{1,\#}-\hat{\boldsymbol\theta}\big).$$
> 这也解释了失效模式：一步牛顿只在初值离根不远时准，SE 大（重抽样估计离原估计远）时高阶项不可忽略。式 (23) 两边的 $\sqrt n$ 在搬到自助世界时约掉，因为自助类比是 $\hat{\boldsymbol\theta}^{\#}-\hat{\boldsymbol\theta}\leftrightarrow\hat{\boldsymbol\theta}-\boldsymbol\theta$、$G^{\#}(\hat{\boldsymbol\theta})-\hat{\boldsymbol\theta}\leftrightarrow G(\boldsymbol\theta)-\boldsymbol\theta$，两边同乘的 $\sqrt n$ 不影响有限样本的校正公式 (25)，它只是渐近分布的记账符号。标量验算：$\hat\theta=10$、一步近似 $10.3$、$g'=0.4$，牛顿一步得 $10+0.3/(1-0.4)=10.5$，与正文一致。

### F6. 锚点：1.2.3 第 3 步「放大矩阵」读法（式 23 后）

> 级数 $\mathbf I+\nabla G+(\nabla G)^2+\cdots=[\mathbf I-\nabla G]^{-1}$ 只在谱半径 $\rho(\nabla G)<1$ 时收敛，这正是 IRLS 迭代局部收敛（压缩映射）的条件；$\rho(\nabla G)$ 接近 1 时校正矩阵接近奇异，线性校正本身不可靠。且校正不总是放大：$\nabla G$ 的特征值 $\lambda$ 对应方向的校正因子是 $1/(1-\lambda)$，$\lambda=0.4$ 时为 $1.67$（放大），$\lambda=-0.4$ 时为 $0.71$（**缩小**，此时固定权重法反而高估该方向的变异性），$\lambda$ 为复数时还会旋转偏差方向。准确说法是：FRB 补回的是权重反馈的全部一阶效应，方向和大小由 $\nabla G$ 的谱决定；正文合成/实测中固定权重系统性低估，说明这些估计器的主导特征值为正，但这不是普遍定理。

### F7. 锚点：1.2.3 第 5 步雅可比（式 28、35，附录 A）

> 雅可比的骨架只有两条求导规则。其一，矩阵逆的微分 $d(\mathbf A^{-1})=-\mathbf A^{-1}(d\mathbf A)\mathbf A^{-1}$；对 $\hat{\mathbf Z}_j=\mathbf N\mathbf A^{-1}$（$\mathbf N=\sum_i w_iE_{j,i}\mathbf B_{r,i}^H$，$\mathbf A=\sum_i w_i\mathbf B_i\mathbf B_{r,i}^H$）得
> $$d\hat{\mathbf Z}_j=\big(d\mathbf N-\hat{\mathbf Z}_j\,d\mathbf A\big)\mathbf A^{-1},$$
> 而 $d\mathbf N,d\mathbf A$ 只通过权重微分 $dw_i$ 依赖参数。其二，权重对残差模长的导数（$|R_i|<cs$ 时）
> $$\frac{dw_i}{d|R_i|}=-\frac{4|R_i|}{(cs)^2}\Big(1-\Big(\frac{|R_i|}{cs}\Big)^2\Big),\qquad |R_i|\ge cs\ \text{时为}\ 0,$$
> 在 $|R_i|=cs$ 处左右导数同为 0，权重函数一阶光滑——这是 Tukey 双权能进雅可比、硬截断权重不能的原因。$|R_i|$ 本身在 $R_i=0$ 不可微，但 $w_i$ 实际是 $|R_i|^2$ 的函数 $(1-|R_i|^2/(cs)^2)^2$，对 $\mathrm{Re}R_i,\mathrm{Im}R_i$ 处处光滑，所以雅可比存在。小数值例：$cs=2$、$|R_i|=1$ 时 $w_i=(1-1/4)^2=0.5625$，$dw_i/d|R_i|=-0.75$，即残差模长增大 0.01，权重约减小 0.0075。尺度 $s$ 的偏导同理要对隐式方程 (7) 两边求微分再解出 $ds$，分母会出现 $1-\partial G_s/\partial s$ 型因子，这正是 F6 中特征值接近 1 时校正发散的来源之一。

### F8. 锚点：1.2.3 第 5 步 RRMS 参数向量（式 35）

> 20 维雅可比按 $(\mathbf t,\boldsymbol\varsigma,s)$ 分块，块尺寸依次为 $16,3,1$，即左上 $16\times16$、右下 $1\times1$ 等 9 个块。$\mathbf C$ 的 4 个对角元受 $|\mathbf C|=1$ 约束只有 3 个自由度：去掉一个后，被去掉的元由 $\sigma_{\text{去}}^2=1/\prod_{\text{其余}}\sigma_k^2$ 恢复，所以参数化不丢信息；去掉最小者是数值选择（让恢复式对舍入不那么敏感），精读稿未说明原文理由，属实现细节。校正得到 $\hat{\mathbf U}^{R,\#},\hat{\mathbf V}^{R,\#}$ 后还要做一次矩阵求逆 $\hat{\mathbf Z}^{R,\#}=\hat{\mathbf U}^{R,\#}(\hat{\mathbf V}^{R,\#})^{-1}$，其微分
> $$d\hat{\mathbf Z}=\big(d\hat{\mathbf U}-\hat{\mathbf Z}\,d\hat{\mathbf V}\big)\hat{\mathbf V}^{-1}$$
> 表明 $\hat{\mathbf V}$ 接近奇异（参考场极化单一，见 F1）时，$\hat{\mathbf U},\hat{\mathbf V}$ 的小波动会被 $\|\hat{\mathbf V}^{-1}\|$ 放大成阻抗的大波动——FRB 校正的是参数向量的分布，这一步非线性变换的放大不在校正范围内，SE 大时同样是线性化失效的一部分。

### F9. 锚点：1.2.3 第 6 步标准误合成（式 36–39）

> 先指出一处对不上的地方：若 $\bar Z_i^{R,\#}$ 是 $m$ 次重抽样的均值，实部、虚部各消耗 1 个自由度，$\sum_j|Z_{i,j}^{R,\#}-\bar Z_i^{R,\#}|^2$ 的期望是 $2(m-1)\sigma^2$（$\sigma$ 为单分量标准误），无偏估计分母应是 $2(m-1)$ 而非式 (36) 的 $2(m-2)$。$m=10000$ 时两者相对差仅 $10^{-4}$，数值上无关紧要，但推导上 $m-2$ 的来历精读稿没有交代，引用时须核原文式 (36) 是否另有定义（如 $\bar Z$ 取原估计而非重抽样均值）。记号上 $\delta|Z_i|$ 不是 $|Z_i|$ 的标准误，而是实/虚部合并的单分量标准误 $\sigma$；在实虚等方差、误差近似圆对称时，模长方向（径向）的波动恰为 $\sigma$，于是视电阻率与相位的一阶传播为
> $$\frac{\delta\rho_a}{\rho_a}\approx2\frac{\sigma}{|Z_i|},\qquad \delta\phi\approx\frac{\sigma}{|Z_i|}\ \text{弧度},$$
> 例如 $\sigma/|Z_i|=15\%$（正文的失效阈值量级）对应视电阻率相对误差约 $30\%$、相位误差约 $0.15$ 弧度 $\approx8.6^\circ$，这就是「SE 超过模长 15% 只能当量级参考」的具体含义。另 $m=10000$ 次重抽样本身给 SE 带来的蒙特卡洛相对误差约 $1/\sqrt{2m}\approx0.7\%$，比较 FRB 与普通法 SE 之比时小于此量级的偏离没有意义。参数化公式（式 38、39）中的 $\psi$ 即 $\rho'$（影响函数），$\psi'(u)=(1-u^2/c^2)(1-5u^2/c^2)$（$u=|R_i|/s$，$|u|\le c$）：$|u|>c/\sqrt5$ 后 $\psi'$ 变负，残差越大的段反而减小分母 $\sum\psi'$、抬高参数化 SE，这与正文「参数化方法 SE 高估」的现象方向一致（原理补充，$\psi$ 的具体缩放以原文为准）。

## 附：可运行代码

frb_examples.py：标量稳健回归三法对比，运行 python3 frb_examples.py。完整脚本也可下载：[frb_examples.py](../examples/frb_examples.py)。

```python
"""FRB 玩具验证：标量稳健回归 y = theta*x + 噪声（含 10% 异常段）。

比较普通自助法 / 固定权重自助法 / 快速稳健自助法 (FRB, Usui et al. 2025 式25)
给出的标准误，并生成 assets/frb-se-comparison.svg。
运行：python3 examples/frb_examples.py（在仓库根目录）
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20261221)
n, theta_true = 200, 2.0
x = rng.normal(0, 1, n)
y = theta_true * x + rng.normal(0, 0.3, n)
out = rng.random(n) < 0.10
y[out] += rng.normal(0, 3.0, out.sum())

C_TUKEY = 4.685

def tukey_w(r, s):
    """Tukey 双权权重 w=(1-(|r|/(c s))^2)^2（|r|<=c s），否则 0。对应原文式(5)(6)。"""
    u = np.abs(r) / (C_TUKEY * s)
    return np.where(u < 1, (1 - u**2) ** 2, 0.0)

def one_step(theta, s, xx, yy):
    """不动点映射 g 的一步：当前参数算权重 -> 加权最小二乘 -> 更新尺度。"""
    r = yy - theta * xx
    w = tukey_w(r, s)
    theta_new = np.sum(w * xx * yy) / np.sum(w * xx * xx)
    r_new = yy - theta_new * xx
    s_new = 1.4826 * np.median(np.abs(r_new - np.median(r_new))) + 1e-9
    return theta_new, s_new

def robust_fit(xx, yy, theta0=0.0, s0=1.0, iters=100):
    """迭代到不动点 theta=g(theta)。"""
    theta, s = theta0, s0
    for k in range(iters):
        theta_new, s_new = one_step(theta, s, xx, yy)
        if abs(theta_new - theta) < 1e-10:
            return theta_new, s_new, k + 1
        theta, s = theta_new, s_new
    return theta, s, iters

theta_hat, s_hat, k0 = robust_fit(x, y)
print(f"theta_hat={theta_hat:.4f} (true {theta_true}), s={s_hat:.4f}, iters={k0}")

# 雅可比 dg/dtheta：论文解析求导（附录A），玩具里用中心差分
eps = 1e-6
gp = (one_step(theta_hat + eps, s_hat, x, y)[0]
      - one_step(theta_hat - eps, s_hat, x, y)[0]) / (2 * eps)
print(f"g'(theta_hat)={gp:.4f}, correction 1/(1-g')={1/(1-gp):.4f}")

B = 2000  # 论文用 10000 次重抽样
ordinary, fixed, frb, total_iters = [], [], [], 0
for _ in range(B):
    idx = rng.integers(0, n, n)
    xb, yb = x[idx], y[idx]
    th_o, _, k = robust_fit(xb, yb, theta_hat, s_hat)   # 普通法：完整重跑
    total_iters += k
    ordinary.append(th_o)
    th_1, _ = one_step(theta_hat, s_hat, xb, yb)        # 固定权重：只走一步
    fixed.append(th_1)
    frb.append(theta_hat + (th_1 - theta_hat) / (1 - gp))  # FRB 式(25) 标量版

ses = [np.std(a, ddof=1) for a in (ordinary, fixed, frb)]
for name, se in zip(["ordinary", "fixed-weight", "FRB"], ses):
    print(f"{name}: SE={se:.4f}")
print(f"ordinary total iters={total_iters}, FRB/fixed one-steps={B}")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
axes[0].bar(["ordinary", "fixed-weight", "FRB"], ses,
            color=["#4477aa", "#cc6677", "#228833"])
axes[0].set_ylabel("standard error")
axes[0].set_title("SE: fixed-weight underestimates, FRB recovers")
for i, se in enumerate(ses):
    axes[0].text(i, se + 0.0006, f"{se:.4f}", ha="center", fontsize=9)
axes[1].hist(fixed, bins=40, alpha=0.55, label="fixed-weight", color="#cc6677")
axes[1].hist(frb, bins=40, alpha=0.55, label="FRB", color="#228833")
axes[1].axvline(theta_hat, color="k", lw=1, label="theta_hat")
axes[1].set_xlabel("bootstrap theta*")
axes[1].set_title("bootstrap distribution width")
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("assets/frb-se-comparison.svg")
print("saved assets/frb-se-comparison.svg")
```

![三种自助法标准误对比与自助分布宽度（代码生成）](../assets/frb-se-comparison.svg)
