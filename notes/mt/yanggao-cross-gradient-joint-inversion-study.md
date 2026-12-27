# 阳高重-磁-MT 三维交叉梯度联合反演与重加权策略——中文精读与公式推导

**原文**：Liu, J., Liao, W., Peng, R., Zhou, W., Wei, M., Zhang, C. & Hu, X. (2026). 3D cross-gradient joint inversion of gravity, magnetic and MT data using a reweighting strategy: application in the Yanggao geothermal field, China. *Geophysical Journal International*, 247, ggag347. DOI: 10.1093/gji/ggag347。

**本文形式声明**：这不是逐句全文翻译，而是依据论文全文（21 页，含补充材料图注说明）所作的逐节中文译述——用自己的话复述每节做了什么、为什么——加上全部关键编号公式（原文式 1–16）的原理推导、合成与实测的定量结果核对，以及批判分析。公式编号与原文一一对应；原文没有报告的量会明确写“未报告”，不替作者补数。你已学过铜陵交叉梯度/GFCM 一篇，交叉梯度基础这里简要回顾后完整自洽地重推一遍，重点放在本文新增的两件事上：**位场（重、磁）的重加权**与**三物性交替耦合求解**。

**一句话概括**：重、磁横向分辨率好但垂向分辨率差（异常总被压向地表），MT 垂向分辨率好但横向边界模糊；本文先用“深度加权 + $L_0$/$L_2$ 混合正则”的重加权把位场模型的垂向分辨率救回来，再用交叉梯度约束让密度、磁化率、电阻率三个模型的**结构边界方向对齐**（不要求物性值对应），在阳高地热田圈出断裂控制的热液通道与储层。

## 符号约定（先立规矩，后面不乱）

- $\boldsymbol{m}\in\mathbb{R}^{M}$：模型向量，$M$ 为网格单元总数；下标 $j$ 是单元的全局编号（自由指标），求和指标是哑指标。
- $\boldsymbol{d}\in\mathbb{R}^{N}$：观测数据向量，$N$ 为数据个数；$\boldsymbol{F}(\boldsymbol{m})$ 是正演算子（非线性时是函数，线性时退化为矩阵 $\boldsymbol{A}\boldsymbol{m}$，$\boldsymbol{A}\in\mathbb{R}^{N\times M}$）。
- $\boldsymbol{W}_d$、$\boldsymbol{W}_m$：数据权重矩阵与模型权重矩阵。注意它们在目标函数里都以 $\|\boldsymbol{W}\boldsymbol{x}\|_2^2=\boldsymbol{x}^{\mathrm{T}}\boldsymbol{W}^{\mathrm{T}}\boldsymbol{W}\boldsymbol{x}$ 的形式出现，转置来自范数展开：$\|\boldsymbol{y}\|_2^2=\boldsymbol{y}^{\mathrm{T}}\boldsymbol{y}$，代入 $\boldsymbol{y}=\boldsymbol{W}\boldsymbol{x}$ 即得。这个转置后面反复出现，来源只有这一个。
- $\phi_d$、$\phi_m$、$\phi_{cg}$：数据拟合项、模型正则项、交叉梯度项；$\lambda$、$\eta$ 是各自的权重（正则参数与交叉梯度系数）。
- 三个物性模型分别记密度（差）$\boldsymbol{m}_\rho$、磁化率（差）$\boldsymbol{m}_\kappa$、电阻率（或其对数）$\boldsymbol{m}_r$；需要泛指两个模型时写 $\boldsymbol{m}_1,\boldsymbol{m}_2$。

## 1 摘要译述

作者的逻辑链是三步。第一，指出联合反演的价值在于用互补信息压制单方法反演的非唯一性，提高模型一致性。第二，方法上先为重、磁数据设计一套重加权优化策略，目的是提高位场联合模型的垂向分辨率；再把优化后的重、磁反演与 MT 用交叉梯度约束耦合起来做综合联合反演。第三，合成实验验证重加权与联合方案确实改善结构分辨率与模型可靠性；最后应用于大同盆地北部的阳高地热田，结论是联合反演比单独反演更准确地圈定了地热系统的热液通道与潜在储层。

读摘要时要留个心眼：摘要的措辞（“更准确地圈定”）比正文结论节的措辞强得多——正文里作者自己把话收得很谨慎（见第 7 节）。精读时以正文数字为准。

## 2 引言译述：为什么是这三种方法、为什么用结构耦合

地热系统由热源、储层、盖层组成，地球物理要回答的是蚀变带、热液通道、储层在哪。单方法解释的问题是：每种方法分辨率特性和对地下结构的响应方式不同，独立解释会给出互相矛盾的概念模型。联合反演的核心难题是**如何建立不同物性之间的可靠联系**，文献里分两大流派：

1. **结构耦合**：只要求不同模型的“结构”（边界位置/方向）相似，不假设物性数值关系。代表有 Gramian 约束、联合全变差、交叉梯度、平方余弦、Pearson 相关约束。优点是不引入可能错误的假设；缺点是耦合较弱（作者引 Moorkamp 等的评价：改善“适中”，且约束在模型局部可能被违反）。
2. **岩石物理耦合**：用经验岩石物理关系或模糊聚类把物性值直接绑在一起。耦合强、改善显著，但关系一旦不成立就会制造假构造；经验关系在特定地质条件下好用，滥用则出错。

本文选结构耦合，理由是阳高这类复杂地热系统里密度-磁化率-电阻率的经验关系不可靠。三方法的互补性作者说得很具体：重、磁是位场方法，横向分辨率高，擅长断层、侵入体这类与热液通道和深部热源相关的大尺度构造；MT 垂向分辨率优于位场，能成像到数十公里深，对盖层、蚀变带、储层、部分熔融的导电特征敏感。还有一个前提交代：磁化率理论上会影响电磁感应，但已有研究表明在一般勘探情境下对 MT 响应的影响可忽略——所以三个模型可以只通过交叉梯度耦合，MT 正演里不必带磁化率。文章结构：先讲重加权与交叉梯度，再用合成模型验证，最后上阳高同址重、磁、MT 实测数据。

## 3 方法推导

### 3.1 正则化反演的骨架（式 1–3）

一切从 Tikhonov 正则化泛函开始（原文式 1）：

$$\phi(\boldsymbol{m})=\phi_d(\boldsymbol{m})+\lambda\phi_m(\boldsymbol{m}).\tag{1}$$

为什么必须有第二项？因为反问题不适定：数据个数有限且带噪声，模型维度 $M$ 通常远大于有效信息量，无数模型能同样拟合数据（非唯一性），且数据里的小噪声会被放大成模型里的大振荡（不稳定性）。$\phi_d$ 管“像数据”，$\phi_m$ 管“像一个地质上说得通的模型”，$\lambda$ 是两者之间的兑换率：$\lambda$ 太大，模型过平滑、拟合差；$\lambda$ 太小，模型过拟合噪声。

数据拟合项取加权最小二乘（式 2）：

$$\phi_d(\boldsymbol{m})=\big\|\boldsymbol{W}_d\big(\boldsymbol{F}(\boldsymbol{m})-\boldsymbol{d}\big)\big\|_2^2=\big[\boldsymbol{F}(\boldsymbol{m})-\boldsymbol{d}\big]^{\mathrm{T}}\boldsymbol{W}_d^{\mathrm{T}}\boldsymbol{W}_d\big[\boldsymbol{F}(\boldsymbol{m})-\boldsymbol{d}\big].\tag{2}$$

分量形式先看清：记残差 $r_i=F_i(\boldsymbol{m})-d_i$（$i$ 是第 $i$ 个数据，自由指标），若 $\boldsymbol{W}_d=\mathrm{diag}(1/\sigma_i)$（$\sigma_i$ 为第 $i$ 个数据的误差标准差，假设误差互不相关、高斯），则 $\phi_d=\sum_i r_i^2/\sigma_i^2$——每个残差先除以自己的误差再平方求和。这就是“拟合到噪声水平为止”的数学表达：残差等于误差量级时每项约等于 1，$\phi_d\approx N$。合成实验里作者加 5% 高斯噪声模拟误差，实测数据的误差由观测估计。

模型正则项取加权范数（式 3）：

$$\phi_m(\boldsymbol{m})=\big\|\boldsymbol{W}_m(\boldsymbol{m}-\boldsymbol{m}_0)\big\|_2^2=(\boldsymbol{m}-\boldsymbol{m}_0)^{\mathrm{T}}\boldsymbol{W}_m^{\mathrm{T}}\boldsymbol{W}_m(\boldsymbol{m}-\boldsymbol{m}_0),\tag{3}$$

$\boldsymbol{m}_0$ 是先验/初始模型，$\boldsymbol{W}_m$ 按物性性质选取。**本文的全部方法创新，本质上都是在设计 $\boldsymbol{W}_m$（重加权）和往式（1）里加第三项 $\eta\phi_{cg}$（交叉梯度）。** 先记住这个框架，后面所有公式都是往这个骨架上装零件。

三种数据的正演 $\boldsymbol{F}$ 性质不同，这决定了求解方式也不同：

- **重力**：线性。密度差 $\Delta\rho_j$ 的单元（棱柱）对地表测点 $i$ 的垂向引力异常是解析积分，$\boldsymbol{d}_g=\boldsymbol{A}_g\boldsymbol{m}_\rho$，核元素 $A_{g,ij}$ 只依赖几何（单元位置、体积、测点位置），与模型值无关。
- **磁法**：在感应磁化假设下（磁化方向已知、剩磁忽略或已处理）同样线性，$\boldsymbol{d}_\kappa=\boldsymbol{A}_\kappa\boldsymbol{m}_\kappa$，核依赖地磁场倾角/偏角与单元几何。
- **MT**：非线性。阻抗张量是电阻率分布的非线性泛函，$\boldsymbol{F}_{MT}(\boldsymbol{m}_r)$ 没有矩阵形式，只能迭代线性化；作者用开源 ModEM 软件 + 非线性共轭梯度（NLCG）求解。

### 3.2 位场核为什么把异常压向地表（垂向分辨率差的根源）

这是理解重加权的钥匙，原文只用一句话带过（“灵敏度随距离衰减”），这里把账算清。

一个质量为 $\Delta M$ 的点源在正上方地表产生的垂向重力异常为 $g_z=G\Delta M/z^2$（$z$ 为埋深，$G$ 为万有引力常数）。也就是说，核元素随深度按 $1/z^2$ 衰减：埋深翻倍，同一异常体在地表引起的信号变成四分之一；要产生同样大的地表信号，深部单元需要的密度差是浅部的 4 倍。三维棱柱核的衰减比点源慢一些（单元有体积、横向有展布），磁偶极子核衰减更快（约 $1/r^3$ 量级），但定性结论一致：**$\boldsymbol{A}$ 的列范数（第 $j$ 列代表第 $j$ 个单元对全部数据的总影响）随深度急剧减小**。

这如何导致反演把异常放浅？看最简化的岭回归闭式解。设单数据 $d=\boldsymbol{a}^{\mathrm{T}}\boldsymbol{m}$（$\boldsymbol{a}$ 是核向量，分量 $a_j$ 随深度衰减），目标 $\min\|\boldsymbol{a}^{\mathrm{T}}\boldsymbol{m}-d\|^2+\lambda\|\boldsymbol{m}\|^2$。对 $\boldsymbol{m}$ 求导令其为零（分量形式：$2a_j(\boldsymbol{a}^{\mathrm{T}}\boldsymbol{m}-d)+2\lambda m_j=0$，$j$ 自由），得 $m_j\propto a_j$：**无加权时恢复模型正比于核本身**——核在浅部最大，模型就堆在浅部。这就是位场反演臭名昭著的“趋肤效应/拖尾效应”（skin effect / tailing）：异常被压到地表附近并向下拖一条尾巴，垂向位置系统性偏浅、边界垂向拉长。

第 4 节的数值例子会把这笔账用具体数字算一遍：核在 0.25 km 处是 2 km 处的 64 倍，无加权反演的异常质心深度只有 0.53 km（真值 2 km）。

### 3.3 深度加权：用惩罚的倾斜抵消核的衰减（式 4–6）

既然问题出在“深部单元干活少、却和浅部单元受同样的正则惩罚”，解法就是**让深部单元的惩罚变轻**：在 $\boldsymbol{W}_m$ 里放一个随深度减小的对角权重 $w_{z,j}$，于是 $\phi_m$ 中第 $j$ 个单元的惩罚是 $w_{z,j}^2 m_j^2$，深部 $w$ 小、放异常便宜，反演就愿意把异常放回深部。文献里有三代做法，原文依次回顾：

**灵敏度加权（式 4，Portniaguine & Zhdanov 1999）**：直接用核本身构造权重，

$$\boldsymbol{W}_d=\mathrm{diag}\big[(\boldsymbol{A}\boldsymbol{A}^{\mathrm{T}})^{1/2}\big],\qquad \boldsymbol{W}_m=\mathrm{diag}\big[(\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A})^{1/2}\big].\tag{4}$$

读法：$\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 的第 $j$ 个对角元是 $\sum_i A_{ij}^2$（第 $j$ 列的范数平方，即单元 $j$ 对全部数据的总灵敏度），开方后放进对角阵——灵敏度高的浅部单元权重（惩罚）大，灵敏度低的深部单元惩罚小，自动补偿。作者指出对位场而言 $\boldsymbol{W}_m$ 比 $\boldsymbol{W}_d$ 影响更大，尤其在抑制趋肤效应上。

**经典深度加权（式 5，Li & Oldenburg 1996, 1998）**：不用算核，用深度幂律近似，

$$w_{z,j}=\frac{1}{(z_j+z_0)^{\beta/2}},\tag{5}$$

$z_j$ 是第 $j$ 个单元中心深度，$z_0$ 是防止地表处权重发散的偏移量，$\beta$ 控制衰减快慢（重力通常 $\beta\approx2$，与 $1/z^2$ 核对应；磁法衰减更快、$\beta$ 更大）。注意指数是 $\beta/2$ 而不是 $\beta$：因为惩罚项是 $w_{z,j}^2m_j^2$，平方后正好得到 $(z_j+z_0)^{-\beta}$，与核的衰减率匹配。这一点初学者最容易看漏——**权重矩阵里的指数要除以 2，因为它进目标函数时被平方**。

**改进深度加权（式 6，Gao et al. 2021，本文采用）**：再乘一个与“距模型底界距离”有关的因子，

$$w_{z,j}=\frac{1}{(z_j+z_0)^{\beta/2}}\cdot\frac{1}{(H-z_j-z_0)^{\beta/2}},\tag{6}$$

$H$ 是反演域垂向总厚度。这个因子的作用是**在模型底部把惩罚重新抬起来**：经典深度加权只顾着给深部减负，减过头会让异常一路沉到模型底界堆积（另一种假象）；式（6）的惩罚随深度呈 U 形——浅部重、中间轻、近底界又重——把异常“托”在合理的深度区间内。原文合成实验（模型 a）正是对比了无加权、Zhdanov 灵敏度加权、经典深度加权与改进深度加权，结论是改进版抑制拖尾最好、拟合误差收敛最快（见第 5 节）。需要指出：原文正文未报告 $\beta$ 与 $z_0$ 的具体取值，这是复现时的一个缺口。

### 3.4 混合阶正则：$L_2$ 管平滑、$L_0$ 管聚焦（式 7–10）

深度加权解决“异常放多深”，正则范数的选择解决“异常长什么样”。作者严格区分两个概念：**正则的阶**（惩罚模型本身还是惩罚模型梯度）与**范数的类型**（$L_0/L_1/L_2$）。他们组合了两种：

**一阶 $L_2$ 平坦度约束（式 7）**：惩罚空间梯度，

$$\phi_{m,L_2}(\boldsymbol{m})=\big\|\boldsymbol{W}_{m,L_2}\boldsymbol{m}\big\|_2^2=\|\nabla\boldsymbol{m}\|_2^2,\tag{7}$$

$\nabla$ 是离散一阶差分算子（相邻单元作差）。分量形式是 $\sum_{\text{相邻对}}(m_{j'}-m_j)^2$：相邻单元差得越多罚得越重（平方），结果是光滑模型。缺点也来自平方：一个陡边界（大差分）的惩罚是两个缓坡的两倍以上，所以 $L_2$ 天然把边界抹宽、把异常摊开拖尾。

**零阶 $L_0$ 稀疏约束（式 8）**：惩罚非零单元的**个数**（基数），而不是数值大小。$L_0$ 本身不可导、组合爆炸，用迭代重加权最小二乘（IRLS）近似：

$$\phi_{m,L_0}(\boldsymbol{m})=\big\|\boldsymbol{W}_{m,L_0}\boldsymbol{m}\big\|_2^2\approx\sum_{j=1}^{M}\frac{m_j^2}{m_j^2+e},\qquad e=10^{-4}.\tag{8}$$

看这个分式函数 $f(m_j)=m_j^2/(m_j^2+e)$ 的形状：$m_j=0$ 时为 0；$|m_j|\gg\sqrt{e}=0.01$ 时迅速饱和到 1；中间陡峭爬升。所以求和近似等于“数一数有多少个单元的 $|m_j|$ 超过 0.01”，正是 $L_0$ 的计数功能。作者特别澄清了一个常见误解：$L_0$ 本身并不偏爱大数值，它只数个数；所谓“聚焦”来自它与数据项的动态权衡——数据要求总异常量（积分）大致固定，而惩罚只数单元个数，优化器便把所需的物性量**浓缩到尽量少的单元里**，那些单元自然变成高对比度，边界随之变陡。

IRLS 的机制值得推一遍，因为它是后面式（11）的来源。目标里有非二次项 $\sum_j f(m_j)$ 时，在当前迭代点 $\boldsymbol{m}^{(k)}$ 处把它近似成二次型 $\sum_j w_j^2 m_j^2$，权重取 $w_j^2=f'(m_j^{(k)})/(2m_j^{(k)})$（这样二次型在当前点的梯度与原函数一致）。对式（8）的 $f$ 求导：$f'(m)=2me/(m^2+e)^2$，于是 $w_j^2=e/(m_j^2+e)^2$。读这个权重：当前 $|m_j|$ 大的单元，$w_j$ 小、下一步惩罚轻、允许继续长大；当前 $|m_j|\approx0$ 的单元，$w_j$ 大、被压住不许冒头。这是一个**正反馈的聚焦过程**：已经成形的异常被保护，背景噪声单元被抑制。每迭代一次按新模型更新权重，就是 IRLS。风险也在这里：早期迭代若把异常放错位置，后续权重会把错误“锁死”——所以作者在合成实验里先用 3 次纯深度加权迭代定出初步几何、再从第 4 次起加入范数正则（见第 5 节），正是为了避免过早聚焦到错误位置。

**$L_1$（式 9）**是中间路线：$\phi_{m,L_1}\approx\sum_j(m_j^2+e^2)^{1/2}$，近似 $\sum_j|m_j|$，也促稀疏但不计数，聚焦程度弱于 $L_0$。

**本文的混合阶正则（式 10）**：把 $L_0$ 与 $L_2$ 线性组合，

$$\phi_{m,L_{02}}(\boldsymbol{m})=\lambda_1\phi_{m,L_0}(\boldsymbol{m})+\lambda_2\phi_{m,L_2}(\boldsymbol{m}),\tag{10}$$

思想借自统计学弹性网（elastic net，$L_1+L_2$ 凸组合平衡稀疏与平滑），但作者把 $L_1$ 换成聚焦更强的 $L_0$：$L_0$ 负责陡边界与聚焦，$L_2$ 负责大尺度平滑、防止 $L_0$ 把模型打碎成孤立尖峰。合成实验（模型 b）里纯 $L_0$ 把右侧阶梯体错误地拆成两块、磁化率还高估，正是需要 $L_2$ 兜底的证据。

### 3.5 重加权的总装：结构策略与深度补偿解耦（式 11–12）

式（10）两个泛函量纲与形式都不同（一个是计数、一个是梯度平方和），要塞进式（3）的矩阵框架，必须用 IRLS 把它们统一成一个 $M\times M$ 矩阵算子。引入归一化混合参数 $\alpha=\lambda_2/(\lambda_1+\lambda_2)$（$\alpha=0$ 纯 $L_0$，$\alpha=1$ 纯 $L_2$），复合算子写成（式 11，形式按原文）：

$$\boldsymbol{W}_{m,L_{02}}=\Big[(1-\alpha)\,\mathrm{diag}\Big(\frac{2e^2}{(m_j^2+e^2)^2}\Big)+\alpha\,\boldsymbol{L}^{\mathrm{T}}\boldsymbol{L}\Big]^{1/2},\tag{11}$$

其中对角项正是上面推的 IRLS 权重（常数因子与 $e$ 的幂次随近似函数的具体写法略有出入，结构不变：$|m_j|$ 大则权重小），$\boldsymbol{L}$ 是离散粗糙度（差分）矩阵，$\boldsymbol{L}^{\mathrm{T}}\boldsymbol{L}$ 是梯度惩罚的矩阵形式——验证一下：$\|\boldsymbol{L}\boldsymbol{m}\|_2^2=\boldsymbol{m}^{\mathrm{T}}\boldsymbol{L}^{\mathrm{T}}\boldsymbol{L}\boldsymbol{m}$，与式（7）一致。外层开方是因为 $\boldsymbol{W}$ 进目标函数要平方：$\|\boldsymbol{W}_{m,L_{02}}\boldsymbol{m}\|_2^2=\boldsymbol{m}^{\mathrm{T}}[\,\cdot\,]\boldsymbol{m}$，括号里正是 $(1-\alpha)\times L_0$ 近似二次型 $+\alpha\times L_2$ 二次型。**每迭代一次，$m_j$ 变了，对角权重就更新一次——这就是“重加权”三个字的字面含义：权重不是预先定死的，而是随模型迭代反复重算。**

最后把结构策略与深度补偿乘起来（式 12）：

$$\boldsymbol{W}_m=\boldsymbol{W}_{m,L_{02}}\boldsymbol{W}_z,\qquad \boldsymbol{W}_z=\mathrm{diag}(w_{z,1},\dots,w_{z,M}).\tag{12}$$

作者强调这种**解耦**：$\boldsymbol{W}_z$ 只管深度补偿（物理问题），$\boldsymbol{W}_{m,L_{02}}$ 只管边界形态（结构问题），调 $\alpha$ 时深度补偿不受影响。矩阵乘法顺序也有讲究：$\boldsymbol{W}_z$ 在右，先把模型按深度缩放，再施加结构惩罚；两个矩阵一般不对易，顺序不能换。

### 3.6 交叉梯度：只对齐边界方向，不绑物性数值（式 13–14）

联合反演目标函数在式（1）上加第三项（式 13）：

$$\phi(\boldsymbol{m})=\phi_d(\boldsymbol{m})+\lambda\phi_m(\boldsymbol{m})+\eta\phi_{cg}(\boldsymbol{m}),\tag{13}$$

$\eta$ 是交叉梯度系数。交叉梯度项定义为（式 14）：

$$\phi_{cg}=\boldsymbol{t}^{\mathrm{T}}\boldsymbol{t}=t_x^{\mathrm{T}}t_x+t_y^{\mathrm{T}}t_y+t_z^{\mathrm{T}}t_z,\qquad \boldsymbol{t}=(t_x,t_y,t_z)=\nabla m_1(\boldsymbol{r})\times\nabla m_2(\boldsymbol{r}).\tag{14}$$

逐层拆开。连续形式：在空间每一点 $\boldsymbol{r}$，两个物性场各有一个梯度向量 $\nabla m_1,\nabla m_2$（指向各自物性增长最快的方向，垂直于各自的等值面/边界）。叉积 $\boldsymbol{t}=\nabla m_1\times\nabla m_2$ 的模长满足恒等式

$$|\boldsymbol{t}|^2=|\nabla m_1|^2|\nabla m_2|^2\sin^2\theta,$$

$\theta$ 是两梯度夹角（由 $|\boldsymbol{a}\times\boldsymbol{b}|=|\boldsymbol{a}||\boldsymbol{b}|\sin\theta$ 平方即得）。于是 $\phi_{cg}$ 在每一点的惩罚正比于 $\sin^2\theta$，三种情形惩罚为零：(i) 两边界平行（$\theta=0$ 或 $\pi$，注意反平行也为零——一个物性向东增、另一个向东减，边界依然对齐，这正是密度与电阻率常反相关时需要的宽容）；(ii) 任一模型在该点梯度为零（没有边界，就不强迫对方也没有边界）；(iii) 两者都平坦。惩罚最大在 $\theta=90^\circ$（边界互相垂直）。

这正是结构耦合与岩石物理耦合的分野：交叉梯度**完全不关心** $m_1,m_2$ 数值之间是什么函数关系，只惩罚边界方向不一致。第 4 节数值例子会验证 $\sin^2\theta$ 律，并展示一个关键的“不管”：两条边界平行但位置错开 0.5 个单位，惩罚严格为零——**交叉梯度管方向、不管位置重合**。位置对齐是靠数据项与平滑项间接实现的，这一点在批判分析里还会回来。

离散形式：$\nabla$ 换成差分算子，$\boldsymbol{t}$ 在每个单元上是三分量向量，$\phi_{cg}$ 是全网格 $\sum_{\text{单元}}|\boldsymbol{t}|^2$。三物性两两配对，共有三组交叉梯度（密度-磁化率、磁化率-电阻率、密度-电阻率），原文图 13、17 正是按这三对展示。

**交叉梯度对模型的梯度**（求解时必需，原文以线性化矩阵 $\boldsymbol{B}$ 的形式使用，这里把求导推完）。固定 $\boldsymbol{m}_2$，看 $\phi_{cg}$ 对 $\boldsymbol{m}_1$ 的依赖。分量形式：记 $\boldsymbol{g}_1=\nabla m_1$、$\boldsymbol{g}_2=\nabla m_2$（某单元处），$\boldsymbol{t}=\boldsymbol{g}_1\times\boldsymbol{g}_2$。用恒等式 $\boldsymbol{g}_1\times\boldsymbol{g}_2=-[\boldsymbol{g}_2]_\times\boldsymbol{g}_1$（$[\cdot]_\times$ 是反对称叉积矩阵），得 $|\boldsymbol{t}|^2=\boldsymbol{g}_1^{\mathrm{T}}[\boldsymbol{g}_2]_\times^{\mathrm{T}}[\boldsymbol{g}_2]_\times\boldsymbol{g}_1$，对 $\boldsymbol{g}_1$ 求导：

$$\frac{\partial|\boldsymbol{t}|^2}{\partial\boldsymbol{g}_1}=2[\boldsymbol{g}_2]_\times^{\mathrm{T}}[\boldsymbol{g}_2]_\times\boldsymbol{g}_1=-2\,\boldsymbol{g}_2\times(\boldsymbol{g}_1\times\boldsymbol{g}_2)=2\big(|\boldsymbol{g}_2|^2\boldsymbol{g}_1-(\boldsymbol{g}_1\cdot\boldsymbol{g}_2)\boldsymbol{g}_2\big).$$

最后一式几何意义一目了然：梯度方向是 $\boldsymbol{g}_1$ 中**垂直于 $\boldsymbol{g}_2$ 的分量**（乘 $2|\boldsymbol{g}_2|^2$）——优化器沿负梯度走，就是把 $\boldsymbol{g}_1$ 往 $\boldsymbol{g}_2$ 方向上投影、消掉垂直分量，即把边界转到与对方平行。再经差分算子的转置（散度）传回模型空间：$\partial\phi_{cg}/\partial\boldsymbol{m}_1=\boldsymbol{D}^{\mathrm{T}}(\partial\phi_{cg}/\partial\boldsymbol{g}_1)$，$\boldsymbol{D}$ 是离散梯度算子，$\boldsymbol{D}^{\mathrm{T}}$ 相当于负散度（分部求和的离散版）。对 $\boldsymbol{m}_2$ 对称地有 $\partial|\boldsymbol{t}|^2/\partial\boldsymbol{g}_2=2(|\boldsymbol{g}_1|^2\boldsymbol{g}_2-(\boldsymbol{g}_1\cdot\boldsymbol{g}_2)\boldsymbol{g}_1)$。

矩阵形式：把 $\boldsymbol{t}$ 对当前迭代点线性化，$\boldsymbol{t}\approx\boldsymbol{t}^{(k)}+\boldsymbol{B}\,\delta\boldsymbol{m}$，$\boldsymbol{B}$ 是 $\boldsymbol{t}$ 对模型参数的雅可比（原文式 15 说明中明确 $\boldsymbol{B}$ 为线性化交叉梯度矩阵）。于是 $\phi_{cg}\approx\|\boldsymbol{t}^{(k)}+\boldsymbol{B}\delta\boldsymbol{m}\|^2$ 成为二次型，可以并入正规方程。注意 $\phi_{cg}$ 本身对 $(\boldsymbol{m}_1,\boldsymbol{m}_2)$ 是四次的（两个梯度各一次、平方再翻倍），非凸——这是后面采用交替求解而非整体求解的重要原因。

### 3.7 求解策略：交替更新而非整体 Gauss-Newton（式 15–16 与算法 1）

三物性整体拼成一个大向量做 Gauss-Newton，理论上可行，但 MT 正演非线性、交叉梯度四次非凸、三个模型尺度悬殊，整体求解又贵又不稳。作者的实际方案是**交替更新**（alternating update，改自 Liao et al. 2022b 的框架，嵌进开源 ModEM 架构）：

- **MT 步**：固定当前重、磁模型，交叉梯度项对 MT 模型成为“已知外场”式的惩罚（$\boldsymbol{g}_2$ 已知，$\phi_{cg}$ 对 $\boldsymbol{m}_r$ 是二次的），用 ModEM 的 NLCG 迭代求解。
- **重磁（GM）步**：固定 MT 模型，重、磁正演线性、交叉梯度对 $\boldsymbol{m}_\rho,\boldsymbol{m}_\kappa$ 二次，整个子问题是加权最小二乘，用共轭梯度（CG）在加权模型空间里解（原文算法 1）：先在加权域更新 $\boldsymbol{m}_w$，再用 $\boldsymbol{m}=\boldsymbol{W}_m^{-1}\boldsymbol{m}_w$ 变回物理模型。为什么在加权域解？因为 $\boldsymbol{W}_m$ 吸收了深度补偿与结构权重后，加权域里的正则项退化为 $\lambda\|\boldsymbol{m}_w\|^2$（各向同性），CG 的预条件结构更简单、收敛更稳。梯度写成 $\boldsymbol{g}_l=\boldsymbol{Q}\boldsymbol{m}_{w,l}-\boldsymbol{A}_w^{\mathrm{T}}\boldsymbol{W}_d\boldsymbol{d}$ 一类形式，其中预条件/正规矩阵为（式 15）：

$$\boldsymbol{Q}=\boldsymbol{A}_w^{\mathrm{T}}\boldsymbol{A}_w+\lambda\boldsymbol{I}+\eta\boldsymbol{B}_w^{\mathrm{T}}\boldsymbol{B}_w,\tag{15}$$

三项正好对应式（13）的三项在加权域的二次型系数：数据项、正则项、交叉梯度项。下标 $w$ 表示加权域中的算子。读式（15）的方法：它就是把目标函数写成 $\frac12\boldsymbol{m}_w^{\mathrm{T}}\boldsymbol{Q}\boldsymbol{m}_w-\boldsymbol{b}^{\mathrm{T}}\boldsymbol{m}_w+\text{const}$ 后的 $\boldsymbol{Q}$，CG 实际在解 $\boldsymbol{Q}\boldsymbol{m}_w=\boldsymbol{b}$，只是不显式求逆、迭代逼近。

- **同步节奏**：可同步（1:1）也可异步（$n$:1，MT 先跑 $n$ 次迭代、始终被最近一次更新的重磁模型约束，再触发一次 GM 更新）。阳高实测用 2:1 异步，且前 10 次迭代把交叉梯度系数设为零、先让各模型自己站稳，再打开耦合——避免初始模型（均匀半空间）梯度为零时交叉梯度无从发力、或早期假边界互相传染。

**参数自适应（式 16）**：$\lambda$ 与 $\eta$ 不是手调常数，而是按各项量级之比动态定标：

$$\lambda_i=\alpha\,\frac{\|\boldsymbol{W}_d\boldsymbol{d}\|^2}{\|\boldsymbol{W}_m\boldsymbol{m}\|^2},\qquad \eta_i=\beta\,\frac{\|\boldsymbol{W}_d\boldsymbol{d}\|^2}{\|\boldsymbol{B}\boldsymbol{m}\|^2},\tag{16}$$

下标 $i$ 表示第 $i$ 次迭代，$\alpha,\beta$ 是无量纲缩放因子（注意此 $\alpha$ 与式 11 的混合参数同名不同义，原文如此，阅读时靠上下文区分）。逻辑是量纲归一：让正则项、交叉梯度项的量级始终与数据项成固定比例，不因模型数值尺度（密度差 $\sim$0.1、磁化率 $\sim$0.001、电阻率对数 $\sim$2）不同而失衡。合成实验里初始正则参数由模型项与数据项的 $L_2$ 范数比定，迭代中当 RMS 下降比（本次/上次）小于 0.8 时把正则参数减半——拟合快速改善时放松平滑、让模型长出细节。$\alpha,\beta$ 缩放因子的具体取值原文未报告。


## 4 数值小例子（代码实际运行，数字与输出一致）

配套代码 `yanggao_crossgradient_examples.py`（位于 `knowledge-notes/examples/`，运行方式：`python3 yanggao_crossgradient_examples.py`）做了两个极简例子，把第 3 节的两条核心机制算成数字。配图见文末说明。

### 4.1 交叉梯度惩罚随夹角的变化

**例子 1a（单位梯度）**：$\boldsymbol{g}_1,\boldsymbol{g}_2$ 均为单位向量、夹角 $\theta$，直接算 $|\boldsymbol{g}_1\times\boldsymbol{g}_2|^2$ 与 $\sin^2\theta$ 对照：$\theta=0^\circ,15^\circ,30^\circ,45^\circ,60^\circ,90^\circ$ 时惩罚依次为 0、0.0670、0.2500、0.5000、0.7500、1.0000，与 $\sin^2\theta$ 逐位相等——恒等式不是近似，是恒等。注意惩罚的非线性：$15^\circ$ 的方向偏差只罚 0.067（很宽容），$45^\circ$ 罚 0.5，$90^\circ$ 罚满。也就是说交叉梯度对“大致平行”很宽容、对“明显交叉”才下重手，这对真实地质边界（本来就不会严格平行）是合适的脾气。

**例子 1b（网格上的平滑边界）**：$41\times41$ 网格上，$m_1$ 是竖直平滑阶跃边界（$\tanh$ 过渡、宽度 0.3，模拟反演模型的平滑边界），$m_2$ 的边界法向转过 $\phi$ 角，计算全网格 $\sum t_z^2$（二维时叉积只有 $z$ 分量 $t_z=\partial_x m_1\partial_y m_2-\partial_y m_1\partial_x m_2$）：$\phi=0^\circ,15^\circ,30^\circ,45^\circ,60^\circ,75^\circ,90^\circ$ 时总惩罚为 0、30.07、59.53、83.58、101.64、112.78、116.54。单调递增但增速放缓——因为两条边界只在交叉区域附近同时有大梯度，转角越大、重叠区形状也变，所以网格总惩罚不严格服从 $\sin^2\phi$，这是有限边界几何的效应，不矛盾。**最关键的一行**：把 $m_2$ 边界保持平行、整体右移 0.5，总惩罚为 0.0000（机器精度零）。再次验证：交叉梯度对平行错位完全无感。联合反演里边界位置能对齐，靠的是三种数据各自把边界定位到同一地质构造上、加上平滑项的间接作用，而不是交叉梯度直接拉位置。

### 4.2 深度加权把异常从地表拉回深部

**例子 2（一维深度剖面）**：16 个深度单元（0.25–4 km，间距 0.25 km），真异常只在 2 km 处一个单元（值 1），单个地表重力观测，核取轴上点质量简化 $a_j=1/z_j^2$（略去 $G$ 与单元体积；真实棱柱核衰减慢一些，但定性相同，这是明确声明的简化）。核在 0.25 km 处为 16.00、在 2 km 处为 0.2500，**相差 64 倍**；观测值 $d=0.2500$。用岭回归 $\min\|\boldsymbol{a}^{\mathrm{T}}\boldsymbol{m}-d\|^2+\lambda\|\boldsymbol{W}\boldsymbol{m}\|^2$（$\lambda=0.05$，两组相同、只换 $\boldsymbol{W}$）反演：

- **无加权**（$\boldsymbol{W}=\boldsymbol{I}$）：异常质心深度（$|m|$ 加权平均深度）仅 **0.533 km**，真值 2 km——异常被严重压向地表；但数据拟合 pred/$d=0.9998$，几乎完美。**拟合好不等于模型对**，这正是非唯一性的活标本：浅部小异常和深部大异常在单个数据上不可区分，正则项的偏好决定了答案长什么样。
- **深度加权**（$w_j=1/(z_j+0.25)^{\beta/2}$，$\beta=2$，即式 5 形式）：质心深度回到 **1.760 km**，接近真值 2 km；拟合 pred/$d=0.9994$，只让出极小拟合代价。权重 $w_j$ 从 0.25 km 处的 2.0000 降到 2 km 处的 0.4444、4 km 处的 0.2353——深部惩罚只有浅部的约九分之一（惩罚是 $w_j^2$，比值约 1:81），与核的 64 倍衰减大致对冲。

两个细节要如实说：其一，两组模型的峰值都还在 0.25 km 处（无加权峰值 0.0144、加权 0.0123），单数据例子里核的极端衰减不是靠加权就能完全扳回的，质心才是这里合适的度量；真实三维反演有成千上万个测点、异常的横向宽度本身携带深度信息，情况比这个玩具好得多。其二，加权模型的深部值（2 km 处 0.0039）远小于真值 1——振幅被正则压低是 $L_2$ 型反演的通病，本文的 $L_0$ 聚焦正是冲着恢复振幅与陡边界去的。

## 5 合成实验译述（模型 a、b、c）

作者用三个合成模型分层验证：a 验深度加权、b 验范数正则、c 验三物性联合。所有合成数据都加 5% 噪声。

### 5.1 模型 a：深度加权对比

密度模型：中央高密度棱柱（3 g/cm³，5 km×5 km×2 km，埋深 1.5 km）+ 两侧对称低密度阶梯体（1.5 g/cm³，横向约 2 km×2 km，埋深 0.5 km，倾角约 30°），背景 2 g/cm³。网格 $30\times20\times30$，单元 500 m×500 m×200 m；地表规则测网间距 200 m，共 3721 个观测点。反演用深度加权 + $L_2$ 正则、CG 迭代 10 次。对比四种权重（无加权、Zhdanov 灵敏度加权、经典深度加权、改进深度加权式 6）：结论是改进深度加权抑制拖尾最明显、恢复几何最接近真模型，且相同迭代次数内拟合误差收敛最快；经典深度加权优于无加权、但与 Zhdanov 加权相比差别不显著，恢复结构仍偏离真几何。补充材料图 S1、S2 显示四种方案的预测响应与观测都吻合良好——再次印证 4.2 节的教训：数据空间分不出高下，差别全在模型空间。原文未报告四种方案的最终 RMS 具体数值（只有图 8a 收敛曲线）。

### 5.2 模型 b：范数正则对比

磁化率模型：两个倾斜阶梯体（倾角 30°，横向 2 km×2 km，垂向延伸 3 km），左体磁化强度 1 A/m、埋深 0.5 km，右体 2 A/m、埋深 1 km，背景零磁化。地磁场总强度 $5\times10^4$ nT，磁化倾角 45°、偏角 0°。网格 $30\times20\times12$，地表测点间距 200 m、共 3876 个。反演用改进深度加权 + 不同范数正则、CG 10 次迭代；两阶段策略：前 3 次只用深度加权定初步几何，第 4 次起加入范数正则精修（防 $L_0$ 过早锁死，见 3.4 节）。

结果对比（图 6、7）：纯 $L_0$ 过度聚焦、阶梯几何恢复失败，右体被错误拆成两块且磁化率数值高估；$L_1$ 略好但仍明显偏离阶梯真形；$L_2$ 稳定光滑、阶梯形态较好，但下边界拖尾扩散严重；$L_0$+$L_2$ 混合（弹性网式，$\alpha=0.6$）综合最优：边界更陡、过度稀疏被抑制、拖尾减小，尤其对阶梯倾角的恢复明显优于 $L_1$、$L_2$。补充材料图 S3、S4 显示各方案都再现了主异常形态；图 8b 给 RMS 收敛曲线。$\alpha=0.6$ 只在图注中给出，正文未讨论 $\alpha$ 的选取依据或敏感性——这是个经验参数，批判节再谈。

### 5.3 模型 c：三物性联合验证（设计最巧的一步）

五个块体埋在均匀半空间中（图 9，引自 Gao et al. 2019 的模型），每块 0.4 km×0.4 km×0.8 km；A、B、C、E 埋深 0.8 km，D 埋深 1 km。**关键设计：每对相邻块体至少共享一种相同物性**（表 1）：背景电阻率 100 Ω·m、密度 2 g/cm³、磁化率 0.2 SI；A（10 Ω·m，3，0.3）、B（10，1，0.3）、C（500，1，0.1）、D（500，3，0.1）、E（10，3，0.3）。也就是说，任何单一方法都必然把某些块体粘连在一起：重力分不开密度相同的 B–C 与 D–E；磁法粘连磁化率相同的 A–B 与 C–D；MT 把低阻的 A–B–C 并成一团、高阻区 D–E 主要只恢复出 D。网格 $40\times40\times12$，单元水平 200 m、垂向 500 m，MT 网格另加填充单元压制边界效应。MT 测点 $16\times16$ 网格、间距 1600 m（原文写 289 个测点，$16\times16=256$，与 289 不一致，应为 $17\times17$ 之误或笔误，此处按原文转述并标注存疑），18 个对数间隔频率 $10^{-3}$–1000 Hz，用阻抗张量四分量 $Z_{xx},Z_{yy},Z_{xy},Z_{yx}$；噪声 5%，误差下限取 $\sqrt{|Z_{xy}Z_{yx}|}\times0.05$。重、磁测点 $50\times50$ 网格、间距 100 m、共 2500 个，误差 5%。最大迭代 50 次。

结果：交叉梯度联合反演成功把单独反演粘连的块体分开（图 10、11）。物性交会图（图 12）从单独反演的散乱分布变成联合后的清晰线性趋势；$y=0$ km 剖面上的归一化交叉梯度值（$\tau_{\text{normalized}}=\tau/\tau_{\max}$）在联合后下降数个数量级（图 13）。补充材料图 S5–S8 给 RMS 收敛曲线与响应拟合。要注意这个合成实验的“考场”对方法是有利的：真模型本来就由共同边界的块体构成，交叉梯度的前提（边界对齐）被预先满足。作者在结论节也承认了这一点（见第 7 节）。它证明的是“当前提成立时方法能兑现收益”，不证明“真实地下的前提总成立”。

## 6 阳高地热田实测译述

### 6.1 地质背景与数据

研究区在大同盆地北缘、山西阳高县附近，华北克拉通内。中生代正断层形成地堑/半地堑，NE 向断层褶皱控制流体运移与深部热传输；一条显著的边界断裂系统横切研究区，分隔北部山区与南部盆地，深断裂在伸展垂向剪切体制下是物质上涌的主通道，与浅部侵入岩空间相关。已有研究确认大同盆地存在显著热异常：深部低阻异常可能指示熔体/岩浆，浅部重磁异常可能反映上涌地幔物质、部分熔融通道与热液蚀变带。

数据规模：MT 156 个测点、26 个频率（0.002–300 Hz）；1:5 万地面重、磁测量覆盖图框区域。处理上，重力用多项式拟合去区域趋势、磁法做化极 + 长波长滤波，提取中波长异常、瞄准 0–10 km 深度结构；原始重磁数据太密，抽稀一倍后得 6400 个数据点参与反演。网格：重磁 $44\times60\times50$（水平单元 200 m×200 m，总深 10 km）；MT 扩展网格 $60\times76\times60$（水平各加 8 个填充单元、深度加 10 个），核心反演区同为 $44\times60\times50$、水平单元尺寸一致——三模型在核心区逐单元对齐，交叉梯度才有定义。初始模型为均匀半空间：密度差 $-0.05$ g/cm³、磁化率差 0.0001 SI、电阻率 100 Ω·m（经大量参数测试选定，具体测试未报告）。

### 6.2 单独 vs 联合：拟合差的如实报告

实测联合反演用 2:1 异步更新（MT 跑 2 次迭代触发 1 次重磁更新），前 10 次迭代交叉梯度系数为零，之后按式（16）自适应；单独与联合都取等效第 89 次迭代的模型对比。拟合诊断三件套：9 个代表性 MT 测点的视电阻率/相位曲线（图 15，联合反演预测曲线再现了非对角阻抗分量的主要频率趋势）、全局归一化 RMS（nRMS）收敛曲线、空间拟合差分布图（图 16）。

**核心数字**：第 89 次迭代时，MT 的 nRMS 联合比单独略低，**1.11 → 1.06**；重、磁的 nRMS 则略有上升（原文只说“slight increase”，未报告具体数值，从图 16d、g 读数不在本文核对范围内）。空间拟合差图显示这种交换没有引入明显的系统性空间偏差。作者对此的定性非常克制：结构耦合以位场数据拟合的小幅损失，换取多参数结构一致性的适度提高。物性交会图（图 17）显示联合后 $\sigma$（密度差）、$K$（磁化率差）、$\log_{10}\rho$ 的点云收敛：$K$ 与 $\sigma$ 呈一定负相关，$K$–$\log_{10}\rho$ 分布更集中——单独反演时点云弥散、无可辨相关性。

这里要替读者把 nRMS 的含义说清：nRMS = 1 表示残差恰等于估计误差水平。MT 从 1.11 到 1.06 是“略超误差水平”到“更接近误差水平”，改善真实但幅度小；它不能单独证明联合模型更接近真实地下，只能证明耦合没有把 MT 拟合搞坏、甚至略有帮助。

### 6.3 深度切片与剖面解释：通道、储层、盖层

深度切片（1、2、3、5、8 km，图 18）与三维电阻率等值面（图 19，外层 500 Ω·m 圈高阻基底、内层 30 Ω·m 圈低阻带）给出三组对应关系：

- **浅部（1 km）**：MT 低阻与重力低密度 L1 空间对应，解释为第四系松散盖层与饱水沉积，即地热系统的浅部盖层结构。
- **中深部（3–5 km）**：东北部磁法高值 K1 与 MT 高阻域 R1、R2 持续对应，组合特征符合致密结晶基底，推测为太古宙集宁群的空间范围。
- **断裂带附近**：低密度 L1 与低阻 C1 同位，结合已知区域断裂，解释为断裂控制的破碎带、潜在热液运移通道；三维等值面显示联合反演的低阻通道 C1 连接浅部导电层与深部结构、比单独反演更连续清晰。

剖面（图 20，北→南）把垂向关系讲透：近直立低阻通道 C1 大致在 1.5–5 km 深度段最显著、可从近地表追踪到 6 km 以深，其北界与 F1（云门山断裂，深大区域构造、地表对应地形陡变）对齐，解释为 F1 维持的渗透性破碎带集中并保存循环流体；F2 在剖面北界以南约 6 km 处，是浅部导电带（2–3 km 深）的南界，影响主要限于上地壳。F1–F2 之间浅部低阻物质是第四系松散沉积、饱水裂隙与热液蚀变岩的混合，两条断裂共同限定浅部地热储层的横向边界。磁法高值 K1 中心在 $x\approx2.5$ km、深 1–5 km，与高阻 R1、R2 及重力高密度 D1 同位，指示完整致密的结晶基底（太古宙集宁群变质岩）；同一基底在 F1 以北出露成云门山地块、是主要补给区，F1 以南断陷的对应部分构成对流型系统的主储层。C1 内密度持续偏低（L1），与破碎、热液蚀变、流体充填孔隙一致。联合剖面最醒目的特征是低阻通道 C1、低密度 L1 与 F1 地表迹线的垂向同位，以及 C1 从深部到近地表的垂向连续（不在中途尖灭），支持开放的、水力连通的断裂控制对流循环。

概念模型（图 21）：研究区属高温对流型地热系统。深部热源性质未定（图中明确标不确定）：10 km 以深低阻特征与软流圈上涌、新太古代结晶基底内部分熔融、大同火山场残余岩浆热等多种机制都相容，现有反演分辨率不足以区分。热源驱动 F1 以北云门山（$Ar_3$）大气降水沿断裂带下渗、深部加热、沿同一构造通道上升，汇聚于 F1 以南 4–6 km 深的新太古代集宁群变质岩储层（$Arv$）；F2 以南浅部低阻对应第四系–新近系（Q/N）富黏土沉积，作低渗盖层封存承压热液并导引其沿 F2 次级构造侧向排泄至地表成温泉。作者收尾强调：联合反演结果是地球物理约束的综合表达，而不是地质解释的唯一依据。

## 7 结论与讨论译述

作者的结论节比摘要谨慎得多，值得逐条学这种写法：

1. 方法层面：重加权正则缓解位场反演的深度偏差，在联合框架内寻求位场与 MT 之间更平衡的空间分辨率；合成实验在“共同结构边界被预先设定”的受控条件下改善主要边界恢复。**但性能取决于共同边界被数据、地质背景与耦合实现支持的程度；在物性内在相关弱的区域，约束主要促进主要构造的相干性，不必然分辨细微或局部特征，解释需谨慎。**
2. 实测拟合：nRMS 的差异化响应（MT 略降、重磁略升）表明结构耦合以位场拟合的小损失换结构一致性的适度提高。
3. 交会图：联合后参数分布弥散减小、趋势更集中，重磁结果呈一定负相关，可能降低单独方法的解释多义性。
4. 地质层面：浅部低阻-低密度对应支持第四系盖层；东北部磁高值-高阻-高密度同位支持太古宙集宁群变质基底为主储层；沿云门山断裂 F1 的低阻-低密度垂向对齐与断裂控制热液通道一致；F2 以南富黏土第四系沉积可能封存承压流体并导引侧向排泄成温泉。
5. 适用范围：框架适用于共同结构边界在地质上合理且被数据独立支持的勘探场景；应用时须仔细评估数据拟合、耦合强度与地质一致性。

数据可用性：三个合成算例数据在 GitHub 仓库 CUG-EMI/JointInversion 开放下载；实测数据为专有数据、不公开。

## 8 批判分析

**（1）交叉梯度权重 $\eta$ 与混合参数 $\alpha$ 的经验性。** 式（16）把 $\eta$ 的量级归一化了，但无量纲缩放因子 $\beta$（及 $\lambda$ 的 $\alpha$）取值未报告，$\alpha=0.6$（式 11 混合参数）只出现在图注、无选取依据与敏感性分析。$\eta$ 太小耦合形同虚设，太大则三模型被强行拉成同一副骨架、数据拟合与各自真实边界一起受损。本文没有给出 $\eta$ 扫描或 L 曲线式的权衡分析，读者无法判断阳高结果离“耦合过强/过弱”有多远。这是方法类论文的常见短板，但对以“可复现”为卖点（代码与合成数据开源）的工作而言，关键参数缺报是实打实的扣分。

**（2）假边界传染风险。** 交叉梯度只惩罚方向不一致（4.1 节已验证平行错位惩罚为零），所以它既不能纠正位置错位，也可能把一种方法里的假边界方向“传染”给其他方法：例如磁法因剩磁未处理产生一条假的倾斜边界，耦合会逼 MT 与重力模型也在该处转出同方向的梯度，制造三方“一致”的假构造——而一致性恰恰会被误读为可信度。作者的对冲手段是前 10 次迭代关闭耦合、先让各模型独立成形，再打开耦合；这降低了早期传染，但成形后的假边界同样会被耦合放大。合成模型 c 的真模型预设共同边界，测不出这种风险；阳高实测中主要构造本就被单独反演与区域地质支持（作者自己承认），所以本文证据链里“联合优于单独”的增量其实不大，主要增量在 C1 通道的连续性与 K1 的相干性这类定性改善上。

**（3）重加权对噪声的放大。** $L_0$ 的 IRLS 正反馈（3.4 节）是把双刃剑：它保护已成形的异常、抑制背景，但早期迭代中由噪声拱起的假异常同样会被保护并聚焦放大；深度加权给深部减负的同时，也降低了深部噪声成像的门槛，深部假构造更便宜。作者的两阶段策略（先纯深度加权 3 次、再加范数正则）和 5% 噪声合成测试部分回应了这点，但没有做噪声水平扫描（如 1%/5%/10% 对比）或多次噪声实现统计，稳健性证据偏薄。实测重磁数据经过去趋势、化极、滤波、抽稀，处理链引入的误差如何进入 $\boldsymbol{W}_d$，原文未交代。

**（4）结构一致性与数据拟合的权衡要算总账。** MT nRMS 1.11→1.06、重磁略升，作者如实报告值得肯定。但“交会图更集中”这类证据有循环论证的风险：交叉梯度本来就惩罚结构不一致，联合后结构更一致、交会图更集中，部分是约束的直接产物而非独立验证。真正的外部验证应是钻井、测井或未参与反演的独立数据，本文没有（地热田或许尚无深井，这可以理解，但结论强度应随之打折——作者结论节的谨慎措辞正是为此）。

**（5）细节与报告完整性。** MT 合成测点数 289 与 $16\times16$ 网格矛盾（疑笔误）；$\beta$、$z_0$、式（16）缩放因子、初始模型“大量参数测试”的细节均未报告；重磁 nRMS 变化只给定性描述。这些不推翻结论，但影响复现与二次使用。

**（6）方法定位的公允评价。** 把话说回来：本文的贡献是把已知的零件（深度加权、$L_0$ 聚焦、弹性网思想、交叉梯度、ModEM 交替框架）组装成一条对位场垂向分辨率有针对性补偿的三物性联合流水线，并在真实地热数据上跑通、且对拟合代价与解释边界保持诚实。零件不新，组装有针对性——对工程型勘探问题，这是合理的贡献形态。

## 9 对玉龙的可借鉴处与前提

若玉龙后续能拿到同址重、磁数据（或已有），本文路线可借鉴的点与前提条件如下：

- **可借鉴**：位场先行重加权（改进深度加权式 6 + $L_0$/$L_2$ 混合）再与 MT 耦合的顺序；前若干次迭代关闭耦合的防传染策略；用 nRMS 分方法报告拟合代价、用交会图与归一化交叉梯度做耦合效果诊断；结论写法上把“结构更一致”与“地质更真实”分开陈述。
- **前提一（共同边界的地质合理性）**：斑岩铜系统里，侵入体边界、蚀变带边界、断裂带在密度、磁化率、电阻率上是否同向对齐，需要先用岩心物性与地质认识论证。蚀变（钾化/绢英岩化/青磐岩化）对磁化率的改造（磁铁矿生成/破坏）可能使磁性边界与电阻率边界系统性错位，此时强耦合反而有害——应先做单独反演、比较边界方向，再决定 $\eta$ 强度，甚至只耦合其中两对。
- **前提二（数据同址与处理）**：三方法需覆盖同一核心区、网格逐单元对齐；重磁的区域场分离、化极与剩磁评估要先行，否则假边界传染（批判 2）会在矿区尺度被放大。
- **前提三（深度尺度匹配）**：玉龙勘探深度不超过 2 km，位场核衰减与 MT 分辨率的权衡与阳高 0–10 km 不同，$\beta$、$z_0$、网格垂向剖分需按浅部目标重新标定，不能照抄。
- **验证设计**：若做联合，应预留钻孔/测井作外部验证，并报告 $\eta$ 扫描下模型与拟合的变化，避免重蹈本文参数报告的缺口。

## 文末配图说明

- `yanggao-cross-gradient.svg`：左图为单位梯度交叉梯度惩罚的 $\sin^2\theta$ 律（例子 1a）；右图为 $41\times41$ 网格平滑边界总惩罚随边界法向夹角 $\phi$ 的变化（例子 1b，数值见 4.1 节）。
- `yanggao-reweighting.svg`：左图为一维深度反演的真模型、无加权与深度加权恢复模型对比（例子 2，质心深度 0.533 km vs 1.760 km、真值 2 km）；右图为核 $a_j\propto1/z_j^2$ 与深度权重 $w_j$ 随深度的衰减对照（均归一化）。
- 两图均由 `yanggao_crossgradient_examples.py` 运行生成，图内标签为英文（字体兼容考虑），正文数字与代码输出一致。

## 上传前补充（2026-12-27）：公式补桥与逻辑修正

> 本节为上传学习网站时对原精读稿的逐式审计补充：补符号定义、维度与量纲、推导跳步和逻辑链缺口，并修正个别表述。补充均为原理说明或示意验算，不冒充论文报告的做法或数值；标注「须核原文」处表示原稿未报告、复现前应回原文确认。与正文表述冲突处以本节为准。

### Y1. 模型量到底是绝对值还是相对背景的偏差：$L_0$ 计数对象未定义

*对应正文：精读稿「符号约定」与「3.4 混合阶正则」式（8）；补充稿第二部分「4.1 $L_0$ 近似与 $e$」。*

> 【原理补充】式（7）–（11）里的 $\boldsymbol{m}$ 必须理解为**相对背景/先验的偏差** $\delta\boldsymbol{m}=\boldsymbol{m}-\boldsymbol{m}_{\mathrm{bg}}$，而不是物性绝对值。原因是 $L_0$ 近似 $f(m_j)=m_j^2/(m_j^2+e)$（$e=10^{-4}$）数的是“偏离零多远”：若把绝对密度代入，背景单元（2 g/cm³）有 $f(2)=4/(4+10^{-4})\approx0.99998$，异常单元（3 g/cm³）有 $f(3)\approx0.99999$，两者都被计为“非零”，计数功能完全失效；改用偏差后背景单元 $\delta\rho=0\Rightarrow f=0$、异常单元 $\delta\rho=1\ \mathrm{g/cm^3}\Rightarrow f\approx0.99990$，计数才成立。同理，磁化率背景 0.2 SI（模型 c）必须先减掉，阈值 $\sqrt{e}=0.01$ 是对**偏差**的阈值。梯度类惩罚不受此影响（常数背景求梯度为零），受影响的只有零阶项与式（3）中 $\boldsymbol{m}_0$ 的去向：实现时应写成 $\phi_m=\|\boldsymbol{W}_m(\boldsymbol{m}-\boldsymbol{m}_0)\|_2^2$ 并在 $L_0$ 中对偏差计数，原文未逐项交代，复现时须自行核对。

### Y2. 式（11）两项量纲不一致：$\alpha$ 混合前必须先归一化

*对应正文：精读稿「3.5 重加权的总装」式（11）；补充稿第二部分「4.3 混合 $\alpha$ 与矩阵开方」。*

> 【原理补充】式（11）括号内第一项对角元 $2e^2/(m_j^2+e^2)^2$ 的量纲是 $[\text{模型值}]^{-2}$（$e$ 与 $m_j$ 同量纲），第二项 $\boldsymbol{L}^{\mathrm{T}}\boldsymbol{L}$ 若 $\boldsymbol{L}$ 是差分除以网格间距的梯度算子，量纲是 $[\text{长度}]^{-2}$；无量纲的 $\alpha$ 乘在两项前面，无法使两项量纲一致。因此式（11）在量纲上成立的前提是模型与坐标都已无量纲化，例如先定义 $\tilde{\boldsymbol{m}}=(\boldsymbol{m}-\boldsymbol{m}_{\mathrm{bg}})/s_m$（$s_m$ 为该物性的特征偏差尺度）与 $\tilde{\boldsymbol{L}}=h_{\mathrm{ref}}\boldsymbol{D}$（$\boldsymbol{D}$ 为梯度差分算子、$h_{\mathrm{ref}}$ 为参考网格间距），再在无量纲空间拼矩阵：
>
> $$\boldsymbol{W}_{m,L_{02}}=\Big[(1-\alpha)\,\mathrm{diag}\Big(\frac{2\tilde{e}^{2}}{(\tilde{m}_j^{2}+\tilde{e}^{2})^{2}}\Big)+\alpha\,\tilde{\boldsymbol{L}}^{\mathrm{T}}\tilde{\boldsymbol{L}}\Big]^{1/2},\qquad \tilde{e}=e/s_m.$$
>
> 这也解释了为什么 $\alpha=0.6$ 不能跨工区照抄：它实际平衡的是归一化后的两项，$s_m$、$h_{\mathrm{ref}}$ 一变，同一 $\alpha$ 对应的物理惩罚比例就变。原文未报告归一化方式，此为复现时必须自定的环节。

### Y3. 深度权重在梯度算子之内：常数偏差也会被罚

*对应正文：精读稿式（12）$\boldsymbol{W}_m=\boldsymbol{W}_{m,L_{02}}\boldsymbol{W}_z$；补充稿第二部分「4.4 乘积顺序」。*

> 【原理补充】式（12）的顺序意味着结构惩罚作用在深度缩放后的模型上，即惩罚的是 $\|\boldsymbol{L}\boldsymbol{W}_z\delta\boldsymbol{m}\|^2$ 而不是 $\|\boldsymbol{W}_z\boldsymbol{L}\delta\boldsymbol{m}\|^2$，两者不等价。连续形式看得最清楚：
>
> $$\nabla\big(w_z\,\delta m\big)=w_z\nabla\delta m+\delta m\,\nabla w_z,$$
>
> 第二项表明：即使 $\delta m$ 空间均匀（无边界），只要 $w_z$ 随深度变化，惩罚就不为零。两单元示意：$\delta\boldsymbol{m}=(1,1)^{\mathrm{T}}$、$\boldsymbol{W}_z=\mathrm{diag}(1,0.1)$，缩放后差分为 $0.1\times1-1\times1=-0.9$，而原模型差分为 0。也就是说这种构造同时惩罚“边界陡峭”和“偏差量本身随深度的等效变化”，它与教科书式加权粗糙度 $\int w_z^2|\nabla\delta m|^2\,\mathrm{d}V$ 不是同一个先验。原文选择前者（加权模型空间中的各向同性正则）有求解上的便利，但解释深部模型时应意识到：深部偏差被 $w_z$ 缩小后，其梯度惩罚也随之缩小，这正是深度补偿的一部分机制，而非纯粹的“边界平滑”。

### Y4. 三物性总目标没有写全：每种方法自己的 $\lambda_k$ 与三对 $\eta_{ab}$

*对应正文：精读稿「3.6 交叉梯度」式（13）–（14）与「3.7 求解策略」。*

> 【原理补充】把式（13）展开到三物性，完整的目标函数应读作
>
> $$\Phi=\sum_{k\in\{\rho,\kappa,r\}}\Big[\phi_{d,k}(\boldsymbol{m}_k)+\lambda_k\,\phi_{m,k}(\boldsymbol{m}_k)\Big]+\sum_{(a,b)}\eta_{ab}\,\big\|\nabla m_a\times\nabla m_b\big\|^2,$$
>
> 其中 $(a,b)$ 遍历（密度，磁化率）、（磁化率，电阻率）、（密度，电阻率）三对。三个 $\phi_{m,k}$ 并不相同：重、磁用式（11）–（12）的重加权正则，MT 用 ModEM 内部的模型平滑正则（精读稿未展开其形式，不能默认也是 $L_{02}$）；三个 $\lambda_k$ 与三个 $\eta_{ab}$ 原则上各自独立，式（16）的自适应定标须逐项施加。原文未报告三对耦合是否共用同一无量纲比例因子；若共用，等于假设三对边界方向一致性同等重要，这是一个地质假设而非数学必然（见补充稿 6.5 节的量纲讨论）。

### Y5. 离散梯度的间距缩放：差分不除间距会扭曲交叉梯度方向

*对应正文：精读稿「3.6 交叉梯度」离散形式一段；补充稿第二部分「6.1 梯度就是边界的方向」。*

> 【原理补充】离散梯度必须逐方向除以网格间距：$(\nabla m)_x\approx(m_{i+1}-m_i)/\Delta x$，余类推。若误用原始差分，则叉积三分量被分别乘上 $\Delta y\Delta z$、$\Delta z\Delta x$、$\Delta x\Delta y$。以模型 c 的网格为例（水平 200 m、垂向 500 m）：$t_z$ 的缩放因子是 $0.2\times0.2=0.04\ \mathrm{km^2}$，$t_x,t_y$ 的是 $0.2\times0.5=0.10\ \mathrm{km^2}$，相差 2.5 倍；惩罚取平方后，含垂向梯度的方向冲突被放大 $2.5^2=6.25$ 倍——这不是地质信息，而是网格几何漏进了耦合强度。阳高核心区垂向剖分是否等距原文未报告；无论实现如何，读 $\phi_{cg}$ 的数值与比较三对耦合强度之前，必须先确认梯度已按间距归一化、且三个模型在同一套差分模板上求梯度。

### Y6. 电阻率取对数改变交叉梯度权重（方向不变、模长变）

*对应正文：精读稿符号约定“电阻率（或其对数）$\boldsymbol{m}_r$”；补充稿第二部分「6.5 量纲问题」。*

> 【原理补充】对数变换对交叉梯度的影响可以算清：$\nabla\log_{10}\rho=\nabla\rho/(\rho\ln 10)$，方向与 $\nabla\rho$ 相同（$\rho>0$），所以零惩罚条件（平行/反平行）不变；但模长被 $1/\rho$ 调制，惩罚 $\|\nabla m_1\times\nabla m_2\|^2$ 中含电阻率梯度的一对因此多出 $1/\rho^2$ 因子。示意：同样的 $|\nabla\rho|$，出现在 $\rho=10\ \Omega\cdot\mathrm{m}$ 的低阻通道里与出现在 $\rho=1000\ \Omega\cdot\mathrm{m}$ 的高阻基底里，对数梯度模长相差 100 倍、惩罚权重相差 $10^4$ 倍。换句话说，用 $\log\rho$ 做模型参数等于宣布“相对变化（倍数）相同则边界同等重要”，用 $\rho$ 则宣布“绝对变化相同才同等重要”。ModEM 常规以对数电阻率为参数，阳高交会图也用 $\log_{10}\rho$，但原文式（14）的 $m_2$ 是否即对数未明说；复现与比较 $\eta$ 时必须先固定这一选择。密度差、磁化率差是线性偏差，无此问题。

### Y7. 磁化强度与磁化率混用；nRMS 与正规方程右端项缺公式

*对应正文：精读稿「3.1」磁法线性化、「5.2 模型 b」（“磁化强度 1 A/m”）、「6.2」nRMS、「3.7」式（15）。*

> 【原理补充】三处小公式补齐。其一，感应磁化下 $\boldsymbol{M}=\kappa\boldsymbol{H}_0$，模型 b 的地磁场 $5\times10^4$ nT 对应 $H_0=B_0/\mu_0=5\times10^{-5}/(4\pi\times10^{-7})\approx39.8\ \mathrm{A/m}$，故左体“磁化强度 1 A/m”、右体 2 A/m 分别对应磁化率 $\kappa\approx0.025$ 与 $0.050$ SI；读图 6、7 的“磁化率数值高估”时须用这组换算对真值。其二，$\mathrm{nRMS}=\sqrt{\phi_d/N}=\sqrt{\frac{1}{N}\sum_i\big[(F_i-d_i)/\sigma_i\big]^2}$，故 MT 的 $1.11\to1.06$ 对应 $\phi_d/N$ 从 $1.232$ 降到 $1.124$，即加权残差平方和相对下降约 $8.8\%$，幅度判断应以此为准。其三，式（15）的正规方程 $\boldsymbol{Q}\boldsymbol{m}_w=\boldsymbol{b}$ 中，取偏差变量 $\delta\boldsymbol{m}=\boldsymbol{m}-\boldsymbol{m}_0$、$\boldsymbol{A}_w=\boldsymbol{W}_d\boldsymbol{A}\boldsymbol{W}_m^{-1}$、$\boldsymbol{B}_w=\boldsymbol{B}\boldsymbol{W}_m^{-1}$，则 $\boldsymbol{b}=\boldsymbol{A}_w^{\mathrm{T}}\boldsymbol{W}_d(\boldsymbol{d}-\boldsymbol{A}\boldsymbol{m}_0)-\eta\boldsymbol{B}_w^{\mathrm{T}}\boldsymbol{B}\boldsymbol{m}_0$（$\boldsymbol{m}_0$ 均匀时 $\boldsymbol{B}\boldsymbol{m}_0=\boldsymbol{0}$，第二项消失）；目标函数写成 $\tfrac12\boldsymbol{m}_w^{\mathrm{T}}\boldsymbol{Q}\boldsymbol{m}_w-\boldsymbol{b}^{\mathrm{T}}\boldsymbol{m}_w$ 与不带 $\tfrac12$ 的写法只差整体因子 2，极小点相同。

## 附：可运行代码

yanggao_crossgradient_examples.py：交叉梯度惩罚与一维深度加权数值验证，运行 python3 yanggao_crossgradient_examples.py。完整脚本也可下载：[yanggao_crossgradient_examples.py](../examples/yanggao_crossgradient_examples.py)。

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阳高重-磁-MT 交叉梯度联合反演（Liu et al., GJI, ggag347）配套小例子。

例子一（交叉梯度）：
  (a) 两个单位梯度夹角 theta 时，|grad m1 x grad m2|^2 = sin^2(theta)；
  (b) 二维网格上两条竖直边界错位 shift 个网格时，交叉梯度总惩罚如何变化。
      注意：平行但错位的边界交叉梯度仍为零——它只管方向，不管位置重合。
      为了看清这一点，(b) 用一条竖直边界对一条倾斜边界，并改变倾角。

例子二（深度加权 / 重加权）：
  一维深度剖面、单个地表重力观测（轴上点质量核 a_j ~ 1/z_j^2 的简化），
  真异常在 2 km 深。比较无加权与深度加权 w_j = 1/(z_j+z0)^(beta/2)
  岭回归反演的异常质心深度：无加权把异常压向地表，加权把它拉回深部。

运行：python3 yanggao_crossgradient_examples.py
输出：打印数值表，并在 ../assets/ 下生成两张 SVG 配图。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "..", "assets")
os.makedirs(ASSETS, exist_ok=True)

# ---------------------------------------------------------------- 例子一 a
print("=== Example 1a: |g1 x g2|^2 for unit gradients, angle theta ===")
for deg in [0, 15, 30, 45, 60, 90]:
    th = np.deg2rad(deg)
    g1 = np.array([1.0, 0.0, 0.0])
    g2 = np.array([np.cos(th), np.sin(th), 0.0])
    cross = np.cross(g1, g2)
    print(f"theta={deg:3d} deg   |cross|^2={np.dot(cross, cross):.4f}"
          f"   sin^2(theta)={np.sin(th)**2:.4f}")

# ---------------------------------------------------------------- 例子一 b
# 二维网格 41x41；m1 为竖直阶跃边界（x>=0 取 1），m2 为倾斜阶跃边界，
# 倾角 phi 表示边界法向相对 x 轴转过的角度。梯度用 np.gradient（中心差分）。
print("\n=== Example 1b: cross-gradient penalty vs boundary-normal angle ===")
n = 41
x = np.linspace(-2, 2, n)
y = np.linspace(-2, 2, n)
X, Y = np.meshgrid(x, y)
eps = 0.3                                  # 边界平滑宽度（模拟反演的平滑边界）
m1 = 0.5 * (1 + np.tanh(X / eps))
gy1, gx1 = np.gradient(m1, y, x)          # 注意 np.gradient 返回顺序 (axis0, axis1)

angles = np.arange(0, 91, 15)
penalties = []
for deg in angles:
    phi = np.deg2rad(deg)
    # m2 的边界是过原点、法向为 (cos phi, sin phi) 的直线
    m2 = 0.5 * (1 + np.tanh((X * np.cos(phi) + Y * np.sin(phi)) / eps))
    gy2, gx2 = np.gradient(m2, y, x)
    # 二维情形叉积只有 z 分量：t_z = d_x m1 * d_y m2 - d_y m1 * d_x m2
    tz = gx1 * gy2 - gy1 * gx2
    pen = float(np.sum(tz**2))
    penalties.append(pen)
    print(f"phi={deg:3d} deg   sum t_z^2 = {pen:.4f}")

# 平行错位检验：m2 边界平行但右移 0.5
m2_shift = 0.5 * (1 + np.tanh((X - 0.5) / eps))
gy2, gx2 = np.gradient(m2_shift, y, x)
tz = gx1 * gy2 - gy1 * gx2
print(f"parallel but shifted by 0.5: sum t_z^2 = {float(np.sum(tz**2)):.4f}"
      "  (cross-gradient does NOT penalize offset)")

# ---------------------------------------------------------------- 例子二
print("\n=== Example 2: depth weighting in 1-D gravity toy inversion ===")
# 深度网格：0.25 km 到 4 km，共 16 个单元，间距 0.25 km
z = np.arange(0.25, 4.01, 0.25)           # 单元中心深度 (km)
M = len(z)
z_true = 2.0
j_true = int(np.argmin(np.abs(z - z_true)))
m_true = np.zeros(M)
m_true[j_true] = 1.0                      # 真异常：只在 2 km 处一个单元

# 简化正演核：轴上点质量重力 a_j = 1 / z_j^2（略去常数 G 与单元体积）
# 这是位场核随深度衰减的极端简化：真实三维棱柱核衰减慢一些，
# 但“浅部单元对数据的影响远大于深部”这一定性事实相同。
a = 1.0 / z**2
d = a @ m_true                            # 无噪声观测（标量）
print(f"true anomaly at z={z[j_true]:.2f} km, datum d={d:.4f}")
print(f"kernel at 0.25 km = {a[0]:.2f}, at 2 km = {a[j_true]:.4f},"
      f" ratio = {a[0]/a[j_true]:.0f}x")

lam = 0.05                                # 正则参数（两组相同，只换权重）

def ridge(a, d, W, lam):
    """解 min ||a^T m - d||^2 + lam ||W m||^2。
    正规方程 (a a^T + lam W^T W) m = a d；W 为对角阵时 W^T W = diag(w^2)。"""
    A_mat = np.outer(a, a) + lam * np.diag(np.diag(W)**2)
    return np.linalg.solve(A_mat, a * d)

def centroid(m):
    """用 |m| 加权的质心深度，衡量异常被放在多深。"""
    return float(np.sum(z * np.abs(m)) / np.sum(np.abs(m)))

m_noweight = ridge(a, d, np.eye(M), lam)

beta, z0 = 2.0, 0.25                      # 深度权重指数与偏移（原文式 5 形式）
w = 1.0 / (z + z0)**(beta / 2)            # 深部 w 小 -> 惩罚轻 -> 允许深部放异常
m_weighted = ridge(a, d, np.diag(w), lam)

for name, m in [("no weighting", m_noweight), ("depth weighted", m_weighted)]:
    pred = a @ m
    print(f"{name:15s} centroid depth = {centroid(m):.3f} km,"
          f" peak at z = {z[int(np.argmax(np.abs(m)))]:.2f} km,"
          f" data fit pred/d = {pred/d:.4f}")

print("\ndepth z (km) |  m_true | m_noweight | m_weighted | weight w")
for j in range(M):
    print(f"{z[j]:8.2f}    | {m_true[j]:7.3f} | {m_noweight[j]:10.4f} |"
          f" {m_weighted[j]:10.4f} | {w[j]:.4f}")

# ---------------------------------------------------------------- 配图一
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
th = np.linspace(0, np.pi / 2, 200)
axes[0].plot(np.rad2deg(th), np.sin(th)**2, lw=2)
axes[0].set_xlabel("angle between gradients (deg)")
axes[0].set_ylabel(r"$|\nabla m_1 \times \nabla m_2|^2$ (unit gradients)")
axes[0].set_title(r"(a) $\sin^2\theta$ law")
axes[0].grid(alpha=0.3)

axes[1].plot(angles, penalties, "o-", lw=2)
axes[1].set_xlabel("boundary-normal angle phi (deg)")
axes[1].set_ylabel(r"$\sum t_z^2$ on 41x41 grid")
axes[1].set_title("(b) grid penalty vs boundary angle")
axes[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(ASSETS, "yanggao-cross-gradient.svg"))
plt.close(fig)

# ---------------------------------------------------------------- 配图二
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
axes[0].plot(m_true, z, "k--", lw=2, label="true")
axes[0].plot(m_noweight, z, "o-", lw=2, label="no weighting")
axes[0].plot(m_weighted, z, "s-", lw=2, label="depth weighted")
axes[0].invert_yaxis()
axes[0].set_xlabel("model value m(z)")
axes[0].set_ylabel("depth z (km)")
axes[0].set_title("(a) recovered anomaly vs depth")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(a / a.max(), z, "o-", lw=2, label=r"kernel $a_j\propto 1/z_j^2$ (norm.)")
axes[1].plot(w / w.max(), z, "s-", lw=2, label=r"weight $w_j$ (norm.)")
axes[1].invert_yaxis()
axes[1].set_xlabel("normalized value")
axes[1].set_ylabel("depth z (km)")
axes[1].set_title("(b) kernel decay vs depth weight")
axes[1].legend()
axes[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(ASSETS, "yanggao-reweighting.svg"))
plt.close(fig)

print("\nfigures written to", os.path.normpath(ASSETS))
```

![交叉梯度惩罚随边界法向夹角的变化，平行错位惩罚为零（代码生成）](../assets/yanggao-cross-gradient.svg)

![一维深度加权反演，无加权异常被压向地表、加权后回到真实深度附近（代码生成）](../assets/yanggao-reweighting.svg)
