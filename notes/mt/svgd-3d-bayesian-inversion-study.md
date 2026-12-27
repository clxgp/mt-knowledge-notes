# 基于 Stein 变分梯度下降的三维大地电磁贝叶斯反演（精读稿）

**原文**：Zehan Liao, Hao Yang, Xin Zhang, Ji Gao, Haijiang Zhang, "Three-dimensional magnetotelluric Bayesian inversion based on Stein variational gradient descent", *Geophysical Journal International*, 2026, 247, ggag353. DOI: 10.1093/gji/ggag353（开放获取）。

**本文形式声明**：本文是基于原文全文（含补充材料图题说明）的逐节中文译述与精读，不是逐句全文翻译。译述用自己的话重述作者的论证；全部关键编号公式（原文式 (1)–(13)）逐一给出原理推导，公式编号与原文对应，读者可对着 PDF 并排看。定量数字均核对原文；原文未报告的量会明确写「未报告」，不作推测填充。文末配图由配套代码 `svgd_examples.py` 实际运行生成（运行方式：`python3 svgd_examples.py`），正文数值例子中的数字与代码输出一致。

---

## 0. 一句话总览

确定性反演（如 ModEM）只交一个模型，不回答「这个低阻体有多可信、边界能差多少」。贝叶斯反演想交的是后验分布，但三维问题上 MCMC 采样太贵。这篇论文把 Stein 变分梯度下降（SVGD）搬进三维 MT：用 50 个「粒子」（每个粒子是一个完整三维电阻率模型）代表后验，粒子在「拟合数据的驱动力」和「彼此推开的排斥力」平衡下移动，最终粒子群的散布就是不确定性。合成测试和中国东北尾山火山实测表明：后验均值/众数模型与 ModEM 大体一致，同时给出逐网格标准差和多峰边际分布；代价是实测算例约 8 天机时。

## 1. 摘要译述

作者提出名为 VI-MT 的变分推断框架，核心是 SVGD：通过粒子的并行优化高效近似模型后验，绕开传统 MCMC 的计算瓶颈。合成测试显示 VI-MT 能有效恢复合成模型、减弱「拖尾效应」（trailing effect，即异常体下方/侧方被拉出的假延伸），能近似多峰后验并给出定量不确定性。实测用于东北尾山火山 MT 数据，后验均值模型与确定性反演模型一致；火山口下约 2–6 km 深度成像出一个约 $5\ \Omega\cdot\mathrm{m}$、不确定性小的清晰低阻体，推测为浅部岩浆房。作者结论：SVGD 能高效求解三维 MT 贝叶斯反演并提供可靠的模型不确定性。

注意摘要里「可靠」二字是作者主张，其证据强度在第 9 节批判分析中再评估。

## 2. 引言译述：问题从哪来

MT 用地表天然电磁场成像地下电阻率，已用于火山、地热、断层带、岩石圈研究。主流反演是确定性的：Occam 方法或共轭梯度法，靠正则化（如平滑约束）稳定解。正则化的代价是：解被先验式的平滑假设塑形，却无法直接量化不确定性——你不知道某个异常是数据要求的，还是平滑项「画」出来的。

概率（贝叶斯）反演把先验信息与似然函数组合成后验分布，天然带不确定性。代表方法 MCMC 能生成精确的后验样本，已成功用于一维、二维 MT；但三维 MT 中 MCMC 计算量过大，无法用于实测数据。现有妥协是粗网格离散 + 分层参数化，严重牺牲模型分辨率，拿不到高分辨率电阻率模型。

变分推断（VI）是另一条路：把「采样」换成「优化」，用参数化分布去逼近后验，已用于地震层析。但常见 VI 假设后验是单峰高斯，引入变分族偏差，抓不住多峰和重尾。改进包括 boosting VI 和粒子型方法（SVGD 及其随机变体 sSVGD），能表示复杂非高斯后验。SVGD 的卖点作者列了四条：非参数粒子优化 + 梯度引导的输运、不预设高斯族；与已有伴随求解器即插即用；粒子间天然可并行；适合恢复断层、空洞这类尖锐的空间局域结构。

电磁领域已有先例：Wu 等把归一化流 VI 用于一维分层电磁反演；Liu 等把 VI 与变分自编码器结合做三维 MT 重参数化反演，但为稳定性加了梯度平滑和正则化，不确定性估计只是定性的、且对正则化参数敏感。作者的定位因此是：做一个不依赖平滑正则化、能较准确估计不确定性的三维 MT 变分反演。路线：先讲 SVGD 如何嵌入三维 MT，再合成验证，最后尾山实测。

## 3. 方法：公式逐式推导

### 3.1 符号表（先把每个符号钉死）

| 符号 | 含义 | 维度/单位 |
|---|---|---|
| $\boldsymbol{m}$ | 模型向量，本文取各网格的对数电阻率（合成测试用自然对数域） | $M$ 维，$M$ = 网格数；无量纲（对数） |
| $\boldsymbol{d}_{\mathrm{obs}}$ | 观测数据向量（阻抗分量，或视电阻率+相位） | $N_d$ 维，单位随数据类型 |
| $f(\boldsymbol{m})$ | MT 正演算子：给定电阻率模型算地表响应 | $\mathbb{R}^M \to \mathbb{R}^{N_d}$，非线性 |
| $\boldsymbol{C}_d$ | 数据噪声协方差矩阵，原文取 $\sigma^2\boldsymbol{I}$ 型对角阵 | $N_d \times N_d$ |
| $p(\boldsymbol{m})$ | 先验分布 | 密度，单位为模型体积的倒数 |
| $p(\boldsymbol{d}_{\mathrm{obs}}\mid\boldsymbol{m})$ | 似然函数 | 密度 |
| $\pi(\boldsymbol{m})=p(\boldsymbol{m}\mid\boldsymbol{d}_{\mathrm{obs}})$ | 后验分布（目标分布） | 密度 |
| $q(\boldsymbol{m})$ | 变分近似分布 | 密度 |
| $\{\boldsymbol{m}_i\}_{i=1}^{n}$ | $n$ 个粒子（原文 $n$ 为粒子数，实测/合成均取 50） | 每个 $\boldsymbol{m}_i\in\mathbb{R}^M$ |
| $k(\cdot,\cdot)$ | 核函数（原文用径向基函数 RBF 核） | 标量，无量纲 |
| $h$ | 核带宽 | 与模型距离同量纲（对数电阻率距离） |
| $\eta_l$ | 第 $l$ 次迭代步长 | 无量纲缩放 |
| $\boldsymbol{\theta}$ | 无约束变换空间变量（式 (13)） | $M$ 维，无量纲 |
| $a_i,b_i$ | 第 $i$ 个参数的下/上界 | 与 $m_i$ 同单位 |

维度感先行：合成测试反演网格 $21\times28\times13=7644$ 个网格，即 $M=7644$；尾山网格 $39\times45\times44=77220$（含 6 层扩展层）。而粒子只有 $n=50$ 个。记住这个悬殊比例 $n\ll M$，它是理解全篇方法成败的关键。

### 3.2 正演与似然：式 (1)、(2)

MT 正演的物理是频率域扩散型 Maxwell 方程：给定三维电导率分布 $\sigma(\boldsymbol{r})=1/\rho(\boldsymbol{r})$ 和角频率 $\omega$，解

$$\nabla\times\nabla\times\boldsymbol{E} + \mathrm{i}\omega\mu_0\sigma\boldsymbol{E} = \boldsymbol{0}$$

（忽略位移电流；$\boldsymbol{E}$ 为电场，$\mu_0$ 为真空磁导率），再由地表电、磁场水平分量算阻抗张量 $\boldsymbol{Z}$，满足 $\boldsymbol{E}_h=\boldsymbol{Z}\boldsymbol{H}_h$，视电阻率与相位由 $\rho_a=|Z|^2/(\omega\mu_0)$、$\phi=\arg Z$ 导出。原文不展开正演方程，直接调用 ModEM 的正演与梯度功能，所以式 (1)、(2) 从统计层写起。

贝叶斯公式（原文式 (1)）：

$$\pi(\boldsymbol{m}) = p(\boldsymbol{m}\mid\boldsymbol{d}_{\mathrm{obs}}) = \frac{p(\boldsymbol{m})\,p(\boldsymbol{d}_{\mathrm{obs}}\mid\boldsymbol{m})}{p(\boldsymbol{d}_{\mathrm{obs}})} \tag{1}$$

读法：后验 $\propto$ 先验 $\times$ 似然。分母 $p(\boldsymbol{d}_{\mathrm{obs}})=\int p(\boldsymbol{m})p(\boldsymbol{d}_{\mathrm{obs}}\mid\boldsymbol{m})\,\mathrm{d}\boldsymbol{m}$ 是证据（归一化常数），要在 $M$ 维空间积分——这正是贝叶斯反演难算的根源：$M$ 上万时这个积分无法直接算，MCMC 和 VI 都是绕开它的策略。

假设数据残差服从高斯分布，似然（原文式 (2)）：

$$p(\boldsymbol{d}_{\mathrm{obs}}\mid\boldsymbol{m}) \propto \exp\left[-\frac{1}{2}\big(\boldsymbol{d}_{\mathrm{obs}}-f(\boldsymbol{m})\big)^{\top}\boldsymbol{C}_d^{-1}\big(\boldsymbol{d}_{\mathrm{obs}}-f(\boldsymbol{m})\big)\right] \tag{2}$$

逐符号拆：残差向量 $\boldsymbol{r}=\boldsymbol{d}_{\mathrm{obs}}-f(\boldsymbol{m})$，第 $s$ 个分量 $r_s$ 是第 $s$ 个数据（某台站、某频率、某分量）的观测减预测；$\boldsymbol{C}_d^{-1}$ 是精度矩阵，原文取对角阵，即假设各数据噪声独立，$\boldsymbol{C}_d=\mathrm{diag}(\sigma_1^2,\dots,\sigma_{N_d}^2)$。写成分量求和形式（先分量、后矩阵，是理解转置来源的正确顺序）：

$$\boldsymbol{r}^{\top}\boldsymbol{C}_d^{-1}\boldsymbol{r} = \sum_{s=1}^{N_d}\sum_{t=1}^{N_d} r_s\,(\boldsymbol{C}_d^{-1})_{st}\,r_t = \sum_{s=1}^{N_d}\frac{r_s^2}{\sigma_s^2}$$

第一步中 $s,t$ 都是哑指标（求和指标，换名不改变结果）；对角假设使非对角项为零，只剩第二步。转置 $\top$ 的作用就是把列向量 $\boldsymbol{r}$ 变成行向量，使「向量–矩阵–向量」乘出标量。指数里这一项就是加权残差平方和，记为 $\chi^2$；数据拟合优度 RMS $=\sqrt{\chi^2/N_d}$，RMS 约 1 表示拟合到噪声水平——后面所有 RMS 数字都按这个读。

取对数（后面 SVGD 只需要对数后验的梯度）：

$$\log p(\boldsymbol{d}_{\mathrm{obs}}\mid\boldsymbol{m}) = -\frac{1}{2}\chi^2(\boldsymbol{m}) + \text{常数}$$

### 3.3 为什么 MCMC 贵

MCMC（如 Metropolis-Hastings）构造一条马尔可夫链，提议新模型、按接受率决定去留，链的平稳分布即后验。贵在三处：(i) 每步提议都要一次三维正演（$M$ 上万、频率十几个，正演本身是大型稀疏线性方程组求解）；(ii) 高维空间里随机游走提议的接受率随维度恶化，要么步子小得爬不动，要么几乎全被拒绝，有效样本量增长极慢，需要的步数远超维度量级；(iii) 链是串行的，无法并行。原文引言的判断是：三维 MT 中 MCMC 成本高到不能用于实测，只能靠粗网格+分层参数化降维，代价是分辨率。SVGD 的对策是把「串行采样」换成「并行优化」：50 个粒子同时更新，每次迭代每个粒子做一次正演+梯度，粒子间可分到不同 CPU 核。

### 3.4 变分推断与 KL 散度：式 (3)–(6)

VI 的思想：找一个容易表示的分布 $q(\boldsymbol{m})$ 去逼近难算的后验 $\pi(\boldsymbol{m})$，用 KL 散度量「像不像」（原文式 (3)）：

$$\mathrm{KL}[q\,\|\,\pi] = \mathbb{E}_q[\log q(\boldsymbol{m})] - \mathbb{E}_q[\log p(\boldsymbol{m}\mid\boldsymbol{d}_{\mathrm{obs}})] \tag{3}$$

$\mathbb{E}_q[\cdot]$ 表示对 $q$ 求期望，即 $\int q(\boldsymbol{m})(\cdot)\,\mathrm{d}\boldsymbol{m}$。KL 非负、且仅当 $q=\pi$ 时为零；注意它不对称，$\mathrm{KL}[q\|\pi]\ne\mathrm{KL}[\pi\|q]$，VI 用的是前者（所谓「反向 KL」），其性格是宁可漏掉后验的某个峰（mode-seeking），也不把概率质量放到后验低密度区——这一点对多峰后验的表征有直接影响，后面数值例子会看到。

把式 (1) 代入，$\log p(\boldsymbol{m}\mid\boldsymbol{d}_{\mathrm{obs}})=\log p(\boldsymbol{m},\boldsymbol{d}_{\mathrm{obs}})-\log p(\boldsymbol{d}_{\mathrm{obs}})$，得原文式 (4)：

$$\mathrm{KL}[q\,\|\,\pi] = \mathbb{E}_q[\log q(\boldsymbol{m})] - \mathbb{E}_q[\log p(\boldsymbol{m},\boldsymbol{d}_{\mathrm{obs}})] + \log p(\boldsymbol{d}_{\mathrm{obs}}) \tag{4}$$

其中联合分布 $p(\boldsymbol{m},\boldsymbol{d}_{\mathrm{obs}})=p(\boldsymbol{m})p(\boldsymbol{d}_{\mathrm{obs}}\mid\boldsymbol{m})$ 完全可算（先验乘似然），难算的只有证据项 $\log p(\boldsymbol{d}_{\mathrm{obs}})$。移项定义证据下界 ELBO（原文式 (5)）：

$$\mathrm{ELBO}[q] = \log p(\boldsymbol{d}_{\mathrm{obs}}) - \mathrm{KL}[q\,\|\,\pi] = \mathbb{E}_q[\log p(\boldsymbol{m},\boldsymbol{d}_{\mathrm{obs}})] - \mathbb{E}_q[\log q(\boldsymbol{m})] \tag{5}$$

因为 $\log p(\boldsymbol{d}_{\mathrm{obs}})$ 对给定问题是常数、KL 非负，所以最大化 ELBO 等价于最小化 KL，且 ELBO 是证据的下界。最优变分分布（原文式 (6)）：

$$q^* = \arg\max_{q\in\mathcal{Q}}\ \mathrm{ELBO}[q] \tag{6}$$

$\mathcal{Q}$ 是变分族。传统 VI 把 $\mathcal{Q}$ 限定为高斯族（均值+协方差参数化），优化的是那几个参数，偏差来自族选错。SVGD 的不同在于：不预设 $\mathcal{Q}$，而是让 $q$ 本身沿着减小 KL 的方向「流动」——这就从参数优化变成了分布的输运问题。

### 3.5 输运视角与 Stein 恒等式：式 (7)–(10)

设当前近似为 $q$，对模型做一个小光滑变换（原文式 (7)）：

$$\boldsymbol{T}(\boldsymbol{m}_i) = \boldsymbol{m}_i + \varepsilon\boldsymbol{\phi}(\boldsymbol{m}_i) \tag{7}$$

$\boldsymbol{\phi}:\mathbb{R}^M\to\mathbb{R}^M$ 是扰动方向场（每个模型点一个 $M$ 维向量），$\varepsilon$ 是小量（步长量级）。变换后 $q$ 变成新分布 $q_{\boldsymbol{T}}$。问题：选什么 $\boldsymbol{\phi}$ 能让 $\mathrm{KL}[q_{\boldsymbol{T}}\|\pi]$ 下降最快？

原文式 (8) 给出 KL 对 $\varepsilon$ 的导数在 $\varepsilon=0$ 处的值：

$$\left.\nabla_{\varepsilon}\mathrm{KL}[q_{\boldsymbol{T}}\,\|\,\pi]\right|_{\varepsilon=0} = -\mathbb{E}_q\big[\mathrm{trace}\big(\mathcal{A}_p\boldsymbol{\phi}(\boldsymbol{m})\big)\big] \tag{8}$$

其中 $\mathcal{A}_p$ 是 Stein 算子（原文式 (9)）：

$$\mathcal{A}_p\boldsymbol{\phi}(\boldsymbol{m}) = \nabla_{\boldsymbol{m}}\log p(\boldsymbol{m}\mid\boldsymbol{d}_{\mathrm{obs}})\,\boldsymbol{\phi}(\boldsymbol{m})^{\top} + \nabla_{\boldsymbol{m}}\boldsymbol{\phi}(\boldsymbol{m}) \tag{9}$$

这里要拆维度：$\nabla_{\boldsymbol{m}}\log\pi$ 是 $M$ 维列向量（对数后验对每个模型参数的偏导），$\boldsymbol{\phi}^{\top}$ 是行向量，外积得 $M\times M$ 矩阵；$\nabla_{\boldsymbol{m}}\boldsymbol{\phi}$ 是 $\boldsymbol{\phi}$ 的 Jacobian 矩阵，$(\nabla\boldsymbol{\phi})_{ab}=\partial\phi_b/\partial m_a$（布局约定随文献而异，取迹后 $\mathrm{trace}(\nabla\boldsymbol{\phi})=\sum_a\partial\phi_a/\partial m_a=\nabla\cdot\boldsymbol{\phi}$，与布局无关）。取迹后式 (8) 的分量形式是：

$$\left.\frac{\mathrm{d}}{\mathrm{d}\varepsilon}\mathrm{KL}\right|_{0} = -\sum_{a=1}^{M}\mathbb{E}_q\left[\frac{\partial\log\pi}{\partial m_a}\phi_a(\boldsymbol{m}) + \frac{\partial\phi_a}{\partial m_a}\right]$$

$a$ 是哑指标（对 $M$ 个参数求和）。这一步为什么成立，靠的是 Stein 恒等式：对目标分布 $\pi$ 和任意光滑函数 $\boldsymbol{\phi}$（边界项消失时），

$$\mathbb{E}_{\pi}\big[\nabla\log\pi\cdot\boldsymbol{\phi} + \nabla\cdot\boldsymbol{\phi}\big] = 0$$

它来自对 $\int\pi\nabla\cdot\boldsymbol{\phi}$ 分部积分：$\int\pi\,\partial_a\phi_a = -\int\phi_a\,\partial_a\pi$（边界项为零），而 $\partial_a\pi=\pi\,\partial_a\log\pi$。Stein 恒等式的妙处：它只用 $\nabla\log\pi$（不需要归一化常数，即不需要证据 $p(\boldsymbol{d}_{\mathrm{obs}})$），就能刻画「分布是不是 $\pi$」——期望不为零就说明 $q\ne\pi$，其大小即核化 Stein 差异（KSD）的思想来源。式 (8) 本质上是把 KL 的一阶变化写成了 Stein 期望。

接下来在再生核 Hilbert 空间（RKHS）的单位球内选使 KL 下降最快的 $\boldsymbol{\phi}$，最优方向（原文式 (10)）为：

$$\boldsymbol{\phi}^*(\cdot) \propto \mathbb{E}_{\boldsymbol{m}'\sim q}\big[\mathcal{A}_p k(\boldsymbol{m}',\cdot)\big] \tag{10}$$

即把 Stein 算子作用在核函数 $k(\boldsymbol{m}',\cdot)$ 上再对 $q$ 取期望。直觉：核函数把「一个点的梯度信息」平滑地摊到邻域，$\boldsymbol{\phi}^*$ 是所有粒子贡献的核加权叠加。

### 3.6 SVGD 粒子更新：式 (11)，全文的心脏

把式 (10) 的期望用粒子平均近似，得到可计算的更新（原文式 (11)）：

$$\boldsymbol{m}_i^{l+1} = \boldsymbol{m}_i^{l} + \eta_l\,\boldsymbol{\phi}_{q_l,p}\big(\boldsymbol{m}_i^{l}\big)$$

$$\boldsymbol{\phi}_{q_l,p}(\boldsymbol{m}) = \frac{1}{n}\sum_{j=1}^{n}\left[k\big(\boldsymbol{m}_j^{l},\boldsymbol{m}\big)\,\nabla_{\boldsymbol{m}_j^{l}}\log p\big(\boldsymbol{m}_j^{l}\mid\boldsymbol{d}_{\mathrm{obs}}\big) + \nabla_{\boldsymbol{m}_j^{l}}k\big(\boldsymbol{m}_j^{l},\boldsymbol{m}\big)\right] \tag{11}$$

指标说明：$l$ 是迭代轮次（自由指标，标记当前步），$i$ 是被更新的粒子编号（自由指标），$j$ 是求和哑指标（遍历全部 $n$ 个粒子）。注意梯度是对 $\boldsymbol{m}_j$ 求的、核函数第一个变量也是 $\boldsymbol{m}_j$，而被更新点是 $\boldsymbol{m}=\boldsymbol{m}_i$。

两项的来源逐项拆：

**驱动项** $k(\boldsymbol{m}_j,\boldsymbol{m}_i)\nabla\log\pi(\boldsymbol{m}_j)$：每个粒子 $j$ 贡献一个「往高后验密度爬」的梯度方向，权重是它与粒子 $i$ 的核相似度。离 $i$ 近的粒子说话分量大，远的几乎不影响。$j=i$ 时 $k=1$（RBF 核自相似为 1），自身梯度权重最大。这一项单独存在时，粒子就是各自做梯度上升爬向后验峰——全部塌缩到峰点，不确定性消失。

**排斥项** $\nabla_{\boldsymbol{m}_j}k(\boldsymbol{m}_j,\boldsymbol{m}_i)$：核函数对第一个变量的梯度。对 RBF 核（式 (12)，下节）求导：

$$\nabla_{\boldsymbol{m}_j}k(\boldsymbol{m}_j,\boldsymbol{m}_i) = -\frac{\boldsymbol{m}_j-\boldsymbol{m}_i}{h^2}\,k(\boldsymbol{m}_j,\boldsymbol{m}_i) = \frac{\boldsymbol{m}_i-\boldsymbol{m}_j}{h^2}\,k(\boldsymbol{m}_j,\boldsymbol{m}_i)$$

方向是从 $\boldsymbol{m}_j$ 指向 $\boldsymbol{m}_i$ 的，即把粒子 $i$ 推离粒子 $j$；推力大小并不随距离单调变化：粒子重合时核梯度为零、推力为零，距离约等于带宽 $h$ 时推力最大，距离远大于 $h$ 后指数衰减（推导见文末补充条目 8）。这一项源自式 (9) 中 $\nabla\boldsymbol{\phi}$（散度）部分，物理上对应熵的扩张作用：它保证粒子群保持与后验相称的散布，不塌缩成一点。

两项平衡的结果：粒子群的经验分布 $\frac{1}{n}\sum_i\delta_{\boldsymbol{m}_i}$ 近似后验 $\pi$。原文还注明：他们假设 $\boldsymbol{m}$ 的先验为均匀分布，于是模型空间内 $\nabla\log\pi=\nabla\log p(\boldsymbol{d}_{\mathrm{obs}}\mid\boldsymbol{m})$，即只需似然梯度，可由 ModEM 现成功能算。均匀先验的「均匀」是在变换后的参数空间内理解的，边界由式 (13) 的上下界 $a_i,b_i$ 给定——这等于一个盒式先验，先验信息其实藏在界的选择里（第 9 节再谈）。

### 3.7 核函数与带宽：式 (12)

原文用径向基函数（RBF）核（原文式 (12)）：

$$k(\boldsymbol{m},\boldsymbol{m}') = \exp\left(-\frac{\|\boldsymbol{m}-\boldsymbol{m}'\|^2}{2h^2}\right) \tag{12}$$

$\|\boldsymbol{m}-\boldsymbol{m}'\|$ 是两个完整三维模型之间的欧氏距离（$M$ 维向量差的模）。带宽取 $h=\tilde{d}/\log n$，其中 $\tilde{d}$ 是全部粒子两两距离的中位数。原文给的理由：这样取使典型粒子满足 $\sum_j k(\boldsymbol{m}_i,\boldsymbol{m}_j)\approx n\exp(-\tilde{d}/h)\approx 1$ 量级（原文此处表述为使核加权得分项与相互作用项量级相当；但该量级账与式 (12) 的高斯核形式不一致，核对见文末补充条目 9）。带宽的直觉：$h$ 太小，粒子互不感知，排斥消失、各自塌缩；$h$ 太大，所有粒子被强耦合、梯度被过度平均，多峰结构被抹平。用中位数距离自适应定 $h$ 是 SVGD 文献的常用启发式（median heuristic），但它不是从后验结构导出的最优选择，敏感性分析原文未报告。

高维下的一个隐患：$M$ 上万时，粒子间距离由上万个网格的差异累积，距离分布高度集中（维度灾难），核权重对「哪个网格不同」几乎无分辨力。原文未讨论这一点。

### 3.8 对数后验梯度从哪来：Jacobian 与伴随法

式 (11) 需要每个粒子处的 $\nabla_{\boldsymbol{m}}\log\pi$。均匀先验下它等于似然梯度。由式 (2) 取对数求导，先写分量形式。设 $J_{sa}=\partial f_s/\partial m_a$ 为正演 Jacobian（$N_d\times M$ 矩阵，行=数据、列=模型参数；这是地球物理惯例布局，梯度向量 $\nabla_{\boldsymbol{m}}$ 为 $M$ 维列向量）：

$$\frac{\partial\log p(\boldsymbol{d}_{\mathrm{obs}}\mid\boldsymbol{m})}{\partial m_a} = \sum_{s=1}^{N_d}\frac{r_s}{\sigma_s^2}\,\frac{\partial f_s}{\partial m_a} = \sum_{s=1}^{N_d} J_{sa}\,\frac{r_s}{\sigma_s^2}$$

推导：$\log p=-\frac12\sum_s r_s^2/\sigma_s^2$，$r_s=d_s-f_s(\boldsymbol{m})$，$\partial r_s/\partial m_a=-J_{sa}$，链式法则给出 $\partial\log p/\partial m_a=-\sum_s (r_s/\sigma_s^2)(-J_{sa})$，负负得正。$s$ 是哑指标，$a$ 是自由指标。写回矩阵形式：

$$\nabla_{\boldsymbol{m}}\log p(\boldsymbol{d}_{\mathrm{obs}}\mid\boldsymbol{m}) = \boldsymbol{J}^{\top}\boldsymbol{C}_d^{-1}\boldsymbol{r}$$

转置 $\boldsymbol{J}^{\top}$ 的来源一目了然：分量式中 $J_{sa}$ 与向量分量 $(\boldsymbol{C}_d^{-1}\boldsymbol{r})_s$ 对第一个指标 $s$ 收缩，剩自由指标 $a$，这正是 $\boldsymbol{J}^{\top}$ 乘向量的定义。维度核对：$\boldsymbol{J}^{\top}$ 是 $M\times N_d$，$\boldsymbol{C}_d^{-1}\boldsymbol{r}$ 是 $N_d$ 维，结果 $M$ 维，与 $\nabla_{\boldsymbol{m}}$ 一致。

计算上绝不能显式构造 $\boldsymbol{J}$（$N_d\times M$，尾山算例 $M\approx7.7$ 万）。伴随法（adjoint method）的做法：正演解一次场 $\boldsymbol{E}$，再以加权残差为源解一次伴随方程，两次求解的内积即给出全部 $M$ 个偏导。ModEM 内置此功能，原文把 ModEM 的正演与梯度函数嵌入 SVGD 框架（基于开源 VIP 包）。所以每个粒子每次迭代的成本约等于一次正演+一次伴随求解，与确定性反演一次迭代同量级；总成本 = 粒子数 $\times$ 迭代数 $\times$ 单次成本，靠粒子并行摊到多核上。

### 3.9 有界变换：式 (13)

电阻率必须为正、且应在物理合理区间内。原文把参数 $\boldsymbol{m}$ 变换到无约束空间 $\boldsymbol{\theta}=G(\boldsymbol{m})$（原文式 (13)）：

$$\theta_i = G(m_i) = \log(m_i-a_i) - \log(b_i-m_i),\qquad m_i = G^{-1}(\theta_i) = a_i + \frac{b_i-a_i}{1+\exp(-\theta_i)} \tag{13}$$

这是 logit 型变换：$m_i\to a_i^+$ 时 $\theta_i\to-\infty$，$m_i\to b_i^-$ 时 $\theta_i\to+\infty$，区间 $(a_i,b_i)$ 被拉满整个实轴，SVGD 在 $\boldsymbol{\theta}$ 空间自由移动而 $m_i$ 永不越界。梯度经链式法则传播：$\partial\log\pi/\partial\theta_i=(\partial\log\pi/\partial m_i)(\mathrm{d}m_i/\mathrm{d}\theta_i)$，其中 $\mathrm{d}m_i/\mathrm{d}\theta_i=(m_i-a_i)(b_i-m_i)/(b_i-a_i)$（对反函数求导可验）。注意这个因子在边界附近趋于零——粒子靠近上下界时梯度被自动压小，这是软边界的代价：后验若真贴着边界，近似会被扭曲。界的取法：合成测试取包含真值的区间；实测按前人研究选定。具体数值原文正文未报告（图 9 以白线标出采样范围）。

### 3.10 从粒子群读出结果：均值、众数、标准差

迭代结束后，$n$ 个粒子即后验的样本近似。逐网格（第 $a$ 个参数）统计：

$$\bar{m}_a = \frac{1}{n}\sum_{i=1}^{n} m_{i,a},\qquad s_a = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}\big(m_{i,a}-\bar{m}_a\big)^2}$$

$\bar{m}_a$ 拼成后验均值模型，$s_a$ 拼成标准差图（原文在对数电阻率域报告）。边际分布用核密度估计（KDE）由 50 个粒子值平滑画出，后验众数取边际密度峰值处电阻率。分位数/置信区间同理由粒子经验分布读出（如原文图 9 的 95% 置信区间、均值 $\pm2\sigma$ 界）。要清醒：50 个粒子估标准差尚可，估 95% 分位数则很粗（尾部只有约 1–2 个粒子支撑），KDE 的平滑还会掩盖这种粗糙。

### 3.11 工作流小结

原文三步：(1) 高斯随机采样生成初始粒子，ModEM 正演算响应；(2) ModEM 算对数似然梯度，参数与梯度变换到无约束空间；(3) 算 SVGD 更新方向、移动粒子、变回模型空间，迭代至粒子群近似后验，再导出代表模型与不确定性。图 1 展示迭代 15、150、1500 次后的均值模型与标记网格的边际分布演化。


## 4. 数值小例子：50 个粒子在一维双峰后验上跑 SVGD

公式 (11) 的两项到底各干什么，用一个能手算对照的一维例子看最清楚。配套代码 `svgd_examples.py`（运行：`python3 svgd_examples.py`）构造目标分布

$$p(x) = \frac{1}{2}\mathcal{N}(x;\,-2,\,0.5^2) + \frac{1}{2}\mathcal{N}(x;\,2,\,0.8^2)$$

可把它想成某个网格 $\log_{10}$ 电阻率的边际后验：两个峰对应两种地质解释（低阻或高阻），峰宽对应各自的不确定性。解析真值：均值 $0$，标准差 $2.1083$（由混合分布矩公式 $\mathbb{E}[x]=\sum_k w_k\mu_k$、$\mathrm{Var}=\sum_k w_k(\sigma_k^2+\mu_k^2)-\mathbb{E}[x]^2$ 算出，代码中验证）。

对数梯度可解析求：$p'(x)/p(x)$ 是两个分量梯度按「责任度」$r_k=w_k\mathcal{N}_k/p$ 加权的平均，

$$\frac{\mathrm{d}\log p}{\mathrm{d}x} = \sum_{k=1}^{2} r_k(x)\left(-\frac{x-\mu_k}{\sigma_k^2}\right)$$

这与三维情形中「梯度由伴随法给出」对应：例子里梯度解析可得，论文里梯度靠 ModEM 算，这是唯一本质替换，其余更新公式 (11)、(12) 原样使用，带宽同样取 $h=\tilde{d}/\log n$。

设置：$n=50$ 个粒子（与论文相同），初始粒子抽自 $\mathcal{N}(0,2^2)$（类比先验散布），步长 $0.15$，迭代 300 次。代码实际输出：

- 初始粒子：均值 $+0.4475$，标准差 $2.2708$；
- SVGD（带排斥项）300 次后：均值 $+0.4039$，标准差 $2.0980$（真值 $2.1083$，很接近）；左峰 20 个粒子，均值 $-2.001$、峰内标准差 $0.506$（真值峰位 $-2$、峰宽 $0.5$）；右峰 30 个粒子，均值 $+2.007$、峰内标准差 $0.790$（真值 $2$、$0.8$）。即峰位、峰宽都被粒子群准确恢复。
- 去掉排斥项（只留驱动项）同样迭代：左峰峰内标准差塌缩到 $0.036$，右峰塌缩到 $0.124$——粒子几乎全挤到峰顶一点。这就是「只做梯度上升 = 只找最优模型、不确定性消失」的直观证明，排斥项正是把峰宽撑回真值的力。
- 迭代过程：第 10 次标准差 $2.2512$，第 50 次 $2.1754$，第 300 次 $2.0980$，单调收向真值。

但例子也暴露一个真实局限：左右峰粒子数是 20/30，而真权重是 50/50，所以总均值 $+0.40$ 偏离真值 $0$。原因：粒子在早期就被分到两个峰的吸引域，之后没有粒子跨越中间的低密度谷去纠正比例——SVGD 是确定性输运，不像 MCMC 那样靠随机跳跃在峰间交换质量。峰的**形状**恢复得好，峰的**相对权重**取决于初始分配。映射回论文：某网格边际后验出现双峰时，双峰的存在可信，但两峰概率比未必可信；这正是原文图 3(f)(g)、图 9(e) 多峰分布应有的读法。

与论文三维规模的映射与简化：例子维度 $M=1$、粒子 50，比例 $n\gg M$，是 SVGD 最舒服的 regime；论文 $M=7644$（合成）到约 $7.7$ 万（尾山），$n=50$，比例完全反过来。例子证明的是机制（驱动+排斥的平衡给出正确散布），不证明高维下 50 个粒子足够——那要靠第 9 节的讨论和论文自己的验证强度判断。

见文末配图：三联图依次为初始粒子、带排斥项的 SVGD 结果、去掉排斥项的塌缩结果，黑线为目标后验真值，直方图为 50 个粒子的分布，红刻度为粒子位置。

## 5. 合成测试译述

**模型设置**：背景电阻率 $100\ \Omega\cdot\mathrm{m}$，内嵌两个相邻块体——高阻块 $1000\ \Omega\cdot\mathrm{m}$、低阻块 $10\ \Omega\cdot\mathrm{m}$，沿东西向对称分布，宽 10 km、南北长 18 km，深度范围 0.25–3.25 km。正演在细网格 $124\times120\times85$ 上算，**反演在粗得多的 $21\times28\times13$ 网格上做**（正演/反演网格不同，避免「逆犯罪」，即用同一离散化生成又反演数据造成的虚假高精度）。数据为全阻抗张量，10 个频率、0.01–100 Hz；正演响应加 3% 高斯噪声模拟观测误差。反演在自然对数电阻率域进行，数据误差下限设为 $0.03\sqrt{Z_{xy}Z_{yx}}$，四个阻抗分量同用此下限。初始模型由高斯采样生成：均值 $\ln 100$，采样区间 $\ln 100\pm5$（宽到完全包住真值），标准差取区间总宽的 $1/6$（即常规 $\pm3\sigma$ 范围）。50 个粒子，迭代 3000 次得近似后验。

**代表模型的选择**：原文取逐网格后验众数（边际分布峰值处电阻率）为代表模型，而非更常见的后验均值，理由是众数模型数据拟合更好：RMS $=1.46$ 对均值模型的 $2.06$。与 ModEM 确定性结果 RMS $=1.25$ 比，VI-MT 拟合略差但可接受；作者解释为目标不同——ModEM 直接找单个最佳拟合模型，SVGD 目标是近似后验分布而非找最低拟合模型。补充材料给出选定台站的拟合曲线，两者总体相当。

**形态与不确定性**：VI-MT 结果拖尾效应减弱、结构更清晰，ModEM 模型更简单平滑。标准差图（对数域）显示高阻体标准差相对较小，作者推测与浅部高阻结构被数据较好约束有关。深度切片（500、2500、4250 m）显示两者恢复质量相当；4250 m 深处两者都有拖尾假象，归因于屏蔽效应（导电体下方结构 MT 分辨率差）。VI-MT 的不确定性幅度大于 Liu 等（2025）的结果，作者指出对方加了对数方差平滑约束（权重越大标准差越小），而平均场类变分近似本就倾向低估不确定性——言下之意是自己的不确定性更「诚实」，但这仍是定性论证，没有校准检验（如覆盖率统计）。

**边际后验的形态**：异常体上方背景区网格的后验准确收敛到真值 $100\ \Omega\cdot\mathrm{m}$ 但呈非高斯形态；部分分布多峰，作者归因于屏蔽效应；某些低阻网格后验呈单侧高斯状，作者明确说不是采样边界截断（边界足够宽），而是迭代还不够、分布尚未演化成高斯状。ModEM 与 VI-MT 都倾向低估导电体电阻率、高估高阻体电阻率（即异常幅度被夸大），这是原文如实报告的系统性偏差。

## 6. 尾山火山实测译述

**数据**：尾山位于东北五大连池火山群。用 Gao 等（2020）同一数据集：2014 年采集，火山口周围 99 个测点、点距约 1 km，每点连续记录 20 小时以上，频段 $3.4\times10^{-4}$–$320$ Hz。选火山锥附近 78 个测点做三维反演。用非对角分量视电阻率与相位（$xy$、$yx$），20 个频率，误差下限视电阻率 5%、相位 $2.86^\circ$（由阻抗误差换算）。反演前用一维 rho-plus 方法查数据一致性并剔除离群点。模型网格 $39\times45\times44$（含 6 层扩展层满足边界条件）。50 个粒子并行优化，1050 次迭代后取后验均值模型为结果（注意：实测用均值、合成用众数，口径不同，原文未解释为何切换）。RMS 从 3.25 降到 1.21；同网格 ModEM 58 次迭代 RMS $=1.08$，两者相近。

**结果**：两者都成像出浅部北西向低阻体（约 $5\ \Omega\cdot\mathrm{m}$），总体结构很像。差别：VI-MT 低阻体是单一块体，ModEM 呈某种分离形态；VI-MT 异常不如 ModEM 平滑，作者归因于 VI-MT 无显式正则化/平滑约束。四条剖面上，火山口下约 2–6 km 有显著低阻体，两侧为高阻区（约 $1000\ \Omega\cdot\mathrm{m}$）；15 km 深处有约 $20\ \Omega\cdot\mathrm{m}$ 低阻带，与前人一致。浅部导电异常总体范围两者相当，但核心区（$<3\ \Omega\cdot\mathrm{m}$）VI-MT 均值模型中较小，作者归因于 MT 反演固有多解性。标准差浅部总体较低，但浅部导电异常核心区标准差相对周围偏高。深部 ModEM 低阻体范围大于 VI-MT，作者给出两条原因：MT 灵敏度随深度指数衰减、深部分辨率固有降低；当前反演网格横向范围小、网格粗，进一步限制深部异常分辨。

**边际分布与标准化差异**：沿剖面垂向提取的边际分布显示，ModEM 结果大体落在边际分布 95% 置信区间内、紧贴均值趋势；约 4 km 深低阻异常处两者偏差较明显，该处后验非高斯、出现靠近 ModEM 值的次峰，提示该深度段存在多于一个合理解（局部多模态）。作者还定义标准化差异 $\mathrm{SD}=|\log_{10}\rho_{\mathrm{VI}}-\log_{10}\rho_{\mathrm{det}}|/\sigma$ 量化两模型差异相对不确定性的大小：$\mathrm{SD}<1$ 表示差异在后验标准差量级内，$\mathrm{SD}>3$ 表示超出 99.7% 置信区间。结果：大部分区域 $\mathrm{SD}<1$，少数局域 $\mathrm{SD}\approx2$，最显著的 $\mathrm{SD}>3$ 斑块对应剖面上的结构差异——ModEM 在该处恢复出更大、且有向上连通地表趋势的导电区，VI-MT 则显示约 4 km 深低阻体与近地表导电结构分离。作者的解释很克制：数据对「此处是否存在导电连通」分辨力有限，不同模型构型都能拟合数据主要特征；MT 对导电体整体几何比对内部连通细节更敏感。

**贴近实测条件的合成检验**：作者另做一个按真实台站分布与误差水平的合成测试：正演细网格 $120\times136\times86$，真模型为浅部导体+较大深部导体，加 3% 高斯噪声，反演配置与实测相同。VI-MT 1400 次迭代、ModEM 80 次迭代；补充材料图 S4 给出最终 RMS：ModEM 1.01、VI-MT 1.58，真模型块体电阻率 $1\ \Omega\cdot\mathrm{m}$。两者都不能准确恢复异常的真电阻率与几何，但大体再现浅/深导电结构分布格局；ModEM 更平滑、拟合更好，VI-MT 异常尺寸恢复较差、拟合较差，但抓住了浅深导体保持分离这一结构特征。ModEM 结果大体落在 VI-MT 均值 $\pm2\sigma$ 范围内。作者结论：在实测台站几何与噪声条件下，两种方法都能识别出与实测反演相似的异常分布格局。

## 7. 讨论译述

**计算成本**：每个粒子的正演与梯度独立分到 CPU 核上、用 ModEM 并行能力同步优化。合成测试（50 粒子 $\times$ 1500 次迭代——注意正文合成测试写的是 3000 次迭代，讨论此处写 1500 次，两处数字不一致，原文未说明）在 4 颗 CPU（256 逻辑核、用 100 核）的服务器上约需 1 天。网格加密会使参数维度与计算量急剧上升，必须在效率与分辨率间权衡，尾山反演因此用了较粗网格。尾山实测 50 粒子、1050 次迭代约 8 天。作者承认粒子数与迭代数远低于 SVGD 常规收敛要求，但认为后验仍提供了确定性反演没有的信息。

**初始化与先验的微妙之处**：无约束反演倾向收敛到更复杂的结构；小网格提高分辨率，但每格采样范围太宽会引发模型虚假振荡；SVGD 理论上需小步迭代逼近后验，而均匀半空间先验要求宽采样范围才收敛到真值，可能陷入局部极小、过早收敛。因此结构引导或初始化策略重要。文献背景：正则化能稳定二维 EM-MCMC，但会显著影响低灵敏度区的参数估计、使后验有偏；跨维 RJ-MCMC 靠数据推断参数化避开主观正则化；平滑罚范数会降低电导率对比度可分辨性。作者强调自己的做法：把确定性反演结果高斯平滑后**只用作初始化粒子群的参考模型**（在以它为中心的宽界内采样），没有作为显式先验项进入 SVGD 梯度，因此应视为初始化辅助而非形式先验；但粒子数与迭代有限时，这种初始化仍可能在一定程度上影响实际后验近似。补充材料图 S8 对比了有/无平滑初始模型的 800 次迭代结果。

**局限自陈**：计算仍较昂贵，需更高效的 VI 算法；仍受益于合理初始化以加速收敛、避免明显不合理的振荡模型；粒子与迭代有限时后验近似可能不完整。为与贝叶斯结果直接对比，确定性反演用了同一较粗网格，这不代表确定性反演的最佳实际用法（更细离散化通常更稳定、收敛更好）。数据选择沿用 Gao 等：对角分量受噪声影响强、拟合不可靠，只用非对角视电阻率与相位。

**地质解释**：尾山下 2–6 km 低阻异常（$<5\ \Omega\cdot\mathrm{m}$）解释为岩浆房，与环境噪声层析的浅部低速带（深度 $<7$ km、$V_S$ 降低 $>10\%$）空间吻合；中地壳导电带（约 $10\ \Omega\cdot\mathrm{m}$，8–15 km）与低速带（7–13 km）共同支持中地壳岩浆房、跨地壳岩浆系统框架。但作者也并列了替代解释：Sun 等基于区域低热流提出中地壳导体可能是盐水流体而非熔体。低阻体的「小不确定性」只说明电阻率数值在后验意义下稳定，不区分熔体与流体——成因判别靠的是与地震、热流的联合论证。

## 8. 结论译述

作者把 SVGD 引入三维 MT 贝叶斯反演（VI-MT），使大型三维 MT 反演能定量估计模型不确定性。合成模型验证了异常恢复与不确定性估计；尾山实测成像出火山口下 2–6 km、$<5\ \Omega\cdot\mathrm{m}$、低不确定性的低阻体，对应浅部岩浆房。作者认为该框架为评估模型不确定性、进而更好地估计流体/熔体含量提供了实用工具，未来将探索表达能力更强的变分方法以更好捕捉多峰后验。

## 9. 批判分析

**（1）粒子数远小于维度，后验近似的成色。** $n=50$ 个粒子要在 $M=7644$（合成）至约 $7.7$ 万（尾山）维空间里代表后验。50 个点张成的仿射子空间至多 49 维，后验在子空间之外的方向完全没有采样——逐网格标准差只是这 50 个样本在每个坐标上的散布，网格间相关结构（异常体整体平移、边界联动这类最关键的不确定性形态）基本无从表达。边际分布可以看，联合分布不能当真。数值例子里 $n\gg M$ 时峰宽恢复精确，不能外推到 $n\ll M$。

**（2）峰权重与多峰可信度。** 数值例子显示粒子跨峰交换缺失使峰权重由初始分配决定。论文中多峰边际（合成图 3(f)(g)、尾山图 9(e)）的双峰存在性是真信号（数据允许两种构型），但两峰相对概率、95% 区间尾部都只有极少粒子支撑，KDE 平滑会让图面显得比证据更光滑。

**（3）核带宽与高维距离集中。** $h=\tilde{d}/\log n$ 是启发式；$M$ 上万时粒子间欧氏距离由全模型差异累积，核权重几乎不区分「差在哪个网格」。带宽敏感性、步长 $\eta_l$ 的取法与调度，原文均未报告系统测试。这是复现与迁移到新工区时最先要自己补的实验。

**（4）先验藏在哪里。** 名义上均匀先验、无正则化，但三处隐含先验在起作用：式 (13) 的上下界 $a_i,b_i$（盒式先验，具体数值正文未报告）；平滑确定性模型初始化（作者诚实承认有限迭代下会影响近似）；粗网格离散化本身（网格尺度即空间先验）。「无正则化」应读作「无显式平滑罚项」，不是「无先验」。低灵敏度区（深部、导体下方）的后验主要由这三者决定，标准差图在这些区域更像先验宽度图而非数据约束图，解释时要分开看。

**（5）不确定性未校准。** 全文没有覆盖率检验（真值落在标称 95% 区间的频率是否约 95%）。合成测试中真值与后验的对照是逐网格图示的、定性的；异常幅度系统性偏差（导电体电阻率低估、高阻体高估）说明后验中心本身有偏，区间再宽也可能盖不住真值。作者对 Liu 等不确定性偏小的批评是方法论层面的，自己「可靠」的结论同样缺定量校准证据。RMS 对比也提示：VI-MT 代表模型拟合（合成 1.46、实测均值 1.21、贴实测合成 1.58）系统性差于 ModEM（1.25、1.08、1.01），这与「近似后验而非找最优」的定位一致，但也意味着粒子群尚未充分收敛到高似然区，或均值/众数拼成的模型本身不是任何粒子的真实模型（逐网格统计量拼图可能拼出数据并不支持的构型，均值模型 RMS 2.06 对众数 1.46 就是警示）。

**（6）计算成本的真实账。** 合成约 1 天（100 核）、尾山约 8 天，且是在粗网格、50 粒子、约千次迭代的「缩水」配置下。折算粒子-迭代数：合成 $50\times3000=15$ 万次正演+梯度，尾山 $50\times1050=5.25$ 万次。对单卡/单机用户不可行；它证明的是方法路线，不是可直接搬用的生产工具。原文未报告单次正演耗时与并行效率，成本外推需谨慎。

**（7）与你的工作的联系（不夸大）。** 贝叶斯学习线：这篇把你学过的后验、KL、ELBO 落到了真实三维 MT，式 (8)–(11) 是「变分推断从参数优化变分布输运」的完整一课，数值例子可自己改峰位/权重验证理解。玉龙线：你现在用 ModEM 做确定性反演，VI-MT 的启示不是立刻换工具（成本与实现都不允许），而是三条可迁移的纪律——(i) 交付模型时附带「哪里被数据约束、哪里靠先验/平滑」的说明，灵敏度或多次不同正则化/初始模型的散布是廉价替代；(ii) 异常连通性这类构型问题（尾山 $\mathrm{SD}>3$ 斑块、浅深导体是否相连）正是多解性最强处，应做构型假设检验而非只看一张切片；(iii) 若将来要做不确定性，先在粗网格、小粒子数下做校准检验（合成真值覆盖率），再谈地质结论。去噪线无直接关系，不硬凑。

**（8）值得追问作者的问题清单。** 步长与带宽如何选、敏感性如何？上下界具体数值？合成 3000 次与讨论 1500 次迭代口径为何不一致？实测为何用均值而合成用众数？50 个粒子估 95% 区间的不确定性本身有多大（换随机种子重复实验的散布）？这些原文未报告，恰是把方法用到自己数据前必须先答的。

## 10. 关键定量数字速查（均核对原文）

- 合成：背景 $100$、高阻块 $1000$、低阻块 $10\ \Omega\cdot\mathrm{m}$；块宽 10 km、长 18 km、深 0.25–3.25 km；正演网格 $124\times120\times85$，反演网格 $21\times28\times13$；全阻抗 10 频点 0.01–100 Hz，3% 高斯噪声，误差下限 $0.03\sqrt{Z_{xy}Z_{yx}}$；初始采样均值 $\ln100$、区间 $\pm5$、标准差为区间宽 $1/6$；50 粒子、3000 次迭代；RMS：VI-MT 众数 1.46、均值 2.06、ModEM 1.25。
- 尾山：99 测点（约 1 km 间距、单点 20 小时以上、$3.4\times10^{-4}$–$320$ Hz），用 78 点；非对角视电阻率+相位，20 频点，误差下限 5% 与 $2.86^\circ$；网格 $39\times45\times44$（含 6 层扩展层）；50 粒子、1050 次迭代，RMS 3.25→1.21；ModEM 58 次迭代 RMS 1.08；低阻体约 $5\ \Omega\cdot\mathrm{m}$（核心 $<3$）、深 2–6 km，两侧高阻约 $1000\ \Omega\cdot\mathrm{m}$，15 km 深约 $20\ \Omega\cdot\mathrm{m}$（讨论中中地壳导电带写约 $10\ \Omega\cdot\mathrm{m}$、8–15 km）；约 8 天机时。
- 贴实测合成：正演网格 $120\times136\times86$，3% 噪声，VI-MT 1400 次、ModEM 80 次迭代，RMS 1.58 对 1.01，真块体 $1\ \Omega\cdot\mathrm{m}$。
- 成本：合成（讨论口径 50 粒子 $\times$ 1500 次迭代）100 逻辑核约 1 天。
- 未报告：步长 $\eta_l$ 取值/调度、上下界 $a_i,b_i$ 具体数值、带宽敏感性、单次正演耗时、覆盖率校准、换种子重复性。

---

**配套文件**：代码 `svgd_examples.py`（`python3 svgd_examples.py` 运行，输出第 4 节全部数值并生成配图）；配图见文末（三联图：初始粒子 / 带排斥项 SVGD / 无排斥项塌缩，黑线为目标双峰后验）。

## 上传前补充（2026-12-27）：公式补桥与逻辑修正

> 本节为上传学习网站时对原精读稿的逐式审计补充：补符号定义、维度与量纲、推导跳步和逻辑链缺口，并修正个别表述。补充均为原理说明或示意验算，不冒充论文报告的做法或数值；标注「须核原文」处表示原稿未报告、复现前应回原文确认。与正文表述冲突处以本节为准。 SVGD 变分求导的密度变换证明、链式法则与两种散度对照见《深化补充稿》章文末补充。

### 条目 4：Jacobian 布局统一 + 式 (8)/(10) 记号展开

*对应正文：精读稿「### 3.5 输运视角与 Stein 恒等式：式 (7)–(10)」式 (9) 后的维度拆解段与式 (10)。*

> 布局约定（全站统一）：$(\nabla\boldsymbol{\phi})_{ab}=\frac{\partial\phi_a}{\partial m_b}$，行指标 $a$ 是输出分量、列指标 $b$ 是输入分量，与正演 Jacobian $J_{sa}=\partial f_s/\partial m_a$（行=输出、列=输入）同一约定。式 (9) 中 $\nabla_{\boldsymbol{m}}\log\pi$ 是 $M$ 维列向量、$\boldsymbol{\phi}^{\top}$ 是行向量，外积 $\nabla\log\pi\,\boldsymbol{\phi}^{\top}$ 是 $M\times M$ 矩阵，$\nabla\boldsymbol{\phi}$ 是 $\boldsymbol{\phi}$ 的 Jacobian 矩阵。取迹后 $\mathrm{tr}(\nabla\log\pi\,\boldsymbol{\phi}^{\top})=\sum_a\frac{\partial\log\pi}{\partial m_a}\phi_a=\nabla\log\pi\cdot\boldsymbol{\phi}$，$\mathrm{tr}(\nabla\boldsymbol{\phi})=\sum_a\frac{\partial\phi_a}{\partial m_a}=\nabla\cdot\boldsymbol{\phi}$，式 (8) 即
>
> $$\left.\frac{\mathrm{d}}{\mathrm{d}\varepsilon}\mathrm{KL}[q_{\boldsymbol{T}}\,\|\,\pi]\right|_{\varepsilon=0}=-\mathbb{E}_q\big[\nabla\log\pi(\boldsymbol{m})\cdot\boldsymbol{\phi}(\boldsymbol{m})+\nabla\cdot\boldsymbol{\phi}(\boldsymbol{m})\big].$$
>
> 式 (10) 的 $\boldsymbol{\phi}^*\propto\mathbb{E}_{\boldsymbol{m}'\sim q}[\mathcal{A}_p k(\boldsymbol{m}',\cdot)]$ 是速记：Stein 算子实际作用在「核函数乘单位向量」的向量场上，展开后最优速度场在任意点 $\boldsymbol{m}$ 的取值为
>
> $$\boldsymbol{\phi}^*(\boldsymbol{m})\propto\mathbb{E}_{\boldsymbol{m}'\sim q}\big[k(\boldsymbol{m}',\boldsymbol{m})\,\nabla_{\boldsymbol{m}'}\log\pi(\boldsymbol{m}')+\nabla_{\boldsymbol{m}'}k(\boldsymbol{m}',\boldsymbol{m})\big],$$
>
> 两个梯度都对第一个变量 $\boldsymbol{m}'$ 求。这一展开的推导（RKHS 再生性 + Cauchy–Schwarz）见深化补充稿第 4 节。

### 条目 8：排斥力大小的非单调性（修正「距离越近推力越强」）

*对应正文：精读稿「### 3.6 SVGD 粒子更新：式 (11)，全文的心脏」排斥项段；补充稿「### 5. 有限粒子：式 (11) 与矩阵形式」核梯度段与「### 7. 手算例子」末段。*

> 排斥项的大小需要单独看。单个粒子对的排斥向量为 $\frac{\boldsymbol{m}_i-\boldsymbol{m}_j}{h^2}k(\boldsymbol{m}_j,\boldsymbol{m}_i)$，其模长只依赖间距 $r=\lVert\boldsymbol{m}_i-\boldsymbol{m}_j\rVert$：
>
> $$\big\lVert\nabla_{\boldsymbol{m}_j}k(\boldsymbol{m}_j,\boldsymbol{m}_i)\big\rVert=\frac{r}{h^2}\exp\left(-\frac{r^2}{2h^2}\right).$$
>
> 这个函数在 $r=0$ 处为零，随 $r$ 增大先升后降，在 $r=h$ 处取最大值 $\frac{1}{h}e^{-1/2}\approx0.61/h$，$r\gg h$ 后指数衰减。所以「距离越近推力越强」只在 $r>h$ 的一侧成立；粒子已经靠得比带宽更近时，再靠近推力反而减弱，重合时严格为零。物理图像是：排斥力是一个以带宽 $h$ 为作用半径的「软球」势的梯度，球心处势最平、力为零。推论：两个初始位置完全重合的粒子，驱动项相同、互斥为零、受其他粒子的力也相同，在确定性更新下将永远重合——SVGD 没有随机扰动来打破这种对称性，初始化时粒子互不重合是必要条件（高斯随机初始化下重合概率为零，但近重合的粒子对分离得很慢）。

### 条目 9：带宽量级账与式 (12) 的一致性 + 距离的维度缩放

*对应正文：精读稿「### 3.7 核函数与带宽：式 (12)」；补充稿「### 5. 有限粒子：式 (11) 与矩阵形式」带宽段。*

> 带宽 $h=\tilde{d}/\log n$ 的量级账要按式 (12) 的高斯核算。间距恰为中位数 $\tilde{d}$ 的粒子对，核权重为
>
> $$k=\exp\left(-\frac{\tilde{d}^2}{2h^2}\right)=\exp\left(-\frac{(\log n)^2}{2}\right),$$
>
> 若 $\log$ 为自然对数，$n=50$ 时 $\log n\approx3.91$，$k\approx4.8\times10^{-4}$，即相距中位数距离的粒子对几乎不相互作用；真正相互作用的是间距在 $h$ 量级内的近邻对与自作用项（权重恒为 1）。所以这条启发式规则的实际含义是相互作用半径随粒子群整体尺度自适应，而不是让所有粒子对的权重求和恰好等于某个常数。$\tilde{d}$ 的定义（只取 $i<j$ 的无序粒子对）、$\log$ 的底、$h$ 是否随迭代每步重算，都会改变实际带宽，复现时须与原文及所用代码口径核对。
>
> 维度缩放提醒：$\lVert\boldsymbol{m}-\boldsymbol{m}'\rVert^2=\sum_{a=1}^{M}(m_a-m'_a)^2$ 是 $M$ 个网格差异的平方和。若每个网格的对数电阻率典型相差 $\delta$，则 $\lVert\boldsymbol{m}-\boldsymbol{m}'\rVert\approx\sqrt{M}\,\delta$，带宽 $h$ 也同乘 $\sqrt{M}$ 量级。因此 $h$ 不能直接与单网格的对数电阻率差比较；要比较应先除以 $\sqrt{M}$，即看逐网格均方根距离 $\lVert\boldsymbol{m}-\boldsymbol{m}'\rVert/\sqrt{M}$ 与 $h/\sqrt{M}$。这也是高维下核权重对「差异集中在少数网格还是摊在全模型」不敏感的来源：同样的 $\lVert\boldsymbol{m}-\boldsymbol{m}'\rVert$ 可以来自一个网格差很多，也可以来自上万个网格各差一点，核函数分不出来。

### 条目 10：logit 变换的 Jacobian 行列式 + 「均匀先验」在哪个空间均匀

*对应正文：精读稿「### 3.9 有界变换：式 (13)」与「### 3.6」均匀先验段；补充稿「### 6. MT 的 score、均匀先验与 logit 链式法则」。*

> **「均匀先验」必须指明在哪个变量上均匀。** 密度是相对于变量的，换变量就差一个 Jacobian 因子，所以下面三种说法是三个不同的先验，不能混用：
>
> | 先验说法 | $\boldsymbol{m}$ 空间的对数先验梯度 | 后果 |
> |---|---|---|
> | $\boldsymbol{m}$ 在盒 $(a_i,b_i)$ 内均匀 | $\nabla_{\boldsymbol{m}}\log p(\boldsymbol{m})=\boldsymbol{0}$（盒内） | 搬到 $\boldsymbol{\theta}$ 空间后目标密度 $\pi_{\boldsymbol{\theta}}(\boldsymbol{\theta})=\pi_{\boldsymbol{m}}(\boldsymbol{m}(\boldsymbol{\theta}))\left\lvert\det\frac{\mathrm{d}\boldsymbol{m}}{\mathrm{d}\boldsymbol{\theta}}\right\rvert$，score 多出 Jacobian 修正项 $\frac{\mathrm{d}}{\mathrm{d}\theta_i}\log\frac{\mathrm{d}m_i}{\mathrm{d}\theta_i}=1-2s_i$ |
> | $\boldsymbol{\theta}$ 均匀（整个 $\mathbb{R}^M$ 上，非正常先验） | $\frac{\partial\log p(\boldsymbol{m})}{\partial m_i}=\frac{2m_i-a_i-b_i}{(m_i-a_i)(b_i-m_i)}$ | 因为 $p(\boldsymbol{m})\propto\left\lvert\frac{\mathrm{d}\theta_i}{\mathrm{d}m_i}\right\rvert=\frac{b_i-a_i}{(m_i-a_i)(b_i-m_i)}$，等价于在 $\boldsymbol{m}$ 空间放了一个向边界发散的先验，粒子被推向上下界，与盒式均匀完全不同 |
> | 电阻率 $\rho=e^{m}$ 均匀（$\boldsymbol{m}$ 为自然对数电阻率时） | $\frac{\partial\log p(\boldsymbol{m})}{\partial m_i}=1$ | 因为 $p(\boldsymbol{m})=p(\rho)\left\lvert\frac{\mathrm{d}\rho}{\mathrm{d}m}\right\rvert\propto e^{m}$；与 $\boldsymbol{m}$ 均匀差一个常数梯度，系统性把后验推向高阻一侧 |
>
> 其中 logit 变换的 Jacobian 是对角阵，行列式为各分量导数的乘积：
>
> $$\det\frac{\mathrm{d}\boldsymbol{m}}{\mathrm{d}\boldsymbol{\theta}}=\prod_{i=1}^{M}\frac{(m_i-a_i)(b_i-m_i)}{b_i-a_i},\qquad \log\left\lvert\det\frac{\mathrm{d}\boldsymbol{m}}{\mathrm{d}\boldsymbol{\theta}}\right\rvert=\sum_{i=1}^{M}\log\frac{(m_i-a_i)(b_i-m_i)}{b_i-a_i}.$$
>
> 量纲提醒：$\boldsymbol{m}$ 取对数电阻率时，界 $a_i,b_i$ 也必须是对数域的界（如 $\ln\rho_{\min},\ln\rho_{\max}$），式 (13) 的 $\theta_i=\log(m_i-a_i)-\log(b_i-m_i)$ 中对数号内是同量纲量之差。原文采用哪一种均匀口径、score 是否含 Jacobian 修正项，正文未明说；这直接决定粒子群逼近的是哪个分布，读不确定性图与复现时都应先核对实现。

### 条目 11：伴随梯度的符号约定与有限差分自检

*对应正文：精读稿「### 3.8 对数后验梯度从哪来：Jacobian 与伴随法」；补充稿「### 6. MT 的 score、均匀先验与 logit 链式法则」首段。*

> **与确定性反演梯度的符号衔接。** 定义数据拟合目标 $\Phi(\boldsymbol{m})=\frac{1}{2}\boldsymbol{r}^{\top}\boldsymbol{C}_d^{-1}\boldsymbol{r}$（$\boldsymbol{r}=\boldsymbol{d}_{\mathrm{obs}}-f(\boldsymbol{m})$），则对数似然 $\log p(\boldsymbol{d}_{\mathrm{obs}}\mid\boldsymbol{m})=-\Phi(\boldsymbol{m})+$ 常数，于是
>
> $$\nabla_{\boldsymbol{m}}\log p(\boldsymbol{d}_{\mathrm{obs}}\mid\boldsymbol{m})=-\nabla_{\boldsymbol{m}}\Phi(\boldsymbol{m})=\boldsymbol{J}^{\top}\boldsymbol{C}_d^{-1}\boldsymbol{r}.$$
>
> 确定性反演软件（如 ModEM）给出的通常是 $\nabla\Phi$（拟合目标的梯度，下降方向用 $-\nabla\Phi$），而 SVGD 驱动项需要的是 score $-\nabla\Phi$：**接反符号，粒子会被推离高后验密度区**。若软件目标函数不带 $\frac{1}{2}$ 因子（即 $\chi^2=\boldsymbol{r}^{\top}\boldsymbol{C}_d^{-1}\boldsymbol{r}$），则 score $=-\frac{1}{2}\nabla\chi^2$，因子也要核对。接线后应做一次有限差分自检：任选一个网格 $a$ 与小量 $\delta$，
>
> $$\frac{\log p(\boldsymbol{d}_{\mathrm{obs}}\mid\boldsymbol{m}+\delta\boldsymbol{e}_a)-\log p(\boldsymbol{d}_{\mathrm{obs}}\mid\boldsymbol{m}-\delta\boldsymbol{e}_a)}{2\delta}\approx\big[\nabla_{\boldsymbol{m}}\log p(\boldsymbol{d}_{\mathrm{obs}}\mid\boldsymbol{m})\big]_a,$$
>
> 两边符号与量级都对上，才说明伴随梯度的符号、因子与数据加权都接对了。
>
> 前提声明：$\boldsymbol{J}^{\top}\boldsymbol{C}_d^{-1}\boldsymbol{r}$ 这一形式要求数据向量 $\boldsymbol{d}_{\mathrm{obs}}$ 是实向量——视电阻率+相位、或阻抗的实部与虚部堆叠成实向量时成立，$\boldsymbol{J}$ 相应地是实 Jacobian（行=实数据分量）。若直接以复阻抗为数据，公式须改用共轭转置与实部运算，不能把转置公式原样套到复数上；把复数据堆叠成实向量是最不易出错的做法。

### 条目 12：步长 $\eta_l$ 的量纲、缩放与同步更新

*对应正文：精读稿「### 3.1 符号表」$\eta_l$ 行与「### 3.6」式 (11)；补充稿「### 6. MT 的 score、均匀先验与 logit 链式法则」步长段。*

> **步长的量纲与缩放。** 速度场两项的量纲相同：score $\nabla\log\pi$ 是对数密度对 $\boldsymbol{m}$ 的导数，量纲 $1/[\boldsymbol{m}]$；核梯度 $\nabla_{\boldsymbol{m}_j}k$ 是无量纲核函数对 $\boldsymbol{m}$ 的导数，量纲也是 $1/[\boldsymbol{m}]$。更新 $\boldsymbol{m}_i\leftarrow\boldsymbol{m}_i+\eta_l\boldsymbol{\phi}(\boldsymbol{m}_i)$ 要求 $[\eta_l]\cdot[\boldsymbol{m}]^{-1}=[\boldsymbol{m}]$，即
>
> $$[\eta_l]=[\boldsymbol{m}]^2.$$
>
> $\boldsymbol{m}$ 取对数电阻率时 $[\boldsymbol{m}]$ 数值上无量纲，$\eta_l$ 看起来也无量纲，但缩放关系仍在：若参数换标度 $\boldsymbol{m}'=c\,\boldsymbol{m}$（如自然对数换常用对数，$c=1/\ln 10$），且带宽同步缩放 $h'=c\,h$，则 score 与核梯度都变为原来的 $1/c$，要走出同样的物理步长须 $\eta_l'=c^2\eta_l$。所以步长数值不能跨参数化直接搬用，比较不同实现的步长时先统一参数标度。另外注意总位移的维度效应：每网格移动 $\delta$ 时模型向量总位移 $\lVert\Delta\boldsymbol{m}\rVert\approx\sqrt{M}\,\delta$，步长是否过大应以 $\eta_l\lVert\boldsymbol{\phi}\rVert$ 相对带宽 $h$ 的大小来判断，而不是只看单网格移动量。
>
> **同步更新。** 式 (11) 中所有粒子的速度都用第 $l$ 步的旧位置 $\{\boldsymbol{m}_j^l\}$ 计算，然后同时移动到 $\{\boldsymbol{m}_i^{l+1}\}$；矩阵形式 $\boldsymbol{X}\leftarrow\boldsymbol{X}+\eta_l\boldsymbol{\Phi}$ 正是这一同步更新。若实现成逐粒子顺序更新（更新完粒子 1 立刻用新位置算粒子 2 的速度），得到的是另一个算法，排斥项的对称性被破坏，结果依赖粒子编号顺序。原文步长 $\eta_l$ 的数值与调度未报告，以上只给量纲与缩放关系，不代填数值。

## 附：可运行代码

svgd_examples.py：一维双峰后验 SVGD 粒子迭代与无排斥项塌缩对比，运行 python3 svgd_examples.py。完整脚本也可下载：[svgd_examples.py](../examples/svgd_examples.py)。

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SVGD 一维双峰后验数值例子（配合精读稿 01-ggag353）

目标分布（可理解为某个网格 log10 电阻率的边际后验，两个峰 = 两种解释）：
    p(x) = 0.5 * N(x; -2, 0.5^2) + 0.5 * N(x; +2, 0.8^2)
用 N=50 个粒子、RBF 核、带宽 h = median(两两距离)/log(N) 做 SVGD 迭代，
并与“去掉排斥项”的版本对比，展示排斥项防塌缩的作用。

运行: python3 svgd_examples.py
输出: 打印数值结果，并生成 ../assets/svgd-particles.svg
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20261224)  # 固定种子，保证可复现

# ---------- 目标分布：双峰混合高斯 ----------
W = np.array([0.5, 0.5])        # 混合权重
MU = np.array([-2.0, 2.0])      # 两个峰的位置
SD = np.array([0.5, 0.8])       # 两个峰的标准差

def logp_and_grad(x):
    """返回 log p(x) 与 d/dx log p(x)。x 为一维数组。
    推导: p = sum_k w_k N_k,  p'/p = [sum_k w_k N_k * (-(x-mu_k)/sd_k^2)] / p
    即梯度是各分量梯度按“责任度” r_k = w_k N_k / p 加权的平均。"""
    # comp[k, i] = w_k * N(x_i; mu_k, sd_k)
    comp = np.stack([
        W[k] / (SD[k] * np.sqrt(2 * np.pi)) *
        np.exp(-0.5 * ((x - MU[k]) / SD[k]) ** 2) for k in range(2)
    ])
    p = comp.sum(axis=0)
    resp = comp / p                       # 责任度，形状 (2, N)
    grad = np.sum(resp * (-(x[None, :] - MU[:, None]) / SD[:, None] ** 2), axis=0)
    return np.log(p), grad

def true_pdf(x):
    return sum(W[k] / (SD[k] * np.sqrt(2 * np.pi)) *
               np.exp(-0.5 * ((x - MU[k]) / SD[k]) ** 2) for k in range(2))

# 真实均值/方差（解析）: E[x]=sum w mu; Var = sum w(sd^2+mu^2) - E[x]^2
true_mean = float(np.sum(W * MU))
true_var = float(np.sum(W * (SD**2 + MU**2)) - true_mean**2)
print(f"目标分布解析真值: mean={true_mean:.4f}, std={np.sqrt(true_var):.4f}")

# ---------- SVGD 更新 ----------
def svgd(x0, n_iter=300, step=0.15, repulsion=True):
    """x0: (N,) 初始粒子。返回 (最终粒子, 历史快照字典)。
    更新: phi(x_i) = (1/N) sum_j [ k(x_j,x_i) * grad log p(x_j)
                                  + d/dx_j k(x_j,x_i) ]
    RBF 核 k(a,b)=exp(-(a-b)^2/(2h^2))，对第一个变量求导:
          d/da k(a,b) = -(a-b)/h^2 * k(a,b)
    带宽 h = median(两两距离)/log(N)（论文 eq.12 后的取法）。"""
    x = x0.copy()
    N = len(x)
    hist = {0: x.copy()}
    for it in range(1, n_iter + 1):
        diff = x[:, None] - x[None, :]          # diff[j,i] = x_j - x_i
        dist = np.abs(diff)
        med = np.median(dist[dist > 0])
        h = med / np.log(N)
        K = np.exp(-diff**2 / (2 * h**2))       # K[j,i] = k(x_j, x_i)
        _, g = logp_and_grad(x)                 # g[j] = grad log p(x_j)
        drive = (K * g[:, None]).mean(axis=0)   # 驱动项，对 j 求平均
        repel = (-(diff) / h**2 * K).mean(axis=0) if repulsion else 0.0
        x = x + step * (drive + repel)
        if it in (10, 50, 300):
            hist[it] = x.copy()
    return x, hist

N = 50
x_init = rng.normal(0.0, 2.0, size=N)           # 初始粒子 ~ N(0, 2^2)，类比先验散布
x_svgd, hist = svgd(x_init, repulsion=True)
x_norep, _ = svgd(x_init, repulsion=False)

def report(name, x):
    left = x[x < 0]; right = x[x >= 0]
    print(f"{name}: mean={x.mean():+.4f}, std={x.std(ddof=1):.4f}, "
          f"左峰粒子数={len(left)} (均值{left.mean():+.3f}, 标准差{left.std(ddof=1):.3f}), "
          f"右峰粒子数={len(right)} (均值{right.mean():+.3f}, 标准差{right.std(ddof=1):.3f})")

print(f"初始粒子: mean={x_init.mean():+.4f}, std={x_init.std(ddof=1):.4f}")
report("SVGD(带排斥) ", x_svgd)
report("无排斥项    ", x_norep)
for it in (10, 50, 300):
    x = hist[it]
    print(f"  第{it:3d}次迭代: mean={x.mean():+.4f}, std={x.std(ddof=1):.4f}, "
          f"左峰粒子数={int(np.sum(x<0))}")

# ---------- 配图 ----------
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
xs = np.linspace(-5, 5, 600)
for ax, (title, x) in zip(axes, [
        ("initial particles", x_init),
        ("SVGD with repulsion", x_svgd),
        ("no repulsion (collapse)", x_norep)]):
    ax.plot(xs, true_pdf(xs), "k-", lw=1.6, label="target posterior")
    ax.hist(x, bins=18, range=(-5, 5), density=True,
            color="#4C72B0", alpha=0.55, label="particles (N=50)")
    ax.plot(x, np.full_like(x, -0.012), "|", color="#C44E52", ms=10)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x  (e.g. log10 resistivity of one cell)")
    ax.set_xlim(-5, 5); ax.grid(alpha=0.3)
axes[0].set_ylabel("density")
axes[0].legend(fontsize=8)
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "assets", "svgd-particles.svg")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, format="svg")
print("figure saved:", os.path.normpath(out))
```

![SVGD 粒子从初始散布移动到双峰后验；去掉排斥项则粒子塌缩到峰顶（代码生成）](../assets/svgd-particles.svg)
