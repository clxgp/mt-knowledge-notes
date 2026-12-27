# 深化补充稿：SVGD 变分求导与粒子更新 + 阳高权重公式与交叉梯度物理含义

本稿是 2026-12-24 四篇精读稿中两篇方法论文的深化补充。第一部分把 SVGD 变分过程中的求导与粒子更新公式逐步推完；第二部分逐个追问阳高联合反演每个权重公式的来源，并讲清交叉梯度只对齐边界方向、不绑物性数值的物理本质。记号与各自精读稿一致，公式编号指原文。

## 第一部分 SVGD：变分求导与粒子更新

本稿是精读稿《基于 Stein 变分梯度下降的三维大地电磁贝叶斯反演》的深化补充，只补两件事：**变分过程中每一步求导到底怎么算**，以及**粒子更新公式 (11) 是怎么一步步推出来的**。记号与精读稿 3.1 节符号表一致：$\boldsymbol{m}\in\mathbb{R}^M$ 是模型向量（$M$ 个网格的对数电阻率），$\pi(\boldsymbol{m})=p(\boldsymbol{m}\mid\boldsymbol{d}_{\mathrm{obs}})$ 是后验（目标分布），$q$ 是变分近似，$\{\boldsymbol{m}_i\}_{i=1}^n$ 是 $n$ 个粒子（原文 $n=50$），$k$ 是核函数，$h$ 是带宽，$\eta_l$ 是第 $l$ 步步长。公式编号 (3)–(13) 指原文。

先澄清一个名字误会，后面还会再提：**SVGD 的粒子不是粒子群优化（PSO）的粒子**。PSO 里每个粒子有速度、记着自己的历史最优位置、还被全局最优位置吸引，带随机系数；SVGD 里三者皆无。SVGD 的粒子是一组**确定性相互作用的样本点**：每一步所有粒子按同一条确定性规则（式 (11)）同时移动，移动方向由后验梯度和粒子间核相互作用决定，没有随机数。它的数学身份是「分布的输运」：粒子群的经验分布 $\frac{1}{n}\sum_i\delta_{\boldsymbol{m}_i}$（$\delta$ 是集中在一点的点质量）被一步步推向后验 $\pi$。把粒子想成流体里的示踪点、$\boldsymbol{\phi}$ 是速度场，比想成鸟群更准确。

### 1. 出发点：反向 KL 与 ELBO（简要回顾）

变分推断要找 $q$ 逼近 $\pi$，距离用 KL 散度量（原文式 (3)）：

$$\mathrm{KL}[q\,\|\,\pi]=\int q(\boldsymbol{m})\log\frac{q(\boldsymbol{m})}{\pi(\boldsymbol{m})}\,\mathrm{d}\boldsymbol{m}=\mathbb{E}_q[\log q(\boldsymbol{m})]-\mathbb{E}_q[\log\pi(\boldsymbol{m})] \tag{3}$$

为什么用这个方向（所谓反向 KL），而不是 $\mathrm{KL}[\pi\|q]=\int\pi\log\frac{\pi}{q}$？两个原因。一是可算性：反向 KL 的期望是对 $q$ 取的，$q$ 是我们自己选的、能采样的；正向 KL 的期望是对 $\pi$ 取的，而 $\pi$ 正是我们算不出来的东西。二是性格不同：反向 KL 里被积函数带 $\log\frac{q}{\pi}$，若 $q$ 在 $\pi$ 几乎为零的地方放了质量，$\log\frac{q}{\pi}$ 很大、惩罚很重，所以 $q$ 宁可漏掉 $\pi$ 的一个峰，也不往低密度区放质量（mode-seeking，寻峰性）；正向 KL 则惩罚 $q$ 在 $\pi$ 有质量处为零，逼 $q$ 把所有峰都盖住（mass-covering）。SVGD 用反向 KL，但靠粒子加排斥项撑住散布，部分抵消了寻峰性带来的塌缩——不过峰间权重不准的问题仍在，精读稿的双峰例子已经演示过。

把 $\pi(\boldsymbol{m})=p(\boldsymbol{m},\boldsymbol{d}_{\mathrm{obs}})/p(\boldsymbol{d}_{\mathrm{obs}})$ 代入式 (3)，难算的证据 $p(\boldsymbol{d}_{\mathrm{obs}})$ 只以常数 $\log p(\boldsymbol{d}_{\mathrm{obs}})$ 出现，移项得 ELBO（原文式 (4)–(6)，精读稿 3.4 节已推）：

$$\mathrm{ELBO}[q]=\mathbb{E}_q[\log p(\boldsymbol{m},\boldsymbol{d}_{\mathrm{obs}})]-\mathbb{E}_q[\log q(\boldsymbol{m})]=\log p(\boldsymbol{d}_{\mathrm{obs}})-\mathrm{KL}[q\,\|\,\pi]$$

$\log p(\boldsymbol{d}_{\mathrm{obs}})$ 对给定问题是常数，所以最大化 ELBO 与最小化 KL 是同一件事。本稿的问题更具体：**不预设 $q$ 的参数形式时，怎么让 $q$ 本身沿着 KL 下降的方向动？** 答案是给 $q$ 的样本点一个速度场，算 KL 对移动量的导数，再选下降最快的速度场。下面三节就是这条链：密度怎么变（第 2 节）→ KL 导数怎么算（第 3 节）→ 最优速度场怎么选（第 4 节）。

### 2. 变换下密度怎么变：换元与 $\log\det$ 展开

设当前近似为 $q$，对模型空间做一个小光滑变换（原文式 (7)）：

$$\boldsymbol{T}(\boldsymbol{m})=\boldsymbol{m}+\varepsilon\boldsymbol{\phi}(\boldsymbol{m}) \tag{7}$$

$\boldsymbol{\phi}:\mathbb{R}^M\to\mathbb{R}^M$ 是速度场（空间每点一个 $M$ 维向量），$\varepsilon$ 是小量。直觉：每个样本点 $\boldsymbol{m}$ 沿 $\boldsymbol{\phi}(\boldsymbol{m})$ 挪一小步 $\varepsilon\boldsymbol{\phi}$，整团分布随之变形，变成新分布 $q_{\boldsymbol{T}}$。要算新分布的密度，先约定 Jacobian 的布局：本稿取 $(\nabla\boldsymbol{\phi})_{ab}=\partial\phi_a/\partial m_b$，即行指标 $a$ 是输出分量、列指标 $b$ 是输入分量（精读稿 3.5 节用的是转置约定；两者迹相同、行列式相同，下面只用到迹和行列式，所以结论不受影响——这正是先把约定说清的意义）。

变换 $\boldsymbol{T}$ 的 Jacobian 矩阵是 $\boldsymbol{I}+\varepsilon\nabla\boldsymbol{\phi}(\boldsymbol{m})$（$\boldsymbol{I}$ 是 $M\times M$ 单位阵）。概率质量守恒说：小体积元 $\mathrm{d}\boldsymbol{m}$ 处的质量 $q(\boldsymbol{m})\,\mathrm{d}\boldsymbol{m}$，搬到 $\boldsymbol{y}=\boldsymbol{T}(\boldsymbol{m})$ 后体积变成 $|\det(\boldsymbol{I}+\varepsilon\nabla\boldsymbol{\phi})|\,\mathrm{d}\boldsymbol{m}$，质量不变，所以新密度被体积膨胀因子稀释：

$$q_{\boldsymbol{T}}(\boldsymbol{T}(\boldsymbol{m}))=\frac{q(\boldsymbol{m})}{\big|\det\big(\boldsymbol{I}+\varepsilon\nabla\boldsymbol{\phi}(\boldsymbol{m})\big)\big|}$$

一维时这就是熟悉的换元公式 $q_T(T(m))=q(m)/|T'(m)|$，行列式是导数在多维的推广（体积缩放因子）。$\varepsilon$ 足够小时行列式为正，绝对值可去。

接下来要展开 $\log\det(\boldsymbol{I}+\varepsilon\boldsymbol{A})$，其中 $\boldsymbol{A}=\nabla\boldsymbol{\phi}(\boldsymbol{m})$ 是任意 $M\times M$ 矩阵。工具是恒等式 $\log\det=\mathrm{tr}\log$（行列式是特征值之积，取对数变特征值对数之和，即矩阵对数的迹），再对矩阵对数用标量级数 $\log(1+t)=t-\frac{t^2}{2}+\cdots$：

$$\log\det(\boldsymbol{I}+\varepsilon\boldsymbol{A})=\mathrm{tr}\big[\log(\boldsymbol{I}+\varepsilon\boldsymbol{A})\big]=\mathrm{tr}\left[\varepsilon\boldsymbol{A}-\frac{\varepsilon^2}{2}\boldsymbol{A}^2+O(\varepsilon^3)\right]=\varepsilon\,\mathrm{tr}\,\boldsymbol{A}+O(\varepsilon^2)$$

最后一步用了迹的线性。于是

$$\left.\frac{\mathrm{d}}{\mathrm{d}\varepsilon}\log\det\big(\boldsymbol{I}+\varepsilon\nabla\boldsymbol{\phi}\big)\right|_{\varepsilon=0}=\mathrm{tr}\,\nabla\boldsymbol{\phi}=\sum_{a=1}^{M}\frac{\partial\phi_a}{\partial m_a}=\nabla\cdot\boldsymbol{\phi}$$

$a$ 是哑指标（对 $M$ 个分量求和）。物理读法：$\nabla\cdot\boldsymbol{\phi}$ 是速度场的散度，度量流体在该点的膨胀率；分布被拉开（散度为正）时密度下降、熵增加。记住这一项，它就是排斥项的祖先。

### 3. KL 对 $\varepsilon$ 求导：逐步代数

现在算 $\mathrm{KL}[q_{\boldsymbol{T}}\|\pi]$ 对 $\varepsilon$ 的导数。先把 KL 写成对新变量 $\boldsymbol{y}$ 的积分，再换元 $\boldsymbol{y}=\boldsymbol{T}(\boldsymbol{m})$ 拉回旧变量。换元时 $\mathrm{d}\boldsymbol{y}=|\det(\boldsymbol{I}+\varepsilon\nabla\boldsymbol{\phi})|\,\mathrm{d}\boldsymbol{m}$，与密度公式里的分母恰好抵消——这是关键一步，抵消后积分权重变回旧分布 $q$：

$$\begin{aligned}
\mathrm{KL}[q_{\boldsymbol{T}}\,\|\,\pi]
&=\int q_{\boldsymbol{T}}(\boldsymbol{y})\log\frac{q_{\boldsymbol{T}}(\boldsymbol{y})}{\pi(\boldsymbol{y})}\,\mathrm{d}\boldsymbol{y} \\
&=\int q(\boldsymbol{m})\left[\log q(\boldsymbol{m})-\log\det\big(\boldsymbol{I}+\varepsilon\nabla\boldsymbol{\phi}(\boldsymbol{m})\big)-\log\pi\big(\boldsymbol{m}+\varepsilon\boldsymbol{\phi}(\boldsymbol{m})\big)\right]\mathrm{d}\boldsymbol{m} \\
&=\mathbb{E}_q[\log q(\boldsymbol{m})]-\mathbb{E}_q\big[\log\det\big(\boldsymbol{I}+\varepsilon\nabla\boldsymbol{\phi}(\boldsymbol{m})\big)\big]-\mathbb{E}_q\big[\log\pi\big(\boldsymbol{m}+\varepsilon\boldsymbol{\phi}(\boldsymbol{m})\big)\big]
\end{aligned}$$

三项逐项对 $\varepsilon$ 求导，在 $\varepsilon=0$ 处取值：

- 第一项与 $\varepsilon$ 无关，导数为零；
- 第二项用第 2 节的展开，导数是 $-\mathbb{E}_q[\nabla\cdot\boldsymbol{\phi}(\boldsymbol{m})]$；
- 第三项用链式法则：$\frac{\mathrm{d}}{\mathrm{d}\varepsilon}\log\pi(\boldsymbol{m}+\varepsilon\boldsymbol{\phi})=\sum_{a=1}^{M}\frac{\partial\log\pi}{\partial m_a}\phi_a=\nabla\log\pi(\boldsymbol{m})\cdot\boldsymbol{\phi}(\boldsymbol{m})$，分量形式里 $a$ 是哑指标、点积把梯度与速度对齐；带上前面的负号，导数是 $-\mathbb{E}_q[\nabla\log\pi\cdot\boldsymbol{\phi}]$。

合起来（原文式 (8) 的分量形式）：

$$\left.\frac{\mathrm{d}}{\mathrm{d}\varepsilon}\mathrm{KL}[q_{\boldsymbol{T}}\,\|\,\pi]\right|_{\varepsilon=0}=-\mathbb{E}_q\big[\nabla\log\pi(\boldsymbol{m})\cdot\boldsymbol{\phi}(\boldsymbol{m})+\nabla\cdot\boldsymbol{\phi}(\boldsymbol{m})\big]=-\sum_{a=1}^{M}\mathbb{E}_q\left[\frac{\partial\log\pi}{\partial m_a}\phi_a+\frac{\partial\phi_a}{\partial m_a}\right] \tag{8}$$

写成迹形式就是原文的 $-\mathbb{E}_q[\mathrm{trace}(\mathcal{A}_p\boldsymbol{\phi})]$，其中 Stein 算子 $\mathcal{A}_p\boldsymbol{\phi}=\nabla\log\pi\,\boldsymbol{\phi}^{\top}+\nabla\boldsymbol{\phi}$（式 (9)）：第一项外积的迹 $\mathrm{tr}(\nabla\log\pi\,\boldsymbol{\phi}^{\top})=\sum_a\frac{\partial\log\pi}{\partial m_a}\phi_a$（迹只取对角元 $a=b$，外积对角元正是两向量对应分量之积），第二项的迹是散度。迹在这里只是把 $M$ 个分量的贡献打包求和的记账工具。

两项的物理读法现在很清楚。$\nabla\log\pi\cdot\boldsymbol{\phi}$：速度与后验对数梯度同向时为正，KL 导数为负、KL 下降——即把样本往高后验密度处搬。$\nabla\cdot\boldsymbol{\phi}$：速度场膨胀时为正，KL 也下降——把分布摊开。事实上由 $\mathrm{KL}=-H(q_{\boldsymbol{T}})-\mathbb{E}_{q_{\boldsymbol{T}}}[\log\pi]$（$H$ 是熵）对照可知 $\left.\frac{\mathrm{d}}{\mathrm{d}\varepsilon}H(q_{\boldsymbol{T}})\right|_0=\mathbb{E}_q[\nabla\cdot\boldsymbol{\phi}]$：散度项就是熵的增长率。只往高密度搬会塌缩成一点（熵趋于负无穷、KL 反而爆炸），熵项负责撑开，两者平衡处正是后验本身的形状。

#### Stein 恒等式：为什么 $q=\pi$ 时导数为零

若 $q$ 已经等于 $\pi$，式 (8) 应对一切 $\boldsymbol{\phi}$ 为零。这就是 Stein 恒等式：对每个分量 $a$ 分部积分（设 $\phi_a\pi$ 在无穷远衰减得够快、边界项为零，这是使用条件）：

$$\mathbb{E}_\pi\left[\frac{\partial\phi_a}{\partial m_a}\right]=\int\pi\,\frac{\partial\phi_a}{\partial m_a}\,\mathrm{d}\boldsymbol{m}=-\int\phi_a\,\frac{\partial\pi}{\partial m_a}\,\mathrm{d}\boldsymbol{m}=-\mathbb{E}_\pi\left[\phi_a\,\frac{\partial\log\pi}{\partial m_a}\right]$$

最后一步用了 $\partial\pi/\partial m_a=\pi\,\partial\log\pi/\partial m_a$。对 $a$ 求和即 $\mathbb{E}_\pi[\nabla\log\pi\cdot\boldsymbol{\phi}+\nabla\cdot\boldsymbol{\phi}]=0$。妙处在于：全程只出现 $\nabla\log\pi$，归一化常数（证据 $p(\boldsymbol{d}_{\mathrm{obs}})$）在取对数求导时消失——这正是 SVGD 绕开证据积分的数学支点。反过来，若 $q\ne\pi$，总能找到 $\boldsymbol{\phi}$ 使式 (8) 的期望不为零；把这种差异在核空间里取上确界，就是核化 Stein 差异（KSD）度量分布距离的思想，SVGD 借的正是这套语言。

### 4. 在 RKHS 里选最优速度场：再生性与 Cauchy–Schwarz

式 (8) 说 KL 的下降速率是 $\boldsymbol{\phi}$ 的线性泛函：记 $L(\boldsymbol{\phi})=\mathbb{E}_q[\nabla\log\pi\cdot\boldsymbol{\phi}+\nabla\cdot\boldsymbol{\phi}]$，则导数 $=-L(\boldsymbol{\phi})$。想让 KL 降得最快，就要在某种「速度场大小」的约束下最大化 $L$。约束不能没有：$\boldsymbol{\phi}$ 放大 $c$ 倍，$L$ 也放大 $c$ 倍，等价于把 $\varepsilon$ 放大，所以真正要选的是方向。SVGD 的选择是再生核 Hilbert 空间（RKHS）$\mathcal{H}$ 的单位球：$\boldsymbol{\phi}$ 的每个分量 $\phi_a\in\mathcal{H}$，范数 $\|\boldsymbol{\phi}\|_{\mathcal{H}}^2=\sum_a\|\phi_a\|_{\mathcal{H}}^2$。选 RKHS 的理由是它自带「光滑性度量」：核 $k$ 决定哪些函数算光滑、空间邻近点如何互相影响，这正是粒子间相互作用的来源。

RKHS 的定义性性质是再生性：对任意 $f\in\mathcal{H}$ 和任意点 $\boldsymbol{m}$，

$$f(\boldsymbol{m})=\langle f,\,k(\cdot,\boldsymbol{m})\rangle_{\mathcal{H}}$$

即「在一点取值」等于「与核函数作内积」。对光滑核还有导数版再生性：$\frac{\partial f(\boldsymbol{m}')}{\partial m'_a}=\langle f,\,\frac{\partial k(\cdot,\boldsymbol{m}')}{\partial m'_a}\rangle_{\mathcal{H}}$。用这两条把 $L(\boldsymbol{\phi})$ 逐分量改写成内积。固定 $\boldsymbol{m}'$（积分哑变量，换个名字以免与求值点混淆），第 $a$ 个分量的被积项是：

$$\frac{\partial\log\pi(\boldsymbol{m}')}{\partial m'_a}\phi_a(\boldsymbol{m}')+\frac{\partial\phi_a(\boldsymbol{m}')}{\partial m'_a}=\left\langle\phi_a,\ \frac{\partial\log\pi(\boldsymbol{m}')}{\partial m'_a}k(\cdot,\boldsymbol{m}')+\frac{\partial k(\cdot,\boldsymbol{m}')}{\partial m'_a}\right\rangle_{\mathcal{H}}$$

对 $\boldsymbol{m}'\sim q$ 取期望、再对 $a$ 求和，期望与内积可交换（线性），得 $L(\boldsymbol{\phi})=\langle\boldsymbol{\phi},\boldsymbol{g}\rangle_{\mathcal{H}}$，其中代表元 $\boldsymbol{g}$ 的第 $a$ 个分量是函数 $\mathbb{E}_{\boldsymbol{m}'\sim q}\left[\frac{\partial\log\pi(\boldsymbol{m}')}{\partial m'_a}k(\cdot,\boldsymbol{m}')+\frac{\partial k(\cdot,\boldsymbol{m}')}{\partial m'_a}\right]$。利用 RBF 核的对称性 $k(\boldsymbol{m}',\cdot)=k(\cdot,\boldsymbol{m}')$，把 $\boldsymbol{g}$ 在任意点 $\boldsymbol{m}$ 求值（原文式 (10)）：

$$\boldsymbol{g}(\boldsymbol{m})=\mathbb{E}_{\boldsymbol{m}'\sim q}\big[k(\boldsymbol{m}',\boldsymbol{m})\,\nabla_{\boldsymbol{m}'}\log\pi(\boldsymbol{m}')+\nabla_{\boldsymbol{m}'}k(\boldsymbol{m}',\boldsymbol{m})\big] \tag{10}$$

注意两个梯度都是对第一个变量 $\boldsymbol{m}'$ 求的。由 Cauchy–Schwarz 不等式，$L(\boldsymbol{\phi})=\langle\boldsymbol{\phi},\boldsymbol{g}\rangle\le\|\boldsymbol{\phi}\|_{\mathcal{H}}\|\boldsymbol{g}\|_{\mathcal{H}}$，等号在 $\boldsymbol{\phi}$ 与 $\boldsymbol{g}$ 同向时成立。所以单位球内最优方向是 $\boldsymbol{\phi}^*=\boldsymbol{g}/\|\boldsymbol{g}\|_{\mathcal{H}}$，此时 KL 导数 $=-\|\boldsymbol{g}\|_{\mathcal{H}}$。实际算法不做归一化，直接取 $\boldsymbol{\phi}=\boldsymbol{g}$ 并把尺度吸收进步长 $\eta_l$，此时

$$\left.\frac{\mathrm{d}}{\mathrm{d}\varepsilon}\mathrm{KL}\right|_{\varepsilon=0}=-L(\boldsymbol{g})=-\|\boldsymbol{g}\|_{\mathcal{H}}^2\le 0$$

这就是 SVGD 的下降保证：只要步长足够小，每一步 KL 一阶下降；等号成立当且仅当 $\boldsymbol{g}=\boldsymbol{0}$，即 Stein 期望对一切核函数为零——在核为特征核（characteristic kernel，RBF 核满足）且 $q$ 是真分布时，这等价于 $q=\pi$。有限粒子时 $\boldsymbol{g}$ 只是近似，这个等号条件只能近似理解（第 7 节误解清单再谈）。

与熟悉算法的关系一句话：普通梯度下降是欧氏度量下的最速下降，SVGD 是 RKHS 度量下 KL 泛函的最速下降（梯度流）；它不是 Fisher 信息度量的自然梯度，两者度量不同，别混。

这里值得多停一会儿，理解核在整套推导里到底扮演什么角色，因为它是 SVGD 与普通梯度下降分道扬镳的地方。设想不用 RKHS、直接在所有速度场里选最优：$L(\boldsymbol{\phi})$ 是线性的，无约束时可以无限放大；加一个逐点大小约束（比如处处 $\|\boldsymbol{\phi}(\boldsymbol{m})\|\le1$），最优解会让每个点的速度都顶格指向局部最有利方向，速度场可以处处不连续——相邻的两个模型点被往完全不同的方向推，分布会被撕碎，输运映射 $\boldsymbol{T}$ 甚至不再可逆，第 2 节的密度变换公式随之失效。RKHS 范数约束的实质是给速度场加光滑性预算：核 $k$ 定义了「两个点相距多远时速度还必须相近」，带宽 $h$ 就是这个相关长度。速度场被迫光滑，邻近粒子被往相近方向推，分布整体变形而不撕裂；同时再生性保证最优速度场自动落在核函数的张成空间里，即 $\boldsymbol{\phi}^*$ 必然是「以各粒子为中心的一堆核函数叠加」——式 (10) 里期望对 $\boldsymbol{m}'$ 积分、式 (11) 里对粒子求和，正是这个叠加的连续版与离散版。换句话说，核同时干了三件事：定义光滑性度量、决定粒子间相互作用的距离尺度、给出最优速度场的有限表示。带宽选得对不对，直接决定这三件事做得好不好，这也是为什么第 5 节要专门算带宽的量级账、而原文未报带宽敏感性是个实在的缺口。

再补一个容易被跳过的问题：式 (8) 的期望是对当前 $q$ 取的，推导中 $q$ 被当作已知分布；但算法里 $q$ 只有粒子表示。把经验分布代入期望，等于用 50 个点的平均代替积分，误差随粒子数以蒙特卡洛速率衰减的直觉在这里不完全适用，因为粒子不是独立样本、而是被排斥项组织过的构型，某些统计量（如边际均值）的误差比独立采样小，另一些（如尾部分位数）则更差。严格的收敛理论（粒子数趋于无穷、步长趋于零时经验分布弱收敛到梯度流解）存在，但原文 $n=50$、$M$ 上万的 regime 离理论条件很远，稿中所有「保证」都应按一阶、近似的意义读。

### 5. 有限粒子：式 (11) 与矩阵形式

式 (10) 的期望对 $q$ 取，但 $q$ 本身未知——SVGD 的闭环在于用粒子群的经验分布 $\hat{q}=\frac{1}{n}\sum_{j=1}^n\delta_{\boldsymbol{m}_j}$ 代替 $q$，期望变成粒子平均。在粒子 $\boldsymbol{m}_i$ 处求值，就得到更新方向（原文式 (11)）：

$$\boldsymbol{\phi}(\boldsymbol{m}_i)=\frac{1}{n}\sum_{j=1}^{n}\left[k(\boldsymbol{m}_j,\boldsymbol{m}_i)\,\nabla_{\boldsymbol{m}_j}\log\pi(\boldsymbol{m}_j)+\nabla_{\boldsymbol{m}_j}k(\boldsymbol{m}_j,\boldsymbol{m}_i)\right],\qquad \boldsymbol{m}_i\leftarrow\boldsymbol{m}_i+\eta_l\boldsymbol{\phi}(\boldsymbol{m}_i) \tag{11}$$

指标：$i$ 是被更新粒子的编号（自由指标），$j$ 是求和哑指标（遍历全部粒子，包括 $j=i$ 的自作用项：自驱动权重 $k(\boldsymbol{m}_i,\boldsymbol{m}_i)=1$，自排斥为零，因为 $\nabla_{\boldsymbol{m}_i}k(\boldsymbol{m}_i,\boldsymbol{m}_i)=\boldsymbol{0}$）。

把 $n$ 个粒子堆成矩阵，维度逐个核对。记粒子矩阵 $\boldsymbol{X}\in\mathbb{R}^{n\times M}$，第 $i$ 行是 $\boldsymbol{m}_i^{\top}$；score 矩阵 $\boldsymbol{G}\in\mathbb{R}^{n\times M}$，第 $j$ 行是 $\nabla\log\pi(\boldsymbol{m}_j)^{\top}$；核矩阵 $\boldsymbol{K}\in\mathbb{R}^{n\times n}$，$K_{ij}=k(\boldsymbol{m}_j,\boldsymbol{m}_i)$（RBF 核对称，$\boldsymbol{K}$ 对称，转置与否无区别）；排斥矩阵 $\boldsymbol{R}\in\mathbb{R}^{n\times M}$，$R_{ia}=\sum_j\frac{\partial k(\boldsymbol{m}_j,\boldsymbol{m}_i)}{\partial m_{j,a}}$。则速度矩阵 $\boldsymbol{\Phi}\in\mathbb{R}^{n\times M}$ 为

$$\boldsymbol{\Phi}=\frac{1}{n}\big(\boldsymbol{K}\boldsymbol{G}+\boldsymbol{R}\big),\qquad \boldsymbol{X}\leftarrow\boldsymbol{X}+\eta_l\boldsymbol{\Phi}$$

维度账：$\boldsymbol{K}\boldsymbol{G}$ 是 $(n\times n)(n\times M)=n\times M$，其 $(i,a)$ 元 $\sum_j K_{ij}G_{ja}$ 正是式 (11) 驱动项第 $a$ 个分量——矩阵乘法对哑指标 $j$ 的收缩与式 (11) 的求和一一对应。行读法：第 $i$ 行 $\boldsymbol{\Phi}_{i,:}$ 是粒子 $i$ 的速度向量，更新就是逐行相加。计算量：$\boldsymbol{K}$ 是 $n\times n$（原文 $50\times50$，微不足道），贵的是 $\boldsymbol{G}$ 的每一行都要一次正演加伴随求解——这与精读稿 3.8 节的成本账一致，粒子并行摊到多核。

RBF 核（式 (12)）$k(\boldsymbol{m},\boldsymbol{m}')=\exp\left(-\|\boldsymbol{m}-\boldsymbol{m}'\|^2/(2h^2)\right)$ 的排斥项逐分量求导：先写指数里的二次型 $\|\boldsymbol{m}_j-\boldsymbol{m}_i\|^2=\sum_b(m_{j,b}-m_{i,b})^2$（$b$ 哑指标），对 $m_{j,a}$ 求导只剩 $b=a$ 一项，$2(m_{j,a}-m_{i,a})$，于是

$$\frac{\partial k(\boldsymbol{m}_j,\boldsymbol{m}_i)}{\partial m_{j,a}}=k(\boldsymbol{m}_j,\boldsymbol{m}_i)\cdot\left(-\frac{m_{j,a}-m_{i,a}}{h^2}\right)=\frac{m_{i,a}-m_{j,a}}{h^2}k(\boldsymbol{m}_j,\boldsymbol{m}_i)$$

向量形式 $\nabla_{\boldsymbol{m}_j}k=\frac{\boldsymbol{m}_i-\boldsymbol{m}_j}{h^2}k$：方向由 $\boldsymbol{m}_j$ 指向 $\boldsymbol{m}_i$，即把 $i$ 推离 $j$。矩阵形式还有个漂亮化简：$\boldsymbol{R}=\frac{1}{h^2}\big(\mathrm{diag}(\boldsymbol{K}\boldsymbol{1})\boldsymbol{X}-\boldsymbol{K}\boldsymbol{X}\big)$，其中 $\boldsymbol{1}$ 是全 1 向量——因为 $\sum_j K_{ij}(\boldsymbol{m}_i-\boldsymbol{m}_j)=(\sum_j K_{ij})\boldsymbol{m}_i-\sum_j K_{ij}\boldsymbol{m}_j$。这与图拉普拉斯 $\boldsymbol{L}=\mathrm{diag}(\boldsymbol{K}\boldsymbol{1})-\boldsymbol{K}$ 同形：排斥项本质是让粒子构型在核加权图上「摊平」的扩散，正对应第 3 节的熵扩张。

带宽 $h=\tilde{d}/\log n$（$\tilde{d}$ 为粒子两两距离中位数）的量级账：$\log n$ 随 $n$ 增长极慢，$n=50$ 时 $\log n\approx3.91$，$h$ 约为中位数距离的四分之一。相距恰为 $\tilde{d}$ 的粒子对，核权重 $\exp\left(-(\log n)^2/2\right)\approx4.8\times10^{-4}$，几乎不相互作用；真正相互作用的是距离在 $h$ 量级内的近邻对和自作用项。所以带宽规则的实际含义是：相互作用半径随粒子群整体尺度自适应，粒子散得越开 $h$ 越大。双峰情形下中位数距离多半是峰间距离，$h$ 由全局尺度定，而峰内粒子间距远小于 $\tilde{d}$、权重接近 1——峰内排斥强、峰间几乎不交流，这正是峰形恢复好、峰权重纠正不了的机制侧写。这是启发式规则，不是从后验结构导出的最优带宽，原文未报敏感性。

### 6. MT 的 score、均匀先验与 logit 链式法则

式 (11) 需要每个粒子处的 $\nabla\log\pi$（score）。均匀先验下先验梯度为零，score 只剩似然部分。分量推导精读稿 3.8 节已做全，这里压缩成一行账：$\log p(\boldsymbol{d}_{\mathrm{obs}}\mid\boldsymbol{m})=-\frac12\sum_s r_s^2/\sigma_s^2+\text{常数}$，$r_s=d_{\mathrm{obs},s}-f_s(\boldsymbol{m})$，对 $m_a$ 求导得 $\sum_s J_{sa}r_s/\sigma_s^2$（$s$ 哑指标，$J_{sa}=\partial f_s/\partial m_a$），即矩阵形式 $\nabla\log\pi=\boldsymbol{J}^{\top}\boldsymbol{C}_d^{-1}\boldsymbol{r}$，$M$ 维列向量，由 ModEM 伴随法算，不显式构造 $\boldsymbol{J}$。

参数有界时原文在无约束空间 $\boldsymbol{\theta}$ 里跑 SVGD（式 (13)），$\theta_i=\log(m_i-a_i)-\log(b_i-m_i)$，反函数 $m_i=a_i+\frac{b_i-a_i}{1+\exp(-\theta_i)}$。链式法则因子验算：记 $s_i=\frac{1}{1+\exp(-\theta_i)}=\frac{m_i-a_i}{b_i-a_i}$，则 $\frac{\mathrm{d}m_i}{\mathrm{d}\theta_i}=(b_i-a_i)s_i(1-s_i)$，而 $1-s_i=\frac{b_i-m_i}{b_i-a_i}$，代入得

$$\frac{\mathrm{d}m_i}{\mathrm{d}\theta_i}=\frac{(m_i-a_i)(b_i-m_i)}{b_i-a_i},\qquad \frac{\partial\log\pi}{\partial\theta_i}=\frac{\partial\log\pi}{\partial m_i}\cdot\frac{(m_i-a_i)(b_i-m_i)}{b_i-a_i}$$

因子在区间中点取最大值 $(b_i-a_i)/4$、贴边界时趋于零，所以粒子越靠近上下界 score 被压得越小、移动越慢——软边界的代价。一个值得核对的细节：严格在 $\boldsymbol{\theta}$ 空间做变分，目标密度应是 $\pi_{\boldsymbol{\theta}}(\boldsymbol{\theta})=\pi_{\boldsymbol{m}}(\boldsymbol{m}(\boldsymbol{\theta}))\left|\det\frac{\mathrm{d}\boldsymbol{m}}{\mathrm{d}\boldsymbol{\theta}}\right|$，其 score 还多一项 $\frac{\mathrm{d}}{\mathrm{d}\theta_i}\log\frac{\mathrm{d}m_i}{\mathrm{d}\theta_i}=1-2s_i=\frac{a_i+b_i-2m_i}{b_i-a_i}$。精读稿所述原文流程只写了链式传播这一项，是否含 Jacobian 修正，原文正文未明说——若不含，$\boldsymbol{\theta}$ 空间里粒子逼近的分布与 $\boldsymbol{m}$ 空间后验之间差一个已知的倾斜因子，读不确定性图时应心里有数。这是本稿提出的问题，不是原文的结论。

步长 $\eta_l$ 与推导里 $\varepsilon$ 的关系：$\varepsilon$ 是无穷小量，下降保证只在一阶意义下成立；$\eta_l$ 是有限步的欧拉离散，原文未报告具体调度数值。$\eta_l$ 太大，粒子一步跨过峰、KL 不降反升甚至震荡（与梯度下降步长过大同理）；太小则迭代数爆炸，而每步都要 $n$ 次正演加伴随，机时按步数线性涨。原文合成 3000 步（讨论处写 1500 步，精读稿已标注不一致）、尾山 1050 步约 8 天机时，步长与迭代数的折中直接决定成本，这是复现时第一个要问清的未报告项。

### 7. 手算例子：两个一维粒子一步更新

把式 (11) 缩到能手算的规模：维度 $M=1$，粒子数 $n=2$，目标 $\pi=\mathcal{N}(0,1)$（score 为 $\frac{\mathrm{d}\log\pi}{\mathrm{d}x}=-x$），粒子在 $x_1=-1$、$x_2=+1$，带宽取定 $h=1$（手算取整；若按原文规则 $h=\tilde{d}/\log n=2/\log 2\approx2.89$，数字不整但机制相同）。

先算核权重：自权重 $k(x_1,x_1)=k(x_2,x_2)=1$；互权重 $k(x_2,x_1)=\exp\left(-\frac{(1-(-1))^2}{2\cdot1^2}\right)=\exp(-2)\approx0.1353$。score：$\nabla\log\pi(x_1)=+1$（在峰左侧，梯度指向右），$\nabla\log\pi(x_2)=-1$。

粒子 1 的速度逐项算。驱动项：$\frac12\big[k(x_1,x_1)\cdot(+1)+k(x_2,x_1)\cdot(-1)\big]=\frac12\big[1-0.1353\big]\approx+0.4323$——自身梯度把它往中心拉，邻居的梯度（指向左）以 $0.1353$ 的权重把它往外拽，净驱动向内。排斥项：$\frac12\big[0+\frac{x_1-x_2}{h^2}k(x_2,x_1)\big]=\frac12\big[(-2)\times0.1353\big]\approx-0.1353$——邻居在右边，排斥把粒子 1 往左推。合成 $\phi(x_1)\approx0.4323-0.1353=+0.2970$。由对称性 $\phi(x_2)=-0.2970$。取步长 $\eta=0.5$ 一步后粒子到 $\mp0.8515$：向中心收缩，但排斥项把收缩速度从纯驱动的 $0.4323$ 刹到 $0.2970$。若只有驱动项，两粒子会一路塌到 $0$ 点重合；排斥项随距离缩短而增强（$k$ 变大），最终与驱动平衡，粒子停在与目标标准差相称的散布上——这就是一维版的「峰宽由排斥撑住」。配套代码 `svgd_variational_examples.py`（运行：`python3 svgd_variational_examples.py`）复算得驱动 $+0.4323$、排斥 $-0.1353$、合成 $+0.2970$，与手算逐位一致。

多粒子版本同代码：$n=40$ 个粒子拟合双峰目标 $p(x)=\frac12\mathcal{N}(-2,0.5^2)+\frac12\mathcal{N}(2,0.8^2)$（真值均值 $0$、标准差 $2.1083$），初始抽自 $\mathcal{N}(0,2^2)$，步长 $0.15$，带宽每步按 $h=\tilde{d}/\log n$ 更新，并用核密度估计把粒子群平滑后数值积分近似 $\mathrm{KL}[q\|p]$（例子里目标归一化常数已知，所以 KL 可算；真实 MT 问题里算不了，这正是要用 ELBO 的原因）。代码实际输出：初始标准差 $1.6415$、近似 KL $1.6096$；第 10 步 KL 降到 $0.6176$，第 50 步 $0.0830$，第 100 步 $0.0409$，第 300 步 $0.0359$，单调下降，与第 4 节的下降保证方向一致（有限步长下不保证每步严格单调，这里观察到的是单调）。终局标准差 $2.1007$（真值 $2.1083$）；左峰 23 个粒子、均值 $-2.0013$、峰内标准差 $0.5042$（真值 $-2$、$0.5$），右峰 17 个、均值 $+1.9993$、标准差 $0.7931$（真值 $2$、$0.8$）：峰位峰宽准确，峰权重 23/17 偏离真值 20/20，总均值 $-0.3010$ 偏离真值 $0$——与精读稿例子同一教训，确定性输运不交换峰间质量。近似 KL 停在 $0.0359$ 而非零，一部分是 KDE 平滑带宽 $0.35$ 的估计偏差，一部分是 40 个粒子加权重偏差的真实差距，两者不要混为一谈。

见文末配图：左图是两粒子固定在 $\mp1$ 时速度场 $\phi(x)$ 随位置的分解（虚线驱动、点线排斥、实线合成，红点为粒子处速度 $\pm0.297$），可看到排斥项在两粒子之间为负、正好抵消一部分驱动；右图是 40 粒子轨迹（蓝/橙按终局所在峰着色）与近似 KL 曲线（粗黑线，右轴）。

### 8. 把手算例子写成矩阵，并看清「闭环」在哪

第 7 节的两粒子例子用第 5 节的矩阵记号重写一遍，维度感就落地了。此时 $n=2$、$M=1$：粒子矩阵 $\boldsymbol{X}=\begin{pmatrix}-1\\+1\end{pmatrix}$（$2\times1$），score 矩阵 $\boldsymbol{G}=\begin{pmatrix}+1\\-1\end{pmatrix}$（$2\times1$），核矩阵 $\boldsymbol{K}=\begin{pmatrix}1&0.1353\\0.1353&1\end{pmatrix}$（$2\times2$，对角自权重 1、非对角互权重 $\exp(-2)$）。驱动部分 $\boldsymbol{K}\boldsymbol{G}=\begin{pmatrix}1-0.1353\\0.1353-1\end{pmatrix}=\begin{pmatrix}+0.8647\\-0.8647\end{pmatrix}$，除以 $n=2$ 得 $\begin{pmatrix}+0.4323\\-0.4323\end{pmatrix}$，正是手算的驱动项。排斥部分用化简式 $\boldsymbol{R}=\frac{1}{h^2}\big(\mathrm{diag}(\boldsymbol{K}\boldsymbol{1})\boldsymbol{X}-\boldsymbol{K}\boldsymbol{X}\big)$：$\boldsymbol{K}\boldsymbol{1}=\begin{pmatrix}1.1353\\1.1353\end{pmatrix}$，$\mathrm{diag}(\boldsymbol{K}\boldsymbol{1})\boldsymbol{X}=\begin{pmatrix}-1.1353\\+1.1353\end{pmatrix}$，$\boldsymbol{K}\boldsymbol{X}=\begin{pmatrix}-1+0.1353\\-0.1353+1\end{pmatrix}=\begin{pmatrix}-0.8647\\+0.8647\end{pmatrix}$，相减得 $\boldsymbol{R}=\begin{pmatrix}-0.2707\\+0.2707\end{pmatrix}$，除以 2 得排斥项 $\begin{pmatrix}-0.1353\\+0.1353\end{pmatrix}$。合成 $\boldsymbol{\Phi}=\begin{pmatrix}+0.2970\\-0.2970\end{pmatrix}$，与逐项手算完全一致。原文三维情形只是把这里的 $M=1$ 换成 $M$ 上万、$n=2$ 换成 $n=50$：$\boldsymbol{X}$、$\boldsymbol{G}$、$\boldsymbol{\Phi}$ 都是 $50\times M$，$\boldsymbol{K}$ 是 $50\times50$，公式一个字不用改。贵的部分始终只有 $\boldsymbol{G}$ 的 50 行 score（50 次正演加伴随），矩阵拼装本身可以忽略。

再看清一个概念上的闭环。式 (10) 的最优速度场依赖期望 $\mathbb{E}_{\boldsymbol{m}'\sim q}$，而 $q$ 是我们正在逼近、并不知道解析形式的分布。SVGD 的解法是自洽场式的：用当前粒子群的经验分布 $\hat{q}$ 代替 $q$ 算速度，再用这个速度移动粒子得到新粒子群，下一步重算。也就是说，粒子群既是「分布的表示」，又是「算梯度用的样本」，两者是同一个对象。这与平均场理论里用当前密度算势场、再更新密度是同一种结构。代价也在这里：$\hat{q}$ 只有 50 个点质量，它对期望的近似误差直接进入速度场；粒子越少，速度场越粗糙，尤其在后验尾部和峰间谷地，几乎没有粒子去「报告」那里的 score，速度场在那些区域基本靠核外推。理解这一点，就理解了为什么 SVGD 的边际均值和标准差通常可信、而尾部分位数和峰权重先出问题——前者由粒子密集区决定，后者恰由粒子稀疏区决定。

最后把变分求导与普通梯度下降对照一次，免得把两层优化混在一起。普通确定性反演优化的是模型 $\boldsymbol{m}$ 本身：目标 $\chi^2(\boldsymbol{m})$ 是标量，梯度 $\nabla_{\boldsymbol{m}}\chi^2$ 是 $M$ 维向量，沿负梯度走，终点是一个模型。SVGD 优化的是分布 $q$：目标 $\mathrm{KL}[q\|\pi]$ 是分布的泛函，「梯度」是速度场 $\boldsymbol{\phi}$（每个空间点一个 $M$ 维向量），沿最优速度场输运，终点是一个分布。式 (11) 里的 score $\nabla\log\pi(\boldsymbol{m}_j)$ 看起来像梯度下降的梯度，但它只是速度场的一个原料，还要经过核加权平均并加上排斥项；把式 (11) 读成「50 个模型各自做梯度下降再互相推开」是近似的直觉，严格的读法是「一个分布在 RKHS 度量下沿 KL 的梯度流演化，50 个粒子是这个演化的离散表示」。前一种读法会让人以为粒子数只是并行加速的手段，后一种读法才点明粒子数决定分布表示的分辨率。

两粒子例子还能算到底，顺便看清有限粒子偏差和步长的作用。由对称性，粒子始终保持 $x_1=-a$、$x_2=+a$ 的构型（$a>0$ 为半间距），互权重 $k=\exp(-2a^2)$（距离 $2a$、$h=1$）。粒子 1 的速度：驱动项 $\frac12\big[a-a k\big]$（自身 score 为 $+a$、邻居 score 为 $-a$），排斥项 $\frac12\big[(-2a)k\big]=-ak$，合成 $\phi(x_1)=\frac{a}{2}\big(1-3k\big)$。平衡条件 $\phi=0$ 给出 $k=\frac13$，即 $\exp(-2a^2)=\frac13$，解得 $a=\sqrt{\ln 3/2}\approx0.7412$。注意这个平衡散布（两粒子标准差即 $a$ 本身）小于目标标准差 $1$：只有两个粒子时，排斥只来自一个邻居，撑不开与真分布相称的宽度，这是有限粒子偏差最裸露的样子——粒子数增加时每个粒子的排斥来源变多，平衡散布才逐渐逼近真值。映射回原文：50 个粒子对上万维后验，散布系统性偏小（不确定性被低估）是先验上就该警惕的方向，原文图 9 的置信区间应按这个方向打折读。步长方面，代码验算 $\eta=0.1$、$0.5$、$1.0$ 迭代 200 步都收敛到 $\mp0.7412$，而 $\eta=2.0$ 时停在 $\mp0.9077$ 附近震荡不收敛——有限步长的欧拉离散在步长过大时连平衡点都够不着，与第 6 节的步长讨论互为印证。平衡点本身与步长无关（只要收敛），步长只决定收敛快慢与是否稳定，这与梯度下降里步长不改变极小点位置是同一道理。

### 9. 常见误解清单

- **粒子不是 PSO**：无速度、无个体最优、无全局最优、无随机系数。更新是确定性的，同一初始粒子群跑两遍结果逐位相同；随机性只在初始采样。
- **$n$ 与 $M$ 别混**：$n=50$ 是粒子数（样本数），$M$ 上万是模型维度。50 个样本估 $M$ 维联合后验，靠的是核平滑与 score 信息，不是样本量本身；逐网格边际统计（均值、标准差）比联合结构可信得多。
- **后验均值不是 MAP**：均值是粒子平均，可能落在两峰之间的低密度谷里，地质上未必对应任何真实模型；MAP（最大后验）是密度最高点。原文合成用众数、实测用均值，读图时先确认是哪一个。
- **排斥不是随机噪声**：排斥项是确定性的熵梯度（第 3 节），方向、大小由粒子构型完全决定；它不像 MCMC 的提议噪声那样靠接受/拒绝纠偏，所以峰权重错了不会被随机跳跃修回来。
- **KL 下降保证有条件**：$\frac{\mathrm{d}}{\mathrm{d}\varepsilon}\mathrm{KL}=-\|\boldsymbol{g}\|_{\mathcal{H}}^2$ 是 $\varepsilon\to0$ 的一阶结论且用的是真期望；有限步长加有限粒子后，每步 KL 是否真降取决于 $\eta_l$ 与近似误差，原文未报告步长调度，这条保证不能直接当收敛证明用。

最后给一个自检方法，读完可以自己验三件事。其一，把式 (11) 的排斥项删掉、只留驱动项，在代码里跑双峰例子，应看到粒子塌缩到峰顶、峰内标准差趋近于零，这验证排斥项确实是熵项的离散化身。其二，把带宽 $h$ 改大十倍和改小十倍各跑一遍，观察粒子是被过度耦合抹平双峰、还是互不感知各自塌缩，这验证第 4 节所说核的三重角色。其三，把粒子数从 40 改到 10 和 200，比较终局标准差与峰权重误差的变化方向，应与第 8 节平衡散布偏小、权重靠初始分配的分析一致。三件都对得上，说明推导链在你手里是活的，而不是背下来的公式串。

推导链到此闭合：密度换元给出散度项，链式法则给出 score 项，两者合成 Stein 期望；RKHS 再生性把期望变成内积，Cauchy–Schwarz 选出最优方向；经验分布代入期望，式 (11) 落地。哪一步还卡住，告诉我节号，我把那一步再拆小一号重算。代码与配图见文末附录。

---

## 第二部分 阳高：权重公式来源与交叉梯度物理含义

**定位**：这是精读稿《阳高重-磁-MT 三维交叉梯度联合反演与重加权策略》（Liu et al., *Geophysical Journal International*, 247, ggag347）的深化补充，只回答两个问题：第一，式 1–16 里每一个权重——$\boldsymbol{W}_d$、$\lambda$、$\boldsymbol{W}_m$、灵敏度权重、深度权重、$L_0$ 的 $e$ 与 IRLS 权重、混合参数 $\alpha$、交叉梯度系数 $\eta$、预条件矩阵 $\boldsymbol{Q}$、自适应 $\lambda_i/\eta_i$——各自是**怎么求出来的**；第二，交叉梯度“只对齐边界方向、不绑物性数值”这句话的**物理含义本质**是什么。记号与精读稿第 3 节一致，公式编号指原文。

先立一条总纪律，因为这是读这篇论文最容易被误导的地方：**这些权重里，只有少数是“推导得出”的，多数是“启发式构造 + 经验调参”，还有几个关键数值原文根本未报告。** 把启发式说成定理，就会高估方法的可迁移性；把经验参数当成物理常数，换一个工区就会翻车。下面每个权重都明确标注它的来源等级：【推导】指从目标函数或物理核出发一步步算出来；【构造】指为达到某种效果而人为设计的形式，形式本身没有唯一性；【调参】指靠合成实验或经验试出来的数值；【未报告】指原文没给、复现时必须自己定的量。

### 1 权重总清单：先看全景，再逐个拆

目标函数还是精读稿式（13）的骨架：$\phi=\phi_d+\lambda\phi_m+\eta\phi_{cg}$。所有权重都是往这个骨架上装的零件。下表先给全景，细节在后面各节展开。

| 权重 | 公式（原文编号） | 维度/量纲 | 来源等级 | 调错的后果 |
|---|---|---|---|---|
| $\boldsymbol{W}_d$ | $\mathrm{diag}(1/\sigma_i)$（式 2） | $N\times N$，量纲为数据单位的倒数 | 【推导】高斯噪声极大似然 | 误差估小则过拟合噪声，估大则模型过平滑 |
| $\lambda$ | 正则参数（式 1、13） | 无量纲（在 $\boldsymbol{W}_d,\boldsymbol{W}_m$ 已归一时） | 【调参】+ 式 16 自适应定标 | 太大抹边界，太小长假异常 |
| $\boldsymbol{W}_m$ | $\boldsymbol{W}_{m,L_{02}}\boldsymbol{W}_z$（式 12） | $M\times M$ | 【构造】两因子解耦相乘 | 见深度权重与结构权重两行 |
| 灵敏度权重 | $\mathrm{diag}[(\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A})^{1/2}]$（式 4） | $M\times M$ 对角，量纲同核元素 | 【构造】用列范数近似深度补偿 | 测点分布不均时把测网几何误当深度效应 |
| 深度权重 | $w_{z,j}=(z_j+z_0)^{-\beta/2}$（式 5）；再乘 $(H-z_j-z_0)^{-\beta/2}$（式 6） | 对角，量纲为长度$^{-\beta/2}$ | 【构造】指数与核衰减匹配（半推导）；$\beta,z_0$【未报告】 | $\beta$ 太大异常沉底，太小压不回趋肤效应 |
| $L_0$ 的 $e$ | $f(m_j)=m_j^2/(m_j^2+e)$，$e=10^{-4}$（式 8） | $e$ 量纲为模型值平方 | 【构造】+【调参】阈值 $\sqrt{e}=0.01$ | 阈值与物性量级不匹配则计数失效 |
| IRLS 权重 | $w_j^2=e/(m_j^2+e)^2$（由式 8 导出） | 对角，量纲为模型值$^{-2}$ | 【推导】梯度匹配，见第 4 节 | 早期聚焦错位会被正反馈锁死 |
| $L_1$ 权重 | $\sum_j(m_j^2+e^2)^{1/2}$（式 9） | — | 【构造】$\sum_j\lvert m_j\rvert$ 的光滑化 | 聚焦弱于 $L_0$，边界不够陡 |
| $\lambda_1,\lambda_2,\alpha$ | $\phi_{m,L_{02}}=\lambda_1\phi_{m,L_0}+\lambda_2\phi_{m,L_2}$，$\alpha=\lambda_2/(\lambda_1+\lambda_2)$（式 10–11） | $\alpha\in[0,1]$ 无量纲 | $\alpha$ 归一化【构造】，取值【调参】（模型 b 用 0.6） | $\alpha$ 太小模型碎成尖峰，太大边界抹宽 |
| $\boldsymbol{W}_z$ 与乘积顺序 | $\boldsymbol{W}_m=\boldsymbol{W}_{m,L_{02}}\boldsymbol{W}_z$（式 12） | $M\times M$ | 【构造】解耦设计 | 顺序换了惩罚数值就变（第 5 节算例） |
| $\eta$ 与 $\boldsymbol{B}$ | $\eta\phi_{cg}$，$\boldsymbol{B}$ 为 $\boldsymbol{t}$ 的线性化雅可比（式 13–15） | $\boldsymbol{B}$ 约 $3M\times M$；$\eta$ 须吸收两物性梯度量纲 | $\boldsymbol{B}$【推导】线性化；$\eta$【调参】+ 自适应 | $\eta$ 太大假边界传染，太小耦合形同虚设 |
| $\boldsymbol{Q}$ | $\boldsymbol{A}_w^{\mathrm{T}}\boldsymbol{A}_w+\lambda\boldsymbol{I}+\eta\boldsymbol{B}_w^{\mathrm{T}}\boldsymbol{B}_w$（式 15） | $M\times M$ | 【推导】三项二次型的系数矩阵 | 不是独立参数，错在 $\lambda,\eta$ 的取值 |
| 自适应 $\lambda_i,\eta_i$ | 式 16，含缩放因子 $\alpha,\beta$（与式 11、式 5 同名不同义） | 无量纲比例 | 定标公式【构造】，$\alpha,\beta$【未报告】 | 比例定错则某一项全程压制其他项 |
| RMS 减半规则 | RMS 下降比 $<0.8$ 时正则参数减半 | — | 【调参】冷却调度（cooling schedule） | 减太快过拟合，减太慢收敛不到细节 |
| 异步与前 10 次 $\eta=0$ | 阳高 2:1 异步，前 10 次迭代关耦合 | — | 【调参】流程设计 | 耦合开太早，初始假边界互相传染 |

下面按“数据权重→深度补偿→结构正则→耦合权重”的顺序逐个拆。配套代码 `yanggao_weights_examples.py`（运行 `python3 yanggao_weights_examples.py`）把文中每个数值表都实际算了一遍，配图见文末。

### 2 $\boldsymbol{W}_d$ 与 $\lambda$：唯二有统计学出身的权重

**$\boldsymbol{W}_d$【推导】。** 假设数据误差 $\varepsilon_i$ 独立、服从均值零、标准差 $\sigma_i$ 的高斯分布，则似然 $p(\boldsymbol{d}\mid\boldsymbol{m})\propto\exp[-\frac12\sum_i(F_i(\boldsymbol{m})-d_i)^2/\sigma_i^2]$，取负对数并丢掉常数，恰好得到式（2）的 $\phi_d=\|\boldsymbol{W}_d(\boldsymbol{F}(\boldsymbol{m})-\boldsymbol{d})\|_2^2$，其中 $\boldsymbol{W}_d=\mathrm{diag}(1/\sigma_i)$。所以 $\boldsymbol{W}_d$ 不是设计出来的，是**噪声模型的直接翻译**：每个残差先除以自己的误差再平方，量纲被消掉，$\phi_d$ 无量纲；残差恰等于误差量级时每项约 1、$\phi_d\approx N$，这就是“拟合到噪声水平”的判据。它的可信度完全取决于 $\sigma_i$ 估得准不准：合成实验加 5% 高斯噪声、$\sigma_i$ 已知，所以干净；实测里 $\sigma_i$ 靠观测估计加误差下限（如 MT 的 $0.05\sqrt{|Z_{xy}Z_{yx}|}$），下限取得越低、$\boldsymbol{W}_d$ 越大、反演越被数据牵着走。误差相关时 $\boldsymbol{W}_d$ 应为协方差矩阵的 Cholesky 因子，本文（和绝大多数 MT 反演一样）用对角近似，这是一个被默认接受的简化。

**$\lambda$【调参】。** 在贝叶斯语言里，$\lambda\phi_m$ 对应先验 $p(\boldsymbol{m})\propto\exp[-\lambda\phi_m]$，$\lambda$ 是先验强度与噪声强度的兑换率；但先验本身（平滑、稀疏）是人为选的，所以 $\lambda$ 没有“真值”，只有“与噪声水平匹配的值”。经典选法有偏差原理（拟合到 $\phi_d\approx N$）、L 曲线、广义交叉验证；本文走的是另一条路：式（16）按量级比例自适应定标 + RMS 减半冷却（第 6 节细讲）。这条路的优点是不用反复试算整条 L 曲线，代价是把“选 $\lambda$”换成了“选比例因子 $\alpha$”，经验性并没有消失，只是搬了个位置——而 $\alpha$ 原文未报告。

### 3 深度补偿三件套：灵敏度权重、式 5、式 6

#### 3.1 灵敏度权重（式 4）：列范数开方是怎么来的

式（4）写 $\boldsymbol{W}_m=\mathrm{diag}[(\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A})^{1/2}]$，这个记号其实不严谨：矩阵的平方根一般不是对角阵。作者的真实意思是**取 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 的对角元、逐个开方、再放回对角阵**。分量推导只有一行：$(\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A})_{jj}=\sum_{i=1}^{N}A_{ij}A_{ij}=\sum_i A_{ij}^2$，其中 $j$ 是自由指标（第 $j$ 个单元）、$i$ 是哑指标（遍历全部测点）。$\sum_i A_{ij}^2$ 是核矩阵第 $j$ 列的范数平方，物理含义是“单元 $j$ 的单位物性变化在全部数据上激起的总能量”。为什么开方？因为惩罚项是 $w_j^2m_j^2$，我们希望惩罚系数 $w_j^2$ 正比于灵敏度能量 $\sum_iA_{ij}^2$，于是 $w_j=\sqrt{\sum_iA_{ij}^2}$，恰好等于列范数本身。逻辑是：灵敏度高的浅部单元“干活多”，就多收税（惩罚重）；灵敏度低的深部单元少收税，让反演愿意把异常放深。这与式（5）深度幂律是同一思想的两种实现：式（4）用真实核算、自动包含测网几何；式（5）用深度近似、不需要核。

代码玩具核算了一遍：3 个地表测点、3 个单元（深 0.5/2/4 km），点质量垂向核 $a_{ij}=z_j/[(x_i-x_j)^2+z_j^2]^{3/2}$。列范数平方 $(\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A})_{jj}$ 依次为 16.256、0.127、0.0104，开方权重为 4.032、0.356、0.102——深度从 0.5 km 到 4 km，权重降到约四十分之一，惩罚系数 $w_j^2$ 降到约一千五百分之一。注意这个衰减比式（5）在同样深度区间的衰减陡得多，因为玩具核是点源、且测点只有 3 个；真实棱柱核加数千测点时列范数衰减平缓得多。这也暴露式（4）的软肋：**列范数同时编码了深度和测网密度**，测点稀疏区的浅部单元灵敏度也低，会被误当成深部单元减负。本文最终采用式（6）而非式（4），部分原因正在于此。式（4）里的 $\boldsymbol{W}_d=\mathrm{diag}[(\boldsymbol{A}\boldsymbol{A}^{\mathrm{T}})^{1/2}]$ 同理是行范数（第 $i$ 个数据对全部单元的总灵敏度），作者指出它对位场的影响远小于 $\boldsymbol{W}_m$，实际基本不用。

#### 3.2 经典深度权重（式 5）：指数 $\beta/2$ 的匹配逻辑

式（5）$w_{z,j}=(z_j+z_0)^{-\beta/2}$ 是【构造】，但构造有明确的匹配目标，可以算给你看。点源重力核 $g_z=G\Delta M/z^2$ 随深度按 $z^{-2}$ 衰减；磁偶极子核按 $r^{-3}$ 量级衰减。反演把异常放浅的根源（精读稿 3.2 节的岭回归闭式解）是恢复模型正比于核：浅部核大、模型就堆浅部。要抵消，就让惩罚系数随深度按同样的幂律减小：要求 $w_{z,j}^2\propto z_j^{-\beta}$，其中 $\beta$ 等于核的衰减指数（重力 $\beta\approx2$，磁法更大）。开方得 $w_{z,j}\propto z_j^{-\beta/2}$——**指数除以 2 不是约定，是因为权重进目标函数时被平方**，这是初学者最容易看漏的一步。严格说这只是量级匹配而非精确抵消：真实核是三维棱柱积分、衰减慢于点源，$\beta$ 的最优值随网格与测网而变，所以 $\beta$ 本质是【调参】，原文未报告取值。

$z_0$ 的作用纯粹是防发散：$z_j\to0$ 时 $z_j^{-\beta/2}\to\infty$，地表单元惩罚无穷大、被彻底锁死；加偏移 $z_0$（通常取首层厚度量级）后地表权重封顶为 $z_0^{-\beta/2}$。$z_0$ 同时决定浅部权重的陡峭程度：$z_0$ 越小，浅部惩罚梯度越陡。原文同样未报告 $z_0$。

#### 3.3 改进深度权重（式 6）：U 形惩罚与最轻深度

式（6）在式（5）上再乘 $(H-z_j-z_0)^{-\beta/2}$，$H$ 为反演域总厚度（阳高 10 km）。第二个因子在 $z_j\to H-z_0$（模型底界）时发散，把底界惩罚重新抬高，防止异常被深度补偿一路“减负”到沉底堆积。惩罚随深度呈 U 形。最轻点在哪里？对 $\log w_{z}$ 求导：

$$\frac{\mathrm{d}\log w_z}{\mathrm{d}z}=-\frac{\beta}{2}\left[\frac{1}{z+z_0}-\frac{1}{H-z-z_0}\right]=0\;\Longrightarrow\;z+z_0=H-z-z_0\;\Longrightarrow\;z^*=\frac{H}{2}-z_0.$$

即惩罚最轻处在模型中部略偏上（$z_0$ 把它往上推一点）。代入示意参数 $\beta=2$、$z_0=0.25$ km、$H=10$ km（原文未报告 $\beta,z_0$，此为演示取值），$z^*=4.75$ km。代码算出的数值表：

| $z$ (km) | 式 5 的 $w$ | 式 5 的 $w^2$ | 式 6 的 $w$ | 式 6 的 $w^2$ |
|---|---|---|---|---|
| 0 | 4.0000 | 16.0000 | 0.41026 | 0.168310 |
| 0.5 | 1.3333 | 1.7778 | 0.14414 | 0.020778 |
| 1 | 0.8000 | 0.6400 | 0.09143 | 0.008359 |
| 2 | 0.4444 | 0.1975 | 0.05735 | 0.003289 |
| 4 | 0.2353 | 0.0554 | 0.04092 | 0.001675 |
| 4.75 | 0.2000 | 0.0400 | 0.04000 | 0.001600 |
| 6 | 0.1600 | 0.0256 | 0.04267 | 0.001820 |
| 8 | 0.1212 | 0.0147 | 0.06926 | 0.004798 |
| 9.5 | 0.1026 | 0.0105 | 0.41026 | 0.168310 |

读表注意三点。第一，式（5）的惩罚 $w^2$ 从地表 16 降到 2 km 处 0.1975，相差约 81 倍；核 $1/z^2$ 在 0.5 km 与 2 km 之比是 16 倍，而 $w^2$ 在这两深度之比是 9 倍（$z_0$ 缓冲的结果）——匹配是近似的、故意留有余量，因为补过头比补不足更危险（异常沉底比压浅更难察觉）。第二，式（6）的 $w$ 整体小一个量级，因为多乘了一个小于 1 的因子；**绝对量级不重要**，$\lambda$ 会吸收整体缩放，重要的是相对形状：式（6）惩罚在 4.75 km 最轻（0.0016），到 9.5 km 重新涨回地表水平（0.168），U 形对称性来自两个因子形式相同。第三，$H$ 不是物理量而是建模选择：反演域取得越深，$z^*$ 越深、U 形越宽，等于人为规定了“异常最便宜的深度带”。阳高储层解释在 4–6 km，恰好落在示意参数下惩罚最轻的区间——这不构成证据，但提醒读者：**深度权重在悄悄表达先验**，解释深部异常时要意识到那是惩罚最轻的地方。

### 4 结构正则的权重：$e$、IRLS、$L_1$、$\alpha$

#### 4.1 $L_0$ 近似与 $e$：阈值是怎么定的

式（8）$\phi_{m,L_0}\approx\sum_j m_j^2/(m_j^2+e)$，$e=10^{-4}$。函数 $f(m)=m^2/(m^2+e)$ 是【构造】的光滑计数器：$m=0$ 时为 0，$|m|\gg\sqrt{e}$ 时饱和到 1，爬升发生在 $|m|\sim\sqrt{e}=0.01$ 附近。所以 $e$ 的唯一作用是设定**计数阈值** $\sqrt{e}$：物性差超过 0.01 的单元算“非零”、交一份固定税，低于阈值的近似免费。$e=10^{-4}$ 是【调参】，且与物性量纲绑定：密度差量级 0.1–1 g/cm³ 时阈值 0.01 合理；磁化率差量级 $10^{-3}$–$10^{-2}$ SI 时，同一个阈值 0.01 就几乎把所有单元都判成“零”、计数失效——除非模型先做了归一化。原文没有讨论两种物性是否用不同的 $e$，这是复现时必须自己核对的一点：**$e$ 必须随物性量级缩放，它不是普适常数。**

#### 4.2 IRLS 权重：梯度匹配一步步求导

IRLS 权重是少数真正【推导】出来的权重，推导值得完整走一遍。问题：目标函数里有非二次项 $\sum_j f(m_j)$，求解器只擅长二次型。办法是在当前迭代点 $m_j^{(k)}$ 处，用二次型 $w_j^2m_j^2$ 局部替代 $f(m_j)$，要求两者在当前点的**梯度相等**（这样优化方向在一阶上不错）：

$$\left.\frac{\mathrm{d}}{\mathrm{d}m_j}\big(w_j^2m_j^2\big)\right|_{m_j^{(k)}}=2w_j^2m_j^{(k)}\;\overset{!}{=}\;f'\big(m_j^{(k)}\big)\quad\Longrightarrow\quad w_j^2=\frac{f'(m_j^{(k)})}{2m_j^{(k)}}.$$

对式（8）的 $f(m)=m^2/(m^2+e)$ 求导（商法则）：$f'(m)=[2m(m^2+e)-m^2\cdot2m]/(m^2+e)^2=2me/(m^2+e)^2$。代入得

$$w_j^2=\frac{e}{(m_j^2+e)^2}.$$

读这个权重：$m_j=0$ 时 $w_j^2=1/e=10^4$（惩罚极重，背景单元被钉住）；$|m_j|$ 增大，权重按 $m_j^{-4}$ 暴跌。代码数值表（同时列式 11 的写法，见下）：

| $m$ | 式 8 型 $w^2=e/(m^2+e)^2$（$e=10^{-4}$） | 式 11 型 $2e^2/(m^2+e^2)^2$（$e=0.01$） |
|---|---|---|
| 0 | 10000.0000 | 20000.0000 |
| 0.01 | 2500.0000 | 5000.0000 |
| 0.1 | 0.9803 | 1.9606 |
| 1 | 0.0001 | 0.0002 |

从 $m=0.01$（阈值处）到 $m=0.1$，惩罚系数跌了约 2550 倍。这就是聚焦的正反馈机制：已经长大的单元下一步几乎免税、可以继续长大；还是零的单元被重税压住、很难冒头。好处是边界迅速变陡、振幅恢复；风险是**锁死**——若早期迭代（数据拟合还粗、深度补偿还没把异常放对位置）时某个错误位置先长大，后续权重会保护它、压制正确位置，错误被自我强化。所以作者的流程里有两道保险：合成实验先跑 3 次纯深度加权定几何、第 4 次才加范数正则；阳高前 10 次关交叉梯度。理解了 IRLS 权重表，就理解了这些流程安排不是随意排的。

**式 11 的写法差异**：式（11）对角项是 $2e^2/(m_j^2+e^2)^2$，与上面推出的 $e/(m_j^2+e)^2$ 差在两处。其一，近似函数不同：若取 $f(m)=m^2/(m^2+e^2)$（阈值直接写成 $e$ 而非 $\sqrt{e}$），则 $f'(m)=2me^2/(m^2+e^2)^2$，梯度匹配给 $w^2=e^2/(m_j^2+e^2)^2$。其二，式（11）还多一个因子 2：这来自把对角项直接当作二次型系数矩阵（即 $\boldsymbol{W}^{\mathrm{T}}\boldsymbol{W}$ 的对角元）时与 $f$ 的二阶展开或梯度定义差一个 2 的约定，整体缩放会被 $\lambda$ 吸收，不影响结构。真正要紧的是阈值一致性：式（8）$e=10^{-4}$ 对应阈值 0.01；式（11）若 $e$ 取 0.01，则 $e^2=10^{-4}$、阈值同为 0.01，两式一致（上表右列恰为左列 2 倍）；若把 $e=10^{-4}$ 字面代入式（11），$m=0$ 处对角项变成 $2\times10^{8}$、阈值变成 $10^{-4}$，与式（8）完全不是一回事。原文没有交代式（11）中 $e$ 的取值，读者须按“阈值 0.01”理解，复现时这是个真实的坑。

$L_1$（式 9）同理可推：$f(m)=(m^2+e^2)^{1/2}$，$f'(m)=m/(m^2+e^2)^{1/2}$，IRLS 权重 $w^2=1/[2(m^2+e^2)^{1/2}]$，随 $|m|$ 只按 $m^{-1}$ 衰减，远慢于 $L_0$ 的 $m^{-4}$——这就是 $L_1$ 聚焦弱于 $L_0$ 的定量原因：大单元免税的程度差了三个幂次。

#### 4.3 混合 $\alpha$ 与矩阵开方：式 10–11

式（10）$\phi_{m,L_{02}}=\lambda_1\phi_{m,L_0}+\lambda_2\phi_{m,L_2}$ 里 $\lambda_1,\lambda_2$ 两个自由参数，作者归一化为 $\alpha=\lambda_2/(\lambda_1+\lambda_2)$，把总强度交给外层 $\lambda$、只留比例 $\alpha\in[0,1]$。式（11）把两个二次型拼进一个矩阵再开方：

$$\boldsymbol{W}_{m,L_{02}}=\Big[(1-\alpha)\,\mathrm{diag}\Big(\frac{2e^2}{(m_j^2+e^2)^2}\Big)+\alpha\,\boldsymbol{L}^{\mathrm{T}}\boldsymbol{L}\Big]^{1/2}.$$

为什么开方？因为框架要求正则项写成 $\|\boldsymbol{W}_m\boldsymbol{m}\|_2^2=\boldsymbol{m}^{\mathrm{T}}\boldsymbol{W}_m^{\mathrm{T}}\boldsymbol{W}_m\boldsymbol{m}$，括号里拼好的正是 $\boldsymbol{W}_m^{\mathrm{T}}\boldsymbol{W}_m$（二次型系数矩阵），所以 $\boldsymbol{W}_m$ 本身是它的矩阵平方根（对称正定阵的平方根存在且唯一）。实际求解时并不真的开方——CG 只需要矩阵-向量乘积，用括号里的矩阵即可；开方是记号上的归一。$\alpha$ 的含义：模型 b 用 $\alpha=0.6$，即归一化后 $L_2$ 平滑占六成、$L_0$ 聚焦占四成。但要注意，两个泛函的原始量级不同（$L_0$ 是计数、量级约非零单元数；$L_2$ 是梯度平方和、量级随网格间距变），$\alpha=0.6$ 并不等于“惩罚能量六四开”，它只是拼矩阵时的系数比例，实际平衡还取决于两项各自的数值尺度——这正是 $\alpha$ 必须逐工区【调参】、不能照抄的原因。$\alpha$ 太小（偏 $L_0$）：模型碎成孤立尖峰、阶梯体被拆块（模型 b 纯 $L_0$ 的教训）；$\alpha$ 太大（偏 $L_2$）：回到平滑拖尾、重加权白做。

#### 4.4 乘积顺序（式 12）：不对易的数值小例

$\boldsymbol{W}_m=\boldsymbol{W}_{m,L_{02}}\boldsymbol{W}_z$，$\boldsymbol{W}_z$ 在右：先按深度缩放模型，再施加结构惩罚。两个矩阵一般不对易，代码用一个 $2\times2$ 小例算给你看：结构算子 $\boldsymbol{S}=[[2,0.5],[0.5,1]]$（非对角元代表相邻单元耦合）、深度权重 $\boldsymbol{W}_z=\mathrm{diag}(1,0.1)$（深部单元惩罚轻）、模型 $\boldsymbol{m}=(1,1)^{\mathrm{T}}$。原文顺序 $\|\boldsymbol{S}\boldsymbol{W}_z\boldsymbol{m}\|^2=4.5625$，交换顺序 $\|\boldsymbol{W}_z\boldsymbol{S}\boldsymbol{m}\|^2=6.2725$，差了 37%。原因不难懂：$\boldsymbol{W}_z$ 是对角缩放、$\boldsymbol{S}$ 含耦合，先缩放再耦合与先耦合再缩放，对深部单元参与耦合的“音量”处理不同。作者选 $\boldsymbol{W}_z$ 在右的逻辑是解耦：深度补偿先把各深度单元拉到可比尺度，结构惩罚再在归一后的空间里判边界形态，调 $\alpha$ 时不动深度补偿。这个顺序是【构造】选择，没有定理保证它最优，但逻辑自洽；重要的是复现时不能随手交换。

### 5 耦合权重：$\eta$、$\boldsymbol{B}$、$\boldsymbol{Q}$、自适应式 16

**$\boldsymbol{B}$【推导】。** 交叉梯度 $\boldsymbol{t}=\nabla m_1\times\nabla m_2$ 对两个模型都是非线性的（双线性），$\phi_{cg}=\|\boldsymbol{t}\|^2$ 是四次的。交替求解时固定一个模型，$\boldsymbol{t}$ 对另一个模型变成线性：$\boldsymbol{t}=\boldsymbol{B}\boldsymbol{m}_1$（$\boldsymbol{B}$ 由固定的 $\nabla m_2$ 与差分算子拼成，约 $3M\times M$），于是 $\phi_{cg}=\|\boldsymbol{B}\boldsymbol{m}_1\|^2$ 是二次型。$\boldsymbol{B}$ 没有自由参数，它是线性化的产物；它的量纲是“对方物性梯度”的量纲，这一点在第 7 节谈 $\eta$ 时很关键。

**$\boldsymbol{Q}$（式 15）【推导】。** 重磁子问题在加权域 $\boldsymbol{m}_w=\boldsymbol{W}_m\boldsymbol{m}$ 里目标是二次型 $\frac12\boldsymbol{m}_w^{\mathrm{T}}\boldsymbol{Q}\boldsymbol{m}_w-\boldsymbol{b}^{\mathrm{T}}\boldsymbol{m}_w+\text{const}$，$\boldsymbol{Q}=\boldsymbol{A}_w^{\mathrm{T}}\boldsymbol{A}_w+\lambda\boldsymbol{I}+\eta\boldsymbol{B}_w^{\mathrm{T}}\boldsymbol{B}_w$ 三项逐一对应式（13）的三项：数据项给 $\boldsymbol{A}_w^{\mathrm{T}}\boldsymbol{A}_w$（下标 $w$ 表示算子已变换到加权域，如 $\boldsymbol{A}_w=\boldsymbol{W}_d\boldsymbol{A}\boldsymbol{W}_m^{-1}$），正则项在加权域退化为 $\lambda\|\boldsymbol{m}_w\|^2$ 故给 $\lambda\boldsymbol{I}$，交叉梯度项给 $\eta\boldsymbol{B}_w^{\mathrm{T}}\boldsymbol{B}_w$。$\boldsymbol{Q}$ 不是独立权重，它是三项权重组装后的正规矩阵，CG 解的就是 $\boldsymbol{Q}\boldsymbol{m}_w=\boldsymbol{b}$。读式（15）的方法就是数项：哪一项系数大，解就被哪一项主导。

**自适应 $\lambda_i,\eta_i$（式 16）【构造 + 未报告】。** 公式 $\lambda_i=\alpha\|\boldsymbol{W}_d\boldsymbol{d}\|^2/\|\boldsymbol{W}_m\boldsymbol{m}\|^2$ 的来历是一句代数：要求正则项的实际贡献 $\lambda_i\|\boldsymbol{W}_m\boldsymbol{m}\|^2$ 恒等于数据项量级 $\|\boldsymbol{W}_d\boldsymbol{d}\|^2$ 的 $\alpha$ 倍，解出 $\lambda_i$ 即得式（16）左式；$\eta_i$ 同理，要求 $\eta_i\|\boldsymbol{B}\boldsymbol{m}\|^2=\beta\|\boldsymbol{W}_d\boldsymbol{d}\|^2$。逻辑是量纲归一：密度差 $\sim0.1$、磁化率 $\sim10^{-3}$、电阻率对数 $\sim2$，三模型数值尺度差几个量级，若 $\lambda,\eta$ 用固定常数，某一项会在某个模型上要么爆炸要么消失；按当前迭代的实际范数反解系数，保证三项贡献比例恒定。代码示意一例：设 $\|\boldsymbol{W}_d\boldsymbol{d}\|^2=6400$（6400 个归一化数据、残差量级约 1）、$\|\boldsymbol{W}_m\boldsymbol{m}\|^2=128$、$\|\boldsymbol{B}\boldsymbol{m}\|^2=32$，取缩放因子 $\alpha=0.1$、$\beta=0.05$（原文未报告，示意），得 $\lambda_i=5.00$、$\eta_i=10.00$，验算 $\lambda_i\|\boldsymbol{W}_m\boldsymbol{m}\|^2=640=0.1\times6400$、$\eta_i\|\boldsymbol{B}\boldsymbol{m}\|^2=320=0.05\times6400$，比例精确成立。代价有二：其一，真正的自由参数变成了 $\alpha,\beta$ 两个比例，原文未报告，复现者无从知道作者让正则项占数据项的百分之几；其二，分母随迭代变化，$\lambda_i,\eta_i$ 每步都变，目标函数本身在漂移，严格意义上优化的不是一个固定泛函——工程上常用且有效，但报告时应说明。注意式（16）的 $\alpha,\beta$ 与式（11）的 $\alpha$、式（5）的 $\beta$ 同名不同义，原文记号复用，读的时候靠上下文分辨。

**RMS 减半与流程参数【调参】。** RMS 下降比（本次/上次）$<0.8$ 时正则参数减半，是冷却调度：拟合快速改善说明模型还在“长大期”，放松平滑让细节进来；拟合停滞则保持正则、避免硬啃噪声。0.8 与减半都是经验数。异步 2:1（MT 跑 2 次迭代触发 1 次重磁更新）与前 10 次 $\eta=0$ 同理：MT 非线性、单步贵，重磁线性、单步便宜，节奏按成本配；关耦合的前 10 次是让各模型先靠自己的数据站稳，避免均匀初始模型梯度为零时交叉梯度无从发力、或早期假边界通过耦合互相传染（与 IRLS 锁死是同一类风险）。这些流程参数换工区、换网格都要重调，论文的价值在框架而不在这组具体数字。

### 6 交叉梯度物理含义本质（重点）

#### 6.1 梯度就是边界的方向：数学表达

先把“边界方向”翻译成数学。一个物性场 $m(\boldsymbol{r})$ 的等值面 $m(\boldsymbol{r})=c$ 是三维空间中的曲面；在等值面上任一点，梯度 $\nabla m$ 与等值面垂直，指向 $m$ 增长最快的方向，模长 $|\nabla m|$ 是跨过边界时物性变化的陡峭程度。地质上说的“边界”——岩性界线、断层、蚀变前锋——在平滑反演模型里不是数学上的间断面，而是一条物性快速过渡的带；这条带的走向（面的朝向）由等值面的法向决定，也就是由 $\nabla m$ 的**方向**决定；过渡带的陡缓由 $|\nabla m|$ 决定。于是“两个模型的边界方向一致”精确翻译为：$\nabla m_1$ 与 $\nabla m_2$ 平行或反平行。叉积 $\boldsymbol{t}=\nabla m_1\times\nabla m_2$ 正是量度“不平行程度”的工具，其模长恒等式

$$|\boldsymbol{t}|^2=|\nabla m_1|^2|\nabla m_2|^2\sin^2\theta$$

（由 $|\boldsymbol{a}\times\boldsymbol{b}|=|\boldsymbol{a}||\boldsymbol{b}|\sin\theta$ 平方即得，$\theta$ 为两梯度夹角）把惩罚分解成三部分：两个梯度模长的平方（边界陡峭程度）与 $\sin^2\theta$（方向不一致程度）。交叉梯度惩罚的全部内容就是这一行：**方向越不一致罚得越重，边界越陡罚得越重；数值本身 $m_1,m_2$ 取什么值、彼此是什么函数关系，公式里根本没有出现。**

#### 6.2 地质含义：为什么只约束方向是合理的

为什么方向该一致、数值却不能绑？因为两者在地质上的成因完全不同。

**方向一致有共同成因。** 不同物性的边界常常由同一个地质界面控制：一条断层同时错断密度体、磁性体和导电蚀变带；一个侵入体接触面同时是密度界线、磁化率界线和电阻率界线；蚀变前锋内侧密度降低、磁化率改变、电阻率降低，三个过渡带同地共生。界面是同一个，法向自然相同——这是结构耦合的地质根据，不依赖任何物性换算。

**数值关系没有普适函数。** 密度由矿物成分与孔隙度决定，电阻率由流体、黏土、石墨、硫化物连通性决定，磁化率由磁铁矿含量与剩磁决定。同一个“密度高”可以对应电阻率高（致密新鲜花岗岩）也可以对应电阻率低（致密硫化物矿体）；蚀变让密度降、电阻率也降（正相关），而硅化让密度升、电阻率也升，硫化物富集让密度升、电阻率降（反相关）。在阳高这类地热系统里，温度、流体、黏土蚀变同时作用，密度-电阻率散点图是一团云，不是一条线。若强行用经验关系把数值绑死（岩石物理耦合），关系错一处、假构造生一处；交叉梯度只借用“界面同源”这一条弱得多的假设，代价是耦合也弱——它只能帮边界转方向，不能帮对方定数值、定位置。

反平行也零惩罚（$\theta=\pi$，$\sin^2\theta=0$）正是为反相关留的门：密度向东增、电阻率向东减，梯度反向，但边界是同一条，惩罚为零。若用余弦类约束取 $\cos\theta$ 而非 $\sin^2\theta$，反相关会被误罚；交叉梯度的 $\sin^2$ 形式天然对正反相关一视同仁，这是它设计上的关键一笔。

#### 6.3 三种零惩罚情形的地质读法

$\phi_{cg}$ 在一点为零有三种情形，逐条翻译成地质语言：

1. **两梯度平行或反平行**：两物性在该处有共同界面，方向一致——耦合满意，不干预。这是最想要的情形。
2. **一方梯度为零、另一方不为零**：只有一种物性有边界，另一种均匀。地质上完全正常：例如导电蚀变带（电阻率边界明显）内部密度均匀，或密度体边界处电阻率无变化。交叉梯度不强迫对方也长出边界——这是它比“共同结构”类强约束宽容的地方，也是它耦合弱的原因：它从不要求边界“成对出现”。
3. **双方梯度都为零**：两物性都均匀，无边界可言，不惩罚。

惩罚只发生在“双方都有边界、且方向不一致”时。换句话说，交叉梯度是一个**只管冲突、不管缺席**的约束：它消除互相矛盾的边界朝向，但不创造新边界、不补齐缺失边界。联合反演后边界变清晰，功劳分配要分清：位置与数值来自各方法自己的数据，方向一致性来自交叉梯度。

#### 6.4 两个“不管”及其后果

**不管位置错位。** 两条边界平行但相距甚远，处处 $\sin^2\theta=0$ 或一方梯度为零，惩罚严格为零（精读稿例子 1b：平行错位 0.5，总惩罚 0.0000）。后果：交叉梯度不能把错位的边界拉到一起。联合模型里边界位置能对齐，靠的是三种数据各自把边界定位到同一地质构造、加上平滑项的间接作用；若某方法数据本身把边界放错位置（如位场深度放错），交叉梯度不会纠正位置，只会让其他模型的边界方向与错位边界平行——**方向对齐了，位置可能一起错**。这正是深度加权必须先做、耦合后开的深层原因：先让每个模型的位置尽量对，再谈方向一致。

**不管数值大小（但管梯度模长）。** 惩罚对 $m_1,m_2$ 的数值平移、缩放函数关系不敏感：把 $m_1$ 整体加常数，梯度不变、惩罚不变。但惩罚正比于 $|\nabla m_1|^2|\nabla m_2|^2$，对梯度模长极敏感。代码算例：$|\nabla m_1|=1,|\nabla m_2|=1$ 时 $\theta=45^\circ$ 惩罚 0.5；$|\nabla m_1|=2,|\nabla m_2|=0.5$ 时乘积相同、惩罚仍 0.5；但 $|\nabla m_1|$ 涨到 10（边界变陡 10 倍），同一夹角惩罚涨到 12.5、$\theta=90^\circ$ 时达 25——**陡边界的方向冲突被放大 25 倍**。这既是优点（重要边界的方向一致性被优先保证）也是隐患（一个方法的陡假边界会强力扭转对方的真边界，即假边界传染的定量通道）。

#### 6.5 量纲问题：$\eta$ 必须吸收的尺度

$\nabla m_1$ 的量纲是“物性 1 单位/长度”，$\phi_{cg}$ 的量纲是两物性梯度量纲平方之积，再乘单元数。密度梯度（g/cm³/km）、磁化率梯度（SI/km）、电阻率对数梯度（1/km）量级差几个数量级，于是三对交叉梯度（密度-磁化率、磁化率-电阻率、密度-电阻率）的 $\phi_{cg}$ 天然不在同一尺度，$\eta$ 必须逐对吸收这个尺度差——$\eta$ 不是无量纲的“耦合强度旋钮”，它的数值离开物性单位与网格间距就毫无意义，跨论文比较 $\eta$ 大小是无效的。式（16）的自适应 $\eta_i$ 正是为此而生：用 $\|\boldsymbol{B}\boldsymbol{m}\|^2$ 的实际量级归一，把 $\eta$ 的选择转化为无量纲比例 $\beta$。但三对耦合是否共用同一个 $\beta$、比例如何分配，原文未报告；若共用，等于假设三对边界方向一致性同等重要，这在地质上未必成立（例如磁化率边界与电阻率边界同源性可能弱于密度-电阻率）。

#### 6.6 投影几何：优化器实际在做什么

精读稿推过 $\partial|\boldsymbol{t}|^2/\partial\boldsymbol{g}_1=2(|\boldsymbol{g}_2|^2\boldsymbol{g}_1-(\boldsymbol{g}_1\cdot\boldsymbol{g}_2)\boldsymbol{g}_2)$。把 $\boldsymbol{g}_1$ 分解为平行与垂直于 $\boldsymbol{g}_2$ 的两部分，$\boldsymbol{g}_1=\boldsymbol{g}_1^{\parallel}+\boldsymbol{g}_1^{\perp}$，代入可验证梯度恰为 $2|\boldsymbol{g}_2|^2\boldsymbol{g}_1^{\perp}$：**惩罚的梯度就是垂直分量本身（放大 $2|\boldsymbol{g}_2|^2$ 倍）**。优化器沿负梯度更新，就是逐步消掉 $\boldsymbol{g}_1$ 中垂直于 $\boldsymbol{g}_2$ 的分量、把边界法向转到与对方平行，平行分量（边界陡峭程度）不受交叉梯度影响。代码一例：$\boldsymbol{g}_1=(1,1)$、$\boldsymbol{g}_2=(1,0)$（夹角 $45^\circ$），$t_z=-1$、$|\boldsymbol{t}|^2=1$，$\partial|\boldsymbol{t}|^2/\partial\boldsymbol{g}_1=(0,2)$——纯 $y$ 方向，即纯垂直分量，更新只压 $y$ 分量、不动 $x$ 分量。配图左 panel 画的就是这个几何：虚线是被惩罚、被梯度推掉的垂直分量。再经差分算子转置 $\boldsymbol{D}^{\mathrm{T}}$（离散负散度）传回模型空间，边界在模型里表现为一侧增、一侧减的偶极式修正——转方向而不改总量，这与“只对齐方向”的定位完全一致。

#### 6.7 何时不该耦合：边界不同源的情形

交叉梯度的前提是“边界同源”，前提不成立时耦合就是污染。典型反例：浅部盖层的电性边界（黏土层底界，电阻率梯度大）与深部密度体边界（基底起伏）在空间上重叠投影但成因无关，强行对齐会把盖层边界的走向压印到密度模型上；风化层、地下水位面造成的电阻率边界与深部构造无关；剩磁主导的磁异常边界与感应磁化假设下的磁化率边界位置本就偏移。判断标准回到地质：耦合前先问“这两种物性的边界在目标区是否由同一组构造控制”，答不上来就减小 $\eta$ 或只耦合特定的物性对。阳高断裂控制的热液通道是同源假设成立的好场景；换到玉龙，斑岩系统的蚀变分带（钾化、绢英岩化、青磐岩化）同时控制电阻率与密度、磁化率，方向耦合有地质根据，但矿体本身的硫化物导体边界与密度边界未必同形——耦合强度应随深度与目标分段设定，而不是全域一个 $\eta$。

### 7 小结：一张来源等级表收尾

回头看全部权重，真正【推导】的只有三处：$\boldsymbol{W}_d$（噪声模型）、IRLS 权重（梯度匹配）、$\boldsymbol{B}$ 与 $\boldsymbol{Q}$（线性化与二次型组装）。深度权重与交叉梯度是【构造】——形式人为设计，但设计逻辑（指数匹配核衰减、$\sin^2\theta$ 只罚方向）可以算清、可以检验。$\lambda,\alpha,\eta$ 的具体数值、RMS 减半、异步节奏是【调参】；$\beta,z_0$ 与式（16）的 $\alpha,\beta$ 是【未报告】。这不是批评：反演方法本来就是推导、构造、调参的混合体；批评只针对把三者混为一谈的读法。对你自己的工作，可迁移的是构造逻辑（深度补偿的指数匹配、IRLS 聚焦、方向耦合的地质前提审查），不可照抄的是任何具体数值——它们都绑定着阳高的物性量级、网格与测网。

### 文末配图与代码说明

配套代码 `yanggao_weights_examples.py`（位于 `knowledge-notes/examples/`，运行 `python3 yanggao_weights_examples.py`）验算了文中全部数值表：深度权重表与最轻深度、灵敏度列范数、IRLS 权重两式对照、式（12）顺序不对易、自适应 $\lambda_i/\eta_i$ 一例、交叉梯度夹角/模长惩罚表与投影梯度。文末配图两张（代码生成）：其一为权重曲线——左 panel 深度权重 $w(z)$ 与惩罚 $w(z)^2$ 随深度变化及式（6）的 U 形与最轻深度，右 panel IRLS 权重随 $|m|$ 的双对数衰减与阈值位置；其二为交叉梯度几何——左 panel 两梯度夹角、垂直分量与梯度推动方向，右 panel 惩罚 $|\boldsymbol{t}|^2$ 随夹角的 $\sin^2\theta$ 曲线及梯度模长放大效应。

## 上传前补充（2026-12-27）：公式补桥与逻辑修正

> 本节为上传学习网站时对原精读稿的逐式审计补充：补符号定义、维度与量纲、推导跳步和逻辑链缺口，并修正个别表述。补充均为原理说明或示意验算，不冒充论文报告的做法或数值；标注「须核原文」处表示原稿未报告、复现前应回原文确认。与正文表述冲突处以本节为准。 阳高部分的补充并入阳高精读稿章文末。

### 条目 1：密度变换公式的完整证明（质量守恒 + Jacobian 体积缩放）

*对应正文：补充稿「### 2. 变换下密度怎么变：换元与 $\log\det$ 展开」中 $q_{\boldsymbol{T}}(\boldsymbol{T}(\boldsymbol{m}))$ 公式之后；精读稿「### 3.5 输运视角与 Stein 恒等式：式 (7)–(10)」式 (7) 之后可加交叉引用。*

> **密度变换公式的证明。** 设 $\boldsymbol{T}(\boldsymbol{m})=\boldsymbol{m}+\varepsilon\boldsymbol{\phi}(\boldsymbol{m})$，$\varepsilon$ 足够小且 $\boldsymbol{\phi}$ 光滑、导数有界，则 $\boldsymbol{T}$ 是可逆的光滑变换（$\varepsilon=0$ 时 $\boldsymbol{T}$ 是恒等映射，小扰动不破坏可逆性），其 Jacobian 矩阵为 $\mathrm{D}\boldsymbol{T}(\boldsymbol{m})=\boldsymbol{I}+\varepsilon\nabla\boldsymbol{\phi}(\boldsymbol{m})$。新分布 $q_{\boldsymbol{T}}$ 的定义是：旧样本 $\boldsymbol{m}\sim q$ 搬到 $\boldsymbol{y}=\boldsymbol{T}(\boldsymbol{m})$ 后 $\boldsymbol{y}$ 的分布。按此定义，任取模型空间中的一个区域 $A$，样本落在 $A$ 内的概率搬运前后不变：
>
> $$\int_{\boldsymbol{T}(A)} q_{\boldsymbol{T}}(\boldsymbol{y})\,\mathrm{d}\boldsymbol{y}=\int_A q(\boldsymbol{m})\,\mathrm{d}\boldsymbol{m}.$$
>
> 左边作换元 $\boldsymbol{y}=\boldsymbol{T}(\boldsymbol{m})$。换元公式说体积元按 Jacobian 行列式的绝对值缩放，$\mathrm{d}\boldsymbol{y}=\lvert\det\mathrm{D}\boldsymbol{T}(\boldsymbol{m})\rvert\,\mathrm{d}\boldsymbol{m}$，于是
>
> $$\int_{\boldsymbol{T}(A)} q_{\boldsymbol{T}}(\boldsymbol{y})\,\mathrm{d}\boldsymbol{y}=\int_A q_{\boldsymbol{T}}\big(\boldsymbol{T}(\boldsymbol{m})\big)\,\big\lvert\det\big(\boldsymbol{I}+\varepsilon\nabla\boldsymbol{\phi}(\boldsymbol{m})\big)\big\rvert\,\mathrm{d}\boldsymbol{m}.$$
>
> 两式右边对**任意**区域 $A$ 都相等，且被积函数连续，因此被积函数逐点相等：
>
> $$q_{\boldsymbol{T}}\big(\boldsymbol{T}(\boldsymbol{m})\big)\,\big\lvert\det\big(\boldsymbol{I}+\varepsilon\nabla\boldsymbol{\phi}(\boldsymbol{m})\big)\big\rvert=q(\boldsymbol{m}),\qquad\text{即}\qquad q_{\boldsymbol{T}}\big(\boldsymbol{T}(\boldsymbol{m})\big)=\frac{q(\boldsymbol{m})}{\big\lvert\det\big(\boldsymbol{I}+\varepsilon\nabla\boldsymbol{\phi}(\boldsymbol{m})\big)\big\rvert}.$$
>
> 三个读法要点。其一，行列式是体积缩放因子：$\lvert\det\mathrm{D}\boldsymbol{T}\rvert>1$ 表示 $\boldsymbol{m}$ 附近的小体积元被拉大，同一份概率质量摊到更大体积上，密度按比例变小——这就是「质量守恒、密度被稀释」的严格内容。其二，绝对值处理的是定向：行列式为负表示变换翻转了空间定向，体积本身仍取正；$\varepsilon$ 足够小时 $\det(\boldsymbol{I}+\varepsilon\nabla\boldsymbol{\phi})$ 连续地从 $\det\boldsymbol{I}=1$ 出发，保持为正，绝对值可去。其三，求值点别写错：上式左边是新密度在像点 $\boldsymbol{T}(\boldsymbol{m})$ 处的值，分母在旧点 $\boldsymbol{m}$ 处求值；若要写成新变量 $\boldsymbol{y}$ 的函数，须先反解 $\boldsymbol{m}=\boldsymbol{T}^{-1}(\boldsymbol{y})$：
>
> $$q_{\boldsymbol{T}}(\boldsymbol{y})=\frac{q\big(\boldsymbol{T}^{-1}(\boldsymbol{y})\big)}{\big\lvert\det\big(\boldsymbol{I}+\varepsilon\nabla\boldsymbol{\phi}\big(\boldsymbol{T}^{-1}(\boldsymbol{y})\big)\big)\big\rvert}.$$
>
> 一维时 $\det$ 退化为导数，公式就是熟悉的 $q_T(T(m))=q(m)/\lvert T'(m)\rvert$；多维时导数换成 Jacobian 行列式，仅此而已。

### 条目 2：$\frac{\mathrm{d}}{\mathrm{d}\varepsilon}\log\pi(\boldsymbol{m}+\varepsilon\boldsymbol{\phi})$ 的链式法则分量形式 + 2D 验算

*对应正文：补充稿「### 3. KL 对 $\varepsilon$ 求导：逐步代数」第三项的链式法则一行处，展开替换或紧随其后插入。*

> **第三项的链式法则，逐步拆开。** 固定一个基点 $\boldsymbol{m}$，只让标量 $\varepsilon$ 变，定义一元函数
>
> $$g(\varepsilon)=\log\pi\big(\boldsymbol{m}+\varepsilon\boldsymbol{\phi}(\boldsymbol{m})\big).$$
>
> 注意 $\boldsymbol{\phi}(\boldsymbol{m})$ 在这里是**在固定点 $\boldsymbol{m}$ 处取值的固定向量**，不随 $\varepsilon$ 变；随 $\varepsilon$ 变的只有路径点 $\boldsymbol{u}(\varepsilon)=\boldsymbol{m}+\varepsilon\boldsymbol{\phi}(\boldsymbol{m})$。逐分量写，$u_a(\varepsilon)=m_a+\varepsilon\phi_a(\boldsymbol{m})$，故 $\frac{\mathrm{d}u_a}{\mathrm{d}\varepsilon}=\phi_a(\boldsymbol{m})$（$a=1,\dots,M$）。对复合函数 $g(\varepsilon)=\log\pi(\boldsymbol{u}(\varepsilon))$ 用多元链式法则——外层函数对每个分量的偏导，乘内层该分量对 $\varepsilon$ 的导数，再对分量求和：
>
> $$\frac{\mathrm{d}g}{\mathrm{d}\varepsilon}=\sum_{a=1}^{M}\frac{\partial\log\pi}{\partial u_a}\Big|_{\boldsymbol{u}=\boldsymbol{u}(\varepsilon)}\cdot\frac{\mathrm{d}u_a}{\mathrm{d}\varepsilon}=\sum_{a=1}^{M}\frac{\partial\log\pi}{\partial u_a}\Big|_{\boldsymbol{u}=\boldsymbol{m}+\varepsilon\boldsymbol{\phi}(\boldsymbol{m})}\phi_a(\boldsymbol{m}).$$
>
> 在 $\varepsilon=0$ 处路径点回到基点 $\boldsymbol{u}(0)=\boldsymbol{m}$，于是
>
> $$\left.\frac{\mathrm{d}}{\mathrm{d}\varepsilon}\log\pi\big(\boldsymbol{m}+\varepsilon\boldsymbol{\phi}(\boldsymbol{m})\big)\right|_{\varepsilon=0}=\sum_{a=1}^{M}\frac{\partial\log\pi(\boldsymbol{m})}{\partial m_a}\phi_a(\boldsymbol{m})=\nabla\log\pi(\boldsymbol{m})\cdot\boldsymbol{\phi}(\boldsymbol{m}).$$
>
> 这里 $a$ 是哑指标（对 $M$ 个参数求和），点积的含义是：速度 $\boldsymbol{\phi}$ 与对数后验梯度同向的分量越大，沿这一步 $\log\pi$ 涨得越快。全程没有对 $\boldsymbol{\phi}$ 求导，因为 $\boldsymbol{\phi}(\boldsymbol{m})$ 只是固定向量；这与连续流 $\dot{\boldsymbol{m}}(t)=\boldsymbol{\phi}(\boldsymbol{m}(t))$ 不同，后者速度随当前位置变。SVGD 的每一步是把速度场在当前粒子处冻结的欧拉步。
>
> **2D 数值验算。** 取 $\log\pi(x,y)=-\frac{1}{2}\big[x^2+2(y-1)^2\big]$（未归一化不影响梯度），基点 $\boldsymbol{m}=(1,2)$，速度 $\boldsymbol{\phi}=(0.3,-0.4)$。梯度 $\nabla\log\pi=(-x,\,-2(y-1))$，在基点为 $(-1,-2)$，点积 $\nabla\log\pi\cdot\boldsymbol{\phi}=(-1)(0.3)+(-2)(-0.4)=0.5$。另一边直接对 $g(\varepsilon)=-\frac{1}{2}\big[(1+0.3\varepsilon)^2+2(1-0.4\varepsilon)^2\big]$ 求导：$g'(\varepsilon)=-(1+0.3\varepsilon)(0.3)-2(1-0.4\varepsilon)(-0.4)$，$g'(0)=-0.3+0.8=0.5$，与点积一致。用差商近似核对：$g(0)=-1.5$，$g(0.01)=-1.4950205$，差商 $[g(0.01)-g(0)]/0.01=0.49795$，与导数 $0.5$ 差 $O(\varepsilon)$ 量级，符合一阶近似的预期。

### 条目 3：两种散度对照——SVGD 的 $\nabla\cdot\boldsymbol{\phi}$ 与 MT 正演的 $\nabla\cdot(\sigma\boldsymbol{E})$

*对应正文：补充稿「### 3. KL 对 $\varepsilon$ 求导」散度项物理读法段之后（或「#### Stein 恒等式」小节末）；精读稿「### 3.2 正演与似然：式 (1)、(2)」正演方程段后可加一句交叉引用。*

> **不要混淆的两种散度。** 本稿的 $\nabla\cdot\boldsymbol{\phi}$ 与三维 MT 正演里讨论的 $\nabla\cdot(\sigma\boldsymbol{E})$ 只是共用同一个微分算子 $\nabla\cdot$，物理与数学身份完全不同：
>
> | | SVGD 的 $\nabla\cdot\boldsymbol{\phi}$ | MT 正演的 $\nabla\cdot(\sigma\boldsymbol{E})$ |
> |---|---|---|
> | 作用的场 | 速度场 $\boldsymbol{\phi}$：模型空间中每个模型点的一个移动方向 | 传导电流密度 $\boldsymbol{J}=\sigma\boldsymbol{E}$：物理空间中每一点的电流 |
> | 所在的空间 | 参数空间 $\mathbb{R}^M$：每个分量是一个网格的对数电阻率，求和指标 $a$ 遍历 $M$ 个模型参数，与空间相邻无关 | 物理空间 $\mathbb{R}^3$：求和指标遍历 $x,y,z$ 三个空间方向 |
> | 定义 | $\nabla\cdot\boldsymbol{\phi}=\sum_{a=1}^{M}\frac{\partial\phi_a}{\partial m_a}$ | $\nabla\cdot(\sigma\boldsymbol{E})=\sum_{s\in\{x,y,z\}}\frac{\partial(\sigma E_s)}{\partial s}$ |
> | 量纲 | $\boldsymbol{\phi}$ 的量纲除以模型参数量纲（$\boldsymbol{m}$ 为对数电阻率时无量纲） | $\mathrm{A/m^3}$（电流密度再对长度求导） |
> | 期望取值 | **不要求为零**：为正表示粒子云局部膨胀、熵增加，是推导中主动想要的项；为负表示局部压缩 | **要求为零**（准静态近似、忽略位移电流、无源区）：$\nabla\cdot\boldsymbol{J}=0$ 是电荷守恒的要求，非零即数值误差 |
> | 在方程中的角色 | KL 导数中的熵增长率：$\left.\frac{\mathrm{d}}{\mathrm{d}\varepsilon}H(q_{\boldsymbol{T}})\right|_0=\mathbb{E}_q[\nabla\cdot\boldsymbol{\phi}]$，与 score 项平衡后决定后验散布 | 正演方程 $\nabla\times\nabla\times\boldsymbol{E}+\mathrm{i}\omega\mu_0\sigma\boldsymbol{E}=\boldsymbol{0}$ 的隐含约束：旋度-旋度算子对无旋分量约束弱，小 $\omega\sigma$（长周期、高阻）时数值解容易出现 $\nabla\cdot(\sigma\boldsymbol{E})\ne0$ 的虚假电荷积累 |
> | 「出错」的样子 | 散度项缺失或太弱 → 粒子塌缩、不确定性消失；太强 → 粒子过度摊开 | 散度残差不为零 → 正演场含非物理的无旋分量，响应与梯度被污染 |
>
> 一句话记忆：$\nabla\cdot\boldsymbol{\phi}$ 度量的是**概率质量在参数空间里摊开还是挤紧**，是变分推断的熵账本，正值是好事；$\nabla\cdot(\sigma\boldsymbol{E})$ 度量的是**电荷在物理空间里是否凭空积累**，是 Maxwell 方程的守恒账本，非零是错误。前者在最优点也不逐点为零——Stein 恒等式只要求期望 $\mathbb{E}_\pi[\nabla\log\pi\cdot\boldsymbol{\phi}+\nabla\cdot\boldsymbol{\phi}]=0$，两项逐点一般都不为零、靠期望抵消；后者则要求逐点（在离散意义下逐单元）为零。

### 条目 5：KL 求导的正则条件 + 经验分布代入的逻辑桥

*对应正文：补充稿「### 3. KL 对 $\varepsilon$ 求导：逐步代数」开头与「### 5. 有限粒子：式 (11) 与矩阵形式」开头之间。*

> **推导成立的条件，以及从光滑 $q$ 到有限粒子的桥。** 上面的求导默认了三件事：$\boldsymbol{\phi}$ 光滑且导数有界、$\varepsilon$ 足够小使 $\boldsymbol{T}$ 可逆（条目 1 的密度变换才成立）；$q$ 在 $\pi$ 为零处不放质量（否则 $\mathrm{KL}[q\,\|\,\pi]=+\infty$，谈不上导数）；被积函数对 $\varepsilon$ 的导数可积，从而导数可以移进期望号内。在这些条件下 $\left.\frac{\mathrm{d}}{\mathrm{d}\varepsilon}\mathrm{KL}\right|_0=-\mathbb{E}_q[\nabla\log\pi\cdot\boldsymbol{\phi}+\nabla\cdot\boldsymbol{\phi}]$ 是严格的。
>
> 但算法中的 $q$ 并不是光滑分布，而是 $n$ 个粒子的经验分布 $\hat{q}=\frac{1}{n}\sum_{j=1}^{n}\delta_{\boldsymbol{m}_j}$。点质量混合没有密度函数，$\mathrm{KL}[\hat{q}\,\|\,\pi]$ 按 $\int q\log\frac{q}{\pi}$ 的定义不有限，所以式 (11) **不是**对经验分布的 KL 求梯度，而是把经验分布代入光滑情形推出的**速度场公式**：期望 $\mathbb{E}_{\boldsymbol{m}'\sim q}$ 换成粒子平均 $\frac{1}{n}\sum_j$，在每个粒子处求值得到它的速度。核函数在这里起了隐式平滑的作用——速度场是 $n$ 个核函数的叠加，本身光滑。于是下降保证的准确读法是：粒子数趋于无穷、步长趋于零时，经验分布沿 KL 梯度流演化；有限 $n$（原文 $n=50$）加有限步长时，每步 KL 是否真降取决于粒子近似误差与步长，原文未报告步长调度，这条保证只能按一阶、近似的意义读。

### 条目 6：Stein 恒等式的边界项显式形式

*对应正文：补充稿「#### Stein 恒等式：为什么 $q=\pi$ 时导数为零」。*

> **边界项的显式形式。** 分部积分先在有限球 $\lvert\boldsymbol{m}\rvert\le R$ 上做，第 $a$ 个分量给出
>
> $$\int_{\lvert\boldsymbol{m}\rvert\le R}\pi\,\frac{\partial\phi_a}{\partial m_a}\,\mathrm{d}\boldsymbol{m}=\int_{\lvert\boldsymbol{m}\rvert=R}\pi\,\phi_a\,n_a\,\mathrm{d}S-\int_{\lvert\boldsymbol{m}\rvert\le R}\phi_a\,\frac{\partial\pi}{\partial m_a}\,\mathrm{d}\boldsymbol{m},$$
>
> 其中 $n_a$ 是球面外法向的第 $a$ 个分量，$\mathrm{d}S$ 是球面面积元。Stein 恒等式成立的条件就是 $R\to\infty$ 时第一项（边界项）趋于零，即 $\pi(\boldsymbol{m})\boldsymbol{\phi}(\boldsymbol{m})$ 在无穷远衰减得比球面面积 $R^{M-1}$ 的增长更快。两个实际提醒：其一，若直接在有界参数盒 $(a_i,b_i)$ 内的 $\boldsymbol{m}$ 空间使用恒等式，边界是盒面而非无穷远，$\pi$ 在盒面内侧一般不为零，边界项不消失，恒等式不成立——这正是原文先用式 (13) 把参数搬到无约束 $\boldsymbol{\theta}$ 空间再跑 SVGD 的数学理由之一。其二，搬到 $\boldsymbol{\theta}$ 空间后仍要核对尾部：$\pi_{\boldsymbol{\theta}}$ 在 $\theta_i\to\pm\infty$ 时的衰减由 logit 的 Jacobian 因子决定（见条目 10），速度场 $\boldsymbol{\phi}$ 若在尾部增长过快，边界项同样可能不消失；RKHS 单位球约束下 $\boldsymbol{\phi}$ 的增长受核控制，这是选 RKHS 的又一层理由。

### 条目 7：RKHS 导数再生性中核函数的求导槽位（符号陷阱）

*对应正文：补充稿「### 4. 在 RKHS 里选最优速度场：再生性与 Cauchy–Schwarz」导数版再生性一句与式 (10) 之间。*

> **核函数导数的槽位记号。** 核 $k(\boldsymbol{x},\boldsymbol{y})$ 有两个变量，记 $\partial_1$ 为对第一个变量求导、$\partial_2$ 为对第二个变量求导。导数版再生性说的是
>
> $$\frac{\partial f(\boldsymbol{m}')}{\partial m'_a}=\big\langle f,\ \partial_{2,a}\,k(\cdot,\boldsymbol{m}')\big\rangle_{\mathcal{H}},$$
>
> 即代表元里出现的是对**第二个**槽位的导数。把代表元 $\boldsymbol{g}$ 在点 $\boldsymbol{m}$ 求值，排斥部分出现 $(\partial_{2,a}k)(\boldsymbol{m},\boldsymbol{m}')$（对第二个槽位、即 $\boldsymbol{m}'$ 求导，在 $(\boldsymbol{m},\boldsymbol{m}')$ 处取值）。RBF 核对称，$k(\boldsymbol{x},\boldsymbol{y})=k(\boldsymbol{y},\boldsymbol{x})$，对恒等式两边求导得换位关系
>
> $$(\partial_{2,a}k)(\boldsymbol{x},\boldsymbol{y})=(\partial_{1,a}k)(\boldsymbol{y},\boldsymbol{x})=-(\partial_{1,a}k)(\boldsymbol{x},\boldsymbol{y}),$$
>
> 于是 $(\partial_{2,a}k)(\boldsymbol{m},\boldsymbol{m}')=(\partial_{1,a}k)(\boldsymbol{m}',\boldsymbol{m})=\frac{\partial k(\boldsymbol{m}',\boldsymbol{m})}{\partial m'_a}$，这正是式 (10)、(11) 中 $\nabla_{\boldsymbol{m}'}k(\boldsymbol{m}',\boldsymbol{m})$ 的来历：梯度对第一个槽位求、第一个槽位放的是求和粒子 $\boldsymbol{m}'$。符号自检：$\nabla_{\boldsymbol{m}'}k(\boldsymbol{m}',\boldsymbol{m})=\frac{\boldsymbol{m}-\boldsymbol{m}'}{h^2}k$，方向由 $\boldsymbol{m}'$ 指向 $\boldsymbol{m}$，把粒子 $\boldsymbol{m}$ 推离 $\boldsymbol{m}'$，是排斥；若误写成 $\nabla_{\boldsymbol{m}}k(\boldsymbol{m}',\boldsymbol{m})$，方向恰好反过来，排斥变吸引，粒子会互相塌缩。实现时这是最值得用两粒子手算（补充稿第 7 节）验一遍的符号。

## 附：可运行代码

svgd_yanggao_supplement_examples.py：第一部分两粒子手算复核与多粒子双峰迭代，第二部分深度/IRLS/自适应权重与交叉梯度数值表，运行 python3 svgd_yanggao_supplement_examples.py。完整脚本也可下载：[svgd_yanggao_supplement_examples.py](../examples/svgd_yanggao_supplement_examples.py)。

```python
# ===== 第一部分 SVGD: svgd_variational_examples.py =====
# -*- coding: utf-8 -*-
"""
SVGD 变分求导与粒子更新的数值验算（深化推导补充稿配套代码）

验算三件事：
1. 两粒子手算例子：x1=-1, x2=+1，目标 pi=N(0,1)，带宽 h=1，
   按式 (11) 分开算驱动项与排斥项，与正文手算逐位对照。
2. 多粒子一维双峰迭代：40 个粒子，展示粒子散布与 KDE 近似 KL 的演化。
3. 生成配图 svgd-variational.svg：
   左图为两粒子情形的速度场分解（驱动/排斥/合成），
   右图为多粒子轨迹与近似 KL 曲线。

运行：python3 svgd_variational_examples.py
依赖：numpy, matplotlib（固定随机种子，结果可复现）
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 第 1 部分：两粒子手算例子
# 目标 pi = N(0,1)，score = d log pi / dx = -x
# 粒子 x1=-1, x2=+1，RBF 核带宽 h=1（手算取整，理由见正文）
# phi(x_i) = (1/n) sum_j [ k(x_j, x_i) * score(x_j) + (x_i - x_j)/h^2 * k(x_j, x_i) ]
# ----------------------------------------------------------------------
x_two = np.array([-1.0, 1.0])
h_two = 1.0
score_two = -x_two                      # score(x1)=+1, score(x2)=-1
# K[i, j] = k(x_j, x_i)：行 = 被更新粒子 i，列 = 贡献粒子 j（核对称，K 对称）
K_two = np.exp(-(x_two[:, None] - x_two[None, :]) ** 2 / (2 * h_two ** 2))
drive_two = (K_two * score_two[None, :]).mean(axis=1)          # 驱动项
repel_two = ((x_two[:, None] - x_two[None, :]) / h_two ** 2 * K_two).mean(axis=1)  # 排斥项
phi_two = drive_two + repel_two

print("=== 两粒子手算例子（pi=N(0,1), h=1）===")
print(f"k(x1,x2) = exp(-2) = {np.exp(-2):.4f}")
for i in range(2):
    print(f"粒子 x{i+1}={x_two[i]:+.0f}: 驱动项={drive_two[i]:+.4f}, "
          f"排斥项={repel_two[i]:+.4f}, 合成 phi={phi_two[i]:+.4f}")
eta_demo = 0.5
print(f"取步长 eta={eta_demo} 一步后: x = {x_two + eta_demo * phi_two}（向中心收缩但未塌缩）")
# 两粒子平衡点：对称构型 x=(-a,+a) 时 phi=0 给出 k=1/3，即 a=sqrt(ln3/2)
a_eq = np.sqrt(np.log(3) / 2)
print(f"两粒子平衡半间距 a = sqrt(ln3/2) = {a_eq:.4f}（目标标准差为 1，有限粒子使散布偏小）")
for eta_try in (0.1, 0.5, 1.0, 2.0):
    xx = x_two.copy()
    for _ in range(200):
        KK = np.exp(-(xx[:, None] - xx[None, :]) ** 2 / (2 * h_two ** 2))
        pp = (KK * (-xx)[None, :]).mean(axis=1) \
            + ((xx[:, None] - xx[None, :]) / h_two ** 2 * KK).mean(axis=1)
        xx = xx + eta_try * pp
    print(f"  eta={eta_try}: 200 步后 x = [{xx[0]:+.4f}, {xx[1]:+.4f}]")

# ----------------------------------------------------------------------
# 第 2 部分：多粒子一维双峰迭代
# 目标 p(x) = 0.5 N(-2, 0.5^2) + 0.5 N(2, 0.8^2)，真值均值 0、标准差 2.1083
# 40 个粒子，初始抽自 N(0, 2^2)，步长 0.15，带宽每步取 h = 中位数距离 / log(n)
# ----------------------------------------------------------------------
rng = np.random.default_rng(7)          # 固定种子
n = 40
x = rng.normal(0.0, 2.0, n)
mus = np.array([-2.0, 2.0])
sds = np.array([0.5, 0.8])


def logp(xx):
    """双峰目标的对数密度（归一化常数已知，例子里可算真 KL 近似）。"""
    p = sum(0.5 * np.exp(-0.5 * ((xx - mus[k]) / sds[k]) ** 2)
            / (sds[k] * np.sqrt(2 * np.pi)) for k in range(2))
    return np.log(p)


def score(xx):
    """双峰目标的 score：两分量梯度按责任度加权。"""
    comp = np.stack([0.5 * np.exp(-0.5 * ((xx - mus[k]) / sds[k]) ** 2)
                     / (sds[k] * np.sqrt(2 * np.pi)) for k in range(2)])
    resp = comp / comp.sum(axis=0)                       # 责任度 r_k(x)
    grads = np.stack([-(xx - mus[k]) / sds[k] ** 2 for k in range(2)])
    return np.sum(resp * grads, axis=0)


def kde_kl(xx, bw=0.35):
    """用高斯 KDE 把粒子群平滑成密度 q，再数值积分 KL[q||p]（近似值）。"""
    grid = np.linspace(-6, 6, 1201)
    q = np.exp(-0.5 * ((grid[:, None] - xx[None, :]) / bw) ** 2).mean(axis=1) \
        / (bw * np.sqrt(2 * np.pi))
    return np.trapz(q * (np.log(q + 1e-300) - logp(grid)), grid)


traj = [x.copy()]                       # 记录每步粒子位置，画轨迹
kl_hist = [kde_kl(x)]
print("\n=== 多粒子双峰迭代（n=40, eta=0.15）===")
print(f"初始: 均值={x.mean():+.4f}, 标准差={x.std(ddof=1):.4f}, KDE-KL={kl_hist[0]:.4f}")
for it in range(1, 301):
    d = np.abs(x[:, None] - x[None, :])
    med = np.median(d[np.triu_indices(n, 1)])            # 两两距离中位数
    h = med / np.log(n)                                  # 原文带宽规则
    K = np.exp(-d ** 2 / (2 * h ** 2))                   # K[i,j]=k(x_j,x_i)
    drive = (K * score(x)[None, :]).mean(axis=1)
    repel = ((x[:, None] - x[None, :]) / h ** 2 * K).mean(axis=1)
    x = x + 0.15 * (drive + repel)                       # 式 (11) 更新
    traj.append(x.copy())
    if it in (10, 50, 100, 300):
        kl = kde_kl(x)
        print(f"第{it:3d}步: h={h:.4f}, 均值={x.mean():+.4f}, 标准差={x.std(ddof=1):.4f}, "
              f"左峰粒子数={(x < 0).sum()}, KDE-KL={kl:.4f}")
    if it % 5 == 0:
        kl_hist.append(kde_kl(x))

left, right = x[x < 0], x[x >= 0]
print(f"终局左峰: {len(left)} 个粒子, 均值={left.mean():+.4f}, 标准差={left.std(ddof=1):.4f}（真值 -2, 0.5）")
print(f"终局右峰: {len(right)} 个粒子, 均值={right.mean():+.4f}, 标准差={right.std(ddof=1):.4f}（真值 +2, 0.8）")
traj = np.array(traj)                   # 形状 (301, 40)

# ----------------------------------------------------------------------
# 第 3 部分：配图
# 左：两粒子固定在 -1/+1 时，速度场 phi(x) 随位置 x 的分解
# 右：40 粒子轨迹（细线）+ KDE-KL 演化（粗黑线，右轴）
# ----------------------------------------------------------------------
grid = np.linspace(-3, 3, 601)
k_grid = np.exp(-(grid[:, None] - x_two[None, :]) ** 2 / (2 * h_two ** 2))  # k(x_j, x)
drive_field = (k_grid * score_two[None, :]).mean(axis=1)
repel_field = ((grid[:, None] - x_two[None, :]) / h_two ** 2 * k_grid).mean(axis=1)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.plot(grid, drive_field, "--", label="driving term")
ax.plot(grid, repel_field, ":", label="repulsive term")
ax.plot(grid, drive_field + repel_field, "-", lw=2, label="total phi(x)")
ax.axhline(0, color="gray", lw=0.8)
ax.plot(x_two, phi_two, "ro", ms=7, label="particles at -1, +1")
for xi, pi_ in zip(x_two, phi_two):
    ax.annotate(f"{pi_:+.3f}", (xi, pi_), textcoords="offset points",
                xytext=(0, 10), ha="center", fontsize=9)
ax.set_xlabel("position x")
ax.set_ylabel("velocity phi(x)")
ax.set_title("(a) Two-particle velocity field decomposition")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
iters = np.arange(traj.shape[0])
for j in range(n):
    ax.plot(iters, traj[:, j], lw=0.6, alpha=0.45,
            color="tab:blue" if traj[-1, j] < 0 else "tab:orange")
ax.axhline(-2, color="gray", ls="--", lw=0.8)
ax.axhline(2, color="gray", ls="--", lw=0.8)
ax.set_xlabel("iteration")
ax.set_ylabel("particle position")
ax.set_title("(b) 40-particle trajectories and KDE-KL")
ax2 = ax.twinx()
ax2.plot(np.arange(0, 301, 5), kl_hist, "k-", lw=2, label="KDE-KL")
ax2.set_ylabel("KDE approx. KL[q||p]")
ax.grid(alpha=0.3)

fig.tight_layout()
out = "/home/hatch/workspace/knowledge-notes/assets/svgd-variational.svg"
fig.savefig(out, format="svg")
print(f"\nfigure saved: {out}")

# ===== 第二部分 阳高: yanggao_weights_examples.py =====
# -*- coding: utf-8 -*-
"""
阳高重-磁-MT 交叉梯度联合反演：权重公式数值验算
对应深化补充稿《阳高权重公式与交叉梯度物理含义》。
运行：python3 yanggao_weights_examples.py
所有参数凡原文未报告者（如 beta、z0、式16 的缩放因子）均在此声明为示意取值。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- 1. 深度权重 式5 / 式6 ----------
# 原文未报告 beta 与 z0；示意取重力常用 beta=2、z0=0.25 km，H=10 km（阳高反演深度）
beta, z0, H = 2.0, 0.25, 10.0
z_tab = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 4.75, 6.0, 8.0, 9.5])
w5 = 1.0 / (z_tab + z0) ** (beta / 2)                      # 式5
w6 = w5 / (H - z_tab - z0) ** (beta / 2)                  # 式6
print("=== 1. 深度权重（beta=2, z0=0.25 km, H=10 km，示意取值）===")
print(" z(km)    w5       w5^2      w6        w6^2")
for zi, a, b in zip(z_tab, w5, w6):
    print(f"{zi:6.2f} {a:9.4f} {a*a:9.4f} {b:10.5f} {b*b:10.6f}")
# 式6 惩罚最轻深度：对 log w6 求导为零 -> z* = H/2 - z0
z_star = H / 2 - z0
print(f"式6 最轻惩罚深度 z* = H/2 - z0 = {z_star:.2f} km")
# 核衰减对照：点源重力核 1/z^2，z=0.5 与 z=2 之比
print(f"核 1/z^2 在 z=0.5 与 z=2 之比 = {(1/0.5**2)/(1/2.0**2):.1f} 倍；"
      f"w5^2 在两深度之比 = {(1/(0.5+z0)**beta)/(1/(2.0+z0)**beta):.2f} 倍")

# ---------- 2. 灵敏度权重 式4 ----------
# 玩具核：3 个地表测点 x=-1,0,1 km；3 个单元 x=0，深度 0.5/2/4 km
# 重力垂向核（点质量）a_ij = z_j / ((x_i-x_j)^2 + z_j^2)^(3/2)
xs = np.array([-1.0, 0.0, 1.0])
cells = [(0.0, 0.5), (0.0, 2.0), (0.0, 4.0)]
A = np.array([[zj / ((xi - xj) ** 2 + zj ** 2) ** 1.5 for (xj, zj) in cells]
              for xi in xs])
col_sq = np.sum(A ** 2, axis=0)          # (A^T A)_jj = sum_i A_ij^2
print("\n=== 2. 灵敏度权重（式4 玩具核）===")
print("A =\n", np.round(A, 4))
for (xj, zj), cs in zip(cells, col_sq):
    print(f"单元深度 {zj:.1f} km: (A^T A)_jj = {cs:.5f}, "
          f"开方权重 = {np.sqrt(cs):.4f}, 列范数 = {np.linalg.norm(A[:, cells.index((xj,zj))]):.4f}")

# ---------- 3. IRLS 权重：式8 形式 vs 式11 形式 ----------
e8 = 1e-4                                # 式8 的 e（阈值 sqrt(e)=0.01）
m_tab = np.array([0.0, 0.01, 0.1, 1.0])
w2_eq8 = e8 / (m_tab ** 2 + e8) ** 2    # w^2 = f'(m)/(2m), f=m^2/(m^2+e)
# 式11 对角项 2e^2/(m^2+e^2)^2：若取 e=0.01，则 e^2=1e-4 与式8 阈值一致
e11 = 0.01
diag_eq11 = 2 * e11 ** 2 / (m_tab ** 2 + e11 ** 2) ** 2
print("\n=== 3. IRLS 权重表 ===")
print("  m      式8型 w^2=e/(m^2+e)^2    式11型 2e^2/(m^2+e^2)^2 (e=0.01)")
for mi, a, b in zip(m_tab, w2_eq8, diag_eq11):
    print(f"{mi:6.2f}   {a:14.4f}          {b:14.4f}")
print(f"若把式8 的 e=1e-4 字面代入式11，m=0 处对角项 = "
      f"{2*e8**2/(0+e8**2)**2:.3e}（阈值变成 1e-4，与式8 不一致）")

# ---------- 4. W_m 乘积顺序不对易（式12）----------
S = np.array([[2.0, 0.5], [0.5, 1.0]])   # 结构算子示意（含非对角耦合）
Wz = np.diag([1.0, 0.1])                 # 深度权重：深部单元惩罚轻
m_vec = np.array([1.0, 1.0])
p1 = np.linalg.norm(S @ Wz @ m_vec) ** 2
p2 = np.linalg.norm(Wz @ S @ m_vec) ** 2
print("\n=== 4. 式12 顺序不对易 ===")
print(f"||W_L02 W_z m||^2 = {p1:.4f}（原文顺序：先深度缩放，再结构惩罚）")
print(f"||W_z W_L02 m||^2 = {p2:.4f}（交换顺序，结果不同）")

# ---------- 5. 自适应 lambda / eta（式16）一例 ----------
Wd_d_sq = 6400.0     # ||W_d d||^2 示意：6400 个归一化数据、残差量级约 1
Wm_m_sq = 128.0      # ||W_m m||^2 示意
Bm_sq = 32.0         # ||B m||^2 示意
alpha_s, beta_s = 0.1, 0.05   # 式16 缩放因子，原文未报告，示意取值
lam = alpha_s * Wd_d_sq / Wm_m_sq
eta = beta_s * Wd_d_sq / Bm_sq
print("\n=== 5. 自适应参数（式16）示意一例 ===")
print(f"lambda = {alpha_s} * {Wd_d_sq:.0f} / {Wm_m_sq:.0f} = {lam:.2f}；"
      f"验算 lambda*||W_m m||^2 = {lam*Wm_m_sq:.0f} = alpha*||W_d d||^2 = {alpha_s*Wd_d_sq:.0f}")
print(f"eta    = {beta_s} * {Wd_d_sq:.0f} / {Bm_sq:.0f} = {eta:.2f}；"
      f"验算 eta*||B m||^2 = {eta*Bm_sq:.0f} = beta*||W_d d||^2 = {beta_s*Wd_d_sq:.0f}")

# ---------- 6. 交叉梯度惩罚：夹角与模长 ----------
print("\n=== 6. 交叉梯度惩罚 |t|^2 = |g1|^2 |g2|^2 sin^2(theta) ===")
for g1n, g2n in [(1.0, 1.0), (2.0, 0.5), (10.0, 0.5)]:
    row = [g1n**2 * g2n**2 * np.sin(np.deg2rad(t))**2
           for t in (0, 15, 30, 45, 90)]
    print(f"|g1|={g1n:5.1f}, |g2|={g2n:.1f}: theta=0/15/30/45/90 度惩罚 = "
          + ", ".join(f"{v:.4f}" for v in row))
# 投影几何一例：g2 沿 x 轴，g1 与之成 45 度
g1 = np.array([1.0, 1.0]); g2 = np.array([1.0, 0.0])
tz = g1[0] * g2[1] - g1[1] * g2[0]
grad_g1 = 2 * (np.dot(g2, g2) * g1 - np.dot(g1, g2) * g2)
print(f"g1=(1,1), g2=(1,0): t_z={tz:.1f}, |t|^2={tz**2:.1f}; "
      f"d|t|^2/dg1 = ({grad_g1[0]:.1f}, {grad_g1[1]:.1f})"
      f"（纯垂直于 g2 的分量）")

# ---------- 配图 1：权重曲线 ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
zz = np.linspace(0, 9.6, 400)
axes[0].plot(1/(zz+z0)**(beta/2), zz, label="eq.5  w(z)")
axes[0].plot(1/(zz+z0)**beta, zz, "--", label="eq.5  w(z)$^2$ (penalty)")
w6_curve = 1/(zz+z0)**(beta/2) / (H-zz-z0)**(beta/2)
axes[0].plot(w6_curve/w6_curve.max()*2, zz, label="eq.6  w(z) (rescaled)")
axes[0].axhline(z_star, color="gray", lw=0.8, ls=":")
axes[0].annotate(f"lightest at z*={z_star:.2f} km", (0.05, z_star+0.3), fontsize=8)
axes[0].invert_yaxis(); axes[0].set_xlabel("weight"); axes[0].set_ylabel("depth z (km)")
axes[0].set_title("Depth weights (beta=2, z0=0.25, H=10)"); axes[0].legend(fontsize=8)
axes[0].set_xlim(0, 4.2)
mm = np.logspace(-4, 0.5, 400)
axes[1].loglog(mm, e8/(mm**2+e8)**2, label="eq.8 form  e/(m$^2$+e)$^2$")
axes[1].loglog(mm, 2*e11**2/(mm**2+e11**2)**2, "--",
               label="eq.11 form  2e$^2$/(m$^2$+e$^2$)$^2$")
axes[1].axvline(0.01, color="gray", lw=0.8, ls=":")
axes[1].annotate("threshold |m|=0.01", (0.012, 1e2), fontsize=8)
axes[1].set_xlabel("|m| (model value)"); axes[1].set_ylabel("IRLS weight (penalty coefficient)")
axes[1].set_title("L0 IRLS weights: big |m| -> light penalty"); axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("/home/hatch/workspace/knowledge-notes/assets/yanggao-weights.svg")
print("\nfigure saved: yanggao-weights.svg")

# ---------- 配图 2：交叉梯度几何 ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
ax = axes[0]
for vec, lab, col in [(g2, "g2 = grad m2", "tab:blue"),
                      (g1, "g1 = grad m1", "tab:red")]:
    ax.annotate("", xy=vec, xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=col, lw=2))
    ax.text(vec[0]*1.05, vec[1]*1.05+0.05, lab, color=col, fontsize=9)
# g1 在 g2 方向的投影与垂直分量
proj = np.dot(g1, g2)/np.dot(g2, g2)*g2
ax.plot([proj[0], g1[0]], [proj[1], g1[1]], "k--", lw=1.2)
ax.annotate("perpendicular part\n(penalized, gradient pushes it out)",
            xy=(1.02, 0.5), fontsize=8)
th = np.linspace(0, np.pi/4, 50)
ax.plot(0.45*np.cos(th), 0.45*np.sin(th), "gray")
ax.text(0.5, 0.12, "theta", fontsize=9)
ax.set_xlim(-0.2, 1.6); ax.set_ylim(-0.2, 1.5); ax.set_aspect("equal")
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.set_title("Cross-gradient geometry: only direction mismatch counts")
ax.grid(alpha=0.3)
theta = np.linspace(0, 180, 361)
for g1n, g2n, lab in [(1, 1, "|g1|=|g2|=1"), (2, 0.5, "|g1|=2, |g2|=0.5"),
                      (10, 0.5, "|g1|=10, |g2|=0.5 (x25)")]:
    axes[1].plot(theta, g1n**2*g2n**2*np.sin(np.deg2rad(theta))**2, label=lab)
axes[1].set_xlabel("angle between gradients theta (deg)")
axes[1].set_ylabel("|t|^2 penalty (per cell)")
axes[1].set_title("Penalty = |g1|^2 |g2|^2 sin^2(theta)")
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig("/home/hatch/workspace/knowledge-notes/assets/cross-gradient-geometry.svg")
print("figure saved: cross-gradient-geometry.svg")
```

![SVGD 两粒子速度场分解与多粒子轨迹、KL 下降（代码生成）](../assets/svgd-variational.svg)

![深度权重 U 形惩罚与 IRLS 权重衰减（代码生成）](../assets/yanggao-weights.svg)

![交叉梯度几何——夹角、垂直分量与 sin^2 惩罚（代码生成）](../assets/cross-gradient-geometry.svg)
