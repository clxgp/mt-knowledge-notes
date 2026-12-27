# SVGD 精读稿与深化补充稿公式审计（上传学习网站前）

审计对象（只读，未改原稿与网站）：

- 精读稿：`~/workspace/your_files/paper-study-20261224/01-ggag353-SVGD三维贝叶斯反演-中文精读与公式推导.md`（下称「精读稿」）
- 深化补充稿第一部分 SVGD：`~/workspace/your_files/paper-study-20261224/05-深化补充-SVGD与阳高权重交叉梯度.md`（下称「补充稿」）

## 总判定

用户交付后追问的三点，在原稿中的完整程度：

| 追问 | 原稿状态 | 本审计处理 |
|---|---|---|
| (1) 密度变换 $q_T(T(m))=q(m)/\lvert\det(I+\varepsilon\nabla\phi(m))\rvert$ 的证明 | **部分有**：补充稿 §2 给了质量守恒的直觉陈述和一维类比，但没有从任意区域的概率守恒推出公式，也没说清求值点与可逆性条件 | 条目 1 给可直接插入的完整证明 |
| (2) $\frac{\mathrm{d}}{\mathrm{d}\varepsilon}\log\pi(m+\varepsilon\phi)$ 在 $\varepsilon=0$ 如何变成 $\nabla\log\pi(m)\cdot\phi(m)$ | **部分有**：补充稿 §3 用一行写出分量求和，但没点明 $\phi(m)$ 在求导时是固定向量，也没有数值验算 | 条目 2 给分量推导 + 2D 小例子验算 |
| (3) 两种散度 $\nabla\cdot\phi$ 与 $\nabla\cdot(\sigma E)$ 的区别 | **缺失**：两稿只讲了 SVGD 的散度（熵项），完全没有与 3D MT 正演的 $\nabla\cdot(\sigma E)\ne0$ 对照 | 条目 3 给对照表 |

逐式核查结论（符号/维度/跳步）：KL 变分求导、Stein 恒等式、核函数梯度符号、logit 导数、伴随梯度符号在各自声明的约定下**均正确**；但有四处必须在上传前修正或澄清——(a) 排斥力「距离越近推力越强」的单调性表述错误（条目 8）；(b) 精读稿 3.7 节带宽量级账与式 (12) 的高斯核不一致（条目 9）；(c) 两稿 Jacobian 布局约定互为转置（条目 4）；(d) 「均匀先验」在哪个变量空间均匀，两稿说法互相矛盾（条目 10）。其余为逻辑跳步的补桥（条目 5–7、11、12）。

以下共 12 条。每条含锚点标题、缺口、可直接插入的中文 Markdown（公式 $...$/$$...$$）。插入段不含任何编造的论文数值；原文未报告量（步长调度、上下界数值、带宽的对数底/中位数定义/是否每步更新）只标注待核，不代填。

---

## 条目 1：密度变换公式的完整证明（质量守恒 + Jacobian 体积缩放）

- **锚点**：补充稿「### 2. 变换下密度怎么变：换元与 $\log\det$ 展开」中 $q_{\boldsymbol{T}}(\boldsymbol{T}(\boldsymbol{m}))$ 公式之后；精读稿「### 3.5 输运视角与 Stein 恒等式：式 (7)–(10)」式 (7) 之后可加交叉引用。
- **缺口**：原稿直接陈述「质量不变，所以新密度被体积膨胀因子稀释」，这是结论的复述而非证明；且没警告分母的求值点是旧变量 $\boldsymbol{m}$ 而非新变量 $\boldsymbol{y}$，读者容易把公式写错点。用户追问 (1) 正是卡在这里。

**可直接插入：**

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

---

## 条目 2：$\frac{\mathrm{d}}{\mathrm{d}\varepsilon}\log\pi(\boldsymbol{m}+\varepsilon\boldsymbol{\phi})$ 的链式法则分量形式 + 2D 验算

- **锚点**：补充稿「### 3. KL 对 $\varepsilon$ 求导：逐步代数」第三项的链式法则一行处，展开替换或紧随其后插入。
- **缺口**：原稿一行写出 $\sum_a\frac{\partial\log\pi}{\partial m_a}\phi_a$，但没点明关键前提——求导时基点 $\boldsymbol{m}$ 固定、$\boldsymbol{\phi}(\boldsymbol{m})$ 是一个固定向量（不是随 $\varepsilon$ 变的函数），所以不需要对 $\boldsymbol{\phi}$ 求导。用户追问 (2) 正是卡在这里；这也与流方程 $\dot{\boldsymbol{m}}(t)=\boldsymbol{\phi}(\boldsymbol{m}(t))$（速度随位置变）形成对照，SVGD 一步是欧拉步。

**可直接插入：**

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

---

## 条目 3：两种散度对照——SVGD 的 $\nabla\cdot\boldsymbol{\phi}$ 与 MT 正演的 $\nabla\cdot(\sigma\boldsymbol{E})$

- **锚点**：补充稿「### 3. KL 对 $\varepsilon$ 求导」散度项物理读法段之后（或「#### Stein 恒等式」小节末）；精读稿「### 3.2 正演与似然：式 (1)、(2)」正演方程段后可加一句交叉引用。
- **缺口**：两稿只讲 SVGD 散度是熵扩张项，未与 Guo Yu 3D MT 正演论文中 $\nabla\cdot(\sigma\boldsymbol{E})\ne0$ 的散度问题对照。两者共用散度算子 $\nabla\cdot$，但作用的场、所在的空间、期望的取值完全不同，混淆会把「想要的膨胀」误读成「要压到零的误差」。

**可直接插入：**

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

---

## 条目 4：Jacobian 布局统一 + 式 (8)/(10) 记号展开

- **锚点**：精读稿「### 3.5 输运视角与 Stein 恒等式：式 (7)–(10)」式 (9) 后的维度拆解段与式 (10)。
- **缺口**：精读稿取 $(\nabla\boldsymbol{\phi})_{ab}=\partial\phi_b/\partial m_a$，补充稿 §2 取 $(\nabla\boldsymbol{\phi})_{ab}=\partial\phi_a/\partial m_b$，互为转置。补充稿已声明差异，但两稿同站发布时读者并排看会以为有一处写错。此外精读稿式 (8) 写 $\nabla_\varepsilon\mathrm{KL}$（标量导数误用梯度记号），式 (10) 写 $\mathcal{A}_p k(\boldsymbol{m}',\cdot)$——Stein 算子 $\mathcal{A}_p$ 作用在向量场上，$k$ 是标量函数，此写法是速记，未展开会卡住读者。迹与行列式在两种布局下相同，所以全部结论不受影响，但记号须统一。

**可直接插入（替换精读稿 3.5 节相应段落）：**

> 布局约定（全站统一）：$(\nabla\boldsymbol{\phi})_{ab}=\frac{\partial\phi_a}{\partial m_b}$，行指标 $a$ 是输出分量、列指标 $b$ 是输入分量，与正演 Jacobian $J_{sa}=\partial f_s/\partial m_a$（行=输出、列=输入）同一约定。式 (9) 中 $\nabla_{\boldsymbol{m}}\log\pi$ 是 $M$ 维列向量、$\boldsymbol{\phi}^{\top}$ 是行向量，外积 $\nabla\log\pi\,\boldsymbol{\phi}^{\top}$ 是 $M\times M$ 矩阵，$\nabla\boldsymbol{\phi}$ 是 $\boldsymbol{\phi}$ 的 Jacobian 矩阵。取迹后 $\mathrm{tr}(\nabla\log\pi\,\boldsymbol{\phi}^{\top})=\sum_a\frac{\partial\log\pi}{\partial m_a}\phi_a=\nabla\log\pi\cdot\boldsymbol{\phi}$，$\mathrm{tr}(\nabla\boldsymbol{\phi})=\sum_a\frac{\partial\phi_a}{\partial m_a}=\nabla\cdot\boldsymbol{\phi}$，式 (8) 即
>
> $$\left.\frac{\mathrm{d}}{\mathrm{d}\varepsilon}\mathrm{KL}[q_{\boldsymbol{T}}\,\|\,\pi]\right|_{\varepsilon=0}=-\mathbb{E}_q\big[\nabla\log\pi(\boldsymbol{m})\cdot\boldsymbol{\phi}(\boldsymbol{m})+\nabla\cdot\boldsymbol{\phi}(\boldsymbol{m})\big].$$
>
> 式 (10) 的 $\boldsymbol{\phi}^*\propto\mathbb{E}_{\boldsymbol{m}'\sim q}[\mathcal{A}_p k(\boldsymbol{m}',\cdot)]$ 是速记：Stein 算子实际作用在「核函数乘单位向量」的向量场上，展开后最优速度场在任意点 $\boldsymbol{m}$ 的取值为
>
> $$\boldsymbol{\phi}^*(\boldsymbol{m})\propto\mathbb{E}_{\boldsymbol{m}'\sim q}\big[k(\boldsymbol{m}',\boldsymbol{m})\,\nabla_{\boldsymbol{m}'}\log\pi(\boldsymbol{m}')+\nabla_{\boldsymbol{m}'}k(\boldsymbol{m}',\boldsymbol{m})\big],$$
>
> 两个梯度都对第一个变量 $\boldsymbol{m}'$ 求。这一展开的推导（RKHS 再生性 + Cauchy–Schwarz）见深化补充稿第 4 节。

---

## 条目 5：KL 求导的正则条件 + 经验分布代入的逻辑桥

- **锚点**：补充稿「### 3. KL 对 $\varepsilon$ 求导：逐步代数」开头与「### 5. 有限粒子：式 (11) 与矩阵形式」开头之间。
- **缺口**：两处跳步。其一，KL 求导把导数移进期望号内，默认了可微与可积条件，未声明。其二、更实质：推导中的 $q$ 是有密度的光滑分布，而算法里 $q$ 只有 $n$ 个粒子的经验分布 $\hat{q}=\frac{1}{n}\sum_j\delta_{\boldsymbol{m}_j}$——点质量混合没有密度，$\mathrm{KL}[\hat{q}\,\|\,\pi]$ 按密度积分的定义并不有限，熵为负无穷。式 (11) 是把经验分布代入**速度场公式**（期望变粒子平均），不是对经验分布的 KL 求梯度。补充稿 §4 末与 §8 提到了近似误差，但没有把这层逻辑关系说破，读者容易把下降保证 $\frac{\mathrm{d}}{\mathrm{d}\varepsilon}\mathrm{KL}=-\|\boldsymbol{g}\|_{\mathcal{H}}^2$ 直接套到 50 个粒子上。

**可直接插入：**

> **推导成立的条件，以及从光滑 $q$ 到有限粒子的桥。** 上面的求导默认了三件事：$\boldsymbol{\phi}$ 光滑且导数有界、$\varepsilon$ 足够小使 $\boldsymbol{T}$ 可逆（条目 1 的密度变换才成立）；$q$ 在 $\pi$ 为零处不放质量（否则 $\mathrm{KL}[q\,\|\,\pi]=+\infty$，谈不上导数）；被积函数对 $\varepsilon$ 的导数可积，从而导数可以移进期望号内。在这些条件下 $\left.\frac{\mathrm{d}}{\mathrm{d}\varepsilon}\mathrm{KL}\right|_0=-\mathbb{E}_q[\nabla\log\pi\cdot\boldsymbol{\phi}+\nabla\cdot\boldsymbol{\phi}]$ 是严格的。
>
> 但算法中的 $q$ 并不是光滑分布，而是 $n$ 个粒子的经验分布 $\hat{q}=\frac{1}{n}\sum_{j=1}^{n}\delta_{\boldsymbol{m}_j}$。点质量混合没有密度函数，$\mathrm{KL}[\hat{q}\,\|\,\pi]$ 按 $\int q\log\frac{q}{\pi}$ 的定义不有限，所以式 (11) **不是**对经验分布的 KL 求梯度，而是把经验分布代入光滑情形推出的**速度场公式**：期望 $\mathbb{E}_{\boldsymbol{m}'\sim q}$ 换成粒子平均 $\frac{1}{n}\sum_j$，在每个粒子处求值得到它的速度。核函数在这里起了隐式平滑的作用——速度场是 $n$ 个核函数的叠加，本身光滑。于是下降保证的准确读法是：粒子数趋于无穷、步长趋于零时，经验分布沿 KL 梯度流演化；有限 $n$（原文 $n=50$）加有限步长时，每步 KL 是否真降取决于粒子近似误差与步长，原文未报告步长调度，这条保证只能按一阶、近似的意义读。

---

## 条目 6：Stein 恒等式的边界项显式形式

- **锚点**：补充稿「#### Stein 恒等式：为什么 $q=\pi$ 时导数为零」。
- **缺口**：原稿写「设 $\phi_a\pi$ 在无穷远衰减得够快、边界项为零」，但没写出边界项长什么样，读者无法判断条件何时被破坏。尤其与 logit 有界变换相关：若在有界的 $\boldsymbol{m}$ 空间（盒式先验）里直接用 Stein 恒等式，边界项一般不为零；在无约束的 $\boldsymbol{\theta}$ 空间里用，则要看 $\pi_{\boldsymbol{\theta}}$ 的尾部与 $\boldsymbol{\phi}$ 的增长。

**可直接插入：**

> **边界项的显式形式。** 分部积分先在有限球 $\lvert\boldsymbol{m}\rvert\le R$ 上做，第 $a$ 个分量给出
>
> $$\int_{\lvert\boldsymbol{m}\rvert\le R}\pi\,\frac{\partial\phi_a}{\partial m_a}\,\mathrm{d}\boldsymbol{m}=\int_{\lvert\boldsymbol{m}\rvert=R}\pi\,\phi_a\,n_a\,\mathrm{d}S-\int_{\lvert\boldsymbol{m}\rvert\le R}\phi_a\,\frac{\partial\pi}{\partial m_a}\,\mathrm{d}\boldsymbol{m},$$
>
> 其中 $n_a$ 是球面外法向的第 $a$ 个分量，$\mathrm{d}S$ 是球面面积元。Stein 恒等式成立的条件就是 $R\to\infty$ 时第一项（边界项）趋于零，即 $\pi(\boldsymbol{m})\boldsymbol{\phi}(\boldsymbol{m})$ 在无穷远衰减得比球面面积 $R^{M-1}$ 的增长更快。两个实际提醒：其一，若直接在有界参数盒 $(a_i,b_i)$ 内的 $\boldsymbol{m}$ 空间使用恒等式，边界是盒面而非无穷远，$\pi$ 在盒面内侧一般不为零，边界项不消失，恒等式不成立——这正是原文先用式 (13) 把参数搬到无约束 $\boldsymbol{\theta}$ 空间再跑 SVGD 的数学理由之一。其二，搬到 $\boldsymbol{\theta}$ 空间后仍要核对尾部：$\pi_{\boldsymbol{\theta}}$ 在 $\theta_i\to\pm\infty$ 时的衰减由 logit 的 Jacobian 因子决定（见条目 10），速度场 $\boldsymbol{\phi}$ 若在尾部增长过快，边界项同样可能不消失；RKHS 单位球约束下 $\boldsymbol{\phi}$ 的增长受核控制，这是选 RKHS 的又一层理由。

---

## 条目 7：RKHS 导数再生性中核函数的求导槽位（符号陷阱）

- **锚点**：补充稿「### 4. 在 RKHS 里选最优速度场：再生性与 Cauchy–Schwarz」导数版再生性一句与式 (10) 之间。
- **缺口**：原稿写 $\frac{\partial f(\boldsymbol{m}')}{\partial m'_a}=\langle f,\,\frac{\partial k(\cdot,\boldsymbol{m}')}{\partial m'_a}\rangle_{\mathcal{H}}$，其中 $\partial/\partial m'_a$ 作用在核的**第二个**变量上；随后式 (10) 出现 $\nabla_{\boldsymbol{m}'}k(\boldsymbol{m}',\boldsymbol{m})$，梯度作用在**第一个**变量上。两步之间靠核的对称性换位，原稿只对 $k$ 本身提了对称性，没对导数提，读者很容易把符号弄反——因为对 RBF 核，$\nabla_{\boldsymbol{m}'}k(\boldsymbol{m}',\boldsymbol{m})=-\nabla_{\boldsymbol{m}}k(\boldsymbol{m}',\boldsymbol{m})$，槽位错了排斥项就变吸引项。

**可直接插入：**

> **核函数导数的槽位记号。** 核 $k(\boldsymbol{x},\boldsymbol{y})$ 有两个变量，记 $\partial_1$ 为对第一个变量求导、$\partial_2$ 为对第二个变量求导。导数版再生性说的是
>
> $$\frac{\partial f(\boldsymbol{m}')}{\partial m'_a}=\big\langle f,\ \partial_{2,a}\,k(\cdot,\boldsymbol{m}')\big\rangle_{\mathcal{H}},$$
>
> 即代表元里出现的是对**第二个**槽位的导数。把代表元 $\boldsymbol{g}$ 在点 $\boldsymbol{m}$ 求值，排斥部分出现 $(\partial_{2,a}k)(\boldsymbol{m},\boldsymbol{m}')$（对第二个槽位、即 $\boldsymbol{m}'$ 求导，在 $(\boldsymbol{m},\boldsymbol{m}')$ 处取值）。RBF 核对称，$k(\boldsymbol{x},\boldsymbol{y})=k(\boldsymbol{y},\boldsymbol{x})$，对恒等式两边求导得换位关系
>
> $$(\partial_{2,a}k)(\boldsymbol{x},\boldsymbol{y})=(\partial_{1,a}k)(\boldsymbol{y},\boldsymbol{x})=-(\partial_{1,a}k)(\boldsymbol{x},\boldsymbol{y}),$$
>
> 于是 $(\partial_{2,a}k)(\boldsymbol{m},\boldsymbol{m}')=(\partial_{1,a}k)(\boldsymbol{m}',\boldsymbol{m})=\frac{\partial k(\boldsymbol{m}',\boldsymbol{m})}{\partial m'_a}$，这正是式 (10)、(11) 中 $\nabla_{\boldsymbol{m}'}k(\boldsymbol{m}',\boldsymbol{m})$ 的来历：梯度对第一个槽位求、第一个槽位放的是求和粒子 $\boldsymbol{m}'$。符号自检：$\nabla_{\boldsymbol{m}'}k(\boldsymbol{m}',\boldsymbol{m})=\frac{\boldsymbol{m}-\boldsymbol{m}'}{h^2}k$，方向由 $\boldsymbol{m}'$ 指向 $\boldsymbol{m}$，把粒子 $\boldsymbol{m}$ 推离 $\boldsymbol{m}'$，是排斥；若误写成 $\nabla_{\boldsymbol{m}}k(\boldsymbol{m}',\boldsymbol{m})$，方向恰好反过来，排斥变吸引，粒子会互相塌缩。实现时这是最值得用两粒子手算（补充稿第 7 节）验一遍的符号。

---

## 条目 8：排斥力大小的非单调性（修正「距离越近推力越强」）

- **锚点**：精读稿「### 3.6 SVGD 粒子更新：式 (11)，全文的心脏」排斥项段；补充稿「### 5. 有限粒子：式 (11) 与矩阵形式」核梯度段与「### 7. 手算例子」末段。
- **缺口**：精读稿写「距离越近 $k$ 越大、推力越强」，补充稿第 7 节写「排斥项随距离缩短而增强（$k$ 变大）」。这只在距离大于带宽时成立。排斥向量大小是 $\frac{r}{h^2}\exp\left(-\frac{r^2}{2h^2}\right)$（$r$ 为粒子间距），在 $r=h$ 处最大，$r\to0$ 时趋于零——两个粒子重合时互斥力恰为零。原表述会误导读者对近距离行为的理解，也掩盖了重合粒子永不分离这一确定性更新的退化情形。核梯度公式本身与符号无误，错的只是单调性叙述。

**可直接插入（替换精读稿 3.6 节排斥项段的相应句子）：**

> 排斥项的大小需要单独看。单个粒子对的排斥向量为 $\frac{\boldsymbol{m}_i-\boldsymbol{m}_j}{h^2}k(\boldsymbol{m}_j,\boldsymbol{m}_i)$，其模长只依赖间距 $r=\lVert\boldsymbol{m}_i-\boldsymbol{m}_j\rVert$：
>
> $$\big\lVert\nabla_{\boldsymbol{m}_j}k(\boldsymbol{m}_j,\boldsymbol{m}_i)\big\rVert=\frac{r}{h^2}\exp\left(-\frac{r^2}{2h^2}\right).$$
>
> 这个函数在 $r=0$ 处为零，随 $r$ 增大先升后降，在 $r=h$ 处取最大值 $\frac{1}{h}e^{-1/2}\approx0.61/h$，$r\gg h$ 后指数衰减。所以「距离越近推力越强」只在 $r>h$ 的一侧成立；粒子已经靠得比带宽更近时，再靠近推力反而减弱，重合时严格为零。物理图像是：排斥力是一个以带宽 $h$ 为作用半径的「软球」势的梯度，球心处势最平、力为零。推论：两个初始位置完全重合的粒子，驱动项相同、互斥为零、受其他粒子的力也相同，在确定性更新下将永远重合——SVGD 没有随机扰动来打破这种对称性，初始化时粒子互不重合是必要条件（高斯随机初始化下重合概率为零，但近重合的粒子对分离得很慢）。

---

## 条目 9：带宽量级账与式 (12) 的一致性 + 距离的维度缩放

- **锚点**：精读稿「### 3.7 核函数与带宽：式 (12)」；补充稿「### 5. 有限粒子：式 (11) 与矩阵形式」带宽段。
- **缺口**：精读稿转述带宽理由时写 $\sum_j k(\boldsymbol{m}_i,\boldsymbol{m}_j)\approx n\exp(-\tilde{d}/h)\approx1$，其中 $\exp(-\tilde{d}/h)$ 与式 (12) 的高斯核 $\exp\left(-\frac{\lVert\boldsymbol{m}-\boldsymbol{m}'\rVert^2}{2h^2}\right)$ 不一致：按式 (12)，间距恰为中位数 $\tilde{d}$、$h=\tilde{d}/\log n$ 时核权重是 $\exp\left(-\frac{(\log n)^2}{2}\right)$，$n=50$ 时约 $4.8\times10^{-4}$（补充稿第 5 节算对了），而 $\exp(-\tilde{d}/h)=\exp(-\log n)=1/n=0.02$，两者差约 40 倍。且 $\sum_j k$ 含自作用项 $k(\boldsymbol{m}_i,\boldsymbol{m}_i)=1$，求和约 1 本身不能说明量级平衡。此外两稿未声明：$\log$ 的底、中位数是否只取 $i<j$ 的粒子对、$h$ 是否每步重算（补充稿数值例子每步更新，精读稿工作流未提）——这三点原文/代码口径须核对后才能写死，本审计不代填。另缺维度缩放说明：$\lVert\boldsymbol{m}-\boldsymbol{m}'\rVert$ 是 $M$ 个网格差异的平方和开方，与单网格对数电阻率差不是同一量级。

**可直接插入（替换精读稿 3.7 节带宽理由句，并补维度说明）：**

> 带宽 $h=\tilde{d}/\log n$ 的量级账要按式 (12) 的高斯核算。间距恰为中位数 $\tilde{d}$ 的粒子对，核权重为
>
> $$k=\exp\left(-\frac{\tilde{d}^2}{2h^2}\right)=\exp\left(-\frac{(\log n)^2}{2}\right),$$
>
> 若 $\log$ 为自然对数，$n=50$ 时 $\log n\approx3.91$，$k\approx4.8\times10^{-4}$，即相距中位数距离的粒子对几乎不相互作用；真正相互作用的是间距在 $h$ 量级内的近邻对与自作用项（权重恒为 1）。所以这条启发式规则的实际含义是相互作用半径随粒子群整体尺度自适应，而不是让所有粒子对的权重求和恰好等于某个常数。$\tilde{d}$ 的定义（只取 $i<j$ 的无序粒子对）、$\log$ 的底、$h$ 是否随迭代每步重算，都会改变实际带宽，复现时须与原文及所用代码口径核对。
>
> 维度缩放提醒：$\lVert\boldsymbol{m}-\boldsymbol{m}'\rVert^2=\sum_{a=1}^{M}(m_a-m'_a)^2$ 是 $M$ 个网格差异的平方和。若每个网格的对数电阻率典型相差 $\delta$，则 $\lVert\boldsymbol{m}-\boldsymbol{m}'\rVert\approx\sqrt{M}\,\delta$，带宽 $h$ 也同乘 $\sqrt{M}$ 量级。因此 $h$ 不能直接与单网格的对数电阻率差比较；要比较应先除以 $\sqrt{M}$，即看逐网格均方根距离 $\lVert\boldsymbol{m}-\boldsymbol{m}'\rVert/\sqrt{M}$ 与 $h/\sqrt{M}$。这也是高维下核权重对「差异集中在少数网格还是摊在全模型」不敏感的来源：同样的 $\lVert\boldsymbol{m}-\boldsymbol{m}'\rVert$ 可以来自一个网格差很多，也可以来自上万个网格各差一点，核函数分不出来。

---

## 条目 10：logit 变换的 Jacobian 行列式 + 「均匀先验」在哪个空间均匀

- **锚点**：精读稿「### 3.9 有界变换：式 (13)」与「### 3.6」均匀先验段；补充稿「### 6. MT 的 score、均匀先验与 logit 链式法则」。
- **缺口**：补充稿已正确指出严格变分目标 $\pi_{\boldsymbol{\theta}}$ 的 score 还差 Jacobian 修正项 $1-2s_i$，且原文是否包含未明说——这一点保留。但还有一层未挑明：精读稿 3.6 节说均匀先验「是在变换后的参数空间内理解的」、同时又说「等于一个盒式先验」，这两句互相矛盾。均匀在 $\boldsymbol{m}$ 空间（盒式先验）、均匀在 $\boldsymbol{\theta}$ 空间、均匀在电阻率 $\rho$ 空间是三个不同的先验，score 分别差不同的项；$\boldsymbol{m}$ 本身是对数电阻率时，「均匀」不指明变量就没有意义。另缺 Jacobian 行列式的显式乘积形式与 $a_i,b_i$ 的量纲提醒（$\boldsymbol{m}$ 为对数电阻率时界也是对数域的界）。

**可直接插入：**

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

---

## 条目 11：伴随梯度的符号约定与有限差分自检

- **锚点**：精读稿「### 3.8 对数后验梯度从哪来：Jacobian 与伴随法」；补充稿「### 6. MT 的 score、均匀先验与 logit 链式法则」首段。
- **缺口**：两稿的推导 $\nabla_{\boldsymbol{m}}\log p(\boldsymbol{d}_{\mathrm{obs}}\mid\boldsymbol{m})=\boldsymbol{J}^{\top}\boldsymbol{C}_d^{-1}\boldsymbol{r}$（$\boldsymbol{r}=\boldsymbol{d}_{\mathrm{obs}}-f(\boldsymbol{m})$）符号正确，但没点明与确定性反演软件输出的衔接：ModEM 类程序通常给出数据拟合目标函数的梯度，而 score 是它的负数（差符号、可能差因子 2）。符号接反时 SVGD 驱动项会把粒子推离高后验区，且排斥项照常工作，表面上粒子群仍在「动」，错误不易察觉。另：公式默认数据向量是实向量（视电阻率+相位，或阻抗实部/虚部堆叠）；若直接对复阻抗用转置公式则不对。原稿未声明这一前提。

**可直接插入：**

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

---

## 条目 12：步长 $\eta_l$ 的量纲、缩放与同步更新

- **锚点**：精读稿「### 3.1 符号表」$\eta_l$ 行与「### 3.6」式 (11)；补充稿「### 6. MT 的 score、均匀先验与 logit 链式法则」步长段。
- **缺口**：符号表把 $\eta_l$ 写成「无量纲缩放」，补充稿讲了步长过大震荡、过小费机时，但没做量纲账：速度 $\boldsymbol{\phi}$ 的两项（score 与核梯度）量纲都是 $1/[\boldsymbol{m}]$，更新 $\Delta\boldsymbol{m}=\eta_l\boldsymbol{\phi}$ 要求 $[\eta_l]=[\boldsymbol{m}]^2$。$\boldsymbol{m}$ 为对数电阻率时数值上无量纲，但换对数底或换参数缩放时最优步长按缩放因子的平方变——这直接影响把别人的步长数值搬到自己参数化下是否可用。另未声明式 (11) 是同步更新（所有粒子用旧位置算速度、同时移动），逐粒子顺序更新是另一个算法。原文步长数值与调度未报告，两稿已如实标注，保留。

**可直接插入：**

> **步长的量纲与缩放。** 速度场两项的量纲相同：score $\nabla\log\pi$ 是对数密度对 $\boldsymbol{m}$ 的导数，量纲 $1/[\boldsymbol{m}]$；核梯度 $\nabla_{\boldsymbol{m}_j}k$ 是无量纲核函数对 $\boldsymbol{m}$ 的导数，量纲也是 $1/[\boldsymbol{m}]$。更新 $\boldsymbol{m}_i\leftarrow\boldsymbol{m}_i+\eta_l\boldsymbol{\phi}(\boldsymbol{m}_i)$ 要求 $[\eta_l]\cdot[\boldsymbol{m}]^{-1}=[\boldsymbol{m}]$，即
>
> $$[\eta_l]=[\boldsymbol{m}]^2.$$
>
> $\boldsymbol{m}$ 取对数电阻率时 $[\boldsymbol{m}]$ 数值上无量纲，$\eta_l$ 看起来也无量纲，但缩放关系仍在：若参数换标度 $\boldsymbol{m}'=c\,\boldsymbol{m}$（如自然对数换常用对数，$c=1/\ln 10$），且带宽同步缩放 $h'=c\,h$，则 score 与核梯度都变为原来的 $1/c$，要走出同样的物理步长须 $\eta_l'=c^2\eta_l$。所以步长数值不能跨参数化直接搬用，比较不同实现的步长时先统一参数标度。另外注意总位移的维度效应：每网格移动 $\delta$ 时模型向量总位移 $\lVert\Delta\boldsymbol{m}\rVert\approx\sqrt{M}\,\delta$，步长是否过大应以 $\eta_l\lVert\boldsymbol{\phi}\rVert$ 相对带宽 $h$ 的大小来判断，而不是只看单网格移动量。
>
> **同步更新。** 式 (11) 中所有粒子的速度都用第 $l$ 步的旧位置 $\{\boldsymbol{m}_j^l\}$ 计算，然后同时移动到 $\{\boldsymbol{m}_i^{l+1}\}$；矩阵形式 $\boldsymbol{X}\leftarrow\boldsymbol{X}+\eta_l\boldsymbol{\Phi}$ 正是这一同步更新。若实现成逐粒子顺序更新（更新完粒子 1 立刻用新位置算粒子 2 的速度），得到的是另一个算法，排斥项的对称性被破坏，结果依赖粒子编号顺序。原文步长 $\eta_l$ 的数值与调度未报告，以上只给量纲与缩放关系，不代填数值。

---

## 上传前核对清单（非插入段）

1. 条目 8、9 含对原稿表述的**修正**（排斥单调性、带宽量级账），上传时应替换原句而非与原句并存。
2. 条目 4 要求两稿统一 Jacobian 布局；补充稿 §2 已声明与精读稿的差异，统一后该声明句可删。
3. 待核原文/代码后才能写死的口径：带宽 $h$ 的对数底、中位数粒子对定义、是否每步重算（条目 9）；均匀先验的变量空间与 score 是否含 logit Jacobian 修正（条目 10）；步长数值与调度（原文未报告，两稿已标注）。
4. 三点追问的插入位置：条目 1、2 进补充稿 §2、§3（用户卡住的正是补充稿的这两步）；条目 3 进补充稿 §3 散度段后，精读稿 3.2 节正演段加交叉引用一句即可。
