# 精读稿公式审计：FRB（ggaf162）与铜陵约束反演（geo-2024-0797）

审计对象：`your_files/paper-study-20261221/` 两份中文精读稿。对照站上已有纯推导章 `notes/mt/fast-robust-bootstrap.md`、`notes/mt/tongling-constrained-inversion.md`：双权权重求导、远参考互谱直觉、不动点一阶展开主线、交叉梯度 $\sin^2\phi$ 恒等式、GFCM 隶属度/中心更新、Gauss–Newton 方程读法等站上已有内容**不再重复**。以下每条只补原稿与站上都缺的缺口；补充段均可直接插入原稿对应锚点之后，统一标注「原理补充」，不冒充论文报告的做法或数值。原稿未报告的量（$c$、$b_0$ 数值、$\eta_j$ 等）只指出缺失，不编造。

---

## A. Usui et al. 快速稳健自助法（9 条）

### F1. 锚点：1.2.1 M 估计器远参考法（式 2–8）
**缺口**：式 (2) 只给了互谱消偏差的直觉，没说它解的是什么方程、分母矩阵何时不可逆，初学者会误以为它是普通最小二乘。

**可插入补充（原理补充）**：

> 式 (2) 不是最小二乘的正规方程，而是**工具变量（instrumental variables）估计方程**：要求参考场与残差不相关，
> $$\sum_{i=1}^n\big(E_{x,i}-\hat{\mathbf Z}_x\mathbf B_i\big)\mathbf B_{r,i}^{H}=0
> \;\Longrightarrow\;
> \hat{\mathbf Z}_x\Big(\sum_i\mathbf B_i\mathbf B_{r,i}^{H}\Big)=\sum_i E_{x,i}\mathbf B_{r,i}^{H},$$
> 右乘逆矩阵即得式 (2)。注意分母 $\sum_i\mathbf B_i\mathbf B_{r,i}^{H}$ 一般**不是 Hermite 矩阵**（本地场与参考场不对称），可逆条件是它与参考场张成的两个极化方向都有足够相干信号；参考场若只有一个极化方向占优，该矩阵接近奇异，$\hat{\mathbf Z}_x$ 的方差会爆炸——这与权重无关，FRB 也救不了。标量小例子：真值 $Z=2$，本地磁场信号方差 1、噪声方差 1 且与信号独立，电场 $E=2B^{\text{信号}}+$ 独立噪声。用自谱估计 $\mathbb E[B^*E]/\mathbb E|B|^2=2/2=1$，被压低一半；用与本地噪声独立的参考场 $B_r$，$\mathbb E[B_r^*E]/\mathbb E[B_r^*B]=2/1=2$，无偏。电场自身噪声与 $B_r$ 不相关，所以不产生偏差，只增大方差——远参考消的是磁场噪声的偏差，不是全部噪声。

### F2. 锚点：1.2.1 权重与尺度（式 5–8）
**缺口**：$w=\rho'(|R_i|/s)/(|R_i|/s)$ 与 $\nu$ 在 $R_i=0$ 处都是 $0/0$ 形式未交代极限；$c$、$b_0$ 的数值精读稿未给出，权重不可复现。

**可插入补充（原理补充）**：

> 两处 $0/0$ 都要用极限理解。$|R_i|\to0$ 时 $\rho(x)\approx x^2/2$，故 $w_i=(1-(|R_i|/cs)^2)^2\to1$（残差为零的段权重最大，合理）；$\nu(|R_i|,s)=\rho(|R_i|/s)s^4/|R_i|^2\to s^2/2$。量纲检查：$s$ 与残差 $R_i$ 同量纲（电场量纲），$\nu$ 是 $s^2$ 量纲，式 (7) 两边都是 $s^2$，$b_0$ 无量纲；把式 (7) 改写为 $\frac1n\sum_i\nu(|R_i|,s)/s^2=b_0$ 可见 $b_0$ 的作用是「校准」：当残差模长服从假定的 Rayleigh 分布时，左端期望恰为 $b_0$，于是 $s$ 估的是该分布的尺度。$c$ 无量纲，阈值是 $cs$ 即「几个尺度以外算异常」。**精读稿未报告 $c$ 与 $b_0$ 的具体数值**（原文应有），复现权重前须回原文核对，不能套用实数回归的常用 $c=4.685$——那是实高斯残差的校准，复残差模长（Rayleigh）不同。

### F3. 锚点：1.2.3 第 5 步 M 估计器参数向量（式 26–28）
**缺口**：式 (28) 中 $\mathbf z$ 未定义、$\partial s/\partial s$ 分子分母同名混淆，且没说清 5 维是「每行」而非整个 $\hat{\mathbf Z}$。

**可插入补充（原理补充）**：

> 把一步更新映射写成 $G(\boldsymbol\theta)=(G_{\mathbf z}(\mathbf u,s),\,G_s(\mathbf u,s))$：$G_{\mathbf z}\in\mathbb R^4$ 是用当前权重重算的阻抗行（实部/虚部），$G_s\in\mathbb R$ 是用式 (7) 重算的尺度。式 (28) 的 $\partial\mathbf z/\partial\mathbf u^\top$ 应读作 $\partial G_{\mathbf z}/\partial\mathbf u^\top$（$4\times4$），$\partial\mathbf z/\partial s$ 是 $4\times1$，$\partial s/\partial\mathbf u^\top$ 是 $1\times4$，$\partial s/\partial s$ 是标量 $\partial G_s/\partial s$——分子是「更新后的 $s$」、分母是「输入的 $s$」，是两个不同的量。还要注意：$x$ 行与 $y$ 行各有一套 $(\mathbf u,s)$，即每个频点跑**两次** 5 维 FRB；两行之间的误差相关性（$\hat Z_{xy}$ 与 $\hat Z_{yx}$ 的协方差）不在这个框架内，合并成单个 $\delta|Z|$ 时默认丢弃。

### F4. 锚点：1.2.2 RRMS 估计器（式 9–18）
**缺口**：$\hat{\mathbf U},\hat{\mathbf V}$ 的加权更新式（式 11）被跳过；式 (15) 分母的 $/4$ 只说「来自维数 4」；$\delta_i$ 与 $s$ 的量纲、RRMS 的 $b_0$ 是否随维数改变均未交代。

**可插入补充（原理补充）**：

> 与式 (4) 同型，$\hat{\mathbf U},\hat{\mathbf V}$ 的一步更新应是四维因变量 $\mathbf Y_i=(\mathbf E_i;\mathbf B_i)$ 对参考场的加权工具变量回归（原理补充，具体符号以原文式 11 为准）：
> $$\begin{pmatrix}\hat{\mathbf U}\\\hat{\mathbf V}\end{pmatrix}=\Big(\sum_i w_i\mathbf Y_i\mathbf B_{r,i}^{H}\Big)\Big(\sum_i w_i\mathbf B_{r,i}\mathbf B_{r,i}^{H}\Big)^{-1},\qquad w_i=w(\delta_i,s).$$
> 式 (15) 的 $/4$ 可由迹恒等式看清：分子矩阵记 $\mathbf A=\sum_i w_i D(\mathbf R_i\mathbf R_i^H)$，则 $\mathrm{tr}(\mathbf C^{-1}\mathbf A)=\sum_i w_i\delta_i^2$（因为 $\delta_i^2=\sum_k|R_{ik}|^2/C_{kk}$）；除以分母 $\sum_i w_i(\delta_i/s)^2/4$ 后 $\mathrm{tr}(\mathbf C^{-1}\mathbf C_{\text{新}})=4s^2$，即归一化使四个分量的平均马氏距离平方等于 $s^2$，$/4$ 正是「对 4 个复分量取平均」。量纲上 $\mathbf C$ 经 $|\mathbf C|=1$ 归一化后对角元不再是各分量方差本身，$\delta_i$ 与 $s$ 单独看量纲不干净，但权重只用无量纲比值 $\delta_i/s$，结论不受影响。另外 $\delta_i$ 是 4 维复残差（8 个实自由度）的模长，高斯假设下服从 $\chi_8$ 型分布而非 M 估计器的 Rayleigh（$\chi_2$），校准常数 $b_0$ 原则上应随维数改变；精读稿未说明 RRMS 的 $b_0$ 取法，须核原文。

### F5. 锚点：1.2.3 第 3–4 步泰勒展开与自助搬运（式 22–25）
**缺口**：式 (22) 左端为何是 $\hat{\boldsymbol\theta}$ 而非 $G(\hat{\boldsymbol\theta})$ 被跳过；$\sqrt n$ 如何在式 (23)→(25) 中消失未交代；FRB 与一步牛顿法的等价关系未点明。

**可插入补充（原理补充）**：

> 式 (22) 的来历是把 $G(\hat{\boldsymbol\theta})$ 在真值 $\boldsymbol\theta$ 处展开，再用不动点条件 $G(\hat{\boldsymbol\theta})=\hat{\boldsymbol\theta}$ 替换左端：
> $$\hat{\boldsymbol\theta}=G(\hat{\boldsymbol\theta})\approx G(\boldsymbol\theta)+\nabla G(\boldsymbol\theta)(\hat{\boldsymbol\theta}-\boldsymbol\theta).$$
> 注意 $G$ 本身依赖数据，$G(\boldsymbol\theta)$ 是「拿同一批数据、从真值出发走一步」的结果，它的随机性来自数据。从自助世界看，校正公式 (25) 正是对方程 $F^{\#}(\boldsymbol\theta)=\boldsymbol\theta-G^{\#}(\boldsymbol\theta)=0$ 从 $\hat{\boldsymbol\theta}$ 出发走**一步牛顿法**，只是把牛顿法需要的雅可比 $\nabla G^{\#}(\hat{\boldsymbol\theta})$（每个重抽样都要算）换成原始数据的 $\nabla G(\hat{\boldsymbol\theta})$（只算一次）：
> $$\hat{\boldsymbol\theta}-[\mathbf I-\nabla G(\hat{\boldsymbol\theta})]^{-1}\big(\hat{\boldsymbol\theta}-G^{\#}(\hat{\boldsymbol\theta})\big)=\hat{\boldsymbol\theta}+[\mathbf I-\nabla G(\hat{\boldsymbol\theta})]^{-1}\big(\hat{\boldsymbol\theta}^{1,\#}-\hat{\boldsymbol\theta}\big).$$
> 这也解释了失效模式：一步牛顿只在初值离根不远时准，SE 大（重抽样估计离原估计远）时高阶项不可忽略。式 (23) 两边的 $\sqrt n$ 在搬到自助世界时约掉，因为自助类比是 $\hat{\boldsymbol\theta}^{\#}-\hat{\boldsymbol\theta}\leftrightarrow\hat{\boldsymbol\theta}-\boldsymbol\theta$、$G^{\#}(\hat{\boldsymbol\theta})-\hat{\boldsymbol\theta}\leftrightarrow G(\boldsymbol\theta)-\boldsymbol\theta$，两边同乘的 $\sqrt n$ 不影响有限样本的校正公式 (25)，它只是渐近分布的记账符号。标量验算：$\hat\theta=10$、一步近似 $10.3$、$g'=0.4$，牛顿一步得 $10+0.3/(1-0.4)=10.5$，与正文一致。

### F6. 锚点：1.2.3 第 3 步「放大矩阵」读法（式 23 后）
**缺口**：把 $[\mathbf I-\nabla G]^{-1}$ 一律称作「放大」不准确，且几何级数展开的收敛条件未给。

**可插入补充（原理补充）**：

> 级数 $\mathbf I+\nabla G+(\nabla G)^2+\cdots=[\mathbf I-\nabla G]^{-1}$ 只在谱半径 $\rho(\nabla G)<1$ 时收敛，这正是 IRLS 迭代局部收敛（压缩映射）的条件；$\rho(\nabla G)$ 接近 1 时校正矩阵接近奇异，线性校正本身不可靠。且校正不总是放大：$\nabla G$ 的特征值 $\lambda$ 对应方向的校正因子是 $1/(1-\lambda)$，$\lambda=0.4$ 时为 $1.67$（放大），$\lambda=-0.4$ 时为 $0.71$（**缩小**，此时固定权重法反而高估该方向的变异性），$\lambda$ 为复数时还会旋转偏差方向。准确说法是：FRB 补回的是权重反馈的全部一阶效应，方向和大小由 $\nabla G$ 的谱决定；正文合成/实测中固定权重系统性低估，说明这些估计器的主导特征值为正，但这不是普遍定理。

### F7. 锚点：1.2.3 第 5 步雅可比（式 28、35，附录 A）
**缺口**：雅可比解析式只说「在附录 A」，链式法则的结构（矩阵逆求导、权重对残差求导、$|R_i|$ 在零点不可微却仍可求导）完全缺失。

**可插入补充（原理补充）**：

> 雅可比的骨架只有两条求导规则。其一，矩阵逆的微分 $d(\mathbf A^{-1})=-\mathbf A^{-1}(d\mathbf A)\mathbf A^{-1}$；对 $\hat{\mathbf Z}_j=\mathbf N\mathbf A^{-1}$（$\mathbf N=\sum_i w_iE_{j,i}\mathbf B_{r,i}^H$，$\mathbf A=\sum_i w_i\mathbf B_i\mathbf B_{r,i}^H$）得
> $$d\hat{\mathbf Z}_j=\big(d\mathbf N-\hat{\mathbf Z}_j\,d\mathbf A\big)\mathbf A^{-1},$$
> 而 $d\mathbf N,d\mathbf A$ 只通过权重微分 $dw_i$ 依赖参数。其二，权重对残差模长的导数（$|R_i|<cs$ 时）
> $$\frac{dw_i}{d|R_i|}=-\frac{4|R_i|}{(cs)^2}\Big(1-\Big(\frac{|R_i|}{cs}\Big)^2\Big),\qquad |R_i|\ge cs\ \text{时为}\ 0,$$
> 在 $|R_i|=cs$ 处左右导数同为 0，权重函数一阶光滑——这是 Tukey 双权能进雅可比、硬截断权重不能的原因。$|R_i|$ 本身在 $R_i=0$ 不可微，但 $w_i$ 实际是 $|R_i|^2$ 的函数 $(1-|R_i|^2/(cs)^2)^2$，对 $\mathrm{Re}R_i,\mathrm{Im}R_i$ 处处光滑，所以雅可比存在。小数值例：$cs=2$、$|R_i|=1$ 时 $w_i=(1-1/4)^2=0.5625$，$dw_i/d|R_i|=-0.75$，即残差模长增大 0.01，权重约减小 0.0075。尺度 $s$ 的偏导同理要对隐式方程 (7) 两边求微分再解出 $ds$，分母会出现 $1-\partial G_s/\partial s$ 型因子，这正是 F6 中特征值接近 1 时校正发散的来源之一。

### F8. 锚点：1.2.3 第 5 步 RRMS 参数向量（式 35）
**缺口**：$\mathbf t$、$\boldsymbol\varsigma$ 只报了维数没给分块尺寸；「去掉 $\mathbf C$ 对角元最小者」为何可行、校正后 $\hat{\mathbf U}^{R,\#}(\hat{\mathbf V}^{R,\#})^{-1}$ 的误差如何被 $\hat{\mathbf V}$ 的条件数放大，均未说明。

**可插入补充（原理补充）**：

> 20 维雅可比按 $(\mathbf t,\boldsymbol\varsigma,s)$ 分块，块尺寸依次为 $16,3,1$，即左上 $16\times16$、右下 $1\times1$ 等 9 个块。$\mathbf C$ 的 4 个对角元受 $|\mathbf C|=1$ 约束只有 3 个自由度：去掉一个后，被去掉的元由 $\sigma_{\text{去}}^2=1/\prod_{\text{其余}}\sigma_k^2$ 恢复，所以参数化不丢信息；去掉最小者是数值选择（让恢复式对舍入不那么敏感），精读稿未说明原文理由，属实现细节。校正得到 $\hat{\mathbf U}^{R,\#},\hat{\mathbf V}^{R,\#}$ 后还要做一次矩阵求逆 $\hat{\mathbf Z}^{R,\#}=\hat{\mathbf U}^{R,\#}(\hat{\mathbf V}^{R,\#})^{-1}$，其微分
> $$d\hat{\mathbf Z}=\big(d\hat{\mathbf U}-\hat{\mathbf Z}\,d\hat{\mathbf V}\big)\hat{\mathbf V}^{-1}$$
> 表明 $\hat{\mathbf V}$ 接近奇异（参考场极化单一，见 F1）时，$\hat{\mathbf U},\hat{\mathbf V}$ 的小波动会被 $\|\hat{\mathbf V}^{-1}\|$ 放大成阻抗的大波动——FRB 校正的是参数向量的分布，这一步非线性变换的放大不在校正范围内，SE 大时同样是线性化失效的一部分。

### F9. 锚点：1.2.3 第 6 步标准误合成（式 36–39）
**缺口**：分母 $2(m-2)$ 与正文自己的自由度解释对不上（应为 $2(m-1)$）；$\delta|Z_i|$ 记号易误读为模长标准误；视电阻率/相位误差传播只提名未给式；参数化公式中 $\psi'$ 的符号行为未交代。

**可插入补充（原理补充）**：

> 先指出一处对不上的地方：若 $\bar Z_i^{R,\#}$ 是 $m$ 次重抽样的均值，实部、虚部各消耗 1 个自由度，$\sum_j|Z_{i,j}^{R,\#}-\bar Z_i^{R,\#}|^2$ 的期望是 $2(m-1)\sigma^2$（$\sigma$ 为单分量标准误），无偏估计分母应是 $2(m-1)$ 而非式 (36) 的 $2(m-2)$。$m=10000$ 时两者相对差仅 $10^{-4}$，数值上无关紧要，但推导上 $m-2$ 的来历精读稿没有交代，引用时须核原文式 (36) 是否另有定义（如 $\bar Z$ 取原估计而非重抽样均值）。记号上 $\delta|Z_i|$ 不是 $|Z_i|$ 的标准误，而是实/虚部合并的单分量标准误 $\sigma$；在实虚等方差、误差近似圆对称时，模长方向（径向）的波动恰为 $\sigma$，于是视电阻率与相位的一阶传播为
> $$\frac{\delta\rho_a}{\rho_a}\approx2\frac{\sigma}{|Z_i|},\qquad \delta\phi\approx\frac{\sigma}{|Z_i|}\ \text{弧度},$$
> 例如 $\sigma/|Z_i|=15\%$（正文的失效阈值量级）对应视电阻率相对误差约 $30\%$、相位误差约 $0.15$ 弧度 $\approx8.6^\circ$，这就是「SE 超过模长 15% 只能当量级参考」的具体含义。另 $m=10000$ 次重抽样本身给 SE 带来的蒙特卡洛相对误差约 $1/\sqrt{2m}\approx0.7\%$，比较 FRB 与普通法 SE 之比时小于此量级的偏离没有意义。参数化公式（式 38、39）中的 $\psi$ 即 $\rho'$（影响函数），$\psi'(u)=(1-u^2/c^2)(1-5u^2/c^2)$（$u=|R_i|/s$，$|u|\le c$）：$|u|>c/\sqrt5$ 后 $\psi'$ 变负，残差越大的段反而减小分母 $\sum\psi'$、抬高参数化 SE，这与正文「参数化方法 SE 高估」的现象方向一致（原理补充，$\psi$ 的具体缩放以原文为准）。

---

## B. Kong et al. 铜陵约束反演（9 条）

### T1. 锚点：1.2.1 四项目标函数（式 1–4）
**缺口**：各算子的维度、复数数据如何堆叠（$J^\top$ 而非 $J^H$ 的前提）、四项的量纲与 $\alpha,\beta,\gamma$ 的量纲、rms 的定义式均未给出。

**可插入补充（原理补充）**：

> 维度约定（原理补充）：$\mathbf m\in\mathbb R^M$（$M$ 为反演单元数），数据向量 $\mathbf d_{obs}\in\mathbb R^{N_d}$ 必须理解为阻抗实部/虚部堆叠后的实向量，否则正规方程里应是共轭转置 $J^H$ 而非 $J^\top$；相应地 $W_d$ 是 $N_d\times N_d$ 对角阵、$J$ 是 $N_d\times M$、$L_x,L_y,L_z,W_x,W_y,W_z,U_j$ 都是 $M\times M$（每个单元一个梯度/隶属度权重）。rms 的定义是 $\mathrm{rms}=\sqrt{\varphi_d/N_d}$：SE 估准时 $\varphi_d$ 期望约 $N_d$、rms 约 1，且 rms 的抽样波动约 $1/\sqrt{2N_d}$，$N_d$ 上千时 rms $=2.02$（铜陵无约束）绝不是噪声涨落，而是误差被低估或存在未建模效应——正文的质疑由此而来。量纲上 $\varphi_d$ 无量纲（$W_d$ 含 $1/\text{SE}$），$\varphi_{gfcm}$ 无量纲（$m$ 无量纲），但 $\varphi_{cg}=\|\nabla m\times\nabla m_s\|^2$ 含 $\nabla m_s$ 的量纲：$m_s$ 若是未归一化的速度（m/s），$\nabla m_s$ 量纲为 $\text{s}^{-1}$，$\varphi_{cg}$ 量纲为 $\text{m}^{-2}\text{s}^{-2}$，于是 $\beta$ 必须带相反量纲才能与 $\varphi_d$ 相加。**精读稿未说明 $m_s$ 是否归一化**；这直接决定 $\beta$（及 $\lambda_\beta$ 取 $10^3$–$10^4$）的数值含义，跨案例比较 $\lambda_\beta$ 前必须先确认这一点。同理 $\alpha,\gamma$ 的数值依赖 $W_m$ 的构造与单元数 $M$，不是普适常数。

### T2. 锚点：1.2.1 有界对数变换（式 2）
**缺口**：$a,b$ 对电导率的数值、变换的导数及其对灵敏度矩阵的链式作用、模型贴界时梯度消失的后果均未展开。

**可插入补充（原理补充）**：

> 电阻率限制 $1$–$10000\ \Omega\cdot\text{m}$ 换算到电导率 $\sigma=1/\rho$ 是 $a=10^{-4}\ \text{S/m}$、$b=1\ \text{S/m}$（注意上下界互换）。变换的导数
> $$\frac{dm}{d\sigma}=\frac1p\Big(\frac1{\sigma-a}+\frac1{b-\sigma}\Big)=\frac{b-a}{p(\sigma-a)(b-\sigma)},\qquad \frac{d\sigma}{dm}=p\,\frac{(\sigma-a)(b-\sigma)}{b-a}.$$
> 正演对 $\mathbf m$ 的灵敏度必须链式包含这一因子：$J=\partial\mathbf f/\partial\mathbf m=(\partial\mathbf f/\partial\boldsymbol\sigma_{\text{正演}})\,P\,\mathrm{diag}(d\sigma_i/dm_i)$，其中 $P$ 是反演网格到正演（嵌套加密）网格的映射矩阵——正文「电导率精确映射」在公式上就是这个 $P$，精读稿未给出其构造。小数值例（$p=1$）：$\rho=100\ \Omega\cdot\text{m}$ 时 $\sigma=0.01$，$m=\ln\frac{0.01-10^{-4}}{1-0.01}\approx-4.61$，$d\sigma/dm\approx0.0098$；$\rho=1000$ 时 $m\approx-7.01$。可见 $m$ 大致是 $\ln\sigma$ 平移，符号与 $\log_{10}\rho$ 相反、尺度差 $\ln10$。贴界后果：$\sigma\to a$ 或 $b$ 时 $d\sigma/dm\to0$，该单元对数据的灵敏度被参数化自动关掉，梯度消失、模型容易「粘」在界上出不来；铜陵 GFCM 中心取到 $1\ \Omega\cdot\text{m}$（即 $\sigma=b$ 的界）时尤其要注意，中心本身落在变换的奇点上，$t_j$ 换算到 $m$ 空间为 $+\infty$，实现上必然做了截断，精读稿未报告如何处理。

### T3. 锚点：1.2.1 粗糙度项（式 4）
**缺口**：$\varphi_m=\|W_m(\mathbf m-\mathbf m_{ref})\|^2$ 到底惩罚粗糙度还是惩罚偏离参考模型，取决于 $W_m$ 的行结构，精读稿未交代，两者物理含义完全不同。

**可插入补充（原理补充）**：

> 式 (4) 的读法取决于 $W_m$：若 $W_m$ 的行是相邻单元差分（粗糙度算子），则均匀参考模型满足 $W_m\mathbf m_{ref}=0$，$\mathbf m_{ref}$ 实际不起作用，惩罚的只是模型的不光滑程度，常数平移整个模型不付代价；若 $W_m$ 含对角（阻尼）成分，惩罚的则是模型偏离 $\mathbf m_{ref}$ 的程度，会把幅值往参考值拉。两种情形下 $\alpha$ 的含义和「无约束反演幅值被压低」的归因都不同。精读稿只说 $W_m$ 由共节点邻居构造、未给行结构，也未给 $\mathbf m_{ref}$ 在 $m$ 空间的数值（均匀半空间电阻率多少），复现与归因前须核原文。记号 $C_m^{-1}=W_m^\top W_m$ 也不意味着它可逆：纯差分型 $W_m$ 对常数模型零响应，$C_m^{-1}$ 奇异，整体可解性靠数据项与 GFCM 项补足（见 T8）。

### T4. 锚点：1.2.2 交叉梯度（式 5–9）
**缺口**：$\varphi_{cg}$ 对 $\mathbf m$ 的梯度/Hessian、为何固定 $\mathbf m_s$ 时它是二次型、零空间长什么样、离散求和缺体积权重对网格的依赖，均未推导。

**可插入补充（原理补充）**：

> 关键在 $\mathbf m_s$ 固定：$W_x,W_y,W_z$ 只依赖 $\mathbf m_s$，对 $\mathbf m$ 是常矩阵，于是 $\varphi_{cg}=\mathbf m^\top C_s^{-1}\mathbf m$（$C_s^{-1}=W_x^\top W_x+W_y^\top W_y+W_z^\top W_z$）是 $\mathbf m$ 的二次型，梯度 $2C_s^{-1}\mathbf m$、Hessian $2C_s^{-1}$，Gauss–Newton 对这一项是精确的；若将来做地震-MT 联合反演让 $\mathbf m_s$ 也成为未知数，$\varphi_{cg}$ 立刻变成四次型，这套线性化不再成立。零空间：只要处处 $\nabla m\parallel\nabla m_s$ 惩罚即为零，例如 $m=F(m_s)$（任意单调或非单调函数 $F$）或 $m$ 为常数——所以交叉梯度对模型的整体幅值、偏移完全不设防，这正是它必须与 GFCM 或数据项配合的原因。二维小例子：$\nabla m_s=(1,0)$ 时 $\nabla m=(2,0)$ 与 $(-2,0)$ 惩罚均为 0（界面同向、数值可正可负相关），$\nabla m=(0,2)$ 惩罚为 $(0\cdot0-2\cdot1)^2=4$（界面垂直，最大）。离散化提醒：$\varphi_{cg}$ 写成逐单元求和 $\sum_i|G_i|^2$ 而非体积加权积分 $\sum_i|G_i|^2\mathrm{Vol}_i$ 时，加密区域（接收点附近、地表）的单元数多、权重被人为放大，且整体量级随 $M$ 增长、$\beta$ 必须随网格重标定；精读稿未报告 $L_x,L_y,L_z$ 是否含体积/距离归一化，属须核原文项。$m$ 在四面体单元内为常数、真实梯度只存在于面上的分布意义下，$L$ 算子是邻域线性拟合的离散近似，其精度决定界面对齐的精度上限。

### T5. 锚点：1.2.3 GFCM 项（式 10）
**缺口**：$m_i,v_j,t_j$ 必须同在 $m$（有界对数电导率）空间，但正文例子用 $\log_{10}\rho$ 中心、铜陵中心用 $\Omega\cdot\text{m}$ 报告，换算关系未交代，读者会把三套坐标混用。

**可插入补充（原理补充）**：

> 式 (10) 中 $\|m_i-v_j\|^2$ 要求 $v_j,t_j$ 与 $m_i$ 同坐标，即先把岩石物理中心从电阻率换算到 $m$ 空间：$\rho=10,100,1000\ \Omega\cdot\text{m}$ 对应 $\sigma=0.1,0.01,0.001\ \text{S/m}$，再经式 (2)（$p=1$，$a=10^{-4}$，$b=1$）得 $m\approx-2.20,-4.61,-7.01$。正文隶属度例子用的 $\log_{10}\rho=1,2,3$ 与这组数近似仿射相关（符号相反、间隔约 $\ln10\approx2.30$ 对 $2.41,2.41$），所以例子算出的隶属度 $(0.518,0.431,0.051)$ 与在 $m$ 空间计算的结果接近但不恒等；靠近界 $a,b$ 时有界变换的非线性增强，两套坐标的距离比明显不同，隶属度不能混算。铜陵 7 个中心 $1,3,15,75,175,750,3000\ \Omega\cdot\text{m}$ 同理须逐个换算，其中 $1\ \Omega\cdot\text{m}$ 落在界上（见 T2）。精读稿未报告原文的换算与截断做法。

### T6. 锚点：1.2.3 隶属度公式推导（式 11）
**缺口**：推导默认 $d_{ij}>0$、$q>1$，但正文例子恰有 $d_{ij}=0$（100 Ω·m 单元）使公式除零；$q$ 的作用范围与拉格朗日乘子符号未说明。

**可插入补充（原理补充）**：

> 式 (11) 只在 $q>1$ 且所有 $d_{ij}>0$ 时按字面成立。$q>1$ 保证 $\sum_j u_{ij}^q d_{ij}^2$ 对 $\mathbf u_i$ 是凸函数、驻点即极小点；拉格朗日条件 $q u_{ij}^{q-1}d_{ij}^2+\lambda=0$ 要求 $\lambda<0$（写成 $-\lambda$ 的约定则相反，不影响结果）。若某单元恰与中心重合 $d_{ij}=0$，公式出现 $0^{-2/(q-1)}$，正确读法是取极限：该类隶属度 $\to1$、其余 $\to0$，正文「100 Ω·m 隶属度 $(0,1,0)$」正是这个极限，实现上需对 $d_{ij}=0$ 单独分支。$q$ 控制模糊程度：距离为 $1,2$ 的两类，$q=1.5$ 时隶属度 $(0.94,0.06)$（近硬分类），$q=2$ 时 $(0.80,0.20)$，$q=3$ 时 $(0.67,0.33)$，$q\to\infty$ 时趋于均匀 $(0.5,0.5)$（完全不分类）；$q\to1^+$ 时指数 $2/(q-1)\to\infty$，退化为最近中心硬分配。$q$ 取 2 是惯例而非推导结果，精读稿未报告原文是否做过 $q$ 的敏感性测试。

### T7. 锚点：1.2.3 中心更新推导（式 12）
**缺口**：$\eta_j$ 的量级须与 $\sum_i u_{ij}^q$（可达 $10^4$–$10^5$）相比才有意义，正文只说「可信给大 $\eta_j$」；空类退化、逐单元求和的体积权重问题未提。

**可插入补充（原理补充）**：

> 式 (12) 是加权平均，权重分别是数据侧的 $\sum_i u_{ij}^q$ 与先验侧的 $\eta_j$。铜陵 $M\approx2.9\times10^5$ 个单元、$C=7$ 类，$\sum_i u_{ij}^q$ 典型量级 $10^4$，所以 $\eta_j$ 若取 $O(1)$ 实际上等于没有先验引导，要让先验中心有可见影响 $\eta_j$ 必须与单元数同量级标定；$\eta_j$ 的数值因此强依赖网格规模，精读稿未报告铜陵的 $\eta_j$ 取值，「可信度加权」目前不可复现。若某类 $\sum_i u_{ij}^q\approx0$ 且 $\eta_j=0$，式 (12) 成为 $0/0$（空类），实现上须保留旧中心或删类，精读稿未提。另外式 (10) 第一项逐单元等权求和，四面体体积相差悬殊时（接收点附近 $10$–$50$ m 单元 vs 深部大单元），小单元密集区在聚类中话语权过大，中心 $v_j$ 偏向浅部/接收点附近的电阻率分布；是否用体积加权精读稿未报告，属须核原文项——这与 T4 中交叉梯度的网格依赖是同一类问题。

### T8. 锚点：1.2.4 Gauss–Newton 求解（式 13、14）
**缺口**：从线性化到正规方程的中间步（二次模型求导）被跳过；右端实为半梯度；$u_{ij},v_j$ 在一步内冻结的依据（包络定理）与 Hessian 近似、线搜索步长 $\tau$、系数矩阵正定性均未交代。

**可插入补充（原理补充）**：

> 式 (13) 的来历是极小化 $\delta\mathbf m$ 的二次模型
> $$Q(\delta\mathbf m)=\|W_d(\mathbf r+J\delta\mathbf m)\|^2+\alpha\|W_m(\mathbf m+\delta\mathbf m-\mathbf m_{ref})\|^2+\beta\sum_{k=x,y,z}\|W_k(\mathbf m+\delta\mathbf m)\|^2+\gamma\sum_j\|U_j^{1/2}(\mathbf m+\delta\mathbf m-v_j\mathbf 1)\|^2,$$
> 其中 $\mathbf r=\mathbf f(\mathbf m)-\mathbf d_{obs}$。对 $\delta\mathbf m$ 求导、除以 2、令其为零即得式 (13)——所以右端是四项**半梯度**的负值，正文「梯度相加」的说法差一个公共因子 2，不影响解。一步之内 $u_{ij},v_j$ 被冻结：依据是包络定理——在 $u,v$ 已对当前 $\mathbf m$ 取最优时，$\varphi_{gfcm}$ 对 $\mathbf m$ 的全导数等于固定 $u,v$ 的偏导数 $2\sum_jU_j(\mathbf m-v_j\mathbf 1)$，一阶上无误差；但 Hessian 忽略了 $du/d\mathbf m,dv/d\mathbf m$，这是 Gauss–Newton 式近似，GFCM 越强（$\gamma$ 越大）近似越粗，靠线搜索步长 $\mathbf m\leftarrow\mathbf m+\tau\delta\mathbf m$（$\tau\le1$，式 13 中未出现）兜底，$u,v$ 在每步后交替更新。系数矩阵正定性：$C_m^{-1},C_s^{-1}$ 都可能奇异（T3、T4），$J^\top C_d^{-1}J$ 对深部不灵敏单元接近零，真正保证对角占优的是 GFCM 项 $\gamma\sum_jU_j$，其对角元 $\gamma\sum_j u_{ij}^q>0$ 对每个单元都成立；$\gamma=0$ 且 $\alpha,\beta$ 只含差分型算子时，PCG 面对的可能是半正定系统，预条件子与停止准则的选择就变得关键，精读稿未报告。

### T9. 锚点：1.2.4 折中参数随机迹估计（式 A-1）
**缺口**：$\mathbf x$ 取 $[0,1]$ 均匀分布时 $\|\cdot\|^2$ 之比不是无偏迹估计，站上章节「$\mathbb E[\mathbf x^\top A\mathbf x]=\mathrm{tr}(A)$」的说法在此分布下不成立；$c^{-n}$ 衰减的含义未展开。

**可插入补充（原理补充）**：

> 随机迹估计 $\mathbb E[\mathbf x^\top A\mathbf x]=\mathrm{tr}(A)$ 要求 $\mathbb E[\mathbf x\mathbf x^\top]=\mathbf I$（如 $\pm1$ 的 Rademacher 向量或标准高斯）。若 $\mathbf x$ 各分量独立服从 $[0,1]$ 均匀分布，则 $\mathbb E[\mathbf x\mathbf x^\top]=\frac1{12}\mathbf I+\frac14\mathbf 1\mathbf 1^\top$，于是
> $$\mathbb E\|A\mathbf x\|^2=\tfrac1{12}\|A\|_F^2+\tfrac14\|A\mathbf 1\|^2,$$
> 比纯迹多出一项 $\|A\mathbf 1\|^2/4$（模型整体平移方向的响应）。小例子：$A=\mathbf I_3$ 时 $\mathbb E\|\mathbf x\|^2=3\times\frac13=1$，公式给出 $\frac{3}{12}+\frac34=1$，验算一致。所以式 (A-1) 的比值只是量级平衡的启发式（分子分母同带此偏差、部分抵消），不是无偏估计；若原文实际用了中心化或 $\pm1$ 随机向量，则精读稿的转述有误，须核原文。$\lambda/c^n$ 中 $c>1$ 使折中参数随迭代次数 $n$ 几何衰减：前期先验强、把模型拉向地质结构，后期数据项权重相对上升、精修拟合；$c=2$ 时第 10 次迭代约束已衰减为初始的约 $1/1000$，这解释了为何「迭代次数」与「约束强度」在正文试验中耦合出现，比较不同方案的迭代数时不能只看收敛快慢。

---

## 汇总

- FRB 篇：9 条（F1–F9），其中 F5（一步牛顿等价）、F6（校正非恒放大）、F9（$2(m-2)$ 与自由度对不上）为实质性逻辑修正，其余为符号/维度/极限补全。
- 铜陵篇：9 条（T1–T9），其中 T2/T5（坐标空间与贴界奇点）、T7（$\eta_j$ 量级与 $M$ 绑定）、T9（$[0,1]$ 均匀向量迹估计有偏）为实质性缺口，其余为维度/梯度/退化情形补全。
- 两篇均有实质缺口，无「无缺口」情形。所有补充均为原理补充，未编造论文未报告的数值；标注「须核原文」处（$c,b_0$ 数值、$m_s$ 归一化、$W_m$ 行结构、体积加权、$\eta_j$ 取值、随机向量分布）建议上传前回原文确认后再定稿。
