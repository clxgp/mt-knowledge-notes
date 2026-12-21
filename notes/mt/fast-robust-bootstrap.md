# 快速稳健自助法：不动点方程、雅可比校正与传递函数标准误

> 本章只讲数学与物理原理。方法来源：Usui et al.（*Geophysical Journal International* 2025，DOI [10.1093/gji/ggaf162](https://doi.org/10.1093/gji/ggaf162)）。配套代码 [frb_examples.py](../examples/frb_examples.py)。

## 0 问题：估计量为什么需要标准误

大地电磁频域关系 $\mathbf E=\mathbf Z\mathbf B$ 中，阻抗张量 $\mathbf Z\in\mathbb C^{2\times2}$ 是用 $n$ 个数据段的频谱系数回归估计出来的。换一批数据段，$\hat{\mathbf Z}$ 会变；波动幅度就是标准误（SE），即误差棒。它决定反演数据拟合项的权重：SE 给小了反演拟合噪声，给大了数据被降权。

文化噪声下估计必须稳健（异常段自动降权），但稳健估计的 SE 难算：参数化公式假设分布已知、只有近似式；普通自助法（有放回重抽样、每次完整重跑稳健估计）准但慢，且异常段在某次重抽样中占比被放大时会撑大 SE；固定权重自助法（冻住原权重、只重算加权公式）快且不被异常段带偏，但把权重当已知常数，系统性低估 SE。FRB 的任务：用一次线性校正把少算的变异性补回来。

## 1 符号表

| 符号 | 含义 | 维度 |
|---|---|---|
| $\mathbf E,\mathbf B,\mathbf B_r$ | 本地电场、本地磁场、远参考磁场 | $\mathbb C^2$ |
| $\mathbf Z$ | 阻抗张量 | $\mathbb C^{2\times2}$ |
| $i=1,\dots,n$ | 数据段编号（哑指标） | 计数 |
| $w_i,R_i,s$ | 权重、残差、尺度参数 | 实、复、实 |
| $\hat{\boldsymbol\theta}$ | 全部未知参数排成的实向量 | $\mathbb R^5$ 或 $\mathbb R^{20}$ |
| $G(\cdot)$ | 稳健估计迭代一步的映射 | $\mathbb R^p\to\mathbb R^p$ |
| $\nabla G$ | 雅可比，$(\nabla G)_{ab}=\partial G_a/\partial\theta_b$ | $\mathbb R^{p\times p}$ |
| $\#$ 上标 | 重抽样样本的量 | — |

## 2 远参考估计：互谱为什么消偏差

$$\hat{\mathbf Z}_x=\left(\sum_{i=1}^{n}E_{x,i}\mathbf B_{r,i}^{H}\right)\left(\sum_{i=1}^{n}\mathbf B_i\mathbf B_{r,i}^{H}\right)^{-1}$$

分子电场与参考磁场互谱（$1\times2$），分母本地磁场与参考磁场互谱（$2\times2$）。推导：$\mathbf B_i=\mathbf B_i^{\text{信号}}+\mathbf B_i^{\text{噪声}}$。分母若用自谱，噪声自功率恒正不消失，阻抗被系统性压低；换互谱后本地噪声与参考场不相干、期望为零，只剩信号。用相干性筛信号，就是远参考的全部原理。

稳健化给每段加自适应权重：$\hat{\mathbf Z}_j=\left(\sum_i w_i E_{j,i}\mathbf B_{r,i}^{H}\right)\left(\sum_i w_i\mathbf B_i\mathbf B_{r,i}^{H}\right)^{-1}$。

## 3 Tukey 双权函数：从 $\rho$ 求导到权重

$$\rho(x)=\begin{cases}\dfrac{x^2}{2}-\dfrac{x^4}{2c^2}+\dfrac{x^6}{6c^4},&|x|\le c\\[6pt]\dfrac{c^2}{6},&|x|>c\end{cases}$$

求导 $\rho'(x)=x\left(1-\dfrac{x^2}{c^2}\right)^2$（$|x|\le c$），$|x|>c$ 时为零。权重 $w=\rho'(|R_i|/s)/(|R_i|/s)$ 代入得：

$$w_i=\left(1-\left(\frac{|R_i|}{cs}\right)^2\right)^2\ \text{（}|R_i|\le cs\text{）},\qquad w_i=0\ \text{（}|R_i|>cs\text{）}$$

残差远小于 $cs$ 权重≈1，接近 $cs$ 平滑降到 0，超过完全剔除。$\rho$ 变平是“再大的异常也不再增加影响”的数学表达（再下降权重）。尺度 $s$ 用 M 尺度估计，本身是不动点方程 $s=\sqrt{\frac{1}{nb_0}\sum_i\nu(|R_i|,s)}$，$b_0$ 由复残差模长服从 Rayleigh 分布定出；要求 $s$ 可微，因为后面要对参数向量求雅可比。

## 4 RRMS：马氏距离把磁场异常也纳入降权

只看电场残差压不住本地磁场异常。把本地电磁场整体作因变量、参考磁场作自变量：

$$\begin{pmatrix}\mathbf E_i\\\mathbf B_i\end{pmatrix}=\begin{pmatrix}\hat{\mathbf U}\\\hat{\mathbf V}\end{pmatrix}\mathbf B_{r,i}+\text{残差},\qquad \hat{\mathbf Z}=\hat{\mathbf U}\hat{\mathbf V}^{-1}$$

等价性：$\mathbf E=\mathbf Z\mathbf B$、$\mathbf E=\mathbf U\mathbf B_r$、$\mathbf B=\mathbf V\mathbf B_r$ 消去 $\mathbf B_r$ 得 $\mathbf U=\mathbf Z\mathbf V$。权重由四维残差的马氏距离 $\delta_i=\sqrt{\mathbf R_i^{H}\mathbf C^{-1}\mathbf R_i}$ 决定，$\mathbf C$ 对角协方差、约束 $|\mathbf C|=1$。马氏距离即先按各分量方差归一化再量欧氏长度，任一分量异常都让 $\delta_i$ 变大、权重被压。参数维数：M 估计器每行 5 维，RRMS 20 维，决定雅可比大小。

## 5 FRB 核心推导：不动点 + 泰勒展开

**第 0 步**：迭代重加权收敛时参数不再变，稳健估计是不动点 $\hat{\boldsymbol\theta}=G(\hat{\boldsymbol\theta})$。

**第 1 步**：普通自助法每个重抽样样本要解 $\hat{\boldsymbol\theta}^{\#}=G^{\#}(\hat{\boldsymbol\theta}^{\#})$，整套迭代重跑，故慢。

**第 2 步**：固定权重近似只走一步 $\hat{\boldsymbol\theta}^{1,\#}=G^{\#}(\hat{\boldsymbol\theta})$，权重冻结。它低估变异性，因为真实解还要继续迭代、权重随参数一起动，反馈被砍掉。

**第 3 步**：对不动点方程在真值附近一阶展开 $\hat{\boldsymbol\theta}\approx G(\boldsymbol\theta)+\nabla G(\boldsymbol\theta)(\hat{\boldsymbol\theta}-\boldsymbol\theta)$，移项合并：

$$\big[\mathbf I-\nabla G(\boldsymbol\theta)\big](\hat{\boldsymbol\theta}-\boldsymbol\theta)\approx G(\boldsymbol\theta)-\boldsymbol\theta$$

$$\sqrt n(\hat{\boldsymbol\theta}-\boldsymbol\theta)\overset{d}{\approx}\big[\mathbf I-\nabla G(\hat{\boldsymbol\theta})\big]^{-1}\sqrt n\big(G(\boldsymbol\theta)-\boldsymbol\theta\big)$$

读法：估计误差 = 一步更新的波动，被 $[\mathbf I-\nabla G]^{-1}$ 放大。该矩阵是反馈几何级数 $\mathbf I+\nabla G+(\nabla G)^2+\cdots$ 的闭式：参数动一点→权重变→估计再同向动。固定权重法只取第一项 $\mathbf I$ 故低估；$\nabla G$ 谱半径越接近 1 反馈越强、线性近似越易失效。

**第 4 步**：自助原理把分布搬到重抽样世界，得校正公式：

$$\boxed{\hat{\boldsymbol\theta}^{R,\#}=\hat{\boldsymbol\theta}+\big[\mathbf I-\nabla G(\hat{\boldsymbol\theta})\big]^{-1}\big(\hat{\boldsymbol\theta}^{1,\#}-\hat{\boldsymbol\theta}\big)}$$

校正矩阵只依赖原始数据、算一次；每个自助样本只算一步近似。异常段被重复抽中时仍用原低权重，不会洗白。标量例子：$\hat\theta=10$、一步近似 10.3、$g'=0.4$，校正因子 $1/(1-0.4)\approx1.67$，偏差 +0.3 校正为 +0.5；$g'$ 即反馈强度。

## 6 标准误合成：为什么除以 $2(m-2)$

$$\delta|Z_i|=\sqrt{\frac{1}{2(m-2)}\sum_{j=1}^{m}\big|Z_{i,j}^{R,\#}-\bar Z_i^{R,\#}\big|^2}$$

模平方是实、虚部偏差平方之和，除以 2 把两个自由度合并成单个 SE，隐含实虚部等方差假设；强各向异性时应保留复协方差。验证指标 NRMS（有真值时）分母 $8n_f$ = 每频率 4 分量 × 实虚 2 自由度，SE 准确时 NRMS≈1。

## 7 代码实操

[frb_examples.py](../examples/frb_examples.py)：200 段标量稳健回归（真值 2，10% 异常段），雅可比用中心差分。实测 $\hat\theta=1.9898$，$g'=0.1756$，校正因子 1.2131；2000 次重抽样普通法 SE=0.0234、固定权重 0.0191（低估约 18%）、FRB 0.0232；普通法总迭代 24393 步，FRB 只需 2000 步一步更新加 1 次导数。

![三种自助法标准误对比与自助分布宽度](../assets/frb-se-comparison.svg)

左：固定权重 SE 偏低，FRB 与普通法几乎重合。右：FRB 分布更宽，宽出的部分是权重反馈的变异性。可亲手改异常比例与噪声尺度，观察 $g'$ 和校正因子变化。

## 8 适用边界

- 线性化有效域：SE 超过分量模长约 15% 的频点，泰勒高阶项不可忽略，误差棒只能当量级参考。
- 可交换性：重叠分段与长相关噪声（小时级慢漂移）让所有自助法 SE 偏乐观，FRB 不修相关性。
- 雅可比难以解析时可用 delta 法数值求偏导。
- 时域去噪压低段间散布，去噪后自助 SE 可能被系统性低估，评估去噪增益时要同时查 SE 变化。
