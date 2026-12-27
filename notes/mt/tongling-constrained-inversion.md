# 交叉梯度与 GFCM 约束反演：目标函数、隶属度推导与 Gauss–Newton

> 本章只讲数学与物理原理。方法来源：Kong et al.（*Geophysics* 2026，DOI [10.1190/geo-2024-0797](https://doi.org/10.1190/geo-2024-0797)）的三维大地电磁约束反演。配套代码 [tongling_constrained_examples.py](../examples/tongling_constrained_examples.py)。

## 0 问题：非唯一性与光滑正则化的代价

MT 反演是病态问题：许多地下模型能同样拟合数据。常规光滑正则化在其中挑最光滑的，代价是地质边界被抹糊、电阻率幅值被压低（合成例中 1000 Ω·m 高阻体只恢复约 300 Ω·m）。约束反演的思路：把已知地质信息写成目标函数的附加项，让模型在拟合数据的同时“长得像地质”。结构先验管界面几何，岩石物理先验管电阻率取值，两者可分离。

## 1 符号表

| 符号 | 含义 | 维度 |
|---|---|---|
| $\mathbf m$ | 模型参数（电导率有界对数变换） | $\mathbb R^M$，$M$ 为单元数 |
| $\mathbf f(\mathbf m),\mathbf d_{obs}$ | 正演响应、观测数据 | $\mathbb R^{N_d}$ |
| $W_d,W_m$ | 数据权重、粗糙度算子 | 对角/稀疏矩阵 |
| $m_s$ | 先验模型（如地震速度） | $\mathbb R^M$ |
| $L_x,L_y,L_z$ | 四面体网格梯度算子 | 稀疏矩阵 |
| $u_{ij},v_j,t_j,\eta_j$ | 隶属度、聚类中心、先验中心、可信度权重 | $i$ 单元、$j$ 类 |
| $\alpha,\beta,\gamma$ | 三个折中参数 | 标量 |
| $J$ | 灵敏度（雅可比）矩阵 $\partial\mathbf f/\partial\mathbf m$ | $N_d\times M$ |

## 2 四项目标函数与有界变换

$$\varphi(\mathbf m)=\varphi_d+\alpha\varphi_m+\beta\varphi_{cg}+\gamma\varphi_{gfcm}$$

数据拟合 $\varphi_d=\|W_d(\mathbf f(\mathbf m)-\mathbf d_{obs})\|_2^2$，$W_d$ 对角元为数据标准差倒数——标准误估偏，数据项与先验项的平衡就偏。粗糙度 $\varphi_m=\|W_m(\mathbf m-\mathbf m_{ref})\|_2^2$。

模型参数是电导率的有界对数变换 $m=\frac{1}{p}\ln\frac{\sigma-a}{b-\sigma}$（$a<\sigma<b$，本文 $p=1$，电阻率限 1–10000 Ω·m）。原理：$\sigma\to a^+$ 时 $m\to-\infty$，$\sigma\to b^-$ 时 $m\to+\infty$，无约束的 $m$ 永远映射回界内，上下界约束内嵌进参数化；对数尺度让相对变化同等对待。反变换可由 $e^{pm}=(\sigma-a)/(b-\sigma)$ 解出 $\sigma=(a+b e^{pm})/(1+e^{pm})$，是 logistic 型压缩。

网格用非结构四面体贴合地形与地质体边界；嵌套网格策略：稀疏反演网格上二分加密出细正演网格（接收点附近单元 10–50 m），两套网格间电导率精确映射，避免参数不一致的数值误差，稀疏反演网格同时缓解病态性。正演为棱边有限元（电场自由度放在棱边上，保证切向连续、法向可跳，适合电导率突变界面）。

## 3 交叉梯度：只对齐界面，不对齐数值

$$\mathbf G=\nabla m\times\nabla m_s,\qquad \varphi_{cg}=\|\mathbf G\|^2=\|W_x\mathbf m\|^2+\|W_y\mathbf m\|^2+\|W_z\mathbf m\|^2$$

分量形式 $G_x=\partial_y m\,\partial_z m_s-\partial_z m\,\partial_y m_s$ 等，对应算子 $W_x=\mathrm{diag}(L_z\mathbf m_s)L_y-\mathrm{diag}(L_y\mathbf m_s)L_z$（$W_y,W_z$ 轮换指标）。关键恒等式：

$$\|\nabla m\times\nabla m_s\|^2=\|\nabla m\|^2\|\nabla m_s\|^2\sin^2\phi$$

$\phi$ 为两梯度夹角。梯度垂直于界面，故惩罚为零 ⟺ 界面方向一致。三条推论：(1) 不要求数值相关，平行与反平行都零惩罚，速度与电阻率可正相关也可负相关，只要求突变发生在同一面上；(2) 先验平坦处 $\nabla m_s=0$ 自动不约束；(3) 是弱约束，满足它的模型仍很多，实践中权重需取很大（$\lambda_\beta$ 达 $10^3$–$10^4$ 量级）。

![交叉梯度惩罚随梯度夹角的变化](../assets/cross-gradient-penalty.svg)

代码数值验证：$\|\nabla m\|=2,\|\nabla m_s\|=1$ 时夹角 0/30/60/90/180° 惩罚为 0/1/3/4/0，与 $4\sin^2\phi$ 一致。

## 4 GFCM：隶属度与中心更新的推导

设 $C$ 类地质单元、先验中心 $t_j$：

$$\varphi_{gfcm}=\sum_{i=1}^{M}\sum_{j=1}^{C}u_{ij}^{q}\|m_i-v_j\|^2+\sum_{j=1}^{C}\eta_j\|v_j-t_j\|^2$$

第一项鼓励每个单元靠近某个中心，参数分布收缩成 $C$ 个峰，边界变锐、幅值不被光滑化压低；第二项“引导”中心 $v_j$ 不离先验 $t_j$ 太远，$\eta_j$ 按先验可信度取，未知类 $\eta_j=0$ 退化为普通模糊聚类。$q$ 为模糊参数，通常 2。

**隶属度推导**：固定 $\mathbf m,\mathbf v$，对单元 $i$ 极小化 $\sum_j u_{ij}^q d_{ij}^2$（$d_{ij}=|m_i-v_j|$），约束 $\sum_j u_{ij}=1$。拉格朗日 $\mathcal L=\sum_j u_{ij}^q d_{ij}^2+\lambda(\sum_j u_{ij}-1)$，对 $u_{ij}$ 求导 $q u_{ij}^{q-1}d_{ij}^2+\lambda=0$，得 $u_{ij}\propto d_{ij}^{-2/(q-1)}$，归一化：

$$u_{ij}=\frac{d_{ij}^{-2/(q-1)}}{\sum_{k=1}^{C}d_{ik}^{-2/(q-1)}}$$

$q=2$ 时隶属度与距离平方成反比。例子：中心 $\log_{10}\rho=1,2,3$（10/100/1000 Ω·m），30 Ω·m 单元隶属度 (0.518, 0.431, 0.051)，同时像低阻类与背景类——模糊隶属比硬分类更符合地质过渡带。

![GFCM 隶属度随电阻率的变化](../assets/gfcm-membership.svg)

**中心更新推导**：固定 $\mathbf m,\mathbf u$ 对 $v_j$ 求导，$-2\sum_i u_{ij}^q(m_i-v_j)+2\eta_j(v_j-t_j)=0$：

$$v_j=\frac{\sum_i u_{ij}^q m_i+\eta_j t_j}{\sum_i u_{ij}^q+\eta_j}$$

数据加权平均与先验中心按 $\eta_j$ 混合；$\eta_j\to\infty$ 先验钉死，$\eta_j=0$ 纯数据驱动。迭代中 $u_{ij}$ 与 $v_j$ 交替更新（交替极小化，每步不增目标函数）。

## 5 Gauss–Newton 正规方程：四项刚度相加

每步线性化正演 $\mathbf f(\mathbf m+\delta\mathbf m)\approx\mathbf f(\mathbf m)+J\delta\mathbf m$，约束项本身是二次型，极小化得正规方程：

$$\left[J^\top C_d^{-1}J+\alpha C_m^{-1}+\beta C_s^{-1}+\gamma\sum_j U_j\right]\delta\mathbf m=-J^\top C_d^{-1}(\mathbf f(\mathbf m)-\mathbf d_{obs})-\alpha C_m^{-1}(\mathbf m-\mathbf m_{ref})-\beta C_s^{-1}\mathbf m-\gamma\sum_j U_j(\mathbf m-v_j\mathbf 1)$$

其中 $C_d^{-1}=W_d^\top W_d$、$C_m^{-1}=W_m^\top W_m$、$C_s^{-1}=W_x^\top W_x+W_y^\top W_y+W_z^\top W_z$、$U_j=\mathrm{diag}(u_{1j}^q,\dots,u_{Mj}^q)$。读法：左端四项刚度相加，右端四项梯度相加，每项把模型往自己满意的方向拉，$\alpha,\beta,\gamma$ 决定谁嗓门大。实际用预条件共轭梯度解方程、线搜索定步长。注意 $J^\top C_d^{-1}J$ 是 Gauss–Newton 近似 Hessian（丢掉二阶导数项 $\sum_k r_k\nabla^2 f_k$），残差大或强非线性时近似变差，需线搜索兜底。

折中参数无客观准则：附录用随机向量迹估计给量级初值 $\alpha\propto(\lambda/c^n)\|W_dJ\mathbf x\|^2/\|W_m\mathbf x\|^2$（$\mathbf x$ 均匀随机向量，避免对稠密矩阵直接运算；随机化迹估计 $\mathbb E[\mathbf x^\top A\mathbf x]=\mathrm{tr}(A)$ 只在 $\mathbb E[\mathbf x\mathbf x^\top]=\mathbf I$（如 $\pm1$ 或标准高斯向量）时无偏；若 $\mathbf x$ 各分量服从 $[0,1]$ 均匀分布则 $\mathbb E\|A\mathbf x\|^2=\frac1{12}\|A\|_F^2+\frac14\|A\mathbf 1\|^2$，只是量级启发式），再人工调 $\lambda,c$：rms 降太慢说明约束太强，约束无影响则反之。这是全方法最主观的一环，权重本质是声明对先验的信任度，应做敏感性扫描。

## 6 数值实验给出的物理认识

合成双块体（100 Ω·m 背景，10 与 1000 Ω·m 块体，起伏地形，5% 噪声）：无约束高阻恢复约 300 Ω·m 且边界糊；交叉梯度边界变清、高阻约 400；GFCM 两异常接近真值；双约束最好。分工验证：交叉梯度修边界，GFCM 修幅值。迭代次数 4/5/8/11 递增——先验越强数据项对更新方向影响越被稀释。忽略地形时地表假异常显著，说明地形效应是真实物理而非数值细节。

非理想先验压力测试的教训：先验不完整只帮覆盖部分；先验错误会被忠实执行（低阻体被拉伸迁就错误结构、高阻被钉到错误中心），数据只能在灵敏度高处部分抵抗。由此得使用纪律：先验写成显式约束并做有/无对照，比较数据拟合差；聚类中心应来自独立物性（岩心/测井）而非反演结果本身，否则自我强化；每个解释异常做敏感性检验（改掉它拟合差涨多少），证据弱的深部异常措辞降级；低阻成因多解（熔体、流体、石墨/硫化物、蚀变）不能单凭电阻率定案。
