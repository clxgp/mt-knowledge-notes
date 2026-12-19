# 论文中 NI-RB 的数学物理原理

> 本章由 ChatGPT/Codex 对话「解析论文中 NI-RB 的数学物理原理」整理而成，对象是 Lindner et al.（GJI 2025，DOI 10.1093/gji/ggaf166）的非侵入式降阶基（non-intrusive reduced basis, NI-RB）大地电磁代理模型，并结合自己的 1D 复现与手算练习。配套高斯过程公式见本站「高斯过程回归」一章，贝叶斯框架见「电磁贝叶斯反演及基础原理」一章。

## 一句话主线

$$\boxed{\;\hat{\mathcal F}(\boldsymbol\eta)=\bar{\mathbf f}+\boldsymbol\Psi\,\hat{\mathbf a}(\boldsymbol\eta)\;}$$

整条 MT 响应曲线 $\approx$ 平均曲线 $\bar{\mathbf f}$ 加上少数几个物理模板 $\boldsymbol\Psi$ 的线性组合，组合系数 $\hat{\mathbf a}$ 由高斯过程根据电导率参数 $\boldsymbol\eta$ 预测。「非侵入式」指不改动正演求解器内部，只把它当黑盒调用：离线阶段大量调用它生成训练数据，在线阶段用代理模型替代它。

为什么需要它：一次三维 MT 正演要解大型稀疏线性系统，敏感性分析、贝叶斯采样这类任务需要成千上万次正演，直接算不可行。NI-RB 把单次预测压到矩阵乘法量级，同时保留不确定性估计，于是全局敏感性分析（Sobol 指数）第一次变得可做。

## 1 物理层：参数如何进入正演

### 1.1 地质单元与指示函数

模型几何固定，只有各单元的电导率可变。设地下分成 $K$ 个地质单元 $\Omega_1,\dots,\Omega_K$（如围岩、黏土盖层、上升流区、热源）和背景 $\Omega_{\mathrm{bg}}$，参数向量 $\boldsymbol\eta=(\eta_1,\dots,\eta_K)^\top\in\mathbb R^K$ 是各单元电导率。指示函数

$$\mathbf 1_{\Omega_k}(\mathbf r)=\begin{cases}1,&\mathbf r\in\Omega_k\\0,&\mathbf r\notin\Omega_k\end{cases}$$

把参数写进空间电导率分布：

$$\sigma(\mathbf r;\boldsymbol\eta)=\sum_{k=1}^K\eta_k\,\mathbf 1_{\Omega_k}(\mathbf r)+\sigma_{\mathrm{bg}}\,\mathbf 1_{\Omega_{\mathrm{bg}}}(\mathbf r).$$

读法：指示函数只回答「点 $\mathbf r$ 在哪个单元里」，不含物理；物理在 $\eta_k$ 的取值。你的模型不是「在单元内或外」——模型是整片地下，指示函数是逐点查询的开关。几何固定是关键前提：单元边界不动，参数空间只有 $K$ 维（论文中 $K=4$），这正是降阶可行的原因；若边界也变，参数维数与响应流形复杂度都会上升。

### 1.2 场方程与观测量

取时间因子 $e^{i\omega t}$，忽略位移电流，电场满足扩散方程

$$\nabla\times\big(\mu_0^{-1}\nabla\times\mathbf E\big)+i\omega\sigma(\mathbf r;\boldsymbol\eta)\,\mathbf E=\mathbf 0,$$

配平面波源与边界条件。有限元/有限差分离散后是线性系统

$$\mathbf A(\boldsymbol\eta)\,\mathbf e=\mathbf b,\qquad \mathbf A(\boldsymbol\eta)=\mathbf K_{\mathrm{curl}}+i\omega\,\mathbf M\big(\sigma(\boldsymbol\eta)\big),$$

其中 $\mathbf e$ 是全空间电场自由度，$\mathbf M$ 是电导率加权质量矩阵。注意 $\mathbf A$ 对 $\boldsymbol\eta$ 是仿射的（$\sigma$ 线性进入），但解 $\mathbf e=\mathbf A(\boldsymbol\eta)^{-1}\mathbf b$ 对 $\boldsymbol\eta$ 是高度非线性的——代理模型要学的正是这个非线性映射。地表测点处由 $\mathbf E,\mathbf H$ 算阻抗张量 $\mathbf Z$，再得视电阻率 $\rho_a=|Z|^2/(\mu_0\omega)$ 与相位 $\phi=\arg Z$。把所有测点、频率、模式的响应排成向量，得到正演算子

$$\mathcal F:\mathbb R^K\to\mathbb R^{N},\qquad \boldsymbol\eta\mapsto\mathbf f,$$

$N$ 是响应维数（测点数 $\times$ 频率数 $\times$ 分量数，可达上万），$K$ 只有个位数。**输入低维、输出高维但高度相关**，这是整个方法的结构前提。

## 2 降阶层：快照与 POD 模板

### 2.1 快照矩阵

在参数先验范围内用拉丁超立方采样（LHS）取 $N_s$ 个参数 $\boldsymbol\eta^{(1)},\dots,\boldsymbol\eta^{(N_s)}$，每个跑一次完整正演，响应排成快照矩阵

$$\mathbf S=\big[\mathbf f^{(1)},\dots,\mathbf f^{(N_s)}\big]\in\mathbb R^{N\times N_s}.$$

LHS 保证每个参数的边缘分布被均匀覆盖，比纯随机采样在小样本时覆盖更稳。快照是离线成本的主体：$N_s$ 次正演，之后在线预测不再调用求解器。

### 2.2 POD：用 SVD 找模板

对中心化快照 $\tilde{\mathbf S}=\mathbf S-\bar{\mathbf f}\mathbf 1^\top$（$\bar{\mathbf f}$ 为快照均值）做奇异值分解

$$\tilde{\mathbf S}=\mathbf U\boldsymbol\Sigma\mathbf V^\top,\qquad \sigma_1\ge\sigma_2\ge\cdots\ge0.$$

取前 $r$ 个左奇异向量作模板 $\boldsymbol\Psi=\mathbf U_r\in\mathbb R^{N\times r}$。任意响应近似为 $\mathbf f\approx\bar{\mathbf f}+\boldsymbol\Psi\mathbf a$，系数由投影得到 $\mathbf a=\boldsymbol\Psi^\top(\mathbf f-\bar{\mathbf f})$。截断误差有精确公式（Eckart–Young）：

$$\|\tilde{\mathbf S}-\mathbf U_r\boldsymbol\Sigma_r\mathbf V_r^\top\|_F^2=\sum_{j>r}\sigma_j^2,$$

即丢掉的能量等于被截奇异值平方和。奇异值衰减越快，$r$ 越小——MT 响应随参数光滑变化，快照流形近似低维，实践中 $r$ 取个位数到十几即可。模板 $\boldsymbol\Psi$ 的每一列本身是一条「响应形状」，可以画出来读物理：第一模板通常是整体升降，后续模板是峰位移动、宽窄变化等。

### 2.3 手算例子：2 测点、3 模型

设响应只有 2 个测点，3 个参数 $x=-1,0,1$ 的正演结果排成

$$\mathbf S=\begin{bmatrix}3&2&1\\1&2&3\end{bmatrix},\qquad \bar{\mathbf f}=\begin{pmatrix}2\\2\end{pmatrix},\qquad \tilde{\mathbf S}=\begin{bmatrix}1&0&-1\\-1&0&1\end{bmatrix}.$$

$\tilde{\mathbf S}$ 秩为 1，唯一非零奇异值对应的模板 $\boldsymbol\psi=(1,-1)^\top/\sqrt2$，三个模型的系数 $a=\boldsymbol\psi^\top\tilde{\mathbf f}$ 分别为 $\sqrt2,\ 0,\ -\sqrt2$，且 $\bar{\mathbf f}+\boldsymbol\psi a$ 精确还原 $\mathbf S$。物理读法：参数增大时测点 1 响应减小、测点 2 增大，全部变化由一个「此消彼长」模板承载——真实问题里模板不止一个，但结构完全相同。

## 3 回归层：用高斯过程预测系数

模板固定后，新参数 $\boldsymbol\eta_*$ 的响应只差系数 $\mathbf a(\boldsymbol\eta_*)$。对每个系数分量独立建一个高斯过程回归（公式见 GP 一章）：训练输入是快照参数，训练输出是投影系数。论文用 Matérn $5/2$ 核

$$k(\boldsymbol\eta,\boldsymbol\eta')=\sigma_f^2\left(1+\frac{\sqrt5\,r}{\ell}+\frac{5r^2}{3\ell^2}\right)\exp\!\left(-\frac{\sqrt5\,r}{\ell}\right),\qquad r=|\boldsymbol\eta-\boldsymbol\eta'|,$$

它对应的样本函数二阶可微，比 SE 核更适合「光滑但非解析」的参数响应。预测给出系数均值与方差，代回 $\hat{\mathbf f}=\bar{\mathbf f}+\boldsymbol\Psi\hat{\mathbf a}$ 得整条曲线；系数方差经 $\boldsymbol\Psi$ 传播，得到响应每个位置的不确定性。

手算续例：对上面的系数 $a(x)$（训练点 $x=-1,0,1$，标签 $\sqrt2,0,-\sqrt2$）用 Matérn $5/2$ 核（取 $\sqrt5/\ell=2$、$\sigma_f=1$、无噪声）做 GP：

$$\mathbf K=\begin{bmatrix}1&0.5865&0.1893\\0.5865&1&0.5865\\0.1893&0.5865&1\end{bmatrix},\qquad \boldsymbol\alpha=\mathbf K^{-1}\mathbf a=(1.7444,\ 0,\ -1.7444)^\top.$$

预测 $x_*=0.5$：$\mathbf k_*=(0.3485,\ 0.8584,\ 0.8584)^\top$，系数均值 $\hat a=\mathbf k_*^\top\boldsymbol\alpha=-0.889$，方差 $1-\mathbf k_*^\top\mathbf K^{-1}\mathbf k_*=0.063$，还原两测点响应 $\bar{\mathbf f}+\boldsymbol\psi\hat a=(1.371,\ 2.629)^\top$。在训练点处 GP 精确插值、方差为零（无噪声设定）；离训练点越远方差越大——代理模型自带「哪里可信」的地图。

误差来源要分清三层：POD 截断误差（模板不够）、GP 回归误差（快照太稀）、正演离散误差（网格）。前两层可由奇异值谱与 GP 方差分别诊断，不要混为一谈。

## 4 复数响应：阻抗的实分块表示

阻抗是复数，POD 与 GP 需要一致处理复数内积：投影系数必须用共轭转置 $\mathbf a=\boldsymbol\Phi^{H}\mathbf z$（$H$ 为共轭转置），用普通转置会得到错误结果。手算验证：$\boldsymbol\phi=(1,i)^\top/\sqrt2$、$\mathbf z=(1+i,\,-1+i)^\top$，则 $\boldsymbol\phi^\top\mathbf z=0$（错），而 $\boldsymbol\phi^{H}\mathbf z=\sqrt2(1+i)$，且 $\boldsymbol\phi(\boldsymbol\phi^{H}\mathbf z)=\mathbf z$ 精确还原。

等价做法是实分块：把复向量 $\mathbf z=\mathbf u+i\mathbf v$ 写成实向量 $(\mathbf u,\mathbf v)$，复矩阵 $\mathbf W$ 写成分块 $\begin{bmatrix}\mathrm{Re}\,\mathbf W&-\mathrm{Im}\,\mathbf W\\\mathrm{Im}\,\mathbf W&\mathrm{Re}\,\mathbf W\end{bmatrix}$，复数乘法与实分块乘法严格对应。论文把这一处理推广到阻抗的实部/虚部联合降阶，避免对视电阻率与相位分别建模时丢失相关性。由阻抗算视电阻率、相位是确定性变换：如 $f=1\,\mathrm{Hz}$、$Z=0.01(1+i)\,\Omega$，则 $\rho_a=|Z|^2/(\mu_0\omega)\approx25.3\,\Omega\cdot\mathrm m$，$\phi=45^\circ$。

## 5 敏感性分析：Sobol 指数

代理模型便宜后，可以对标量输出 $Y$（如某频率某测点的 $\log_{10}\rho_a$）做方差分解。参数独立时

$$\mathrm{Var}(Y)=\sum_i V_i+\sum_{i<j}V_{ij}+\cdots,\qquad S_i=\frac{\mathrm{Var}\big(\mathbb E[Y\mid\eta_i]\big)}{\mathrm{Var}(Y)},\qquad S_i^{T}=1-\frac{\mathrm{Var}\big(\mathbb E[Y\mid\boldsymbol\eta_{-i}]\big)}{\mathrm{Var}(Y)},$$

$S_i$ 是一阶指数（参数单独贡献），$S_i^T$ 是总效应指数（含与他人的交互），两者之差反映交互强度。GP 后验的解析结构使这些条件期望的方差可以解析或半解析计算，不必纯靠蒙特卡洛。

手算例子：$X,Y$ 独立等概率取 $\pm1$，输出 $F=10+2X+Y+XY$。四种组合 $F$ 取 $8,8,10,14$，总方差 $6$；一阶指数 $S_X=4/6$、$S_Y=1/6$，总效应 $S_X^T=5/6$、$S_Y^T=2/6$，交互占 $1-4/6-1/6=1/6$。注意结论依赖两件事：**先验分布的取法**（电导率对数均匀 vs 线性均匀会改变指数）和**标量输出的定义**（哪个频率、视电阻率还是相位），报告 Sobol 指数必须同时报告这两者。

## 6 代理模型的导数与反演用途

GP 均值对参数解析可导，链式法则给出响应雅可比 $\partial\hat{\mathbf f}/\partial\boldsymbol\eta=\boldsymbol\Psi\,\partial\hat{\mathbf a}/\partial\boldsymbol\eta$，再经阻抗到 $\log_{10}\rho_a$、相位的变换导数

$$\frac{\partial\log_{10}\rho_a}{\partial t}=\frac{2}{\ln 10}\mathrm{Re}\frac{\partial Z/\partial t}{Z},\qquad \frac{\partial\phi}{\partial t}=\mathrm{Im}\frac{\partial Z/\partial t}{Z},$$

即可把代理模型塞进高斯–牛顿迭代或贝叶斯采样（见贝叶斯反演一章）：每步迭代只需代理预测与解析雅可比，不再调用正演。手算练习中一个未知参数、两测点的正则化目标 $\Phi(x)=\frac12\|\hat{\mathbf f}(x)-\mathbf d_{\mathrm{obs}}\|^2+\frac{\lambda}{2}(x-x_{\mathrm{ref}})^2$ 用一步高斯–牛顿即可下降，验证了这条链路。

## 7 自己的 1D 复现结果

用自写 1D 层状 MT 正演复现整条流水线：150 个 LHS 快照、POD $r=8$、GP 映射系数、约 8 秒跑完，一个模型覆盖全部 49 个频率。测试误差：视电阻率平均 0.41%、最大 2.28%，相位平均 0.10°；Sobol 指数与精确正演算出的指数三位小数一致。频率依赖明显：1 Hz 附近黏土盖层 $S_1=0.949$（浅部信息主导），0.01 Hz 时上升流区升到 0.256、围岩 0.100（深部结构进入敏感范围）；先验取法改变指数数值但不改变排序。

## 8 适用边界与待弄清

- **几何固定前提**：指示函数划分不变、只有电导率变；边界移动、新增异常体都会改变响应流形，需要重新生成快照。
- **参数维数**：$K$ 增大时 LHS 覆盖变稀、GP 回归变难，快照成本随之上升；NI-RB 适合低维参数化（单元电导率、层厚等），不适合逐网格反演的高维模型——那是贝叶斯反演一章里精度矩阵与采样的问题。
- **外推**：GP 在快照参数范围外方差暴涨、均值回先验，代理模型不能替代范围外的正演验证。
- **误差预算**：POD 截断、GP 回归、正演离散三层误差要分别报告；只报总误差无法判断该加密快照还是增加模板。
