# SD-EPHS 理论与建模精讲讲义

> **全称**：Score-Distilled Energy-Shaped Port-Hamiltonian System（得分蒸馏标量哈密顿整形端口哈密顿系统）  
> **适用阶段**：P3 拟人步态动力系统建模（Unitree G1 2D 髋-膝平地 6 速原型 $\to$ 多维与闭环仿真拓展）  
> **编写日期**：2026-12-16  
> **核心主线**：P2 生物力学 PCA 几何不变量发现 $\to$ 解析构建 PHS 椭圆物理骨架 $\to$ 多尺度 Diffusion Teacher 学习 12 人步态分布 $\to$ 法向得分蒸馏整形唯一标量哈密顿量 $E_\theta$ $\to$ 拓扑认证零虚假小环 + 解析步频归一化 + 双腿反相耦合。

---

## 0. 总体技术架构总览

```mermaid
flowchart LR
    A["P2 髋-膝 PCA 几何发现<br/>(A,B,θ) 不变量 + q_c(v,g), f(v,g)"] --> B["解析共享 PHS 椭圆骨架<br/>H_ell(x) = 1"]
    C["12 人 × 6 速步态点云<br/>(去中心归一化 x)"] --> D["Stage 1: Teacher<br/>多尺度条件 DSM 得分网络 s_ψ(x,σ|c)"]
    B --> E["Stage 2: Student<br/>标量整形哈密顿量 E_θ = H_ell + w·ΔE_θ"]
    D -- "法向得分蒸馏<br/>(过滤切向密度偏差)" --> E
    E --> F["唯一临界点认证<br/>Crit(E_θ) = {0}"]
    F --> G["SD-EPHS 自治动力系统<br/>切向 f·Z·b_φ·J∇E_θ − 法向 γ(E_θ−1)∇E_θ"]
    G --> H["双腿反相 Kuramoto 耦合<br/>+ 运动等能线补偿"]
```

---

## 第一节：Port-Hamiltonian 能量整形与双势阱 Lyapunov 稳定性

### 1.1 传统 PHS 椭圆骨架的局限与“双谷底打架”问题
标准 2D 旋转椭圆 Port-Hamiltonian（PHS）骨架定义二次哈密顿能量：
$$H_{\text{ell}}(x) = \frac{\hat{x}_1^2}{A^2} + \frac{\hat{x}_2^2}{B^2}, \quad \hat{x} = R(\theta) x = \begin{bmatrix}\cos\theta & \sin\theta \\ -\sin\theta & \cos\theta\end{bmatrix} x$$
其中 $(A, B, \theta)$ 直接由 P2 跨 6 速、12 人去中心数据的 PCA 解析得到（CV 仅 3%–7%，为跨步态几何不变量）。

标准椭圆极限环对应等能线 $H_{\text{ell}}(x) = 1$。但如果直接把“椭圆阻尼项”和“Diffusion 得分项”硬相加：
- 椭圆阻尼试图把状态拉向**标准椭圆 $H_{\text{ell}}=1$**；
- 得分场试图把状态拉向**真实人类步态（含 Run 底部 24° 非凸深凹槽）**；
- 两个相互矛盾的势能谷底在凹槽处拔河，导致环心附近产生**虚假内圈小极限环**。

### 1.2 核心构造：标量整形哈密顿量 $E_\theta(x \mid c)$
遵循端口哈密顿控制理论中的 **IDA-PBC（能量整形）** 思想，**不叠加相互冲突的向量场**，而是直接整形**唯一的标量哈密顿函数**：
$$E_\theta(x \mid c) = H_{\text{ell}}(x) + w(x)\,\Delta E_\theta(x \mid c)$$
其中：
- **目标极限环**：单一闭合等能线 $\Gamma_c = \{x \in \mathbb{R}^2 : E_\theta(x \mid c) = 1\}$；
- **光滑门控窗 $w(x) \in [0, 1]$**：
  - 在原点极小核区（如 $r < r_{\text{core}}$）：$w(x) \to 0$，保证原点附近严格退化为标准椭圆，原点成为唯一光滑排斥点；
  - 在远场包络外（$r > r_{\text{far}}$）：$w(x) \to 0$，保证远场严格回归标准 PCA 椭圆，系统天然全局有界（Proper）；
  - 在步态包络内：$w(x) \approx 1$，允许 $\Delta E_\theta$ 自由刻画 Walk 与 Run 的 24° 深凹槽等非圆细节。

### 1.3 双势阱储存函数与自治动力学方程
定义以目标等能线 $E_\theta = 1$ 为唯一谷底的 **Lyapunov 储存函数（Storage Function）**：
$$V_\theta(x \mid c) = \frac{1}{2}\bigl(E_\theta(x \mid c) - 1\bigr)^2 \ge 0$$
其梯度为 $\nabla V_\theta = (E_\theta - 1)\nabla E_\theta$。由此直接写出 **SD-EPHS 自治动力学方程**：
$$\dot{x} = \underbrace{\omega_\phi(x, c)\, J_{\text{signed}}\,\nabla E_\theta(x \mid c)}_{\text{切向互联循环项}} \;-\; \underbrace{\gamma\,\bigl(E_\theta(x \mid c) - 1\bigr)\,\nabla E_\theta(x \mid c)}_{\text{法向耗散吸引项 } -\gamma \nabla V_\theta}$$
其中 $J_{\text{signed}} = \text{rot} \cdot \begin{bmatrix}0 & -1 \\ 1 & 0\end{bmatrix}$ 为反对称互联矩阵（$\text{rot} \in \{+1, -1\}$ 由数据旋向自动确定），$\omega_\phi(x, c) > 0$ 为正标量速度调制函数，$\gamma > 0$ 为法向吸引增益。

### 1.4 严格数学性质（为什么能 100% 根治虚假小环？）
1. **先天严格正交**：由于 $J_{\text{signed}}^T = -J_{\text{signed}}$，任意向量 $u$ 都满足 $u^T J_{\text{signed}} u \equiv 0$，因此：
   $$\bigl(\nabla E_\theta\bigr)^T \bigl(J_{\text{signed}} \nabla E_\theta\bigr) \equiv 0$$
   切向推进力与法向吸引力在全空间处处严格垂直，**物理结构上绝不互相抵消**。
2. **环上永不卡死**：在极限环 $E_\theta = 1$ 上，法向项 $(E_\theta - 1)\nabla E_\theta = 0$，但 $\nabla E_\theta \neq 0$，因此切向流 $\omega_\phi J_{\text{signed}} \nabla E_\theta$ 始终严格非零（克服了纯 SGVF 脊线上 Score 归零导致必须额外拼接独立切向网络的缺陷）。
3. **Lyapunov 单调衰减定理**：沿系统任意轨迹求 $V_\theta$ 的时间导数：
   $$\dot{V}_\theta = \nabla V_\theta^T \dot{x} = (E_\theta - 1)\nabla E_\theta^T \Bigl(\omega_\phi J_{\text{signed}}\nabla E_\theta - \gamma(E_\theta - 1)\nabla E_\theta\Bigr) = -\gamma\bigl(E_\theta - 1\bigr)^2 \|\nabla E_\theta\|^2 \le 0$$
4. **几乎全局唯一极限环的充要条件（拓扑认证核心）**：
   只要满足 **唯一临界点条件**：
   $$\operatorname{Crit}(E_\theta) \triangleq \{x : \nabla E_\theta(x) = 0\} = \{0\}$$
   （即除原点外全平面处处 $\|\nabla E_\theta(x)\| > 0$），由 Morse 理论与 LaSalle 不变集原理可严格证明：
   - 原点 $x = 0$ 是唯一的平衡点且为不稳定排斥点；
   - 等能线 $\Gamma_c = \{E_\theta = 1\}$ 是**单连通、唯一的闭合周期轨道**（即使轨道高度非凸、存在 24° 深凹槽，也绝不可能产生任何虚假内环！）；
   - 除原点外，平面上任意初值都渐近收敛至 $\Gamma_c$，且横向 Floquet 收敛指数解析为：
     $$\lambda_\perp = -\frac{\gamma}{T}\int_0^T \|\nabla E_\theta(x^\star(t))\|^2\, dt < 0$$

---

## 第二节：多尺度 Diffusion Teacher 与法向得分蒸馏

### 2.1 为什么不能直接用双势阱能量做 Denoising Score Matching？
在加噪数据 $y = x_0 + \sigma\epsilon$ 上，最优 DSM 得分 $\mathbf{s}^\star(y, \sigma) = \nabla_y \log p_\sigma(y)$ 包含三种混合效应（参见 arXiv:2603.20645）：
1. 指向真实流形的**法向几何吸引**（我们需要的）；
2. 由于人类步态支撑相慢、摆动相快导致的**沿轨道切向密度不均匀梯度**（干扰几何！）；
3. 有限噪声尺度 $\sigma$ 下的**曲率偏置与 12 人跨个体带宽**。

而结构化双势阱梯度 $-\nabla V_\theta = -(E_\theta - 1)\nabla E_\theta$ 在轨道上恒为零，因此一般意义下 $\nabla \log p_\sigma \neq -\nabla[\frac{1}{2}(E_\theta - 1)^2]$。强行直接拟合会把切向密度不均扭曲进几何形状里。

### 2.2 Teacher-Student 法向得分蒸馏（Geometry-Aware Normal Score Distillation）
- **Stage 1（Teacher：无约束多尺度条件 DSM）**：
  在 12 名受试者平地数据上训练无约束条件得分网络 $\mathbf{s}_\psi(x, \sigma \mid c)$：
  $$\mathcal{L}_{\text{DSM}}(\psi) = \mathbb{E}_{\sigma, x_0, \epsilon}\!\left[\left\|\sigma \mathbf{s}_\psi(x_0 + \sigma\epsilon, \sigma \mid c) + \epsilon\right\|^2\right]$$
  Teacher 负责忠实吸收多受试者无序/带噪点云的多尺度几何分布（不强加能量约束，极易收敛）。
- **Stage 2（Student：标量哈密顿量 $E_\theta$ 蒸馏）**：
  冻结 Teacher，仅将 Teacher 得分场沿学生法向 $n_\theta = \operatorname{stopgrad}\!\left(\frac{\nabla E_\theta}{\|\nabla E_\theta\|}\right)$ 的投影蒸馏进 $E_\theta$（自动剥离切向密度偏差）：
  $$\mathcal{L}_{\text{score}} = \mathbb{E}\!\left[w_\sigma \Bigl(n_\theta^T \mathbf{s}_\psi(x, \sigma \mid c) + \alpha_\sigma (E_\theta - 1)\|\nabla E_\theta\|\Bigr)^2\right]$$
  联合以下总目标训练 $E_\theta$：
  $$\mathcal{L}_{\text{Stage2}} = \lambda_d \mathcal{L}_{\text{score}} + \lambda_o \mathcal{L}_{\text{orbit}} + \lambda_t \mathcal{L}_{\text{tangent}} + \lambda_p \mathcal{L}_{\text{PCA}} + \lambda_c \mathcal{L}_{\text{critical}}$$
  - $\mathcal{L}_{\text{orbit}}$：在群体代表性平均参考轨线上锚定 $E_\theta \approx 1$；
  - $\mathcal{L}_{\text{tangent}}$：让 $J_{\text{signed}}\nabla E_\theta$ 的方向与真实数据速度方向对齐；
  - $\mathcal{L}_{\text{PCA}}$：在无数据支撑区保持 $\Delta E_\theta$ 平滑回归 PCA 先验；
  - $\mathcal{L}_{\text{critical}}$：对非原点核区外的采样点施加梯度下界惩罚 $\operatorname{ReLU}(m - \|\nabla E_\theta\|)^2$，确保 $\operatorname{Crit}(E_\theta) = \{0\}$。

> **在线部署优势**：训练完成后，部署阶段**完全不需要多步 Diffusion 采样**，只需前向一次极轻量的标量网络 $E_\theta$ 与节奏网络 $b_\phi$（单步 `< 0.1 ms`）。

---

## 第三节：解析精确步频归一化与 Walk $\to$ Run 运动等能线补偿

### 3.1 解析精确步频控制（周期误差 `< 0.5%`）
当轨道从椭圆变形为非圆人类步态后，仅靠 $\nabla E_\theta$ 的模长无法保证自然绕行一圈的时间恰好等于真实步态周期 $1/f(v, g)$。

为此，将切向速度系数分解为三个物理含义独立的因子：
$$\omega_\phi(x, c) = f(v, g)\, Z(c)\, b_\phi(x, c)$$
- **$b_\phi(x, c) > 0$**：轻量正标量网络，学习**单周期内的相对快慢节奏**（支撑相慢、摆动相快）；
- **$f(v, g)$**：由 P2 PCA 线性规律（Walk 段 $R^2 = 0.995$）给出的目标步频（Hz）；
- **$Z(c)$**：沿闭合等能线 $\Gamma_c = \{E_\theta(x, c) = 1\}$ 的**解析归一化积分常数**：
  $$Z(c) = \oint_{\Gamma_c} \frac{ds}{b_\phi(x, c)\,\|\nabla E_\theta(x, c)\|}$$

**验证闭环周期**：沿 $\Gamma_c$ 绕行一周的切向速率为 $\|\dot{x}\| = \omega_\phi \|\nabla E_\theta\| = f(v, g) Z(c) b_\phi \|\nabla E_\theta\|$，因此绕行一整圈的时间严格等于：
$$T = \oint_{\Gamma_c} \frac{ds}{\|\dot{x}\|} = \frac{1}{f(v, g) Z(c)} \oint_{\Gamma_c} \frac{ds}{b_\phi \|\nabla E_\theta\|} = \frac{1}{f(v, g)}$$
*(特例验证：对未形变椭圆且 $b_\phi \equiv 1$，该积分退化回标准椭圆角速度 $2\pi A B f$。)*

### 3.2 Walk $\to$ Run 连续切换时的运动等能线补偿
当外部条件 $c(t) = (v(t), g(t))$ 随时间连续变化时，能量 $E_\theta(x(t), c(t))$ 的全导数多出一项条件漂移项：
$$\dot{E}_\theta = -\gamma(E_\theta - 1)\|\nabla E_\theta\|^2 + \partial_c E_\theta \cdot \dot{c}$$
在轨道邻域内叠加一项解析补偿速度：
$$\dot{x}_{\text{comp}} = -\frac{\nabla E_\theta}{\|\nabla E_\theta\|^2}\bigl(\partial_c E_\theta \cdot \dot{c}\bigr)$$
即可精确抵消 $\partial_c E_\theta \cdot \dot{c}$，在连续变速与 Walk $\to$ Run 切换瞬间依然保持能量误差单调衰减。还原回物理关节角时，再叠加上条件环心平移 $q(t) = q_c(v, g) + s \cdot x(t)$。

---

## 第四节：双腿反相 Kuramoto 耦合与站立起步

### 4.1 保持 Lyapunov 稳定性的双腿反相耦合
左右腿共享同一套 $E_\theta, b_\phi, f$，分别维护 2D 状态 $x_L, x_R$，仅在切向速度倍率上施加反相 Kuramoto 耦合（限制 $k_{\text{cpl}} \in (0, 0.4)$ 保证速度恒正）：
$$\dot{x}_L = f Z b_\phi(x_L)\Bigl(1 + k_{\text{cpl}}\sin(\psi_L - \psi_R)\Bigr) J_{\text{signed}}\nabla E_\theta(x_L) - \gamma(E_\theta(x_L)-1)\nabla E_\theta(x_L)$$
$$\dot{x}_R = f Z b_\phi(x_R)\Bigl(1 + k_{\text{cpl}}\sin(\psi_R - \psi_L)\Bigr) J_{\text{signed}}\nabla E_\theta(x_R) - \gamma(E_\theta(x_R)-1)\nabla E_\theta(x_R)$$
其中 $\psi_i = \operatorname{atan2}(\hat{x}_{i,2}/B,\; \hat{x}_{i,1}/A)$。
- **相位差动力学**：$\dot{\Delta\psi} = \dot{\psi}_L - \dot{\psi}_R \propto +2 k_{\text{cpl}} \sin(\Delta\psi)$，使得 **$\Delta\psi = 0$（同相）为不稳定排斥点，$\Delta\psi = \pi$（严格 $180^\circ$ 反相）为全局渐近稳定吸引点**；
- **零轨道畸变**：由于耦合项仅乘在反对称互联项 $J_{\text{signed}}\nabla E_\theta$ 前，两腿的 $\dot{V}_\theta(x_L) \le 0, \dot{V}_\theta(x_R) \le 0$ 严格不受影响。

### 4.2 站立起步（对称破缺）
静止站立时 $q_L(0) \approx q_R(0)$（即 $\Delta\psi \approx 0$）。在起步瞬间只需施加一个微小的先迈腿偏置（如左脚先迈 $\epsilon_{\text{init}} = +0.05\text{ rad}$），由于 $\Delta\psi=0$ 是排斥点，左腿立即加速前摆、右腿相对滞后进入后蹬支撑，在 0.5–1 步内平滑拉开至 $180^\circ$ 反相稳态步态。

---

## 第五节：核心参考文献谱系（2024–2026）

1. **Port–Hamiltonian Diffusion Models: A Control-Theoretic Perspective on Generative Modeling**, arXiv:2601.06071 (2026) — 奠定扩散得分与端口哈密顿能量耗散的统一控制论视角。
2. **Lyapunov-Guided Diffusion**, NeurIPS 2025 — 将 Lyapunov 稳定性证书融入扩散控制框架。
3. **Guiding Vector Field Generation via Score-based Diffusion Model (SGVF)**, ICRA 2026 (arXiv:2604.24487) — 得分诱导引导向量场与奇异点分析。
4. **Diffusion Score Decomposition and Manifold Curvature**, arXiv:2603.20645 (2026) — 阐明有限噪声得分中法向几何与切向密度/曲率偏差的解耦必要性。
5. **Hamiltonian Score Matching and Generative Flows**, NeurIPS 2024 — 哈密顿系统与得分生成建模融合。
6. **Reactive Motion Generation via Phase-varying Neural Potential Functions (PNPF)**, IEEE RA-L / ICRA 2026 — 机器人周期运动的神经势能函数方法。
7. **Yi et al., Pumping-and-Damping Orbital Stabilization**, Automatica 2020 (arXiv:1903.04070) — 端口哈密顿轨道稳定化的经典控制理论基石。

---

## 第六节：两步实验验证路线与硬验收指标

- **Step 1（单速机理攻关：Walk 4 km/h & Run 7 km/h）**：
  - 对比 5 组模型：固定 PCA-PHS / 纯 SGVF / 无 Diffusion 标量能量整形 / 直接能量 DSM / **SD-EPHS**；
  - 验收门槛：$E_\theta=1$ 单连通、非原点 0 临界点、Run 深凹槽与平均环 RMSE `< 2°`、步频误差 `< 0.5%`、横向 Floquet 指数严格为负、0 虚假吸引子。
- **Step 2（平地 6 速条件化 + Walk $\to$ Run 切换 + 低速外推 + 双腿耦合仿真）**：
  - 在 Step 1 全部达标后接入 $(v, g)$ 条件网络、运动等能线补偿与双腿反相耦合验证。
