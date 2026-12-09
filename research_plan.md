# 人形机器人下肢条件极限环建模与局部参考轨迹引导学习方案

> **目标平台**：29-DoF Unitree G1（核心建模聚焦下肢 12 DoF，上肢采用开源协同/姿态保持奖励）  
> **仿真与训练框架**：`mjlab`（本地 GPU 可直接运行）  
> **研究侧重**：偏算法创新（周期性自由度定量解耦 + 条件微分同胚极限环建模 + 相位无关局部参考轨迹生成）  
> **执行周期**：8 周（约 2 个月），产出可支撑论文发表的完整模型、仿真部署、消融实验与定量评估

---

## 一、总体技术架构

```mermaid
flowchart LR
    A["多模态人体步态数据<br/>(S01-S12, Walk 3-5kph × 0/5/10°, Run 6-8kph)"] --> B["下肢运动学重定向<br/>(SubjectInfo + Landmark -> G1 12-DoF)"]
    B --> C["周期性自由度定量筛选<br/>(频域/相平面/对称性/一致性)"]
    C --> D1["核心周期 DoF<br/>(D_per)"]
    C --> D2["平衡调节 DoF<br/>(D_bal)"]
    D1 --> E["条件微分同胚极限环 DS<br/>(INN + Supercritical Hopf, c=(v, theta))"]
    E --> F["状态感知局部参考生成器<br/>(Phase-Free Local Rollout)"]
    F --> G["mjlab 29-DoF G1 RL 训练<br/>(优先 Tracking Reward, 消融 Residual RL)"]
    D2 --> G
    H["上肢 17-DoF 开源协同/固定奖励"] --> G
```

---

## 二、核心模块详细设计

### 模块 1：数据解析与 G1 下肢运动学重定向
- **输入数据**：`S01`–`S12` 共 12 名受试者的 Walking（3/4/5 km/h × 0/5/10% grade，对应 $0^\circ / 2.86^\circ / 5.71^\circ$）与 Running（6/7/8 km/h）trials（QC 剔除原数据集 `LASI/LPSI` 标反损坏试次 `S03_V04_D10`，留存 **143 个有效 trial**，经调优版 M3 形态辨识与轨迹优化定案落盘至 `dataset/processed/`）。
- **周期切分与质检**：直接利用官方 `GaitEvent`（`RHS/RTO/LHS/LTO`）切分完整步态周期，剔除启停过渡段与异常毛刺。
- **消除个体差异的重定向管线**：
  1. 读取 `SubjectInfo` 中的 `RLegLength / LLegLength / HipDistance` 及 `SegParams` 体段长度，将 `Landmark`（`RHJC/LHJC/RKJC/LKJC/RAJC/LAJC`）与足部关键点按 G1 腿长比例归一化缩放；
  2. 基于 G1 URDF/MJCF 模型，利用优化 IK（如 `mink` / `pinocchio` / `mujoco` damped least-squares）将下肢轨迹统一映射到 G1 下肢 12 DoF 关节角 $q_{12}(t)$ 与平滑角速度 $\dot{q}_{12}(t)$；
  3. 同步保存条件标签 $c = (v, \theta)$（速度、坡度）、归一化相位 $\phi \in [0, 2\pi)$、接触状态及 GRF。

### 模块 2：下肢周期性自由度定量筛选与解耦
在 G1 下肢 12 DoF（左右各 `hip_pitch/roll/yaw, knee, ankle_pitch/roll`）上计算 4 项定量指标，避免拍脑袋选关节：
1. **谐波能量比（Harmonic Energy Ratio, HER）**：基频 $f_0$ 及前 3 次谐波能量占总能量比例，度量信号周期纯度；
2. **相空间轨线紧致度（Orbital Coherence）**：以 `RHS` 对齐相位后，在 $(q_i, \dot{q}_i)$ 相平面上计算归一化管宽（Tube Width），越小说明极限环结构越清晰；
3. **双侧反相对称性（Bilateral Anti-Phase Symmetry）**：左右对称关节移相 $\pi$ 后的相关系数；
4. **跨受试者一致性（Cross-Subject Consistency）**：重定向后 12 位受试者平均轨线的方差比，验证跨人泛化稳定性。

> **解耦输出（P2 已定量定案）**：经 143 组数据四维定量评分（双口径 HER + 相平面 Orbital Coherence + 双侧反相对称性 BAS + 临床金标准 CMC）及 Hilbert CRP / PCA 低维流形验证，下肢 12 DoF 存在 **0.129 宽自然断层**，跨 12 人、12 细分工况及 M1/M2/M3 三套重定向方法实现 **100% 零例外分离**：
> - **核心周期集合 $\mathcal{D}_{\text{per}}$（8 DoF）**：`hip_pitch (0.992), knee (0.986), hip_roll (0.939), ankle_pitch (0.935)`；
> - **平衡调节集合 $\mathcal{D}_{\text{bal}}$（4 DoF）**：`ankle_roll (0.806), hip_yaw (0.761)`（交由 RL 自由维持足底侧向贴合与航向稳定）。

### 模块 3：条件微分同胚极限环动力系统（核心算法创新）
借鉴 *OSMPs* (`arXiv:2507.10602`) 与 *ImitationFlow* (`arXiv:2010.13129`) 的思想，面向多工况双足步态设计：

1. **潜空间标准极限环（Canonical Latent Limit Cycle）**：
   - 构造带条件频率 $\omega(c)$ 与横向收缩率 $\alpha > 0$ 的超临界 Hopf 振子（极坐标形式 $\dot{r} = \alpha r (r^*(c)^2 - r^2),\ \dot{\phi} = \omega(c)$），在潜空间提供**严格指数轨道稳定性**与全局吸引域。
   - 对于多自由度耦合，可扩展为耦合高维标准环面或在潜空间以 2D Hopf 主导周期演化 + 其余维指数收缩至零（Transverse Contraction）。
2. **条件微分同胚映射（Conditioned Coupling Flow / INN）**：
   - 使用条件 Affine/Spline Coupling Layers 构造光滑可逆网络 $\Phi_c: \mathcal{X} \to \mathcal{Z}$ 及其解析逆 $\Phi_c^{-1}$，条件输入为 $c = (v, \theta)$；
   - 在 G1 周期自由度相空间诱导自治动力系统：
     $$\dot{x} = f_\psi(x; c) = J_{\Phi_c}^{-1}(x)\, f_{\text{latent}}(\Phi_c(x); c)$$
   - 数学上**严格保持极限环的拓扑结构、渐近稳定性与横向收缩性**，同时能拟合膝关节双峰等复杂非圆相轨线及 Walk→Run 流形形变。
3. **联合训练损失**：
   - **向量场匹配损失**：$\mathcal{L}_{\text{vf}} = \|\dot{x}_{\text{data}} - f_\psi(x_{\text{data}}; c)\|^2$；
   - **短视野多步积分损失**：$\mathcal{L}_{\text{rollout}} = \sum_{k=1}^{H} \|x_{t+k} - \hat{x}_{t+k}\|^2$，保证在线积分不漂移；
   - **条件流形平滑正则**：促进不同速度（3–8 km/h）与坡度（0/5/10）之间的连续插值。

### 模块 4：状态感知局部参考轨迹生成与 `mjlab` G1 训练
- **在线局部参考生成（Phase-Free Local Rollout）**：
  - 在每个 RL 控制步，直接将机器人当前下肢周期状态 $x_t$ 输入极限环动力系统，无需外部时钟 $t$；
  - 向前积分短视野（如 $H=1\text{--}5$ 步，对应 $0.02\text{--}0.10\text{ s}$），输出**既将偏差拉回极限环、又沿切向稳步推进的局部参考状态 $x^{\text{ref}}_{t+1:t+H}$**；
  - 若外力推搡导致步态滞后，局部参考自动贴合当前真实进度，消除全局参考的“时间错位拉扯”。
- **与 `mjlab` RL 的结合策略**：
  - **主线先跑通**：局部参考跟踪奖励（Local Trajectory / Vector-Field Tracking Reward）+ **三层解剖功能分层与扰动感知自适应放松**（核心推进层 `hip_pitch / knee` 高权重刚性跟踪；环境耦合周期层 `hip_roll / ankle_pitch` 采用温和权重，遇侧向推搡放松 `hip_roll`、遇不平整地面/接触冲击放松 `ankle_pitch`）+ 速度/坡度任务奖励 + 平衡/平滑正则 + 上肢开源协同/固定奖励；
  - **消融对比 Residual RL**：将极限环输出作为基础先验动作 $a_{\text{lc}}(x_t, c)$，RL 学习残差 $\Delta a$；若 Residual RL 在抗扰/收敛上显著更优，则切换为论文主方法。

---

## 三、对比与消融实验矩阵

### A. 离线建模评估（纯算法层，不依赖 RL）
| 评估维度 | 对比对象 | 核心指标 |
| :--- | :--- | :--- |
| **相轨线拟合与重构** | Hopf-CPG / MLP-NODE / PAE-FLD / **本文模型** | 关节角 RMSE、相平面 Hausdorff / Chamfer 距离 |
| **零样本跨工况泛化** | 留出速度（如 4 kph / 7 kph）与留出坡度（5°）测试 | 插值重构误差、步频预测误差 |
| **跨受试者泛化** | 留一受试者交叉验证（LOSO） | 跨人平均误差 |
| **轨道稳定性验证** | 施加随机大初始偏置 $\Delta x_0$ | 回归极限环时间（Recovery Time）、是否发散 |

### B. 闭环仿真评估（`mjlab` 29-DoF G1）
| 对比组别 | 说明 |
| :--- | :--- |
| **B0: Pure RL (No Ref)** | 无参考轨迹，仅任务与基础步态奖励 |
| **B1: Time-Indexed Global Ref** | 传统 DeepMimic 风格固定时钟全局参考 |
| **B2: Classical Hopf-CPG** | 经典 Hopf 振子周期先验 |
| **B3: Latent Harmonic (FLD-style)** | 周期自编码器/傅里叶潜空间局部参考（无显式横向收缩保证） |
| **Ours-Reward** | 本文条件极限环 + 局部参考跟踪奖励 |
| **Ours-Residual** | 本文条件极限环基础动作 + Residual RL |
| **Ablation: 6-DoF vs 8-DoF ($\mathcal{D}_{\text{per}}$) vs 12-DoF** | 验证定量周期性自由度解耦与纳入 `hip_roll` 的必要性 |
| **Ablation: Fixed Weight vs Disturbance-Adaptive Relaxation** | 验证 `hip_roll / ankle_pitch` 扰动自适应放松在推搡与不平整地面上的收益 |
| **Ablation: W/ vs W/O Retargeting** | 验证 G1 下肢重定向缓解个体差异的效果 |

> **核心评测指标**：训练样本效率（收敛步数）、步态自然度（相轨线相似度 & CoT 运输成本）、**外力推搡恢复成功率与恢复时间（Push Recovery）**、Walk ↔ Run 连续变速平滑度、0°/5°/10° 斜坡跟踪精度。

---

## 四、8 周（2 个月）执行时间规划

| 阶段 | 时间 | 核心里程碑与交付物 | 验收标准 |
| :--- | :--- | :--- | :--- |
| **P1: 数据体检与重定向** | **Week 1（已完成）** | 精读数据集原论文确认坡度/坐标定义；实现 M1/M2/M3 重定向管线、全量 429 组评测与调优版 M3 定案 | 产出 143 个有效 G1 标准步态 CSV（`dataset/processed/`），零穿模、平滑度与跨人一致性全场领先 |
| **P2: 周期 DoF 定量分析** | **Week 2（已完成）** | 实现四维周期性指标 + Hilbert CRP + 临床 CMC + PCA 流形检验，生成 `fig1`–`fig5` 与跨人/跨工况/跨方法验证报告 | 定案 **8-DoF $\mathcal{D}_{\text{per}}$** vs **4-DoF $\mathcal{D}_{\text{bal}}$**（100% 跨人/跨工况零例外分离）与三层自适应放松机制 |
| **P3: 极限环模型研发** | **Week 3–4** | 实现条件微分同胚极限环（INN + Hopf）并完成离线训练；实现 FLD / Hopf-CPG / 无稳定约束 NODE 离线对比 | 离线重构误差、未见速度/坡度插值、大扰动回归稳定全部达标，且单步推理 < 0.5 ms |
| **P4: `mjlab` 环境与主线跑通** | **Week 5** | 在 `mjlab` 搭建 29-DoF G1 行走/跑步/斜坡环境；跑通 B0 纯 RL 与 `Ours-Reward` 主线 | G1 能稳定跟踪 3–8 km/h 速度指令，呈现自然周期步态 |
| **P5: Residual 对比与跨工况扩展** | **Week 6** | 实现 `Ours-Residual` 并与 `Ours-Reward` 对比定型主线；完善 Walk ↔ Run 变速与斜坡课程 | 确定最终主方法，实现平滑 Walk-to-Run 切换与 0–10° 爬坡 |
| **P6: 全套消融与抗扰评测** | **Week 7** | 补齐 B1/B2/B3 及消融组（多 random seed）；编写自动化 Push Recovery 与能耗评估脚本 | 形成完整的定量对比表格，确认核心指标（尤其抗扰与自然度）优势 |
| **P7: 图表汇总与复现整理** | **Week 8** | 整理所有论文级可视化（向量场/流形图、相轨线对比、训练曲线、仿真演示视频）与代码仓库 | 所有实验可一键复现，素材完备可直接进入论文撰写阶段 |

---

## 五、关键风险与应对预案

1. **人体 6–8 km/h 跑步与 G1 硬件极限差距**：G1 腿长约比成人短，直接按绝对速度（m/s）对齐可能超出 G1 步频/关节力矩极限。  
   - **对策**：采用 **Froude 数（$Fr = v^2 / (g L)$）无量纲速度缩放**，将人体 3–8 km/h 按腿长比 $L_{\text{G1}} / L_{\text{human}}$ 合理映射到 G1 物理可行的速度区间！
2. **INN 微分同胚表达能力与雅可比计算开销**：如果 Coupling Layer 过深，RL 在线求逆雅可比 $J_{\Phi_c}^{-1}$ 可能拖慢并行仿真。  
   - **对策**：利用下肢周期自由度低维（6–12 维）的优势，使用轻量级 3–4 层 Affine Coupling Flow，并在 PyTorch 中做向量化批量推理（支持 `mjlab` 数千并行环境同时前向，耗时极低）。
3. **本机显存与训练时长限制**：  
   - **对策**：`mjlab` 环境数按本机显存调优，优先在离线阶段把极限环模型打磨到极高水准，再进入 RL 批量消融，避免在 RL 阶段盲目试错浪费算力。
