# 修复轨迹"接回"原轨迹（Connect-back VP Repair）：研究思路、文献定位与 Demo 验证

> **已被取代（2026-11-02）：** 经后续讨论，方案改为"只做同一时刻接回、只在 $T$ 处接回，并配合可靠的预判过滤器"，时移接回不再采用。当前方法见 `doc/connect_back_method_current.md`。本文保留作为讨论记录与文献调研。

> 日期：2026-11-02
>
> 依据：
> - 论文草稿 `/data_linux/draft/vp_repair/draft.tex`
> - 讨论纪要 `轨迹速度剖面修复_讨论历史总结.docx`
> - 本工作区的代码，以及已有的 bridge 原型
> - 两轮多智能体文献调研：6 个方向，约 450 次检索与核验，85 篇条目经检索核实
> - 一轮针对本文 4 个思路的对抗式审稿（找 prior art，挑证明漏洞）
> - 本次新做的 demo `connectback_demo/`，未改动任何已有文件
>
> 标注约定：
> - **[已证]** 给出证明要点，在所述假设下成立
> - **[实验]** 来自本次 demo
> - **[猜想]** 未证明
> - **(未核实)** 审稿 agent 凭知识提出、因检索额度用尽而未在线核实的文献

---

## 0. 一页结论

**核心判断。**
- "接回"有三种：同时刻接回、时移接回、空间平移（见 §2.1）。
- 论文现有的减速修复，实际上停在"空间平移"上：落后一段距离，再用原来的速度–时间剖面往前开。
- 同时刻接回（$x_k=x^{\mathrm{nom}}_k$，已有 bridge 原型固定在 $T$）有一个结构性障碍，即**时间亏欠**。减速或让行之后落后了，要追回就得开得更快，而这正是安全距离和让行规则所禁止的。
- **时间弹性接回** $x_k=x^{\mathrm{nom}}_{k-\delta}$ 让车辆晚 $\delta$ 步回到原计划的"位置–速度剖面"上，之后完整重放原计划。它基本消除了这一障碍。

**Demo 关键数字。** 数据为 highD 的 148 个 RG 用例，60 步时域。所有成功都由原 monitor 在完整拼接轨迹上严格校验 [实验]。

| 方法 | 舒适限值 $a\in[-8,3]$, $\lvert j\rvert\le10$ | 代码默认限值 $a\in[-15,15]$, $\lvert j\rvert\le1000$ |
|---|---:|---:|
| 论文现有单向修复（不接回） | 145 | 146 |
| 在 $T$ 处接回（已有 bridge 原型的设定） | 42 | 55 |
| **最早同时刻接回**（扫描 $c\le T$） | **90** | 109（RG1 追回时峰值加速度中位 10.9 m/s²） |
| **+ 时间弹性接回补救** | **+55 → 145** | +37 → 146 |

对上表的六点解读：
- **成功率基本持平，且之后完全回到原计划。**
  - 舒适限值下，"同时刻或时移接回"的成功率与单向修复基本持平：145/148。
  - 若保守地排除 3 例"时域末端伪成功"（延迟把名义违规推出时域，见 §3.3），则为 142/148。
  - 与单向修复的区别是：接回点之后完全回到原计划。
- **IN 规则（79 例，多为 4 s 时域）。**
  - 单向修复 65/79。
  - 同时刻接回只有 3/79。
  - 时移接回使总数达到 23/79（已排除伪成功），其中 IN5 13/21，IN4 6/9。
  - IN1 为 0/40：在 4 s 内结构上不可能接回，与 A4 的定量条件一致。
- **所需延迟很小。** 所用延迟 $\delta$ 为 1–6 步，多数为 1–2 步，即 0.2–0.4 s。
- **原计划被保留的比例。** 同时刻接回点的中位位置为 $0.74T$，即原计划的后 26% 被逐点保留；RG2 为 42%。
- **同一用例上偏差更小。** 同时刻接回解的累计偏差比单向解小的用例占 77/90，偏差比值中位为 0.54。
- **差异来自追赶，而非违规持续时间。** 在 RG1 上，"同时刻能接回"与"需要延迟才能接回"这两组用例中，名义轨迹最后一次违规距离 $T$ 的中位都是 13 步。时间亏欠才是区别所在：能否追得回来。

**一个重要的"副产品"发现 [已证+实验]。**
- 由"见证传递"可知：在 $c$ 处成功的拼接轨迹，在任何 $c'>c$ 处也必然合法。
- 但在 RG2 上，demo 在某个 $c<T$ 处 44/44 全部成功，而在 $T$ 处只有 12/44 成功。
- 这说明"在 $T$ 处接回失败"主要来自**管线保守性**：后缀上提取出的规则界只是充分条件。它不是物理不可行。
- 用精确的后缀求值取代这些保守界，本身就有很大价值。

**文献定位。**
- Lin（TUM 博士论文，2025，Sec. 4.1）**明确把"把修复轨迹接回初始计划剩余部分"列为未来工作**。他指出两点尚未解决：如何无缝接回，以及在什么条件下可行。
- 离散的、或不带规则的近邻工作已经存在：
  - LTL 局部修订并桥接回原后缀（Guo 等，ICRA'13）
  - k-stabilizing / admissible shields
  - gatekeeper 的切换时刻搜索
  - Time Shift Governor
  - 逐谓词的时间鲁棒度（Donzé–Maler；Rodionova 等的 asynchronous temporal robustness）
  - Werling'10 中可变终止时间的 merging 模式
  - 行为树 trace 修复（Schirmer 等，TACAS'26）
- 尚无工作在"连续时间索引 + STL 交通规则（含过去算子）+ 仅速度修复"这一设定下，同时做到以下几点：
  - 自动选取右边界
  - 给出拼接与时移语义
  - 给出后缀验证分解
  - 给出时间亏欠分析

**四个思路**（对抗式审稿后重组）：

| 思路 | 一句话 | 新颖性（审稿后的诚实评估） | 可行性 | Demo |
|---|---|---|---|---|
| **A（主线）时间弹性接回修复** | 统一同时刻接回与时移接回，联合选择接回点 $c$ 与延迟 $\delta$；给出接合点引理、拼接窗口，以及谓词时移分类下的"继承 + 精确重验" | 中高：组合与设定新；单个引理大多属于标准结论 | 高 | ✅ 已跑通 |
| **B 接回感知的惰性 SMT** | 把接回选择 $(c,\delta)$ 作为 SAT 变量；用 LP 不可行证书学习接回子句与混合粒度细化；后缀已知时做见证消解 | 中：机制有先例（SMC、Ghosh'16、MAPS²），组合与对象新 | 中 | 部分 |
| **C 多目标接回选择与可解释诊断** | 平移不变的修复足迹；在（窗口长度、时间欠账、舒适性）上做 Pareto 前沿；用 IIS 映射回规则子句，解释"为什么不能按时接回" | 中低（单独成文偏小） | 高 | 未做 |
| **D 闭环：接回作为安全层的"交还控制"** | 递推可行性与终端集；时间欠账吸收；后车安全；计划一致性 | 中：连接 Simplex/shield 与 STL 修复 | 中 | 未做 |

**推荐。**
- **主论文 = A**，并入 C 的选择准则与诊断，以及 D 的闭环实验。
- **第二篇 = B**，或者偏控制理论的 D。

---

## 1. 我对当前方法与已有原型的理解

### 1.1 论文方法要点（*Speed is Compliance*）

- **建模。** 沿原轨迹的几何路径只重规划纵向速度剖面。状态为 $(s,v)$；加速度与 jerk 用 $v$ 的差分表示，整体是一个 LP。
- **命题抽象。** 规则先转 NNF，再做约束感知的命题抽象（constraint-aware propositional abstraction）：
  - $\mathbf G$ 对析取的分配是一个充分条件（会更强）；
  - $\mathbf F/\mathbf O$ 按集合 $D$ 展开；
  - 最后转成 CNF 交给 SAT 求解。
- **PVE。** 由 jerk 受限的极值 rollout 得到单向区间：减速时为 $[q^{\mathrm{dec}},q^{\mathrm{init}}]$，加速时为 $[q^{\mathrm{init}},q^{\mathrm{acc}}]$。在区间上做三值估计，用于固定 SAT 变量，并细化激活域 $\mathcal K_i$。
- **修复方向。** 修复是单向的：减速时 $s\le s^{\mathrm{init}}$、$v\le v^{\mathrm{init}}$，加速时反过来。修复从 $k=1$ 开始。

### 1.2 工作区已有的 bridge 原型（未提交）

- **设定。**
  - 固定两端：$k_L=0$，$k_R=T$。
  - 状态扩为 $z_k=[s_k,v_k,a_{k-1}]$。
  - 前向盒与后向盒逐步求交，可选做 LP 精确投影。
  - 不限方向；目标为 $\sum|s-\hat s|$，之后再跑一次平滑 LP。
- **旧结果。** 60 步、终端容差 0.2 m / 0.2 m/s、默认限值下：RG1 45/76，RG2 44/44，RG3 14/16，RG1+RG3 4/12。IN 规则（20 步）几乎全部失败。
- **失败诊断。** 大量 RG1 失败标为 `endpoint_horizon_conflict`：要合规，终端必须比原轨迹落后 3–17 m。

### 1.3 读代码确认的、对"接回"关键的语义事实

1. **Monitor 与求值坐标。**
   - Monitor 是 RTAMT pastified：未来区间被转成延迟 $f$。IN3/4/5 的 $f$ 为 1 s；G1/G2/G3/IN1 的 $f$ 为 0。
   - 规则体在每个输出步上求值；"G"由调用方实现，即取第一个负值。
   - 输出步 $k$ 对应源锚点 $k-f$。
   - 校验每次从轨迹起点整条重算，**轨迹起点之前没有历史**。
2. **IN1 的外层 once 无界。** IN1 外层的 `once(historically[0,3s](stop_line_in_front ∧ in_standstill))` 是无界的。
3. **谓词读取的是状态属性，而非差分。**
   - `brakes_abruptly` 读状态的 `acceleration` 属性（构造时写入前向差分）。
   - `in_intersection_conflict_area(other)` 只依赖他车自身的 lanelet。
   - 量词在每一步对车辆集合逐点取 min/max。
4. **SAT 赋值是全局的。** 对 $\sigma_i=\mathbf G\rho_i$，所有锚点取同一个值。
5. **F/O 的处理。** 除 IN1 的 once 见证枚举外，F/O 一律强化为 G/H。

---

## 2. 问题的本质

### 2.1 三种"接回"

| 接回类型 | 后缀 | 保持了原计划的什么 | 现状 |
|---|---|---|---|
| 同时刻接回 | $x_k=x^{\mathrm{nom}}_k$ | 一切，包括与他车的时序交互 | 已有 bridge 固定在 $T$ |
| 时移接回 | $x_k=x^{\mathrm{nom}}_{k-\delta}$ | 位置–速度剖面 $v(s)$，即弯道、停止线、限速等静态语义 | 本文 |
| 空间平移 | $s_k=s^{\mathrm{nom}}_k-\Delta,\ v_k=v^{\mathrm{nom}}_k$ | 速度–时间剖面 | **论文的减速修复事实上停在这里** |

论文的减速修复要求 $v\le v^{\mathrm{nom}}$，并且只让车尽量靠近原轨迹，所以位置亏欠会被永久保留。

后果有两个：
- **位置语义错位。** 原本为 $s^{\mathrm{nom}}_k$ 处设计的速度，被用在了 $s^{\mathrm{nom}}_k-\Delta$ 处。
- **连速度也没接回。** 在 demo 的 RG1 例子中，单向解在 $T$ 处落后 29 m，并且全程比原计划慢约 5 m/s（§3.4）。

### 2.2 时间亏欠

减速修复会产生位置亏欠 $\Delta s>0$，同时刻接回则要求之后某一段 $v>v^{\mathrm{nom}}$。这在两类规则下与规则本身冲突：
- **RG1（安全距离）**：车速越高，所需安全距离越大，而追赶又让车更靠近前车。两者正好冲突。
- **让行类与停止线（IN 规则）**：追赶意味着更早进入冲突区，或者在停车 3 s 之后还要追回约 $3\,\mathrm s\times v^{\mathrm{nom}}$ 的距离。

实验数据支持这一判断 [实验]：
- **追赶代价。** 舒适限值下 RG1 同时刻接回只有 28/76。默认限值下升到 47/76，但追赶时峰值加速度的中位是 10.9 m/s²，物理上不可接受。
- **亏欠大小。** 需要时移补救的用例，单向修复在 $T$ 时的位置亏欠中位约 14 m，约合高速下 1–2 个时间步。旧 bridge 诊断给出的 −3 至 −17 m 与此一致。

### 2.3 接回本身不会让"偏差"变小，价值在别处

设 $\mathcal S(c)$ 为在 $c$ 处同时刻接回的合规轨迹集合。由见证传递，$\mathcal S(c)\subseteq\mathcal S(c+1)\subseteq\cdots$。
- 因此在**同一个**不限方向的可行域上，$\min\sum|s-s^{\mathrm{nom}}|$ 关于 $c$ 单调不增，不接回永远不差。
- 接回的价值必须从别处论证：
  - **局部性与可预测性**：后缀保留了规划意图，他车和下游控制器看到的计划也不变；
  - **验证范围**：只需重验接合窗口；
  - **闭环交还控制**；
  - **避免保守约束导致的过度干预**（§3.4 的 13_214 例）。

另外 [实验]：只用 L1 目标、不显式约束接回，**不会**自动产生早接回。RG2 某例可以在 $c=38$ 接回，但只固定 $T$ 的 L1 解一直偏离到第 58 步。原因是：
- 最早接回是一个 L0 型目标，而 L1 不是；
- 已有原型的二次平滑 LP 允许主目标松弛 3 m 或 35%。

---

## 3. Demo：实现与结果

### 3.1 实现（`connectback_demo/`，子类化，零侵入）

**`rejoin_repairer.py`**：`RejoinVPTrajectoryRepairer`，参数为接回点 $c$ 与延迟 $\delta$，记 $m=c-\delta$。
- **桥管（bridge tube）。**
  - 在 $[0,c]$ 上，取从 $x_0$ 出发的前向盒，与到 $x^{\mathrm{nom}}_m$ 的后向盒求交。
  - 终端加速度落在**区间** $I(m)$ 内即可（引理 A1），不要求等于名义值。
  - 在 $(c,T]$ 上，取名义状态（经时移）的单点盒，因此后缀上的 PVE 是精确的。
- **后缀上的规则界。** 提取出的规则界只是充分条件，所以在后缀上全部放开，交给 monitor 精确校验。
- **LP。** 只优化前缀，另加 $c\to c+1$ 的加速度与 jerk 行。
- **重建。** $k\ge c$ 时直接复制录制状态 $x^{\mathrm{nom}}_{k-\delta}$，并改写时间戳。

**`run_rejoin_scan.py`**：每个用例在隔离子进程中依次运行以下五种模式，然后用原 monitor 严格校验完整拼接轨迹：
1. 单向修复
2. 原 bridge
3. 在 $T$ 处接回
4. 最早同时刻接回：$c$ 从规则下界往上扫，并先做无规则 LP 物理预检
5. 若 4 失败，按 $\delta$、再按 $c$ 递增扫描

**`analyze_rejoin_results.py`**、**`plot_rejoin_cases.py`**：结果表与案例图。

> 重要：代码默认限值 $a\in[-15,15]$、$j\in[-1000,1000]$ 允许 15 m/s² 的"追回"，因此主实验对**所有方法**统一采用舒适限值。

### 3.2 数据

| 规则组 | 用例数 | 来源 | 筛选条件 / 时域 |
|---|---:|---|---|
| RG | 148 | 沿用已有 screen：`output/bridge_candidates_rg_all_exact60_backfilled_with_partial.csv`；highD 由原始数据外推到 60 步 | 中段违规、两端合规、合规后缀不少于 3 步 |
| IN | 79（IN1 40、IN3 9、IN4 9、IN5 21） | 本地重新筛选：`connectback_demo/results/in_candidates.csv` | 多数 20 步（4 s） |

### 3.3 结果

**RG，舒适限值**（`results/rg_exact60_comfort_summary.csv`）：

| 规则 | 用例 | 单向 | $T$ 处接回 | 最早同时刻接回 | 时移补救 | 接回合计 | 同时刻 $c^\*/T$ 中位 | 时移 $c/T$ 中位 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RG1 | 76 | 73 | 24 | 28 | 45 | **73** | 0.94 | 0.68 |
| RG2 | 44 | 44 | 12 | **44** | 0 | **44** | 0.58 | – |
| RG3 | 16 | 16 | 2 | 14 | 2 | **16** | 0.77 | 0.79 |
| RG1+RG3 | 12 | 12 | 4 | 4 | 8 | **12** | 0.86 | 0.73 |
| 合计 | 148 | 145 | 42 | 90 | 55 | **145** | 0.74 | – |

**RG，代码默认限值**（`results/rg_exact60_default_summary.csv`）：

| 规则 | 单向 | $T$ 处接回 | 最早同时刻接回 | 时移补救 | 接回合计 | 同时刻接回峰值加速度中位 / 最大 |
|---|---:|---:|---:|---:|---:|---:|
| RG1 | 74 | 37 | 47 | 27 | 74 | **10.9 / 15.0 m/s²** |
| RG2 | 44 | 12 | 44 | 0 | 44 | 0.9 / 14.7 |
| RG3 | 16 | 2 | 14 | 2 | 16 | 0.5 / 5.0 |
| RG1+RG3 | 12 | 4 | 4 | 8 | 12 | 3.0 / 6.6 |
| 合计 | 146 | 55 | 109 | 37 | 146 | – |

其他统计（舒适限值）[实验]：

- **延迟分布。** RG1 中，$\delta=1/2/3/4/6$ 步的用例数分别为 21/14/6/3/1。整体中位为 0.2 s，最大为 1.2 s。
- **时移接回点更早，甚至早于最后违规。** 时移接回点往往**早于**名义轨迹的最后一次违规，中位早 1.4 s。原因是时移后缀本身就可能合规：晚 0.2–0.4 s 正好拉开了安全距离。所以时移接回并不局限于"名义后来恢复合规"的用例，见 §6 中的实验建议。
- **同时刻接回点的位置。** 接回点相对名义最后违规，中位晚 0.9 s，范围 0.2–7.6 s。相对 demo 用的规则下界，中位晚 12 步，说明下界仍然偏松。
- **偏差与损失进度。**
  - 同时刻接回解的累计偏差比单向解小的用例占 77/90，偏差比值中位为 0.54。
  - 时移解在 $T$ 处的位置损失中位为 10.3 m，单向解为 14.2 m，但逐例比较只有 27/52 例更小。所以时移在"损失进度"上与单向大致相当，**不能**宣称更优。
- **舒适性。** 接回解的峰值加速度不超过 3 m/s²，这是被限值约束住的。中位分别为 1.2 m/s²（同时刻）和 2.2 m/s²（时移）。
- **耗时。**
  - 单次尝试的核心耗时中位：同时刻 40 ms，时移 72 ms，单向 51 ms。
  - 每个用例的扫描尝试次数中位为 6–42 次，这是当前扫描方式的代价，见思路 B。

**IN，舒适限值**（`results/in_comfort_summary.csv`，79 例，多数为 20 步 / 4 s）：

| 规则 | 用例 | 单向 | $T$ 处接回 | 最早同时刻接回 | 时移补救 | 接回合计 | 排除"时域末端伪成功"后 | 所用 $\delta$（步） |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| IN1 | 40 | 33 | 0 | 0 | 3 | 3 | **0** | 8, 10, 12 |
| IN3 | 9 | 4 | 0 | 1 | 3 | 4 | 4 | 1, 2, 4 |
| IN4 | 9 | 8 | 0 | 0 | 7 | 7 | 6 | 1–4, 10, 12 |
| IN5 | 21 | 20 | 1 | 2 | 11 | 13 | 13 | 1–3 |
| 合计 | 79 | 65 | 1 | 3 | 24 | 27 | **23** | – |

**解读 [实验]：**
- 在 4 s 时域内，同时刻接回对 IN 规则几乎不可行：79 例中只有 3 例成功。
- 时移接回让 IN4 和 IN5 的大部分用例可以接回。IN5 只需 1–3 步，即 0.2–0.6 s 的让行延迟。
- **时域末端伪成功。** 以 IN1 的 3 例"成功"为例，逐一复查后发现：
  - 延迟把名义轨迹的越线时刻推到了时域之外（13+8、9+12、11+10，都等于 21，大于 19）；
  - 修复轨迹实际只停车约 1 s，然后开始起步。
  - 它们能"合规"，只是因为越线没有发生在被监测的窗口内。这正是理论审稿在 §3.5 第 2 点中预言的末端效应。
- 用保守判据"名义最后违规的输出步 $+\delta>T$"去标记这类可疑成功，结果是：IN 有 4/24 被标记（IN1 3/3，IN4 1/7），RG 有 3/55 被标记（全部在 RG1）。表中"排除后"一列已经去掉这些用例。
  - RG 在排除后为 **142/148**，其中 RG1 为 70/76。
- **对论文现有结果的提醒。** 论文现有的单向 IN1 修复在默认限值下，做法是"立即刹停、在时域内不越线"。在有限时域语义下这是合法的，但减速度可达约 −15 m/s²（例如 3.4 m/s → 0.4 m/s 只用了一步）。建议核查论文 IN1 实验所用的限值。

### 3.4 典型案例（`connectback_demo/results/figures/`）

- **`rg2_DEU_LocationALower-37_213_T-1_12.png`**
  - 同时刻接回在 3.2 s 精确回到原轨迹，偏差峰值 0.8 m，之后与原计划逐点重合。
  - 单向（加速）修复在之后的整个时域里保持 0.8–1.8 m 的偏差。
- **`rg1_DEU_LocationALower-13_239_T-1_18.png`**
  - 时移接回（$\delta=2$，即 0.4 s）在 4 s 处接回，之后重放原速度剖面，落后约 13 m，约等于 0.4 s × 33 m/s。
  - 单向修复在 $T$ 处落后 29 m，并且全程比原计划慢约 5 m/s。
  - 但这里的桥段较激进：先 −5.6 m/s²，再 +3 m/s²。原因是 demo 按"先最小 $\delta$、再最早 $c$"的字典序选解。**选取准则本身是研究问题**（思路 C）。
- **`rg1_DEU_LocationALower-13_214_T-1_21.png`**
  - 同时刻接回只在 4.4–6.2 s 内做了不到 0.3 m 的微调，之后完全是原计划，整条轨迹经 monitor 校验合规。
  - 单向修复却在 8 s 处急刹到 −7 m/s²，并在 $T$ 处落后 25 m。
  - **保守的约束提取会造成不必要的大幅干预**，而接回加上精确的后缀求值避免了这一点。
- **`rg1_DEU_LocationALower-13_162_T-1_21.png`**：另一个时移接回例子，该例单向修复失败。

### 3.5 Demo 的局限（写论文前要处理）

1. **方法不完备，扫描结果不单调。**
   - 方法本身用了充分分解，并把 F/O 强化为 G/H，所以扫描结果是"本方法找到的最早接回点"。
   - 成功与否关于 $c$ 也不单调（"$T$ 处 12/44 vs 任意 $c$ 44/44"就是例证）。
   - 补救办法有两个：用见证传递把结果单调化；在小规模用例上与精确的窗口 MILP 对比，量化差距。
2. **时移接回的时域末端效应**（理论审稿指出，demo 已证实）。
   - 时移后，名义轨迹最后 $\delta$ 个状态被挤出时域。
   - 对 $f>0$ 的规则，名义锚点 $(n-\delta-f,n-f]$ 会映射到不被监测的输出步上。
   - 因此，时移接回可能**把违规"移出"监测窗口**。
   - IN1 的 3 例"成功"全部属于这种情况：越线被推到了时域之外，实际只停车约 1 s。保守判据共标记了 7 例（RG 3 例，IN 4 例），表中已另列排除后的数字。
   - 严格的做法是：把他车预测延长 $\delta$ 步，在 $[0,n+\delta]$ 上校验。highD 有原始数据，可以做到；inD 需要重新转换。**这一点必须进入正式方法。**
3. **后车安全无人检查。** 时移会缩小与后车的间距，而 RG1 只约束前车。需要补充针对所有预测车辆（包括后车）的碰撞检查，并统计"规则合规但与后车冲突"的比例。
   - 注意：单向修复同样会落后，而且常常落后得更多（中位 14.2 m 对 10.3 m）。
4. **名义轨迹与离散模型不一致。**
   - highD 名义轨迹不严格满足梯形积分关系，也可能超出舒适限值。这会破坏接合点引理与见证传递的前提。
   - 建议先用最小偏差 QP 把名义轨迹投影到离散模型上，并报告超限的比例。
5. **延迟只取整数步。** 分数延迟应改用"相平面目标"（思路 A 的扩展），而不是对状态插值。
6. **§7 的代码问题尚未修复。**

---

## 4. 文献调研与定位

### 4.1 按方向归纳（均经检索核实，除标注外）

| 方向 | 代表工作 | 做了什么 | 与本设定的差距 |
|---|---|---|---|
| AV 规则合规修复（TUM） | Lin+ ITSC'21 / IV'22 / ITSC'24 / **T-RO'25**；**Lin 博士论文'25** | SAT/SMT + 可达集 + 凸优化；保留前缀到 time-to-comply，然后重新生成到时域末端 | 只有左边界。T-RO 的 Eq.(3d) 从 $k_{cut}+1$ 约束到 $h$。**博士论文把"接回原计划剩余段"列为未来工作** |
| 其他 AV 修复与编辑 | Tong+ OJ-ITS'25（anytime 修复，二分修复时刻）；REDriver ICSE'24 | 保留有效段；STL 引导的逐点编辑 | 不接回后缀；REDriver 无动力学连续性 |
| 回到名义路径的重规划 | Subosits & Gerdes T-IV；Bertolazzi+ ECC'18；Werling+ ICRA'10 的 merging 模式（对终止时间采样）(未核实) | 时域末端回到名义路径或移动目标点 | 无交通规则与时序逻辑；不处理时间亏欠 |
| 时序逻辑局部修订 | **Guo, Johansson, Dimarogonas ICRA'13**；Ulusoy & Belta IJRR'14 | 在 LTL 乘积自动机中从断点桥接到原接受路径后缀 | 离散、无度量时间与连续动力学 |
| Shield / 运行时保障 | Bloem+ TACAS'15（k-stabilizing）；Humphrey+ HVC'16；Bloem+ 2020（timed）；Abate+ CDC'19；gatekeeper T-RO'24；Black-box Simplex NFM'22 | 偏离有限步后交回控制；在（plant, monitor）乘积状态上定义恢复 | 离散博弈或不变集；不回到给定的时间索引轨迹 |
| 运行时强制 | Pinisetty+ FMSD'14（time retardants）；Su+ 2025 | 延迟或局部修改事件 / 信号 | 无动力学；他车不随之延迟 |
| 时间鲁棒 / 时移 | Donzé & Maler FORMATS'10（time robustness，未核实全文）；**Rodionova, Lindemann, Morari, Pappas**（synchronous/asynchronous temporal robustness）；**Time Shift Governor**（Kim, Kolmanovsky, Girard） | 逐谓词时移的鲁棒度；跟踪时移参考并二分最小时移 | 非修复；不处理"只有自车时移"对规则的影响 |
| 路径参数化 / 可达–可控集 | TOPP-RA T-RO'18；AVP IJRR'17；Dio+ IROS'24；Ruckig RSS'21 | 前向 ∩ 后向可控；jerk 受限的状态转移 | 路径索引，无法表达他车引起的时变界 |
| 局部形变 / 参考调速器 | Losey & O'Malley T-RO'18；Garone+ Automatica'17；MPC for tracking | 固定窗口形变后接回；参考临时修改后收敛回原参考 | 无规则、无组合选择 |
| SAT + 凸优化（SMC）与 STL 诊断 | Shoukry+ HSCC'17（SMC）、CDC'16（未核实）；Ghosh+ HSCC'16（STL 诊断与修复）；Raman+ CDC'14（已知前缀作常量）；Sewlia+ MAPS² | IIS / 证书形成冲突子句；STL 子式与时刻的诊断；见证时刻选择 | 无接回对象；与思路 B 的部分机制重合 |
| 稀疏与最小干预 | Nagahara+ TAC'16；Pakazad+ CDC'13；Li & Li TR-B'19 | L0/L1 稀疏控制；边界状态固定的稀疏纵向轨迹 | 无规则、无时移 |
| 延迟吸收 | Dalmau & Prats TR-C'17（CTA 窗口）；Wang & Goverde TR-B'17；Nishi+ TR-B'13 | 到达时间窗；列车延误恢复；jam-absorption | 无 STL 规则验证 |
| 行为树 trace 修复 | **Schirmer+ TACAS'26** | STL 风格规范下的分段、增量、最小修改 trace 修复 | 需细读全文；无交通规则、PVE、时移、jerk 连续 |
| 计划稳定性 | Fox+ ICAPS'06 | 修复与重规划对比，以计划稳定性为指标 | AI 规划，作动机引用 |

### 4.2 新颖性威胁与应对

1. **同组抢先。** Lin 已点名这个方向，应尽快占位。卖点放在对方尚未写出的部分：
   - 自动选取右边界与延迟；
   - 拼接与时移语义；
   - 时间亏欠分析；
   - 后缀验证分解；
   - 证明"在 $T$ 处失败"源自保守性。
2. **"局部修复后桥接回原计划"在离散层面不新**（Guo'13、shields）。应强调：
   - 连续、时间索引；
   - jerk 连续的接合点；
   - STL 过去算子跨接合点的处理；
   - 与 SAT/PVE 的耦合。
3. **时移本身不新**（TSG、time retardants、asynchronous temporal robustness）。应把"自车时移等变性"定位为 asynchronous temporal robustness 在"自车 vs 非反应环境"下的具体实例。贡献在于：
   - 由此得到的可靠验证分解；
   - 与修复管线的集成；
   - 时间亏欠这一现象的实证证据。
4. **拼接继承是标准的局部性结论**（有界公式的 horizon，Maler & Nickovic 等）。论文里应作为引理使用，而不是作为主要贡献。主要贡献应放在：
   - (i) 时间弹性接回的完整方法；
   - (ii) "在 $T$ 处失败源自管线保守性"的理论与实证；
   - (iii) 时移下的验证分解；
   - (iv) 接回选择的结构（思路 B、C）。
5. **gatekeeper 与接回扫描是对偶结构**：gatekeeper 最大化名义段长度，而接回最小化修复段长度。应引用并点明。

### 4.3 建议的创新表述

> We propose the first rule-compliant velocity repair whose repair window has an automatically selected right boundary. The repaired profile rejoins the nominal plan either exactly or after a bounded delay. We characterize when exact rejoin is obstructed (time deficit), why fixed-horizon-end bridging fails (conservatism of extracted bounds rather than infeasibility), and which parts of a shifted nominal suffix inherit rule satisfaction and which must be re-verified.

---

## 5. 科研思路

### 思路 A（主线）：时间弹性接回修复（Time-Elastic Connect-back Repair）

**动机。**
- 论文引言中修复的定义是"只修改造成违规的那一段"，但现方法从 $k=1$ 一直改到 $T$。
- TUM 线只有左边界（time-to-comply）。
- 已有原型把右边界固定在 $T$，并且要求同时刻接回，因此碰上了时间亏欠。

**问题定义。** 接回族为 $\sigma_{c,\delta}$：
$$\chi_k=\chi^{\mathrm{nom}}_{k-\delta}\qquad(k\ge c),\qquad \delta\in\{0,1,\dots\}.$$
- 前缀 $[1,c]$ 是决策变量。
- 待选择的是 $(c,\delta)$。目标是多目标的：窗口长度 $c$、时间欠账 $\delta\Delta t$（或损失进度 $\delta\,v$）、峰值 $|a|,|j|$、窗口内偏差。
- 取字典序或 Pareto 前沿，见思路 C。
- $\delta=0$ 时，右边界 $\mathrm{TR}:=\min\{c\}$ 是 time-to-comply 的对偶，可称为 **time-to-rejoin**。

**理论（按审稿意见校正）。**

*A1 接合点引理 [已证，需假设]。*
- 设定：在差分模型中记 $a_k=(v_k-v_{k-1})/\Delta t$。前缀在 $[1,c]$ 上可行，包括首步相对 $a_0$ 的 jerk 约束；终点为 $(s_c,v_c)=(s^{\mathrm{nom}}_m,v^{\mathrm{nom}}_m)$；名义后缀自身满足模型的界。
- 结论：拼接轨迹满足全部加速度与 jerk 约束，当且仅当
$$a_c\in I(m)=[a^{\mathrm{nom}}_{m+1}-j_{\max}\Delta t,\ a^{\mathrm{nom}}_{m+1}-j_{\min}\Delta t]\cap[a_{\min},a_{\max}],\qquad a^{\mathrm{nom}}_{m+1}\in[a_{\min},a_{\max}].$$
- 后一个条件必须单独写出：可能出现 $I$ 非空、但 $a^{\mathrm{nom}}_{m+1}$ 本身超限的情形。
- 推论：
  - 后向目标是一条线段；
  - 加速度精确匹配只是充分条件；
  - 只匹配 $(s,v)$ 不够。
- 这回答了讨论纪要 §4.2。
- 由于 $a_c$ 是 $v_{c-1}$ 的线性函数，该条件在 LP 中是精确的。

*A2 见证传递与管线非单调 [已证]。*
- 对固定的 $\delta$：$\mathcal S_\delta(c)\subseteq\mathcal S_\delta(c+1)$。理由是同一条轨迹在 $c+1$ 也满足接合条件，此时 $a_{c+1}=a^{\mathrm{nom}}_{c+1-\delta}$；这需要名义后缀动力学可行。
- 因此精确意义下，可行的 $c$ 构成区间 $[c^\*,T]$。精确（仅含动力学）桥管关于 $c$ 嵌套，但区间盒近似不保证嵌套。
- 本方法则**不单调**，有四个来源：
  1. $c$ 增大时，$[c,c')$ 段重新受到保守界与安全距离线性化行的约束；
  2. 新接合点会被保守界拒绝；
  3. 桥管变大，⊣ 增多，$\mathcal K_i$ 改变；
  4. SAT 搜索顺序与阻塞预算变化。
- 实证：RG2 在任意 $c$ 处 44/44，在 $T$ 处只有 12/44。所以不能做二分，只能自下而上扫描；并且应当用见证传递把结果单调化。
- 跨不同的 $\delta$ 不存在任何单调性。

*A3 拼接窗口（同时刻）[标准局部性结论，给出精确坐标]。*
- 假设：他车预测固定（非反应）；地图不随时间变化；子式过去深度 $H_p$ 有限，包含 `prev` 以及谓词内部的记忆。
- 在 pastified 输出坐标 $y(k)=$ 锚点 $k-f$ 下，三类输出为：
  - 继承输出：$k\ge c+f+H_p$；
  - 跨接合点输出：$k\in[c,\,c+f+H_p-1]$；
  - 纯前缀输出：$k\le c-1$。
- 对读取加速度或 jerk 属性的谓词，若采用后向差分约定，阈值还要再加 1 或 2 步。当前构造写入的是前向差分属性，所以在接合点处恰好一致。
- 推论：下界 $c\ge k^{\mathrm{last}}_{\mathrm{out}}-f-H_p+1$。只减 $H_p$ 会过强，从而误剪掉合法的 $c$。

*A3′ 无界过去算子 [已证要点]。*
- 对 NNF 中**正极性**出现的无界 $\mathbf O\chi$（例如 IN1 的后件）：若修复前缀含见证，则所有之后的锚点都满足后件，规则直接成立。
- 否则需要"名义前缀中也没有见证"，即乘积状态（plant, monitor）的支配关系。
- **负极性**出现时（例如在前件中），继承可能任意远地失效。此时应直接用完整监测，它的成本很低。

*A4 IN1 的定量不可能性条件 [已证要点，替代先前错误的"永不可能"]。*
- 设名义越线速度约为 $V$。停车 3 s 后的时间滞后为
$$\Delta=3+\tfrac{V}{2|a_{\min}|}+\tfrac{V}{2a_{\max}}\ \text{s},$$
  对应位置亏欠 $D=V\Delta$。
- 同时刻接回所需的最短总时间约为
$$\tfrac{V}{|a_{\min}|}+3+\tfrac{V}{a_{\max}}+2\sqrt{D/a_{\max}}.$$
  - $V=3$ m/s 时约 8.2 s，$V=6$ 时约 11.7 s，$V=7$ 时约 12.8 s。
  - 若越线之后名义车速已达限速 $\bar v$，则任何时域长度下都不可能。
- 时移接回需要 $\delta\ge\lceil\Delta/\Delta t\rceil$，例如 $V=8$ 时为 25 步。
- 因此 4 s 时域的 IN1 用例结构上无解。要研究 IN1 的接回，必须使用更长时域的 inD 场景。

*A5 自车时移下的谓词分类 [已证要点；定位为 asynchronous temporal robustness 的实例]。*

| 类别 | 本仓库中的例子 | 自车时移 $\delta$ 下（他车、地图不移） |
|---|---|---|
| 自车 × 静态地图 | `in_standstill`、`stop_line_in_front`、`at_traffic_sign_stop`、`on_lanelet_with_type_intersection`、车道限速、`brakes_abruptly`（自车 acceleration 属性）、自车在冲突区 | **等变**：$p'(k)=p(k-\delta)$ |
| 纯环境 | `in_intersection_conflict_area(other)` | **不变**：$p'(k)=p(k)$ |
| 关系谓词与随时间变化的基础设施 | `in_front_of`、`in_same_lane`、`keeps_safe_distance_prec`、`precedes`、`rel_brakes_abruptly`、`cut_in`、`causes_braking_intersection`、`on_incoming_left_of`、**红绿灯相位**、可变限速 | 需在 $(x^{\mathrm{nom}}_{k-\delta},e_k)$ 上精确重算 |

- 继承的条件是：只含同一类原子的**极大子式**，并且其窗口完全落在时移后缀内，即锚点 $t-H_p\ge c$ 且 $t+H_f\le n$。
- 规则整体通常是混合的。例如 RG2 = 自车减速 ∧ 无前车理由。因此分类的主要用途是 PVE 与抽象层的常量化，规则本身的判决仍需重算。所幸后缀是单点，重算只需一次 monitor 求值。
- 边界效应：起点无历史；终点处有 $\delta$ 个状态被丢弃，并且存在不被监测的输出（§3.5 第 2 点）。

*A6 关于 $\delta$ 的非单调性 [反例]。*
- 时移不总能改善安全距离：若名义轨迹在 $[k-\delta,k]$ 内减速，则 $v^{\mathrm{nom}}(k-\delta)>v^{\mathrm{nom}}(k)$，所需间距反而变大。
- cut-in 例外条件可能被时移打开或关闭。
- 交叉车流可能因时移而产生新的冲突。
- 因此可行的 $\delta$ 集合一般不是区间。
- 只有单冲突车让行的情形可证：可接受的 $\delta$ 是若干占用区间的补集，即"间隙"，可以在 $O(\#\text{车})$ 内预先算出。

**算法（time-elastic rejoin）。**
1. **名义投影。** 用最小偏差 QP 把名义轨迹投影到离散模型上（梯形积分关系与舒适限值），并报告超限比例。
2. **候选 $\delta$。** 来源有三：
   - 间隙预处理（IN 类规则）；
   - 软接回 LP 给出的亏欠估计 $\hat\delta=\lceil\Delta s^\*/(v\Delta t)\rceil$（思路 C）；
   - 小网格。
3. **逐 $\delta$ 的后缀预检。** 用 monitor 对时移后缀求一次值，得到 $c_{lb}(\delta)$；后缀整体违规的 $\delta$ 直接跳过。
4. **逐 $c$ 尝试。** 对 $c\ge c_{lb}(\delta)$：构造到 $x^{\mathrm{nom}}_{c-\delta}$ 的桥管（终端加速度取区间 $I$），运行 SAT+PVE+LP，再用 monitor 校验。成功后按见证传递标记所有 $c'>c$ 为已解决。
5. **选取。** 在可行的 $(c,\delta)$ 集合上按 Pareto 准则或加权代价选取（思路 C）。
6. **扩展：相平面目标与分数延迟。** 把接回目标改为名义曲线 $v^{\mathrm{nom}}(s)$，到达时间不固定。在第 $j$ 段上，$(s_c,v_c)$ 满足线性约束
$$v_c=v_j+\frac{v_{j+1}-v_j}{s_{j+1}-s_j}(s_c-s_j),\qquad s_c\in[s_j,s_{j+1}].$$
   这样分数 $\delta$ 就很自然，代价是逐段枚举 LP。不建议对状态插值，插值后不满足离散动力学与阈值语义。
7. **安全补充。** 加入对所有预测车辆（含后车）的碰撞检查；在 $[0,n+\delta]$ 上校验。

**实验设计。**
- 数据：
  - 全部 713 个基准用例，不只是 screen 出的候选。时移后缀可能本身合规，因此也适用于名义轨迹到末端仍违规的用例。
  - 更长时域的 inD 场景（IN1/3/5）。
- 基线：
  - 论文单向修复；
  - 固定端点 bridge；
  - Lin T-RO'25；
  - TSG 风格的衰减延迟；
  - 精确窗口 MILP（小规模，用于量化不完备性）。
- 指标：
  - 成功率；
  - $c^\*/T$ 与后缀保留比例；
  - $\delta$ 与损失进度；
  - 峰值 $|a|,|j|$；
  - 窗口内偏差；
  - 后车最小间距；
  - 尝试次数与耗时。
- 消融：
  - 精确后缀求值 vs 保守界（"$T$ 处 12/44 → 任意 $c$ 44/44"）；
  - 有无相平面目标；
  - 有无后缀预检。

**创新点。**
1. 时间弹性的接回修复框架：右边界与延迟自动选取；
2. 时间亏欠的刻画，包括 IN1 的定量不可能性条件；
3. 证明并实证"在 $T$ 处失败源于保守性"，进而用精确后缀求值取代保守约束；
4. 自车时移下的验证分解。

**风险。**
- 审稿人可能认为单个引理"标准"，需要靠系统性与实证取胜。
- 为什么闭环中要接回？需要 D 的实验支撑。
- IN 规则依赖更长时域的数据。

---

### 思路 B：接回感知的惰性 SMT（把接合点当作理论对象）

**动机。**
- Demo 每个用例要扫描 6–42 次完整的 SAT+PVE+LP+monitor。
- 失败多来自 LP 层"追赶与规则行"的冲突，而不是抽象层。
- 因此应让 SAT 层直接推理接回选择。

**方法。**
1. **接回选择变量。** 用顺序编码表示 $c$ 与 $\delta$ 的选择：$[c\le i]$、$[\delta\le j]$。理论求解器是"窗口 LP + 接合行"。
2. **证书学习。**
   - LP 不可行时，取 Farkas 射线或 IIS（`highspy`），注意列界的处理。
   - 若证书只涉及**接合行与 $[1,i]$ 内的规则行**，可学到子句 $\neg([c\le i]\wedge[\delta\le j])$。由 A2，对固定的 $\delta$，比 $i$ 更早的接回点也不可行。这是一个可靠的单调推广，但需证明。
   - 若证书涉及全局命题，就做混合粒度细化：把 $\sigma_i=\mathbf G\rho_i$ 拆成按锚点区间的副本，每个副本复制整个布尔骨架。
   - 需要证明混合粒度的可靠性，以及相对于"全时间索引抽象"的相对完备性。
3. **已知后缀中的见证消解。**
   - 对每个 $\delta$，在时移后缀上用 RTAMT 精确求一次值，把结果作为常量。
   - 锚点 $k$ 的 $\mathbf O_I/\mathbf F_I$ 义务，若在已知后缀部分已有见证就消去；否则把见证限定在窗口内，并枚举位置。这推广了现有 IN1 的 once 选择器。

**基线与消融。**
- 精确窗口 MILP（Raman 式 big-M，后缀作常量）是强基线。窗口通常只有 10–30 步，可能毫秒级可解。
- 若 B 不比它快，就只能作为"与现有管线兼容"的工程贡献。

**新颖性（审稿后的诚实评估）。**
- 单个机制都有先例：
  - SMC（Shoukry'17）的 IIS 冲突子句；
  - Ghosh'16 的 STL 诊断；
  - Raman'14 的已知前缀作常量；
  - MAPS² 的见证时刻选择；
  - Lin T-RO 的时间索引命题。
- 新在两点：
  - 把**接回选择**作为 SAT 变量，并给出单调推广子句；
  - 自适应粒度的抽象。

**风险。**
- 对 IN1（无界 once）、IN3/4/5（过去算子），后缀常量化的收益很小。
- Farkas 射线可能不唯一或退化，需要做有效性检查。

---

### 思路 C：多目标接回选择与可解释的接回诊断

**动机。**
- Demo 的字典序（先最小 $\delta$、再最早 $c$）会产生激进的桥段（13_239 例）。
- 审稿意见指出，真正相互冲突的目标是**窗口长度、时间欠账、舒适性**三者。偏差与窗口长度往往同向：77/90 例中，更短的窗口偏差也更小。

**方法。**
1. **平移不变的修复足迹。** 窗口为 $[t_s,c]$，偏差定义为 $e_k=x_k-x^{\mathrm{nom}}_{k-\delta}$，单独报告时间欠账 $\delta$。
2. **二维单调结构 [已证要点]。**
   - 对固定的 $\delta$，若窗口 $[t_s,c]$ 可行，则任意 $t_s'\le t_s$、$c'\ge c$ 的窗口也可行（同一条轨迹）。
   - 可行窗口因此构成阶梯形区域，Pareto 前沿可以用 $O(T)$ 次查询沿阶梯走出来。
   - 这把 time-to-comply（左端最晚）与 TR（右端最早）统一了起来，也能表达闭环中的 commit horizon，即 $t_s\ge t_{\mathrm{commit}}$。
3. **可解释诊断。**
   - 用弹性规划（elastic programming）或 IIS 求出"按时接回"的最小不可行子系统，再经激活域映射回规则子句与锚点。
   - 输出形如："因为 $k=37$ 处对前车 17 的安全距离界，追回需要 $>3$ m/s²，最小延迟为 2 步"。
   - 同时给出亏欠估计 $\hat\delta$，供思路 A 第 2 步使用。
   - 注：精确罚软约束的对偶变量只反映局部灵敏度，不可作为不可行证书（审稿意见）。
4. 只有在多违规段、多规则、需要多个窗口时，才使用组稀疏与重加权 L1 作启发式。单段时直接枚举，因为精确且便宜。

**新颖性。** 单独成文偏小（L1 稀疏、IIS 诊断都有先例）。建议作为 A 的选择与诊断模块，或写成 IV/ITSC 短文：《可解释的接回诊断》。

---

### 思路 D：闭环视角，把接回当作安全层的"交还控制"

**动机。**
- 审稿人一定会问：规划器每 0.1–0.5 s 就重规划一次，保留后缀有什么用？
- 回答：VP 修复是包在黑箱规划器外的安全层（Simplex/shield 的思路）。接回意味着在 $c$ 处把控制交还给规划器，并申报时间欠账 $\delta$。这需要闭环层面的保证与度量。

**研究问题。**
1. **递推可行性。**
   - 第 $n$ 周期的修复计划合规并接回（或时移接回）之后，在第 $n+1$ 周期给定新名义时，是否仍存在合规修复？
   - 需要终端条件，例如时移后自车在 $T$ 处位于安全距离不变集内，或者与 Pek & Althoff 的 fail-safe 分支结合。
2. **欠账吸收。** 规划器如何在后续周期吸收 $\delta$，以及累计欠账是否有界。TSG 式的衰减延迟本质上又是追赶，会重新遇到时间亏欠，需要分析。
3. **计划一致性度量。** 包括相邻周期的计划差异、干预频率与时长、交还控制时的 jerk。
4. **后车安全。** 包括与后车的最小间距、TTC，以及规则合规但不安全的比例。

**实验。**
- CommonRoad 闭环：他车用回放（非反应）与 IDM（反应）两种设定。
- 对比四种方案：修到时域末端（论文 / Lin T-RO）、同时刻接回、时移接回、TSG 风格。
- 实车（EDGAR）：复现论文中的停止线实验，看停车 3 s 后时移重放原计划的效果。

**新颖性。** 中：把 runtime assurance 的交还控制，与带 STL 交通规则的修复结合。偏控制理论，可以作为第三篇。

---

## 6. 推荐路线

**主论文（A，并入 C 的选择与诊断、D 的闭环实验）**，工作标题：*Repair and Rejoin: Time-Elastic Rule-Compliant Velocity Repair*。

1. **理论（2–3 周）。**
   - 写严格的 A1–A6，重点写清 RTAMT 坐标、起点与终点边界、非反应假设。
   - A3 作为引理使用；主结果放在 A2（保守性证明）、A4、A5 以及整体方法。
2. **实现（2–3 周）。**
   - 把 demo 整理成正式模式。
   - 修复 §7 的问题。
   - 名义投影 QP、逐 $\delta$ 后缀预检、相平面目标、见证传递单调化、后车碰撞检查。
   - 在 $[0,n+\delta]$ 上校验（highD 可延长预测）。
3. **实验（3–4 周）。**
   - 全部 713 个用例，并按"名义后缀是否合规"分层报告。
   - 更长时域的 inD 场景。
   - 精确窗口 MILP（小规模）。
   - 闭环仿真；若有条件，做实车。
4. **投稿。** RA-L/ICRA；或者理论与实验都更完整的 T-ITS/T-IV 版本。

**第二篇：B**（逻辑层），或 **D**（闭环保证）。

**需要你尽早决定的问题：**
1. **是否接受 $\delta>0$？** 即修复向规划器"申报时间欠账"。我的建议是接受，并强调"重放原计划的 $v(s)$ 剖面"与"在 $[0,n+\delta]$ 上校验"。
2. **主实验用哪组限值？** 需要与论文其余部分一致。若论文实验用的是默认宽限值，需要重新审视。
3. **选取准则：** 最早、最平顺，还是 Pareto？

---

## 7. 读代码发现、建议核查的问题

1. **VP LP 漏了一行 jerk 约束。**
   - 文件：`crrepairer/repairer/vp/optimization.py`。现有约束有两组：
     - 首步：$v_0$ 相对 `initial_a` 的 jerk（约第 704–717 行）；
     - jerk 循环：`for t in range(T-2)`，即 $v_t-2v_{t+1}+v_{t+2}$（约第 755–768 行）。
   - 缺失的是 $a_0=(v_0-v_{\mathrm{init}})/\Delta t$ 与 $a_1=(v_1-v_0)/\Delta t$ 之间的那一行，即 $v_{\mathrm{init}}-2v_0+v_1$。缓存模板 `_build_acceleration_lp_template` 中同样缺失。
   - 影响所有模式。
2. **默认纵向限值非常宽**：$a\in[-15,15]$，$j\in[-1000,1000]$。若论文实验也用这组值，会有三个问题：
   - jerk 受限 rollout 的叙述与实际数值不一致；
   - 修复解可能不舒适。默认限值下 RG1 接回的峰值加速度中位达 10.9 m/s²；IN1 单向修复一步内就从 3.4 m/s 减到 0.4 m/s，约 −15 m/s²。
   - 需要核查论文实验实际使用的限值。
3. **bridge 模式的终端处理有两点问题。**
   - 用原始投影的 $\hat s$（与梯形积分不一致）作终端目标。
   - 在终端套用规则提取的**充分**界，导致错误拒绝合规终端（RG3：2/16 → 14/16）。
4. **二次平滑 LP 的容差**（绝对 3 m，或相对 35%）使最终解不是 L1 最优。
5. **monitor 包装层的两个疑点**（未验证）：
   - `_cal_tv_def` 中各命题各自跳过前导 −inf，可能导致序列错位；
   - `compute_tv_list` 对嵌套的 and/or 用字典序比较 Python 列表。
6. **PVE 与 monitor 的口径不一致。** PVE 对 `brakes_abruptly` 用后向差分，而 monitor 读取录制的 `acceleration` 属性。

---

## 8. 参考文献（经检索核实；节选，按相关度排序）

- Y. Lin, Z. Xing, X. Han, M. Althoff, "Traffic-Rule-Compliant Trajectory Repair via Satisfiability Modulo Theories and Reachability Analysis," IEEE T-RO, 2025. arXiv:2412.15837.
- Y. Lin, *Trajectory and Planner Repair for Automated Vehicles to Comply With Traffic Rules*, Dr.-Ing. dissertation, TUM, 2025 (Sec. 4.1 future work: reconnecting to the initial plan). mediatum.ub.tum.de/doc/1771312
- Y. Lin, M. Althoff, "Rule-Compliant Trajectory Repairing using Satisfiability Modulo Theories," IEEE IV, 2022.
- Y. Lin, S. Maierhofer, M. Althoff, "Sampling-based Trajectory Repairing for Autonomous Vehicles," IEEE ITSC, 2021.
- Y. Wang, Y. Lin, M. Althoff, "Interaction-Aware Trajectory Repair in Compliance with Formalized Traffic Rules," IEEE ITSC, 2024.
- K. Tong et al., "Anytime Optimal Trajectory Repairing for Autonomous Vehicles," IEEE OJ-ITS, 2025; "Safety Metric Aware Trajectory Repairing for Automated Driving," arXiv:2408.10622.
- Y. Sun, C. M. Poskitt, X. Zhang, J. Sun, "REDriver: Runtime Enforcement for Autonomous Vehicles," ICSE, 2024.
- J. K. Subosits, J. C. Gerdes, "From the Racetrack to the Road: Real-time Trajectory Replanning for Autonomous Driving," IEEE T-IV.
- E. Bertolazzi et al., "Efficient Re-planning for Robotic Cars," ECC, 2018.
- M. Werling, J. Ziegler, S. Kammel, S. Thrun, "Optimal Trajectory Generation for Dynamic Street Scenarios in a Frenet Frame," ICRA, 2010.
- M. Guo, K. H. Johansson, D. V. Dimarogonas, "Revising Motion Planning under Linear Temporal Logic Specifications in Partially Known Workspaces," ICRA, 2013.
- A. Ulusoy, C. Belta, "Receding Horizon Temporal Logic Control in Dynamic Environments," IJRR, 2014.
- R. Bloem, B. Könighofer, R. Könighofer, C. Wang, "Shield Synthesis: Runtime Enforcement for Reactive Systems," TACAS, 2015; B. Könighofer et al., "Shield Synthesis," FMSD, 2017.
- L. Humphrey, B. Könighofer, R. Könighofer, U. Topcu, "Synthesis of Admissible Shields," HVC, 2016.
- R. Bloem et al., "It's Time to Play Safe: Shield Synthesis for Timed Systems," arXiv:2006.16688, 2020.
- M. Abate, E. Feron, S. Coogan, "Monitor-Based Runtime Assurance for Temporal Logic Specifications," CDC, 2019.
- D. R. Agrawal, R. Chen, D. Panagou, "gatekeeper: Online Safety Verification and Control for Nonlinear Systems in Dynamic Environments," IEEE T-RO, 2024.
- U. Mehmood et al., "The Black-Box Simplex Architecture for Runtime Assurance of Autonomous CPS," NFM, 2022.
- S. Pinisetty et al., "Runtime Enforcement of Timed Properties Revisited," FMSD, 2014.
- H. Su et al., "Runtime Enforcement of CPS against Signal Temporal Logic," arXiv:2502.11584, 2025.
- H. Chen, S. Lin, S. A. Smolka, N. Paoletti, "An STL-based Formulation of Resilience in Cyber-Physical Systems," FORMATS, 2022.
- A. Rodionova, L. Lindemann, M. Morari, G. J. Pappas, "Temporal Robustness of Temporal Logic Specifications: Analysis and Control Design," ACM TECS, 2022; "Time-Robust Control for STL Specifications," CDC, 2021.
- A. Donzé, O. Maler, "Robust Satisfaction of Temporal Logic over Real-Valued Signals," FORMATS, 2010.
- T. Kim, I. Kolmanovsky, A. Girard, "Time Shift Governor ...," arXiv:2407.11170 (and related 2023–25 works).
- E. Garone, S. Di Cairano, I. Kolmanovsky, "Reference and Command Governors for Systems with Constraints: A Survey," Automatica, 2017.
- D. P. Losey, M. K. O'Malley, "Trajectory Deformations from Physical Human-Robot Interaction," IEEE T-RO, 2018.
- S. Schirmer, P. Schitz, J. C. Dauer, B. Finkbeiner, S. Sankaranarayanan, "Trace Repair for Temporal Behavior Trees," TACAS, 2026 (arXiv:2509.08610).
- V. Raman et al., "Model Predictive Control with Signal Temporal Logic Specifications," CDC, 2014.
- S. Ghosh et al., "Diagnosis and Repair for Synthesis from Signal Temporal Logic Specifications," HSCC, 2016.
- Y. Shoukry et al., "SMC: Satisfiability Modulo Convex Optimization," HSCC, 2017.
- J. V. Deshmukh et al., "Robust Online Monitoring of Signal Temporal Logic," FMSD, 2017.
- F. Bacchus, F. Kabanza, "Using Temporal Logics to Express Search Control Knowledge for Planning," AIJ, 2000.
- M. Fox, A. Gerevini, D. Long, I. Serina, "Plan Stability: Replanning versus Plan Repair," ICAPS, 2006.
- H. Pham, Q.-C. Pham, "A New Approach to Time-Optimal Path Parameterization Based on Reachability Analysis," IEEE T-RO, 2018.
- Q.-C. Pham, S. Caron, P. Lertkultanon, Y. Nakamura, "Admissible Velocity Propagation," IJRR, 2017.
- M. Dio, K. Graichen, A. Völz, "Time-Optimal Path Parameterization ... with Third-Order Constraints," IROS, 2024.
- L. Berscheid, T. Kröger, "Jerk-limited Real-time Trajectory Generation with Arbitrary Target States," RSS, 2021.
- A. P. Aguiar, J. P. Hespanha, P. V. Kokotović, "Path-Following for Nonminimum Phase Systems Removes Performance Limitations," IEEE TAC, 2005.
- M. Nagahara, D. E. Quevedo, D. Nešić, "Maximum Hands-Off Control," IEEE TAC, 2016.
- S. K. Pakazad, H. Ohlsson, L. Ljung, "Sparse Control Using Sum-of-Norms Regularized MPC," CDC, 2013.
- E. C. Kerrigan, J. M. Maciejowski, "Soft Constraints and Exact Penalty Functions in Model Predictive Control," UKACC Control, 2000.
- L. Li, X. Li, "Parsimonious Trajectory Design of Connected Automated Traffic," TR-B, 2019.
- R. Dalmau, X. Prats, "Controlled Time of Arrival Windows for Already Initiated Energy-Neutral Continuous Descent Operations," TR-C, 2017.
- P. Wang, R. M. P. Goverde, "Multi-Train Trajectory Optimization for Energy Efficiency and Delay Recovery on Single-Track Railway Lines," TR-B, 2017.
- S. Manzinger, C. Pek, M. Althoff, "Using Reachable Sets for Trajectory Planning of Automated Vehicles," IEEE T-IV, 2021.
- F. Lercher, M. Althoff, "Specification-Compliant Reachability Analysis for Autonomous Vehicles Using On-the-Fly Model Checking," IEEE IV, 2024.
- P. Halder, M. Althoff, "Minimum-Violation Velocity Planning with Temporal Logic Constraints," ITSC, 2022.
- C. Pek, M. Althoff, "Fail-Safe Motion Planning for Online Verification of Autonomous Vehicles Using Convex Optimization," IEEE T-RO, 2021.
