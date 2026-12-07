# 研究课题：多变量通用时序基础模型（Multivariate Time Series Foundation Models, TSFM）

进入 **多变量通用时序基础模型（Multivariate Time Series Foundation Models, TSFM）** 这个赛道，你的研究视角已经非常前沿了。

早期（2023–2024）的 TSFM 大多采用“通道独立（Channel-Independence）”假设，把多变量拆成一条条单变量分别预测；而 2025–2026 年的核心突破在于：**如何在一个统一的基础模型中，同时捕捉跨时间（Temporal）和跨变量（Cross-Variate）的动态依赖，并支持外生协变量（Covariates）注入**。

以下为你梳理这个细分方向**必读的核心论文**，以及审稿人最看重的**必跑数据集榜单**。

---

### 一、 必读核心论文清单（按演进脉络与技术流派划分）

建议按以下顺序阅读，能帮你迅速建立完整的领域知识图谱：

#### 1. 奠基与代际升级三巨头（工业界标杆，必读）

这三篇代表了通用基础模型从“单变量”迈向“多变量通用预测”的主流架构范式：

* **Moirai (ICML 2024) & Moirai 2.0 (Salesforce, 2025/2026)**
* **论文**：*Unified Training of Universal Time Series Forecasting Transformers* / *Moirai 2.0: When Less Is More for Time Series Forecasting*
* **核心看点**：Moirai 1.0 是首个真正意义上的“任意变量数（Any-variate）”基础模型，它通过**将多变量展平为单一长序列 + 任意变量注意力（Any-variate Attention）** 解决了不同数据集变量维度不固定的难题。而最新的 **Moirai 2.0** 抛弃了复杂的 Masked Encoder，转向更纯粹的 **Decoder-only** 架构，大幅提升了训练与推理效率。


* **Chronos-2 (Amazon, 2025/2026)**
* **论文**：*Chronos-2: From Univariate to Universal Forecasting*
* **核心看点**：初代 Chronos 只能做单变量预测。Chronos-2 正式升级为通用多变量基础模型，支持多变量联合预测、历史协变量（Past Covariates）以及已知未来协变量（Known Future Covariates），是目前开源生态最完善、最容易在 4090 上直接调用的强基线。


* **TimesFM-3 (Google Research, 2026)**
* **论文**：*TimesFM-3: Extending Foundation Models to Multivariate and Covariate Forecasting*
* **核心看点**：在 TimesFM 2.5 基础上，引入了**交替注意力机制（Alternating Attention，即时间维度与变量维度交替做 Attention）** 与并行预测头，实现了单次前向传播预测多条相关序列。

#### 2. 2026 最新架构创新与合成数据流派（学术界热点，找 Idea 必读）

如果你要在 4090 上做改进或发论文，以下几篇 2025–2026 的最新工作提供了非常好的切入点：

* **Toto / Toto 2.0 (Datadog, 2025/2026)**
* **论文**：*Toto: Time Series Optimized Transformer for Observability*
* **核心看点**：针对高维、强相关多变量（如云监控指标）设计的时序基础模型，采用**时空解耦注意力（Proportional Factorized Space-Time Attention）**，在多变量关联建模上表现极强。


* **Timer-M1 / Learning Primitives (2026)**
* **论文**：*A Multivariate Time Series Foundation Model via Learning Primitives* (arXiv:2610.11734)
* **核心看点**：针对多变量真实预训练数据稀缺、变量间关系复杂的问题，提出用紧凑的“数学原语（Primitives）”组合生成合成多变量数据，配合真实语料预训练，显著提升了跨变量泛化能力。


* **TimePFN (2025)**
* **论文**：*TimePFN: Effective Multivariate Time Series Forecasting with Synthetic Data*
* **核心看点**：借鉴表格数据领域的 TabPFN 思想（先验拟合网络），完全依靠合成的多变量结构化数据预训练基础模型，在零样本多变量预测上展现出惊人的样本效率（非常适合单卡 4090 复现）。


* **TTM (Tiny Time Mixers, NeurIPS 2024 / IBM Granite 2025)**
* **论文**：*Tiny Time Mixers (TTMs): Fast Pre-trained Models for Enhanced Zero/Few-Shot Forecasting of Multivariate Time Series*
* **核心看点**：**4090 用户的福音**。它证明了不需要几亿参数的 Transformer，仅用 1M–5M 参数的纯 MLP-Mixer 架构进行预训练，配合自适应通道混合（Adaptive Channel Mixing），就能在多变量零样本/微调榜单上打败大模型，训练和微调速度极快。

---

### 二、 哪些数据集“必须跑”？（审稿人标准）

做“多变量通用基础模型”，**绝对不能只跑传统的 ETT**（因为很多开源基础模型在预训练时已经见过 ETT，存在数据泄露争议）。目前顶会审稿人公认的评测组合是 **“两大新基准 + 经典高维补充”**：

#### 1. 绝对第一顺位：GIFT-Eval（必须跑，且必须提交/对标其榜单）

* **为什么必跑**：由 Salesforce 联合多所高校推出（ICLR 2025），已成为当前 TSFM 领域**唯一事实上的黄金标准**（TimesFM-3、Chronos-2、Moirai 2.0、Toto 2.0 全部在 GIFT-Eval 上公开对比）。
* **核心优势**：
1. **严格防泄露**：官方同步发布了配套的无泄露预训练数据集 `GiftEvalPretrain`，保证测试集与预训练语料零重叠。
2. **多变量全覆盖**：包含 7 大领域（能源、交通、经济、自然、医疗、云运维等）、23 个数据集、10 种采样频率，明确区分了**单变量与多变量**测试子集，以及短/中/长预测步长（97 个评估配置）。
* **4090 实操建议**：官方提供 `gift-eval` Python 库，一行命令加载评估管线。由于是零样本推理（Zero-shot Evaluation），在 4090 上跑完整个 GIFT-Eval 97 个配置的推理通常只需 **十几分钟到一小时**（取决于模型大小）。

#### 2. 工业协变量与多粒度补充：fev-bench 或 It's TIME（强烈建议二选一）

* **fev-bench (Amazon)**：如果你的模型重点强调“带外生变量/协变量的多变量预测”，必须跑 `fev-bench`。GIFT-Eval 中纯协变量任务较少，而 `fev-bench` 专门包含大量真实工业场景（如零售促销、价格变动、天气协变量）。
* **It's TIME (ICML 2026)**：如果你的论文重点强调“跨时间粒度”或“非平稳突变”，建议加上 `It's TIME` 基准中的多变量子集。

#### 3. 传统多变量长序列基准（仅作 Few-shot 微调对比用）

* **Traffic (862变量) & Electricity (321变量) & Weather (21变量)**
* **怎么用**：在 TSFM 论文中，这三个数据集通常不作为零样本主表，而是放在 **“全量微调（Full-shot）或小样本微调（Few-shot 5%/10%）对比表”** 中，用来证明你的基础模型在微调后能超越传统的监督学习专有模型（如 iTransformer、PatchTST）。

---

### 三、 总结：给你的 4090 科研落地路线图

1. **第一步（跑通基线）**：去 Hugging Face 拉取 `Chronos-2` 和 `TTM (Granite-TimeSeries)` 的开源权重，配置好 `SalesforceAIResearch/gift-eval` 仓库，在你的 4090 上跑出官方基准分数（验证环境与评估指标 `MASE` 和 `CRPS` 计算无误）。
2. **第二步（精读架构）**：重点精读 **Moirai（Any-variate 展平机制）**、**TimesFM-3（时空交替注意力）** 和 **TTM（轻量化通道混合）**。因为受限于单卡 4090 的算力，你很难从头预训练一个 200M+ 的超大模型，**“轻量化多变量基础模型（如 5M–50M 参数）+ 合成原语数据预训练 + 跨变量注意力改进”** 是最适合在单卡 4090 上做出高水平顶会工作的切入点！
