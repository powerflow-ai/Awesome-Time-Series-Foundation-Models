# Model details

## Chronos
**文献**： Chronos: Learning the Language of Time Series
**时间**： 2024.03.12
**解决什么问题**： 对数值进行缩放和量化，借助语言模型框架解决而非专门设计框架

**核心方法与贡献**： 先以历史绝对值均值缩放，保持零值语义；将缩放值均匀**量化到[-15,15]上的4,094个数值bin**，加PAD/EOS构成4,096词表。T5框架，以分类交叉熵预测未来token；推理自回归抽样、反量化和逆缩放形成未来轨迹。TSMixup随机组合至多3条经缩放的增强序列，KernelSynth随机加/乘组合核函数后从高斯过程采样

**预训练数据**： 收集55个数据集：13个仅训练、15个训练兼域内评测、27个仅零样本评测。训练使用其中28个、约890K单变量序列/84B观测token；能源源含Electricity、太阳能和风场等。实际训练池为10M TSMixup增强（真实数据占1/3）与1M KernelSynth合成序列，按9:1抽样

**训练方式**：从随机初始化训练，而非主要依赖语言预训练权重。4096词表交叉熵，context512、训练预测64、有效batch256，200k步AdamW、weight_decay0.01、初始lr1e-3线性降至0，8×A100 40GB、TF32

**模型规格**：论文T5规格20M/46M/200M/710M 

**预测能力**：单变量；自回归预测



## Chronos-2
**文献**： Chronos-2: From Univariate to Universal Forecasting
**时间**： 2025.10.17
**解决什么问题**： 解决Chronos只能处理单变量

**核心方法与贡献**： Chronos-2是**残差MLP把输入patch变为token，而非采用词表分桶**；T5编码器框架，非因果双向时间注意力，遮住未来目标变量，交替执行时间轴attention与组内跨序列group attention；同一group可放多个目标、历史协变量和已知未来协变量。输入经历史统计量标准化和arcsinh变换，再加入相对时间索引、观测mask并切成连续patch；残差MLP输出多个未来patch的21个分位数。

**预训练数据**： Chronos/GIFT-Eval来源的实值单变量数据，例如Electricity、Solar、Wind Farms、London Smart Meters、Buildings-900K，以及气象、交通、网页和云运维数据。多变量/协变量任务全部由合成构造提供

**训练方式**：多分位数pinball loss训练；协变量提供条件而不作为预测监督；先训练context2048，再后训练扩大至8192

**模型规格**：120M；根据官方代码config: 12层隐藏层，768隐藏维度，12个注意力头

**预测能力**：支持多变量，输出21个分位数；直接多步预测



## TimesFM-3
**文献**： A zero-shot foundation model for multivariate forecasting
**时间**： 2026.08.31
**解决什么问题**： 解决timesfm单变量和自回归预测问题

**核心方法与贡献**： **残差MLP把输入patch变为token，而非采用词表分桶**；transformer解码器，因果时间注意力；也有变量间注意力，RevIN归一化，**未来已知协变量**也采用因果注意力，**通过lookahead拼接后续已知的未来已知协变量**，输出9个分位数

**预训练数据**： 超过1万亿真实及合成时间点；来源包括GIFT-Eval Pretrain、Wikipedia、Google Trends（根据官方模型卡介绍）

**训练方式**：采用CPM训练

**模型规格**：330M；根据官方模型卡：20层，隐藏维度1280，16个注意力头

**预测能力**：支持多变量，输出9个分位数；直接多步预测



## Lag-Llama
**文献**： Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecastin
**时间**： 2023.10.12
**解决什么问题**： 研究一个能够直接预测未见数据、并利用有限历史进行适配的通用概率预测模型。

**核心方法与贡献**： 目标变量拼接**时滞信息**，线性变换为token，transformer解码器，因果注意力，输出概率分布预测，S-t分布的位置、尺度、自由度参数，跨数据集泛化效果好

**预训练数据**： 27个数据集，涵盖能源、交通、经济、自然、空气质量、云服务。其中20个预训练，7个留作未见数据集用于评测；预训练部分7965条序列，共352Mtoken

**训练方式**：从随机初始化训练，batch=256、lr=10⁻⁴、验证集早停 patience=50 epochs；随机搜索100组超参数。单张 Tesla P100、12GB显存

**模型规格**：2.45M,8层，9个注意力头，隐藏层维度144

**预测能力**：单变量，输出S-t概率分布；自回归预测



## Moirai
**文献**： Moirai：Unified Training of Universal Time Series Forecasting Transformers
**时间**： 2024.02.04
**解决什么问题**： 传统模型难以处理不同采样频率、不同数量变量、不同分布数据的问题

**核心方法与贡献**： 使用8、16、32、64、128 五种patch长度，依据频率选择，让一个patch的时间跨度尽可能稳定；对于多变量处理，将各变量的patch转换的token平展拼接为一个token序列，使用RoPE表示时间位置，**使用注意力偏置（“是否同变量类型”注意力偏置）区分变量类型，组合输出四种分布的组合（ Student-t、负二项的连续扩展、对数正态和低方差正态分布**），使用**masked encoder Transformer**架构，预测位置用同一个可学习mask向量替代，输出分布参数

**预训练数据**： 使用 LOTSA数据集；27.65B观测值，9个领域，包括能源、交通、气候、云运维、网页、销售、自然、经济金融、医疗。能源领域包含 **30 个数据集，占观测量约 59.17%**。

**训练方式**：混合分布 NLL 为训练目标；预测部分占窗口的 15%–50%。训练最大总序列长度为 512 个 token；随机抽取变量子集，也会组合同一子数据集中的单变量序列；训练变量数最多采样到 128；Small 训练 100k 步，Base/Large 训练 1M 步；batch size 256，使用序列打包AdamW：lr=1e−3、weight decay=0.1、β₁=0.9、β₂=0.98；前 10k 步线性 warmup，之后余弦退火；使用 A100 40GB、TF32

**模型规格**：Small：14M，6层，隐藏维384，6头；Base：91M，12层，隐藏维768，12头；Large：311M，24层，隐藏维1024，16头。

**预测能力**：多变量，输出组合分布参数，直接多步预测



## Moirai-MoE
**文献**： Moirai-MoE: Empowering Time Series Foundation Models with Sparse Mixture of Experts
**时间**： 2024.10.14
**解决什么问题**： 人工选择一个固定的patch大小来适应频率过于粗糙，同一频率存在不同模式、不同频率间可能存在相同模式

**核心方法与贡献**： 固定16个时间点为一个patch，使用MOE,共32各专家，每个token激活2个，利用预训练Moirai的中间表示进行Kmeans聚类（对应专家数，32类），用聚类中心确定新token选择的专家和权重；transformer解码器架构，因果注意力，自回归生成

**预训练数据**： 使用 LOTSA数据集

**训练方式**：混合分布 NLL 为训练目标；Small / Base 分别训练 50,000 / 250,000 步；batch size 1,024；16×A100 40GB；bfloat16。AdamW：学习率 1e-3、weight decay 0.1、β₁=0.9、β₂=0.98；前 10,000 步线性 warmup，之后余弦退火

**模型规格**：Small 总参数量为 117M，每 token 激活约 11M 参数，包含 6层，隐藏维度为 384，每个专家的 FFN 维度为 512；Base 总参数量为 935M，每 token 激活约 86M 参数，包含 12层，隐藏维度为 768，每个专家的 FFN 维度为 1024；两者均在每层设置 32个专家，每个 token 激活其中2个

**预测能力**：多变量，输出组合分布参数，自回归预测



## Moirai2
**文献**： Moirai 2.0: When Less Is More for Time Series Forecasting
**时间**： 2025.11.12
**解决什么问题**： 减小模型尺寸，改为分位数预测，和单变量预测

**核心方法与贡献**： 没有不同频率单独设计，固定patch16，解码器transformer架构，因果注意力，直接多步生成

**预训练数据**： 3600 万条序列、2950 亿个观测值。包括：① GIFT-Eval Pretrain：约 325 万条、2300 亿观测；② GIFT-Eval TrainTest 的训练划分：约 14.4 万条；③ Chronos-Mixup：3000 万条、630 亿观测；④ KernelSynth：100 万条、约 10.2 亿观测；⑤ Salesforce 内部 CloudOps：约 215 万条、14.8 亿观测。观测数采用逐变量计数口径。

**训练方式**：quantile loss，100k steps，batch=256，AdamW，lr=1e−3，weight decay=0.1，β=(0.9,0.98)；前 10k 步线性 warmup，之后余弦退火，使用 bf16

**模型规格**：论文比较Moirai2： Small **11.4M**、Base 87.1M、Large 305M。公开 Small 配置为 6 层、hidden size=384、FFN=1024、patch=16、每次预测 4 个 patch； **论文报告Small 模型表现最好**

**预测能力**：单变量，输出9个分位数，直接多步预测






# Paper Lists

## Surveys and Position Papers

### Energy-Focused 

- [2026/11] **Time-series foundation models for energy infrastructure: Evidence and requirements for digital-twin-grade integration**. [[paper](https://doi.org/10.1016/j.egyai.2026.100959)]

- [2026/01] **Foundation models for clean energy forecasting: A comprehensive review**. [[paper](https://doi.org/10.1016/j.rser.2025.116452)]

### General

- [2025/10]**Rethinking Evaluation in the Era of Time Series Foundation Models: (Un)known Information Leakage Challenges**[[paper](https://arxiv.org/abs/2510.13654)]

- [2025/09] **A Survey of Reasoning and Agentic Systems in Time Series with Large Language Models**. [[paper](https://arxiv.org/abs/2509.11575)] [[code](https://github.com/blacksnail789521/Time-Series-Reasoning-Survey)]

- [2025/03] **Out-of-Distribution Generalization in Time Series: A Survey**. [[paper](https://arxiv.org/abs/2503.13868)]

- [2024/05] **Empowering Time Series Analysis with Foundation Models: A Comprehensive Survey**. [[paper](https://arxiv.org/abs/2405.02358)]

- [2024/02] **Position: What Can Large Language Models Tell Us about Time Series Analysis**. [[paper](https://proceedings.mlr.press/v235/jin24i.html)]



## Measurements

### Energy 

- [2026/11]**How Seasonal Reference Choice Changes the Apparent Gains of Chronos Models in Electricity Load Forecasting**[[paper](https://arxiv.org/abs/2611.29653)]

- [2026/08] **Foundation models for electricity price forecasting and battery arbitrage: Can they replace market-specific forecasting models?**. [[paper](https://arxiv.org/abs/2609.00089)]

- [2026/07] **Evaluating Time Series Foundation Models for Electricity Price Forecasting: Contamination Risk, Distributional Shifts, and Covariate Dependence**. [[paper](https://arxiv.org/abs/2607.02623)]

- [2026/04] **Empirical Assessment of Time-Series Foundation Models For Power System Forecasting Applications**. [[paper](https://arxiv.org/abs/2604.22077)]
  
- [2026/04] **Assessing the Performance-Efficiency Trade-off of Foundation Models in Probabilistic Electricity Price Forecasting**. [[paper](https://arxiv.org/abs/2604.14739)]

- [2026/03] **Probabilistic Forecasting for Building Energy Systems using Time-Series Foundation Models**. [[paper](https://arxiv.org/abs/2506.00630)]

- [2026/02] **Assessing Electricity Demand Forecasting with Exogenous Data in Time Series Foundation Models**. [[paper](https://arxiv.org/abs/2602.05390)]

- [2025/11] **Assessing Time Series Foundation Models for Probabilistic Electricity Price Forecasting: Toward a Unified Benchmark**. [[paper](https://www.mdpi.com/1996-1073/18/23/6269)] [[code](https://github.com/MarchesiGabriele/PEPF_bench)]

- [2025/06] **Can Time-Series Foundation Models Perform Building Energy Management Tasks?**. [[paper](https://www.cambridge.org/core/journals/data-centric-engineering/article/can-timeseries-foundation-models-perform-building-energy-management-tasks/096002E7274837503C57EA28FA563D61)] [[code](https://github.com/nesl/TSFM_Building)]

- [2025/06] **Benchmarking Pre-Trained Time Series Models for Electricity Price Forecasting**. [[paper](https://arxiv.org/html/2506.08113v1)]

- [2024/10] **Benchmarking Time Series Foundation Models for Short-Term Household Electricity Load Forecasting**. [[paper](https://arxiv.org/html/2410.09487v3)] [[code](https://github.com/mmcux/benchmarking_tsfm_household_load_forecasting)]

### General 

- [2026/11]**CovNovBench: A Benchmark for Evaluating Time Series Foundation Models under Covariate Novelty**[[paper](https://arxiv.org/abs/2611.33732)] [[report](https://www.amazon.science/publications/covnovbench-a-benchmark-for-evaluating-time-series-foundation-models-under-covariate-novelty)]

- [2026/11]**What a Forecasting Leaderboard Can Establish: Resolution Reporting for Zero-Shot Time-Series Models**[[paper](https://arxiv.org/abs/2611.31619)] [[code](https://github.com/therealram18/vernier)]

- [2026/05]**Does Synthetic Data Help? Empirical Evidence from Deep Learning Time Series Forecasters**[[paper](https://arxiv.org/abs/2605.06032)] [[code](https://github.com/hugoiscracked/synthetic-ts/tree/main)]




## Benchmarks & Datasets

### Energy Forecasting Benchmarks

- [2026/11] **EnergyBench: a live, gate-aligned benchmark of day-ahead forecasts for European power markets**. [[paper](https://arxiv.org/abs/2611.07784)] [[code](https://github.com/ujohn33/foretec-energy-bench)] [[resource](https://huggingface.co/datasets/ujohn33/foretec-energy-bench)]

- [2026/08] **A survey and benchmark for household electricity forecasting: From statistical to foundation models**. [[paper](https://research.tue.nl/p/en/research-outputs/a-survey-and-benchmark-for-household-electricity-forecasting-from)] [[code](https://github.com/dcdube/Forecast-Models-Evaluation)] [[resource](https://github.com/dcdube/Forecast-Models-Evaluation#datasets)]

- [2026/06] **Energy Scenario Evaluation Dataset and Benchmark (Energy-EVA)**. [[code](https://github.com/antgroup/Energy-EVA)] [[resource](https://github.com/antgroup/Energy-EVA#dataset-description)] 

- [2026/04] **FETS Benchmark: Foundation Models Enable Scalable and Generalizable Energy Time Series Forecasting**. [[paper](https://doi.org/10.1016/j.egyai.2026.100867)] [[code](https://github.com/OberMarco/Energy_Benchmark_TSFM_pub)] [[resource](https://zenodo.org/records/21295408)]

- [2025/10] **Liander 2024**. [[resource](https://huggingface.co/datasets/OpenSTEF/liander2024-energy-forecasting-benchmark)]

### General Forecasting Benchmarks

- [2026/08]**LiveHouse-TS: An Open‑world Living Benchmark for Time Series Foundation Models**[[paper](https://arxiv.org/abs/2608.17299)] [[resource(论文提供，但暂不可用)](https://huggingface.co/spaces/CityMindDev/LiveHouse‑TS)]

- [2026/03] **QuitoBench: A High-Quality Open Time Series Forecasting Benchmark**. [[paper](https://arxiv.org/abs/2603.26017)] [[code](https://github.com/alipay/quito)] [[resource](https://huggingface.co/datasets/hq-bench/quitobench)] 

- [2026/03] **Impermanent: A Live Benchmark for Temporal Generalization in Time Series Forecasting**. [[paper](https://arxiv.org/abs/2603.08707)] [[code](https://github.com/TimeCopilot/impermanent)] [[resource](https://impermanent.timecopilot.dev/)]

- [2025/12] **TS-Arena -- A Live Forecast Pre-Registration Platform**. [[paper](https://arxiv.org/abs/2512.20761)] [[code](https://github.com/DAG-UPB/ts-arena)] [[resource](https://huggingface.co/ts-arena)] 

- [2025/09] **fev-bench: A Realistic Benchmark for Time Series Forecasting**. [[paper](https://arxiv.org/html/2509.26468v5)] [[code](https://github.com/autogluon/fev)] [[resource](https://huggingface.co/datasets/autogluon/fev_datasets)] 

- [2024/10] **TSFM-Bench: A Comprehensive and Unified Benchmark of Foundation Models for Time Series Forecasting**[[paper](https://arxiv.org/abs/2410.11802)] [[code](https://github.com/decisionintelligence/TSFM-Bench)] [[resource](https://drive.google.com/file/d/1ZrDotV98JWCSfMaQ94XXd6vh0g27GIrB/view)]

- [2024/10] **GIFT-Eval: A Benchmark for General Time Series Forecasting Model Evaluation**.  [[paper](https://arxiv.org/html/2410.10393v2)] [[code](https://github.com/SalesforceAIResearch/gift-eval)] [[resource](https://huggingface.co/datasets/Salesforce/GiftEval)] 



### Energy Agent Benchmarks

- [2026/07] **SolarChain-Eval: A Physics-Constrained Benchmark for Trustworthy Economic Agents in Decentralized Energy Markets**. [[paper](https://arxiv.org/abs/2607.08681)] [[code](https://github.com/yxu-dev/SolarChain-Eval)] [[resource](https://huggingface.co/datasets/ThomasXu/solarchain-eval)] 

- [2026/06] **PowerAgentBench-SS: A Benchmark for Agentic AI in Power System Steady-State Studies**. [[paper](https://arxiv.org/abs/2606.18789)] [[code](https://github.com/Power-Agent/PowerAgentBench)]

- [2026/06] **Power Systems Agent Benchmark: Executable Evaluation of AI Agents in Electric Power Engineering**. [[paper](https://arxiv.org/abs/2606.20950)] [[code](https://github.com/trashchenkov/power-systems-agent-benchmark)]



### Energy Datasets

- [2026/10] **ENTSO-E Observatory**. [[resource](https://huggingface.co/datasets/hsilvosa/entsoe-observatory)]

- [2026/08] **OMIE Electricity**. [[resource](https://huggingface.co/datasets/hsilvosa/omie-electricity)]

- [2026/06] **India Solar Benchmark**. [[resource](https://huggingface.co/datasets/Narendersingh007/india-solar-benchmark-dataset)]

- [2020/10]**open-power-system-data** [[resource](https://data.open-power-system-data.org/time_series/)]



### General Datasets

- [2026/11]**Simons-Pretrain**[[resource](https://huggingface.co/datasets/abel-lab/Simons-Pretrain)]

- [2025/12] **CauKer2M**. [[resource](https://huggingface.co/datasets/paris-noah/CauKer2M)] 

- [2025/07] **skew40**. [[resource](https://huggingface.co/datasets/GilpinLab/skew40)] 

- [2024/10] **GiftEvalPretrain** [[resource](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain)] 

- [2024/09] **Time-300B**. [[resource](https://huggingface.co/datasets/Maple728/Time-300B)]

- [2024/07] **Chronos Datasets**. [[resource](https://huggingface.co/datasets/autogluon/chronos_datasets)]

- [2024/06] **UTSD**. [[resource](https://huggingface.co/datasets/thuml/UTSD)]  

- [2024/03] **LOTSA**. [[resource](https://huggingface.co/datasets/Salesforce/lotsa_data)]  

- [2024/03] **Time Series PILE / forecasting**. [[resource](https://huggingface.co/datasets/AutonLab/Timeseries-PILE/tree/main/forecasting)]


## Foundation Models and Methods for Time Series

### Forecasting Ensembles and Distillation Methods

- [2026/11] **Zitra 3.5 (Titan and Core)**. [[code](https://github.com/tomascupr/zitra-forecast)] [[Titan model](https://huggingface.co/tomcupr/Zitra-Titan-3.5)] [[Core model](https://huggingface.co/tomcupr/Zitra-Core-3.5)]

- [2026/11] **Zitra v3 (Titan and Core)**. [[code](https://github.com/tomascupr/zitra-forecast)] [[Titan model](https://huggingface.co/tomcupr/Zitra-Titan-v3)] [[Core model](https://huggingface.co/tomcupr/Zitra-Core-v3)]

- [2025/05] **Foundation models knowledge distillation for battery capacity degradation forecast**. [[paper](https://arxiv.org/abs/2505.08151)] [[code](https://github.com/sjtu-chan-joey/Battery-Timer)]

### General-Purpose Pretrained Time Series Models

- [2026/12] **Introducing Chronos-3: Steering forecasts with natural language** [[official](https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language)] [[code](https://github.com/amazon-science/chronos-forecasting)] [[chronos-3-tiny](https://huggingface.co/amazon/chronos-3-tiny)]  [[chronos-3-mini](https://huggingface.co/amazon/chronos-3-mini)] [[chronos-3-small](https://huggingface.co/amazon/chronos-3-small)] [[chronos-3-base](https://huggingface.co/amazon/chronos-3-base)] [[chronos-3-large](https://huggingface.co/amazon/chronos-3-large)]

- [2026/11] **Cisco Time Series Model 1.5 (CTSM 1.5)**. [[code](https://github.com/splunk/cisco-time-series-model)] [[model](https://huggingface.co/cisco-ai/cisco-time-series-model-1.5)]  [[original technical report (2025)](https://arxiv.org/abs/2511.19841)]
  
- [2026/11] **Tafsut: Temporal Abstractions for Forecasting through Syntheticity, Universality, and Transfer**. [[paper](https://arxiv.org/abs/2611.38847)] [[code](https://github.com/Tafsut-FM/tafsut)] [[model](https://huggingface.co/collections/Tafsut-FM/tafsut)]

- [2026/11] **Simons**. [[official](https://abel.ai/research/introducing-simons/)] [[code](https://github.com/Abel-ai-lab/Simons)]

- [2026/11] **ChakraTS**. [[official](https://yhatlabs.com/models/docs.html)] [[model](https://huggingface.co/yhatlabs/ChakraTS)]

- [2026/10] **TimeH2O-v1**. [[model](https://huggingface.co/h2oai/timeh2o-v1)]

- [2026/10] **Timestral**. [[paper](https://arxiv.org/abs/2610.37585)] [[code](https://github.com/mistralai/timestral)]

- [2026/10] **PathFM: Fast Generative Forecasting of Multivariate Trajectories**. [[paper](https://arxiv.org/abs/2610.22358)] [[code](https://github.com/autogluon/PathFM)]

- [2026/10] **Timer-M1: A Multivariate Time Series Foundation Model via Learning Primitives**. [[paper](https://arxiv.org/abs/2610.11734)]

- [2026/10] **t0-gamma**. [[official](https://www.theforecastingcompany.com/blog/t0-gamma/)] [[code](https://github.com/theforecastingcompany/tfc-t0)] [[model](https://huggingface.co/theforecastingcompany/t0-gamma)]

- [2026/09] **t_0: A Time-Series Foundation Model for Forecasting with Context**. [[paper](https://arxiv.org/abs/2609.24559)] [[code](https://github.com/theforecastingcompany/tfc-t0)] [[model](https://huggingface.co/theforecastingcompany/t0-beta)]

- [2026/09] **Tabby: An Open Pretraining Recipe for Time Series Foundation Models**. [[paper](https://arxiv.org/abs/2609.13956)] [[code](https://github.com/huawei-noah/trustworthyAI/tree/master/TabbyTSFM)] [[model](https://huggingface.co/paris-noah/Tabby)]

- [2026/08] **TimesFM 3.0**. [[official](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/)] [[code](https://github.com/google-research/timesfm)] [[model](https://huggingface.co/google/timesfm-3.0-pytorch)]

- [2026/08] **Into the ORBIT for Time Series: Training Regimes for Foundation Models**. [[paper](https://arxiv.org/abs/2608.13262)] [[code](https://github.com/ant-intl/Falcon-TST)]

- [2026/07] **TiRex-2: Generalizing TiRex to Multivariate Data and Streaming**. [[paper](https://arxiv.org/abs/2607.01204)] [[code](https://github.com/NX-AI/tirex-2)] 

- [2026/06] **TS-ICL: A Flexible Time-Indexed Foundation Model for Time Series via In-Context Learning**. [[paper](https://arxiv.org/abs/2606.05878)] [[code](https://github.com/EDF-Lab/ts-icl)] [[model](https://huggingface.co/taharnbl/TS-ICL)]

- [2026/05] **Falcon-X: A Time Series Foundation Model for Heterogeneous Multivariate Modeling**. [[paper](https://arxiv.org/abs/2605.27286)] [[code](https://github.com/ant-intl/Falcon-TST)]

- [2026/05] **Toto 2.0: Time Series Forecasting Enters the Scaling Era**. [[paper](https://arxiv.org/abs/2605.20119)] [[code](https://github.com/DataDog/toto)]

- [2026/03] **A Foundation Model for Instruction-Conditioned In-Context Time Series Tasks**. [[paper](https://arxiv.org/abs/2603.22586)] [[code](https://github.com/anishsaha12/iAmTime)] [[model](https://huggingface.co/anishsaha/iAmTime-base-forecast)]

- [2026/03] **Timer-S1: A Billion-Scale Time Series Foundation Model with Serial Scaling**. [[paper](https://arxiv.org/abs/2603.04791)] [[code](https://huggingface.co/bytedance-research/Timer-S1/tree/main)]

- [2025/11] **Moirai 2.0: When Less Is More for Time Series Forecasting**. [[paper](https://arxiv.org/abs/2511.11698)] [[code](https://github.com/SalesforceAIResearch/uni2ts)]

- [2025/10] **TempoPFN: Synthetic Pre-training of Linear RNNs for Zero-shot Time Series Forecasting**. [[paper](https://arxiv.org/abs/2510.25502)] [[code](https://github.com/automl/TempoPFN)] [[model](https://huggingface.co/AutoML-org/TempoPFN)]

- [2025/10] **Chronos-2: From Univariate to Universal Forecasting**. [[paper](https://arxiv.org/abs/2510.15821)] [[code](https://github.com/amazon-science/chronos-forecasting)]

- [2025/09] **TimesFM 2.5**.  [[code](https://github.com/google-research/timesfm)] [[model](https://huggingface.co/google/timesfm-2.5-200m-pytorch)]

- [2025/08] **FlowState: Sampling-Rate-Equivariant Time-Series Forecasting**. [[paper](https://arxiv.org/abs/2508.05287)] [[model](https://huggingface.co/ibm-research/flowstate)]

- [2025/05] **TiRex: Zero-Shot Forecasting Across Long and Short Horizons with Enhanced In-Context Learning**. [[paper](https://arxiv.org/abs/2505.23719)] [[code](https://github.com/NX-AI/tirex)]

- [2025/05] **Output Scaling: YingLong-Delayed Chain of Thought in a Large Pretrained Time Series Forecasting Model**. [[paper](https://arxiv.org/abs/2506.11029)] [[code](https://github.com/wxie9/YingLong)] [[model](https://huggingface.co/qcw2333/YingLong_300m)]

- [2025/05] **This Time is Different: An Observability Perspective on Time Series Foundation Models**. [[paper](https://arxiv.org/abs/2505.14766)] [[code](https://github.com/DataDog/toto)]

- [2025/05] **TSPulse: Tiny Pre-Trained Models with Disentangled Representations for Rapid Time-Series Analysis**. [[paper](https://arxiv.org/abs/2505.13033)] [[code](https://github.com/ibm-granite/granite-tsfm)] 

- [2025/02] **TimePFN: Effective Multivariate Time Series Forecasting with Synthetic Data**. [[paper](https://arxiv.org/abs/2502.16294)] [[code](https://github.com/egetaga/TimePFN)]

- [2025/02] **Sundial: A Family of Highly Capable Time Series Foundation Models**. [[paper](https://arxiv.org/abs/2502.00816)] [[code](https://github.com/thuml/Sundial)]

- [2024/10] **Moirai-MoE: Empowering Time Series Foundation Models with Sparse Mixture of Experts**. [[paper](https://arxiv.org/abs/2410.10469)] [[code](https://github.com/SalesforceAIResearch/uni2ts)]
  

- [2024/10] **Mamba4Cast: Efficient Zero-Shot Time Series Forecasting with State Space Models**. [[paper](https://arxiv.org/abs/2410.09385)] [[code](https://github.com/automl/Mamba4Cast)]

- [2024/10] **Timer-XL: Long-Context Transformers for Unified Time Series Forecasting**. [[paper](https://arxiv.org/abs/2410.04803)] [[code](https://github.com/thuml/Timer-XL)]

- [2024/09] **Time-MoE: Billion-Scale Time Series Foundation Models with Mixture of Experts**. [[paper](https://arxiv.org/abs/2409.16040)] [[code](https://github.com/Time-MoE/Time-MoE)]

- [2024/07] **Toto: Time Series Optimized Transformer for Observability**. [[paper](https://arxiv.org/abs/2407.07874)]

- [2024/05] **LaT-PFN: A Joint Embedding Predictive Architecture for In-context Time-series Forecasting**. [[paper](https://arxiv.org/abs/2405.10093)] [[code](https://github.com/StijnVerdenius/Lat-PFN)]

- [2024/03] **Chronos: Learning the Language of Time Series**. [[paper](https://arxiv.org/abs/2403.07815)] [[code](https://github.com/amazon-science/chronos-forecasting)]

- [2024/02] **UniTS: A Unified Multi-Task Time Series Model**. [[paper](https://arxiv.org/abs/2403.00131)] [[code](https://github.com/mims-harvard/UniTS)]

- [2024/02] **MOMENT: A Family of Open Time-series Foundation Models**. [[paper](https://arxiv.org/abs/2402.03885)] [[code](https://github.com/moment-timeseries-foundation-model/moment)]

- [2024/02] **Unified Training of Universal Time Series Forecasting Transformers**. [[paper](https://arxiv.org/abs/2402.02592)] [[code](https://github.com/SalesforceAIResearch/uni2ts)]

- [2024/02] **Timer: Generative Pre-trained Transformers Are Large Time Series Models**. [[paper](https://arxiv.org/abs/2402.02368)] [[code](https://github.com/thuml/Large-Time-Series-Model)]

- [2024/01] **Tiny Time Mixers (TTMs): Fast Pre-trained Models for Enhanced Zero/Few-Shot Forecasting of Multivariate Time Series**. [[paper](https://arxiv.org/abs/2401.03955)] [[code](https://github.com/ibm-granite/granite-tsfm)]

- [2023/11] **ForecastPFN: Synthetically-Trained Zero-Shot Forecasting**. [[paper](https://arxiv.org/abs/2311.01933)] [[code](https://github.com/abacusai/ForecastPFN)]

- [2023/10] **A decoder-only foundation model for time-series forecasting**. [[paper](https://arxiv.org/abs/2310.10688)] [[code](https://github.com/google-research/timesfm)]

- [2023/10] **Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting**. [[paper](https://arxiv.org/abs/2310.08278)] [[code](https://github.com/time-series-foundation-models/lag-llama)]

- [2023/10] **TimeGPT-1**. [[paper](https://arxiv.org/abs/2310.03589)] [[code](https://github.com/Nixtla/nixtla)]



### Energy-Specific Pretrained Time Series Models

- [2026/07] **DeepWind: A foundation model for zero-shot wind power forecasting**. [[paper](https://www.sciencedirect.com/science/article/pii/S0360544226019006)] [[code](https://github.com/Hexian-2001/DeepWind)]

- [2025/08] **PriceFM: Foundation Model for Probabilistic Electricity Price Forecasting**. [[paper](https://arxiv.org/abs/2508.04875)] [[code](https://github.com/runyao-yu/PriceFM)]

- [2025/05] **MixForecast: Mixer-Enhanced Foundation Model for Load Forecasting**.*（将N-BEATS 与 TSMixer 组合成新的架构）* [[paper](https://doi.org/10.1145/3722565.3727193)] [[code](https://github.com/anuj-cse/MixForecast)]

- [2024/08] **PowerPM: Foundation Model for Power Systems**. [[paper](https://arxiv.org/abs/2408.04057)]


### Applications and Adaptation Methods for Pretrained Models

- [2026/09] **EXAONE Demand 1.0: A Time Series Foundation Model for Demand Forecasting**. [[paper](https://arxiv.org/abs/2609.30880)] [[code](https://github.com/LGAI-Research/EXAONE-Forecast)] [[model](https://huggingface.co/LG-AI-Research/EXAONE-Forecast-for-Demand-1.0)]

- [2026/09] **SCE-Adapt: A time-series foundation model adaptation method for NWP wind speed bias correction under limited paired samples**. [[paper](https://www.sciencedirect.com/science/article/abs/pii/S2213138826005527)]

- [2026/06] **EnergyFM: Pretrained Models for Energy Meter Data Analytics**. [[paper](https://doi.org/10.1145/3744255.3798119)] [[code](https://github.com/energyfms/notebooks)]

- [2026/02] **Day-Ahead Electricity Price Forecasting for Volatile Markets Using Foundation Models with Regularization Strategy**. [[paper](https://arxiv.org/abs/2602.05430)]

- [2026/01] **GridFM: A Physics-Informed Foundation Model for Multi-Task Energy Forecasting Using Real-Time NYISO Data**. [[paper](https://www.mdpi.com/1996-1073/19/2/357)] [[code](https://github.com/asayghe1/GridFM)]

- [2025/11] **Wind Power Forecasting Based on Large Time Series Model**. [[paper](https://www.sciencedirect.com/science/article/pii/S2095809925007246)]

- [2025/03] **ChronosX: Adapting Pretrained Time Series Models with Exogenous Variables**. [[paper](https://arxiv.org/abs/2503.12107)]

- [2025/01] **Time Series Foundation Model for Improved Transformer Load Forecasting and Overload Detection**. [[paper](https://doi.org/10.3390/en18030660)]



### Tabular Foundation Models for Time Series

- [2026/05] **TabPFN-3: Technical Report**. [[paper](https://arxiv.org/abs/2605.13986)] [[code](https://github.com/PriorLabs/tabpfn-time-series)]

- [2025/01] **From Tables to Time: Extending TabPFN-v2 to Time Series Forecasting**. [[paper](https://arxiv.org/abs/2501.02945)] [[code](https://github.com/PriorLabs/tabpfn-time-series)]


 
