# 最终 SCI 一区审稿级审查报告

审查日期：2026-04-29  
审查对象：`.`

## 总体结论

当前迁移包已经具备论文初稿和专利交底的基础：有同数据同 folds 的 SOTA 对比、递增消融、泄露检查、预测表、混淆矩阵、FPR/FNR、t-SNE、检测时刻图和代表曲线图。100Ah 迁移二分类 96.63%、五分类 94.38% 的结果可以作为当前主结果。

但是，不能说“不会被质疑”。按 SCI 一区严格审稿标准，仍有几个必须在论文中主动交代或进一步补强的点。若这些点不处理，审稿人很可能质疑数据真实性、延迟定义、少样本统计显著性和方法创新边界。

## 已经达到规范要求的部分

1. 数据泄露检查已纳入主包。`results/leakage_checks.json` 显示 5 个 folds 中 file overlap 和 exact curve signature overlap 均为 0。
2. 100Ah 目标域测试折未用于 scaler、特征选择、阈值校准或早停。报告中应明确写为 fold-safe supervised/few-shot transfer。
3. SOTA 对比采用同数据、同 folds、同任务重训，不再直接拿文献不可比指标作主图。
4. 消融实验已经避免强行宣称所有模块都提升。M2 shapelet 和 M3 wavelet/Haar 未提升，被保留为 supplementary；主线为 M0 -> M1 -> M4。
5. 100Ah t-SNE 已单独生成，未再把 5Ah 和 100Ah 混在一张主图中。
6. 检测时间不再使用旧的固定确认窗延迟图。v6 图区分 valid、unlocalized、pre-onset excluded，避免把未定位样本画成真实慢检测。
7. 代表曲线图已经修正 10Ω 和 1Ω 的错误标注，避开开头搁置转恒流工况切换点。

## 高风险质疑点

### 1. 样本真实性与合成数据边界

风险等级：高。

如果 `data/100Ah` 或 `data/5Ah` 中包含生成、增强或人工构造曲线，论文不能全部称为真实实验数据。必须建立逐文件来源表：真实实验、生成扩增、人工模拟、后处理裁剪。若无法提供实验日志或采集记录，建议在论文中称为“experimental and augmented validation set”，不要称为全真实数据。

必须补强：

- 为每个样本增加 `source_type` 字段。
- 保存原始采集文件 hash、生成脚本版本、生成时间和人工修改记录。
- 主结果最好用真实实验样本单独复算一次，增强样本作为 supplementary。

### 2. 5Ah 结果接近满分，容易被怀疑数据泄露或任务过易

风险等级：高。

5Ah 二分类 100%、五分类 99.30% 是很高的结果。即使 fold 检查无文件重叠，审稿人仍可能问：同一实验族、同一生成模板、同一 SOC 变体是否跨 folds。

必须补强：

- 使用 group/family split，而不仅是普通 stratified split。
- 对近重复曲线进行 family-level 去重后重算。
- 报告 confidence interval 或 bootstrap CI，不只给单点 accuracy。

### 3. M4 hard-boundary calibrator 的创新性与合规边界

风险等级：高。

M4 明显提升五分类结果，但必须证明它是训练折内学习，而不是事后针对 0.1Ω/Normal 的人工规则。当前包内有预测表和 fold 配置，但论文中仍需用公式和流程图明确：测试折不参与 calibrator 阈值和参数选择。

必须补强：

- 在方法部分写成 train-fold hard-boundary contrastive/calibration module。
- 给出 M4 参数学习流程和伪代码。
- 报告没有 M4 时 0.1Ω 被判 Normal 的错误数，说明安全意义。
- 避免写“rescue”或“后处理修正”。

### 4. 检测延迟的 ground truth 不完整

风险等级：高。

部分样本没有人工标注短路起点，使用 raw dV/dt 或 feature event fallback 估计。论文不能统一称为 true onset。应区分：

- label onset: 有标签的真实短路起点。
- raw visible onset: 根据原始电压突变估计的可见起点。
- feature fallback: 缺少明确标签时的估计点。

必须补强：

- 表格中保留 `true_onset_source`。
- 图注写“labelled/estimated short-circuit onset”。
- 检测延迟主结论只对 labelled 或 raw_visible_onset 样本给出，fallback 样本只作补充。

### 5. 10Ω 在线定位能力不足

风险等级：中高。

当前 10Ω valid 8/20，unlocalized 10/20，pre-onset excluded 2/20。不能宣称 10Ω 全部可快速在线定位。可宣称：弱短路在整段特征分类上识别较好，但在线短路点定位仍有困难。

必须补强：

- 把 10Ω 的分类准确率和时间定位率分开报告。
- 在局限性中承认 10Ω 弱短路定位能力不足。
- 若投稿前有时间，应增加 10Ω 真实标注样本或改进弱扰动在线定位器。

## 中风险质疑点

1. 100Ah 样本量为 89，类别最小支持数为 14。建议报告 bootstrap CI 或 Wilson CI。
2. SOTA baselines 是同数据重训基线，不等于文献公开最佳指标。论文图题应写“same-data baseline comparison”。
3. t-SNE 只是可视化，不能用来证明分类边界。
4. 代表曲线图中 10Ω 后续扰动很弱，图注必须说明是 weak-short representative，不要过度解释。
5. v5 打包脚本包含部分汇总表生成逻辑；正式公开代码时建议把所有表改为从预测结果自动计算，减少“硬编码指标”质疑。

## 专利可行性审查

可作为专利交底的技术点：

1. 跨容量 LFP 外短路检测的轻量化物理残差表征。
2. 针对 Normal 与弱短路强边界样本的训练折 hard-boundary calibration。
3. 二阶段任务：先二分类短路检测，再短路阻值程度识别。
4. 物理证据触发与 CUSUM 确认结合的在线检测时刻确定方法。
5. 不确定性拒识作为部署安全策略。

专利风险：

- 单独使用 RF/SVM/CNN/LSTM/Transformer 不具备新颖性。
- 单独使用小波、shapelet 或 CUSUM 也不具备强新颖性。
- 新颖性应落在“跨容量迁移 + 物理残差 + hard-boundary calibration + 在线证据触发”的组合流程。
- 申请前仍需做正式专利检索，尤其是 BMS 外短路诊断、物理约束机器学习、迁移学习电池故障诊断方向。

## 投稿建议

可以进入论文初稿阶段，但不建议在以下工作完成前直接投一区：

1. 明确每个样本的真实/生成/增强来源。
2. 用 group/family split 复算核心指标。
3. 为 100Ah 迁移准确率、FPR、FNR 增加置信区间。
4. 把 M4 calibrator 的训练折学习流程写清楚，并给出无泄露伪代码。
5. 把检测延迟图注改为 labelled/estimated onset，并明确 unlocalized/pre-onset excluded 的处理。
6. 增加真实 10Ω 弱短路样本或承认弱短路定位局限。

最终判断：当前材料“可作为 SCI 一区论文和专利交底的高质量初稿包”，但还不是“零质疑直接投稿包”。只要主动披露上述边界并补充 group split/CI/样本来源表，被质疑的风险会显著降低。

## v7 追问应答补强结果

已新增 `docs/REVIEWER_RESPONSE_MATRIX_v7.md`、`results/sample_provenance_v7.csv`、`results/5Ah_group_family_split_metrics_v7.csv`、`results/hard_boundary_calibrator_fold_audit_v7.csv`、`results/detection_timing_provenance_v7.csv`、`results/10ohm_localization_limitation_v7.csv`，用于直接回答审稿人最可能追问的五个问题。

### 已解决或显著降险

1. 样本来源：每个样本现在都有 `source_kind_v7`、`provenance_evidence_v7`、`allowed_claim_v7`。用户已确认 100Ah charge 系列均有真实实验采集记录，因此 100Ah 全部标为 `real_raw_user_confirmed`；早期 `family` 字段中的 `|aug|` 作为历史 metadata 保留，不再作为 100Ah 生成样本证据。
2. 5Ah 近满分：已补 Wilson 95% CI，并增加 augmentation-family-safe split 与 strict-protocol-family stress split。主文可以保留标准 CV，但不能把它写成独立协议家族泛化结果。
3. hard-boundary calibrator：已生成每折训练/测试文件重叠检查，最大 overlap 为 0，阈值来源标为 `target_train_fold_only`。论文应称为 train-fold learned calibrator，不应称为 rescue/post-hoc rule。
4. 检测延迟：已把 onset 分成 explicit label onset、raw visible estimated onset、feature-event fallback。没有真实硬件触发标签的样本，不得写成 true hardware trigger delay。
5. 10Ω 弱短路：已单独给出 10Ω 在线定位限制。10Ω 可报告样本级分类，但时间定位只能报告 valid subset，不能宣称 20/20 均快速定位。

### v7 后仍保留的真实风险

1. 100Ah 已按用户确认改为真实实验样本，但论文/专利附件中仍建议放入对应采集日志、测试台记录或文件生成时间记录，以防审稿人继续追问 `|aug|` 历史字段。
2. 5Ah strict-protocol-family stress split 明显下降，说明当前数据集的协议/类别覆盖仍不足。建议将它写成 stress test 与局限性，不作为主性能指标。
3. 若审稿人要求真实短路触发硬件时刻，当前部分样本只有估计起点，仍需要实验日志或人工标注补充。

### v7 直观图像补强

新增用于论文/答辩展示的 PNG 图：

- `figures/SCI_v7_sample_provenance_overview.png`：5Ah/100Ah 样本来源可视化，100Ah 显示为 user-confirmed real。
- `figures/SCI_v7_5Ah_group_family_ci.png`：5Ah 标准 CV、augmentation-family split、strict stress split 的准确率与 95% CI。
- `figures/SCI_v7_hard_boundary_calibrator_audit.png`：每折 calibrator 训练样本、阈值来源和 train/test overlap=0。
- `figures/SCI_v7_detection_timing_provenance.png`：检测时间的起点来源与定位状态。
- `figures/SCI_v7_10ohm_localization_limitation.png`：10Ω 弱短路定位能力边界。
- `figures/SCI_v7_reviewer_response_visual_dashboard.png`：上述审稿应答点的总览图。

v7 后的最终判断：材料已经具备“可审计、可答辩、可进入论文/专利写作”的基础；但学术上不能承诺“不会被质疑”。正确策略是主动披露来源、分层报告指标、把弱 10Ω 定位作为局限性，这样多数审稿追问可以被证据表格正面回答。
