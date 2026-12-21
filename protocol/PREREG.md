P1 主要比较：Split4（温度留出 + 文献分组）下 Hybrid (M-hyb) vs Monotone-ML (M-mono) 的 RMSE；
   95% CI 用按文献聚类的 bootstrap（B=2000）计算。
P2 建模门槛：某单元目标需 ≥30 篇文献且 ≥150 条记录，才建完整回归；
   不达标的目标只做分布拟合和区间估计，不报告预测性能。
P3 H1 判定：全库 / 净库（pass+fixable）/ 随机剔除（×20，剔除数量与 flag 相同）三组对比；
   测试集 = 人工核验记录 ∪ 外部留出文献（绝不使用经物理 QC 规则过滤的测试集）。
P4 H3 主结果：在 TDS/TN 比值 × 背景 TDS 空间中呈现 Ψ=1 的概率带；
   "临界 TDS"只作为典型 TN 条件下的派生值；γ_FT=1 对照必须运行。
P5 抽取器主要参照 = holdout_60 双盲人工金标；人工金标未完备时，相关参照结果一律显式标为 preliminary_silver（空心符号呈现，禁入摘要/Highlights）。
P6 SHAP 期望符号表：paper_est_v3/modeling/prereg_shap_signs.csv（建模开跑前根据纯物理机理生成并锁死 SHA-256，运行中不可修改）。
P7 多重比较：除 P1 外，所有比较一律用 Holm 校正，并标注为次要或探索性分析。
P8 随机种子：全局 seed=20261214；bootstrap、MC、CV 各自使用确定性派生种子，并记入日志。
