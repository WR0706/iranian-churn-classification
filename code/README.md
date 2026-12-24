# Iranian Churn 客户流失多分类器对比

本目录是 Iranian Churn 分类比较项目的可复现代码包。  
数据为 UCI Machine Learning Repository 的 **Iranian Churn**（数据集 563，CC BY 4.0）；
原始数据 3150 行，删除 300 行完全重复记录后为 2850 行（Churn=1 共 446 行）。

## 1. 环境

- Python 3.13.1
- 依赖见 `requirements.txt`：

```bash
pip install -r requirements.txt
```

在受限 Windows 沙箱中，joblib 的并行临时目录可能不可写，因此代码中统一使用
`n_jobs=1`；在普通环境可自行调大并行度。

## 2. 数据

数据文件：`../data/iranian_churn.csv`（SHA256：`90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1`）。

原始列名为 `Call  Failure`、`Subscription  Length`、`Charge  Amount` 等含双空格的名称，
代码会先规范化为单空格，再进入模型。

## 3. 运行

```bash
python code/main.py --stage all
```

也可分阶段运行：

```bash
python code/main.py --stage core      # 嵌套 5×3 交叉验证、最终模型、测试集
python code/main.py --stage extra     # 阈值/代价、显著性、SMOTE、解释、公平性、误判
python code/main.py --stage figures   # 生成 11 幅图（PDF + 300 dpi PNG）
```

`main.py` 的 `--stage core` 会运行 8 个模型（多数类基线、KNN、NB、DT、LR、SVM、MLP、RF）的
嵌套交叉验证，并保存最终模型。预计普通笔记本 15–30 分钟；`n_jobs=1` 时以单核为主。

## 4. 输出

- `../results/churn_metrics.csv`：CV 与测试集指标
- `../results/churn_cv.csv`：每一折指标
- `../results/churn_oof.csv`：训练集 OOF 预测
- `../results/churn_test_predictions.csv`：测试集预测
- `../results/churn_model_params.json`：最终超参数
- `../results/churn_threshold_cost.csv` / `churn_threshold_summary.csv`
- `../results/churn_imbalance.csv`：类别权重 vs SMOTE（LR / RF）
- `../results/churn_significance.csv`、`churn_svm_kernels.csv`、`churn_knn_consistency.csv`
- `../results/churn_lr_coefficients.csv`、`churn_rf_importance.csv`、`churn_tree_rules.txt`
- `../figures/fig_3_1.*`、`fig_6_1.*` … `fig_6_10.*`
- `../results/churn_run_log.txt`：运行日志

## 5. 关键设计

- 5 折分层外折用于计算 CV 均值 ± 标准差；每折内部 3 折调参（嵌套 CV）。
- 测试集 570 条（约 89 个流失）只在最终模型评估、阈值评估和误差分析中使用，不参与调参。
- KNN 使用自实现 `SelfKNN`；NB 使用分箱 + 拉普拉斯修正的 MultinomialNB。
- LR / SVM / MLP / KNN 采用同一套数值标准化 + 类别独热预处理；树模型保留原始序数编码；
  NB 使用分位数分箱。
- 不平衡对照：LR 与 RF 分别比较无处理、`class_weight='balanced'`、SMOTE（SMOTENC，折内）。
- 阈值在 OOF 预测上选择；测试集只评估一次。

## 6. 复现提示

若从干净环境复现，先确认 `../data/iranian_churn.csv` 的 SHA256 与上文一致，再执行
`python code/main.py --stage all`。每个数值均可在 `results/` 找到对应 CSV。


