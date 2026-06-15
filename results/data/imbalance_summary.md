# CNN-1D 类别不平衡实验

## 实验配置
- Epochs: 80 | Batch: 256 | LR: 0.001 | Seed: 42
- Device: cpu | Input dim: 77

## 原始数据分布

| 类别 | 训练集 |
|---|---|
| Normal | 17,049 |
| DoS | 13,262 |
| DDoS | 14,999 |
| Bot | 865 |
| Web Attack | 1,286 |

## 各策略训练集分布

| 策略 | Normal | DoS | DDoS | Bot | Web Attack | 总样本 |
|---|---|---|---|---|---|---|
| Baseline (Imbalanced) | 17,049 | 13,262 | 14,999 | 865 | 1,286 | 47,461 |
| SMOTE Oversampling | 17,049 | 13,262 | 14,999 | 10,000 | 10,000 | 65,310 |
| Random Undersampling | 2,000 | 2,000 | 2,000 | 865 | 1,286 | 8,151 |
| Hybrid (SMOTE + Undersample) | 5,000 | 5,000 | 5,000 | 5,000 | 5,000 | 25,000 |

## 测试集结果

| 策略 | Acc | F1_macro | F1_w | AUC | Normal | DoS | DDoS | Bot | WebAtk |
|---|---|---|---|---|---|---|---|---|---|
| Baseline (Imbalanced) | 0.9877 | 0.9742 | 0.9878 | 0.9992 | 0.9834 | 0.9876 | 0.9982 | 0.9530 | 0.9489 |
| SMOTE Oversampling | 0.9870 | 0.9715 | 0.9871 | 0.9994 | 0.9825 | 0.9885 | 0.9979 | 0.9622 | 0.9263 |
| Random Undersampling | 0.9699 | 0.9405 | 0.9703 | 0.9978 | 0.9593 | 0.9767 | 0.9888 | 0.8854 | 0.8922 |
| Hybrid (SMOTE + Undersample) | 0.9838 | 0.9641 | 0.9839 | 0.9986 | 0.9779 | 0.9856 | 0.9970 | 0.9279 | 0.9321 |

## 少数类改善幅度

| 策略 | Bot F1 | vs Baseline | WebAtk F1 | vs Baseline |
|---|---|---|---|---|
| Baseline (Imbalanced) | 0.9530 | +0.0000 | 0.9489 | +0.0000 |
| SMOTE Oversampling | 0.9622 | +0.0092 | 0.9263 | -0.0226 |
| Random Undersampling | 0.8854 | -0.0676 | 0.8922 | -0.0567 |
| Hybrid (SMOTE + Undersample) | 0.9279 | -0.0251 | 0.9321 | -0.0168 |
