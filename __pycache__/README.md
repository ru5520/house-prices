# House Prices Prediction

## 业务场景
为房产中介公司构建自动估价系统，根据房屋特征（面积、建造年份、
质量评级、地段等）预测市场售价，帮助中介识别低估房源，
提升议价效率。同类系统在链家、贝壳等平台的房产估价模块中广泛应用。

## 技术方案
- 缺失值处理：区分"无此设施"（填 None）和真实缺失（填中位数）
- 特征工程：
  - 构造总面积（TotalSF = 地下室 + 一楼 + 二楼）
  - 房龄（YrSold - YearBuilt）
  - 总浴室数（全浴 + 半浴加权）
  - 是否经过翻修
- 类别特征 One-Hot 编码（训练集和测试集合并编码，避免类别不一致）
- 目标变量对数变换（log1p），缓解房价右偏分布
- 模型融合：XGBoost（60%）+ LightGBM（40%）

## 实验结果
| 模型 | 交叉验证 RMSE | Kaggle 分数 |
|------|-------------|-----------|
| 随机森林 baseline | 0.1428 | 0.14367 |
| XGBoost | 0.1199 | 0.12902 |
| XGBoost + LightGBM 融合 | - | 0.12626 |

最终采用模型融合方案，Kaggle Public Score：0.12626（前15%）

## 核心结论
- 总面积（TotalSF）和整体质量（OverallQual）是最强预测特征
- 目标变量对数变换对回归效果提升显著
- 模型融合比单一模型在测试集上更稳定

## 技术栈
Python / pandas / scikit-learn / XGBoost / LightGBM


## 运行方式
```bash
pip install pandas scikit-learn xgboost lightgbm
python main.py