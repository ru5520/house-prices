import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_squared_error

matplotlib.rcParams["font.family"]="Microsoft YaHei"
matplotlib.rcParams["axes.unicode_minus"]=False

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from xgboost import XGBRegressor

from lightgbm import LGBMRegressor

def cross_validate_lgbm(X, y):
    model = LGBMRegressor(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1
    )
    scores = cross_val_score(model, X, y, cv=5, scoring="neg_root_mean_squared_error")
    rmse_scores = -scores
    print(f"每折 RMSE：{rmse_scores.round(4)}")
    print(f"平均 RMSE：{rmse_scores.mean():.4f}")
    print(f"标准差：{rmse_scores.std():.4f}")

def cross_validate_xgb(X, y):
    model = XGBRegressor(
    n_estimators=1000,
    max_depth=3,
    learning_rate=0.02,
    subsample=0.7,
    colsample_bytree=0.7,
    min_child_weight=3,
    random_state=42,
    verbosity=0
)
    scores = cross_val_score(model, X, y, cv=5, scoring="neg_root_mean_squared_error")
    rmse_scores = -scores
    print(f"每折 RMSE：{rmse_scores.round(4)}")
    print(f"平均 RMSE：{rmse_scores.mean():.4f}")
    print(f"标准差：{rmse_scores.std():.4f}")

def cross_validate_ridge(X, y):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=10))
    ])
    scores = cross_val_score(model, X, y, cv=5, scoring="neg_root_mean_squared_error")
    rmse_scores = -scores
    print(f"每折 RMSE：{rmse_scores.round(4)}")
    print(f"平均 RMSE：{rmse_scores.mean():.4f}")
    print(f"标准差：{rmse_scores.std():.4f}")


def load_data():
    train=pd.read_csv("train.csv")
    test=pd.read_csv("test.csv")
    return train,test

def engineer_features(df):
    #缺失值处理:这些列缺失代表"没有该设施"
    none_cols=["PoolQC","MiscFeature","Alley","Fence","FireplaceQu",
    "GarageCond","GarageType","GarageFinish","GarageQual",
    "BsmtQual","BsmtCond","BsmtExposure","BsmtFinType1","BsmtFinType2",
    "MasVnrType"]

    for col in none_cols:
        df[col]=df[col].fillna("None")

    # 数值型特征处理: 用中位数填
    num_cols=["LotFrontage","MasVnrArea","BsmtFinSF1","BsmtFinSF2","BsmtUnfSF",
    "TotalBsmtSF","BsmtFullBath","BsmtHalfBath","GarageYrBlt","GarageArea",
    "GarageCars"]
    for col in num_cols:
        df[col]=df[col].fillna(df[col].median())
    
    # 类别型特征处理: 用众数填
    cat_cols=df.select_dtypes(include="str").columns
    for col in cat_cols:
        df[col]=df[col].fillna(df[col].mode()[0])
    
    #新特征:总面积
    df["TotalSF"]=df["TotalBsmtSF"]+df["1stFlrSF"]+df["2ndFlrSF"]

    #新特征：房龄
    df["HouseAge"]=df["YrSold"]-df["YearBuilt"]

    #新特色：是否翻修
    df["Remodeled"]=(df["YearRemodAdd"]!=df["YearBuilt"]).astype(int)

    #新特征：总浴室数
    df["TotalBath"]=df["FullBath"]+df["BsmtFullBath"]+0.5*df["HalfBath"]+0.5*df["BsmtHalfBath"]



    return df

def encode_features(train,test):
    #合并编码，避免训练集和测试集类别不一致
    combined=pd.concat([train,test],axis=0)

    # 类别型特征编码
    cat_cols=combined.select_dtypes(include="str").columns
    combined=pd.get_dummies(combined,columns=cat_cols)

    train_encoded=combined.iloc[:len(train)].copy()
    test_encoded=combined.iloc[len(train):].copy()
    return train_encoded,test_encoded
    
def select_features(df, is_train: bool):
    """
    Select model input features (drop target / id).
    For train: drop `SalePrice` and `Id`.
    For test: drop only `Id`.
    """
    drop_cols = ["Id", "SalePrice"] if is_train else ["Id"]
    drop_cols = [c for c in drop_cols if c in df.columns]
    return df.drop(columns=drop_cols)

def cross_validate_model(X, y):
    model = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42)
    scores = cross_val_score(model, X, y, cv=5, scoring="neg_root_mean_squared_error")
    rmse_scores = -scores
    print(f"每折 RMSE：{rmse_scores.round(4)}")
    print(f"平均 RMSE：{rmse_scores.mean():.4f}")
    print(f"标准差：{rmse_scores.std():.4f}")

def generate_submission(model, X_test, test_df, log_target=True):
    predictions = model.predict(X_test)
    if log_target:
        predictions = np.expm1(predictions)
    submission = pd.DataFrame({
        "Id": test_df["Id"],
        "SalePrice": predictions
    })
    submission.to_csv("submission.csv", index=False)
    print("\n提交文件已生成：submission.csv")

def main():
    train, test = load_data()

    train = engineer_features(train)
    test = engineer_features(test)

    # 对目标变量做对数变换
    y = np.log1p(train["SalePrice"])

    train_enc, test_enc = encode_features(train, test)

    X = select_features(train_enc, is_train=True)
    X_test = select_features(test_enc, is_train=False)
    # Safety: ensure test has the same feature columns as train.
    X_test = X_test.reindex(columns=X.columns, fill_value=0)

    print("===== 随机森林 baseline =====")
    cross_validate_model(X, y)
    
    print("\n===== Ridge 回归 =====")
    cross_validate_ridge(X, y)

    print("\n===== XGBoost 回归 =====")
    cross_validate_xgb(X, y)

    print("\n===== LightGBM =====")
    cross_validate_lgbm(X, y)


    xgb_final = XGBRegressor(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=0)

    lgbm_final = LGBMRegressor(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=-1)

    xgb_final.fit(X, y)
    lgbm_final.fit(X, y)

    xgb_pred = xgb_final.predict(X_test)
    lgbm_pred = lgbm_final.predict(X_test)
    blended_pred = 0.6 * xgb_pred + 0.4 * lgbm_pred

    submission = pd.DataFrame({
    "Id": test["Id"],
    "SalePrice": np.expm1(blended_pred)})
    submission.to_csv("submission.csv", index=False)
    print("\n提交文件已生成：submission.csv（XGBoost 60% + LightGBM 40%）")

if __name__ == "__main__":
    main()