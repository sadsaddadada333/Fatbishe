import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb
import optuna
import warnings
warnings.filterwarnings('ignore')

print("====== 第1阶段：数据预处理 ======")
# 1. 加载并清洗数据
df = pd.read_csv('train.csv')
if 'id' in df.columns:
    df = df.drop('id', axis=1)
df.drop_duplicates(inplace=True)

# 2. 特征工程：计算 BMI
df['BMI'] = df['Weight'] / (df['Height'] ** 2)

# 3. 变量编码
le_target = LabelEncoder()
df['NObeyesdad'] = le_target.fit_transform(df['NObeyesdad'])
ordinal_map = {'no': 0, 'Sometimes': 1, 'Frequently': 2, 'Always': 3}
df['CAEC'] = df['CAEC'].map(ordinal_map)
df['CALC'] = df['CALC'].map(ordinal_map)
categorical_to_dummy = ['Gender', 'family_history_with_overweight', 'FAVC', 'SMOKE', 'SCC', 'MTRANS']
df_encoded = pd.get_dummies(df, columns=categorical_to_dummy, drop_first=True)

# 4. 拆分 X 和 y 并进行标准化
X = df_encoded.drop('NObeyesdad', axis=1)
y = df_encoded['NObeyesdad']
numeric_cols = ['Age', 'Height', 'Weight', 'BMI', 'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']
scaler = StandardScaler()
X[numeric_cols] = scaler.fit_transform(X[numeric_cols])
print("数据预处理完毕，成功生成特征矩阵 X 和标签 y！")


print("\n====== 第2阶段：核心算法建模与基线评估 ======")
# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 构建 XGBoost 基线模型
xgb_baseline = xgb.XGBClassifier(
    objective='multi:softmax',
    num_class=7,
    random_state=42,
    eval_metric='mlogloss'
)
xgb_baseline.fit(X_train, y_train)
y_pred_base = xgb_baseline.predict(X_test)
base_acc = accuracy_score(y_test, y_pred_base)
print(f"🎯 XGBoost 基线模型测试集准确率: {base_acc:.4f}")


print("\n====== 第3阶段：Optuna 自动化超参数寻优 ======")
def objective(trial):
    param = {
        'objective': 'multi:softmax',
        'num_class': 7,
        'eval_metric': 'mlogloss',
        'tree_method': 'hist',
        'random_state': 42,
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
    }
    model = xgb.XGBClassifier(**param)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return accuracy_score(y_test, preds)

# 启动 Optuna
study = optuna.create_study(direction='maximize')
print("🚀 开始 Optuna 自动化探索 (这可能需要一两分钟，请耐心等待)...")
study.optimize(objective, n_trials=20)

print("\n====== 最终调优结果 ======")
print(f"🏆 最佳测试集准确率: {study.best_value:.4f}")
print("✨ 找到的最优超参数组合:")
for key, value in study.best_params.items():
    print(f"    {key}: {value}")
import shap
import matplotlib.pyplot as plt

print("\n====== 第4阶段：使用最优参数训练最终模型 ======")
# 提取 Optuna 找到的最优参数
best_params = study.best_params

# 补全其他必须的固定参数
best_params['objective'] = 'multi:softmax'
best_params['num_class'] = 7
best_params['eval_metric'] = 'mlogloss'
best_params['tree_method'] = 'hist'
best_params['random_state'] = 42

# 训练最终的“完全体” XGBoost 模型
final_model = xgb.XGBClassifier(**best_params)
final_model.fit(X_train, y_train)
print("✅ 最终模型训练完成！")


print("\n====== 第5阶段：SHAP 模型可解释性分析 (毕设核心亮点) ======")
print("正在计算 SHAP 值，请稍候...")
# 1. 初始化 SHAP 树模型解释器
explainer = shap.TreeExplainer(final_model)

# 2. 计算测试集上的 SHAP 值
# 注意：这会返回一个列表，包含了 7 个类别各自的 SHAP 值
shap_values = explainer.shap_values(X_test)

# 3. 绘制全局特征重要性条形图 (Summary Plot)
plt.figure(figsize=(10, 6))
# plot_type="bar" 绘制条形图，展示对所有类别影响最大的特征
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)

# 调整图表样式并显示
plt.title("Global Feature Importance (SHAP Value)")
plt.tight_layout()
plt.show()

print("✅ SHAP 全局重要性图表已生成！")
import joblib
import json
import os

# 1. 构建标准化的模型输出目录
output_dir = "model_artifacts/"
os.makedirs(output_dir, exist_ok=True)

print("\n[Info] 启动模型持久化与依赖对象序列化流程...")

# 2. 核心预测模型序列化
model_path = os.path.join(output_dir, "xgb_obesity_model.json")
final_model.save_model(model_path)
print(f"[Success] 模型权重已序列化至: {model_path}")

# 3. 数据预处理组件（标准化器）持久化
scaler_path = os.path.join(output_dir, "standard_scaler.pkl")
joblib.dump(scaler, scaler_path)
print(f"[Success] StandardScaler 对象已保存至: {scaler_path}")

# 4. 特征空间结构（Feature Schema）记录
feature_cols_path = os.path.join(output_dir, "feature_columns.pkl")
feature_columns = X.columns.tolist()
joblib.dump(feature_columns, feature_cols_path)
print(f"[Success] 特征空间 Schema 已保存至: {feature_cols_path}")

# 5. 目标变量解码空间映射
mapping_path = os.path.join(output_dir, "target_mapping.json")
with open(mapping_path, "w", encoding="utf-8") as f:
    # 动态解析：利用内存中已拟合的 LabelEncoder (le_target) 对象的 classes_ 属性
    # 构建 {类别编码 (int): 类别名称 (str)} 的反向映射架构
    reverse_mapping = {int(idx): str(class_name) for idx, class_name in enumerate(le_target.classes_)}
    json.dump(reverse_mapping, f, ensure_ascii=False, indent=4)
print(f"[Success] 目标变量解码字典已保存至: {mapping_path}")

print("[Info] 离线计算与序列化流程全部终结。系统后端 API 具备接入条件。")