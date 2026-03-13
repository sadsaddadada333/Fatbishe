import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder  # ★ 新增：导入标签编码器
import xgboost as xgb

# 1. 加载您清洗好的真实数据集
df = pd.read_csv("train.csv") # 确保文件在同一目录下

print("正在进行数据预处理（将文本转换为数字）...")
# ==========================================
# ★ 修复核心：自动化特征编码
# 遍历每一列，只要发现是文本(object)类型，就将其转化为数字标签
# ==========================================
label_encoders = {}
for col in df.columns:
    if df[col].dtype == 'object':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

# 2. 分离特征(X)和目标标签(y)
X = df.drop("NObeyesdad", axis=1) # 特征
y = df["NObeyesdad"]              # 目标标签 (此时也已经变成 0,1,2... 这样的数字了)

# 3. 划分训练集与测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 实验一：Random Forest 基线模型
# ==========================================
print("\n--- 正在训练 Random Forest (随机森林) ---")
rf_model = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)
print("Random Forest 准确率 (Accuracy):", accuracy_score(y_test, rf_preds))

# ==========================================
# 实验二：XGBoost 核心模型
# ==========================================
print("\n--- 正在训练 XGBoost (极端梯度提升) ---")
xgb_model = xgb.XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.05, random_state=42)
xgb_model.fit(X_train, y_train)
xgb_preds = xgb_model.predict(X_test)
print("XGBoost 准确率 (Accuracy):", accuracy_score(y_test, xgb_preds))

# ==========================================
# 输出 XGBoost 详细对比报告 (包含 Precision, Recall, F1)
# ==========================================
print("\n=== XGBoost 详细分类报告 ===")
print(classification_report(y_test, xgb_preds))