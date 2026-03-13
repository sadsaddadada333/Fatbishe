import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore') # 忽略满屏的警告信息，保持输出整洁

print("====== 第1步：加载数据与基础清洗 ======")
# 请确保此时 train.csv 就在当前目录下
df = pd.read_csv('train.csv')

# 删除 Kaggle 自带的无意义 id 列（如果有的话）
if 'id' in df.columns:
    df = df.drop('id', axis=1)

# 清除完全重复的脏数据记录
initial_shape = df.shape
df.drop_duplicates(inplace=True)
print(f"删除了 {initial_shape[0] - df.shape[0]} 条重复数据。当前数据维度: {df.shape}")

print("\n====== 第2步：特征工程挖掘 ======")
# 构造核心医学特征：BMI（身体质量指数）
# 公式：体重(kg) / 身高(m)的平方
df['BMI'] = df['Weight'] / (df['Height'] ** 2)
print("已成功提取出强交叉特征：BMI指数")

print("\n====== 第3步：多维度的类别特征编码 ======")
# 3.1 目标变量 (标签) 编码
le_target = LabelEncoder()
df['NObeyesdad'] = le_target.fit_transform(df['NObeyesdad'])

# 将数字与真实风险等级的映射字典保存下来，这对后端开发极其重要！
target_mapping = dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))
print(f"【非常重要】目标风险等级映射字典已生成：\n{target_mapping}")

# 3.2 有序类别特征编码 (具有递进关系的习惯)
# 将频率文字转化为 0-3 的数字，严格保留了递进权重
ordinal_map = {'no': 0, 'Sometimes': 1, 'Frequently': 2, 'Always': 3}
df['CAEC'] = df['CAEC'].map(ordinal_map) # 吃零食习惯
df['CALC'] = df['CALC'].map(ordinal_map) # 饮酒习惯

# 3.3 二分类与无序类别特征的独热编码 (One-Hot Encoding)
# 使用 get_dummies 自动将性别、家族史、交通工具等转化为 0/1 虚拟变量
# drop_first=True 可以剔除冗余列，防止多重共线性（例如保留了 Gender_Male，就不需要 Gender_Female 了）
categorical_to_dummy = ['Gender', 'family_history_with_overweight', 'FAVC', 'SMOKE', 'SCC', 'MTRANS']
df_encoded = pd.get_dummies(df, columns=categorical_to_dummy, drop_first=True)

print(f"分类特征编码完成，衍生出大量新特征。当前总特征数: {df_encoded.shape[1]}")

print("\n====== 第4步：特征缩放 (数据标准化) ======")
# 分离特征矩阵 X 和目标向量 y
X = df_encoded.drop('NObeyesdad', axis=1)
y = df_encoded['NObeyesdad']

# 找出所有连续型的数值特征
numeric_cols = ['Age', 'Height', 'Weight', 'BMI', 'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']

# 实例化标准化器，将所有连续变量缩放到均值为0，方差为1的标准正态分布
scaler = StandardScaler()
X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

print("\n🚀 数据预处理全流程完毕！你的特征矩阵 X 已经准备好被送入模型了。")

# 预览最终干净、纯粹的特征矩阵前5行
print(X.head())