from pyspark.sql import SparkSession
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.sql.functions import col, round

# ==========================================
# 1. 初始化 Spark 分布式计算引擎 (本地模式)
# ==========================================
print("--- 正在启动 Apache Spark 大数据引擎 ---")
spark = SparkSession.builder \
    .appName("Obesity_BigData_ETL") \
    .master("local[*]") \
    .getOrCreate()

# ==========================================
# 2. 读取海量原始数据集
# ==========================================
print("--- 正在加载数据集 ---")
# 这里模拟读取海量 CSV 数据
df = spark.read.csv("train.csv", header=True, inferSchema=True)

print(f"数据总行数: {df.count()}, 数据总列数: {len(df.columns)}")

# ==========================================
# 3. 分布式数据清洗与特征工程
# ==========================================
print("--- 正在执行分布式数据清洗 ---")

# (1) 异常值处理：剔除带有缺失值 (Null) 的脏数据
df_clean = df.na.drop()

# (2) 衍生特征计算：利用 Spark 分布式计算所有用户的 BMI 指数
df_clean = df_clean.withColumn("Computed_BMI", round(col("Weight") / (col("Height") * col("Height")), 2))

# (3) 自动化类别特征编码 (相当于分布式版本的 LabelEncoder)
categorical_columns = [item[0] for item in df_clean.dtypes if item[1].startswith('string')]
# 移除目标标签列，防止被当作特征处理
if "NObeyesdad" in categorical_columns:
    categorical_columns.remove("NObeyesdad")

for cat_col in categorical_columns:
    indexer = StringIndexer(inputCol=cat_col, outputCol=cat_col+"_Index")
    df_clean = indexer.fit(df_clean).transform(df_clean)
    # 丢弃原始文本列，保留编码后的数字列
    df_clean = df_clean.drop(cat_col)

print("--- 数据预处理完成，前 5 条结果如下 ---")
df_clean.select("Age", "Height", "Weight", "Computed_BMI").show(5)

# ==========================================
# 4. 停止 Spark 引擎
# ==========================================
spark.stop()
print("--- Spark 引擎已安全关闭 ---")