import pymysql
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, ForeignKey, Text
from sqlalchemy.orm import declarative_base, sessionmaker
import datetime

# 1. 连接 MySQL 数据库
conn = pymysql.connect(host='127.0.0.1', port=3307, user='root', password='123456')
cursor = conn.cursor()
cursor.execute("CREATE DATABASE IF NOT EXISTS obesity_db DEFAULT CHARSET utf8mb4")
cursor.close()
conn.close()

# 2. 配置 ORM 引擎
SQLALCHEMY_DATABASE_URL = "mysql+pymysql://root:123456@127.0.0.1:3307/obesity_db"
engine = create_engine(SQLALCHEMY_DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# ==========================================
# 3. 物理数据表定义
# ==========================================
class SysUser(Base):
    __tablename__ = "sys_user"
    user_id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    username = Column(String(50), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(20), default="user")
    status = Column(Integer, default=1)
    created_at = Column(DateTime, default=datetime.datetime.now)

class HealthProfile(Base):
    __tablename__ = "health_profile"
    profile_id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("sys_user.user_id"), nullable=False)
    family_history = Column(String(10), nullable=True)
    blood_type = Column(String(10), nullable=True)
    updated_at = Column(DateTime, default=datetime.datetime.now)

class PredictionRecord(Base):
    __tablename__ = "prediction_record"
    record_id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("sys_user.user_id"), nullable=False)
    age = Column(Float)
    height = Column(Float)
    weight = Column(Float)
    computed_bmi = Column(Float)
    risk_label = Column(String(50))
    # ★ 导致报错的罪魁祸首：旧表里没有这个字段！
    features_json = Column(Text, nullable=False)
    predicted_at = Column(DateTime, default=datetime.datetime.now)

class ModelAuditLog(Base):
    __tablename__ = "model_audit_log"
    log_id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    admin_id = Column(Integer, ForeignKey("sys_user.user_id"), nullable=False)
    action_type = Column(String(50), nullable=False)
    details = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.now)

# ==========================================
# ★ 终极修复：强制摧毁旧表，重建新表
# ==========================================
Base.metadata.drop_all(bind=engine)  # 第一步：删掉所有残余的老表
Base.metadata.create_all(bind=engine) # 第二步：按上面的最新格式重新建表

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()