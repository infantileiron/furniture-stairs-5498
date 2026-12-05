import os

# 业务模块本身不需要这些变量；仅当测试导入 src.worker / src.main 时，
# src.settings 在导入期读取环境变量，这里给出可导入的占位值（不连接任何服务）。
os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://studio:test@127.0.0.1:5432/workbench")
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6379/0")
os.environ.setdefault("JWT_SECRET", "pytest-local-secret-" + "x" * 40)
os.environ.setdefault("JWT_ISSUER", "pytest-yangfan")
