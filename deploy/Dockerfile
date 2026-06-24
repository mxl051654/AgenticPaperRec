# 个性化论文推荐服务镜像
# - 不含 vLLM/torch（LLM 走外部 OpenAI 兼容 API）
# - python:3.11-slim 自带 Python；依赖均为预编译 wheel，无需 gcc/编译链
# - multi-arch: linux/amd64 + linux/arm64
FROM python:3.11-slim

WORKDIR /app

# 先装依赖（利用 docker 层缓存；requirements.txt 不含 vllm/torch）
# 用国内 PyPI 镜像加速（容器内默认连 pypi.org 慢）
COPY requirements.txt .
RUN pip install --no-cache-dir \
        -i https://pypi.tuna.tsinghua.edu.cn/simple \
        --trusted-host pypi.tuna.tsinghua.edu.cn \
        -r requirements.txt

# 源码（paper_service + miniagent 本地包；config.yaml 在 src/paper_service/ 下）
COPY src/ ./src/

# 运行时配置（环境变量 > config.yaml；.env 由启动时 env_file 注入，不打进镜像）
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PAPER_SERVICE_DATA_DIR=/data \
    TZ=Asia/Shanghai

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os,urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PAPER_SERVICE_PORT','8001')+'/health',timeout=4).status==200 else 1)"

# 端口由环境变量 PAPER_SERVICE_PORT 控制（run.py 读取，默认 8001）——便于部署时在 .env 改
CMD ["python", "src/paper_service/run.py", "--host", "0.0.0.0"]
