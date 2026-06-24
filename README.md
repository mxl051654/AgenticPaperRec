# 个性化论文推荐服务 · 部署交接文档 v2

> 面向**部署/运维**的版本。核心范式 **RECALL（召回）→ AUDIT（审计）→ RANK（排序）**，
> 服务本身**无状态计算 + 本地 SQLite**，外部依赖三个 API（LLM / 论文检索 / 全文获取）。
> 接口字段定义见 [docs/API_v2.md](docs/API_v2.md)。

---

## 一、架构与边界

```
                ┌──────────────────────────────────────────────┐
   前端 / 客户端 │  HTTPS  │
                └──────────────────────────────────────────────┘
                                   │ SSE (text/event-stream)
                                   ▼
                ┌──────────────────────────────────────────────┐
                │  本服务  paper-service (FastAPI :8001)         │
                │  ┌────────────┐ ┌──────────┐ ┌────────────┐   │
                │  │ auth.py    │ │ agent.py │ │environment │   │
                │  │ 登录/会话  │ │ 召回审计 │ │  检索工具  │   │
                │  └────────────┘ └──────────┘ └─────┬──────┘   │
                │  storage.py → SQLite (PVC 持久化)  │          │
                └───────────────────────────────────┼──────────┘
                                                    │ 3 个外部依赖（全部可经环境变量配置）
              ┌─────────────────────┬───────────────┴──────────────┬─────────────────────┐
              ▼                     ▼                              ▼                     
   ┌──────────────────┐  ┌────────────────────┐         ┌────────────────────┐
   │ LLM API          │  │ 论文检索 API        │         │ 全文获取 API        │
   │ OpenAI 兼容      │  │ /searchKnowledge   │         │ /fetchPaperInfo    │
   │ /v1/chat/completions│ │ Chunks            │         │ (与检索同 host)    │
   └──────────────────┘  └────────────────────┘         └────────────────────┘
```

**边界要点**
- 本服务**不内嵌 LLM**：通过 OpenAI 兼容协议调用外部 LLM API（vLLM / 商用 API 均可）。
- 检索与全文获取通常**同一网关**（同一 `base_url`，不同 path），也可拆分。
- 持久化只有 SQLite 一个文件（`data/paper_service.db`）→ K8S 用 PVC，Docker 用 volume。

---

## 二、目标环境与兼容性

| 项 | 要求 |
|---|---|
| 操作系统 | **openEuler 24.03 LTS SP3**（x86_64 / ARM64 鲲鹏 均需支持） |
| 运行时 | 容器化部署（Docker / K8S），不依赖宿主 Python |
| Python | 3.11（容器内自带，宿主无需安装） |
| CPU 架构 | **multi-arch**：`linux/amd64` + `linux/arm64` |
| 外部网络 | 可达 LLM API、检索/全文 API 三个端点 |

### openEuler 24.03 LTS SP3 兼容性清单（部署前核对）

1. **基础镜像**：优先 `openeuler/openeuler:24.03-lts-sp3`（与宿主同源，glibc/openssl 一致，multi-arch 官方支持）；轻量替代 `python:3.11-slim`。两者均提供 amd64/arm64。
2. **容器运行时**：openEuler 24.03 默认 `podman` / `docker`（需确认 `docker buildx` 可用于 multi-arch）；K8S 用社区版或华为 CCE。
3. **DNS / 代理**：openEuler 出网若走代理，需在容器/POD 注入 `HTTP_PROXY/HTTPS_PROXY/NO_PROXY`；检索网关为 `*.cn` 时记得加 `NO_PROXY`（本服务已剥离 SOCKS 代理，见 [server.py:7-9](src/paper_service/server.py#L7)）。
4. **时区**：容器默认 UTC；日志时间若需本地时区，挂载 `/etc/localtime` 或设 `TZ=Asia/Shanghai`。
5. **架构相关二进制依赖**：本服务纯 Python（litellm/fastapi/httpx/pydantic），无架构敏感的编译扩展，amd64/arm64 wheel 均可直接安装，**无需编译工具链**。

---

## 三、配置（环境变量）

> 当前 `config.yaml` 硬编码了 LLM 与检索的 base/key。**后续工作项 A** 将改为环境变量优先覆盖。
> 部署时统一用下表环境变量注入（Docker `-e` / K8S ConfigMap+Secret）。

| 环境变量 | 必填 | 默认 | 说明 |
|---|---|---|---|
| `PAPER_LLM_API_BASE` | ✅ | — | LLM 的 OpenAI 兼容 base，如 `https://llm.example.com/v1` |
| `PAPER_LLM_API_KEY` | ✅ | — | LLM key（Secret 注入） |
| `PAPER_LLM_MODEL` | ✅ | `openai/Qwen2.5-7B-Instruct` | 模型名（litellm 前缀 `openai/` 表示走 OpenAI 协议） |
| `PAPER_SEARCH_BASE_URL` | ✅ | — | 检索/全文网关，如 `http://hyret.sticloud.cn` |
| `PAPER_SEARCH_API_KEY` | ✅ | — | 检索网关 key（Secret 注入） |
| `PAPER_DB_PATH` | ❌ | `/data/paper_service.db` | SQLite 路径（挂载到 PVC） |
| `PAPER_SERVICE_HOST` | ❌ | `0.0.0.0` | 监听地址 |
| `PAPER_SERVICE_PORT` | ❌ | `8001` | 监听端口 |
| `PAPER_LOG_LEVEL` | ❌ | `info` | 日志级别 |
| `TZ` | ❌ | `UTC` | 时区，如 `Asia/Shanghai` |

检索相关的运行时偏好（检索模式 / rerank / 文献类型）已**整合到用户偏好接口**（见 API 文档），不在此处配置。

---

## 四、Docker 一键部署

### 4.1 Dockerfile（`deploy/Dockerfile`）

```dockerfile
# multi-arch: linux/amd64 + linux/arm64
FROM openeuler/openeuler:24.03-lts-sp3

# 基础工具 + Python 3.11（openEuler 24.03 仓库自带 python3.11）
RUN dnf install -y python3.11 python3.11-pip && \
    ln -s /usr/bin/python3.11 /usr/local/bin/python && \
    ln -s /usr/bin/pip3.11 /usr/local/bin/pip && \
    dnf clean all

WORKDIR /app
# 先装依赖（利用层缓存）；requirements.txt 由后续工作项 B 产出
COPY deploy/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 源码（paper_service + miniagent 本地包）
COPY src/ ./src/

ENV PYTHONPATH=/app/src \
    PAPER_DB_PATH=/data/paper_service.db \
    PYTHONUNBUFFERED=1
EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8001/health').status==200 else 1)"

CMD ["python", "/app/src/paper_service/run.py", "--host", "0.0.0.0", "--port", "8001"]
```

### 4.2 docker-compose.yml（`deploy/docker-compose.yml`）

```yaml
services:
  paper-service:
    image: registry.example.com/paper-service:2.0.0   # multi-arch，按宿主自动选 amd64/arm64
    build: { context: .., dockerfile: deploy/Dockerfile }
    ports: ["8001:8001"]
    environment:
      PAPER_LLM_API_BASE: ${LLM_API_BASE}
      PAPER_LLM_API_KEY:  ${LLM_API_KEY}
      PAPER_LLM_MODEL:    ${LLM_MODEL:-openai/Qwen2.5-7B-Instruct}
      PAPER_SEARCH_BASE_URL: ${SEARCH_BASE_URL}
      PAPER_SEARCH_API_KEY:  ${SEARCH_API_KEY}
      TZ: Asia/Shanghai
    volumes:
      - paper-data:/data            # SQLite 持久化
    restart: unless-stopped
    healthcheck:
      test: ["CMD","python","-c","import urllib.request,sys;sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8001/health').status==200 else 1)"]
      interval: 30s
volumes:
  paper-data: {}
```

启动：
```bash
# .env 写入 5 个 *_BASE/*_KEY 变量
docker compose --env-file .env up -d
docker compose logs -f paper-service
```

---

## 五、K8S 一键部署（`deploy/k8s/`）

目录：`secret.yaml` · `configmap.yaml` · `pvc.yaml` · `deployment.yaml` · `service.yaml` · `ingress.yaml`

**一键应用**：
```bash
kubectl apply -f deploy/k8s/
kubectl rollout status deploy/paper-service
```

```yaml
# deploy/k8s/secret.yaml   —— 密钥（勿入 Git）
apiVersion: v1
kind: Secret
metadata: { name: paper-secret }
type: Opaque
stringData:
  PAPER_LLM_API_KEY: "<LLM_KEY>"
  PAPER_SEARCH_API_KEY: "<SEARCH_KEY>"
---
# deploy/k8s/configmap.yaml
apiVersion: v1
kind: ConfigMap
metadata: { name: paper-config }
data:
  PAPER_LLM_API_BASE: "https://llm.example.com/v1"
  PAPER_LLM_MODEL: "openai/Qwen2.5-7B-Instruct"
  PAPER_SEARCH_BASE_URL: "http://hyret.sticloud.cn"
  PAPER_DB_PATH: "/data/paper_service.db"
  PAPER_LOG_LEVEL: "info"
  TZ: "Asia/Shanghai"
---
# deploy/k8s/pvc.yaml   —— SQLite 持久化（ReadWriteOnce；多副本见 §六扩缩容）
apiVersion: v1
kind: PersistentVolumeClaim
metadata: { name: paper-data }
spec:
  accessModes: ["ReadWriteOnce"]
  resources: { requests: { storage: 2Gi } }
---
# deploy/k8s/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata: { name: paper-service }
spec:
  replicas: 1                      # SQLite 单写，默认 1 副本；要水平扩展见 §六
  selector: { matchLabels: { app: paper-service } }
  template:
    metadata: { labels: { app: paper-service } }
    spec:
      containers:
      - name: paper-service
        image: registry.example.com/paper-service:2.0.0
        ports: [{ containerPort: 8001 }]
        envFrom:
          - configMapRef: { name: paper-config }
          - secretRef:    { name: paper-secret }
        readinessProbe: { httpGet: { path: /health, port: 8001 }, periodSeconds: 10 }
        livenessProbe:  { httpGet: { path: /health, port: 8001 }, periodSeconds: 30 }
        volumeMounts: [{ name: data, mountPath: /data }]
      volumes:
        - name: data
          persistentVolumeClaim: { claimName: paper-data }
---
# deploy/k8s/service.yaml + ingress.yaml
apiVersion: v1
kind: Service
metadata: { name: paper-service }
spec:
  selector: { app: paper-service }
  ports: [{ port: 80, targetPort: 8001 }]
---
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata: { name: paper-service, annotations: { "nginx.ingress.kubernetes.io/proxy-read-timeout": "300" } }
spec:
  rules:
  - host: paper.example.com
    http:
      paths: [{ path: /, pathType: Prefix, backend: { service: { name: paper-service, port: { number: 80 } } } }]
```

> **SSE 长连接**：Ingress/网关必须放开读超时（推荐 ≥300s），并禁用缓冲（`proxy-buffering: "off"`、`X-Accel-Buffering: no`，服务端已发送该头）。

---

## 六、运维要点

- **健康检查**：`GET /health` 返回 `{status, version, model}`，K8S readiness/liveness 已接入。
- **日志**：stdout（容器标准做法）；可在 deployment 加 `logging.json` 挂载或用 Loki/ELK 采集。
- **SQLite 持久化**：单文件挂 PVC。**不要多副本同时写**——如需水平扩展，先做后续工作项 D（迁移 PostgreSQL）。
- **扩缩容**：当前 `replicas: 1`。CPU/内存建议起步 `requests: {cpu: 500m, memory: 1Gi}`；LLM 在外部，本服务本身是 IO 密集（等检索/LLM），单副本可承载数十并发流式请求。
- **多架构镜像**：`docker buildx build --platform linux/amd64,linux/arm64 -t registry.../paper-service:2.0.0 --push .`

---

## 七、后续工作规划（分阶段）

### 阶段 0 · 准备（本次交接前补齐）
- **B. 冻结依赖**：`pip freeze > deploy/requirements.txt`（当前靠 conda env，无独立依赖文件，容器化必须）。排除 vLLM 等仅本地推理用的重包，只留 `fastapi uvicorn litellm pydantic pyyaml httpx requests`。
- **C. 补 .dockerignore / .gitignore**：排除 `data/*.db`、`logs/`、`__pycache__/`、`ref/`、`*.pdf`。

### 阶段 1 · 外部依赖环境变量化（代码小改）
- **A. config 支持 env 覆盖**：`server.py` 启动时用环境变量覆盖 `config.yaml` 的 LLM `api_base/api_key/model_name` 与检索 `base_url/api_key`（检索端已支持 env，[environment.py:151-152](src/paper_service/environment.py#L151)；LLM 端待加）。让同一镜像能连不同环境。

### 阶段 2 · 接口精简（见 API 文档 v2）
- **E. 检索三配置整合到偏好**：`retrieval_mode / enable_rerank / collection` 从 `POST /recommend` 请求体移除，改由用户偏好（`/personalization`）读取，内部逻辑解析注入。recommend 仅留 `query/top_n/stream/session_id`。
- **F. SSE 事件整理**：规范推理工具调用链事件结构（见 API 文档 §推荐），前端可直接渲染推理过程。

### 阶段 3 · 部署落地
- 构建 multi-arch 镜像 → 推私有仓库 → openEuler 上 `docker compose` 验证 → K8S `kubectl apply` 验证 → 联通三个外部接口 → 冒烟测试（登录/设偏好/推荐流式）。

### 阶段 4 · 可选增强
- **D. 持久化迁移 PostgreSQL**：解锁多副本水平扩展（替换 [storage.py](src/paper_service/storage.py) 的 SQLite 调用）。
- CI/CD：GitLab/Jenkins 构建 multi-arch 镜像 + 自动部署。
- 监控：`prometheus-fastapi-instrumentator` 已在依赖中，接入 Prometheus/Grafana。

---

## 八、冒烟测试（部署后必做）

```bash
B=http://paper.example.com   # 或 127.0.0.1:8001
curl -s $B/health                              # 1) 健康
TOK=$(curl -s -X POST $B/api/v1/auth/login -H "Content-Type: application/json" \
  -d '{"username":"x","password":"x"}' | jq -r .token)   # 2) 登录
curl -s $B/api/v1/users/me/personalization -H "Authorization: Bearer $TOK" | jq .  # 3) 偏好读取
curl -N $B/api/v1/recommend -H "Authorization: Bearer $TOK" \
  -H "Content-Type: application/json" -d '{"query":"智能体在土木工程中的应用","stream":true}'  # 4) 推荐流式
```
四步全通即部署成功。
