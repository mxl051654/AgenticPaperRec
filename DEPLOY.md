# 部署指南 · 个性化论文推荐服务

> 裸机部署（Python 直跑，**不含 Docker/K8S**）。服务依赖**外部 LLM API + 论文检索/全文 API**，自身无状态计算 + SQLite。
> 接口契约见 [docs/API_v2.md](docs/API_v2.md)；交接 PDF 见 `docs/个性化论文推荐接口交接文档_v2.pdf`。

---

## 0 · 前置条件

| 项 | 要求 |
|---|---|
| 操作系统 | Linux（openEuler 24.03 LTS SP3 / Ubuntu / CentOS 均可） |
| Python | **3.10+**（开发用 3.11） |
| 网络 | 可达外部 LLM API、论文检索/全文 API 三个端点 |
| 权限 | 普通用户即可（无需 root，除非装系统包） |
| 资源 | CPU 即可，~1GB 内存；**无需 GPU**（LLM 在外部） |

---

## 1 · 获取代码

```bash
# 假设代码已放到 /opt/paper-service（路径任意）
git clone <repo-url> /opt/paper-service   # 或 scp 解压
cd /opt/paper-service
```

项目结构关键部分：
```
paper-service/
├── src/
│   ├── paper_service/        # 服务主体
│   └── miniagent/            # 本地 agent 框架
├── requirements.txt          # 依赖清单
├── .env.example              # 配置模板
├── scripts/service.sh        # 启动/停止脚本
└── data/  logs/              # 运行时生成（SQLite + 日志）
```

---

## 2 · 安装 Python 环境

### 方式 A · 系统自带 Python（openEuler 24.03 / Ubuntu 22.04+）

```bash
# openEuler 24.03 LTS SP3
sudo dnf install -y python3 python3-pip
python3 --version    # 确认 >= 3.10

# Ubuntu / Debian
sudo apt update && sudo apt install -y python3 python3-pip python3-venv
```

### 方式 B · 用 venv（推荐，隔离环境）

```bash
python3 -m venv .venv
source .venv/bin/activate
python --version     # 确认 >= 3.10
```

### 方式 C · 用 conda（已有 conda 环境）

```bash
conda create -n paper python=3.11 -y
conda activate paper
```

---

## 3 · 安装依赖

```bash
# 确保已激活目标 Python 环境（venv/conda），然后：
pip install -r requirements.txt
```

> `requirements.txt` 只列顶层依赖（fastapi/uvicorn/litellm/pydantic 等 + miniagent 框架依赖），**不含 vLLM/torch 等本地推理重包**——LLM 走外部 API。
> 国内网络慢可加镜像：`pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`

---

## 4 · 配置（连外部接口）

复制模板并填入真实的 LLM / 检索接口地址与密钥：

```bash
cp .env.example .env
vi .env
```

必填项（见 [.env.example](.env.example)）：
```ini
PAPER_LLM_API_BASE=http://<llm-host>:8000/v1     # 外部 LLM 的 OpenAI 兼容 base
PAPER_LLM_API_KEY=<llm-key>
PAPER_LLM_MODEL=openai/Qwen2.5-7B-Instruct        # litellm 前缀 openai/ 表 OpenAI 协议
PAPER_SEARCH_BASE_URL=http://hyret.sticloud.cn    # 论文检索/全文网关
PAPER_SEARCH_API_KEY=<search-key>
```

> 这些环境变量会**覆盖** `src/paper_service/config.yaml` 的同名默认值（见 [server.py](src/paper_service/server.py) 启动时的 env override），无需改代码。
> 检索模式 / rerank / 文献类型等**运行偏好**通过用户偏好接口（`PUT /personalization`）管理，不在此处配。

---

## 5 · 启动服务

```bash
# 后台启动（生产）
./scripts/service.sh serve

# 或前台启动（开发调试，日志直出终端）
./scripts/service.sh start
```

启动后验证：
```bash
./scripts/service.sh status                       # 查看运行状态
curl http://127.0.0.1:8001/health                 # 健康检查
# {"status":"healthy","version":"0.2.0","model":"openai/Qwen2.5-7B-Instruct",...}
```

### 进程管理
| 命令 | 作用 |
|---|---|
| `./scripts/service.sh serve` | 后台启动（nohup，写 PID + 日志） |
| `./scripts/service.sh start` | 前台启动 |
| `./scripts/service.sh stop` | 停止 |
| `./scripts/service.sh restart` | 重启（stop + serve） |
| `./scripts/service.sh status` | 查看状态 |
| `./scripts/service.sh logs` | tail 日志（`logs/paper_service_8001.log`） |

默认监听 `0.0.0.0:8001`（由 `.env` 的 `PAPER_SERVICE_HOST/PORT` 控制）。

---

## 6 · 冒烟测试

```bash
B=http://127.0.0.1:8001
# 1) 健康
curl -s $B/health
# 2) 注册/登录
curl -s -X POST $B/api/v1/auth/register -H "Content-Type: application/json" \
  -d '{"username":"alice","password":"secret123"}'
TOK=$(curl -s -X POST $B/api/v1/auth/login -H "Content-Type: application/json" \
  -d '{"username":"alice","password":"secret123"}' | jq -r .token)
# 3) 推荐流式（SSE）
curl -N $B/api/v1/recommend -H "Authorization: Bearer $TOK" \
  -H "Content-Type: application/json" \
  -d '{"query":"智能体在土木工程中的应用","stream":true}'
```
能收到 `session_start / status / thinking / tool_executing / tool_result / filtered_papers / done` 事件即部署成功。

---

## 7 · 开机自启（可选 · systemd）

`/etc/systemd/system/paper-service.service`：
```ini
[Unit]
Description=Paper Recommendation Service
After=network.target

[Service]
Type=simple
User=<your-user>
WorkingDirectory=/opt/paper-service
EnvironmentFile=/opt/paper-service/.env
ExecStart=/opt/paper-service/.venv/bin/python /opt/paper-service/src/paper_service/run.py --host 0.0.0.0 --port 8001
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now paper-service
sudo systemctl status paper-service
```

---

## 8 · 故障排查

| 现象 | 排查 |
|---|---|
| 启动失败 `Address already in use` | 端口占用：`lsof -i:8001` 或改 `.env` 的 `PAPER_SERVICE_PORT` |
| `502/超时` 调 LLM | 检查 `.env` 的 `PAPER_LLM_API_BASE/KEY`，`curl $PAPER_LLM_API_BASE/models` |
| 检索返回 0 / 报错 | 检查 `PAPER_SEARCH_BASE_URL/KEY`，看 `logs/` 是否有 API error |
| `SOCKS proxy ... socksio` | 出网代理问题：`unset all_proxy ALL_PROXY` 后重启（服务已剥离 SOCKS，仅网关需通） |
| 中文乱码（日志） | 设 `.env` 的 `TZ=Asia/Shanghai`，确保终端 UTF-8 |
| 报缺少某 Python 包 | `pip install <包名>`（miniagent 个别可选模块可能按需补装） |

日志位置：`logs/paper_service_8001.log`（含 search/tool_done/model_turn 等结构化日志）。

---

## 9 · 数据与备份

- SQLite 单文件：`data/paper_service.db`（用户/会话/消息/画像）
- 备份：`cp data/paper_service.db data/backup-$(date +%F).db`
- 迁移/升级：直接替换代码 + 重启；DB schema 由 `init_db()` 幂等创建
