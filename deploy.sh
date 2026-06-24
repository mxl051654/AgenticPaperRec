#!/usr/bin/env bash
# ── 个性化论文推荐服务 · 一键部署（离线 tar 镜像 + docker run）──
#
# 用法（需 docker 权限；不在 docker 组则 sudo）:
#   sudo ./deploy.sh load      # 导入镜像 tar（首次/离线部署必做）
#   sudo ./deploy.sh up        # 启动容器（后台）
#   sudo ./deploy.sh down      # 停止并移除容器
#   sudo ./deploy.sh restart   # 重启
#   sudo ./deploy.sh status    # 查看状态
#   sudo ./deploy.sh logs      # 查看日志
#   sudo ./deploy.sh build     # 重新构建并导出 tar（需源码+网络）
#
# 前置: 已装 docker；镜像 tar（paper-service-2.0.tar）与本脚本同目录。
# 配置: 同目录有 .env（从 .env.example 复制并填 LLM/检索地址）。
# 不依赖 docker compose plugin（纯 docker run，离线环境友好）。

set -euo pipefail
cd "$(dirname "$0")"

IMAGE="paper-service:2.0"
TAR="paper-service-2.0.tar"
NAME="paper-service"
VOLUME="paper-service-data"   # docker volume：持久化 SQLite

need_env() {
  if [ ! -f .env ]; then
    echo "❌ 缺少 .env：请 cp .env.example .env 并填写 LLM/检索地址"
    exit 1
  fi
}

case "${1:-}" in
  load)
    if [ ! -f "$TAR" ]; then echo "❌ 找不到镜像 tar: $TAR"; exit 1; fi
    echo "▶ 导入镜像 $TAR ..."
    docker load -i "$TAR"
    echo "✅ 已导入 $IMAGE"
    ;;
  build)
    echo "▶ 构建镜像 $IMAGE ..."
    docker build -f deploy/Dockerfile -t "$IMAGE" .
    echo "✅ 构建完成；导出 tar: $TAR"
    docker save -o "$TAR" "$IMAGE"
    echo "✅ 已导出 $TAR（可拷贝到部署机，sudo ./deploy.sh load）"
    ;;
  up)
    need_env
    # 两个 API key 必须由【系统环境变量】提供（不写入 .env，避免密钥落盘）。
    # 用 sudo 时需 -E 保留环境：sudo -E ./deploy.sh up
    for k in PAPER_LLM_API_KEY PAPER_SEARCH_API_KEY; do
      if [ -z "${!k:-}" ]; then
        echo "❌ 缺少系统环境变量 $k（密钥不入 .env，请先：export $k=<key>，再 sudo -E ./deploy.sh up）"
        exit 1
      fi
    done
    # 对外端口从 .env 读（PAPER_SERVICE_PORT，默认 8001）
    PORT=$(grep -E "^PAPER_SERVICE_PORT=" .env | tail -1 | cut -d= -f2 | tr -d '[:space:]')
    PORT=${PORT:-8001}
    docker rm -f "$NAME" 2>/dev/null || true
    echo "▶ 启动容器 $NAME（对外端口 $PORT）..."
    # --env-file .env 注入非密钥配置；-e 透传宿主系统环境变量里的两个 key 到容器
    docker run -d --name "$NAME" --restart unless-stopped \
      -p ${PORT}:${PORT} \
      --env-file .env \
      -e PAPER_SERVICE_DATA_DIR=/data \
      -e PAPER_LLM_API_KEY -e PAPER_SEARCH_API_KEY \
      -v "$VOLUME":/data \
      "$IMAGE"
    echo "✅ 已启动；约 5s 后：curl http://localhost:${PORT}/health"
    ;;
  down)    docker rm -f "$NAME" >/dev/null && echo "✅ 已停止并移除 $NAME" ;;
  restart) docker restart "$NAME" >/dev/null && echo "✅ 已重启" ;;
  status)  docker ps -a --filter "name=^$NAME$" --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}' ;;
  logs)    docker logs -f --tail "${2:-100}" "$NAME" ;;
  *) echo "用法: $0 {load|build|up|down|restart|status|logs}"; exit 1 ;;
esac
