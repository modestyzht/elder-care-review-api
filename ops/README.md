# 4090 复核接口运维说明

本目录包含复核 API 的启动、发布和本地回放脚本。公开仓库不包含生产服务器地址、登录凭据、媒体文件或模型权重。部署时请通过环境变量提供本机配置。

## 启动

```bash
REVIEW_MODEL_URL=http://127.0.0.1:8008 review-api/serve-api.sh 127.0.0.1
```

## 发布脚本

`release_8010.py` 在切换前会检查源代码、现有监听进程、活动连接和健康状态。启动失败会尝试恢复切换前版本。

```bash
REVIEW_HOST=127.0.0.1 \
REVIEW_PORT=8010 \
REVIEW_MODEL=Qwen3-VL-8B-Instruct-FP8 \
python ops/release_8010.py SOURCE_TAG TARGET_TAG --apply
```

首次执行时去掉 `--apply`，只做检查。

## 回放脚本

`verify_fence.py` 只读取本地事件归档并调用复核接口，不连接告警平台，也不写回告警状态。

```bash
REVIEW_API_URL=http://127.0.0.1:8010 \
python ops/verify_fence.py PATH_TO_ARCHIVE --live --ids 1455 1460
```

隔离候选服务可以用 `REVIEW_CANDIDATE_URL` 指定，例如 `http://127.0.0.1:18011`。

媒体归档和 API Key 应放在仓库外，并使用 `review-api/api-key` 作为本机密钥文件。仓库忽略视频、图片、日志、JSON 输出和本地报告。
