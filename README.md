# Elder Care Review API

养老院监控告警的二次复核服务。项目接收告警图片或短视频，调用视觉语言模型输出结构化证据和复核结论，支持跌倒与翻越护栏复核。

## 公开内容

仓库保留了最近的复核逻辑、围栏辅助定位、发布脚本、回放脚本和单元测试。生产视频、抓拍图、告警导出、模型权重、访问密钥和内部部署信息均未提交。

## 最近改动

- 跌倒复核把倒地、坐地和低位撑地的姿态判断与跌倒过程区分开。
- 围栏复核统一胸部或肩部明显越过栏杆外缘，以及大腿搭顶杆或骑跨的判定口径。
- 低沿支撑、单脚悬空和身体前倾本身不会单独触发翻越护栏告警。
- 辅助复核失败时保留基础判定，避免用不完整证据撤销告警。

## 运行要求

- Python 3.11 或更新版本
- 一个兼容 OpenAI 风格视觉接口的 Qwen3-VL-8B 服务
- FFmpeg 或 PyAV 能够读取 H.264 MP4

安装依赖

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

准备本地 API Key

```bash
cp review-api/api-key.example review-api/api-key
```

把 `review-api/api-key` 改成仅保存在本机的随机字符串。该文件已被 Git 忽略。

启动复核 API

```bash
REVIEW_MODEL_URL=http://127.0.0.1:8008 review-api/serve-api.sh 127.0.0.1
```

服务默认监听 8010，健康检查需要 Bearer API Key。

```bash
curl -H "Authorization: Bearer YOUR_LOCAL_KEY" http://127.0.0.1:8010/health
```

## 接口

`POST /v1/analyze` 接收 multipart 表单。视频字段使用 `video`，功能字段使用 `functions=["fall"]` 或 `functions=["fence_climb"]`。

`POST /review` 接收包含告警编号、抓拍图和视频的 JSON 请求，返回每条告警的 `passed` 和 `reason`。

## 配置

- `REVIEW_MODEL_URL` 设置视觉模型服务地址
- `REVIEW_HOST` 设置发布脚本检查的 API 监听地址
- `REVIEW_PORT` 设置发布脚本检查的 API 端口
- `REVIEW_MODEL` 设置健康检查时期待的模型名称
- `REVIEW_API_URL` 设置线上回放地址
- `REVIEW_CANDIDATE_URL` 设置隔离候选服务地址

## 测试

在安装依赖后运行

```bash
python -m unittest review-api/test_fence_regions.py -v
```

`ops/verify_fence.py` 只读取本地归档并调用复核服务，不会写回告警平台。

## 许可

本项目使用 PolyForm Noncommercial License 1.0.0。允许个人研究、实验、测试以及符合许可定义的非商业组织使用，商业使用需要版权方另行授权。完整条款见 [LICENSE](LICENSE)。
