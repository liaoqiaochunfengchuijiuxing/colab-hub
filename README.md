# ⚡ Colab Hub

**Colab Hub** 是一个面向 Google Colab GPU 运行时的统一总控网关、并发模型下载中心、Google Drive 持久化资产层与 Streamable HTTP **MCP** 服务器。

> 公开仓库零私有配置：仓库内不包含任何个人域名、IP、Cookie 或密码；全部用户偏好、网络凭证与生成作品均持久化在您自己的 **Google Drive** 中。

---

## 核心特性

- **双入口统一网关**
  - **Web 控制台** (`https://<your-domain>/`)：暗色工作台，集中管理 GPU 服务启停、模型并发下载、默认下载清单与云盘作品库。
  - **Streamable HTTP MCP 入口** (`https://<your-domain>/mcp`)：通过 `Authorization: Bearer <token>` 鉴权，直接对接 Claude / Cursor / Antigravity 等 MCP 客户端（支持生图、视频生成、服务编排、下载与作品检索）。
- **双通道防限速网络**
  - **Cloudflare Named Tunnel (`--protocol http2`)**：纯 TCP 443 绕过 Colab 出站 UDP 限速，保障无损 PNG 原图与高清 MP4 视频流畅直出。
  - **Tailscale 内网直连**：内网免密管理与安全兜底。
- **一期内置服务（按需启动 + 显存自动仲裁）**
  - **Qwen-Image-2.1 生图工作台** (`/app/qwen-image-21/`)：文生图、多图参考编辑（最多 10 张）、原生透明 RGBA，**100% 无损 PNG**。
  - **MiniMax H3 视频工作台** (`/app/minimax-h3/`)：768p 24fps 原生音视频生成，完整支持 `h3-t2v` / `h3-fl2v` / `h3-r2v` / `h3-lipsync` 与原生 ComfyUI 调试入口。
  - 每个子服务运行在独立 `uv venv --system-site-packages` 虚拟环境中（复用 Colab 原生 CUDA PyTorch），启动重型服务时自动 LRU 卸载冲突的空闲服务释放显存。
- **并发资源/模型下载中心**
  - 支持 HuggingFace 32 线程 Range 分片并发下载、`hf_transfer` / `hf_xet` 仓库快照、`aria2c` 直链与云盘私有模型拉取。
  - 默认启动预下载清单为 **`["qwen-image-21"]`**；可在 Web 控制台或通过 MCP 随时调整默认预下载清单并持久化至 Google Drive `colab_hub/config/hub.yaml`。
- **多卡 Colab 一行启动（无冲突自动编排）**
  - 当同时申请多台 Colab GPU 并挂载同一个 Google Drive 时，所有节点均可执行同一行启动命令：
    - 通过 Drive 心跳自动分配节点 ID：`main` → `gpu2` → `gpu3`
    - 自动生成互不冲突的二级节点域名（复用 Drive 中的 Cloudflare `cert.pem` 自动创建隧道与一级泛域名子域如 `colab2.<domain>`，免二次登录）与独立 Tailscale 状态文件
    - 作品元数据采用按节点分片的追加日志（`meta/assets_<node_id>.jsonl`），零锁冲突，在任意节点控制台顶部均可一键切换多卡并浏览全部云盘作品。

---

## 快速开始

### 1. Google Drive 个人配置（首次）

在 Google Drive 中创建 `MyDrive/colab_hub/config/hub.yaml`（可参考仓库内 [`config.example.yaml`](config.example.yaml)）：

```yaml
network:
  cf_base_domain: "example.com"          # 您的 Cloudflare 托管根域名
  cf_subdomain_prefix: "colab"           # 主节点 colab.example.com，多卡自动 colab2.example.com ...
  cf_primary_tunnel_name: "colab-main"
  ts_primary_hostname: "colab-node"

downloads:
  default_packages:
    - qwen-image-21                      # 默认仅预下载 Qwen-Image-2.1，其余按需下载
```

> 若此前已使用过 `MyDrive/tailscale_colab/cloudflared/`，Colab Hub 会自动读取其中的 `cert.pem`、`access_token.txt` 与已有域名元数据，无需重复配置。

### 2. 一行代码启动（单卡 / 多卡通用）

在 Google Colab 笔记本中挂载 Google Drive 后运行一行命令：

```python
from google.colab import drive; drive.mount('/content/drive')
!COLAB_HUB_REPO="https://github.com/<YOUR_USER>/colab-hub.git" bash -c 'curl -fsSL https://raw.githubusercontent.com/<YOUR_USER>/colab-hub/main/scripts/boot.sh | bash'
```

或者直接打开仓库内的 [`notebooks/Colab_Hub_Launcher.ipynb`](notebooks/Colab_Hub_Launcher.ipynb) 一键运行。

#### 常用启动参数

```bash
# 指定节点名或自定义域名（默认 --node auto 自动编排）
!python /content/colab-hub/scripts/launch.py --node gpu2 --cf-domain colab2.example.com

# 跳过默认模型预下载（例如临时只要跑 MiniMax H3）
!python /content/colab-hub/scripts/launch.py --no-prefetch

# 启动同时自动拉起指定服务（默认全部按需启动）
!python /content/colab-hub/scripts/launch.py --autostart qwen-image-21
```

---

## MCP 客户端接入

在任意支持 Streamable HTTP MCP 的客户端中添加：

```json
{
  "mcpServers": {
    "colab-hub": {
      "url": "https://<your-domain>/mcp",
      "headers": {
        "Authorization": "Bearer <YOUR_DRIVE_ACCESS_TOKEN>"
      }
    }
  }
}
```

### 已暴露的 MCP 工具

| 工具名 | 说明 |
|---|---|
| `hub_status` | 查看当前节点 GPU 显存、NVMe 磁盘、云盘同步状态、运行中服务与下载队列 |
| `hub_nodes` | 查看共享同一云盘的所有在线 GPU 集群节点 |
| `hub_apps` | 列表、按需启动（含显存仲裁）、停止、重启、查看子服务日志 |
| `hub_downloads` | 查看模型包状态、按需启动并发下载、自定义 HF/URL/Drive 下载、修改默认下载清单、清理本地缓存 |
| `hub_assets` | 跨 GPU 检索云盘作品库并获取直链 |
| `qwen_image_generate` / `qwen_image_job` | 调用 Qwen-Image-2.1 文生图 / 多图编辑 / 原生透明图（自动拉起服务并入云盘） |
| `h3_video_submit` / `h3_video_job` | 提交并查询 MiniMax H3 视频任务（`h3-t2v` / `h3-fl2v` / `h3-r2v` / `h3-lipsync`） |

---

## Google Drive 目录结构

```text
MyDrive/
├── tailscale_colab/              # 网络持久态与访问密码（与 colab-runtime 兼容复用）
│   ├── access_token.txt
│   ├── tailscaled.state          # 主节点状态；多卡自动创建 tailscaled-gpu2.state ...
│   └── cloudflared/              # cert.pem + 各节点 Tunnel 凭据与元数据
└── colab_hub/
    ├── config/
    │   ├── hub.yaml              # 个人配置与默认下载清单
    │   ├── models.yaml           # 可选：自定义扩展模型包
    │   └── apps.yaml             # 可选：自定义扩展子应用
    ├── models/                   # 可选：私有 LoRA/权重源目录
    ├── outputs/                  # 全量无损作品按 <app>/<YYYY-MM>/ 自动原子归档
    └── meta/
        ├── nodes/<node_id>.json  # 多卡节点心跳
        └── assets_<node_id>.jsonl # 按节点分片的无锁作品元数据日志
```

---

## 本地开发与测试

```bash
pip install -e ".[dev]"
pytest -v
```

## License

MIT
