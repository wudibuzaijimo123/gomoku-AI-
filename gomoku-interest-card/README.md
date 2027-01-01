# 天元智弈五子棋 · 抖音兴趣卡

> 本目录位于主仓库 `gomoku-AI-` 的 **`douyin-interest-card`** 分支下，存放抖音兴趣卡（个人页作品）工程源码。
> `main` 分支保持原 GitHub Pages 五子棋网页版不变。

- 项目名称：天元智弈五子棋（卡面标题：天元智弈（五子棋））
- 抖音项目 ID：`card_7725860850543987496_ext`
- 形态：沉浸式玩法卡面（opencard）+ 完整对弈落地页（Taro / React）

## 功能

- **卡面**：直接点击落子，AI 应手，显示胜率、胜负结果；内置 V2 神经网络权重。
- **落地页**：
  - 15×15 职业棋盘（默认 RIF 黑先禁手）与 11×11 休闲棋盘切换；
  - 26 种标准开局与经典阵法识别；
  - AI 三档难度（初级 / 中级 / 高级）、AI 支招、AI 自弈；
  - 实时预测胜率、UCB 候选表、选点热图、手数显示；
  - 深浅主题切换、落子音效与可调音量、背景乐曲切换。
- **本地模型**：内嵌 `GomokuMasterNet-AZ-v2` **154,826 参数 / 302.4 KB FP16（GMK1）**，
  与 `main` 分支 `models/gomoku_az_v1.bin` 的 SHA256 完全一致；浏览器本地推理，不调用云端 LLM。
- **背景乐曲**：默认《春娇与志明》，可选《我走后》《棋魂》《泡沫 (Swang Remix)》《海阔天空》《晴天》与“关”。
  乐曲文件托管在抖音素材 CDN，地址写在 `src/assets/manifest.json`。

> ⚠️ 背景乐曲为演示所配的版权歌曲版本，**公开发布前请替换为平台曲库、无版权或已获授权音乐**，
> 以免触发版权审核或侵权风险。

## 目录结构

```text
opencard/src/                # 卡面（Lynx/OpenCard）
  pages/index/index.tsx      # 卡面交互与五子棋逻辑
  lib/gomoku-v2-weights.ts   # 内嵌 V2 模型权重（Base64 GMK1）
src/                         # 落地页（Taro + React）
  pages/index/index.tsx      # 对弈页与音频/主题/胜率逻辑
  assets/manifest.json       # 音频、图标等资源清单
  lib/gomoku-v2-weights.ts   # 内嵌 V2 模型权重
  lib/gomoku-engine.ts       # 棋盘/搜索/RIF 禁手引擎
feed/feed-card.json          # 抖音 Feed 卡配置（AppID、Feed 背景乐等）
config/                      # CLI 工程配置
package.json / pnpm-lock.yaml
DESIGN.md                    # 界面设计说明
```

以下本地调试产物未纳入本分支：`.agents/`、`.tmp/`、`.dycard/`、`.artifacts/`、`node_modules/`、`card-preview-qr.png`。

## 开发与预览

需要 `interest-card-cli` 与抖音创作者中心登录态（每个账号需自行扫码授权）：

```bash
cd gomoku-interest-card
interest-card-cli status --json      # 查看与沙箱的同步状态
interest-card-cli push --json        # 同步本地改动到沙箱
interest-card-cli verify --full      # 全量构建校验
interest-card-cli preview            # 生成真机预览二维码
```

首次发布需在抖音创作者中心网页完成一键确认；发布配置（名称、简介、图标、可见范围、场景）以创作者中心为准。

## 分支切换

```bash
git switch douyin-interest-card
# 工程位于仓库根目录下的 gomoku-interest-card/
```
