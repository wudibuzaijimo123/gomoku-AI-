# 天元智弈 · AlphaZero + UCB 五子棋 AI

- **在线试玩（GitHub Pages）**：https://wudibuzaijimo123.github.io/gomoku-AI-/
- **开源仓库**：https://github.com/wudibuzaijimo123/gomoku-AI-

基于 **AlphaGo (SL + RL) + AlphaZero (MCTS-PUCT / UCB) + KataGo (Global SE Pooling + Auxiliary Heads + EMA + FPU Reduction)** 架构的 15×15 五子棋 AI。当前线上为 **V2 冠军模型 `GomokuMasterNet-AZ-v2`**，支持 **RIF 职业黑先禁手**、**26 种标准开局 & 经典民间阵法**、**VCT/VCF 攻防算杀**、**浏览器万级 UCB 后台预推演**与**浅色/深色主题切换**。

## 相关分支

- **`main`**：GitHub Pages 五子棋网页版（当前所在分支）。
- **`douyin-interest-card`**：抖音兴趣卡（个人页作品）工程源码，位于分支下 `gomoku-interest-card/` 目录，含卡面/落地页、V2 内嵌权重与抖音 Feed 配置；不参与 GitHub Pages 部署。

```bash
git switch douyin-interest-card
```

**## 当前线上模型（V2）

| 项目 | V2（线上） | V1（上一代） |
|---|---:|---:|
| 模型名 | `GomokuMasterNet-AZ-v2` | `GomokuNanoNet-AZ-v1` |
| 推理参数量（折叠 BN、去掉辅助头） | **154,826** | 45,986 |
| Float16 权重 | **302.4 KB**（`models/gomoku_az_v1.bin`） | 89.8 KB |
| 网络结构 | 64 通道 / 104 中间通道 / SE 24 / 7 个 5×5 深度可分离残差块，感受野 33×33 | 40 通道 / 56 / SE 16 / 5 块 |
| 训练盘面数 | **476,330 盘面 × 8 D4 = 3,810,640** | 209,739 盘面 × 8 D4 = 1,677,912 |
| 监督验证集 Top-1 | 54.83% | 53.18% |
| 最终对强启发式基准 | 97.5%（40 局，240 UCB） | 97.5%~100%（40 局） |
| **V2 vs V1 配对 Arena** | **66.7%（60 局，140 UCB）** | — |

> 说明：`models/gomoku_az_v1.bin` 只是历史兼容文件名，当前内容为 V2 权重；以 `models/gomoku_az_meta.json` 中的 `"model_name": "GomokuMasterNet-AZ-v2"` 为准。

### V2 训练流程

1. **数据集构建**（`training/build_dataset_v2.py` → `training/processed_v2/`）
   - 下载约 25.6 万局公开棋谱，重放筛选出 **476,330 个盘面**：
     - Gomocup 2024/2025 世界 AI 锦标赛（Freestyle15_1/2、Standard、Renju）：**222,698** 盘面
     - RIF RenjuNet 国际连珠官方棋谱库（26 种标准开局尽量均衡）：**218,625** 盘面
     - GomokuParty 人类排位实战：**35,007** 盘面
   - 8 倍 D4 对称增强（旋转/镜像）= **3,810,640** 有效局面；15,000 盘面做验证集。
2. **阶段 1：监督学习冷启动**（`training/train_v2_pro.py`，RTX 4060）
   - 20 epoch、batch 512、AdamW + 余弦退火、AMP 混合精度，训练后期使用 EMA 权重。
   - 损失 = Policy 交叉熵 + 1.25×Value MSE + 0.25×对手下一手辅助头 + 0.20×终局归属辅助头。
3. **阶段 2：AlphaZero 自对弈强化（Gen1 → Gen4）**
   - 每代用 C++17 OpenMP 16 线程引擎 `training/mcts_selfplay.exe` 自对弈 **160 局**（180 次完整 / 44 次快速 UCB 模拟）。
   - 回放池保留最近 5 代数据，GPU 上微调 5 epoch（MCTS 策略/价值目标 + 0.5×监督锚定防遗忘）。
   - 每代与当前最佳模型打 40 局 Arena + 40 局强启发式基准，胜率达标才晋级。
4. **阶段 3：验收与部署**
   - 最佳权重导出 Float32/Float16，与 V1 冠军打 **60 局配对 Arena**：**V2 胜率 66.7%**。
   - 对强启发式基准 **97.5%**；PyTorch / C++ / 浏览器 JS 三端一致性校验通过（F16 输出差 0）。

| 代数 | 阶段 | 累计自对弈 | 对上一代 Arena | 对强启发式 | 验证 Top-1 | 结果 |
|---|---|---:|---:|---:|---:|---|
| Gen 0 | V2 监督 + 辅助头 + EMA | 0 | — | 92.5% | 54.83% | 基线 |
| Gen 1 | V2 RL 自对弈 | 160 | 50.0% | 95.0% | 53.83% | 晋级 |
| Gen 2 | V2 RL 自对弈 | 320 | 52.5% | 100.0% | 53.13% | 晋级 |
| Gen 3 | V2 RL 自对弈 | 480 | 52.5% | 100.0% | 52.91% | 晋级（最终冠军） |
| Gen 4 | V2 RL 自对弈 | 640 | 45.0% | 100.0% | 53.05% | 保留 Gen 3 |

## 核心亮点

- **轻量但更强**：V2 仅 **154,826 参数 / 302.4 KB FP16**，零依赖纯 JS/Worker 即可在浏览器运行完整神经网络 MCTS-UCB 搜索。
- **围棋同款胜率预测**：右栏顶部实时显示「你的预测胜率 vs AI 预测胜率」、逐手胜率曲线、后台预推演状态和 UCB 候选落点表（落点 / N / P / Q / U / 胜率）；棋盘默认保持干净，不铺满候选圈。
- **纯正 UCB (PUCT) 蒙特卡洛树搜索**：
  $$\text{UCB}(s,a) = Q_{\text{eff}}(s,a) + c_{\text{puct}}(N) \cdot P(s,a) \cdot \frac{\sqrt{N(s)}}{1 + N(s,a)}$$
  支持 KataGo FPU Reduction、动态 $c_{\text{puct}}$、子树复用、后台预推演、12 层 VCF / 深层 VCT 算杀。
- **三档难度**（网页端）：
  - **初级（入门棋童）**：360 次 UCB 模拟 + 温度探索采样。
  - **中级（阵法棋手）**：4,000 次 UCB 模拟 + 经典开局变化 + 5 层 VCF。
  - **高级（AlphaZero 宗师）**：15,000 次 UCB 模拟 + 预推演 + 12 层 VCF / VCT，默认难度。
- **规则与阵法**：
  - 默认 **RIF 职业黑先禁手**（三三 / 四四 / 长连），可切换无禁手自由规则；支持三手交换与明示禁手点。
  - **AI 自弈平衡**：AI vs AI 每局从 26 种标准开局随机取三手，并模拟 RIF 三手交换（50% 概率交换黑白），前 14 手有 42% 概率从前 3 候选中探索；仅禁手规则本身不会消除黑棋先手优势，加入随机开局/交换/探索后对局不再总是固定黑胜。
  - **棋盘切换**：底部“手数”右侧“棋盘 15×15 / 11×11”按钮，一键在 **15×15 职业棋盘（RIF，默认）** 与 **11×11 休闲棋盘（无禁手、A–K/1–11 坐标、四星位，可用来复刻猫猫棋等 11 路对局并调用 AI 支招）** 之间切换；11×11 下 AI 仍使用 V2 搜索与算杀（纯 JS 引擎）。
  - 26 种官方开局（直指 13 + 斜指 13）与 14 种经典民间阵法（八卦阵、梅花阵、利剑阵、花月/浦月必胜变、一字长蛇阵、燕阵等），支持 8 种 D4 对称实时识别与一键摆阵。
- **界面与交互**：
  - 默认**白色/浅色主题**，右上角按钮一键切换浅色 / 深色并记住选择；胜率曲线随主题自适应。
  - 右上角音效开关 + **0–100% 音量滑块**，落子声为内嵌 WAV（HTMLAudio 主路径 + WebAudio 兜底），设置自动保存。
  - 手机端锁定双击/捏合缩放，避免快速落子时页面被浏览器放大。
  - 模型改为**异步加载二进制权重**（手机端跳过 576 KB 开局库预加载），页面先渲染棋盘并显示加载进度，弱网/微信内置浏览器不再长时间白屏卡住。
  - AI 支招（固定高级宗师搜索）、AI 自弈（随机开局 + 三手交换模拟）、悔棋、手数显示、选点热图（默认关闭）。

## 快速开玩

- **一键启动（推荐，自动打开浏览器 + 输出可点击地址）**：双击 `start_web.bat`，或在目录内执行：
  ```powershell
  cd /d "E://抖音游戏//五子棋"
  python serve_game.py
  ```
  会自动打开并打印 `http://127.0.0.1:8088/index.html`（端口被占用会自动换下一个），Ctrl+左键也能直接点开。
- 直接双击打开 `index.html` 也可离线畅玩（权重通过本地 `models/` 异步加载）。
- 或使用 Python 原生静态服务器（**纯浏览器 JS 引擎**，不会自动弹浏览器）：
  ```powershell
  cd /d "E://抖音游戏//五子棋"
  python -m http.server 8088 --bind 127.0.0.1
  ```
  保持该窗口运行，终端会输出可直接 Ctrl+左键 点击的地址：`http://127.0.0.1:8088/`。
- 想用**本地 C++ 16 线程加速引擎**（比浏览器 JS 快很多）：
  ```powershell
  cd /d "E://抖音游戏//五子棋"
  "training\.venv\Scripts\python.exe" launch_game.py
  ```
  会自动打开 `http://127.0.0.1:18555/index.html`；也可以直接双击 `开始游戏_天元智弈.bat`。不要关闭黑窗口。

## 目录与关键文件

```text
index.html / style.css / js/app.js      # 界面、主题、音量、对局交互
js/nn_inference.js                      # 纯 JS GMK1 权重推理（自适应任意通道/块数）
js/mcts_ucb.js                          # 浏览器 MCTS-PUCT (UCB) + VCF/VCT + 预推演
js/ai_worker.js                         # Web Worker 后台搜索
js/openings.js / js/renju_rules.js      # 26 开局与阵法识别 / RIF 禁手规则
js/audio.js                             # 落子音效（WAV + WebAudio，音量可调）
models/gomoku_az_v1.bin                 # 当前 V2 Float16 权重（302.4 KB）
models/gomoku_az_v1_weights.js          # 同一权重的 Base64 零 CORS 包装
models/gomoku_az_meta.json / .js        # 模型元数据（当前 model_name 为 v2）
training/model.py                       # GomokuNanoNet 通用网络结构 + BN 折叠导出
training/build_dataset_v2.py            # V2 数据集构建（476K 盘面）
training/train_v2_pro.py                # V2 完整 SL + RL 训练流水线
training/resume_v2.py                   # 从 Gen1 断点续训 Gen2→Gen4 + 最终对决
training/mcts_selfplay.cpp              # C++17 OpenMP 自对弈与 Arena 引擎
training/gomoku_pro_engine.cpp          # 本地 C++ 推理服务引擎
```

## PyCharm / Windows GPU 复现与继续训练

1. **绑定虚拟环境**：在 PyCharm `File → Settings → Python Interpreter → Add Existing` 选择：
   ```text
   e:\抖音游戏\五子棋\training\.venv\Scripts\python.exe
   ```
2. **重新编译 C++17 OpenMP 16 线程自对弈引擎**（如修改了 cpp）：
   ```powershell
   g++ -O3 -mavx2 -mfma -fopenmp -std=c++17 training/mcts_selfplay.cpp -o training/mcts_selfplay.exe
   ```
3. **重建 V2 数据集**（首次需先运行 `training/fetch_datasets.py` 下载棋谱）：
   ```powershell
   .\training\.venv\Scripts\python.exe training\build_dataset_v2.py
   ```
4. **运行 V2 完整训练流水线**（RTX 4060 约 25–30 分钟；会占用约 1.3 GB 文件缓存 + 1–2 GB 内存，属正常）：
   ```powershell
   .\training\.venv\Scripts\python.exe training\train_v2_pro.py
   ```
   若在 Gen1 后中断，可用 `training\resume_v2.py` 从 `checkpoints_v2\best_gen1.pt` 续跑 Gen2→Gen4，并把候选权重与元数据写到 `training\checkpoints_v2\`（不直接覆盖线上 `models/`）。
5. **训练完成后**：先看 `V2 vs V1` 对决胜率，确认强于当前线上版本，再把 `training\checkpoints_v2\champion_v2_f16.bin` 导出到 `models/`、同步 `gomoku_az_v1_weights.js` 与 `gomoku_az_meta.json/.js`，最后推送触发 GitHub Pages 自动部署。

> 说明：网页端只做推理，不会把在线对局自动加入训练集；若要吸收真人对局，需先采集/导出棋谱，再离线混合微调并通过 Arena 晋级后重新部署。
