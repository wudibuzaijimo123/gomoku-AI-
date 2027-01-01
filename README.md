# 天元智弈 · AlphaZero + UCB 轻量五子棋 AI

- **在线试玩（GitHub Pages）**：https://wudibuzaijimo123.github.io/gomoku-AI-/
- **开源仓库**：https://github.com/wudibuzaijimo123/gomoku-AI-

基于 **AlphaGo (SL + RL) + AlphaZero (MCTS-PUCT / UCB) + KataGo (Global SE Pooling + Auxiliary Heads + Playout Cap Randomization + FPU Reduction)** 架构训练的超轻量级 15×15 五子棋 AI，支持**官方 RIF 职业黑先禁手**、**26 种标准开局 & 经典民间阵法**、**VCT/VCF 攻防算杀**与**浏览器万级 UCB 后台预推演**。

## 核心亮点

- **超小参数量**：`GomokuNanoNet` 折叠 BN 后仅约 **4.6 万参数（Float16 权重仅 ~92 KB）**，零依赖纯 JS/Worker 即可在浏览器中实时跑数百次神经网络 MCTS-UCB 搜索。
- **全阵法与真实大师棋谱吸收**：
  - **Gomocup 2024 & 2025** 世界冠军 AI 锦标赛 15×15 实战棋谱（RAPFI / AlphaGomoku / Embryo 等）
  - **RIF RenjuNet** 国际连珠联合会官方大赛棋谱（覆盖全部 **26 种标准开局**均衡采样）
  - **GomokuParty** 人类排位实战棋谱
  - 全部 **26 种官方开局**（直指 13 局 + 斜指 13 局）与经典民间阵法（**八卦阵、梅花阵、利剑阵、花月/浦月必胜谱、一字长蛇阵、燕阵**），支持 **8 种对称（D4）实时识别与一键摆阵**。
- **纯正 UCB (PUCT) 蒙特卡洛树搜索**：
  $$\text{UCB}(s,a) = Q_{\text{eff}}(s,a) + c_{\text{puct}}(N) \cdot P(s,a) \cdot \frac{\sqrt{N(s)}}{1 + N(s,a)}$$
  界面内置实时 **UCB 搜索热力图**、**候选落点 $(N, P, Q, U, \text{胜率})$ 监控表**、**AI 支招**与 **AI 自弈观战**。
- **三档精准分级难度**：
  - **初级（入门棋童）**：24 次 UCB 模拟 + 温度探索采样，适合新手体验。
  - **中级（阵法棋手）**：120 次 UCB 模拟 + 经典开局变化 + 4 层 VCF 检测。
  - **高级（AlphaZero 宗师）**：380 次深度 UCB 模拟 + KataGo FPU + 8 层 VCF 绝杀与解杀。

## 快速开玩

- 直接双击打开 `index.html` 即可离线畅玩（内置零 CORS 权重包）。
- 或在目录内启动本地静态服务器享受后台 Web Worker 并发体验：
  ```powershell
  python -m http.server 8088
  ```
  浏览器打开 `http://localhost:8088`。

## PyCharm / Windows GPU 复现与继续训练

1. **绑定虚拟环境**：在 PyCharm `File → Settings → Python Interpreter → Add Existing` 选择：
   ```text
   e:\抖音游戏\五子棋\training\.venv\Scripts\python.exe
   ```
2. **如需重新编译 C++17 OpenMP 16 线程自对弈引擎**：
   ```powershell
   g++ -O3 -mavx2 -mfma -fopenmp -std=c++17 training/mcts_selfplay.cpp -o training/mcts_selfplay.exe
   ```
3. **运行完整 AlphaGo SL → KataGo/AlphaZero UCB 自对弈训练流水线**：
   ```powershell
   .\training\.venv\Scripts\python.exe training\train_pipeline.py
   ```
   训练完成后会自动完成 **PyTorch / C++ / Browser JS 三端一致性校验**，并导出最新权重至 `models/` 目录。
