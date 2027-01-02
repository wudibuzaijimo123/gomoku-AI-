/**
 * app.js - Main Interactive 15x15 Gomoku Studio + AlphaZero UCB Telemetry UI
 */
(function () {
  'use strict';

  const BSIZE = 15;
  const CELLS = 225;
  const STAR_POINTS = [
    [3, 3], [3, 11], [7, 7], [11, 3], [11, 11],
  ];

  // DOM Elements
  const canvas = document.getElementById('boardCanvas');
  const ctx = canvas.getContext('2d');
  const thinkingBanner = document.getElementById('thinkingBanner');
  const thinkingText = document.getElementById('thinkingText');
  const resultOverlay = document.getElementById('resultOverlay');
  const resultIcon = document.getElementById('resultIcon');
  const resultTitle = document.getElementById('resultTitle');
  const resultSub = document.getElementById('resultSub');

  const openingText = document.getElementById('openingText');
  const wrBlackTxt = document.getElementById('wrBlackTxt');
  const wrWhiteTxt = document.getElementById('wrWhiteTxt');
  const wrBlackBar = document.getElementById('wrBlackBar');
  const turnStatusTxt = document.getElementById('turnStatusTxt');

  const ucbSummary = document.getElementById('ucbSummary');
  const ucbTableBody = document.getElementById('ucbTableBody');
  const ucbWrColTitle = document.getElementById('ucbWrColTitle');
  const ponderStrip = document.getElementById('ponderStrip');
  const ponderText = document.getElementById('ponderText');
  const mySideLabel = document.getElementById('mySideLabel');
  const aiSideLabel = document.getElementById('aiSideLabel');
  const myWinRateBig = document.getElementById('myWinRateBig');
  const aiWinRateBig = document.getElementById('aiWinRateBig');
  const wrChartCanvas = document.getElementById('winrateChart');
  const wrChartCtx = wrChartCanvas ? wrChartCanvas.getContext('2d') : null;

  const statParams = document.getElementById('statParams');
  const statSize = document.getElementById('statSize');
  const statStates = document.getElementById('statStates');
  const statEngine = document.getElementById('statEngine');
  const modelSubtitle = document.getElementById('modelSubtitle');
  const boardLoading = document.getElementById('boardLoading');
  const boardLoadingText = document.getElementById('boardLoadingText');

  // Audio (guard: never let a missing/blocked audio.js break the board rendering)
  const NOOP_AUDIO = { muted: true, volume: 0, unlock() {}, setVolume() {}, playStone() {}, playWin() {}, playTick() {} };
  let audio = NOOP_AUDIO;
  try { if (window.GomokuAudio) audio = new window.GomokuAudio(); } catch (e) { audio = NOOP_AUDIO; }
  const SOUND_PREF_KEY = 'gomoku_sound_v1';
  try {
    const savedSound = JSON.parse(localStorage.getItem(SOUND_PREF_KEY) || 'null');
    if (savedSound && typeof savedSound.volume === 'number') audio.setVolume(savedSound.volume);
    if (savedSound && savedSound.muted) audio.muted = true;
  } catch (e) {}

  // Game State
  let board = new Uint8Array(CELLS);
  let history = []; // [{ cell, player }]
  let currentPlayer = 1; // 1=Black, 2=White
  let gameOver = false;
  let winLine = null;
  let difficulty = 'hard';
  let mode = 'human_black'; // 'human_black' | 'human_white' | 'ai_vs_ai'
  let renjuMode = true; // Official RIF Black forbidden moves (3-3, 4-4, overline) ON by default!
  let showForbiddenMarks = true; // true = show red '禁' & guard; false = Pro Referee (playing forbidden loses immediately!)
  let forbiddenMap = new Map();
  let forbiddenToast = '';
  let swap3Used = false;
  let showUCB = false; // Clean Kaya wood board by default (just like Go broadcasts!); toggle "选点热图" anytime!
  let showNums = false;
  let hoverCell = -1;
  let lastCandidates = [];
  let hintCell = -1;
  let blackWinRate = 0.5;
  let winRateHistory = [0.5]; // Move-by-move Black winrate curve for Go-style chart!
  let aiBusy = false;
  let searchSeq = 0;
  let ponderSeq = 0;
  let aiTimer = null;
  let localPonderTimer = null;

  // Offscreen cached Kaya wood board background
  let woodCache = null;
  let boardMetrics = { size: 720, pad: 44, step: 45.14, n: 15 };
  let boardN = 15;      // logical board size: 15 (pro) or 11 (casual)
  let boardOff = 0;     // internal 15x15 offset: 0 for 15, 2 for centered 11x11
  let woodCacheN = 15;

  function cellToXY(cell) {
    const r = ((cell / BSIZE) | 0) - boardOff;
    const c = (cell % BSIZE) - boardOff;
    return [boardMetrics.pad + c * boardMetrics.step, boardMetrics.pad + r * boardMetrics.step];
  }

  function displayAlg(cell) {
    const r = ((cell / BSIZE) | 0) - boardOff;
    const c = (cell % BSIZE) - boardOff;
    return String.fromCharCode(65 + c) + String(boardN - r);
  }

  function fillActiveBoard() {
    if (boardN === 15) {
      board.fill(0);
      return;
    }
    // 3 = wall (blocked cell): engine treats non-zero as unavailable and pattern evaluators ignore it as a stone
    board.fill(3);
    for (let r = boardOff; r < boardOff + boardN; r++) {
      for (let c = boardOff; c < boardOff + boardN; c++) board[r * BSIZE + c] = 0;
    }
  }

  // AI Engine Bridge (1st: Local Native C++17 16-Thread Pro Server /api/search; 2nd: Web Worker; 3rd: Local JS)
  let nativeEngine = { available: false, params: 0, threads: 0 };
  let worker = null;
  let localNet = null;
  let localMCTS = null;
  let engineReady = false;
  let pendingCallbacks = new Map();

  function detectNativeServer() {
    if (location.hostname !== '127.0.0.1' && location.hostname !== 'localhost') return;
    fetch('/api/status', { cache: 'no-store' })
      .then((r) => (r.ok ? r.json() : null))
      .then((info) => {
        if (info && info.native) {
          nativeEngine = { available: true, params: info.params || 0, threads: info.threads || 16 };
          statEngine.textContent = `🚀 C++ ${nativeEngine.threads}线程宗师引擎`;
        }
      })
      .catch(() => {});
  }

  function setBoardLoading(text, show) {
    if (!boardLoading) return;
    if (boardLoadingText && text) boardLoadingText.textContent = text;
    boardLoading.classList.toggle('hidden', !show);
  }

  function loadWeightsScriptAsync(onOk, onErr) {
    const s = document.createElement('script');
    s.src = 'models/gomoku_az_v1_weights.js?v=17';
    s.async = true;
    s.onload = () => {
      if (window.GOMOKU_MODEL_B64) onOk(window.GOMOKU_MODEL_B64);
      else onErr();
    };
    s.onerror = onErr;
    document.head.appendChild(s);
  }

  function initEngine() {
    detectNativeServer();
    const startWithPayload = (payload) => {
      if (window.__gomokuEngineBooted) return;
      window.__gomokuEngineBooted = true;
      bootWithPayload(Object.assign({}, payload, {
        masterBook: window.GOMOKU_MASTER_BOOK || null,
        rifBook: window.GOMOKU_RIF_BOOK || null,
      }));
    };
    const fail = (err) => {
      console.error('Model load failed:', err);
      statEngine.textContent = '模型加载失败';
      setBoardLoading('模型加载失败，请刷新重试', true);
    };

    // Optional opening book: only preload on desktop/fast screens so it never competes
    // with the 300 KB model download on phones.
    const isPhone = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) || window.innerWidth < 700;
    if (!window.GOMOKU_MASTER_BOOK && !isPhone) {
      const bs = document.createElement('script');
      bs.src = 'models/master_opening_book.js?v=17';
      bs.async = true;
      document.head.appendChild(bs);
    }

    setBoardLoading('正在加载 V2 神经网络 (302 KB)...', true);
    statEngine.textContent = '加载神经网络...';

    if (location.protocol === 'file:') {
      if (window.GOMOKU_MODEL_B64) {
        startWithPayload({ b64: window.GOMOKU_MODEL_B64 });
      } else {
        loadWeightsScriptAsync(
          (b64) => startWithPayload({ b64 }),
          () => fail(new Error('local weights script failed'))
        );
      }
      return;
    }

    // Over http(s): fetch compact binary asynchronously — page/board renders immediately.
    fetch('models/gomoku_az_v1.bin?v=17', { cache: 'force-cache' })
      .then((r) => {
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.arrayBuffer();
      })
      .then((buf) => {
        setBoardLoading('正在初始化 V2 引擎...', true);
        startWithPayload({ buffer: buf });
      })
      .catch(() => {
        // Fallback for hosts/paths that only expose the JS bundle
        loadWeightsScriptAsync(
          (b64) => startWithPayload({ b64 }),
          () => fail(new Error('binary + js bundle unavailable'))
        );
      });
  }

  function bootWithPayload(payload) {
    // Try dedicated Web Worker first (works on http:// and https://)
    let useWorker = location.protocol === 'http:' || location.protocol === 'https:';
    if (useWorker) {
      try {
        worker = new Worker('js/ai_worker.js?v=17');
        worker.onmessage = handleWorkerMessage;
        worker.onerror = function () {
          worker = null;
          initLocalFallback(payload);
        };
        worker.postMessage({ type: 'init', ...payload });
        return;
      } catch (e) {
        worker = null;
      }
    }
    initLocalFallback(payload);
  }

  function initLocalFallback(payload) {
    try {
      localNet = new window.GomokuNN.GomokuNanoNetJS();
      if (payload.b64) localNet.loadFromBase64(payload.b64);
      else localNet.loadFromArrayBuffer(payload.buffer);
      localMCTS = new window.GomokuMCTS.AlphaZeroMCTS(localNet, payload.masterBook || null, payload.rifBook || null);
      onEngineReady(localNet.paramCount, '本地引擎就绪');
    } catch (e) {
      statEngine.textContent = '加载失败';
      console.error(e);
    }
  }

  function handleWorkerMessage(ev) {
    const msg = ev.data;
    if (!msg) return;
    if (msg.type === 'ready') {
      onEngineReady(msg.paramCount, 'Worker 并行就绪');
    } else if (msg.type === 'progress') {
      const cb = pendingCallbacks.get(msg.id);
      if (cb && cb.onProgress) cb.onProgress(msg.progress);
    } else if (msg.type === 'result') {
      const cb = pendingCallbacks.get(msg.id);
      pendingCallbacks.delete(msg.id);
      if (cb && cb.onDone) cb.onDone(msg.result);
    } else if (msg.type === 'ponder') {
      if (msg.id === ponderSeq && !gameOver && isHumanTurn() && !aiBusy) {
        onPonderStats(msg.stats);
      }
    } else if (msg.type === 'error') {
      const cb = pendingCallbacks.get(msg.id);
      pendingCallbacks.delete(msg.id);
      if (cb && cb.onError) cb.onError(msg.message);
    }
  }

  function onEngineReady(paramCount, statusLabel) {
    engineReady = true;
    setBoardLoading('', false);
    statEngine.textContent = nativeEngine.available
      ? `🚀 C++ ${nativeEngine.threads}线程宗师引擎`
      : statusLabel;
    statParams.textContent = paramCount.toLocaleString() + ' 参';
    renderMetadataUI();
    // If human chose White or AI-vs-AI, kick off AI opening immediately
    maybeTriggerAI();
  }

  function runAISearch(boardSnap, player, lastMove, diffKey, plyCount, onProgress, onDone) {
    const id = ++searchSeq;

    // Prefer Native C++17 16-Thread Pro Engine (4,000+ CNN evals & 58,000+ UCB sims & 13-ply VCT in ~1.3s!)
    if (nativeEngine.available && boardN === 15 && (diffKey === 'hard' || diffKey === 'medium')) {
      const timeMs = diffKey === 'hard' ? 2200 : 850;
      fetch('/api/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          board: Array.from(boardSnap),
          player,
          lastMove,
          difficulty: diffKey,
          renjuMode,
          timeMs,
        }),
      })
        .then((r) => (r.ok ? r.json() : Promise.reject(new Error('HTTP ' + r.status))))
        .then((res) => {
          if (id === searchSeq && onDone) onDone(res);
        })
        .catch(() => {
          // Graceful automatic fallback to JS Web Worker if local server disconnected
          nativeEngine.available = false;
          statEngine.textContent = worker ? 'Worker 并行就绪' : '本地引擎就绪';
          if (id === searchSeq) runJSSearch(id, boardSnap, player, lastMove, diffKey, plyCount, onProgress, onDone);
        });
      return;
    }

    runJSSearch(id, boardSnap, player, lastMove, diffKey, plyCount, onProgress, onDone);
  }

  function runJSSearch(id, boardSnap, player, lastMove, diffKey, plyCount, onProgress, onDone) {
    if (worker) {
      pendingCallbacks.set(id, {
        onProgress: (p) => { if (id === searchSeq && onProgress) onProgress(p); },
        onDone: (r) => { if (id === searchSeq && onDone) onDone(r); },
        onError: () => { if (id === searchSeq) { aiBusy = false; updateThinkingUI(false); } },
      });
      worker.postMessage({
        type: 'search',
        id,
        board: Array.from(boardSnap),
        player,
        lastMove,
        difficulty: diffKey,
        plyCount,
        renjuMode: boardN === 15 && renjuMode,
      });
    } else if (localMCTS) {
      localMCTS.setRenjuMode(boardN === 15 && renjuMode);
      // Run asynchronously on next paint tick so thinking banner renders cleanly
      setTimeout(() => {
        if (id !== searchSeq) return;
        const res = localMCTS.search(boardSnap, player, lastMove, diffKey, plyCount, (p) => {
          if (id === searchSeq && onProgress) onProgress(p);
        });
        if (id === searchSeq && onDone) onDone(res);
      }, 24);
    }
  }

  // ============================================================
  // Canvas Rendering (Kaya Wood + Stones + UCB Heatmap Overlay)
  // ============================================================
  function buildWoodCache(pxSize) {
    const c = document.createElement('canvas');
    c.width = pxSize;
    c.height = pxSize;
    const g = c.getContext('2d');

    // Warm golden kaya wood base gradient
    const bg = g.createLinearGradient(0, 0, pxSize, pxSize);
    bg.addColorStop(0, '#e5bd7b');
    bg.addColorStop(0.45, '#d6a45b');
    bg.addColorStop(1, '#c38c42');
    g.fillStyle = bg;
    g.fillRect(0, 0, pxSize, pxSize);

    // Subtle organic wood grain lines
    g.save();
    for (let i = 0; i < 65; i++) {
      const y = (i / 65) * pxSize;
      g.strokeStyle = i % 2 === 0 ? 'rgba(110, 65, 18, 0.055)' : 'rgba(255, 232, 185, 0.05)';
      g.lineWidth = 1.2 + (i % 3) * 0.7;
      g.beginPath();
      g.moveTo(0, y);
      for (let x = 0; x <= pxSize; x += pxSize / 6) {
        const wave = Math.sin(x * 0.012 + i * 0.6) * 4;
        g.lineTo(x, y + wave);
      }
      g.stroke();
    }
    g.restore();

    const n = boardN;
    const pad = Math.round(pxSize * 0.068);
    const step = (pxSize - pad * 2) / (n - 1);

    // Grid lines
    g.strokeStyle = 'rgba(42, 26, 10, 0.78)';
    g.lineWidth = Math.max(1, pxSize / 620);
    for (let i = 0; i < n; i++) {
      const pos = pad + i * step;
      // Horizontal
      g.beginPath();
      g.moveTo(pad, pos);
      g.lineTo(pad + (n - 1) * step, pos);
      g.stroke();
      // Vertical
      g.beginPath();
      g.moveTo(pos, pad);
      g.lineTo(pos, pad + (n - 1) * step);
      g.stroke();
    }

    // Slightly thicker outer border
    g.lineWidth = Math.max(1.8, pxSize / 360);
    g.strokeRect(pad, pad, (n - 1) * step, (n - 1) * step);

    // Star points: 15x15 = 5 hoshi, 11x11 = 4 corner hoshi
    g.fillStyle = '#2a1a0a';
    const starR = Math.max(3, step * 0.11);
    const stars = n === 11
      ? [[2, 2], [2, 8], [8, 2], [8, 8]]
      : STAR_POINTS;
    for (const [sr, sc] of stars) {
      g.beginPath();
      g.arc(pad + sc * step, pad + sr * step, starR, 0, Math.PI * 2);
      g.fill();
    }

    // Algebraic coordinates (A-O/1-15 or A-K/1-11)
    g.fillStyle = 'rgba(48, 28, 10, 0.72)';
    const fontSize = Math.max(10, Math.round(step * 0.28));
    g.font = `600 ${fontSize}px Consolas, monospace`;
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    for (let i = 0; i < n; i++) {
      const pos = pad + i * step;
      const colChar = String.fromCharCode(65 + i);
      const rowNum = String(n - i);
      g.fillText(colChar, pos, pad * 0.44);
      g.fillText(colChar, pos, pxSize - pad * 0.44);
      g.fillText(rowNum, pad * 0.44, pos);
      g.fillText(rowNum, pxSize - pad * 0.44, pos);
    }

    boardMetrics = { size: pxSize, pad, step, n };
    woodCache = c;
    woodCacheN = n;
  }

  function resizeBoard() {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const px = Math.max(360, Math.round(rect.width * dpr));
    if (canvas.width !== px || canvas.height !== px || !woodCache || woodCacheN !== boardN) {
      canvas.width = px;
      canvas.height = px;
      buildWoodCache(px);
    }
    drawBoard();
  }

  function drawStone(x, y, r, isBlack, alpha) {
    ctx.save();
    if (alpha !== undefined) ctx.globalAlpha = alpha;

    // Soft cast shadow
    ctx.beginPath();
    ctx.arc(x + r * 0.12, y + r * 0.16, r * 0.98, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(20, 12, 4, 0.34)';
    ctx.fill();

    // Stone body radial gradient
    const grad = ctx.createRadialGradient(
      x - r * 0.32, y - r * 0.34, r * 0.08,
      x, y, r
    );
    if (isBlack) {
      grad.addColorStop(0, '#5a606c');
      grad.addColorStop(0.28, '#23272f');
      grad.addColorStop(1, '#08090c');
    } else {
      grad.addColorStop(0, '#ffffff');
      grad.addColorStop(0.55, '#eef1f6');
      grad.addColorStop(1, '#b8c0cc');
    }
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.strokeStyle = isBlack ? 'rgba(255,255,255,0.08)' : 'rgba(60, 50, 35, 0.25)';
    ctx.lineWidth = Math.max(1, r * 0.04);
    ctx.stroke();
    ctx.restore();
  }

  function drawBoard() {
    if (!woodCache) return;
    const { pad, step } = boardMetrics;
    ctx.drawImage(woodCache, 0, 0);

    const stoneR = step * 0.445;

    // 1. Draw UCB Search Overlay on empty candidate cells (AlphaGo visualization!)
    if (showUCB && lastCandidates.length > 0 && !gameOver) {
      const topShow = lastCandidates.slice(0, 6);
      const maxVisits = Math.max(1, topShow[0].visits);
      topShow.forEach((cand, idx) => {
        if (board[cand.cell] !== 0) return;
        const [x, y] = cellToXY(cand.cell);
        const intensity = Math.max(0.25, cand.visits / maxVisits);
        const isBest = idx === 0;

        ctx.save();
        ctx.beginPath();
        ctx.arc(x, y, stoneR * 0.88, 0, Math.PI * 2);
        ctx.fillStyle = isBest
          ? `rgba(16, 185, 129, ${0.26 + 0.32 * intensity})`
          : `rgba(245, 158, 11, ${0.14 + 0.25 * intensity})`;
        ctx.fill();
        ctx.lineWidth = isBest ? Math.max(2, step * 0.055) : Math.max(1.2, step * 0.035);
        ctx.strokeStyle = isBest ? '#10b981' : '#d97706';
        ctx.stroke();

        // Visits & Winrate label inside candidate badge
        ctx.fillStyle = '#0c1118';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.font = `700 ${Math.max(9, Math.round(step * 0.25))}px Consolas, monospace`;
        ctx.fillText(Math.round(cand.winRate * 100) + '%', x, y - step * 0.11);
        ctx.font = `600 ${Math.max(8, Math.round(step * 0.2))}px Consolas, monospace`;
        ctx.fillText('N:' + cand.visits, x, y + step * 0.14);
        ctx.restore();
      });
    }

    // 2. Forbidden Move Markers (专业黑先禁手: 三三 / 四四 / 长连)
    if (renjuMode && showForbiddenMarks && !gameOver && currentPlayer === 1 && forbiddenMap.size > 0) {
      forbiddenMap.forEach((reason, cell) => {
        if (board[cell] !== 0) return;
        const [x, y] = cellToXY(cell);
        ctx.save();
        ctx.beginPath();
        ctx.arc(x, y, stoneR * 0.54, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(239, 68, 68, 0.22)';
        ctx.fill();
        ctx.strokeStyle = '#dc2626';
        ctx.lineWidth = Math.max(1.5, step * 0.045);
        ctx.stroke();
        ctx.fillStyle = '#b91c1c';
        ctx.font = `800 ${Math.max(10, Math.round(step * 0.34))}px "PingFang SC", "Microsoft YaHei", sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('禁', x, y + 0.5);
        ctx.restore();
      });
    }

    // 2b. Hint Highlight Ring
    if (hintCell >= 0 && board[hintCell] === 0 && !gameOver) {
      const [x, y] = cellToXY(hintCell);
      ctx.save();
      ctx.beginPath();
      ctx.arc(x, y, stoneR * 0.96, 0, Math.PI * 2);
      ctx.strokeStyle = '#34d399';
      ctx.lineWidth = Math.max(3, step * 0.08);
      ctx.stroke();
      ctx.restore();
    }

    // 3. Hover Ghost Preview (when human's turn)
    if (hoverCell >= 0 && board[hoverCell] === 0 && !gameOver && isHumanTurn() && !aiBusy) {
      if (!(renjuMode && showForbiddenMarks && currentPlayer === 1 && forbiddenMap.has(hoverCell))) {
        const [hx, hy] = cellToXY(hoverCell);
        drawStone(hx, hy, stoneR, currentPlayer === 1, 0.42);
      }
    }

    // 4. Placed Stones
    const lastEntry = history.length > 0 ? history[history.length - 1] : null;
    for (let i = 0; i < history.length; i++) {
      const { cell, player } = history[i];
      const [x, y] = cellToXY(cell);
      drawStone(x, y, stoneR, player === 1);

      if (showNums) {
        ctx.save();
        ctx.fillStyle = player === 1 ? '#f3f4f6' : '#111827';
        ctx.font = `700 ${Math.max(10, Math.round(step * 0.32))}px Consolas, monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(i + 1), x, y);
        ctx.restore();
      } else if (lastEntry && cell === lastEntry.cell) {
        // Crisp crimson/gold marker on last played stone
        ctx.save();
        ctx.beginPath();
        ctx.arc(x, y, stoneR * 0.24, 0, Math.PI * 2);
        ctx.fillStyle = '#ef4444';
        ctx.fill();
        ctx.lineWidth = Math.max(1.2, step * 0.035);
        ctx.strokeStyle = '#ffffff';
        ctx.stroke();
        ctx.restore();
      }
    }

    // 5. Golden Winning Five-in-a-Row Glow
    if (winLine && winLine.length >= 5) {
      const first = winLine[0];
      const last = winLine[winLine.length - 1];
      const [x1, y1] = cellToXY(first);
      const [x2, y2] = cellToXY(last);

      ctx.save();
      ctx.strokeStyle = 'rgba(250, 204, 21, 0.9)';
      ctx.lineWidth = Math.max(4, step * 0.14);
      ctx.lineCap = 'round';
      ctx.shadowColor = '#f59e0b';
      ctx.shadowBlur = 14;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      for (const cell of winLine) {
        const [cx, cy] = cellToXY(cell);
        ctx.beginPath();
        ctx.arc(cx, cy, stoneR * 0.98, 0, Math.PI * 2);
        ctx.lineWidth = Math.max(2.5, step * 0.07);
        ctx.strokeStyle = '#fde047';
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  // ============================================================
  // Core Game Logic & Turn Orchestration
  // ============================================================
  function isHumanTurn() {
    if (mode === 'ai_vs_ai') return false;
    if (mode === 'human_black') return currentPlayer === 1;
    return currentPlayer === 2;
  }

  function updateHUD() {
    // Opening Recognition (D4 Symmetry-Invariant!) — only for the 15x15 pro board
    const cellsOnly = history.map((h) => h.cell);
    const recognized = (boardN === 15 && window.GomokuOpenings) ? window.GomokuOpenings.recognizeOpening(cellsOnly) : null;
    if (boardN === 11) {
      openingText.textContent = `11×11 休闲棋盘 · 无禁手 · 五子连珠即胜 · 已下 ${history.length} 手`;
    } else if (recognized) {
      openingText.textContent = `${recognized.cat} · ${recognized.name} (${recognized.en}) [${recognized.eval}] — ${recognized.desc}`;
    } else if (history.length === 0) {
      openingText.textContent = '等待开局 · 点击“阵法图谱”可一键摆出 26 开局与八卦/梅花阵';
    } else if (history.length < 3) {
      openingText.textContent = `开局第 ${history.length} 手 · 落至第 3 手自动识别 26 标准开局`;
    } else {
      openingText.textContent = `自由变化局 · 第 ${history.length} 手（已启用 AlphaZero UCB 全盘搜索）`;
    }

    // Winrate gauge + Go-style Right-Panel Winrate Hero & Curve
    const bPct = Math.max(1, Math.min(99, blackWinRate * 100));
    const wPct = 100 - bPct;
    wrBlackTxt.textContent = bPct.toFixed(1) + '%';
    wrWhiteTxt.textContent = wPct.toFixed(1) + '%';
    wrBlackBar.style.width = bPct.toFixed(1) + '%';

    if (myWinRateBig && aiWinRateBig) {
      if (mode === 'human_white') {
        mySideLabel.textContent = '你的预测胜率 (白)';
        aiSideLabel.textContent = 'AI 预测胜率 (黑)';
        myWinRateBig.textContent = wPct.toFixed(1) + '%';
        aiWinRateBig.textContent = bPct.toFixed(1) + '%';
      } else if (mode === 'ai_vs_ai') {
        mySideLabel.textContent = '黑方 AI 胜率';
        aiSideLabel.textContent = '白方 AI 胜率';
        myWinRateBig.textContent = bPct.toFixed(1) + '%';
        aiWinRateBig.textContent = wPct.toFixed(1) + '%';
      } else {
        mySideLabel.textContent = '你的预测胜率 (黑)';
        aiSideLabel.textContent = 'AI 预测胜率 (白)';
        myWinRateBig.textContent = bPct.toFixed(1) + '%';
        aiWinRateBig.textContent = wPct.toFixed(1) + '%';
      }
    }
    drawWinrateChart();

    // Pro Tournament 3rd-Move Swap availability (after move 3, before move 4, in Renju mode)
    const btnSwap3 = document.getElementById('btnSwap3');
    if (btnSwap3) {
      const canSwap = boardN === 15 && renjuMode && !gameOver && !swap3Used && history.length === 3 && mode !== 'ai_vs_ai';
      btnSwap3.classList.toggle('hidden', !canSwap);
    }

    if (gameOver) {
      turnStatusTxt.textContent = '对局结束';
    } else if (forbiddenToast) {
      turnStatusTxt.textContent = forbiddenToast;
    } else {
      const sideName = currentPlayer === 1 ? '黑方' : '白方';
      const who = isHumanTurn() ? '玩家' : 'AI';
      const ruleTag = boardN === 11 ? '·休闲' : (renjuMode ? (currentPlayer === 1 ? '·有禁手' : '·可抓禁') : '·无禁手');
      turnStatusTxt.textContent = `${sideName}(${who}${ruleTag}) · 第 ${history.length + 1} 手`;
    }
  }

  function drawWinrateChart() {
    if (!wrChartCtx || !wrChartCanvas) return;
    const w = wrChartCanvas.width;
    const h = wrChartCanvas.height;
    const g = wrChartCtx;
    g.clearRect(0, 0, w, h);

    const isLight = document.documentElement.getAttribute('data-theme') === 'light';

    // 50% dashed balance line
    g.save();
    g.strokeStyle = isLight ? 'rgba(90, 70, 40, 0.22)' : 'rgba(255,255,255,0.14)';
    g.setLineDash([4, 4]);
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(6, h / 2);
    g.lineTo(w - 6, h / 2);
    g.stroke();
    g.restore();

    // Label (Y axis = Player's winrate!)
    const showWhiteAsPlayer = mode === 'human_white';
    const pts = winRateHistory.map((bWr) => (showWhiteAsPlayer ? 1 - bWr : bWr));
    const padX = 8;
    const padY = 10;
    const plotW = w - padX * 2;
    const plotH = h - padY * 2;
    const maxSlots = Math.max(12, pts.length - 1);

    const coords = pts.map((val, i) => [
      padX + (i / maxSlots) * plotW,
      padY + (1 - Math.max(0.02, Math.min(0.98, val))) * plotH,
    ]);

    // Area gradient fill under curve
    const grad = g.createLinearGradient(0, padY, 0, h - padY);
    if (isLight) {
      grad.addColorStop(0, 'rgba(13, 138, 95, 0.26)');
      grad.addColorStop(0.5, 'rgba(13, 138, 95, 0.07)');
      grad.addColorStop(1, 'rgba(196, 60, 60, 0.10)');
    } else {
      grad.addColorStop(0, 'rgba(52, 211, 153, 0.34)');
      grad.addColorStop(0.5, 'rgba(52, 211, 153, 0.08)');
      grad.addColorStop(1, 'rgba(248, 113, 113, 0.14)');
    }

    g.beginPath();
    g.moveTo(coords[0][0], h - padY);
    for (const [x, y] of coords) g.lineTo(x, y);
    g.lineTo(coords[coords.length - 1][0], h - padY);
    g.closePath();
    g.fillStyle = grad;
    g.fill();

    // Crisp Win-Rate Line
    g.beginPath();
    coords.forEach(([x, y], idx) => { if (idx === 0) g.moveTo(x, y); else g.lineTo(x, y); });
    g.strokeStyle = isLight ? '#0d8a5f' : '#34d399';
    g.lineWidth = 2.2;
    g.lineJoin = 'round';
    g.stroke();

    // Latest move glowing dot
    const last = coords[coords.length - 1];
    g.beginPath();
    g.arc(last[0], last[1], 4, 0, Math.PI * 2);
    g.fillStyle = isLight ? '#0d8a5f' : '#34d399';
    g.fill();
    g.lineWidth = 1.5;
    g.strokeStyle = isLight ? '#fffdf8' : '#0f131a';
    g.stroke();

    // Subtle labels
    g.fillStyle = isLight ? 'rgba(90, 80, 65, 0.9)' : 'rgba(147, 161, 184, 0.75)';
    g.font = '600 10px Consolas, sans-serif';
    g.fillText('100%', 8, 12);
    g.fillText('50%', 8, h / 2 - 3);
    g.fillText('0%', 8, h - 4);
    g.textAlign = 'right';
    g.fillText(showWhiteAsPlayer ? '白(你)胜率曲线' : (mode === 'ai_vs_ai' ? '黑方胜率曲线' : '黑(你)胜率曲线'), w - 8, 12);
    g.textAlign = 'left';
  }

  function updateUCBTable(candidates, metaText, perspectivePlayer) {
    if (metaText) ucbSummary.textContent = metaText;
    if (ucbWrColTitle) {
      const p = perspectivePlayer || currentPlayer;
      ucbWrColTitle.textContent = p === 1 ? '黑胜率' : '白胜率';
    }
    if (!candidates || candidates.length === 0) {
      ucbTableBody.innerHTML = '<tr><td colspan="6" class="ucb-empty">落子后右侧实时显示 UCB 胜率预测与推荐变化</td></tr>';
      return;
    }
    ucbTableBody.innerHTML = candidates
      .slice(0, 6)
      .map(
        (c) =>
          `<tr>
            <td>${displayAlg(c.cell)}</td>
            <td>${c.visits}</td>
            <td>${(c.prior * 100).toFixed(1)}%</td>
            <td>${c.q >= 0 ? '+' : ''}${c.q.toFixed(2)}</td>
            <td>+${c.u.toFixed(2)}</td>
            <td>${(c.winRate * 100).toFixed(1)}%</td>
          </tr>`
      )
      .join('');
  }

  function updateThinkingUI(active, msg) {
    if (active) {
      thinkingText.textContent = msg || 'AlphaZero UCB 搜索中...';
      thinkingBanner.classList.remove('hidden');
    } else {
      thinkingBanner.classList.add('hidden');
    }
  }

  function refreshForbiddenMap() {
    if (boardN === 15 && renjuMode && !gameOver && currentPlayer === 1 && window.GomokuRenju) {
      forbiddenMap = window.GomokuRenju.getAllForbiddenMoves(board);
    } else {
      forbiddenMap = new Map();
    }
  }

  function placeStone(cell, isFromAI) {
    if (gameOver || cell < 0 || cell >= CELLS || board[cell] !== 0) return false;

    const p = currentPlayer;
    // Enforce Official RIF Black Forbidden Move Rule! (15x15 pro board only)
    if (boardN === 15 && renjuMode && p === 1 && window.GomokuRenju) {
      const fCode = window.GomokuRenju.checkForbiddenMove(board, cell);
      if (fCode) {
        const fLabel = window.GomokuRenju.forbiddenLabel(fCode);
        if (!isFromAI && showForbiddenMarks) {
          forbiddenToast = `⛔ 黑棋禁手：${fLabel}，不可落子！`;
          audio.playTick();
          updateHUD();
          setTimeout(() => { forbiddenToast = ''; updateHUD(); }, 2600);
          return false;
        }
        // Pro Referee Mode (暗禁判负): Black committed a forbidden move -> White wins immediately!
        board[cell] = 1;
        history.push({ cell, player: 1 });
        gameOver = true;
        forbiddenMap = new Map();
        blackWinRate = 0.005;
        updateHUD();
        drawBoard();
        resultIcon.textContent = '⚖️';
        resultTitle.textContent = '黑棋犯禁 · 白棋判胜！';
        resultSub.textContent = `职业裁判判定：黑棋第 ${history.length} 手触犯【${fLabel}】，按 RIF 规则直接判负！`;
        audio.playWin(mode === 'human_white');
        resultOverlay.classList.remove('hidden');
        return true;
      }
    }

    forbiddenToast = '';
    board[cell] = p;
    history.push({ cell, player: p });
    hintCell = -1;
    audio.playStone(p === 1);

    const line = window.GomokuMCTS ? window.GomokuMCTS.findWinLine(board, cell, p, boardN === 15 && renjuMode) : null;
    if (line) {
      gameOver = true;
      winLine = line;
      forbiddenMap = new Map();
      blackWinRate = p === 1 ? 0.995 : 0.005;
      updateHUD();
      drawBoard();
      showEndResult(p);
      return true;
    }

    if (history.length >= boardN * boardN) {
      gameOver = true;
      forbiddenMap = new Map();
      blackWinRate = 0.5;
      updateHUD();
      drawBoard();
      showEndResult(0);
      return true;
    }

    currentPlayer = p === 1 ? 2 : 1;
    // Record winrate point per move for the Go-style winrate curve!
    if (winRateHistory.length <= history.length) {
      winRateHistory.push(blackWinRate);
    } else {
      winRateHistory[history.length] = blackWinRate;
    }
    // Always clear stale board candidate circles once a stone is played!
    lastCandidates = [];
    refreshForbiddenMap();
    updateHUD();
    drawBoard();

    if (!gameOver) {
      maybeTriggerAI();
    }
    return true;
  }

  function showEndResult(winner) {
    if (winner === 0) {
      resultIcon.textContent = '🤝';
      resultTitle.textContent = '平局和棋';
      resultSub.textContent = '棋盘满子，势均力敌！';
      audio.playWin(true);
    } else {
      const winnerStr = winner === 1 ? '黑棋' : '白棋';
      let humanWon = false;
      if (mode === 'human_black') humanWon = winner === 1;
      else if (mode === 'human_white') humanWon = winner === 2;
      else humanWon = true;

      resultIcon.textContent = humanWon ? '🏆' : '🤖';
      resultTitle.textContent = `${winnerStr}获胜！`;
      if (mode === 'ai_vs_ai') {
        resultSub.textContent = `AlphaZero 自对弈第 ${history.length} 手五子连珠`;
      } else {
        const diffName = window.GomokuMCTS.DIFFICULTY_PRESETS[difficulty].label;
        resultSub.textContent = humanWon
          ? `恭喜击败 ${diffName}（共 ${history.length} 手）！`
          : `${diffName} 第 ${history.length} 手五子连珠`;
      }
      audio.playWin(humanWon);
    }
    resultOverlay.classList.remove('hidden');
  }

  function stopPondering() {
    ponderSeq++;
    if (localPonderTimer) {
      clearTimeout(localPonderTimer);
      localPonderTimer = null;
    }
    if (worker) worker.postMessage({ type: 'stop_ponder' });
    ponderStrip.classList.remove('active');
  }

  function onPonderStats(st) {
    ponderStrip.classList.add('active');
    ponderText.textContent = `⚡ 后台预测你方局势：已推演 ${st.totalVisits.toLocaleString()} 种变化 · 深 ${st.maxDepth} 层`;
    blackWinRate = st.blackWinRate;
    winRateHistory[history.length] = blackWinRate;
    // Show live predicted winrates for the HUMAN's next move directly in the right-hand UCB table (without cluttering the board!)
    if (st.candidates && st.candidates.length > 0) {
      updateUCBTable(st.candidates, `预测你方最佳选点 (${st.totalVisits.toLocaleString()}次UCB)`, currentPlayer);
    }
    updateHUD();
  }

  function startPonderingIfEligible() {
    stopPondering();
    if (!engineReady || gameOver || !isHumanTurn() || history.length === 0) {
      ponderText.textContent = '后台预推演待命（中/高级难度在您思考时自动提前推演上万种变化）';
      return;
    }
    const preset = window.GomokuMCTS && window.GomokuMCTS.DIFFICULTY_PRESETS ? window.GomokuMCTS.DIFFICULTY_PRESETS[difficulty] : null;
    if (!preset || !preset.allowPonder) {
      ponderText.textContent = '当前为初级难度（已关闭后台预推演）';
      return;
    }
    const id = ++ponderSeq;
    const boardSnap = new Uint8Array(board);
    const lastMv = history[history.length - 1].cell;

    if (worker) {
      worker.postMessage({
        type: 'ponder',
        id,
        board: Array.from(boardSnap),
        player: currentPlayer,
        lastMove: lastMv,
        difficulty,
        renjuMode: boardN === 15 && renjuMode,
      });
    } else if (localMCTS) {
      localMCTS.setRenjuMode(boardN === 15 && renjuMode);
      const tick = () => {
        if (id !== ponderSeq || gameOver || !isHumanTurn() || aiBusy) return;
        const st = localMCTS.ponderStep(boardSnap, currentPlayer, lastMv, difficulty, 280);
        if (st && id === ponderSeq) {
          onPonderStats(st);
          if (st.totalVisits < 30000) {
            localPonderTimer = setTimeout(tick, 30);
          }
        }
      };
      localPonderTimer = setTimeout(tick, 120);
    }
  }

  function maybeTriggerAI() {
    if (aiTimer) { clearTimeout(aiTimer); aiTimer = null; }
    if (!engineReady || gameOver) {
      stopPondering();
      return;
    }
    if (isHumanTurn()) {
      startPonderingIfEligible();
      return;
    }

    stopPondering();
    aiBusy = true;
    const mctsApi = window.GomokuMCTS || {};
    const preset = (mctsApi.DIFFICULTY_PRESETS && mctsApi.DIFFICULTY_PRESETS[difficulty]) || { label: difficulty };
    updateThinkingUI(true, `${preset.label} · 万级 UCB 推演中...`);

    const boardSnap = new Uint8Array(board);
    const lastMv = history.length > 0 ? history[history.length - 1].cell : -1;
    const ply = history.length;

    const delay = mode === 'ai_vs_ai' ? 280 : 30;
    aiTimer = setTimeout(() => {
      runAISearch(
        boardSnap,
        currentPlayer,
        lastMv,
        difficulty,
        ply,
        (prog) => {
          blackWinRate = prog.blackWinRate;
          lastCandidates = prog.candidates;
          updateThinkingUI(
            true,
            `UCB 已推演 ${prog.sims.toLocaleString()} 种变化 · 深${prog.maxDepth || 1}层 · 胜率 ${(prog.winRate * 100).toFixed(1)}%`
          );
          updateUCBTable(prog.candidates, `推演中 ${prog.sims.toLocaleString()} 节点`);
          updateHUD();
          drawBoard();
        },
        (res) => {
          aiBusy = false;
          updateThinkingUI(false);
          blackWinRate = res.blackWinRate;
          lastCandidates = res.candidates || [];
          const reuseTxt = res.reusedVisits > 0 ? `（复用预推演 ${res.reusedVisits.toLocaleString()}）` : '';
          const reasonMap = {
            MCTS_UCB: `推演 ${res.sims.toLocaleString()} 变化 · 深${res.maxDepth || 1}层 · ${res.elapsedMs}ms`,
            MCTS_UCB_CPP16: `C++16线程 ${res.sims.toLocaleString()}变化(${res.nnEvals}CNN) · ${res.elapsedMs}ms`,
            MCTS_UCB_BOOK: `26开局定式+UCB ${res.sims.toLocaleString()} 变化 · ${res.elapsedMs}ms`,
            STRONG_DEF_UCB: `强防反制+UCB ${res.sims.toLocaleString()} 变化 · ${res.elapsedMs}ms`,
            BOOK_DEFENSE: `26开局职业定式防线 · ${res.elapsedMs}ms`,
            FORCED_LIVE3: `必防活三/四三 · ${res.elapsedMs}ms`,
            VCF_KILL: `VCF 连续冲四绝杀 (${res.vcfNodes}节点) · ${res.elapsedMs}ms`,
            VCT_KILL: `VCT 连续活三冲四绝杀 (${res.vcfNodes}节点) · ${res.elapsedMs}ms`,
            VCT_KILL_CPP: `C++深层VCT绝杀 (${res.vcfNodes}节点) · ${res.elapsedMs}ms`,
            IMMEDIATE_WIN: `直接成五绝杀 · ${res.elapsedMs}ms`,
            FORCED_BLOCK: `必防冲四 · ${res.elapsedMs}ms`,
            OPENING_TENGEN: `天元定式开局`,
          };
          updateUCBTable(res.candidates, reasonMap[res.reason] || `${res.sims.toLocaleString()} 节点 · ${res.elapsedMs}ms`, currentPlayer);
          ponderText.textContent = `上步实测：共推演 ${res.sims.toLocaleString()} 种变化${reuseTxt} · 神经评估 ${res.nnEvals || 0} 次`;
          let selfPlayMove = res.bestMove;
          // AI-vs-AI only: broader opening/early-game exploration so self-play produces
          // varied, non-deterministic games instead of one fixed black-win line.
          if (mode === 'ai_vs_ai' && history.length < 14 && res.reason !== 'IMMEDIATE_WIN' && res.reason !== 'VCF_KILL' && res.reason !== 'VCT_KILL' && res.candidates && res.candidates.length > 1) {
            if (Math.random() < 0.42) {
              const pool = res.candidates.slice(1, Math.min(3, res.candidates.length));
              selfPlayMove = pool[Math.floor(Math.random() * pool.length)].cell;
            }
          }
          placeStone(selfPlayMove, true);
        }
      );
    }, delay);
  }

  function resetGame(presetCells) {
    searchSeq++;
    stopPondering();
    if (worker) worker.postMessage({ type: 'clear' });
    if (localMCTS) localMCTS.clearTree();
    if (aiTimer) { clearTimeout(aiTimer); aiTimer = null; }
    aiBusy = false;
    updateThinkingUI(false);
    resultOverlay.classList.add('hidden');

    fillActiveBoard();
    history = [];
    currentPlayer = 1;
    gameOver = false;
    winLine = null;
    swap3Used = false;
    lastCandidates = [];
    hintCell = -1;
    blackWinRate = 0.5;
    winRateHistory = [0.5];

    // AI-vs-AI: start from a random official RIF opening (3 moves) so every self-play
    // game is different instead of replaying one deterministic black-win line.
    if (boardN === 15 && (!presetCells || presetCells.length === 0) && mode === 'ai_vs_ai' && window.GomokuOpenings && window.GomokuOpenings.OFFICIAL_26) {
      const pool = window.GomokuOpenings.OFFICIAL_26;
      const chosen = pool[Math.floor(Math.random() * pool.length)];
      if (chosen && chosen.cells && chosen.cells.length >= 3) presetCells = chosen.cells.slice(0, 3);
    }

    if (boardN === 15 && presetCells && presetCells.length > 0) {
      for (const cell of presetCells) {
        if (board[cell] === 0) {
          board[cell] = currentPlayer;
          history.push({ cell, player: currentPlayer });
          currentPlayer = currentPlayer === 1 ? 2 : 1;
        }
      }
      // AI-vs-AI: simulate RIF three-move swap (三手交换) with 50% chance.
      // Forbidden rules alone only constrain black; the real opening balance comes
      // from letting white choose the opening side, which removes fixed black wins.
      if (mode === 'ai_vs_ai' && history.length === 3 && Math.random() < 0.5) {
        for (const h of history) {
          h.player = h.player === 1 ? 2 : 1;
          board[h.cell] = h.player;
        }
        currentPlayer = 2; // white still plays the 4th move after the swap
      }
      audio.playTick();
    }

    updateUCBTable([], '等待搜索');
    refreshForbiddenMap();
    updateHUD();
    drawBoard();
    maybeTriggerAI();
  }

  function undoMove() {
    if (history.length === 0) return;
    searchSeq++;
    stopPondering();
    if (worker) worker.postMessage({ type: 'clear' });
    if (localMCTS) localMCTS.clearTree();
    if (aiTimer) { clearTimeout(aiTimer); aiTimer = null; }
    aiBusy = false;
    updateThinkingUI(false);
    resultOverlay.classList.add('hidden');
    gameOver = false;
    winLine = null;
    hintCell = -1;
    lastCandidates = [];

    // Pop back to human's turn if playing vs AI
    const popOne = () => {
      if (history.length === 0) return;
      const last = history.pop();
      board[last.cell] = 0;
      currentPlayer = last.player;
    };
    popOne();
    if (mode !== 'ai_vs_ai' && !isHumanTurn() && history.length > 0) {
      popOne();
    }
    winRateHistory = winRateHistory.slice(0, history.length + 1);
    const lastWr = winRateHistory[winRateHistory.length - 1];
    blackWinRate = lastWr !== undefined ? lastWr : 0.5;
    audio.playTick();
    refreshForbiddenMap();
    updateHUD();
    drawBoard();
    if (mode === 'ai_vs_ai') maybeTriggerAI();
  }

  function requestHint() {
    if (!engineReady || gameOver || aiBusy) return;
    stopPondering();
    aiBusy = true;
    updateThinkingUI(true, 'AlphaZero 宗师级 AI 支招分析中...');
    const boardSnap = new Uint8Array(board);
    const lastMv = history.length > 0 ? history[history.length - 1].cell : -1;

    runAISearch(
      boardSnap,
      currentPlayer,
      lastMv,
      'hard',
      history.length,
      (prog) => {
        blackWinRate = prog.blackWinRate;
        lastCandidates = prog.candidates;
        updateThinkingUI(true, `AI 支招 UCB ${prog.sims}/${prog.targetSims}...`);
        updateUCBTable(prog.candidates, `支招推演 ${prog.sims}/${prog.targetSims}`);
        updateHUD();
        drawBoard();
      },
      (res) => {
        aiBusy = false;
        updateThinkingUI(false);
        blackWinRate = res.blackWinRate;
        lastCandidates = res.candidates || [];
        hintCell = res.bestMove;
        const alg = displayAlg(res.bestMove);
        updateUCBTable(res.candidates, `推荐落点 ${alg} (${res.sims.toLocaleString()}次UCB)`, currentPlayer);
        updateHUD();
        drawBoard();
        audio.playTick();
      }
    );
  }

  // ============================================================
  // Pointer Interaction on Canvas
  // ============================================================
  function eventToCell(ev) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const x = (ev.clientX - rect.left) * scaleX;
    const y = (ev.clientY - rect.top) * scaleY;
    const { pad, step } = boardMetrics;
    const c = Math.round((x - pad) / step);
    const r = Math.round((y - pad) / step);
    if (r < 0 || r >= boardN || c < 0 || c >= boardN) return -1;
    const dist = Math.hypot(x - (pad + c * step), y - (pad + r * step));
    if (dist > step * 0.48) return -1;
    return (r + boardOff) * BSIZE + (c + boardOff);
  }

  canvas.addEventListener('pointermove', (ev) => {
    if (ev.pointerType === 'touch') return;
    const cell = eventToCell(ev);
    if (cell !== hoverCell) {
      hoverCell = cell;
      drawBoard();
    }
  });

  canvas.addEventListener('pointerleave', () => {
    if (hoverCell !== -1) {
      hoverCell = -1;
      drawBoard();
    }
  });

  canvas.addEventListener('pointerdown', (ev) => {
    if (gameOver || aiBusy || !isHumanTurn()) return;
    const cell = eventToCell(ev);
    if (cell >= 0 && board[cell] === 0) {
      hoverCell = -1;
      placeStone(cell, false);
    }
  });

  // ============================================================
  // Modals: Opening Encyclopedia & Model Training Archive
  // ============================================================
  let currentOpeningTab = 'formations';

  function renderOpeningGrid() {
    const grid = document.getElementById('openingGrid');
    let list = [];
    if (currentOpeningTab === 'formations') {
      list = window.GomokuOpenings.CLASSIC_FORMATIONS;
    } else if (currentOpeningTab === 'direct') {
      list = window.GomokuOpenings.OFFICIAL_26.filter((o) => o.cat === '直指');
    } else {
      list = window.GomokuOpenings.OFFICIAL_26.filter((o) => o.cat === '斜指');
    }

    grid.innerHTML = list
      .map(
        (item) => `
        <div class="opening-card" data-open-id="${item.id}">
          <div class="oc-top">
            <span class="oc-name">${item.code} · ${item.name}</span>
            <span class="oc-eval">${item.eval}</span>
          </div>
          <div class="oc-moves">${item.moves.map((m) => m.toUpperCase()).join(' → ')}</div>
          <div class="oc-desc">${item.desc}</div>
        </div>`
      )
      .join('');

    grid.querySelectorAll('.opening-card').forEach((card) => {
      card.addEventListener('click', () => {
        const id = card.getAttribute('data-open-id');
        loadOpeningPresetById(id);
        document.getElementById('modalOpenings').classList.add('hidden');
      });
    });
  }

  function loadOpeningPresetById(id) {
    const all = [...window.GomokuOpenings.OFFICIAL_26, ...window.GomokuOpenings.CLASSIC_FORMATIONS];
    const found = all.find((x) => x.id === id);
    if (found) resetGame(found.cells);
  }

  function renderMetadataUI() {
    const meta = window.GOMOKU_MODEL_META;
    if (!meta) return;

    statParams.textContent = meta.inference_params.toLocaleString() + ' 参';
    statSize.textContent = meta.weights_size_kb + ' KB (FP16)';
    statStates.textContent = (meta.dataset.effective_with_d4 / 10000).toFixed(1) + ' 万局';
    modelSubtitle.textContent = `${meta.model_name} (${(meta.inference_params / 1000).toFixed(1)}K参数 / ${meta.weights_size_kb}KB) · AlphaZero MCTS-PUCT (UCB)`;

    const body = document.getElementById('modelInfoBody');
    const rlRows = (meta.rl_history || [])
      .map(
        (r) => `
        <tr>
          <td>Gen ${r.gen}</td>
          <td>${r.stage}</td>
          <td>${r.selfplay_games_cum}</td>
          <td>${r.arena_vs_prev !== null ? r.arena_vs_prev.toFixed(1) + '%' : '基线'}</td>
          <td><strong>${r.vs_heuristic_wr.toFixed(1)}%</strong></td>
          <td>${r.val_top1}%</td>
          <td>${r.promoted ? '✅ 晋级' : '保留原代'}</td>
        </tr>`
      )
      .join('');

    body.innerHTML = `
      <div class="meta-grid">
        <div class="meta-box"><span>轻量模型参数量</span><strong>${meta.inference_params.toLocaleString()}</strong></div>
        <div class="meta-box"><span>FP16 权重文件大小</span><strong>${meta.weights_size_kb} KB</strong></div>
        <div class="meta-box"><span>监督阶段 Top-1 准确率</span><strong>${meta.sl_best_val_top1_pct}%</strong></div>
        <div class="meta-box"><span>对基准引擎评估胜率</span><strong>${meta.final_champion_vs_heuristic_wr_pct}%</strong></div>
      </div>

      <div class="meta-sec-title">1. 网络架构与搜索算法（小参数 · 强表达）</div>
      <p class="modal-tip">
        <strong>网络结构：</strong>${meta.architecture}（输入 6 通道：己方子/敌方子/上一手/先手色/己方棋型威胁/敌方棋型威胁，5×5 深度可分离残差块 + 全局 SE 池化，感受野覆盖完整 15×15 棋盘，BN 层已折叠进卷积核）。<br/>
        <strong>搜索算法：</strong>${meta.search_algorithm}。
      </p>

      <div class="meta-sec-title">2. 真实大师与职业棋谱训练数据（全阵法吸收）</div>
      <p class="modal-tip">
        总计筛选校验 <strong>${meta.dataset.total_positions.toLocaleString()}</strong> 个高质量盘面（经 8 倍 D4 旋转/镜像增强 = <strong>${meta.dataset.effective_with_d4.toLocaleString()}</strong> 有效训练局面）：<br/>
        • <strong>Gomocup 2024 &amp; 2025 世界冠军 AI 锦标赛（RAPFI / AlphaGomoku 等）：</strong>${meta.dataset.gomocup_positions.toLocaleString()} 盘面<br/>
        • <strong>RIF RenjuNet 国际连珠联合会官方大赛（26 种标准开局均衡采样）：</strong>${meta.dataset.renjunet_26openings_positions.toLocaleString()} 盘面<br/>
        • <strong>GomokuParty 人类排位实战对局：</strong>${meta.dataset.gomokuparty_human_positions.toLocaleString()} 盘面<br/>
        • <strong>自对弈开局种子库：</strong>完整 26 种标准开局 + ${meta.dataset.folk_formations_count} 种经典阵法（八卦阵、梅花阵、利剑阵、花月/浦月必胜变、一字长蛇阵等）。
      </p>

      <div class="meta-sec-title">3. AlphaGo SL → KataGo/AlphaZero UCB 自对弈迭代历程</div>
      <table class="meta-table">
        <thead>
          <tr><th>代数</th><th>阶段</th><th>累计自弈局数</th><th>内部代际擂台</th><th>对内部基准引擎</th><th>大师Top1</th><th>状态</th></tr>
        </thead>
        <tbody>${rlRows}</tbody>
      </table>
    `;
  }

  // ============================================================
  // Event Bindings
  // ============================================================
  document.getElementById('btnNewGame').addEventListener('click', () => resetGame());
  document.getElementById('btnOverlayNew').addEventListener('click', () => resetGame());
  document.getElementById('btnOverlayReview').addEventListener('click', () => resultOverlay.classList.add('hidden'));
  document.getElementById('btnUndo').addEventListener('click', undoMove);
  document.getElementById('btnHint').addEventListener('click', requestHint);

  document.getElementById('btnToggleUCB').addEventListener('click', (e) => {
    showUCB = !showUCB;
    e.currentTarget.classList.toggle('active', showUCB);
    drawBoard();
  });

  document.getElementById('btnToggleNums').addEventListener('click', (e) => {
    showNums = !showNums;
    e.currentTarget.classList.toggle('active', showNums);
    drawBoard();
  });

  const btnBoardMode = document.getElementById('btnBoardMode');
  function applyBoardModeUI() {
    if (btnBoardMode) {
      btnBoardMode.textContent = boardN === 11 ? '棋盘 11×11' : '棋盘 15×15';
      btnBoardMode.classList.toggle('active', boardN === 11);
    }
    const ruleRow = document.querySelector('.rule-row');
    const quickRow = document.querySelector('.quick-formations');
    if (ruleRow) ruleRow.classList.toggle('hidden', boardN === 11);
    if (quickRow) quickRow.classList.toggle('hidden', boardN === 11);
    const sub = document.getElementById('renjuSubRow');
    if (sub) sub.classList.toggle('hidden', boardN === 11 || !renjuMode);
  }
  if (btnBoardMode) {
    btnBoardMode.addEventListener('click', () => {
      boardN = boardN === 15 ? 11 : 15;
      boardOff = (15 - boardN) >> 1;
      renjuMode = boardN === 15; // 15x15 defaults to RIF pro; 11x11 casual freestyle
      document.querySelectorAll('.rule-row .rule-btn').forEach((b) => {
        b.classList.toggle('active', b.getAttribute('data-rule') === (renjuMode ? 'renju' : 'freestyle'));
      });
      if (worker) worker.postMessage({ type: 'set_rules', renjuMode });
      if (localMCTS) localMCTS.setRenjuMode(renjuMode);
      applyBoardModeUI();
      audio.unlock();
      audio.playStone(true);
      resizeBoard();
      resetGame();
    });
  }
  applyBoardModeUI();

  // Unlock mobile AudioContext on the very first real user gesture
  ['pointerdown', 'touchstart', 'touchend', 'pointerup', 'click'].forEach((evt) => {
    window.addEventListener(evt, () => audio.unlock(), { capture: true, passive: true });
  });

  // Theme toggle (light/white default <-> dark)
  const btnTheme = document.getElementById('btnTheme');
  const themeColorMeta = document.getElementById('themeColorMeta');

  function applyTheme(theme, persist) {
    const isDark = theme === 'dark';
    document.documentElement.setAttribute('data-theme', isDark ? 'dark' : 'light');
    if (themeColorMeta) themeColorMeta.setAttribute('content', isDark ? '#0f131a' : '#f4efe4');
    if (btnTheme) {
      btnTheme.textContent = isDark ? '☀️ 浅色' : '🌙 深色';
      btnTheme.title = isDark ? '切换为浅色主题' : '切换为深色主题';
    }
    if (persist) {
      try { localStorage.setItem('gomoku_theme', isDark ? 'dark' : 'light'); } catch (e) {}
    }
    drawWinrateChart();
  }

  if (btnTheme) {
    btnTheme.addEventListener('click', () => {
      const cur = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
      applyTheme(cur === 'dark' ? 'light' : 'dark', true);
      audio.unlock();
      audio.playTick();
    });
  }
  applyTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light', false);

  const btnSound = document.getElementById('btnSound');
  const volumeSlider = document.getElementById('volumeSlider');
  const volumeVal = document.getElementById('volumeVal');

  function saveSoundPref() {
    try {
      localStorage.setItem(SOUND_PREF_KEY, JSON.stringify({ muted: audio.muted, volume: audio.volume }));
    } catch (e) {}
  }

  function syncSoundUI() {
    const pct = Math.round(audio.volume * 100);
    const silent = audio.muted || pct <= 0;
    btnSound.textContent = silent ? '🔇 静音' : '🔊 音效';
    btnSound.title = silent ? '音效：关（点击开启）' : '音效：开（点击静音）';
    btnSound.classList.toggle('muted', silent);
    if (volumeSlider) {
      volumeSlider.value = String(pct);
      volumeSlider.style.setProperty('--vol', pct + '%');
    }
    if (volumeVal) volumeVal.textContent = pct + '%';
  }

  btnSound.addEventListener('click', () => {
    if (audio.muted || audio.volume <= 0.001) {
      audio.muted = false;
      if (audio.volume <= 0.001) audio.setVolume(0.85);
      audio.unlock();
      audio.playStone(true); // audible confirmation that sound is back on
    } else {
      audio.muted = true;
    }
    syncSoundUI();
    saveSoundPref();
  });

  if (volumeSlider) {
    volumeSlider.addEventListener('input', (e) => {
      const v = Number(e.target.value) / 100;
      audio.setVolume(v);
      if (v > 0.001 && audio.muted) audio.muted = false;
      syncSoundUI();
      saveSoundPref();
    });
    volumeSlider.addEventListener('change', () => {
      if (!audio.muted && audio.volume > 0.001) {
        audio.unlock();
        audio.playStone(true); // preview at the chosen volume
      }
    });
  }
  syncSoundUI();

  document.querySelectorAll('#diffGrid .diff-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      difficulty = btn.getAttribute('data-diff');
      document.querySelectorAll('#diffGrid .diff-btn').forEach((b) => b.classList.toggle('active', b === btn));
      audio.playTick();
    });
  });

  document.querySelectorAll('.side-row .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      mode = btn.getAttribute('data-mode');
      document.querySelectorAll('.side-row .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      resetGame();
    });
  });

  document.querySelectorAll('.rule-row .rule-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      renjuMode = btn.getAttribute('data-rule') === 'renju';
      document.querySelectorAll('.rule-row .rule-btn').forEach((b) => b.classList.toggle('active', b === btn));
      const subRow = document.getElementById('renjuSubRow');
      if (subRow) subRow.classList.toggle('hidden', !renjuMode);
      if (worker) worker.postMessage({ type: 'set_rules', renjuMode });
      if (localMCTS) localMCTS.setRenjuMode(renjuMode);
      audio.playTick();
      refreshForbiddenMap();
      updateHUD();
      drawBoard();
    });
  });

  const chkShowForbidden = document.getElementById('chkShowForbidden');
  if (chkShowForbidden) {
    chkShowForbidden.addEventListener('change', (e) => {
      showForbiddenMarks = !!e.target.checked;
      drawBoard();
    });
  }

  const btnSwap3 = document.getElementById('btnSwap3');
  if (btnSwap3) {
    btnSwap3.addEventListener('click', () => {
      if (!renjuMode || gameOver || swap3Used || history.length !== 3 || mode === 'ai_vs_ai') return;
      swap3Used = true;
      mode = mode === 'human_black' ? 'human_white' : 'human_black';
      document.querySelectorAll('.side-row .seg-btn').forEach((b) => {
        b.classList.toggle('active', b.getAttribute('data-mode') === mode);
      });
      forbiddenToast = `⇄ 三手交换完成！您现在改为【${mode === 'human_black' ? '执黑' : '执白'}】`;
      audio.playTick();
      updateHUD();
      setTimeout(() => { forbiddenToast = ''; updateHUD(); }, 2800);
      maybeTriggerAI();
    });
  }

  document.querySelectorAll('.qf-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      loadOpeningPresetById(chip.getAttribute('data-preset'));
    });
  });

  // Modals
  document.getElementById('btnOpenings').addEventListener('click', () => {
    renderOpeningGrid();
    document.getElementById('modalOpenings').classList.remove('hidden');
  });
  document.getElementById('btnModelInfo').addEventListener('click', () => {
    renderMetadataUI();
    document.getElementById('modalModelInfo').classList.remove('hidden');
  });

  document.querySelectorAll('.modal-close').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.getElementById(btn.getAttribute('data-close')).classList.add('hidden');
    });
  });
  document.querySelectorAll('.modal-backdrop').forEach((bd) => {
    bd.addEventListener('click', (ev) => {
      if (ev.target === bd) bd.classList.add('hidden');
    });
  });

  document.querySelectorAll('#openingTabs .tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      currentOpeningTab = btn.getAttribute('data-tab');
      document.querySelectorAll('#openingTabs .tab-btn').forEach((b) => b.classList.toggle('active', b === btn));
      renderOpeningGrid();
    });
  });

  // Init
  window.addEventListener('resize', resizeBoard);
  resizeBoard();
  updateHUD();
  initEngine();
})();
