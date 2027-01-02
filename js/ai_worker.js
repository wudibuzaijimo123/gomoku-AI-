/**
 * ai_worker.js - Dedicated Web Worker running GomokuNanoNet + Hybrid 10,000+ MCTS-PUCT (UCB)
 * Supports non-blocking Background Pondering ("提前推演上万种可能性") while the human thinks!
 */
'use strict';

importScripts('nn_inference.js?v=17', 'renju_rules.js?v=17', '../models/rif_opening_book.js?v=17', 'mcts_ucb.js?v=17');

let net = null;
let mcts = null;
let ponderTimer = null;
let ponderState = null;

function stopPonder() {
  if (ponderTimer !== null) {
    clearTimeout(ponderTimer);
    ponderTimer = null;
  }
  ponderState = null;
}

function schedulePonderTick() {
  if (!ponderState || !mcts) return;
  ponderTimer = setTimeout(function () {
    ponderTimer = null;
    if (!ponderState || !mcts) return;
    const prog = mcts.ponderStep(
      ponderState.board,
      ponderState.player,
      ponderState.lastMove,
      ponderState.difficulty,
      450
    );
    if (prog) {
      self.postMessage({ type: 'ponder', id: ponderState.id, stats: prog });
      if (prog.totalVisits < 40000) {
        schedulePonderTick();
      }
    }
  }, 12);
}

self.onmessage = function (ev) {
  const msg = ev.data;
  if (!msg || !msg.type) return;

  if (msg.type === 'init') {
    try {
      stopPonder();
      net = new self.GomokuNN.GomokuNanoNetJS();
      if (msg.b64) net.loadFromBase64(msg.b64);
      else if (msg.buffer) net.loadFromArrayBuffer(msg.buffer);
      mcts = new self.GomokuMCTS.AlphaZeroMCTS(net, msg.masterBook || null, msg.rifBook || self.GOMOKU_RIF_BOOK || null);
      self.postMessage({ type: 'ready', paramCount: net.paramCount });
    } catch (err) {
      self.postMessage({ type: 'error', message: String(err && err.message ? err.message : err) });
    }
    return;
  }

  if (msg.type === 'set_rules') {
    stopPonder();
    if (mcts) mcts.setRenjuMode(!!msg.renjuMode);
    return;
  }

  if (msg.type === 'clear') {
    stopPonder();
    if (mcts) mcts.clearTree();
    return;
  }

  if (msg.type === 'stop_ponder') {
    stopPonder();
    return;
  }

  if (msg.type === 'ponder') {
    stopPonder();
    if (!mcts) return;
    if (typeof msg.renjuMode === 'boolean') mcts.setRenjuMode(msg.renjuMode);
    ponderState = {
      id: msg.id,
      board: new Uint8Array(msg.board),
      player: msg.player,
      lastMove: msg.lastMove,
      difficulty: msg.difficulty,
    };
    schedulePonderTick();
    return;
  }

  if (msg.type === 'search') {
    stopPonder();
    if (!mcts) {
      self.postMessage({ type: 'error', id: msg.id, message: 'Model not initialized' });
      return;
    }
    try {
      if (typeof msg.renjuMode === 'boolean') mcts.setRenjuMode(msg.renjuMode);
      const board = new Uint8Array(msg.board);
      const res = mcts.search(
        board,
        msg.player,
        msg.lastMove,
        msg.difficulty,
        msg.plyCount || 0,
        function (prog) {
          self.postMessage({ type: 'progress', id: msg.id, progress: prog });
        }
      );
      self.postMessage({ type: 'result', id: msg.id, result: res });
    } catch (err) {
      self.postMessage({ type: 'error', id: msg.id, message: String(err && err.message ? err.message : err) });
    }
  }
};
