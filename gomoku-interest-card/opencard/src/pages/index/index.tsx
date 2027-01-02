import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Button, Image, Text, View } from '@tarojs/components';
import { useCardTaro, useDidHide, useDidShow, useUnload } from '@tarojs/taro';
import {
  resolveNavigateMiniProgramEnvType,
  type NavigateMiniProgramEnvType,
} from '@open-dy/vibecoding-sdk-opencard/interest-card/runtime/opencard';
import manifest from '@/assets/manifest.json';
import { useImmersiveSafeArea } from '@/hooks/useImmersiveSafeArea';
import {
  CARD_PROFILES,
  cellToAlg,
  checkForbiddenMove,
  checkWinAt,
  createLogicalBoard,
  findWinLine,
  forbiddenLabel,
  getAllForbiddenMoves,
  getSharedGomokuEngine,
  localToCell,
  recognizeOpening,
  type BoardSize,
  type DifficultyKey,
  type ForbiddenCode,
  type Player,
} from '@/lib/gomoku-engine';
import './index.css';

interface MoveRecord {
  cell: number;
  player: Player;
}

const STARS_15 = new Set(['3-3', '3-11', '7-7', '11-3', '11-11']);
const STARS_11 = new Set(['2-2', '2-8', '5-5', '8-2', '8-8']);

const DIFF_LIST: Array<{ key: DifficultyKey; short: string }> = [
  { key: 'easy', short: '初级' },
  { key: 'medium', short: '中级' },
  { key: 'hard', short: '高级' },
];

export default function Index() {
  const safe = useImmersiveSafeArea();
  const [envVersion, setEnvVersion] = useState<NavigateMiniProgramEnvType>();
  const [bgFailed, setBgFailed] = useState(false);

  const [boardSize, setBoardSize] = useState<BoardSize>(15);
  const [difficulty, setDifficulty] = useState<DifficultyKey>('hard');
  const [board, setBoard] = useState<Uint8Array>(() => createLogicalBoard(15));
  const [history, setHistory] = useState<MoveRecord[]>([]);
  const [visible, setVisible] = useState(true);
  const [retryNeeded, setRetryNeeded] = useState(false);
  const [statusNote, setStatusNote] = useState('执黑先手 · 点格即下');
  const [result, setResult] = useState<'playing' | 'black_win' | 'white_win' | 'draw'>('playing');
  const [winLine, setWinLine] = useState<number[]>([]);
  const [blackWinRate, setBlackWinRate] = useState(0.5);
  const [simsInfo, setSimsInfo] = useState('');

  const searchSeqRef = useRef(0);
  const warmupTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const taroRef = useRef<any>(null);
  const audioRef = useRef<Record<'black' | 'white' | 'win', any>>({} as Record<'black' | 'white' | 'win', any>);
  const sfxTimersRef = useRef<Array<ReturnType<typeof setTimeout>>>([]);
  useCardTaro((taro) => {
    taroRef.current = taro;
    const resolved = resolveNavigateMiniProgramEnvType(taro);
    setEnvVersion((prev) => prev ?? resolved);
  });

  // 落子音效：首次点击时在真实手势中按需创建（先设有效 src 再设其他属性），
  // 创建后只 play 不再 stop/destroy，避免 iOS/安卓原生音频桥接阻塞界面。
  const ensureAudio = useCallback(() => {
    const taro = taroRef.current;
    if (!taro || typeof taro.createInnerAudioContext !== 'function') return;
    const make = (key: 'black' | 'white' | 'win', src?: string) => {
      if (!src || audioRef.current[key]) return;
      try {
        const ctx = taro.createInnerAudioContext();
        ctx.src = src;
        ctx.obeyMuteSwitch = false;
        ctx.onError((err: unknown) => {
          console.warn('[opencard] sfx error', key, err);
        });
        audioRef.current[key] = ctx;
      } catch (err) {
        console.warn('[opencard] sfx init failed', key, err);
      }
    };
    make('black', manifest.sfx?.stoneBlack);
    make('white', manifest.sfx?.stoneWhite);
    make('win', manifest.sfx?.winChime);
  }, []);

  const queueSfx = useCallback((kind: 'black' | 'white' | 'win') => {
    const timer = setTimeout(() => {
      sfxTimersRef.current = sfxTimersRef.current.filter((t) => t !== timer);
      const ctx = audioRef.current[kind];
      if (!ctx) return;
      try {
        ctx.volume = kind === 'win' ? 0.92 : 0.82;
        ctx.play();
      } catch (err) {
        console.warn('[opencard] sfx play failed', kind, err);
      }
    }, 34);
    sfxTimersRef.current.push(timer);
  }, []);

  useEffect(() => {
    return () => {
      sfxTimersRef.current.forEach((t) => clearTimeout(t));
      sfxTimersRef.current = [];
      (['black', 'white', 'win'] as const).forEach((k) => {
        try {
          audioRef.current[k]?.stop?.();
          audioRef.current[k]?.destroy?.();
        } catch (_err) {
          /* ignore */
        }
      });
      audioRef.current = {} as Record<'black' | 'white' | 'win', any>;
    };
  }, []);

  // Warm up V2 154.8K model after first paint so Actual FMP stays zero-blocked
  useEffect(() => {
    warmupTimerRef.current = setTimeout(() => {
      warmupTimerRef.current = null;
      try {
        getSharedGomokuEngine().ensureLoaded();
      } catch (err) {
        console.warn('[opencard] v2 warmup failed', err);
      }
    }, 180);
    return () => {
      searchSeqRef.current += 1;
      if (warmupTimerRef.current) {
        clearTimeout(warmupTimerRef.current);
        warmupTimerRef.current = null;
      }
    };
  }, []);

  useDidHide(() => {
    searchSeqRef.current += 1;
    setVisible(false);
  });
  useDidShow(() => setVisible(true));
  useUnload(() => { searchSeqRef.current += 1; });

  // 黑棋已下、白棋未回时，即使切到后台或搜索中断，也不能再下一颗黑棋。
  const whiteToMove = result === 'playing' && history.length % 2 === 1;
  const thinking = whiteToMove && !retryNeeded;
  const renjuActive = boardSize === 15;

  const forbiddenMap = useMemo<Map<number, ForbiddenCode>>(() => {
    if (!renjuActive || result !== 'playing' || whiteToMove) return new Map();
    return getAllForbiddenMoves(board);
  }, [board, renjuActive, result, whiteToMove]);

  const openingInfo = useMemo(() => {
    if (boardSize !== 15 || history.length < 3) return null;
    return recognizeOpening(history.map((m) => m.cell));
  }, [boardSize, history]);

  const winSet = useMemo(() => new Set(winLine), [winLine]);
  const lastMove = history.length > 0 ? history[history.length - 1].cell : -1;

  const startFreshGame = useCallback((nextSize: BoardSize) => {
    searchSeqRef.current += 1;
    sfxTimersRef.current.forEach((t) => clearTimeout(t));
    sfxTimersRef.current = [];
    const engine = getSharedGomokuEngine();
    engine.setRenjuMode(nextSize === 15);
    engine.clearTree();
    setBoardSize(nextSize);
    setBoard(createLogicalBoard(nextSize));
    setHistory([]);
    setRetryNeeded(false);
    setResult('playing');
    setWinLine([]);
    setBlackWinRate(0.5);
    setSimsInfo('');
    setStatusNote(nextSize === 15 ? '执黑先手 · 职业RIF禁手' : '11路快棋 · 无禁手自由');
  }, []);

  const handleToggleSize = useCallback(() => {
    const nextSize: BoardSize = boardSize === 15 ? 11 : 15;
    startFreshGame(nextSize);
  }, [boardSize, startFreshGame]);

  const handleSelectDifficulty = useCallback((key: DifficultyKey) => {
    setDifficulty(key);
  }, []);

  const handleCellClick = useCallback(
    (r: number, c: number) => {
      if (!visible || !safe.ready || result !== 'playing') return;
      if (whiteToMove) {
        if (retryNeeded) setRetryNeeded(false);
        return;
      }
      const cell = localToCell(r, c, boardSize);
      if (board[cell] !== 0) {
        setStatusNote(`${cellToAlg(cell, boardSize)} 已有棋子，请换点`);
        return;
      }

      // Enforce official RIF forbidden moves for Black on 15x15
      if (renjuActive) {
        const forbid = checkForbiddenMove(board, cell);
        if (forbid) {
          setStatusNote(`黑方禁手：${forbiddenLabel(forbid)}`);
          return;
        }
      }

      // 在真实点击手势中初始化音频上下文，棋子渲染完成后再播放
      ensureAudio();
      const nextBoard = new Uint8Array(board);
      nextBoard[cell] = 1;
      const nextHistory: MoveRecord[] = [...history, { cell, player: 1 }];
      setBoard(nextBoard);
      setHistory(nextHistory);
      queueSfx('black');

      if (checkWinAt(nextBoard, cell, 1, renjuActive)) {

        const line = findWinLine(nextBoard, cell, 1, renjuActive) || [cell];
        setWinLine(line);
        setResult('black_win');
        setBlackWinRate(1.0);
        setStatusNote(`黑棋五连获胜 · 第 ${nextHistory.length} 手`);
        queueSfx('win');
        return;
      }


      const maxCells = boardSize * boardSize;
      if (nextHistory.length >= maxCells) {
        setResult('draw');
        setStatusNote('棋盘已满 · 双方和棋');
        return;
      }

      setStatusNote(`黑落 ${cellToAlg(cell, boardSize)} · AI 思考中`);
    },
    [board, boardSize, ensureAudio, history, queueSfx, renjuActive, result, retryNeeded, safe.ready, visible, whiteToMove]
  );

  useEffect(() => {
    if (!visible || !thinking) return;
    const seq = ++searchSeqRef.current;
    const maxCells = boardSize * boardSize;
    setStatusNote(`黑落 ${cellToAlg(lastMove, boardSize)} · AI 思考中`);
    const engine = getSharedGomokuEngine();
    engine.setRenjuMode(renjuActive);

    engine
      .searchAsync({
        board,
        player: 2,
        lastMove,
        difficulty,
        boardSize,
        plyCount: history.length,
        profiles: CARD_PROFILES,
        isCancelled: () => searchSeqRef.current !== seq,
        onProgress: (prog) => {
          if (searchSeqRef.current !== seq) return;
          setBlackWinRate(prog.blackWinRate);
        },
      })
      .then((res) => {
        if (searchSeqRef.current !== seq) return;
        if (!res || board[res.bestMove] !== 0) throw new Error('无有效应手');
        const aiCell = res.bestMove;
        const afterBoard = new Uint8Array(board);
        afterBoard[aiCell] = 2;
        const afterHistory: MoveRecord[] = [...history, { cell: aiCell, player: 2 }];

        setBoard(afterBoard);
        setHistory(afterHistory);
        setBlackWinRate(res.blackWinRate);
        const simTag =
          res.reason === '必防冲四' ||
          res.reason === '必防活三/四三' ||
          res.reason === '五连绝杀' ||
          res.reason === '天元开局'
            ? res.reason
            : res.reason === '26开局定式'
              ? '定式防线'
              : res.reason === 'VCF连冲算杀'
                ? 'VCF算杀'
                : res.reason === 'VCT活三绝杀'
                  ? 'VCT绝杀'
                  : `${res.sims}推演`;
        setSimsInfo(simTag);
        queueSfx('white');

        if (checkWinAt(afterBoard, aiCell, 2, renjuActive)) {

          const line = findWinLine(afterBoard, aiCell, 2, renjuActive) || [aiCell];
          setWinLine(line);
          setResult('white_win');
          setBlackWinRate(0.0);
          setStatusNote(`白棋五连获胜 · 第 ${afterHistory.length} 手`);
          queueSfx('win');
          return;
        }

        if (afterHistory.length >= maxCells) {
          setResult('draw');
          setStatusNote('棋盘已满 · 双方和棋');
          return;
        }
        setStatusNote(aiCell === 112 ? 'AI 落天元 · 轮到黑棋' : `AI 第${afterHistory.length}手应战 · 轮到黑棋`);
      })
      .catch((err) => {
        console.warn('[opencard] ai search failed', err);
        if (searchSeqRef.current === seq) {
          setRetryNeeded(true);
          setStatusNote('推演中断，点棋盘重试');
        }
      });
    return () => { searchSeqRef.current += 1; };
  }, [board, boardSize, difficulty, history, lastMove, queueSfx, renjuActive, thinking, visible]);

  const targetPath = useMemo(() => {
    const compactMoves = history.map((m) => m.cell).join('.');
    const base = `pages/index/index?fromCard=1&size=${boardSize}&diff=${difficulty}&renju=${renjuActive ? '1' : '0'}`;
    return compactMoves ? `${base}&moves=${compactMoves}` : base;
  }, [boardSize, difficulty, history, renjuActive]);

  const blackPct = Math.round(Math.max(1, Math.min(99, blackWinRate * 100)));
  const whitePct = 100 - blackPct;
  const lines = useMemo(() => Array.from({ length: boardSize }, (_, i) => i), [boardSize]);
  const starSet = boardSize === 15 ? STARS_15 : STARS_11;
  const halfStepPct = 50 / boardSize;
  const lineSpanPct = ((boardSize - 1) / boardSize) * 100;

  const rightSafe = Math.max(58, Math.ceil(safe.right));
  const leftSafe = Math.max(12, Math.ceil(safe.left));

  const openingLineText = safe.ready ? statusNote : '棋盘定位中…';
  const ruleBadgeText = boardSize === 15 ? '15路·RIF禁手' : '11路·自由快棋';
  const blackWrLabel = `黑(你) ${blackPct}%`;
  const whiteWrLabel = `白(AI) ${whitePct}%`;
  const moveMetaText = [
    `第${history.length}手`,
    lastMove >= 0 ? cellToAlg(lastMove, boardSize) : '',
    openingInfo?.name,
    thinking ? '' : simsInfo,
  ].filter(Boolean).join(' · ');
  const sizeBtnText = boardSize === 15 ? '切11×11' : '切15×15';
  const ctaText =
    result !== 'playing'
      ? '进落地页复盘胜率与阵法 →'
      : history.length > 0
        ? `带当前第${history.length}手进完整对弈 →`
        : '完整对弈 · 胜率曲线与26开局 →';

  return (
    <View className="widget-root gomoku-root" __lynx_timing_flag="__lynx_timing_actual_fmp">
      {!bgFailed && manifest.heroBg ? (
        <Image
          className="immersive-bg-img"
          src={manifest.heroBg}
          mode="aspectFill"
          onError={() => setBgFailed(true)}
        />
      ) : (
        <View className="immersive-bg-fallback" />
      )}
      <View className="immersive-top-scrim" />
      <View className="immersive-bottom-scrim" />

      <View
        className="game-safe"
        style={{
          paddingTop: safe.top + 22,
          paddingBottom: safe.bottom + 8,
          paddingLeft: leftSafe,
          paddingRight: rightSafe,
        }}
      >
        <View className="game-head">
          <View className="head-left">
            <View className="seal-badge">
              <Text className="seal-badge-txt">弈</Text>
            </View>
            <Text className="game-title">天元智弈（五子棋）</Text>
          </View>
          <View className="rule-chip">
            <Text className="rule-chip-txt">{ruleBadgeText}</Text>
          </View>
        </View>

        <View className="wr-panel">
          <View className="wr-top-row">
            <Text className="wr-black-txt">{blackWrLabel}</Text>
            <Text
              className={
                result === 'black_win'
                  ? 'wr-status-txt wr-status-win'
                  : result === 'white_win'
                    ? 'wr-status-txt wr-status-lose'
                    : 'wr-status-txt'
              }
            >
              {openingLineText}
            </Text>
            <Text className="wr-white-txt">{whiteWrLabel}</Text>
          </View>
          <View className="wr-bar-track">
            <View className="wr-bar-black" style={{ width: `${blackPct}%` }} />
            <View className="wr-bar-white" style={{ width: `${whitePct}%` }} />
          </View>
        </View>

        <View className="board-shell">
          <View className="board-wood">
            <View className="board-grid-layer">
              {lines.map((i) => {
                const posPct = ((i + 0.5) / boardSize) * 100;
                return (
                  <View
                    key={`h-${i}`}
                    className="grid-line-h"
                    style={{
                      top: `${posPct}%`,
                      left: `${halfStepPct}%`,
                      width: `${lineSpanPct}%`,
                    }}
                  />
                );
              })}
              {lines.map((i) => {
                const posPct = ((i + 0.5) / boardSize) * 100;
                return (
                  <View
                    key={`v-${i}`}
                    className="grid-line-v"
                    style={{
                      left: `${posPct}%`,
                      top: `${halfStepPct}%`,
                      height: `${lineSpanPct}%`,
                    }}
                  />
                );
              })}
            </View>

            <View className="board-cells-layer">
              {lines.map((r) => (
                <View key={`row-${r}`} className="board-row" style={{ height: `${100 / boardSize}%` }}>
                  {lines.map((c) => {
                    const cell = localToCell(r, c, boardSize);
                    const v = board[cell];
                    const isStar = starSet.has(`${r}-${c}`);
                    const isLast = cell === lastMove;
                    const isWinCell = winSet.has(cell);
                    const isForbid = v === 0 && forbiddenMap.has(cell);
                    const alg = cellToAlg(cell, boardSize);
                    return (
                      <View
                        key={`c-${r}-${c}`}
                        className="board-cell"
                        style={{ width: `${100 / boardSize}%` }}
                        ariaLabel={`落子 ${alg}`}
                        hoverClass="board-cell-pressed"
                        hoverStartTime={0}
                        hoverStayTime={80}
                        onClickCatch={(event) => {
                          event.stopPropagation();
                          handleCellClick(r, c);
                        }}
                      >
                        {isStar && v === 0 && !isForbid ? <View className="star-dot" /> : null}
                        {isForbid ? <Text className="forbid-mark">禁</Text> : null}
                        {v === 1 || v === 2 ? (
                          <View
                            className={
                              isWinCell
                                ? v === 1
                                  ? 'stone stone-black stone-win'
                                  : 'stone stone-white stone-win'
                                : v === 1
                                  ? 'stone stone-black'
                                  : 'stone stone-white'
                            }
                          >
                            {isLast ? (
                              <View className={v === 1 ? 'last-dot last-dot-black' : 'last-dot last-dot-white'} />
                            ) : null}
                          </View>
                        ) : null}
                      </View>
                    );
                  })}
                </View>
              ))}
            </View>
          </View>
        </View>

        <View className="ctrl-strip">
          <View className="size-btn" onClick={handleToggleSize}>
            <Text className="size-btn-txt">{sizeBtnText}</Text>
          </View>

          <View className="diff-group">
            {DIFF_LIST.map((item) => {
              const active = difficulty === item.key;
              return (
                <View
                  key={item.key}
                  className={active ? 'diff-item diff-item-on' : 'diff-item'}
                  onClick={() => handleSelectDifficulty(item.key)}
                >
                  <Text className={active ? 'diff-txt diff-txt-on' : 'diff-txt'}>{item.short}</Text>
                </View>
              );
            })}
          </View>

          <View className="reset-btn" onClick={() => startFreshGame(boardSize)}>
            <Text className="reset-btn-txt">重开</Text>
          </View>
        </View>

        <View className="cta-wrap">
          <Text className="meta-caption">{moveMetaText}</Text>
          <Button
            className="game-cta"
            hideBorder
            openType="navigateToMiniProgram"
            disabled={!envVersion}
            data-app-id={APP_ID}
            data-path={targetPath}
            data-env-version={envVersion}
            ariaLabel="进入天元智弈完整对弈落地页"
          >
            <Text className="game-cta-txt">{ctaText}</Text>
          </Button>
        </View>
      </View>
    </View>
  );
}
