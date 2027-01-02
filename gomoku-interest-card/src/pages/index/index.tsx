import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Image, ScrollView, Text, View } from '@tarojs/components';
import Taro, { useDidHide, useDidShow, useLoad, useShareAppMessage, useUnload } from '@tarojs/taro';
import { Button } from '@open-dy/vibecoding-sdk-taro/ui/button';
import {
  BookOpen,
  Cpu,
  Eye,
  Grid,
  Moon,
  RotateCcw,
  Share2,
  Shield,
  Sparkles,
  Sun,
  Undo2,
  Volume2,
  VolumeX,
} from '@open-dy/lucide-taro';
import { CustomNavSpace } from '@/components/custom-nav-space';
import manifest from '@/assets/manifest.json';
import {
  CLASSIC_FORMATIONS,
  LANDING_PROFILES,
  MODEL_TRAINING_META,
  OFFICIAL_26,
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
  type CandidateMove,
  type DifficultyKey,
  type ForbiddenCode,
  type OpeningInfo,
  type Player,
} from '@/lib/gomoku-engine';

interface MoveRecord {
  cell: number;
  player: Player;
}

type BoardTouch = { clientX: number; clientY: number };
type BoardTouchEvent = { touches?: BoardTouch[]; changedTouches?: BoardTouch[] };

type PlayMode = 'human_black' | 'human_white' | 'ai_vs_ai';
type ActiveTab = 'play' | 'openings' | 'model';
type OpeningFilter = 'all' | 'formations' | 'direct' | 'indirect';
type BgmTrackId = 'hikaru' | 'wozou' | 'paomo' | 'chunjiao' | 'haikuo' | 'qingtian' | 'off';

const BGM_OPTIONS: Array<{ id: BgmTrackId; label: string; short: string; url: string }> = [
  ...(manifest.bgmTracks || []).map((t) => ({
    id: t.id as BgmTrackId,
    label: t.short,
    short: t.short,
    url: t.url,
  })),
  { id: 'off', label: '关', short: '静音', url: '' },
];

const STARS_15 = new Set(['3-3', '3-11', '7-7', '11-3', '11-11']);
const STARS_11 = new Set(['2-2', '2-8', '5-5', '8-2', '8-8']);

const QUICK_OPENINGS_SHORT: Array<{ id: string; label: string }> = [
  { id: 'd4', label: '花月' },
  { id: 'i7', label: '浦月' },
  { id: 'f_bagua', label: '八卦' },
  { id: 'f_meihua', label: '梅花' },
  { id: 'f_sword', label: '利剑' },
];

const DIFF_CARDS: Array<{ key: DifficultyKey; title: string; sub: string }> = [
  { key: 'easy', title: '初级', sub: '360次 UCB' },
  { key: 'medium', title: '中级', sub: '4000次 UCB' },
  { key: 'hard', title: '高级', sub: '万级 UCB+算杀' },
];

const VOLUME_STEPS = [
  { val: 0, label: '静音' },
  { val: 35, label: '轻柔' },
  { val: 65, label: '适中' },
  { val: 85, label: '清脆' },
  { val: 100, label: '饱满' },
];

const SERIF_STYLE = { fontFamily: '"Songti SC", "STSong", "SimSun", Georgia, serif' };

export default function Index() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('play');
  const [openingFilter, setOpeningFilter] = useState<OpeningFilter>('all');
  const [bgFailed, setBgFailed] = useState(false);
  const [darkTheme, setDarkTheme] = useState(false);
  const [soundEnabled, setSoundEnabled] = useState(true);
  const [soundVolume, setSoundVolume] = useState(85);
  const [bgmTrackId, setBgmTrackId] = useState<BgmTrackId>('chunjiao');
  const [showAudioPanel, setShowAudioPanel] = useState(false);
  const audioPanelTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const keepAudioPanelOpen = useCallback(() => {
    if (audioPanelTimerRef.current) clearTimeout(audioPanelTimerRef.current);
    audioPanelTimerRef.current = setTimeout(() => {
      audioPanelTimerRef.current = null;
      setShowAudioPanel(false);
    }, 2200);
  }, []);
  const toggleAudioPanel = useCallback(() => {
    setShowAudioPanel((prev) => {
      const next = !prev;
      if (audioPanelTimerRef.current) {
        clearTimeout(audioPanelTimerRef.current);
        audioPanelTimerRef.current = null;
      }
      if (next) {
        audioPanelTimerRef.current = setTimeout(() => {
          audioPanelTimerRef.current = null;
          setShowAudioPanel(false);
        }, 2600);
      }
      return next;
    });
  }, []);
  const closeAudioPanel = useCallback(() => {
    if (audioPanelTimerRef.current) {
      clearTimeout(audioPanelTimerRef.current);
      audioPanelTimerRef.current = null;
    }
    setShowAudioPanel(false);
  }, []);

  const [boardSize, setBoardSize] = useState<BoardSize>(15);
  const [difficulty, setDifficulty] = useState<DifficultyKey>('hard');
  const [playMode, setPlayMode] = useState<PlayMode>('human_black');
  const [renjuMode, setRenjuMode] = useState(true);
  const [showForbiddenMarks, setShowForbiddenMarks] = useState(true);
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [showMoveNums, setShowMoveNums] = useState(false);

  const [board, setBoard] = useState<Uint8Array>(() => createLogicalBoard(15));
  const [history, setHistory] = useState<MoveRecord[]>([]);
  const [currentPlayer, setCurrentPlayer] = useState<Player>(1);
  const [gameOver, setGameOver] = useState(false);
  const [winLine, setWinLine] = useState<number[]>([]);
  const [bannerText, setBannerText] = useState('执黑先手 · 点击交叉点落子');
  const [resultBadge, setResultBadge] = useState('');
  const [handoffTip, setHandoffTip] = useState('');

  const [aiBusy, setAiBusy] = useState(false);
  const [blackWinRate, setBlackWinRate] = useState(0.5);
  const [winRateHistory, setWinRateHistory] = useState<number[]>([0.5]);
  const [candidates, setCandidates] = useState<CandidateMove[]>([]);
  const [hintCell, setHintCell] = useState(-1);
  const [searchMeta, setSearchMeta] = useState('神经网就绪 · 15.5万参数');

  const searchSeqRef = useRef(0);
  const playedBoardRef = useRef<Uint8Array | null>(null);
  const pressRef = useRef<{ r: number; c: number; x: number; y: number; board: Uint8Array } | null>(null);
  const [resumeTurn, setResumeTurn] = useState(false);
  const wasHidden = useRef(false);
  const stoneTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const autoAiTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const warmupTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const blackAudioRef = useRef<Taro.InnerAudioContext | null>(null);
  const whiteAudioRef = useRef<Taro.InnerAudioContext | null>(null);
  const winAudioRef = useRef<Taro.InnerAudioContext | null>(null);
  const bgmPoolRef = useRef<Map<string, Taro.InnerAudioContext>>(new Map());
  const bgmSwitchTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const bgmSeqRef = useRef(0);
  const bgmCurUrlRef = useRef('');
  const bgmTrackRef = useRef<BgmTrackId>(bgmTrackId);
  const soundEnabledRef = useRef(soundEnabled);
  const soundVolumeRef = useRef(soundVolume);
  bgmTrackRef.current = bgmTrackId;
  soundEnabledRef.current = soundEnabled;
  soundVolumeRef.current = soundVolume;

  const stopBgm = useCallback((destroy = false) => {
    bgmSeqRef.current += 1;
    if (bgmSwitchTimerRef.current) {
      clearTimeout(bgmSwitchTimerRef.current);
      bgmSwitchTimerRef.current = null;
    }
    const pool = bgmPoolRef.current;
    const cur = bgmCurUrlRef.current;
    pool.forEach((ctx, url) => {
      try {
        if (destroy || url === cur) {
          ctx.stop();
        } else {
          ctx.pause();
        }
      } catch (_err) {
        /* ignore stop/pause error */
      }
    });
    if (destroy) pool.clear();
    bgmCurUrlRef.current = '';
  }, []);

  const syncBgm = useCallback(
    (trackId: BgmTrackId, vol: number, enabled: boolean) => {
      bgmSeqRef.current += 1;
      if (bgmSwitchTimerRef.current) {
        clearTimeout(bgmSwitchTimerRef.current);
        bgmSwitchTimerRef.current = null;
      }
      // 乐曲“关” / 音量为 0 / 静音：立即停止当前曲目
      if (!enabled || vol <= 0 || trackId === 'off') {
        stopBgm(false);
        return;
      }
      const item = BGM_OPTIONS.find((b) => b.id === trackId);
      if (!item || !item.url) {
        stopBgm(false);
        return;
      }
      const targetUrl = item.url;
      const bgmVol = Math.max(0.06, Math.min(0.85, (vol / 100) * 0.48));
      const pool = bgmPoolRef.current;
      const prevUrl = bgmCurUrlRef.current;
      const sameTrack = prevUrl === targetUrl;

      // 切歌：所有非目标曲目上下文全部停掉，确保同一时刻只有当前曲目在响
      pool.forEach((ctx, url) => {
        if (url === targetUrl) return;
        try {
          ctx.stop();
        } catch (_err) {
          /* ignore */
        }
      });
      bgmCurUrlRef.current = targetUrl;

      try {
        let ctx = pool.get(targetUrl);
        const isNew = !ctx;
        if (!ctx) {
          const created = Taro.createInnerAudioContext();
          // 先给有效 src，再设其他属性（宿主实现更稳）
          created.src = targetUrl;
          created.obeyMuteSwitch = false; // 与落子音效一致：手机静音键开启时也能播放
          created.loop = true;
          let retryCount = 0;
          created.onError((err) => {
            console.warn('[landing] bgm playback error', { trackId, targetUrl, err });
            if (bgmCurUrlRef.current !== targetUrl || retryCount >= 1) return;
            retryCount += 1;
            bgmSwitchTimerRef.current = setTimeout(() => {
              bgmSwitchTimerRef.current = null;
              if (bgmCurUrlRef.current !== targetUrl) return;
              try {
                created.play();
              } catch (_e) {
                /* ignore retry error */
              }
            }, 260);
          });
          pool.set(targetUrl, created);
          ctx = created;
        }

        if (sameTrack && !isNew) {
          // 同一曲目只调音量；只有被暂停（如切后台）时才恢复播放，不从头重播
          ctx.volume = bgmVol;
          const paused = (ctx as unknown as { paused?: boolean }).paused;
          if (paused === true) {
            try {
              ctx.play();
            } catch (_err) {
              /* ignore */
            }
          }
          return;
        }

        ctx.obeyMuteSwitch = false;
        ctx.loop = true;
        ctx.volume = bgmVol;
        // 在用户点击手势内同步开播，不再延迟到 setTimeout，避免丢失音频激活态
        try {
          ctx.seek(0);
        } catch (_err) {
          /* ignore seek */
        }
        ctx.play();
      } catch (err) {
        console.warn('[landing] syncBgm failed', { trackId, err });
      }
    },
    [stopBgm]
  );

  const playSfx = useCallback((kind: 'black' | 'white' | 'win') => {
    if (!soundEnabledRef.current || soundVolumeRef.current <= 0) return;
    const src =
      kind === 'win'
        ? manifest.sfx?.winChime
        : kind === 'white'
          ? manifest.sfx?.stoneWhite
          : manifest.sfx?.stoneBlack;
    if (!src) return;
    try {
      const refObj = kind === 'win' ? winAudioRef : kind === 'white' ? whiteAudioRef : blackAudioRef;
      let ctx = refObj.current;
      if (!ctx) {
        ctx = Taro.createInnerAudioContext();
        ctx.src = src;
        ctx.obeyMuteSwitch = false;
        ctx.onError((err) => {
          console.warn('[landing] audio playback error', { kind, src, err });
        });
        refObj.current = ctx;
      }
      ctx.volume = Math.max(0, Math.min(1, soundVolumeRef.current / 100));
      // 不用 stop() 硬切；直接 play，避免同帧 stop+play 在 iOS/安卓上卡住或静音
      ctx.play();
    } catch (err) {
      console.warn('[landing] playSfx failed', { kind, src, err });
    }
  }, []);

  // 先让 React 提交棋子，再异步播落子声；只播一次，不再重建/硬停音频上下文
  const queueMoveSound = useCallback((kind: 'black' | 'white' | 'win') => {
    playSfx(kind);
  }, [playSfx]);

  const stopAllTimers = useCallback(() => {
    pressRef.current = null;
    if (stoneTimerRef.current) {
      clearTimeout(stoneTimerRef.current);
      stoneTimerRef.current = null;
    }
    searchSeqRef.current += 1;
    if (autoAiTimerRef.current) {
      clearTimeout(autoAiTimerRef.current);
      autoAiTimerRef.current = null;
    }
    setAiBusy(false);
  }, []);

  useEffect(() => {
    warmupTimerRef.current = setTimeout(() => {
      warmupTimerRef.current = null;
      try {
        getSharedGomokuEngine().ensureLoaded();
      } catch (err) {
        console.warn('[landing] warmup failed', err);
      }
      if (soundEnabledRef.current && soundVolumeRef.current > 0 && bgmTrackRef.current !== 'off') {
        syncBgm(bgmTrackRef.current, soundVolumeRef.current, soundEnabledRef.current);
      }
    }, 180);
    return () => {
      stopAllTimers();
      stopBgm(true);
      if (audioPanelTimerRef.current) {
        clearTimeout(audioPanelTimerRef.current);
        audioPanelTimerRef.current = null;
      }
      if (warmupTimerRef.current) {
        clearTimeout(warmupTimerRef.current);
        warmupTimerRef.current = null;
      }
      try {
        blackAudioRef.current?.stop();
        blackAudioRef.current?.destroy();
        blackAudioRef.current = null;
        whiteAudioRef.current?.stop();
        whiteAudioRef.current?.destroy();
        whiteAudioRef.current = null;
        winAudioRef.current?.stop();
        winAudioRef.current?.destroy();
        winAudioRef.current = null;
      } catch (_err) {
        /* ignore destroy error */
      }
    };
  }, [stopAllTimers, stopBgm, syncBgm]);

  useDidShow(() => {
    if (wasHidden.current) {
      wasHidden.current = false;
      setResumeTurn(true);
    }
    if (soundEnabledRef.current && soundVolumeRef.current > 0 && bgmTrackRef.current !== 'off') {
      syncBgm(bgmTrackRef.current, soundVolumeRef.current, soundEnabledRef.current);
    }
  });

  useDidHide(() => {
    wasHidden.current = true;
    stopAllTimers();
    stopBgm(false);
  });

  useUnload(() => {
    stopAllTimers();
    stopBgm(true);
  });

  const effectiveRenju = boardSize === 15 && renjuMode;

  const moveNumMap = useMemo(() => {
    const m = new Map<number, number>();
    history.forEach((h, i) => m.set(h.cell, i + 1));
    return m;
  }, [history]);

  const forbiddenMap = useMemo<Map<number, ForbiddenCode>>(() => {
    if (!effectiveRenju || !showForbiddenMarks || gameOver || currentPlayer !== 1) return new Map();
    return getAllForbiddenMoves(board);
  }, [board, currentPlayer, effectiveRenju, gameOver, showForbiddenMarks]);

  const candidateMap = useMemo(() => {
    const m = new Map<number, CandidateMove>();
    candidates.slice(0, 5).forEach((c) => m.set(c.cell, c));
    return m;
  }, [candidates]);

  const openingInfo = useMemo(() => {
    if (boardSize !== 15 || history.length < 3) return null;
    return recognizeOpening(history.map((m) => m.cell));
  }, [boardSize, history]);

  const winSet = useMemo(() => new Set(winLine), [winLine]);
  const lastMove = history.length > 0 ? history[history.length - 1].cell : -1;

  const isAiTurnFor = useCallback((p: Player, m: PlayMode): boolean => {
    if (m === 'ai_vs_ai') return true;
    if (m === 'human_black') return p === 2;
    return p === 1;
  }, []);

  const runAiMove = useCallback(
    (
      curBoard: Uint8Array,
      curHistory: MoveRecord[],
      turnPlayer: Player,
      curSize: BoardSize,
      curDiff: DifficultyKey,
      curRenju: boolean,
      curMode: PlayMode
    ) => {
      const seq = searchSeqRef.current + 1;
      searchSeqRef.current = seq;
      setAiBusy(true);
      setHintCell(-1);
      const last = curHistory[curHistory.length - 1];
      setBannerText(last && curMode !== 'ai_vs_ai'
        ? `已落 ${cellToAlg(last.cell, curSize)} · AI 思考中`
        : turnPlayer === 1 ? 'AI 执黑推演中…' : 'AI 执白推演中…');

      const engine = getSharedGomokuEngine();
      engine.setRenjuMode(curSize === 15 && curRenju);
      const prevCell = curHistory.length > 0 ? curHistory[curHistory.length - 1].cell : -1;

      engine
        .searchAsync({
          board: curBoard,
          player: turnPlayer,
          lastMove: prevCell,
          difficulty: curDiff,
          boardSize: curSize,
          plyCount: curHistory.length,
          profiles: LANDING_PROFILES,
          isCancelled: () => searchSeqRef.current !== seq,
          onProgress: (prog) => {
            if (searchSeqRef.current !== seq) return;
            setBlackWinRate(prog.blackWinRate);
            setCandidates(prog.candidates);
            setSearchMeta(`推演 ${prog.sims} 变化 · 深 ${prog.maxDepth} 层`);
          },
        })
        .then((res) => {
          if (searchSeqRef.current !== seq) return;
          if (!res || curBoard[res.bestMove] !== 0) throw new Error('无有效应手');
          const mv = res.bestMove;
          const nextBoard = new Uint8Array(curBoard);
          nextBoard[mv] = turnPlayer;
          const nextHistory: MoveRecord[] = [...curHistory, { cell: mv, player: turnPlayer }];
          const nextTurn: Player = turnPlayer === 1 ? 2 : 1;
          const useRenju = curSize === 15 && curRenju;

          setBoard(nextBoard);
          setHistory(nextHistory);
          setCandidates(res.candidates);
          setBlackWinRate(res.blackWinRate);
          setWinRateHistory((prev) => [...prev.slice(-29), res.blackWinRate]);
          setSearchMeta(`${res.reason} · ${res.sims} 变化 · 深 ${res.maxDepth} 层 · ${res.elapsedMs}ms`);
          setAiBusy(false);

          if (checkWinAt(nextBoard, mv, turnPlayer, useRenju)) {
            queueMoveSound('win');
            const line = findWinLine(nextBoard, mv, turnPlayer, useRenju) || [mv];
            setWinLine(line);
            setGameOver(true);
            setBlackWinRate(turnPlayer === 1 ? 1 : 0);
            setWinRateHistory((prev) => [...prev.slice(-29), turnPlayer === 1 ? 1 : 0]);
            const winLabel = turnPlayer === 1 ? '黑棋五连获胜' : '白棋五连获胜';
            setResultBadge(winLabel);
            setBannerText(`${winLabel}（${cellToAlg(mv, curSize)} · 共 ${nextHistory.length} 手）`);
            return;
          }

          if (nextHistory.length >= curSize * curSize) {
            setGameOver(true);
            setResultBadge('和棋');
            setBannerText('棋盘已满 · 双方握手言和');
            return;
          }

          setCurrentPlayer(nextTurn);
          queueMoveSound(turnPlayer === 1 ? 'black' : 'white');
          setBannerText(`AI 落 ${cellToAlg(mv, curSize)} · 轮到${nextTurn === 1 ? '黑方' : '白方'}`);

          if (curMode === 'ai_vs_ai') {
            autoAiTimerRef.current = setTimeout(() => {
              autoAiTimerRef.current = null;
              if (searchSeqRef.current !== seq) return;
              runAiMove(nextBoard, nextHistory, nextTurn, curSize, curDiff, curRenju, curMode);
            }, 220);
          }
        })
        .catch((err) => {
          console.warn('[landing] ai search failed', err);
          if (searchSeqRef.current === seq) {
            setAiBusy(false);
            setBannerText('推演中断，请点击棋盘继续');
          }
        });
    },
    [queueMoveSound]
  );

  // 返回前台时只恢复被打断的 AI 回合，提示分析不应代替玩家落子。
  useEffect(() => {
    if (!resumeTurn) return;
    setResumeTurn(false);
    if (wasHidden.current || gameOver || aiBusy || autoAiTimerRef.current) return;
    if (isAiTurnFor(currentPlayer, playMode)) {
      runAiMove(board, history, currentPlayer, boardSize, difficulty, renjuMode, playMode);
    } else {
      setBannerText(currentPlayer === 1 ? '轮到黑方落子' : '轮到白方落子');
    }
  }, [aiBusy, board, boardSize, currentPlayer, difficulty, gameOver, history, isAiTurnFor, playMode, renjuMode, resumeTurn, runAiMove]);

  const resetMatch = useCallback(
    (opts?: {
      nextSize?: BoardSize;
      nextMode?: PlayMode;
      nextRenju?: boolean;
      nextDiff?: DifficultyKey;
      presetCells?: number[];
      presetLabel?: string;
    }) => {
      stopAllTimers();
      const nextSize = opts?.nextSize ?? boardSize;
      const nextMode = opts?.nextMode ?? playMode;
      const nextRenju = opts?.nextRenju ?? (nextSize === 15 ? renjuMode : false);
      const nextDiff = opts?.nextDiff ?? difficulty;

      const freshBoard = createLogicalBoard(nextSize);
      const freshHistory: MoveRecord[] = [];
      let turn: Player = 1;
      let over = false;
      let foundWinLine: number[] = [];
      let resBadge = '';

      if (opts?.presetCells && opts.presetCells.length > 0) {
        const useR = nextSize === 15 && nextRenju;
        for (const cell of opts.presetCells) {
          if (cell < 0 || cell >= 225 || freshBoard[cell] !== 0) continue;
          freshBoard[cell] = turn;
          freshHistory.push({ cell, player: turn });
          if (checkWinAt(freshBoard, cell, turn, useR)) {
            over = true;
            foundWinLine = findWinLine(freshBoard, cell, turn, useR) || [cell];
            resBadge = turn === 1 ? '黑棋五连获胜' : '白棋五连获胜';
            break;
          }
          turn = turn === 1 ? 2 : 1;
        }
      }

      const engine = getSharedGomokuEngine();
      engine.setRenjuMode(nextSize === 15 && nextRenju);
      engine.clearTree();

      setBoardSize(nextSize);
      setPlayMode(nextMode);
      setRenjuMode(nextRenju);
      setDifficulty(nextDiff);
      setBoard(freshBoard);
      setHistory(freshHistory);
      setCurrentPlayer(turn);
      setGameOver(over);
      setWinLine(foundWinLine);
      setResultBadge(resBadge);
      setCandidates([]);
      setHintCell(-1);
      setBlackWinRate(0.5);
      setWinRateHistory([0.5]);
      setSearchMeta('神经网就绪 · 15.5万参数');

      if (over) {
        setBannerText(`${resBadge} · 共 ${freshHistory.length} 手`);
        return;
      }

      if (opts?.presetLabel) {
        setBannerText(`已摆阵：${opts.presetLabel} · 轮到${turn === 1 ? '黑方' : '白方'}`);
      } else {
        setBannerText(
          nextSize === 11
            ? '11路自由快棋 · 轮到黑方'
            : nextRenju
              ? '15路职业RIF禁手 · 轮到黑方'
              : '15路无禁手自由 · 轮到黑方'
        );
      }

      if (isAiTurnFor(turn, nextMode)) {
        autoAiTimerRef.current = setTimeout(() => {
          autoAiTimerRef.current = null;
          runAiMove(freshBoard, freshHistory, turn, nextSize, nextDiff, nextRenju, nextMode);
        }, 160);
      }
    },
    [boardSize, difficulty, isAiTurnFor, playMode, renjuMode, runAiMove, stopAllTimers]
  );

  useLoad((params: Record<string, string | undefined>) => {
    if (!params || !params.fromCard) return;
    const nextSize: BoardSize = params.size === '11' ? 11 : 15;
    const nextDiff: DifficultyKey =
      params.diff === 'easy' || params.diff === 'medium' || params.diff === 'hard'
        ? params.diff
        : 'hard';
    const nextRenju = nextSize === 15 ? params.renju !== '0' : false;
    const rawMoves = params.moves
      ? params.moves
          .split('.')
          .map((n) => Number(n))
          .filter((n) => Number.isInteger(n) && n >= 0 && n < 225)
      : [];

    resetMatch({
      nextSize,
      nextDiff,
      nextRenju,
      nextMode: 'human_black',
      presetCells: rawMoves,
      presetLabel: rawMoves.length > 0 ? `兴趣卡第 ${rawMoves.length} 手` : undefined,
    });
    if (rawMoves.length > 0) {
      setHandoffTip(`已同步兴趣卡棋局（${nextSize}×${nextSize} · 第 ${rawMoves.length} 手）`);
    } else {
      setHandoffTip('');
    }
  });

  useShareAppMessage(({ from }) => {
    if (from !== 'button') return {};
    const compactMoves = history.map((m) => m.cell).join('.');
    return {
      title: openingInfo
        ? `天元智弈五子棋 · 来破「${openingInfo.name}」（15.5万参数 AlphaZero AI）`
        : '天元智弈五子棋 · 挑战 15.5万参数 AlphaZero UCB 神经网 AI',
      targetType: 2,
      path: `/pages/index/index?fromCard=1&size=${boardSize}&diff=${difficulty}&renju=${effectiveRenju ? '1' : '0'}${compactMoves ? `&moves=${compactMoves}` : ''}`,
    };
  });

  const handleCellClick = useCallback(
    (r: number, c: number) => {
      if (wasHidden.current || gameOver || aiBusy || autoAiTimerRef.current) return;
      if (isAiTurnFor(currentPlayer, playMode)) {
        runAiMove(board, history, currentPlayer, boardSize, difficulty, renjuMode, playMode);
        return;
      }
      if (playedBoardRef.current === board) return;
      const cell = localToCell(r, c, boardSize);
      if (board[cell] !== 0) {
        setBannerText(`${cellToAlg(cell, boardSize)} 已有棋子，请换点`);
        return;
      }

      if (effectiveRenju && currentPlayer === 1) {
        const forbid = checkForbiddenMove(board, cell);
        if (forbid) {
          if (showForbiddenMarks) {
            setBannerText(`禁手拦截：${cellToAlg(cell, boardSize)} 为${forbiddenLabel(forbid)}`);
            return;
          }
          const nextBoard = new Uint8Array(board);
          nextBoard[cell] = 1;
          setBoard(nextBoard);
          setHistory((prev) => [...prev, { cell, player: 1 }]);
          setGameOver(true);
          setBlackWinRate(0);
          setResultBadge('黑方触禁判负');
          setBannerText(`裁判判负：黑落 ${cellToAlg(cell, boardSize)} 触发${forbiddenLabel(forbid)}，白胜`);
          return;
        }
      }

      playedBoardRef.current = board;
      const nextBoard = new Uint8Array(board);
      nextBoard[cell] = currentPlayer;
      const nextHistory: MoveRecord[] = [...history, { cell, player: currentPlayer }];
      const nextTurn: Player = currentPlayer === 1 ? 2 : 1;

      setBoard(nextBoard);
      setHistory(nextHistory);
      setHintCell(-1);

      if (checkWinAt(nextBoard, cell, currentPlayer, effectiveRenju)) {
        queueMoveSound('win');
        const line = findWinLine(nextBoard, cell, currentPlayer, effectiveRenju) || [cell];
        setWinLine(line);
        setGameOver(true);
        const finalWr = currentPlayer === 1 ? 1 : 0;
        setBlackWinRate(finalWr);
        setWinRateHistory((prev) => [...prev.slice(-29), finalWr]);
        const label = currentPlayer === 1 ? '黑棋五连获胜' : '白棋五连获胜';
        setResultBadge(label);
        setBannerText(`${label}（${cellToAlg(cell, boardSize)} · 共 ${nextHistory.length} 手）`);
        return;
      }

      if (nextHistory.length >= boardSize * boardSize) {
        setGameOver(true);
        setResultBadge('和棋');
        setBannerText('棋盘已满 · 双方和棋');
        return;
      }

      setCurrentPlayer(nextTurn);
      queueMoveSound(currentPlayer === 1 ? 'black' : 'white');
      if (isAiTurnFor(nextTurn, playMode)) {
        runAiMove(nextBoard, nextHistory, nextTurn, boardSize, difficulty, renjuMode, playMode);
      } else {
        setBannerText(`已落 ${cellToAlg(cell, boardSize)} · 轮到${nextTurn === 1 ? '黑方' : '白方'}`);
      }
    },
    [
      aiBusy,
      board,
      boardSize,
      currentPlayer,
      difficulty,
      effectiveRenju,
      gameOver,
      history,
      isAiTurnFor,
      playMode,
      queueMoveSound,
      renjuMode,
      runAiMove,
      showForbiddenMarks,
    ]
  );

  const handleUndo = useCallback(() => {
    if (history.length === 0) return;
    stopAllTimers();
    // 已有应手才退两步。AI 尚未响应时只退刚才的玩家手。
    const lastWasAi = isAiTurnFor(history[history.length - 1].player, playMode);
    const popCount = playMode !== 'ai_vs_ai' && lastWasAi && history.length >= 2 ? 2 : 1;
    const nextHistory = history.slice(0, Math.max(0, history.length - popCount));
    const rebuilt = createLogicalBoard(boardSize);
    nextHistory.forEach((m) => {
      rebuilt[m.cell] = m.player;
    });
    const nextTurn: Player = nextHistory.length % 2 === 0 ? 1 : 2;
    getSharedGomokuEngine().clearTree();

    setBoard(rebuilt);
    setHistory(nextHistory);
    setCurrentPlayer(nextTurn);
    setGameOver(false);
    setWinLine([]);
    setResultBadge('');
    setHintCell(-1);
    setCandidates([]);
    setWinRateHistory((prev) => (prev.length > 1 ? prev.slice(0, Math.max(1, prev.length - 1)) : [0.5]));
    setBannerText(`已悔棋至第 ${nextHistory.length} 手 · 轮到${nextTurn === 1 ? '黑方' : '白方'}`);
    if (isAiTurnFor(nextTurn, playMode)) {
      runAiMove(rebuilt, nextHistory, nextTurn, boardSize, difficulty, renjuMode, playMode);
    }
  }, [boardSize, difficulty, history, isAiTurnFor, playMode, renjuMode, runAiMove, stopAllTimers]);

  const handleHint = useCallback(() => {
    if (gameOver || aiBusy || isAiTurnFor(currentPlayer, playMode)) return;
    const seq = searchSeqRef.current + 1;
    searchSeqRef.current = seq;
    setAiBusy(true);
    setBannerText('AI 宗师正在为您支招推演…');

    const engine = getSharedGomokuEngine();
    engine.setRenjuMode(effectiveRenju);
    engine
      .searchAsync({
        board,
        player: currentPlayer,
        lastMove,
        difficulty: difficulty === 'easy' ? 'medium' : difficulty,
        boardSize,
        plyCount: history.length,
        profiles: LANDING_PROFILES,
        isCancelled: () => searchSeqRef.current !== seq,
      })
      .then((res) => {
        if (searchSeqRef.current !== seq) return;
        if (!res) throw new Error('无有效落点');
        setAiBusy(false);
        setHintCell(res.bestMove);
        setCandidates(res.candidates);
        setBlackWinRate(res.blackWinRate);
        setSearchMeta(`支招推荐 ${cellToAlg(res.bestMove, boardSize)} · ${res.sims} 变化 · ${res.elapsedMs}ms`);
        setBannerText(`AI 支招：推荐落点 ${cellToAlg(res.bestMove, boardSize)}（已金环标出）`);
      })
      .catch((err) => {
        console.warn('[landing] hint failed', err);
        if (searchSeqRef.current === seq) {
          setAiBusy(false);
          setBannerText('支招推演中断，请重试');
        }
      });
  }, [aiBusy, board, boardSize, currentPlayer, difficulty, effectiveRenju, gameOver, history.length, isAiTurnFor, lastMove, playMode]);

  const handleLoadOpening = useCallback(
    (op: OpeningInfo) => {
      setActiveTab('play');
      resetMatch({
        nextSize: 15,
        nextRenju: true,
        nextMode: 'human_black',
        presetCells: op.cells,
        presetLabel: `${op.code} ${op.name}`,
      });
    },
    [resetMatch]
  );

  const allOpenings = useMemo(() => [...OFFICIAL_26, ...CLASSIC_FORMATIONS], []);

  const filteredOpenings = useMemo(() => {
    if (openingFilter === 'formations') return CLASSIC_FORMATIONS;
    if (openingFilter === 'direct') return OFFICIAL_26.filter((o) => o.cat === '直指');
    if (openingFilter === 'indirect') return OFFICIAL_26.filter((o) => o.cat === '斜指');
    return [...CLASSIC_FORMATIONS, ...OFFICIAL_26];
  }, [openingFilter]);

  const myWinPct = useMemo(() => {
    const wr = playMode === 'human_white' ? 1 - blackWinRate : blackWinRate;
    return (wr * 100).toFixed(1);
  }, [blackWinRate, playMode]);

  const aiWinPct = useMemo(() => {
    const wr = playMode === 'human_white' ? blackWinRate : 1 - blackWinRate;
    return (wr * 100).toFixed(1);
  }, [blackWinRate, playMode]);

  const blackPctInt = Math.round(Math.max(1, Math.min(99, blackWinRate * 100)));
  const lines = useMemo(() => Array.from({ length: boardSize }, (_, i) => i), [boardSize]);
  const colLabels = useMemo(() => Array.from({ length: boardSize }, (_, i) => String.fromCharCode(65 + i)), [boardSize]);
  const starSet = boardSize === 15 ? STARS_15 : STARS_11;
  const halfStepPct = 50 / boardSize;
  const lineSpanPct = ((boardSize - 1) / boardSize) * 100;

  // Unified 4-color Oriental Chess Studio tokens (Parchment / Walnut Ink / Kaya Amber Gold / Seal Cinnabar)
  const pageBgColor = darkTheme ? '#181410' : '#EFE5D2';
  const surfaceBg = darkTheme ? 'rgba(34, 27, 21, 0.84)' : 'rgba(250, 244, 232, 0.78)';
  const hairlineBorder = darkTheme ? '1px solid rgba(226, 183, 110, 0.22)' : '1px solid rgba(138, 94, 38, 0.22)';
  const inkMain = darkTheme ? '#F6EBDA' : '#261B11';
  const inkSub = darkTheme ? '#C8B69A' : '#6A533B';
  const goldAccent = darkTheme ? '#E6B769' : '#A66618';

  return (
    <View className="relative flex h-screen flex-col overflow-hidden" style={{ backgroundColor: pageBgColor }}>
      {!bgFailed && manifest.heroBg ? (
        <Image
          src={manifest.heroBg}
          mode="aspectFill"
          className="fixed left-0 top-0 h-full w-full"
          style={{ opacity: darkTheme ? 0.14 : 0.62, zIndex: 0 }}
          onError={() => setBgFailed(true)}
        />
      ) : null}

      <View className="relative flex h-full flex-1 flex-col overflow-hidden" style={{ zIndex: 2 }}>
        <CustomNavSpace />

        {/* 固定紧凑顶部栏（品牌印章 + 音效/深浅/分享 + 细线标签，首屏零挤占棋盘） */}
        <View className="shrink-0 px-3.5 pb-1.5 pt-0.5">
          <View className="relative">
          <View className="flex flex-row items-center justify-between gap-2">
            <View className="min-w-0 flex-1 flex flex-row items-center gap-2">
              <Image
                src={manifest.appIcon}
                mode="aspectFill"
                className="h-8 w-8 shrink-0 rounded-lg"
                style={{ border: '1px solid rgba(181, 116, 32, 0.45)' }}
              />
              <View className="min-w-0 flex-1 overflow-hidden">
                <View className="flex flex-row items-center gap-1 overflow-hidden">
                  <Text className="whitespace-nowrap font-black leading-none" style={{ ...SERIF_STYLE, color: inkMain, fontSize: '16px' }}>
                    天元智弈
                  </Text>
                  <Text
                    className="whitespace-nowrap font-bold leading-none"
                    style={{ ...SERIF_STYLE, color: inkSub, fontSize: '10px' }}
                  >
                    （五子棋）
                  </Text>
                </View>
                <Text className="mt-1 block truncate whitespace-nowrap font-medium leading-none" style={{ color: inkSub, fontSize: '11px' }}>
                  15.5万参 · 381万局 · UCB
                </Text>
              </View>
            </View>

            <View className="flex shrink-0 flex-row items-center gap-1">
              <View
                className="flex h-7 shrink-0 flex-row items-center gap-1 rounded-full px-1.5"
                style={{ backgroundColor: surfaceBg, border: hairlineBorder }}
                onClick={toggleAudioPanel}
              >
                {soundEnabled && soundVolume > 0 ? (
                  <Volume2 size={13} color={goldAccent} strokeWidth={2.2} />
                ) : (
                  <VolumeX size={13} color={inkSub} strokeWidth={2.2} />
                )}
                <Text className="whitespace-nowrap text-xs font-bold" style={{ color: inkMain }}>
                  {!soundEnabled || soundVolume <= 0
                    ? '静音'
                    : bgmTrackId === 'off'
                      ? '乐曲关'
                      : BGM_OPTIONS.find((b) => b.id === bgmTrackId)?.short || '春娇'}
                </Text>
              </View>

              <View
                className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full"
                style={{ backgroundColor: surfaceBg, border: hairlineBorder }}
                onClick={() => setDarkTheme((v) => !v)}
              >
                {darkTheme ? (
                  <Sun size={13} color="#F3C452" strokeWidth={2.2} />
                ) : (
                  <Moon size={13} color="#6E4921" strokeWidth={2.2} />
                )}
              </View>

              <Button
                openType="share"
                variant="outline"
                size="sm"
                className="h-7 shrink-0 rounded-full border-amber-900/25 bg-amber-50/85 px-1.5 text-amber-950"
              >
                <View className="flex flex-row items-center gap-1">
                  <Share2 size={12} color="#5E3B10" strokeWidth={2.2} />
                  <Text className="text-xs font-bold text-amber-950">分享</Text>
                </View>
              </Button>
            </View>
          </View>

          {/* 按需展开的轻音乐曲目切换 + 音量控制面板（紧凑双单行，零换行、零裁切） */}
          {showAudioPanel ? (
            <View
              className="absolute left-0 right-0 top-full z-30 mt-1.5 flex flex-col gap-1.5 rounded-xl px-2.5 py-1.5"
              style={{ backgroundColor: darkTheme ? 'rgba(34, 27, 21, 0.98)' : 'rgba(250, 244, 232, 0.99)', border: hairlineBorder, boxShadow: '0 8px 20px rgba(56, 36, 12, 0.22)' }}
            >
              <View className="flex flex-row items-center justify-between">
                <Text className="text-xs font-bold" style={{ color: inkSub }}>背景乐曲与音量</Text>
                <View
                  className="rounded-full px-2.5 py-0.5"
                  style={{ backgroundColor: '#2A2016', border: '1px solid #B87824' }}
                  onClick={closeAudioPanel}
                >
                  <Text className="whitespace-nowrap text-xs font-bold" style={{ color: '#F9E6BE' }}>完成</Text>
                </View>
              </View>
              <View className="flex flex-row items-center justify-between gap-1.5">
                <Text className="w-8 shrink-0 text-xs font-bold" style={{ color: inkSub }}>
                  乐曲
                </Text>
                <View className="flex flex-1 flex-row flex-wrap items-center gap-0.5">
                  {BGM_OPTIONS.map((tr) => {
                    const active = bgmTrackId === tr.id;
                    return (
                      <View
                        key={tr.id}
                        className="flex items-center justify-center rounded-full px-1.5 py-0.5"
                        style={{
                          backgroundColor: active ? '#2A2016' : 'transparent',
                          border: active ? '1px solid #B87824' : hairlineBorder,
                        }}
                        onClick={() => {
                          keepAudioPanelOpen();
                          setBgmTrackId(tr.id);
                          bgmTrackRef.current = tr.id;
                          const nextVol =
                            tr.id !== 'off' && (!soundEnabledRef.current || soundVolumeRef.current <= 0)
                              ? 85
                              : soundVolumeRef.current;
                          if (tr.id !== 'off' && (!soundEnabledRef.current || soundVolumeRef.current <= 0)) {
                            setSoundVolume(nextVol);
                            setSoundEnabled(true);
                            soundVolumeRef.current = nextVol;
                            soundEnabledRef.current = true;
                          }
                          syncBgm(tr.id, nextVol, soundEnabledRef.current);
                        }}
                      >
                        <Text className="whitespace-nowrap text-xs font-bold" style={{ color: active ? '#F9E6BE' : inkSub }}>
                          {tr.label}
                        </Text>
                      </View>
                    );
                  })}
                </View>
              </View>

              <View className="flex flex-row items-center justify-between gap-1.5">
                <Text className="w-8 shrink-0 text-xs font-bold" style={{ color: inkSub }}>
                  音量
                </Text>
                <View className="flex flex-1 flex-row items-center justify-between gap-1">
                  {VOLUME_STEPS.map((st) => {
                    const active = (soundEnabled ? soundVolume : 0) === st.val;
                    return (
                      <View
                        key={st.val}
                        className="flex flex-1 items-center justify-center rounded-full py-0.5"
                        style={{
                          backgroundColor: active ? '#2A2016' : 'transparent',
                          border: active ? '1px solid #B87824' : hairlineBorder,
                        }}
                        onClick={() => {
                          keepAudioPanelOpen();
                          setSoundVolume(st.val);
                          setSoundEnabled(st.val > 0);
                          soundVolumeRef.current = st.val;
                          soundEnabledRef.current = st.val > 0;
                          syncBgm(bgmTrackRef.current, st.val, st.val > 0);
                          if (st.val > 0) {
                            playSfx('black');
                          } else {
                            if (stoneTimerRef.current) clearTimeout(stoneTimerRef.current);
                            stoneTimerRef.current = null;
                            for (const ref of [blackAudioRef, whiteAudioRef, winAudioRef]) {
                              try { ref.current?.pause(); } catch (err) {
                                console.warn('[landing] mute sound failed', err);
                              }
                            }
                          }
                        }}
                      >
                        <Text className="whitespace-nowrap text-xs font-bold" style={{ color: active ? '#F9E6BE' : inkSub }}>
                          {st.label}
                        </Text>
                      </View>
                    );
                  })}
                </View>
              </View>
            </View>
          ) : null}
          </View>

          {/* 细线下划线式 Top Tabs（无厚重白卡片套娃） */}
          <View
            className="mt-1.5 flex flex-row"
            style={{ borderBottom: hairlineBorder }}
          >
            {(
              [
                { id: 'play', label: '对弈棋盘', icon: Grid },
                { id: 'openings', label: '26开局与阵法', icon: BookOpen },
                { id: 'model', label: 'AI训练档案', icon: Cpu },
              ] as const
            ).map((tab) => {
              const IconComp = tab.icon;
              const on = activeTab === tab.id;
              return (
                <View
                  key={tab.id}
                  className="flex flex-1 flex-row items-center justify-center gap-1 py-2"
                  style={{
                    borderBottom: on ? '2px solid #B57420' : '2px solid transparent',
                  }}
                  onClick={() => setActiveTab(tab.id)}
                >
                  <IconComp size={13} color={on ? goldAccent : inkSub} strokeWidth={2.2} />
                  <Text
                    className="whitespace-nowrap text-xs"
                    style={{
                      color: on ? inkMain : inkSub,
                      fontWeight: on ? 800 : 600,
                    }}
                  >
                    {tab.label}
                  </Text>
                </View>
              );
            })}
          </View>
        </View>

        <ScrollView scrollY className="min-h-0 flex-1 px-2 pb-5">
          {activeTab === 'play' ? (
            <View className="relative flex flex-col gap-1.5 pb-4 pt-0.5">
              {handoffTip ? (
                <View
                  className="absolute left-0 right-0 top-0 z-20 flex flex-row items-center justify-between rounded-lg px-2.5 py-1.5"
                  style={{ backgroundColor: 'rgba(252, 246, 233, 0.97)', border: '1px solid rgba(181, 116, 32, 0.46)', boxShadow: '0 4px 12px rgba(60, 40, 16, 0.16)' }}
                >
                  <Text className="text-xs font-bold" style={{ color: inkMain }}>{handoffTip}</Text>
                  <Text className="text-xs font-bold" style={{ color: goldAccent }} onClick={() => setHandoffTip('')}>
                    收起
                  </Text>
                </View>
              ) : null}

              {/* 精炼围棋同款双色胜率条（空盘紧凑不占位，落子后自动展开走势柱） */}
              <View className="px-0.5 py-0.5">
                <View className="flex flex-row items-baseline justify-between">
                  <View className="flex flex-row items-baseline gap-1">
                    <Text className="text-xs font-bold" style={{ color: inkSub }}>
                      {playMode === 'human_white' ? '你(白)' : '你(黑)'}
                    </Text>
                    <Text className="text-base font-black" style={{ ...SERIF_STYLE, color: inkMain }}>
                      {`${myWinPct}%`}
                    </Text>
                  </View>

                  <Text
                    className="mx-2 flex-1 truncate text-center text-xs font-semibold"
                    style={{ color: resultBadge ? '#B23A2E' : inkSub }}
                  >
                    {resultBadge || bannerText}
                  </Text>

                  <View className="flex flex-row items-baseline gap-1">
                    <Text className="text-base font-black" style={{ ...SERIF_STYLE, color: goldAccent }}>
                      {`${aiWinPct}%`}
                    </Text>
                    <Text className="text-xs font-bold" style={{ color: inkSub }}>
                      {playMode === 'human_white' ? 'AI(黑)' : 'AI(白)'}
                    </Text>
                  </View>
                </View>

                <View className="mt-1.5 flex h-1.5 w-full flex-row overflow-hidden rounded-full" style={{ backgroundColor: 'rgba(138, 94, 38, 0.22)' }}>
                  <View className="h-full" style={{ width: `${blackPctInt}%`, backgroundColor: '#261B11' }} />
                  <View className="h-full" style={{ width: `${100 - blackPctInt}%`, backgroundColor: '#C88D36' }} />
                </View>

                <View
                  className="relative mt-1.5 flex h-8 w-full flex-row items-end gap-1 overflow-hidden rounded-lg px-2 py-1"
                  style={{ backgroundColor: surfaceBg, border: hairlineBorder }}
                >
                  <View
                    className="absolute left-2 right-2"
                    style={{ top: '50%', height: '1px', borderTop: '1px dashed rgba(138, 94, 38, 0.35)' }}
                  />
                  {winRateHistory.length > 1 ? winRateHistory.slice(-24).map((wr, idx, arr) => {
                      const hPct = Math.max(14, Math.min(96, Math.round(wr * 100)));
                      return (
                        <View
                          key={`wr-${idx}`}
                          className="rounded-t-sm"
                          style={{
                            width: '10px',
                            height: `${hPct}%`,
                            backgroundColor: wr >= 0.5 ? '#261B11' : '#C58A34',
                            opacity: idx === arr.length - 1 ? 1 : 0.72,
                          }}
                        />
                      );
                    }) : (
                    <View
                      className="absolute inset-x-2"
                      style={{ bottom: '36%', height: '3px', borderRadius: '2px', backgroundColor: 'rgba(138, 94, 38, 0.24)' }}
                    />
                  )}
                </View>
              </View>

              {/* 黄金榧木主棋盘（首屏 100% 完整展示，15×15 职业盘 ⇄ 11×11 快棋盘） */}
              <View
                className="rounded-2xl p-1"
                style={{
                  backgroundImage: 'linear-gradient(155deg, #6E4921 0%, #452C11 100%)',
                  border: '1px solid rgba(235, 198, 128, 0.45)',
                  boxShadow: '0 10px 24px rgba(42, 24, 8, 0.24)',
                }}
              >
                <View className="mb-0.5 flex flex-row items-center">
                  <View className="mr-0.5 w-3 shrink-0" />
                  <View className="flex flex-1 flex-row px-px">
                    {colLabels.map((ch) => (
                      <View key={`col-${ch}`} className="flex flex-1 items-center justify-center">
                        <Text className="font-bold leading-none" style={{ ...SERIF_STYLE, color: '#F3DCAA', fontSize: '9px' }}>
                          {ch}
                        </Text>
                      </View>
                    ))}
                  </View>
                </View>

                <View className="flex flex-row items-stretch">
                  <View className="mr-0.5 flex w-3 shrink-0 flex-col py-px">
                    {lines.map((r) => (
                      <View key={`rl-${r}`} className="flex flex-1 items-center justify-center">
                        <Text className="font-bold leading-none" style={{ ...SERIF_STYLE, color: '#F3DCAA', fontSize: '8px' }}>
                          {`${boardSize - r}`}
                        </Text>
                      </View>
                    ))}
                  </View>

                  <View
                    className="relative flex-1 overflow-hidden rounded-lg"
                    style={{
                      aspectRatio: '1 / 1',
                      backgroundImage: 'linear-gradient(148deg, #EEC883 0%, #DAA65A 52%, #C1893F 100%)',
                      border: '1px solid rgba(68, 42, 16, 0.45)',
                    }}
                  >
                    <View className="absolute left-0 top-0 h-full w-full" style={{ zIndex: 1 }}>
                      {lines.map((i) => {
                        const posPct = ((i + 0.5) / boardSize) * 100;
                        return (
                          <View
                            key={`lh-${i}`}
                            className="absolute"
                            style={{
                              top: `${posPct}%`,
                              left: `${halfStepPct}%`,
                              width: `${lineSpanPct}%`,
                              height: '1px',
                              backgroundColor: 'rgba(62, 36, 12, 0.72)',
                              transform: 'translateY(-0.5px)',
                            }}
                          />
                        );
                      })}
                      {lines.map((i) => {
                        const posPct = ((i + 0.5) / boardSize) * 100;
                        return (
                          <View
                            key={`lv-${i}`}
                            className="absolute"
                            style={{
                              left: `${posPct}%`,
                              top: `${halfStepPct}%`,
                              height: `${lineSpanPct}%`,
                              width: '1px',
                              backgroundColor: 'rgba(62, 36, 12, 0.72)',
                              transform: 'translateX(-0.5px)',
                            }}
                          />
                        );
                      })}
                    </View>

                    <View
                      className="absolute left-0 top-0 flex h-full w-full flex-col"
                      style={{ zIndex: 2 }}
                      onTouchCancel={() => { pressRef.current = null; }}
                      onTouchEnd={(event) => {
                        // 真机会把轻点合并到滚动容器，松手时校验短按位移。点击事件仍供鼠标和无障碍操作使用。
                        const down = pressRef.current;
                        pressRef.current = null;
                        const { changedTouches, touches } = event as BoardTouchEvent;
                        const up = changedTouches?.[0];
                        if (!down || down.board !== board || !up || touches?.length) return;
                        if (Math.hypot(up.clientX - down.x, up.clientY - down.y) <= 7) {
                          handleCellClick(down.r, down.c);
                        }
                      }}
                    >
                      {lines.map((r) => (
                        <View key={`gr-${r}`} className="flex shrink-0 flex-row" style={{ height: `${100 / boardSize}%` }}>
                          {lines.map((c) => {
                            const cell = localToCell(r, c, boardSize);
                            const v = board[cell];
                            const isStar = starSet.has(`${r}-${c}`);
                            const isLast = cell === lastMove;
                            const isWin = winSet.has(cell);
                            const isHint = v === 0 && cell === hintCell;
                            const isForbid = v === 0 && forbiddenMap.has(cell);
                            const heatCand = v === 0 && showHeatmap ? candidateMap.get(cell) : undefined;
                            const num = moveNumMap.get(cell);
                            return (
                              <View
                                key={`gc-${r}-${c}`}
                                className="relative flex h-full shrink-0 items-center justify-center"
                                style={{ width: `${100 / boardSize}%` }}
                                ariaLabel={`落子 ${cellToAlg(cell, boardSize)}`}
                                hoverClass="bg-amber-950/15"
                                hoverStartTime={0}
                                hoverStayTime={80}
                                onTouchStart={(event) => {
                                  const { touches } = event as BoardTouchEvent;
                                  const touch = touches?.[0];
                                  pressRef.current = touch && touches?.length === 1 && !aiBusy
                                    ? { r, c, x: touch.clientX, y: touch.clientY, board }
                                    : null;
                                }}
                                onClick={() => handleCellClick(r, c)}
                              >
                                {isStar && v === 0 && !isForbid && !heatCand ? (
                                  <View className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: '#3B230C' }} />
                                ) : null}

                                {isForbid ? (
                                  <Text className="font-black" style={{ color: '#B23A2E', fontSize: '9px' }}>
                                    禁
                                  </Text>
                                ) : null}

                                {isHint ? (
                                  <View
                                    className="flex items-center justify-center rounded-full"
                                    style={{
                                      width: '84%',
                                      height: '84%',
                                      backgroundColor: 'rgba(181, 116, 32, 0.28)',
                                      border: '2px solid #7C4A0E',
                                    }}
                                  >
                                    <Text className="font-black" style={{ color: '#261B11', fontSize: '8px' }}>
                                      荐
                                    </Text>
                                  </View>
                                ) : null}

                                {heatCand && !isHint ? (
                                  <View
                                    className="flex items-center justify-center rounded-full"
                                    style={{
                                      width: '86%',
                                      height: '86%',
                                      backgroundColor: 'rgba(181, 116, 32, 0.30)',
                                      border: '1px solid #8A5312',
                                    }}
                                  >
                                    <Text className="font-bold" style={{ color: '#452809', fontSize: '7px' }}>
                                      {`${Math.round(heatCand.winRate * 100)}`}
                                    </Text>
                                  </View>
                                ) : null}

                                {v === 1 || v === 2 ? (
                                  <View
                                    className="flex items-center justify-center rounded-full"
                                    style={{
                                      width: '86%',
                                      height: '86%',
                                      backgroundImage:
                                        v === 1
                                          ? 'radial-gradient(circle at 32% 28%, #6B7280 0%, #24272E 38%, #090A0D 100%)'
                                          : 'radial-gradient(circle at 32% 28%, #FFFFFF 0%, #F4F1EA 55%, #C6BEB0 100%)',
                                      border: isWin
                                        ? '2px solid #F5B938'
                                        : v === 1
                                          ? '1px solid rgba(255,255,255,0.16)'
                                          : '1px solid rgba(72,50,24,0.28)',
                                      boxShadow: isWin
                                        ? '0 0 6px rgba(245,185,56,0.9)'
                                        : '0 2px 3px rgba(32,16,4,0.36)',
                                    }}
                                  >
                                    {showMoveNums && num ? (
                                      <Text
                                        className="font-bold"
                                        style={{
                                          color: v === 1 ? '#FDE68A' : '#261B11',
                                          fontSize: boardSize === 15 ? '8px' : '10px',
                                        }}
                                      >
                                        {`${num}`}
                                      </Text>
                                    ) : isLast ? (
                                      <View
                                        className="h-1 w-1 rounded-full"
                                        style={{
                                          backgroundColor: v === 1 ? '#F3C452' : '#B23A2E',
                                          boxShadow:
                                            v === 1
                                              ? '0 0 3px rgba(243, 196, 82, 0.85)'
                                              : '0 0 3px rgba(178, 58, 46, 0.72)',
                                        }}
                                      />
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
              </View>

              {/* 棋盘底部 3×2 统一宣纸胡桃工具栏（零折行、零游离色） */}
              <View className="grid grid-cols-3 gap-1.5">
                <View
                  className="flex flex-row items-center justify-center gap-1 rounded-xl py-2"
                  style={{ backgroundColor: '#2A2016', border: '1px solid rgba(230, 183, 105, 0.4)' }}
                  onClick={() => resetMatch()}
                >
                  <RotateCcw size={12} color="#F9E6BE" strokeWidth={2.2} />
                  <Text className="whitespace-nowrap text-xs font-bold text-amber-100">新对局</Text>
                </View>
                <View
                  className="flex flex-row items-center justify-center gap-1 rounded-xl py-2"
                  style={{ backgroundColor: surfaceBg, border: hairlineBorder }}
                  onClick={handleUndo}
                >
                  <Undo2 size={12} color={inkMain} strokeWidth={2.2} />
                  <Text className="whitespace-nowrap text-xs font-bold" style={{ color: inkMain }}>悔棋</Text>
                </View>
                <View
                  className="flex flex-row items-center justify-center gap-1 rounded-xl py-2"
                  style={{ backgroundColor: 'rgba(181, 116, 32, 0.16)', border: '1px solid rgba(181, 116, 32, 0.45)' }}
                  onClick={handleHint}
                >
                  <Sparkles size={12} color={goldAccent} strokeWidth={2.2} />
                  <Text className="whitespace-nowrap text-xs font-extrabold" style={{ color: goldAccent }}>AI支招</Text>
                </View>
                <View
                  className="flex flex-row items-center justify-center gap-1 rounded-xl py-2"
                  style={{
                    backgroundColor: showHeatmap ? '#B57420' : surfaceBg,
                    border: showHeatmap ? '1px solid #B57420' : hairlineBorder,
                  }}
                  onClick={() => setShowHeatmap((v) => !v)}
                >
                  <Eye size={12} color={showHeatmap ? '#FFFBEB' : inkMain} strokeWidth={2.2} />
                  <Text className="whitespace-nowrap text-xs font-bold" style={{ color: showHeatmap ? '#FFFBEB' : inkMain }}>
                    选点热图
                  </Text>
                </View>
                <View
                  className="flex flex-row items-center justify-center rounded-xl py-2"
                  style={{
                    backgroundColor: showMoveNums ? '#2A2016' : surfaceBg,
                    border: showMoveNums ? '1px solid #B57420' : hairlineBorder,
                  }}
                  onClick={() => setShowMoveNums((v) => !v)}
                >
                  <Text className="whitespace-nowrap text-xs font-bold" style={{ color: showMoveNums ? '#F9E6BE' : inkMain }}>
                    手数标号
                  </Text>
                </View>
                <View
                  className="flex flex-row items-center justify-center rounded-xl py-2"
                  style={{
                    backgroundColor: boardSize === 11 ? '#B57420' : surfaceBg,
                    border: '1px solid rgba(181, 116, 32, 0.48)',
                  }}
                  onClick={() => resetMatch({ nextSize: boardSize === 15 ? 11 : 15, nextRenju: boardSize === 11 })}
                >
                  <Text className="whitespace-nowrap text-xs font-extrabold" style={{ color: boardSize === 11 ? '#FFFBEB' : goldAccent }}>
                    {boardSize === 15 ? '棋盘 15×15' : '棋盘 11×11'}
                  </Text>
                </View>
              </View>

              {/* 以下采用开放宣纸微底 + 细线分割（拒绝多层白卡套娃） */}
              <View className="mt-1 pt-2.5" style={{ borderTop: hairlineBorder }}>
                <View className="flex flex-row items-center justify-between">
                  <Text className="text-xs font-extrabold" style={{ ...SERIF_STYLE, color: inkMain }}>
                    MCTS · PUCT（UCB）候选推演
                  </Text>
                  <Text className="text-xs font-medium" style={{ color: inkSub }}>{openingInfo ? `${openingInfo.name} · ${searchMeta}` : searchMeta}</Text>
                </View>

                <View className="mt-2 flex flex-row pb-1" style={{ borderBottom: hairlineBorder }}>
                  <Text className="flex-1 text-xs font-bold" style={{ color: inkSub }}>落点</Text>
                  <Text className="flex-1 text-right text-xs font-bold" style={{ color: inkSub }}>访问N</Text>
                  <Text className="flex-1 text-right text-xs font-bold" style={{ color: inkSub }}>先验P</Text>
                  <Text className="flex-1 text-right text-xs font-bold" style={{ color: inkSub }}>价值Q</Text>
                  <Text className="flex-1 text-right text-xs font-bold" style={{ color: inkSub }}>黑胜率</Text>
                </View>
                {candidates.length === 0 ? (
                  <Text className="block py-2.5 text-center text-xs" style={{ color: inkSub }}>
                    落子后实时显示 15.5 万参数神经网络与 UCB 推演变化
                  </Text>
                ) : (
                  <View className="mt-1 flex flex-col gap-0.5">
                    {candidates.slice(0, 5).map((cand, idx) => (
                      <View
                        key={`cand-${cand.cell}`}
                        className="flex flex-row items-center rounded-md px-1 py-1"
                        style={idx === 0 ? { backgroundColor: 'rgba(181, 116, 32, 0.14)' } : undefined}
                      >
                        <Text className="flex-1 text-xs font-black" style={{ color: idx === 0 ? goldAccent : inkMain }}>
                          {cand.alg}
                        </Text>
                        <Text className="flex-1 text-right text-xs font-semibold" style={{ color: inkMain }}>
                          {`${cand.visits}`}
                        </Text>
                        <Text className="flex-1 text-right text-xs" style={{ color: inkSub }}>
                          {`${(cand.prior * 100).toFixed(1)}%`}
                        </Text>
                        <Text className="flex-1 text-right text-xs" style={{ color: inkSub }}>
                          {`${cand.q >= 0 ? '+' : ''}${cand.q.toFixed(2)}`}
                        </Text>
                        <Text className="flex-1 text-right text-xs font-extrabold" style={{ color: goldAccent }}>
                          {`${(cand.blackWinRate * 100).toFixed(1)}%`}
                        </Text>
                      </View>
                    ))}
                  </View>
                )}
              </View>

              {/* AI 难度等级（直接落宣纸面，单层无套娃） */}
              <View className="mt-1 pt-2.5" style={{ borderTop: hairlineBorder }}>
                <Text className="mb-2 block text-xs font-extrabold" style={{ ...SERIF_STYLE, color: inkMain }}>
                  AI 难度等级
                </Text>
                <View className="grid grid-cols-3 gap-2">
                  {DIFF_CARDS.map((d) => {
                    const active = difficulty === d.key;
                    return (
                      <View
                        key={d.key}
                        className="rounded-xl py-2 text-center"
                        style={{
                          backgroundColor: active ? '#2A2016' : surfaceBg,
                          border: active ? '1px solid #C88D36' : hairlineBorder,
                        }}
                        onClick={() => setDifficulty(d.key)}
                      >
                        <Text className="block text-sm font-black" style={{ ...SERIF_STYLE, color: active ? '#F9E6BE' : inkMain }}>
                          {d.title}
                        </Text>
                        <Text className="mt-0.5 block text-xs" style={{ color: active ? '#D7B98A' : inkSub, fontSize: '10px' }}>
                          {d.sub}
                        </Text>
                      </View>
                    );
                  })}
                </View>
              </View>

              {/* 对弈模式、RIF 职业禁手与单行 5 阵快捷摆阵 */}
              <View className="mt-1 pt-2.5" style={{ borderTop: hairlineBorder }}>
                <Text className="mb-2 block text-xs font-extrabold" style={{ ...SERIF_STYLE, color: inkMain }}>
                  对弈模式与职业规则
                </Text>
                <View className="grid grid-cols-3 gap-1.5">
                  {(
                    [
                      { id: 'human_black', label: '执黑先手' },
                      { id: 'human_white', label: '执白后手' },
                      { id: 'ai_vs_ai', label: 'AI 自弈' },
                    ] as const
                  ).map((m) => {
                    const active = playMode === m.id;
                    return (
                      <View
                        key={m.id}
                        className="rounded-xl py-2 text-center"
                        style={{
                          backgroundColor: active ? '#2A2016' : surfaceBg,
                          border: active ? '1px solid #C88D36' : hairlineBorder,
                        }}
                        onClick={() => resetMatch({ nextMode: m.id })}
                      >
                        <Text className="text-xs font-bold" style={{ color: active ? '#F9E6BE' : inkMain }}>
                          {m.label}
                        </Text>
                      </View>
                    );
                  })}
                </View>

                {boardSize === 15 ? (
                  <View className="mt-2 flex flex-col gap-1.5">
                    <View className="grid grid-cols-2 gap-1.5">
                      <View
                        className="flex flex-row items-center justify-center gap-1 rounded-xl py-2"
                        style={{
                          backgroundColor: renjuMode ? 'rgba(178, 58, 46, 0.12)' : surfaceBg,
                          border: renjuMode ? '1px solid rgba(178, 58, 46, 0.45)' : hairlineBorder,
                        }}
                        onClick={() => resetMatch({ nextRenju: true })}
                      >
                        <Shield size={13} color={renjuMode ? '#B23A2E' : inkSub} strokeWidth={2.2} />
                        <Text className="text-xs font-extrabold" style={{ color: renjuMode ? '#B23A2E' : inkSub }}>
                          专业黑先禁手 (RIF)
                        </Text>
                      </View>
                      <View
                        className="flex flex-row items-center justify-center rounded-xl py-2"
                        style={{
                          backgroundColor: !renjuMode ? 'rgba(181, 116, 32, 0.16)' : surfaceBg,
                          border: !renjuMode ? '1px solid rgba(181, 116, 32, 0.48)' : hairlineBorder,
                        }}
                        onClick={() => resetMatch({ nextRenju: false })}
                      >
                        <Text className="text-xs font-extrabold" style={{ color: !renjuMode ? goldAccent : inkSub }}>
                          无禁手自由
                        </Text>
                      </View>
                    </View>

                    {renjuMode ? (
                      <View
                        className="flex flex-row items-center justify-between rounded-xl px-3 py-1.5"
                        style={{ backgroundColor: surfaceBg, border: hairlineBorder }}
                        onClick={() => setShowForbiddenMarks((v) => !v)}
                      >
                        <Text className="text-xs font-semibold" style={{ color: inkMain }}>
                          {showForbiddenMarks ? '明示禁手点（防误触）' : '暗禁裁判模式（触禁直接判负）'}
                        </Text>
                        <Text className="text-xs font-black" style={{ color: '#B23A2E' }}>
                          {showForbiddenMarks ? '已开启' : '已关闭'}
                        </Text>
                      </View>
                    ) : null}
                  </View>
                ) : (
                  <Text className="mt-2 block text-xs font-medium" style={{ color: inkSub }}>
                    11×11 快棋盘自动采用无禁手规则，神经网络内部居中映射与边界隔离推演。
                  </Text>
                )}

                <View className="mt-2.5 flex flex-row items-center gap-1.5">
                  <Text className="shrink-0 text-xs font-bold" style={{ color: inkSub }}>摆阵</Text>
                  <View className="grid flex-1 grid-cols-5 gap-1">
                    {QUICK_OPENINGS_SHORT.map((q) => {
                      const found = allOpenings.find((o) => o.id === q.id);
                      if (!found) return null;
                      return (
                        <View
                          key={q.id}
                          className="rounded-lg py-1.5 text-center"
                          style={{ backgroundColor: surfaceBg, border: hairlineBorder }}
                          onClick={() => handleLoadOpening(found)}
                        >
                          <Text className="whitespace-nowrap text-xs font-bold" style={{ color: inkMain }}>
                            {q.label}
                          </Text>
                        </View>
                      );
                    })}
                  </View>
                </View>
              </View>
            </View>
          ) : null}

          {activeTab === 'openings' ? (
            <View className="flex flex-col gap-2 pb-5 pt-2">
              <View className="flex flex-row flex-wrap gap-1.5 pb-1">
                {(
                  [
                    { id: 'all', label: `全部 (${CLASSIC_FORMATIONS.length + OFFICIAL_26.length})` },
                    { id: 'formations', label: `经典阵法 (${CLASSIC_FORMATIONS.length})` },
                    { id: 'direct', label: '直指13局' },
                    { id: 'indirect', label: '斜指13局' },
                  ] as const
                ).map((chip) => {
                  const on = openingFilter === chip.id;
                  return (
                    <View
                      key={chip.id}
                      className="rounded-full px-3 py-1"
                      style={{
                        backgroundColor: on ? '#2A2016' : surfaceBg,
                        border: on ? '1px solid #C88D36' : hairlineBorder,
                      }}
                      onClick={() => setOpeningFilter(chip.id)}
                    >
                      <Text className="text-xs font-bold" style={{ color: on ? '#F9E6BE' : inkMain }}>
                        {chip.label}
                      </Text>
                    </View>
                  );
                })}
              </View>

              {filteredOpenings.map((op) => (
                <View
                  key={op.id}
                  className="py-2.5"
                  style={{ borderBottom: hairlineBorder }}
                >
                  <View className="flex flex-row items-center justify-between gap-2">
                    <View className="flex flex-row items-center gap-1.5">
                      <View className="rounded px-1.5 py-0.5" style={{ backgroundColor: '#2A2016' }}>
                        <Text className="text-xs font-bold text-amber-200">{op.code}</Text>
                      </View>
                      <Text className="text-sm font-black" style={{ ...SERIF_STYLE, color: inkMain }}>
                        {op.name}
                      </Text>
                      <Text className="text-xs font-bold" style={{ color: goldAccent }}>{op.eval}</Text>
                    </View>
                    <View
                      className="rounded-full px-3 py-1"
                      style={{ backgroundColor: '#B57420' }}
                      onClick={() => handleLoadOpening(op)}
                    >
                      <Text className="text-xs font-extrabold text-amber-50">摆阵开练</Text>
                    </View>
                  </View>
                  <Text className="mt-1 block text-xs leading-5" style={{ color: inkSub }}>{op.desc}</Text>
                  <Text className="mt-0.5 block text-xs font-semibold" style={{ color: goldAccent }}>
                    {`着法：${op.moves.map((m) => m.toUpperCase()).join(' → ')}`}
                  </Text>
                </View>
              ))}
            </View>
          ) : null}

          {activeTab === 'model' ? (
            <View className="flex flex-col gap-3 pb-5 pt-2">
              <View className="grid grid-cols-2 gap-2">
                {[
                  { label: '模型参数量', val: `${MODEL_TRAINING_META.params.toLocaleString()} 参` },
                  { label: '权重体积', val: `${MODEL_TRAINING_META.weightsKb} KB (FP16)` },
                  { label: '训练局面（含D4）', val: '381.1 万局' },
                  { label: '对基准引擎评估', val: `${MODEL_TRAINING_META.vsHeuristicWr}% 胜率` },
                ].map((stat) => (
                  <View
                    key={stat.label}
                    className="rounded-xl p-2.5"
                    style={{ backgroundColor: surfaceBg, border: hairlineBorder }}
                  >
                    <Text className="block text-xs font-semibold" style={{ color: inkSub }}>{stat.label}</Text>
                    <Text className="mt-1 block text-base font-black" style={{ ...SERIF_STYLE, color: inkMain }}>
                      {stat.val}
                    </Text>
                  </View>
                ))}
              </View>

              <View className="pt-2.5" style={{ borderTop: hairlineBorder }}>
                <Text className="block text-sm font-black" style={{ ...SERIF_STYLE, color: inkMain }}>
                  神经网络与 AlphaZero PUCT（UCB）搜索
                </Text>
                <Text className="mt-1 block text-xs leading-5" style={{ color: inkSub }}>
                  {MODEL_TRAINING_META.architecture}
                </Text>
                <View className="mt-2 rounded-xl p-2.5" style={{ backgroundColor: surfaceBg, border: hairlineBorder }}>
                  <Text className="block text-xs font-extrabold" style={{ color: goldAccent }}>
                    UCB(s, a) = Q(s, a) + c_puct · P(s, a) · √N(s) / (1 + N(s, a))
                  </Text>
                  <Text className="mt-1 block text-xs" style={{ color: inkSub }}>
                    融合 26 开局职业防线库、KataGo FPU、Zobrist 置换表、10–14 层 VCF/VCT 攻防算杀（2500 节点防守推演）与活三/四三必防校验。
                  </Text>
                </View>
              </View>

              <View className="pt-2.5" style={{ borderTop: hairlineBorder }}>
                <Text className="block text-sm font-black" style={{ ...SERIF_STYLE, color: inkMain }}>
                  两阶段训练：人类与职业谱打底 → 自博弈进化
                </Text>
                <Text className="mt-1 block text-xs leading-5" style={{ color: inkSub }}>
                  {`第 0 代先以 ${MODEL_TRAINING_META.totalPositions.toLocaleString()} 个真实局面（Gomocup 22.27万 + RIF 26开局 21.86万 + 人类实战 3.50万，D4增广 381.1万）监督训练，验证集 Top-1 达 ${MODEL_TRAINING_META.slTop1}%、Top-3 达 ${MODEL_TRAINING_META.slTop3}%；随后开展 4 代 MCTS 自博弈强化学习并打擂台晋级。`}
                </Text>

                <View className="mt-2 flex flex-col gap-1.5">
                  {MODEL_TRAINING_META.rlGenerations.map((g) => (
                    <View
                      key={g.gen}
                      className="flex flex-row items-center justify-between py-1.5"
                      style={{ borderBottom: hairlineBorder }}
                    >
                      <View className="flex-1 pr-2">
                        <Text className="block text-xs font-extrabold" style={{ color: inkMain }}>{g.gen}</Text>
                        <Text className="block text-xs" style={{ color: inkSub }}>{g.desc}</Text>
                      </View>
                      <View className="items-end">
                        <Text className="block text-xs font-black" style={{ color: goldAccent }}>{`胜率 ${g.wrHeur}`}</Text>
                        <Text className="block text-xs" style={{ color: inkSub }}>{`Top1 ${g.top1}`}</Text>
                      </View>
                    </View>
                  ))}
                </View>
              </View>

              <View className="pt-2.5" style={{ borderTop: hairlineBorder }}>
                <Text className="block text-sm font-black" style={{ ...SERIF_STYLE, color: inkMain }}>
                  职业赛场 RIF 黑先禁手规则
                </Text>
                <Text className="mt-1.5 block text-xs leading-5" style={{ color: inkSub }}>
                  1. 成五优先：黑方一子恰好连成五子直接获胜，优先于三三、四四禁手判定。
                </Text>
                <Text className="mt-1 block text-xs leading-5" style={{ color: inkSub }}>
                  2. 长连禁手：黑方连成六子及以上判禁手；白方无任何禁手，五子及以上均胜。
                </Text>
                <Text className="mt-1 block text-xs leading-5" style={{ color: inkSub }}>
                  3. 四四禁手：黑方一子同时形成两个及以上四（含同线分断双冲四）判禁手。
                </Text>
                <Text className="mt-1 block text-xs leading-5" style={{ color: inkSub }}>
                  4. 三三禁手：黑方一子同时形成两个及以上真活三（含递归排除假活三）判禁手。
                </Text>
              </View>
            </View>
          ) : null}
        </ScrollView>
      </View>
    </View>
  );
}
