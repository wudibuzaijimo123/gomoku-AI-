/**
 * openings.js - Complete 26 Official RIF Renju Openings + Classic Folk Formations
 * Includes D4 symmetry-invariant live opening recognition and interactive formation presets!
 * Coordinates verified directly against the official RIF RenjuNet XML database.
 */
(function (root) {
  'use strict';

  const BSIZE = 15;

  function algToCell(s) {
    const str = s.trim().toLowerCase();
    const col = str.charCodeAt(0) - 97;
    const rowNum = parseInt(str.slice(1), 10);
    const row = 15 - rowNum;
    return row * BSIZE + col;
  }

  function cellToAlg(cell) {
    const r = (cell / BSIZE) | 0;
    const c = cell % BSIZE;
    return String.fromCharCode(65 + c) + String(15 - r);
  }

  function transformCell(cell, sym) {
    let r = (cell / BSIZE) | 0;
    let c = cell % BSIZE;
    const rot = sym & 3;
    const flip = (sym >> 2) & 1;
    if (flip) c = BSIZE - 1 - c;
    for (let k = 0; k < rot; k++) {
      const nr = c;
      const nc = BSIZE - 1 - r;
      r = nr;
      c = nc;
    }
    return r * BSIZE + c;
  }

  const OFFICIAL_26 = [
    // 13 Direct Openings (直指开局: H8, H9, ...)
    { id: 'd1', code: '直1', name: '寒星局', en: 'Kansei', cat: '直指', eval: '黑优', moves: ['h8', 'h9', 'h10'], desc: '黑3紧顶白2外侧，强行争夺纵线主导权，攻防变化极为丰富。' },
    { id: 'd2', code: '直2', name: '溪月局', en: 'Keigetsu', cat: '直指', eval: '黑强优', moves: ['h8', 'h9', 'i10'], desc: '黑3马步斜跃，兼具纵横双线进攻弹性，职业棋坛常见必胜变。' },
    { id: 'd3', code: '直3', name: '疏星局', en: 'Sosei', cat: '直指', eval: '平衡', moves: ['h8', 'h9', 'j10'], desc: '黑3大斜远跳，棋形舒展，中盘牵制力强，攻守平衡。' },
    { id: 'd4', code: '直4', name: '花月局', en: 'Kagetsu', cat: '直指', eval: '黑必胜名局', moves: ['h8', 'h9', 'i9'], desc: '五子棋最著名的两大必胜开局之一！黑棋贴身展开，易形成连环四三杀。' },
    { id: 'd5', code: '直5', name: '残月局', en: 'Zangetsu', cat: '直指', eval: '黑强优', moves: ['h8', 'h9', 'j9'], desc: '黑3飞压右翼，后续易成交叉活三与斜线冲四联动。' },
    { id: 'd6', code: '直6', name: '雨月局', en: 'Ugetsu', cat: '直指', eval: '黑优', moves: ['h8', 'h9', 'i8'], desc: '黑3平连成横二，棋形厚重稳健，先手连攻节奏极强。' },
    { id: 'd7', code: '直7', name: '金星局', en: 'Kinsei', cat: '直指', eval: '黑略优', moves: ['h8', 'h9', 'j8'], desc: '黑3横跳一格，留有中间嵌点，白棋需谨慎封锁外势。' },
    { id: 'd8', code: '直8', name: '松月局', en: 'Shogetsu', cat: '直指', eval: '平衡名局', moves: ['h8', 'h9', 'h7'], desc: '黑3向下紧连，经典均衡开局，考验双方中盘算力与做棋功底。' },
    { id: 'd9', code: '直9', name: '丘月局', en: 'Kyugetsu', cat: '直指', eval: '黑优', moves: ['h8', 'h9', 'i7'], desc: '黑3斜连右下，灵活多变，擅长在下半盘构筑复合攻势。' },
    { id: 'd10', code: '直10', name: '新月局', en: 'Shingetsu', cat: '直指', eval: '黑强优', moves: ['h8', 'h9', 'j7'], desc: '黑3马步右下展开，攻势凶猛且暗藏多路跳活三。' },
    { id: 'd11', code: '直11', name: '瑞星局', en: 'Zuisei', cat: '直指', eval: '平衡名局', moves: ['h8', 'h9', 'h6'], desc: '黑3纵跳留空，被誉为最耐人寻味的均衡定式之一，职业赛常客。' },
    { id: 'd12', code: '直12', name: '山月局', en: 'Sangetsu', cat: '直指', eval: '平衡', moves: ['h8', 'h9', 'i6'], desc: '黑3大马步向南拓展，子力分散但远距离呼应极佳。' },
    { id: 'd13', code: '直13', name: '游星局', en: 'Yusei', cat: '直指', eval: '白可战', moves: ['h8', 'h9', 'j6'], desc: '直指中最远的斜跳开局，子力联系最弱，白棋极易反夺先手。' },

    // 13 Indirect Openings (斜指开局: H8, I9, ...)
    { id: 'i1', code: '斜1', name: '长星局', en: 'Chosei', cat: '斜指', eval: '黑优', moves: ['h8', 'i9', 'j10'], desc: '黑3斜顶白2，如长枪直刺，双方沿主对角线激烈拼杀。' },
    { id: 'i2', code: '斜2', name: '峡月局', en: 'Kyogetsu', cat: '斜指', eval: '黑强优', moves: ['h8', 'i9', 'j9'], desc: '黑3挟击白2右侧，攻势凌厉，白棋防守稍有不慎即遭速杀。' },
    { id: 'i3', code: '斜3', name: '恒星局', en: 'Kosei', cat: '斜指', eval: '黑优', moves: ['h8', 'i9', 'j8'], desc: '黑3平跳两格，与天元遥相呼应，中盘空间宽广。' },
    { id: 'i4', code: '斜4', name: '水月局', en: 'Suigetsu', cat: '斜指', eval: '黑优', moves: ['h8', 'i9', 'j7'], desc: '黑3马步右南展开，走势飘逸，易形成隐蔽的斜线杀机。' },
    { id: 'i5', code: '斜5', name: '流星局', en: 'Ryusei', cat: '斜指', eval: '平衡', moves: ['h8', 'i9', 'j6'], desc: '黑3大斜远攻，变化诡谲复杂，双方均可展开大局攻防。' },
    { id: 'i6', code: '斜6', name: '云月局', en: 'Ungetsu', cat: '斜指', eval: '黑强优', moves: ['h8', 'i9', 'i8'], desc: '黑3紧靠天元右侧，紧凑厚实，先手连攻压迫力极强。' },
    { id: 'i7', code: '斜7', name: '浦月局', en: 'Hogetsu', cat: '斜指', eval: '黑必胜名局', moves: ['h8', 'i9', 'i7'], desc: '与花月齐名的斜指最强必胜开局！黑棋斜连如虹，杀招层出不穷。' },
    { id: 'i8', code: '斜8', name: '岚月局', en: 'Rangetsu', cat: '斜指', eval: '黑优', moves: ['h8', 'i9', 'i6'], desc: '黑3南向跳步，蓄力待发，擅长通过局部缠斗拉开战线。' },
    { id: 'i9', code: '斜9', name: '银月局', en: 'Gingetsu', cat: '斜指', eval: '黑优', moves: ['h8', 'i9', 'h7'], desc: '黑3竖连天元下方，攻守兼备，白棋需严防纵横交叉进攻。' },
    { id: 'i10', code: '斜10', name: '明星局', en: 'Myojo', cat: '斜指', eval: '黑优', moves: ['h8', 'i9', 'h6'], desc: '黑3纵跳留眼，布局稳重，后续易于构筑外围包围网。' },
    { id: 'i11', code: '斜11', name: '斜月局', en: 'Shagetsu', cat: '斜指', eval: '平衡名局', moves: ['h8', 'i9', 'g7'], desc: '黑3与白2对称斜连，斜指中最经典的平衡名局，考验深度搜索。' },
    { id: 'i12', code: '斜12', name: '名月局', en: 'Meigetsu', cat: '斜指', eval: '黑略优', moves: ['h8', 'i9', 'g6'], desc: '黑3向西南马步舒展，格局开阔，战术腾挪空间大。' },
    { id: 'i13', code: '斜13', name: '彗星局', en: 'Suisei', cat: '斜指', eval: '白优', moves: ['h8', 'i9', 'f6'], desc: '26局中对黑棋最不利的远跳局，白棋可直接反攻夺取胜势。' },
  ];

  const CLASSIC_FORMATIONS = [
    {
      id: 'f_bagua',
      code: '阵法',
      name: '八卦阵 · 马步连环',
      en: 'Bagua Array',
      cat: '经典阵法',
      eval: '攻守兼备',
      moves: ['h8', 'i9', 'j7', 'h9', 'g6', 'i8', 'f8', 'g9'],
      desc: '传统民间最负盛名的马步联防阵法，每子互成日字呼应，防守滴水不漏且暗藏反杀。',
    },
    {
      id: 'f_meihua',
      code: '阵法',
      name: '梅花阵 · 五瓣中宫',
      en: 'Plum Blossom',
      cat: '经典阵法',
      eval: '控场强阵',
      moves: ['h8', 'h9', 'g9', 'i8', 'i7', 'g7', 'g8', 'i9'],
      desc: '以天元为蕊、四角交错布防，兼具斜线与正线多路接应，常用于全盘压制与陷阱诱导。',
    },
    {
      id: 'f_kagetsu_win',
      code: '必胜谱',
      name: '花月必胜 · 强攻变',
      en: 'Kagetsu Attack',
      cat: '必胜定式',
      eval: '黑棋猛攻',
      moves: ['h8', 'h9', 'i9', 'j10', 'i8', 'g8', 'g7'],
      desc: '花月局最具代表性的强攻定式，黑棋多点发力直指四三绝杀，体验 AlphaZero 攻防算力！',
    },
    {
      id: 'f_hogetsu_win',
      code: '必胜谱',
      name: '浦月必胜 · 主攻变',
      en: 'Hogetsu Attack',
      cat: '必胜定式',
      eval: '黑棋猛攻',
      moves: ['h8', 'i9', 'i7', 'h9', 'g8', 'f9', 'j8'],
      desc: '浦月局经典主攻型，斜纵交织压迫白棋防线，是检验 AI 精准解杀与反击能力的试金石。',
    },
    {
      id: 'f_sword',
      code: '阵法',
      name: '利剑阵 · 斜锋直指',
      en: 'Sword Formation',
      cat: '经典阵法',
      eval: '锐利突击',
      moves: ['h8', 'h9', 'i9', 'j10', 'g7', 'f6', 'i7'],
      desc: '沿主对角线构筑锋锐矛头并辅以侧翼护锋，以快打慢，专破散漫防守。',
    },
    {
      id: 'f_snake',
      code: '阵法',
      name: '一字长蛇 · 破阵战',
      en: 'Long Snake',
      cat: '经典阵法',
      eval: '正面交锋',
      moves: ['h8', 'h9', 'i8', 'g8', 'j8', 'k8', 'i7'],
      desc: '横向一字排开施压并借机向纵斜两翼变阵，适合练习如何破解“直冲猛打”的民间套路。',
    },
    {
      id: 'f_swallow',
      code: '阵法',
      name: '燕阵 · 双翼展翅',
      en: 'Swallow Array',
      cat: '经典阵法',
      eval: '灵动反击',
      moves: ['h8', 'h9', 'g7', 'i9', 'i7', 'h7', 'f8'],
      desc: '双翼对称舒展的机动阵型，进可合围成双活三，退可封锁外围连攻线路。',
    },
  ];

  // Precompute cell indices
  for (const op of OFFICIAL_26) {
    op.cells = op.moves.map(algToCell);
  }
  for (const fm of CLASSIC_FORMATIONS) {
    fm.cells = fm.moves.map(algToCell);
  }

  /**
   * D4 Symmetry-invariant real-time opening recognizer!
   * Recognizes any of the 26 official openings (when move 0 is center H8 and moves >= 3)
   * or any loaded classic formation!
   */
  function recognizeOpening(historyCells) {
    if (!historyCells || historyCells.length < 3) return null;

    // First check longer classic formations if exact prefix matches under any D4 symmetry
    if (historyCells.length >= 5) {
      for (const fm of CLASSIC_FORMATIONS) {
        if (historyCells.length >= fm.cells.length) {
          for (let sym = 0; sym < 8; sym++) {
            let ok = true;
            for (let i = 0; i < fm.cells.length; i++) {
              if (transformCell(fm.cells[i], sym) !== historyCells[i]) {
                ok = false;
                break;
              }
            }
            if (ok) return fm;
          }
        }
      }
    }

    // Check all 26 official openings on the first 3 moves (with center translation if played slightly off-center!)
    const m0 = historyCells[0];
    const r0 = (m0 / BSIZE) | 0;
    const c0 = m0 % BSIZE;
    const dr = 7 - r0;
    const dc = 7 - c0;

    // Shift first 3 moves so move 0 lands at H8 (7,7)
    const shifted = [];
    for (let i = 0; i < 3; i++) {
      const r = ((historyCells[i] / BSIZE) | 0) + dr;
      const c = (historyCells[i] % BSIZE) + dc;
      if (r < 0 || r >= BSIZE || c < 0 || c >= BSIZE) return null;
      shifted.push(r * BSIZE + c);
    }

    for (const op of OFFICIAL_26) {
      for (let sym = 0; sym < 8; sym++) {
        if (
          transformCell(op.cells[0], sym) === shifted[0] &&
          transformCell(op.cells[1], sym) === shifted[1] &&
          transformCell(op.cells[2], sym) === shifted[2]
        ) {
          return op;
        }
      }
    }
    return null;
  }

  const exportsObj = {
    algToCell,
    cellToAlg,
    transformCell,
    OFFICIAL_26,
    CLASSIC_FORMATIONS,
    recognizeOpening,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportsObj;
  } else {
    root.GomokuOpenings = exportsObj;
  }
})(typeof self !== 'undefined' ? self : globalThis);
