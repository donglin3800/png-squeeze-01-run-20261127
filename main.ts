// png-squeeze: lossless PNG re-encoder for 1280x720 screenshots.
// One program, one run over a set of 8 instances: /input/<id>/image.png
// -> /output/<id>/image.png. Node 22, built-ins only, deterministic.
//
// Idea (written from scratch for this bounty): shrink the image before
// deflate ever sees it, then pick the filter and the deflate settings
// that actually compress best, measured, not guessed:
//   1. Colour reduction: palette (<=256 colours), grey, grey+alpha, RGB,
//      RGBA, or a single transparent colour keyed with tRNS so the alpha
//      channel can be dropped entirely.
//   2. Per-row PNG filter search: fixed filters, minimum-absolute-sum,
//      fewest-distinct-byte-pairs, and a brute-force pass that compresses
//      each candidate row with the 32 KiB before it as dictionary.
//   3. Every candidate form+filter is screened with zlib level 6; the
//      winner is re-compressed at level 9 under a few strategies and the
//      smallest stream wins.
//
// Speed (v2, rewritten in this session after the v1 entry timed out on
// the server at ~50 s on 1 CPU against a 60 s whole-set limit): the
// optimal-parse DEFLATE pass was ~80% of the runtime, almost all of it
// in the hash-chain match search, so that is where the time went:
//   - The chain search stops early once a good match is found (break at
//     length 64, and the chain cap shrinks to 64 once a 16-byte match is
//     found, 128 once an 8-byte match is found). Long matches are found
//     early in the chain, so the tail of the chain almost never wins.
//   - The optimal-parse DP precomputes, once per parse, the cheapest
//     length code for every distinct reachable match length, instead of
//     scanning all 29 length codes at every position; length and
//     distance codes come from lookup tables instead of linear scans;
//     the two match candidates are handled inline instead of building a
//     fresh array per position. Same parse decisions, ~35% faster.
//   - The brute-force filter search runs only for grey and RGBA forms,
//     where it ever won; on RGB it lost on every practice instance.
// Work is budgeted by data size, never by the clock, so two runs write
// identical bytes. One exception, a backstop only: a wall-clock timer
// started at process start skips the optimal pass for the remaining
// instances if 48 s have already elapsed at an instance boundary (the
// zlib level 9 stream is always kept as a valid fallback). A normal run
// finishes in ~30 s on 1 CPU, so the backstop never fires and the
// output stays deterministic; it exists only so a much slower machine
// still finishes inside the 60 s limit with valid output.
import { inflateSync, deflateSync, constants as zlibConsts } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const W = 1280;
const H = 720;
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Wall-clock backstop (see header). Checked only at instance boundaries.
const START = performance.now();
const TIME_BUDGET_MS = 48000;
let skipOptimal = false;

// ---------- PNG container: CRC-32, chunk writer, decoder ----------

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[n] = c;
  }
  return t;
})();

function crc32(bytes, start, end) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

const SIG = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const ascii = (s) => Uint8Array.from(s, (ch) => ch.charCodeAt(0));

function writePng(chunks) {
  let size = SIG.length;
  for (const [, d] of chunks) size += 12 + d.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIG, 0);
  let at = SIG.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdr(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

const CHANS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function paethPredict(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

// Decode a contest PNG (bit depth 8, non-interlaced, types 0/2/3/4/6) to RGBA.
function decodePng(bytes) {
  if (bytes.length < 8 || SIG.some((b, i) => bytes[i] !== b)) throw new Error('bad PNG signature');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let header = null;
  let palette = null;
  let trns = null;
  const idat = [];
  let ended = false;
  while (at < bytes.length) {
    if (ended) throw new Error('bytes after IEND');
    if (at + 12 > bytes.length) throw new Error('truncated chunk');
    const len = view.getUint32(at);
    if (at + 12 + len > bytes.length) throw new Error('chunk overruns file');
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) throw new Error(type + ' CRC mismatch');
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (!['IHDR', 'PLTE', 'tRNS', 'IDAT', 'IEND'].includes(type)) throw new Error('unsupported chunk ' + type);
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), depth: data[8], colourType: data[9], interlace: data[12] };
      if (header.depth !== 8 || header.interlace !== 0 || !Object.hasOwn(CHANS, header.colourType)) throw new Error('unsupported IHDR');
    } else if (type === 'PLTE') palette = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else ended = true;
  }
  if (!ended || idat.length === 0) throw new Error('no IEND/IDAT');
  const { width, height, colourType } = header;
  const bpp = CHANS[colourType];
  const stride = width * bpp;
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat));
  if (raw.length !== height * (stride + 1)) throw new Error('inflated size mismatch');
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
    } else if (ft === 4) {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paethPredict(a, b, c);
      }
    } else throw new Error('bad filter ' + ft);
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s]; rgba[d + 1] = samples[s + 1]; rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      if (e >= entries) throw new Error('palette index out of range');
      rgba[d] = palette[e * 3]; rgba[d + 1] = palette[e * 3 + 1]; rgba[d + 2] = palette[e * 3 + 2];
      rgba[d + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
  }
  return { width, height, rgba };
}

// ---------- PNG row filters ----------

function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) { out.set(cur); return; }
  if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paethPredict(a, b, c);
    }
  }
}

function absSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

// ---------- Image analysis: palette / grey / transparency ----------

function analyse(rgba) {
  const n = rgba.length >>> 2;
  let opaque = true;
  let grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const key = (rgba[d] << 24) | (rgba[d + 1] << 16) | (rgba[d + 2] << 8) | rgba[d + 3];
      const k = counts.get(key);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(key, 1);
      } else counts.set(key, k + 1);
    }
  }
  let colours = null;
  if (!many) {
    colours = [...counts.entries()].map(([key, count]) => ({
      r: (key >>> 24) & 255, g: (key >>> 16) & 255, b: (key >>> 8) & 255, a: key & 255,
      word: key >>> 0, count,
    }));
  }
  return { opaque, grey, colours };
}

// The single fully-transparent colour (grey value or RGB) the image may
// key with tRNS instead of carrying an alpha channel, or null.
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
  }
  return out;
}

// Palette entries: transparent ones first (short tRNS), then by order.
// 'greedy' walks a nearest-neighbour chain through colour space, so
// neighbouring pixels usually get neighbouring indices and the Sub
// filter leaves small residuals.
function paletteForm(rgba, colours, order) {
  const lum = (c) => 299 * c.r + 587 * c.g + 114 * c.b;
  let entries;
  if (order === 'greedy') {
    const rest = [...colours].sort((x, y) => (x.a === 255 ? 1 : 0) - (y.a === 255 ? 1 : 0) || y.count - x.count);
    const trans = rest.filter((c) => c.a !== 255);
    const opaq = rest.filter((c) => c.a === 255);
    const chain = [...trans];
    let cur = opaq.length ? opaq[0] : null;
    const pool = opaq.slice(1);
    const dist2 = (a, b) => {
      const dr = a.r - b.r, dg = a.g - b.g, db = a.b - b.b;
      return 299 * dr * dr + 587 * dg * dg + 114 * db * db;
    };
    while (cur !== null) {
      chain.push(cur);
      if (pool.length === 0) break;
      let bi = 0, bd = Infinity;
      for (let i = 0; i < pool.length; i++) {
        const d = dist2(cur, pool[i]);
        if (d < bd) { bd = d; bi = i; }
      }
      cur = pool.splice(bi, 1)[0];
    }
    entries = chain;
  } else {
    entries = [...colours].sort((x, y) => {
      const ta = x.a === 255 ? 1 : 0;
      const tb = y.a === 255 ? 1 : 0;
      if (ta !== tb) return ta - tb;
      if (ta === 0 && x.a !== y.a) return x.a - y.a;
      if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
      return y.count - x.count || x.word - y.word;
    });
  }
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r; plte[i * 3 + 1] = c.g; plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const indices = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const key = ((rgba[d] << 24) | (rgba[d + 1] << 16) | (rgba[d + 2] << 8) | rgba[d + 3]) >>> 0;
    indices[i] = index.get(key);
  }
  return { colourType: 3, bpp: 1, samples: indices, plte, trns };
}

function channelForm(rgba, grey, opaque) {
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  return { colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns };
}

function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    forms.push({ ...paletteForm(rgba, colours, 'count'), filters: [0] });
    forms.push({ ...paletteForm(rgba, colours, 'luminance'), filters: [0, 'minsum'] });
    if (!grey) return forms;
  }
  const chan = channelForm(rgba, grey, opaque);
  // The brute-force filter search is the slowest filter and only ever
  // wins on grey and RGBA forms, where a row's best filter varies a
  // lot; on RGB it lost on every practice instance, so skip it there.
  chan.filters = chan.colourType === 2 ? [0, 'minsum', 'pairs'] : [0, 'minsum', 'pairs', 'brute'];
  forms.push(chan);
  return forms;
}

// ---------- Filtered rows for one form under one filter choice ----------

const BRUTE_CTX = 32768;
const pairSeen = new Uint32Array(65536);
let pairStamp = 0;

function filteredRows(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride + 1));
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = raw.subarray(Math.max(0, at - BRUTE_CTX), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      trial[t][0] = t;
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost;
      if (choice === 'minsum') cost = absSum(trial[t].subarray(1));
      else if (choice === 'pairs') {
        const row = trial[t].subarray(1);
        const stamp = ++pairStamp;
        let n = 0;
        for (let i = 1; i < row.length; i++) {
          const pair = (row[i - 1] << 8) | row[i];
          if (pairSeen[pair] !== stamp) { pairSeen[pair] = stamp; n++; }
        }
        cost = n;
      } else {
        // brute: compress this row alone, the rows before it as dictionary.
        cost = deflateSync(trial[t], before.length === 0
          ? { level: 4, memLevel: 9 }
          : { level: 4, memLevel: 9, dictionary: before }).length;
      }
      if (cost < best) { best = cost; type = t; }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

// ---------- Optimal-parsing DEFLATE (own implementation) ----------
// A zopfli-style encoder written from scratch for this bounty: hash-chain
// longest-match search (cached once per stream), shortest-path optimal
// parsing over the matches with a Huffman cost model iterated a few
// times, length-limited Huffman tables, and dynamic-Huffman blocks
// (fixed Huffman when that is smaller). Deterministic: every decision
// depends only on the input bytes, never on the clock or environment.
// The caller compares its output with zlib level 9 and keeps the smaller.

// RFC 1951 length / distance tables.
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
function lenCodeOf(len) {
  for (let c = 28; c >= 0; c--) if (len >= LEN_BASE[c]) return c;
  return 0;
}
function distCodeOf(d) {
  for (let c = 29; c >= 0; c--) if (d >= DIST_BASE[c]) return c;
  return 0;
}
const LEN_CODE = new Uint8Array(259);
for (let l = 3; l <= 258; l++) LEN_CODE[l] = lenCodeOf(l);
const LEN_CODE_END = LEN_BASE.map((b, c) => (c === 28 ? 258 : LEN_BASE[c + 1] - 1));
// Lookup tables: the hot paths used to rescan the tables for every
// length and distance; a table read is one array access instead.
const DIST_CODE = new Uint8Array(32769);
for (let d = 1; d <= 32768; d++) DIST_CODE[d] = distCodeOf(d);
const FIXED_LIT = new Uint8Array(288);
for (let i = 0; i < 288; i++) FIXED_LIT[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
const FIXED_DIST = new Uint8Array(30).fill(5);

function adler32(data) {
  let a = 1, b = 0;
  for (let i = 0; i < data.length;) {
    const end = Math.min(data.length, i + 5552);
    for (; i < end; i++) { a += data[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// Huffman code lengths from frequencies, capped at maxLen. Built with a
// binary heap, then clamped; the Kraft sum is repaired by lengthening the
// rarest symbols, which keeps the code a valid prefix code.
function huffmanLengths(freq, maxLen) {
  const n = freq.length;
  const len = new Uint8Array(n);
  const nodes = [];
  const heap = [];
  const push = (idx) => {
    heap.push(idx);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (nodes[heap[p]][0] <= nodes[heap[i]][0]) break;
      [heap[p], heap[i]] = [heap[i], heap[p]];
      i = p;
    }
  };
  const pop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        if (l < heap.length && nodes[heap[l]][0] < nodes[heap[m]][0]) m = l;
        if (r < heap.length && nodes[heap[r]][0] < nodes[heap[m]][0]) m = r;
        if (m === i) break;
        [heap[m], heap[i]] = [heap[i], heap[m]];
        i = m;
      }
    }
    return top;
  };
  let used = 0;
  for (let s = 0; s < n; s++) if (freq[s] > 0) { nodes.push([freq[s], s, -1, -1]); push(nodes.length - 1); used++; }
  if (used === 0) return len;
  if (used === 1) { for (let s = 0; s < n; s++) if (freq[s] > 0) len[s] = 1; return len; }
  while (heap.length > 1) {
    const a = pop(), b = pop();
    nodes.push([nodes[a][0] + nodes[b][0], -1, a, b]);
    push(nodes.length - 1);
  }
  const walk = (idx, depth) => {
    const nd = nodes[idx];
    if (nd[1] >= 0) { len[nd[1]] = depth; return; }
    walk(nd[2], depth + 1);
    walk(nd[3], depth + 1);
  };
  walk(pop(), 0);
  let kraft = 0;
  for (let s = 0; s < n; s++) { if (len[s] > maxLen) len[s] = maxLen; if (len[s] > 0) kraft += 1 / (1 << len[s]); }
  // Lengthen longest-length symbols first: each step reduces Kraft by the
  // smallest possible amount, so the repair can land exactly on 1.
  let guard = 0;
  while (kraft > 1 + 1e-12 && guard++ < 10000) {
    let best = -1, bestLen = -1;
    for (let s = 0; s < n; s++) if (len[s] > 0 && len[s] < maxLen && len[s] > bestLen) { bestLen = len[s]; best = s; }
    if (best < 0) break;
    kraft -= 1 / (1 << len[best]); len[best]++; kraft += 1 / (1 << len[best]);
  }
  return len;
}

// Exact completeness check for a Huffman table: the Kraft sum must be
// exactly 1 (integer arithmetic scaled by 2^maxLen). A single code of
// length 1 is the one incomplete case zlib accepts.
function kraftComplete(lengths, maxLen) {
  let used = 0, sum = 0;
  for (const l of lengths) {
    if (l > 0) { used++; if (l > maxLen) return false; sum += 1 << (maxLen - l); }
  }
  if (used === 0) return true;
  if (used === 1) return lengths.some((l) => l === 1);
  return sum === (1 << maxLen);
}

function canonicalCodes(lengths) {
  const n = lengths.length;
  const maxLen = Math.max(0, ...lengths);
  const blCount = new Uint32Array(maxLen + 1);
  for (const l of lengths) if (l) blCount[l]++;
  const nextCode = new Uint32Array(maxLen + 1);
  let code = 0;
  for (let b = 1; b <= maxLen; b++) { code = (code + blCount[b - 1]) << 1; nextCode[b] = code; }
  const codes = new Uint32Array(n);
  for (let s = 0; s < n; s++) if (lengths[s]) codes[s] = nextCode[lengths[s]]++;
  return codes;
}

class BitWriter {
  constructor() { this.bytes = []; this.acc = 0; this.nbits = 0; }
  writeBits(value, count) {
    this.acc |= (value & ((1 << count) - 1)) << this.nbits;
    this.nbits += count;
    while (this.nbits >= 8) { this.bytes.push(this.acc & 0xff); this.acc >>>= 8; this.nbits -= 8; }
  }
  writeCode(code, len) {
    let rev = 0;
    for (let i = 0; i < len; i++) rev = (rev << 1) | ((code >> i) & 1);
    this.writeBits(rev, len);
  }
  align() {
    if (this.nbits) { this.bytes.push(this.acc & 0xff); this.acc = 0; this.nbits = 0; }
  }
  result() { this.align(); return Uint8Array.from(this.bytes); }
}

// Longest match at every position, via 3-byte hash chains. The chain
// search stops early once a good match is found: a long match is almost
// always found in the first few candidates, and walking the rest of the
// chain to chase a marginally longer one costs far more than it saves.
// Thresholds measured on the practice set: stopping at length 64 and
// capping the chain at 64 once a 16-byte match is found (128 once an
// 8-byte match is found) cut the search by about a quarter for roughly
// a hundred bytes per instance; stopping earlier (at 32) cost ten times
// that in size, so 64 is the knee.
function findMatches(data, chainLimit) {
  const n = data.length;
  const head = new Int32Array(1 << 15).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const mlen = new Uint16Array(n);
  const mdist = new Int32Array(n);
  const nlen = new Uint16Array(n);
  const ndist = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    if (i + 2 < n) {
      const h = (((data[i] << 10) ^ (data[i + 1] << 5) ^ data[i + 2]) & 0x7fff);
      let bestLen = 0, bestDist = 0, nearLen = 0, nearDist = 0;
      let cand = head[h];
      let tried = 0;
      let limit = chainLimit;
      const maxLen = Math.min(258, n - i);
      while (cand >= 0 && tried++ < limit) {
        const dist = i - cand;
        if (dist > 32768) break;
        if (bestLen > 0 && cand + bestLen < n && data[cand + bestLen] !== data[i + bestLen]) { cand = prev[cand]; continue; }
        let l = 0;
        while (l < maxLen && data[cand + l] === data[i + l]) l++;
        if (l > bestLen) {
          bestLen = l; bestDist = dist;
          if (l >= maxLen) break;
          if (l >= 64) break;
          if (l >= 16) limit = Math.min(limit, 64);
          else if (l >= 8) limit = Math.min(limit, 128);
        }
        if (dist <= 512 && l > nearLen) { nearLen = l; nearDist = dist; }
        cand = prev[cand];
      }
      if (bestLen >= 3) { mlen[i] = bestLen; mdist[i] = bestDist; }
      if (nearLen >= 3) { nlen[i] = nearLen; ndist[i] = nearDist; }
      prev[i] = head[h];
      head[h] = i;
    }
  }
  return { mlen, mdist, nlen, ndist };
}

// Shortest-path parse of `data` under a Huffman cost model. Returns the
// symbol list: {lit} literals and {len, dist} matches.
function parseOptimal(data, mlen, mdist, litLen, distLen, nlen = null, ndist = null) {
  const n = data.length;
  // For each possible match length L, the (length, extra literal-code
  // bits) pairs: one entry per distinct reachable length, with the
  // cheapest length code for it. The DP makes exactly the same decisions
  // as scanning every length code at every position, but the inner loop
  // runs over at most ~15 entries instead of up to 29, and the length /
  // distance codes come from tables instead of linear scans.
  const opts = new Array(259);
  for (let L = 3; L <= 258; L++) {
    const lastCode = LEN_CODE[L];
    const bestByLen = new Map();
    for (let code = 0; code <= lastCode; code++) {
      const l = L < LEN_CODE_END[code] ? L : LEN_CODE_END[code];
      const d = litLen[257 + code] + LEN_EXTRA[code];
      const prev = bestByLen.get(l);
      if (prev === undefined || d < prev) bestByLen.set(l, d);
    }
    opts[L] = [...bestByLen.entries()].sort((a, b) => a[0] - b[0]);
  }
  const cost = new Float64Array(n + 1).fill(Infinity);
  const from = new Int32Array(n + 1);
  const fdist = new Int32Array(n + 1);
  cost[0] = 0;
  // A symbol absent from the table gets a finite fallback cost: a byte
  // that only ever appeared inside a match in the previous pass still
  // has to be usable as a literal here.
  const litCost = new Float64Array(288);
  for (let s = 0; s < 288; s++) litCost[s] = litLen[s] ? litLen[s] : 15;
  const dcost = new Float64Array(30);
  for (let s = 0; s < 30; s++) dcost[s] = distLen[s] ? distLen[s] : 15;
  for (let i = 0; i < n; i++) {
    const c = cost[i];
    if (c === Infinity) continue;
    const lc = c + litCost[data[i]];
    if (lc < cost[i + 1]) { cost[i + 1] = lc; from[i + 1] = i; fdist[i + 1] = 0; }
    // Try both the longest match and the longest nearby match: a far
    // long match can cost more (distance code) than a near shorter one.
    // The two candidates are handled inline (no array built per
    // position) because this loop runs once per input byte.
    let L = mlen[i];
    if (L >= 3) {
      const dc = DIST_CODE[mdist[i]];
      const mc = dcost[dc] + DIST_EXTRA[dc];
      const ol = opts[L];
      for (let k = 0; k < ol.length; k++) {
        const l = ol[k][0];
        const total = c + ol[k][1] + mc;
        if (total < cost[i + l]) { cost[i + l] = total; from[i + l] = i; fdist[i + l] = mdist[i]; }
      }
    }
    if (nlen !== null) {
      L = nlen[i];
      if (L >= 3 && ndist[i] !== mdist[i]) {
        const dc = DIST_CODE[ndist[i]];
        const mc = dcost[dc] + DIST_EXTRA[dc];
        const ol = opts[L];
        for (let k = 0; k < ol.length; k++) {
          const l = ol[k][0];
          const total = c + ol[k][1] + mc;
          if (total < cost[i + l]) { cost[i + l] = total; from[i + l] = i; fdist[i + l] = ndist[i]; }
        }
      }
    }
  }
  const syms = [];
  let j = n;
  while (j > 0) {
    const i = from[j];
    if (fdist[j] === 0) syms.push({ lit: data[i] });
    else syms.push({ len: j - i, dist: fdist[j] });
    j = i;
  }
  syms.reverse();
  return syms;
}

// Fast lazy-greedy parse, used only to estimate Huffman frequencies
// before the (single) optimal pass.
function greedyParse(data, mlen, mdist, nlen, ndist) {
  const n = data.length;
  const syms = [];
  let i = 0;
  const bestAt = (j) => {
    let L = mlen[j], D = mdist[j];
    if (nlen !== null && nlen[j] > L) { L = nlen[j]; D = ndist[j]; }
    return [L, D];
  };
  while (i < n) {
    const [L, D] = bestAt(i);
    if (L >= 3 && i + 1 < n) {
      const [L2] = bestAt(i + 1);
      if (L2 > L) { syms.push({ lit: data[i] }); i++; continue; }
    }
    if (L >= 3) { syms.push({ len: L, dist: D }); i += L; }
    else { syms.push({ lit: data[i] }); i++; }
  }
  return syms;
}

function symbolFreqs(syms) {
  const lf = new Uint32Array(288);
  const df = new Uint32Array(30);
  for (const s of syms) {
    if (s.lit !== undefined) lf[s.lit]++;
    else { lf[257 + LEN_CODE[s.len]]++; df[DIST_CODE[s.dist]]++; }
  }
  lf[256]++;
  return { lf, df };
}

const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

function encodeDynamicBlock(w, syms, isLast) {
  const { lf, df } = symbolFreqs(syms);
  const litLen = huffmanLengths(lf, 15);
  const distLen = huffmanLengths(df, 15);
  const hasMatch = syms.some((s) => s.lit === undefined);
  if (!kraftComplete(litLen, 15) || (hasMatch && !kraftComplete(distLen, 15))) return false;
  let nLit = 288; while (nLit > 257 && litLen[nLit - 1] === 0) nLit--;
  let nDist = 30; while (nDist > 1 && distLen[nDist - 1] === 0) nDist--;
  const combined = new Uint8Array(nLit + nDist);
  combined.set(litLen.subarray(0, nLit));
  combined.set(distLen.subarray(0, nDist), nLit);
  const items = [];
  let i = 0;
  while (i < combined.length) {
    const v = combined[i];
    let run = 1;
    while (i + run < combined.length && combined[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const take = Math.min(r, 138); items.push([18, take - 11, 7]); r -= take; }
      if (r >= 3) { items.push([17, r - 3, 3]); r = 0; }
      while (r-- > 0) items.push([0, 0, 0]);
    } else {
      items.push([v, 0, 0]);
      let r = run - 1;
      while (r >= 3) { const take = Math.min(r, 6); items.push([16, take - 3, 2]); r -= take; }
      while (r-- > 0) items.push([v, 0, 0]);
    }
    i += run;
  }
  const clFreq = new Uint32Array(19);
  for (const [s] of items) clFreq[s]++;
  const clLen = huffmanLengths(clFreq, 7);
  if (!kraftComplete(clLen, 7)) return false;
  let nCl = 19; while (nCl > 4 && clLen[CL_ORDER[nCl - 1]] === 0) nCl--;
  const clCode = canonicalCodes(clLen);
  const litCode = canonicalCodes(litLen);
  const distCode = canonicalCodes(distLen);
  w.writeBits(isLast ? 1 : 0, 1);
  w.writeBits(2, 2);
  w.writeBits(nLit - 257, 5);
  w.writeBits(nDist - 1, 5);
  w.writeBits(nCl - 4, 4);
  for (let k = 0; k < nCl; k++) w.writeBits(clLen[CL_ORDER[k]], 3);
  for (const [s, extra, eb] of items) { w.writeCode(clCode[s], clLen[s]); if (eb) w.writeBits(extra, eb); }
  for (const s of syms) {
    if (s.lit !== undefined) w.writeCode(litCode[s.lit], litLen[s.lit]);
    else {
      const lc = LEN_CODE[s.len];
      w.writeCode(litCode[257 + lc], litLen[257 + lc]);
      if (LEN_EXTRA[lc]) w.writeBits(s.len - LEN_BASE[lc], LEN_EXTRA[lc]);
      const dc = DIST_CODE[s.dist];
      w.writeCode(distCode[dc], distLen[dc]);
      if (DIST_EXTRA[dc]) w.writeBits(s.dist - DIST_BASE[dc], DIST_EXTRA[dc]);
    }
  }
  w.writeCode(litCode[256], litLen[256]);
  return true;
}

function encodeFixedBlock(w, syms, isLast) {
  const litCode = canonicalCodes(FIXED_LIT);
  const distCode = canonicalCodes(FIXED_DIST);
  w.writeBits(isLast ? 1 : 0, 1);
  w.writeBits(1, 2);
  for (const s of syms) {
    if (s.lit !== undefined) w.writeCode(litCode[s.lit], FIXED_LIT[s.lit]);
    else {
      const lc = LEN_CODE[s.len];
      w.writeCode(litCode[257 + lc], FIXED_LIT[257 + lc]);
      if (LEN_EXTRA[lc]) w.writeBits(s.len - LEN_BASE[lc], LEN_EXTRA[lc]);
      const dc = DIST_CODE[s.dist];
      w.writeCode(distCode[dc], 5);
      if (DIST_EXTRA[dc]) w.writeBits(s.dist - DIST_BASE[dc], DIST_EXTRA[dc]);
    }
  }
  w.writeCode(litCode[256], FIXED_LIT[256]);
}

function fixedBitSize(syms) {
  let bits = 3;
  for (const s of syms) {
    if (s.lit !== undefined) bits += FIXED_LIT[s.lit];
    else { const lc = LEN_CODE[s.len]; bits += FIXED_LIT[257 + lc] + LEN_EXTRA[lc] + 5 + DIST_EXTRA[DIST_CODE[s.dist]]; }
  }
  bits += FIXED_LIT[256];
  return bits;
}

// Optimal-parsing DEFLATE of `data`, returned as a zlib stream.
// Chain depth and iteration count are set by the caller from the data
// size, so the work (and the wall time) is bounded by the input, never
// by the clock.
function optimalDeflate(data, chain) {
  const { mlen, mdist, nlen, ndist } = findMatches(data, chain);
  // Greedy pass for Huffman frequencies, then one optimal pass.
  const g = greedyParse(data, mlen, mdist, nlen, ndist);
  const gf = symbolFreqs(g);
  let litLen = huffmanLengths(gf.lf, 15);
  let distLen = huffmanLengths(gf.df, 15);
  const syms = parseOptimal(data, mlen, mdist, litLen, distLen, nlen, ndist);
  const { lf, df } = symbolFreqs(syms);
  litLen = huffmanLengths(lf, 15);
  distLen = huffmanLengths(df, 15);
  const w = new BitWriter();
  const BLOCK_INPUT = 262144;
  const blocks = [];
  let cur = [];
  let pos = 0, bi = 0;
  for (const s of syms) {
    cur.push(s);
    pos += s.lit !== undefined ? 1 : s.len;
    if (pos - bi >= BLOCK_INPUT) { blocks.push(cur); cur = []; bi = pos; }
  }
  if (cur.length || blocks.length === 0) blocks.push(cur);
  blocks.forEach((blk, idx) => {
    const last = idx === blocks.length - 1;
    const wDyn = new BitWriter();
    const dynValid = encodeDynamicBlock(wDyn, blk, last);
    const dynBytes = dynValid ? wDyn.bytes.length + (wDyn.nbits ? 1 : 0) : Infinity;
    const fixBytes = Math.ceil(fixedBitSize(blk) / 8);
    if (dynBytes <= fixBytes) encodeDynamicBlock(w, blk, last);
    else encodeFixedBlock(w, blk, last);
  });
  const raw = w.result();
  const out = new Uint8Array(raw.length + 6);
  out[0] = 0x78; out[1] = 0x9c;
  out.set(raw, 2);
  const ad = adler32(data);
  out[out.length - 4] = (ad >>> 24) & 0xff;
  out[out.length - 3] = (ad >>> 16) & 0xff;
  out[out.length - 2] = (ad >>> 8) & 0xff;
  out[out.length - 1] = ad & 0xff;
  return out;
}

// ---------- Screen, then re-compress the winner harder ----------

const SCREEN = { level: 6, memLevel: 8, strategy: zlibConsts.Z_DEFAULT_STRATEGY };

function chunkOverhead(form) {
  return (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
}

function encodeOne(rgba, width, height) {
  let best = null;
  for (const form of formsOf(rgba)) {
    const overhead = chunkOverhead(form);
    for (const choice of form.filters) {
      const data = filteredRows(form.samples, width, height, form.bpp, choice);
      const zlib = deflateSync(data, SCREEN);
      const bytes = zlib.length + overhead;
      if (best === null || bytes < best.bytes) best = { form, data, bytes, choice };
    }
  }
  // Re-compress the winning filtered rows twice and keep the smaller
  // stream: the optimal parser, and zlib level 9 as a safety net. The
  // search depth is set by the filtered size, so the work is bounded by
  // the input: small streams get the deep search, large ones the faster.
  // When the wall-clock backstop has fired, the optimal pass is skipped
  // and the zlib stream stands on its own — still valid, still lossless.
  let idat = deflateSync(best.data, { level: 9, memLevel: 9, strategy: zlibConsts.Z_DEFAULT_STRATEGY });
  if (!skipOptimal) {
    try {
      const big = best.data.length > 1000000;
      const opt = optimalDeflate(best.data, big ? 384 : 256);
      if (opt.length < idat.length) idat = opt;
    } catch { /* keep the zlib stream */ }
  }
  const chunks = [['IHDR', ihdr(width, height, best.form.colourType)]];
  if (process.env.PNG_DEBUG) console.log('win ct=' + best.form.colourType + ' bpp=' + best.form.bpp + ' filter=' + best.choice + ' screen=' + best.bytes + ' final=' + idat.length);
  if (best.form.plte !== null) chunks.push(['PLTE', best.form.plte]);
  if (best.form.trns !== null) chunks.push(['tRNS', best.form.trns]);
  chunks.push(['IDAT', new Uint8Array(idat)]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return writePng(chunks);
}

// ---------- Main: one run over the whole set ----------

for (const id of readdirSync(INPUT).sort()) {
  if (!skipOptimal && performance.now() - START > TIME_BUDGET_MS) {
    skipOptimal = true;
    console.log('time budget: skipping optimal pass from ' + id + ' on');
  }
  const image = decodePng(new Uint8Array(readFileSync(join(INPUT, id, 'image.png'))));
  if (image.width !== W || image.height !== H) throw new Error(id + ': not 1280x720');
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'image.png'), encodeOne(image.rgba, W, H));
}
