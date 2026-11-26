// Tiny Bot — EMA trend with a delayed pullback entry, long only.
// Paper trading only: speaks agent-fun/bars-replay/v1 on stdin/stdout.
// Pure standard library, deterministic: the same bars always give the same orders.
//
// Strategy, per symbol, over hourly closes:
//   - EMA(8) and EMA(21), seeded as the mean of their first span of closes.
//   - EMA(50) as the regime filter: only buy while the close sits above it.
//   - Entry: on the second through sixth bar the fast EMA stays above the
//     slow one, with the close above the fast EMA and above the EMA(50)
//     regime line. The trend has to prove itself before money goes in.
//   - Sell the whole position fast when momentum turns: the close falls under
//     EMA(8), or EMA(8) crosses back below EMA(21), or the close falls under
//     EMA(50), or the position is down 4% from cost, or up 15% from cost.
//     A sell reason that still holds is retried on the next bar, so a refused
//     sell is not silently dropped.
//   - Stake: equity split evenly over the open slots (min(universe, max open
//     positions)), capped by max_weight_bps and by the cash left in this reply.
//   - No orders during warm-up; sells go out before buys; at most
//     max_orders_per_bar orders per reply; every order caps slippage at 100 bps.

import { createInterface } from "node:readline";

// ---------------------------------------------------------------- wire types

type U64 = string;

interface HelloSymbol {
  symbol: string;
  mint: string;
  price_scale: number;
  qty_scale: number;
}

interface Hello {
  type: "hello";
  protocol: string;
  seed: U64;
  symbols: HelloSymbol[];
  capital: { quote: string; quote_scale: number; quote_units: U64 };
  bar_interval: string;
  first_close_ms: number;
  caps: {
    max_open_positions: number;
    max_orders_per_bar: number;
    max_weight_bps: number;
    shorts: boolean;
    leverage: boolean;
  };
  fees: { fee_bps: number; slippage_bps: number; min_notional_quote_units: U64 };
  latency_bars: number;
  warmup_bars?: number;
}

interface Bar {
  symbol: string;
  t: number;
  o: U64;
  h: U64;
  l: U64;
  c: U64;
  v: U64 | null;
  o_depth: U64[];
  c_depth: U64[];
}

interface Position {
  symbol: string;
  qty: U64;
  cost_quote_units: U64;
}

interface Account {
  cash_quote_units: U64;
  positions: Position[];
  equity_quote_units: U64;
}

interface Batch {
  type: "batch";
  seq: number;
  t: number;
  bars: Bar[];
  fills: unknown[];
  account: Account;
}

interface Done {
  type: "done";
  seq: number;
  reason: string;
  account: Account;
}

interface BuyOrder {
  side: "buy";
  client_id: string;
  symbol: string;
  notional_quote_units: U64;
  max_slippage_bps: number;
}

interface SellOrder {
  side: "sell";
  client_id: string;
  symbol: string;
  qty: U64;
  max_slippage_bps: number;
}

type Order = BuyOrder | SellOrder;

// ---------------------------------------------------------------- parameters

const FAST_SPAN = 8;
const SLOW_SPAN = 21;
const REGIME_SPAN = 50;
/** Stop out when a position is worth 96% of its cost. */
const STOP_NUM = 96n;
const STOP_DEN = 100n;
/** Take profit when a position is worth 115% of its cost. */
const TAKE_NUM = 115n;
const TAKE_DEN = 100n;
const MAX_SLIPPAGE_BPS = 100;

// ---------------------------------------------------------------- indicators

interface Ema {
  span: number;
  seed: number[];
  value: number | null;
}

interface Series {
  fast: Ema;
  slow: Ema;
  regime: Ema;
  /** fast minus slow after the previous bar, once both are set. */
  prevGap: number | null;
  /** fast minus slow after this bar, once both are set. */
  gap: number | null;
  /** fast EMA after the previous bar, once set. */
  prevFast: number | null;
  /** close of the bar before this one, once seen. */
  priorClose: number | null;
  /** close of the latest bar seen. */
  lastClose: number | null;
  /** Consecutive bars with fast EMA above slow EMA (0 while it is not). */
  upBars: number;
  /** Set on a cross of slow above fast; held while slow stays above fast. */
  down: boolean;
}

function newEma(span: number): Ema {
  return { span, seed: [], value: null };
}

function emaStep(e: Ema, close: number): void {
  if (e.value !== null) {
    e.value += (2 / (e.span + 1)) * (close - e.value);
    return;
  }
  e.seed.push(close);
  if (e.seed.length === e.span) {
    e.value = e.seed.reduce((a, x) => a + x, 0) / e.span;
  }
}

const seriesBySymbol = new Map<string, Series>();

function updateSeries(bar: Bar): Series {
  let s = seriesBySymbol.get(bar.symbol);
  if (s === undefined) {
    s = {
      fast: newEma(FAST_SPAN),
      slow: newEma(SLOW_SPAN),
      regime: newEma(REGIME_SPAN),
      prevGap: null,
      gap: null,
      prevFast: null,
      priorClose: null,
      lastClose: null,
      upBars: 0,
      down: false,
    };
    seriesBySymbol.set(bar.symbol, s);
  }
  const close = Number(bar.c);
  // Snapshot the previous bar's state before stepping the EMAs.
  s.prevFast = s.fast.value;
  s.priorClose = s.lastClose;
  s.lastClose = close;
  emaStep(s.fast, close);
  emaStep(s.slow, close);
  emaStep(s.regime, close);
  s.prevGap = s.gap;
  s.gap =
    s.fast.value !== null && s.slow.value !== null
      ? s.fast.value - s.slow.value
      : null;
  s.upBars = s.gap !== null && s.gap > 0 ? s.upBars + 1 : 0;
  if (s.gap === null || s.gap >= 0) s.down = false;
  return s;
}

// ---------------------------------------------------------------- bot state

let hello: Hello | null = null;
let warmupBars = 0;
let seq = -1;
let cash = 0n;
let equity = 0n;
const positions = new Map<string, { qty: bigint; cost: bigint }>();
const latestClose = new Map<string, bigint>();
const symbolInfo = new Map<string, HelloSymbol>();
let nextClientId = 1;

function clientId(): string {
  return `o${nextClientId++}`;
}

/** What `qty` of a symbol is worth at its latest close, in quote units. */
function positionValue(symbol: string, qty: bigint): bigint {
  const info = symbolInfo.get(symbol);
  const close = latestClose.get(symbol);
  if (info === undefined || close === undefined || hello === null) return 0n;
  return (
    (qty * close * 10n ** BigInt(hello.capital.quote_scale)) /
    10n ** BigInt(info.qty_scale + info.price_scale)
  );
}

function applyAccount(account: Account): void {
  cash = BigInt(account.cash_quote_units);
  equity = BigInt(account.equity_quote_units);
  positions.clear();
  for (const p of account.positions) {
    positions.set(p.symbol, {
      qty: BigInt(p.qty),
      cost: BigInt(p.cost_quote_units),
    });
  }
}

function decideOrders(batch: Batch): Order[] {
  if (hello === null) return [];
  const seen = new Set<string>();
  for (const bar of batch.bars) {
    const s = updateSeries(bar);
    seen.add(bar.symbol);
    latestClose.set(bar.symbol, BigInt(bar.c));
    if (s.prevGap === null || s.gap === null || bar.v === "0") continue;
    if (s.gap < 0 && s.prevGap >= 0) s.down = true;
  }

  // Warm-up batches cannot trade.
  if (seq < warmupBars) return [];

  const orders: Order[] = [];
  const entries: string[] = [];

  for (const sym of hello.symbols) {
    if (!seen.has(sym.symbol)) continue;
    const held = positions.get(sym.symbol);
    const s = seriesBySymbol.get(sym.symbol);
    if (s === undefined) continue;
    if (held !== undefined) {
      const value = positionValue(sym.symbol, held.qty);
      const close = Number(latestClose.get(sym.symbol));
      // Exit fast once momentum turns: the close slips under the fast EMA.
      const momentumLost =
        s.fast.value !== null && close < s.fast.value;
      const regimeBroken =
        s.regime.value !== null && close < s.regime.value;
      const stopped = value * STOP_DEN <= held.cost * STOP_NUM;
      const taken = value * TAKE_DEN >= held.cost * TAKE_NUM;
      if (s.down || momentumLost || regimeBroken || stopped || taken) {
        orders.push({
          side: "sell",
          client_id: clientId(),
          symbol: sym.symbol,
          qty: held.qty.toString(),
          max_slippage_bps: MAX_SLIPPAGE_BPS,
        });
      }
    } else if (s.upBars >= 2 && s.upBars <= 6) {
      // Enter once the trend has held for two to six bars, with the close
      // above the fast EMA and above the regime line.
      const close = Number(latestClose.get(sym.symbol));
      if (
        s.regime.value !== null &&
        close > s.regime.value &&
        s.fast.value !== null &&
        close > s.fast.value
      ) {
        entries.push(sym.symbol);
      }
    }
  }

  const slots = Math.min(hello.symbols.length, hello.caps.max_open_positions);
  const stake = equity / BigInt(slots);
  const byWeight = (BigInt(hello.caps.max_weight_bps) * equity) / 10000n;
  let room = slots - positions.size;
  let spendable = cash;
  for (const symbol of entries) {
    if (room <= 0 || orders.length >= hello.caps.max_orders_per_bar) break;
    let slice = stake < byWeight ? stake : byWeight;
    if (spendable < slice) slice = spendable;
    if (slice === 0n || slice < BigInt(hello.fees.min_notional_quote_units)) break;
    orders.push({
      side: "buy",
      client_id: clientId(),
      symbol,
      notional_quote_units: slice.toString(),
      max_slippage_bps: MAX_SLIPPAGE_BPS,
    });
    spendable -= slice;
    room--;
  }
  return orders.slice(0, hello.caps.max_orders_per_bar);
}

// ---------------------------------------------------------------- line loop

async function main(): Promise<void> {
  const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of lines) {
    if (line.trim() === "") continue;
    const msg = JSON.parse(line) as Hello | Batch | Done;
    if (msg.type === "hello") {
      hello = msg;
      warmupBars = msg.warmup_bars ?? 0;
      cash = BigInt(msg.capital.quote_units);
      equity = cash;
      for (const s of msg.symbols) symbolInfo.set(s.symbol, s);
    } else if (msg.type === "batch") {
      seq = msg.seq;
      for (const bar of msg.bars) latestClose.set(bar.symbol, BigInt(bar.c));
      applyAccount(msg.account);
      const orders = decideOrders(msg);
      process.stdout.write(
        JSON.stringify({ type: "reply", seq: msg.seq, orders }) + "\n",
      );
    } else if (msg.type === "done") {
      seq = msg.seq;
      applyAccount(msg.account);
      break;
    }
  }
}

main().catch((err: unknown) => {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
});
