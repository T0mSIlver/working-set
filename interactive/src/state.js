import { AVG_OUT_TOK, CONFIG, DECODE_ETA, DECODE_FLOOR_TOKS, PREFILL_MFU, makeGrid } from './config.js';

/* ============================================================================
   STATE
   ========================================================================== */
export const state = {
  // tp = TENSOR-PARALLEL WIDTH of one replica group; the replica count is the
  // derived dp = ngpu / tp, so tp must always divide ngpu (enforceConstraints
  // clamps it). tp === ngpu is pure TP (the old par:"tp"), tp === 1 is pure DP.
  model: "27B", gpu: "H200", wdt: "fp8", ngpu: 1, tp: 1, ram: 0,
  kv: "fp8", cap: 180,
  // state_dt: recurrent-state dtype (bf16 = the study default, inferred from
  // the baseline's 75 MiB); wover: deployed-weight overhead over the raw or
  // on-disk checkpoint bytes ("pub" = as published, "p15" = +15%).
  // acc (per-draft acceptance) and dspec (draft tokens per step, 0 = off)
  // follow the SELECTED model's own values (the model segment resets them);
  // the seeds here are the 27B's.
  state_dt: "bf16", wover: "pub",
  acc: CONFIG.MODELS["27B"].acceptance, dspec: CONFIG.MODELS["27B"].spec_tokens,
  // kvshard: how a group's KV cache is laid out across its TP ranks. "dcp"
  // (decode context parallelism, the layout every published number assumes;
  // the recipe emits --decode-context-parallel-size) stores one copy;
  // "replicate" is plain tensor parallelism, where every rank past the
  // model's KV heads keeps a full copy — the MLA / MQA models pay tp copies.
  // research/kv_tp_sharding.md.
  kvshard: "dcp",
  // engram: where a model with Engram tables (DSv4.1-Flash, Qwen3.8-Flash-
  // Next's n-gram table) keeps them. "cpu" is vLLM's default (host memory,
  // no HBM cost) and every catalogue figure; "gpu" charges them to HBM.
  engram: "cpu",
  // Efficiency knobs, GLOBAL (one value for every row, never reseeded per
  // model): eta (decode: achieved fraction of raw HBM bandwidth) and mfu
  // (prefill, and the decode verify compute). t0 / tar / trec are the step
  // equation's per-layer, all-reduce and recurrent-update costs in us, null
  // = the prior; they have no control and arrive from `ws link` after
  // `ws calibrate`. union: the expert-union arm. Mirrors [calibration].
  eta: DECODE_ETA, mfu: PREFILL_MFU, t0: null, tar: null, trec: null, union: "coverage",
  // vLLM --max-num-seqs per replica group; null = not stated (the decode
  // ceiling is the bandwidth's alone). Mirrors deployment.max_num_seqs: it
  // caps the decode ceiling and the steady decode batch.
  mns: null,
  // max_num_batched_tokens. A string enum (the pue idiom) over the powers of
  // two chart E ticks: an A/B arm selector, not a free knob. The tiles, the
  // deploy recipe and the generated harness CONFIG all follow it; the MFU
  // calibration anchor and the published tables stay pinned to PREFILL_CHUNK.
  // Reachable through share links only (`#chunk=4096`): chart E's segmented
  // control was retired 2026-09-03 once charts E2-E4 told the chunk story as
  // curves, so the page has no control for it. Chart E's dot and the deploy
  // card still show which chunk a link priced.
  chunk: "32768",
  user_median: 31, user_sigma: 0.81,
  sub_median: 8, sub_sigma: 0.90,
  sub_ratio: 0.10, sub_shares_prefix: false,
  sys: 15, inval: 1.0,
  // load & latency budget. The defaults ARE the study's reference load
  // (64 users x one turn / 30 s = 2.13 req/s, a 2,000-token warm turn), so at
  // slider defaults every readout reproduces the published tables exactly.
  // `out` = output tokens one response decodes (AVG_OUT_TOK, the reference).
  // It sets the steady-state decode point and the power model's decode duty;
  // it is the ONE assumption those two readouts cannot be honest without.
  users: 64,
  // Optional population layer above `users`. Null means the users slider is
  // the direct system-wide concurrent-session load, as before. When set, the
  // product is snapped to that slider's legal values by main.js.
  headcount: null, active: 1.0, spu: 1.0,
  think: 30, turn: 2000, out: AVG_OUT_TOK, burst: 32,
  // the wait percentile the cold request wait limit is checked at (and the
  // percentile of the slowed stretch): 'mean' | '90' | '95' | '99'.
  // 95 matches the harness's [slo] percentile, the figure an SLO states.
  ttft_pct: '95',
  // the two latency limits in the verdict ([slo] slowed_share_max as a
  // percent, [slo] cold_wait_budget_s): the most wall time streams may spend
  // in steps carrying a cold-prefill chunk, and the longest a cold request
  // may wait before its prefill starts, at the ttft_pct statistic
  slowed_pct: 15, cold_wait: 5,
  // per-user decode speed the DECODE ceiling is solved against. A workload
  // property, not a hardware one: the study's 40 is an agentic-coding comfort
  // standard, and a chat deployment judged at it can read as decode-bound
  // while every human reader is served comfortably.
  decode_floor: DECODE_FLOOR_TOKS,
  // UI-only: whether the frontier table shows the four per-ceiling columns.
  // Not part of any compute signature — toggling re-renders from cached rows.
  showCeil: false,
  // UI-only: which Terminal-Bench version is chart H's x-axis (CONFIG.BENCHES
  // key). The table prints the other versions on request, so the toggle only
  // moves the axis, the staircase and the emphasis. Default: the version every
  // model in the study has an Artificial Analysis run on (owner rule,
  // 2026-11-04). That was 4.0 until Qwen4-35B-A3B, which AA ran on 4.1 only,
  // and 4.1 is also the version AA's Intelligence Index carries since v5.0.2.
  // Share links that name tb40 keep it. Not a compute input — re-renders from
  // cached rows.
  bench: "tb41",
  // electricity price and facility PUE the cost card multiplies by — pricing
  // constants, so deliberately NOT in samplingSig (they move no sampled draw).
  // Defaults: Eurostat EU non-household average and the Uptime-survey colo
  // figure (research/power.md).
  ekwh: 0.19, pue: "1.5",
  // €/GPU-hour of the SELECTED part (the other part rides along at its own
  // list price scaled by the same ratio — gpuHourPrice). Seeded from
  // CONFIG.GPUS[gpu].eur_gpu_h and re-seeded on every GPU switch, the way mtp
  // follows the model; a pricing constant, so NOT in samplingSig either.
  gpuh: CONFIG.GPUS["H200"].eur_gpu_h,
  // how the GPUs are paid for (model.energy_cost): 'rent' bills the GPU-hour
  // price for the hours they are up, power included; 'own' writes the
  // purchase off over 36 months and adds electricity. `work` is the hours a
  // month the team works, the hours the GPUs carry load
  // (model.WORK_HOURS_DEFAULT: 10 h a day, 21 days). Pricing, not sampling.
  pay: "rent", work: 210,
};

// Snapshot of the published reference configuration, taken BEFORE any URL
// state is applied: the share link encodes only the DIFFS from this, so a
// default page shares as a bare URL and every link stays readable.
export const STATE_DEFAULTS = { ...state };

// The TTFT statistic of a share-link fragment. A non-empty fragment without
// ttft_pct was shared before the control existed, when the page checked a
// miss's mean TTFT, so it decodes as 'mean'; a bare URL is today's default.
export function ttftPctFromFragment(params, options){
  const v = params.get('ttft_pct');
  if (v !== null) return options.includes(v) ? v : STATE_DEFAULTS.ttft_pct;
  return [...params.keys()].length ? 'mean' : STATE_DEFAULTS.ttft_pct;
}
// ...and the encoder's side: every non-bare link names its statistic, so no
// new link can be read as a legacy one. Mutates and returns `params`.
export function stampTtftPct(params, pct){
  if ([...params.keys()].length && !params.has('ttft_pct')) params.set('ttft_pct', String(pct));
  return params;
}

export function sessionsFromHeadcount(headcount, active=1.0, spu=1.0){
  return headcount * active * spu;
}
export function hasHeadcount(){ return state.headcount !== null; }
export function peopleFromSessions(sessions){
  return hasHeadcount() ? sessions / (state.active * state.spu) : null;
}

// top stop of the max_seq_len slider for the active model, derived from its
// max_ctx (1049 for 1M models, 262 for Mistral). At the top stop the workload
// cap maps to the EXACT model max (1,048,576 / 262,144), everywhere else to
// cap*1000 — so the same slider position means slightly different tokens on
// different models at the very top, by design. The clamp on model switch is
// one-way: a 1024k cap snaps down to 262 for Mistral and is NOT restored on
// switching back (the user sees the clamped value and can re-raise it).
export function currentTopo(){ return makeGrid(state.ngpu / state.tp, state.tp, state.gpu, state.kvshard); }
export function capSliderMax(){ return Math.round(CONFIG.MODELS[state.model].max_ctx/1000); }
// the host-RAM offload buffer is shared: DP replicas each get 1/N of it
export function ramPerCache(topo){ return topo.replicas>1 ? state.ram/topo.replicas : state.ram; }

export function currentWL(){
  return {
    user_median: state.user_median*1000, user_sigma: state.user_sigma,
    sub_median: state.sub_median*1000, sub_sigma: state.sub_sigma,
    sub_ratio: state.sub_ratio,
    // subagents use a lean 3k separate prefix by default (matches scenario_model.py);
    // the "share prefix" toggle instead points them at the user prefix.
    sys_user: state.sys*1000, sys_sub: 3000,
    sub_shares_prefix: state.sub_shares_prefix,
    invalidation: state.inval/100,
    // top slider stop maps to the active model's exact context max
    cap: state.cap>=capSliderMax() ? CONFIG.MODELS[state.model].max_ctx
                                   : state.cap*1000, min_tokens: 1000,
  };
}
