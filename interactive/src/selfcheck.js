import { ACT_RESERVE, AVG_OUT_TOK, CONFIG, GIB, PREFILL_MFU, clampTp, divisors,
         dcpSize, effective_bw, kvReplication, kv_pool_tokens, replicated, makeGrid, makeTopo, minTpFor,
         servableKv, state_traffic, tokensPerStep, tpEff, withGpu, withKvDtype, draftPasses } from './config.js';
import { PREFILL_CHUNK, REF_REQ_RATE, SPIKE_SLA_S, WARM_TURN_TOK, capacityLimit, coldRequestSeconds,
         contextStats, liveThink, liveTurn, maxUsersColdWait, maxUsersLatency, maxUsersSaturation,
         maxUsersSlowed, mfuEff, missContextSeconds, missShareAt, prefillContextSeconds, prefillSeconds,
         prefillServiceMoments, requestRate, serverRate, slowedSteps, spikeMetrics,
         steadyDecodePoint } from './prefill.js';
import { seedRng } from './mathlib.js';
import { decodeCurves, warmCapacity } from './capacity.js';
import { interpAt } from './charts.js';
import { bStar } from './planner.js';
import { sessionsFromHeadcount } from './state.js';

/* ============================================================================
   UNIT CHECKS — must match scenario_model.py derived numbers
   ========================================================================== */
export function unitChecks(){
  const approx = (a,b,rt)=>Math.abs(a-b) <= Math.abs(b)*rt;
  console.assert(approx(ACT_RESERVE/GIB, 17.98, 0.01), "ACT_RESERVE ~ 17.98 GiB, got "+(ACT_RESERVE/GIB).toFixed(3));
  const p1  = kv_pool_tokens(CONFIG.MODELS["27B"],    CONFIG.TOPOLOGIES["1xH200"]);
  const p2  = kv_pool_tokens(CONFIG.MODELS["27B"],    CONFIG.TOPOLOGIES["2xH200-TP2"]);
  const p3  = kv_pool_tokens(CONFIG.MODELS["35BA3B"], CONFIG.TOPOLOGIES["1xH200"]);
  console.assert(approx(p1, 2.770e6, 0.001), "27B/1xH200 pool ~2.770e6, got "+p1.toExponential(4));
  console.assert(approx(p2, 6.484e6, 0.001), "27B/TP2 pool ~6.484e6, got "+p2.toExponential(4));
  console.assert(approx(p3, 8.417e6, 0.001), "35BA3B/1xH200 pool ~8.417e6, got "+p3.toExponential(4));
  // measured cross-check: 27B + FP16 KV + TP2 reported 3,233,564 tokens (vLLM startup log)
  const m27fp16 = { ...CONFIG.MODELS["27B"], kv_bpt: CONFIG.MODELS["27B"].kv_bpt*2 };
  const pMeas = kv_pool_tokens(m27fp16, CONFIG.TOPOLOGIES["2xH200-TP2"]);
  console.assert(approx(pMeas, 3233564, 0.01), "27B/TP2/FP16 pool should match measured 3,233,564, got "+pMeas.toExponential(4));
  // published-config identities (mirror scenario_model.py _selfcheck)
  const m35 = CONFIG.MODELS["35BA3B"];
  console.assert(m35.kv_bpt === 10*2*256*2*1, "35BA3B kv_bpt = 10 KiB/token");
  console.assert(m35.w_route_pertok === 8*(3*2048*512)*40, "8 routed experts x 40 layers");
  console.assert(m35.w_route_total === 256*(3*2048*512)*40, "256 experts total");
  console.assert(approx(m35.w_route_total/m35.w_route_pertok, 32, 1e-9), "linear saturation at n=32");
  const active = m35.w_decode_shared + m35.w_route_pertok;
  console.assert(active > 2.8e9 && active < 3.1e9, "active bytes/token ~3B, got "+active.toExponential(3));
  // N-GPU topology helpers
  console.assert(Math.abs(tpEff(2)-CONFIG.TP_EFFICIENCY)<1e-12 && tpEff(1)===1, "tpEff anchors");
  console.assert(tpEff(8)<tpEff(4) && tpEff(4)<tpEff(2), "tpEff decreases per doubling");
  const p4 = kv_pool_tokens(CONFIG.MODELS["35BA3B"], makeTopo("tp",4));
  console.assert(p4 > 2*kv_pool_tokens(CONFIG.MODELS["35BA3B"], makeTopo("tp",2)),
    "TP4 pool must exceed 2x TP2 (weights amortized)");
  // ---- DP x TP grid: a replica is a GROUP, not a GPU (mirrors _selfcheck) ----
  const g24 = makeGrid(2,4,"B300");
  console.assert(g24.n_gpu===8 && g24.replicas===2 && g24.kind==="hybrid" &&
    g24.gpu===CONFIG.GPUS["B300"], "makeGrid(2,4,B300) shape");
  console.assert(makeTopo("tp",4).tp===4 && makeTopo("tp",4).dp===1, "TP4 = edge (1,4)");
  console.assert(makeTopo("dp",4).dp===4 && makeTopo("dp",4).tp===1, "DP4 = edge (4,1)");
  const m35g = CONFIG.MODELS["35BA3B"];
  for (const tp of [1,2,4]){
    const basePool = kv_pool_tokens(m35g, makeGrid(1,tp)), baseBw = effective_bw(makeGrid(1,tp));
    for (const dp of [1,3,8]){
      console.assert(approx(kv_pool_tokens(m35g, makeGrid(dp,tp)), basePool, 1e-12),
        "per-group pool must be independent of dp");
      console.assert(effective_bw(makeGrid(dp,tp))===baseBw, "DP must not widen a group");
    }
  }
  // legacy literals must be STRUCTURALLY exact mirrors of makeGrid — name and
  // gpu included, not just the numeric fields
  for (const [k,t] of Object.entries(CONFIG.TOPOLOGIES)){
    const g = makeGrid(t.dp, t.tp);
    console.assert(g.n_gpu===t.n_gpu && g.kind===t.kind && g.replicas===t.replicas,
      "TOPOLOGIES literal "+k+" must match makeGrid(dp,tp)");
    console.assert(g.name===t.name, `TOPOLOGIES ${k} name "${t.name}" != makeGrid "${g.name}"`);
    console.assert(t.gpu===CONFIG.GPUS["H200"], `TOPOLOGIES ${k} must carry its GPU object`);
  }
  // validation parity with topology_grid()/topology(): bad input throws
  for (const [dp,tp] of [[0,2],[2,0],[1.5,2],[2,-1]]){
    let threw=false; try { makeGrid(dp,tp); } catch(e){ threw=true; }
    console.assert(threw, `makeGrid(${dp},${tp}) must throw`);
  }
  {
    let threw=false; try { makeGrid(1,2,"H100"); } catch(e){ threw=true; }
    console.assert(threw, "makeGrid with an unknown gpu key must throw");
    threw=false; try { makeTopo("bogus",2); } catch(e){ threw=true; }
    console.assert(threw, "makeTopo with a bad kind must throw, not silently mean DP");
    threw=false; try { tpEff(4,0); } catch(e){ threw=true; }
    console.assert(threw, "tpEff with domain 0 must throw, not fall back to 8");
    console.assert(tpEff(4,undefined)===tpEff(4,8), "undefined domain falls back to 8");
  }
  // the grid is what makes DP expressible for the models that fit no single GPU
  console.assert(minTpFor(CONFIG.MODELS["MM35"],"H200")===2 &&
                 minTpFor(CONFIG.MODELS["MM35"],"B300")===1 &&
                 minTpFor(CONFIG.MODELS["GLM52"],"H200")===7 &&
                 minTpFor(CONFIG.MODELS["GLM52"],"B300")===4 &&
                 minTpFor(CONFIG.MODELS["DSV4F"],"H200")===2 &&
                 minTpFor(CONFIG.MODELS["DSV4F"],"B300")===1 &&
                 minTpFor(CONFIG.MODELS["DSV4FV"],"H200")===2 &&
                 minTpFor(CONFIG.MODELS["DSV4FV"],"B300")===1 &&
                 minTpFor(CONFIG.MODELS["DSV41F"],"H200")===3 &&
                 minTpFor(CONFIG.MODELS["DSV41F"],"B300")===2 &&
                 minTpFor(CONFIG.MODELS["Q38FN"],"H200")===2 &&
                 minTpFor(CONFIG.MODELS["Q38FN"],"B300")===1 &&
                 minTpFor(withKvDtype(CONFIG.MODELS["GLM53F"],"fp16"),"H200")===3 &&
                 minTpFor(CONFIG.MODELS["GLM53F"],"B300")===2 &&
                 minTpFor(CONFIG.MODELS["ML4"],"H200")===9 &&
                 minTpFor(CONFIG.MODELS["ML4"],"B300")===5 &&
                 minTpFor({...CONFIG.MODELS["ML4"], w_resident: CONFIG.MODELS["ML4"].nvfp4_w[0]},"B300")===3 &&
                 minTpFor(withGpu(CONFIG.MODELS["K31P"],"H200"),"H200")===13 &&
                 minTpFor(CONFIG.MODELS["K31P"],"B300")===7 &&
                 minTpFor(CONFIG.MODELS["Q4A3B"],"H200")===1 &&
                 minTpFor(CONFIG.MODELS["Q4A3B"],"B300")===1, "min TP per model/part");
  // (GLM-5.3-Flash prices as its BF16-KV arm on any H200 topology — the fp8
  // arm THROWS there, asserted below with the rest of its identities)
  for (const mk of ["MM35","GLM52","DSV4F","DSV4FV","DSV41F","Q38FN","GLM53F","ML4","K31P"])
    for (const n of [1,2,4,8])
      console.assert(kv_pool_tokens(
          withGpu(mk==="GLM53F" ? withKvDtype(CONFIG.MODELS[mk],"fp16") : CONFIG.MODELS[mk], "H200"),
          makeTopo("dp",n))===0,
        mk+": pure DP of single H200s must stay a 0 pool");
  console.assert(kv_pool_tokens(CONFIG.MODELS["MM35"], makeGrid(4,2)) > 0,
    "MM35 DP4xTP2 on H200 must hold a real pool");
  console.assert(kv_pool_tokens(CONFIG.MODELS["GLM52"], makeGrid(2,4,"B300")) > 0,
    "GLM-5.3 DP2xTP4 on B300 must hold a real pool");
  const DEEPSEEK_FLASH = ["DSV4F", "DSV4FV", "DSV41F"];   // fixed window + compressor state
  // every model whose deltanet_state is a FIXED latent window, not a bf16
  // recurrent state: the DeepSeek Flash models and Mistral-Large-4's DSpark
  // drafter windows (mirror _selfcheck's FIXED_STATE)
  const FIXED_STATE = [...DEEPSEEK_FLASH, "ML4"];
  // KV sharding under TP (research/kv_tp_sharding.md; mirror _selfcheck):
  // every default ("dcp") topology at a TP the KV heads divide stores ONE
  // copy; "replicate" pays tp/kv_heads copies past the heads, and the
  // single-latent models pay it at every tp > 1
  for (const [mk, heads] of [["27B",4],["35BA3B",2],["MM35",8],["GLM52",1],["DSV4F",1],["DSV4FV",1],["DSV41F",1],["Q38FN",2],["GLM53F",1],["ML4",1],["K31P",1],["Q4A3B",2]]){
    const m = CONFIG.MODELS[mk];
    console.assert(m.kv_heads === heads, mk+" kv_heads");
    for (const tp of [1,2,4,8]){
      const d = makeGrid(1,tp,"B300"), r = makeGrid(1,tp,"B300","replicate");
      const [dk, ds] = kvReplication(m, d), [rk, rs] = kvReplication(m, r);
      console.assert(dk === 1 && ds === 1, mk+" TP"+tp+" dcp = one copy");
      console.assert(rk === Math.max(1, tp/heads) && rs === (FIXED_STATE.includes(mk) ? rk : 1), mk+" TP"+tp+" replicate factor");
      console.assert(dcpSize(m, d) === Math.max(1, Math.floor(tp/heads)) && dcpSize(m, r) === 1, mk+" dcp size");
    }
  }
  console.assert(FIXED_STATE.every(k => CONFIG.MODELS[k].state_heads === 1)
    && Object.keys(CONFIG.MODELS).every(k => FIXED_STATE.includes(k) || CONFIG.MODELS[k].state_heads === undefined),
    "only the fixed latent windows (DeepSeek Flash, Mistral-Large-4's drafter) replicate with their cache");
  console.assert(kvReplication(CONFIG.MODELS["27B"], makeGrid(1,6,"B300"))[0] === 1
    && kvReplication(CONFIG.MODELS["27B"], makeGrid(1,6,"B300","replicate"))[0] === 1.5
    && kvReplication(CONFIG.MODELS["GLM52"], makeGrid(1,3,"B300","replicate"))[0] === 3
    && dcpSize(CONFIG.MODELS["27B"], makeGrid(1,6,"B300")) === 1,
    "odd TP: one copy under dcp (extrapolated), the continuous ratio under replicate");
  {
    // single-head index cache: x tp under replicate, the 2-head attention KV x tp/2
    const q = CONFIG.MODELS["Q38FN"], qr = replicated(q, makeGrid(1,4,"B300","replicate"));
    console.assert(qr.kv_bpt === 2*(q.kv_bpt - q.kv_index_bpt) + 4*q.kv_index_bpt
      && qr.kv_decode_bpt === 4*q.kv_decode_bpt && qr.kv_decode_const === 2*q.kv_decode_const
      && replicated(q, makeGrid(1,4,"B300")).kv_bpt === q.kv_bpt
      && withKvDtype(q, "fp16").kv_index_bpt === 2*q.kv_index_bpt,
      "Q38FN replicate: index cache x tp, attention KV x tp/2; dcp one copy");
  }
  {
    const glm = CONFIG.MODELS["GLM52"], b8 = makeGrid(1,8,"B300"), b8r = makeGrid(1,8,"B300","replicate");
    console.assert(approx(kv_pool_tokens(glm, b8r)*8, kv_pool_tokens(glm, b8), 1e-12),
      "a replicated MLA cache on 8 ranks holds 1/8 of the tokens");
    console.assert(kv_pool_tokens(CONFIG.MODELS["MM35"], b8r) === kv_pool_tokens(CONFIG.MODELS["MM35"], b8),
      "8 KV heads on 8 ranks: no copies either way");
    console.assert(b8r.name.endsWith(" [KV replicated]") && !b8.name.includes("replicated")
      && makeGrid(1,1,"B300","replicate").name === "1×B300", "topology names carry the layout only when it costs");
    let threw = false; try { makeGrid(1,2,"B300","sharded"); } catch(e){ threw = true; }
    console.assert(threw, "an unknown kv_shard must throw");
  }
  // widening TP raises the SYSTEM total: each DP group re-pays for the weights
  const sys = tp => tp>0 ? (8/tp)*kv_pool_tokens(CONFIG.MODELS["GLM52"], makeGrid(8/tp,tp,"B300")) : 0;
  console.assert(sys(8) > sys(4), "GLM-5.3 TP8 must beat DP2xTP4 on system total");
  // TP past the node's NVLink domain must cliff, not extrapolate
  for (const g of Object.values(CONFIG.GPUS))
    console.assert(g.nvlink_domain===8, "both parts are 8-GPU nodes");
  console.assert(tpEff(16)/tpEff(8) < tpEff(8)/tpEff(4),
    "crossing nodes must cost more than an in-node doubling");
  console.assert(approx(tpEff(16)/tpEff(8), CONFIG.CROSS_DOMAIN_EFFICIENCY, 1e-9), "cliff factor");
  for (const n of [1,2,4,8])
    console.assert(approx(tpEff(n), Math.pow(CONFIG.TP_EFFICIENCY, Math.log2(n)), 1e-12),
      "in-node tpEff unchanged at n="+n);
  console.assert(tpEff(8,4) < tpEff(8,8), "a smaller domain moves the cliff earlier");
  // ---- split control: the TP widths offered, and the clamp on GPU-count change
  console.assert(divisors(8).join()==="1,2,4,8" && divisors(6).join()==="1,2,3,6" &&
                 divisors(1).join()==="1" && divisors(7).join()==="1,7", "divisors");
  // every clamp result must divide ngpu and never exceed the requested width
  for (let n=1;n<=8;n++) for (let tp=1;tp<=8;tp++){
    const c = clampTp(tp, n);
    console.assert(n % c === 0 && c <= tp && c >= 1,
      `clampTp(${tp},${n})=${c} must be a divisor of ${n} no greater than ${tp}`);
  }
  console.assert(clampTp(4,8)===4 && clampTp(4,6)===3 && clampTp(8,6)===6 &&
                 clampTp(3,8)===2 && clampTp(1,8)===1,
    "clampTp keeps as much TP as still divides evenly");
  // a legal split is exactly a grid whose product is the GPU count
  for (const tp of divisors(8)){
    const t = makeGrid(8/tp, tp, "B300");
    console.assert(t.n_gpu===8 && t.tp===tp && t.replicas===8/tp, "split grid "+tp);
  }
  // new models: published-config KV identities (mirror _selfcheck)
  const mm = CONFIG.MODELS["MM35"], glm = CONFIG.MODELS["GLM52"];
  console.assert(mm.kv_bpt === 88*8*128*2*1, "MM35 kv_bpt = 176 KiB/token");
  console.assert(glm.kv_bpt === 79*576 + 22*132, "GLM52 kv_bpt (B300) = fp8_e4m3 latent + indexer");
  // H200: FlashMLA's fp8_ds_mla row, 512 fp8 + 4 fp32 scales + 64 bf16 rope
  // (research/model_glm52.md #2; mirror _selfcheck)
  const glmH = withGpu(glm, "H200");
  console.assert(glm.kv_hopper_fp8[0] === 79*(512+16+128) + 22*132 &&
                 glm.kv_hopper_fp8[1] === 78*2048*656 &&
                 glmH.kv_bpt === glm.kv_hopper_fp8[0] && glmH.kv_decode_const === glm.kv_hopper_fp8[1] &&
                 withGpu(glm, "B300").kv_bpt === glm.kv_bpt &&
                 withGpu(withKvDtype(glm, "fp16"), "H200").kv_bpt === 2*glm.kv_bpt,
    "GLM52 FP8 row: 576 B per latent on B300, fp8_ds_mla's 656 B on H200; FP16 doubles the 576-B row");
  for (const [what, bad] of [["unresolved on H200", () => kv_pool_tokens(glm, makeTopo("tp",8,"H200"))],
                             ["H200 row on B300", () => kv_pool_tokens(glmH, makeGrid(1,4,"B300"))],
                             ["fp16 after the swap", () => withKvDtype(glmH, "fp16")]]){
    let threw = false; try { bad(); } catch(e){ threw = true; }
    console.assert(threw, "GLM52 must refuse: " + what);
  }
  console.assert(Object.keys(CONFIG.MODELS).every(k => k === "GLM52" || k === "K31P" || !CONFIG.MODELS[k].kv_hopper_fp8),
    "only GLM-5.3's and Kimi-K3.1-Pro's FP8 rows depend on the GPU");
  console.assert(mm.spec_tokens === 0, "MM35 has no MTP module");
  console.assert(Math.abs(glm.w_route_total/glm.w_route_pertok - 32) < 1e-9, "GLM kink n=32");
  // B300 + NVFP4: pool ordering, gate, and the ~465 GB GLM checkpoint check
  const b1 = makeTopo("tp",1,"B300");
  console.assert(kv_pool_tokens(CONFIG.MODELS["27B"], b1) > p1, "B300 pool > H200 pool");
  console.assert(Math.abs(glm.nvfp4_w[0]/465e9 - 1) < 0.005,
    "GLM-5.3 NVFP4 resident must stay near the vLLM recipe's ~465 GB");
  console.assert(glm.nvfp4_w[3] === 256*21233688*75 &&
                 glm.nvfp4_w[1] === glm.w_decode_shared + 15891309576,
    "GLM-5.3 NVFP4: measured expert bytes; always-active = FP8 + BF16-upcast delta");
  // every model but DSv4-Flash-Vision and Kimi-K3.1-Pro has a measured NVFP4
  // checkpoint (research/nvfp4_2026-10.md): DSv4-Flash-Vision has community
  // repacks only (2026-10-02) and is deliberately unpriced; Kimi-K3.1-Pro has
  // none (2026-11-05), its experts ship MXFP4
  const NO_NVFP4 = ["DSV4FV", "K31P"];
  for (const mk of Object.keys(CONFIG.MODELS))
    console.assert(NO_NVFP4.includes(mk) ? CONFIG.MODELS[mk].nvfp4_w == null : !!CONFIG.MODELS[mk].nvfp4_w,
      NO_NVFP4.includes(mk) ? mk+" must have NO NVFP4 arm" : mk+" must be NVFP4-selectable");
  let gateThrew = false;
  try { kv_pool_tokens({...CONFIG.MODELS["27B"], weight_dtype:"nvfp4"}, makeTopo("tp",1,"H200")); }
  catch(e){ gateThrew = true; }
  console.assert(gateThrew, "NVFP4 on H200 must throw (B300-only gate)");
  console.assert(kv_pool_tokens(glmH, makeTopo("tp",1,"H200")) === 0 &&
                 kv_pool_tokens(glmH, makeTopo("tp",8,"H200")) > 0,
    "GLM-5.3 FP8 must not fit 1 GPU but fit 8xH200");
  console.assert(kv_pool_tokens(CONFIG.MODELS["DSV41F"], makeTopo("tp",2,"H200")) === 0 &&
                 kv_pool_tokens(CONFIG.MODELS["DSV41F"], makeTopo("tp",4,"H200")) > 0 &&
                 kv_pool_tokens(CONFIG.MODELS["DSV41F"], makeTopo("tp",1,"B300")) === 0 &&
                 kv_pool_tokens(CONFIG.MODELS["DSV41F"], makeTopo("tp",2,"B300")) > 0,
    "DSv4.1-Flash (307.5 GB, Engram in host memory) must fit from 4xH200 (3 by arithmetic) and 2xB300");
  console.assert(minTpFor({ ...CONFIG.MODELS["DSV41F"], engram_in_hbm: true }, "H200") === 5 &&
                 minTpFor({ ...CONFIG.MODELS["DSV41F"], engram_in_hbm: true }, "B300") === 3,
    "DSv4.1-Flash with the Engram tables in HBM (510 GB) fits from 5xH200 by arithmetic and 3xB300");
  console.assert(kv_pool_tokens(CONFIG.MODELS["DSV4F"], makeTopo("tp",1,"H200")) === 0 &&
                 kv_pool_tokens(CONFIG.MODELS["DSV4F"], makeTopo("tp",2,"H200")) > 0 &&
                 kv_pool_tokens(CONFIG.MODELS["DSV4F"], makeTopo("tp",1,"B300")) > 0,
    "DSv4-Flash must fit from 2xH200 and a single B300");
  console.assert(kv_pool_tokens(CONFIG.MODELS["Q38FN"], makeTopo("tp",1,"H200")) === 0 &&
                 kv_pool_tokens(CONFIG.MODELS["Q38FN"], makeTopo("tp",2,"H200")) > 0 &&
                 kv_pool_tokens(CONFIG.MODELS["Q38FN"], makeTopo("tp",1,"B300")) > 0,
    "Qwen3.8-Flash-Next must fit from 2xH200 and a single B300");
  const g53bf16 = withKvDtype(CONFIG.MODELS["GLM53F"], "fp16");
  console.assert(kv_pool_tokens(g53bf16, makeTopo("tp",2,"H200")) === 0 &&
                 kv_pool_tokens(g53bf16, makeTopo("tp",3,"H200")) > 0 &&
                 kv_pool_tokens(CONFIG.MODELS["GLM53F"], makeTopo("tp",1,"B300")) === 0 &&
                 kv_pool_tokens(CONFIG.MODELS["GLM53F"], makeTopo("tp",2,"B300")) > 0,
    "GLM-5.3-Flash must fit from 3xH200 (BF16-KV arm) and 2xB300");
  // the GPU-coupled KV gate (mirrors check_dtype_supported): the fp8-KV arm
  // must THROW on H200, price on B300, and servableKv must resolve it
  let g53Threw = false;
  try { kv_pool_tokens(CONFIG.MODELS["GLM53F"], makeTopo("tp",4,"H200")); }
  catch(e){ g53Threw = true; }
  console.assert(g53Threw, "GLM53F fp8 KV on H200 must throw (Blackwell-only)");
  console.assert(servableKv(CONFIG.MODELS["GLM53F"], "fp8", "H200") === "fp16" &&
                 servableKv(CONFIG.MODELS["GLM53F"], "fp8", "B300") === "fp8" &&
                 servableKv(CONFIG.MODELS["Q38FN"], "fp8", "H200") === "fp8",
    "servableKv: GLM53F fp8->fp16 on Hopper only; other models untouched");
  // NVFP4 swap identities (mirror _selfcheck): checkpoint shrinks, but the
  // BF16-kept blocks make the SHARED per-step read heavier on the MoE models
  console.assert(m35.nvfp4_w[0] < m35.w_resident && m35.nvfp4_w[1] > m35.w_decode_shared,
    "35B NVFP4: smaller resident, heavier shared read");
  console.assert(glm.nvfp4_w[0] < glm.w_resident && glm.nvfp4_w[1] > glm.w_decode_shared,
    "GLM NVFP4: smaller resident, heavier shared read");
  // sparse-decode pricing identities (research/model_glm52.md #3)
  console.assert(glm.kv_decode_bpt === 21*132, "GLM indexer scan = 21 x 132 B/tok");
  console.assert(Math.abs(glm.kv_decode_const/(78*2048*576) - 1) < 0.001,
    "GLM top-k read = 78 layers x top-2048 x 576 B");
  console.assert(glm.kv_decode_topk === 2048, "GLM top-k window");
  // DSv4-Flash-0731 identities (research/model_dsv4flash.md; mirror _selfcheck)
  const ds4 = CONFIG.MODELS["DSV4F"];
  console.assert(ds4.kv_bpt === 21*576/4 + 20*576/128 + 21*64/4,
    "DSV4F kv_bpt = CSA + HCA + fp4 indexer = 3,450 B/token");
  console.assert(ds4.deltanet_state === 46*128*576 + 12206080,
    "DSV4F per-session state = windows + fp32 compressor buffers");
  // Compressor.forward's decode branch per sequence, amortized over the
  // ratio: one-slot write, the pooling read when a group completes, and
  // (ratio 4, overlapping) the roll state[:ratio] = state[ratio:] — read + write
  const compStep = (ratio, d) => {
    const c = ratio === 4 ? 2 : 1;
    return 2*c*d*4 + 2*c*ratio*d*4/ratio + (c === 2 ? 2*2*ratio*2*d*4/ratio : 0);
  };
  console.assert(compStep(4,512) === 32768 && compStep(4,128) === 8192 && compStep(128,512) === 8192,
    "DSV4F compressor step components (write + pool + overlap roll)");
  console.assert(ds4.state_step_bytes === 43*576 + 21*compStep(4,512) + 21*compStep(4,128) + 20*compStep(128,512)
                 && state_traffic(ds4) === ds4.state_step_bytes,
    "DSV4F per-step state traffic = ring-slot writes + compressor write/pool/roll");
  console.assert(ds4.state_fp32_ok === false && ds4.kv_fp16_ok === false,
    "DSV4F: fixed-precision state, quantized-only main KV");
  console.assert(ds4.w_route_pertok === 6*13369344*43 &&
                 ds4.w_route_total === 256*13369344*43 &&
                 Math.abs(ds4.w_route_total/ds4.w_route_pertok - 256/6) < 1e-9,
    "DSV4F expert bytes (FP4 packed + E8M0 scales); kink at n = 256/6");
  console.assert(ds4.kv_decode_bpt === 21*64/4 + 20*576/128 &&
                 ds4.kv_decode_const === 21*512*576 + 43*128*576 &&
                 ds4.kv_decode_topk === 2048, "DSV4F sparse-decode pricing");
  console.assert(Math.abs(ds4.attn_layers*ds4.attn_d - (21*64*128/4/2 + 20*64*512/128)) < 1e-9,
    "DSV4F prefill quadratic term = QK-only indexer + dense-HCA equivalents");
  // NVIDIA's 0731 NVFP4 repacks the natively-4-bit experts with denser
  // scales: heavier than FP8 on every expert byte, identical elsewhere
  console.assert(ds4.nvfp4_w[3] === 256*14155800*43 && ds4.nvfp4_w[2] === 6*14155800*43,
    "DSV4F NVFP4 expert bytes are the measured 14,155,800 B/expert x 43 layers");
  console.assert(ds4.nvfp4_w[3] > ds4.w_route_total && ds4.nvfp4_w[1] === ds4.w_decode_shared,
    "DSV4F NVFP4 is heavier on experts and unchanged on the fixed read");
  console.assert(Math.abs((ds4.nvfp4_w[0] - ds4.w_resident) - (ds4.nvfp4_w[3] - ds4.w_route_total)) < 1e7,
    "DSV4F NVFP4 resident delta is the expert delta alone");
  // DSv4-Flash-Vision-Exp (research/model_dsv4flash_vision.md; mirror
  // _selfcheck): 0731's text backbone, so every field but the name, the
  // resident bytes, the NVFP4 arm, the draft depth (each card serves its own)
  // and the explorer's display copy is DSV4F's
  const ds4v = CONFIG.MODELS["DSV4FV"],
        SAME_V = ["name", "w_resident", "nvfp4_w", "spec_tokens", "explorer"];
  // by value: catalogue arrays and tables (vllm_tp, acceptance tuples) are
  // separate objects on each model, never ===
  const sameValue = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  console.assert(Object.keys(ds4).every(k => SAME_V.includes(k) || sameValue(ds4v[k], ds4[k]))
                 && Object.keys(ds4v).every(k => k in ds4),
    "DSV4FV = DSV4F but for the name, the resident bytes, the NVFP4 arm, the draft depth and the display copy");
  console.assert(ds4v.w_resident === 166878536440 + (823685120 + 109068288 + 32768 + 46*256*4 + 3*256*4),
    "DSV4FV resident = 0731's measured total + ViT + aligner + image embeddings + fp32 gate biases");
  // DSv4.1-Flash identities (research/model_dsv41flash.md; mirror _selfcheck)
  const dsf = CONFIG.MODELS["DSV41F"];
  console.assert(dsf.kv_bpt === 3*(516+68)/2 + (516+68),
    "DSV41F kv_bpt = four shared caches under vLLM's fp8 (516-B latent, 68-B FP4 indexer) = 1,460 B/token");
  console.assert(dsf.deltanet_state === 43*128*528 + 3*2*2*512*4,
    "DSV41F per-session state = fp8 windows + fp32 compressor buffers");
  console.assert(dsf.state_step_bytes === 40*528 + 3*2*2*512*4 && state_traffic(dsf) === dsf.state_step_bytes
    && Object.keys(CONFIG.MODELS).every(k => FIXED_STATE.includes(k) || state_traffic(CONFIG.MODELS[k]) === 2*CONFIG.MODELS[k].deltanet_state),
    "DSV41F per-step state traffic = ring-slot writes + compressor r/w; every recurrent-state model streams 2 x its state");
  console.assert(dsf.state_fp32_ok === false && dsf.kv_fp16_ok === false,
    "DSV41F: fixed-precision state, quantized-only main KV");
  console.assert(dsf.w_route_pertok === 6*18800640*40 &&
                 dsf.w_route_total === 384*18800640*40 &&
                 Math.abs(dsf.w_route_total/dsf.w_route_pertok - 64) < 1e-9,
    "DSV41F expert bytes (MXFP4 packed + E8M0 scales); kink at n = 64");
  console.assert(dsf.kv_decode_bpt === 3*68/2 + 68 &&
                 dsf.kv_decode_const === 38*512*516 + 4*16384*68 + 40*128*528 &&
                 dsf.kv_decode_topk === 1024, "DSV41F sparse-decode pricing");
  console.assert(Math.abs(dsf.attn_layers*dsf.attn_d - 3*(32*128/2/2)) < 1e-9,
    "DSV41F prefill quadratic term = three QK-only encoder indexers over the ratio-2 axis");
  console.assert(dsf.params_prefill > 7.5e9 && dsf.params_prefill < 8.5e9,
    "DSV41F CED prefill activates ~8B (the encoder half of decode's 16B)");
  console.assert(dsf.nvfp4_w[2] === 6*19906584*40 && dsf.nvfp4_w[3] === 384*19906584*40 &&
                 dsf.nvfp4_w[1] === dsf.w_decode_shared &&
                 dsf.nvfp4_w[0] - dsf.w_resident === dsf.nvfp4_w[3] - dsf.w_route_total,
    "DSV41F NVFP4: only the routed experts move, repacked heavier (E4M3 block-16 scales)");
  // Qwen3.8-Flash-Next identities (research/model_qwen38flashnext.md; mirror _selfcheck)
  const q38 = CONFIG.MODELS["Q38FN"];
  console.assert(q38.kv_bpt === 13*2*256*2 + 13*132/4,
    "Q38FN kv_bpt = 12 attn layers' KV + ratio-4 compressed indexer keys");
  console.assert(q38.deltanet_state === 36*48*128*128*2 + 36*10240*4*2,
    "Q38FN per-session state = bf16 DeltaNet SSM + conv state");
  console.assert(q38.w_route_pertok === 10*4915800*48 &&
                 q38.w_route_total === 512*4915800*48 &&
                 Math.abs(q38.w_route_total/q38.w_route_pertok - 51.2) < 1e-9,
    "Q38FN expert bytes (FP8 + block scales); deepest kink at n = 512/10 = 51.2");
  console.assert(q38.kv_decode_bpt === 12*128/4 &&
                 q38.kv_decode_const === 12*2048*1024 &&
                 q38.kv_decode_topk === 2048, "Q38FN QSA sparse-decode pricing");
  console.assert(q38.w_decode_shared === 8623999000,
    "Q38FN shared per-step read = the exact BF16 ledger sum");
  console.assert(q38.w_resident + q38.w_engram > q38.w_route_total + q38.w_decode_shared + 50e9,
    "Q38FN resident (n-gram table, embed, vision, MTP) far exceeds the touchable bytes");
  // NVIDIA's NVFP4: routed experts x0.5625, everything else byte-identical
  console.assert(q38.nvfp4_w[3] === 512*2764824*48 && q38.nvfp4_w[2] === 10*2764824*48,
    "Q38FN NVFP4 expert bytes are the measured 2,764,824 B/expert x 48 layers");
  console.assert(q38.nvfp4_w[1] === q38.w_decode_shared
    && Math.abs(q38.nvfp4_w[0] - (q38.w_resident - q38.w_route_total + q38.nvfp4_w[3])) < 1e6,
    "Q38FN NVFP4 changes the routed experts only");
  console.assert(q38.kv_fp16_ok === true && q38.state_fp32_ok === true,
    "Q38FN: FP16-KV and fp32-state toggles stay enabled (explicit flags)");
  // FP16-KV on the sparse path — exercises the REAL transform modelFor uses
  // (withKvDtype), not a local copy: pool bytes AND the top-k main-KV gathers
  // double; the fp8 indexer scan does not; GLM-5.3 stays refused (identity)
  const q38fp16 = withKvDtype(q38, "fp16");
  console.assert(q38fp16.kv_bpt === 2*q38.kv_bpt &&
                 q38fp16.kv_decode_const === 2*q38.kv_decode_const &&
                 q38fp16.kv_decode_bpt === q38.kv_decode_bpt,
    "Q38FN FP16-KV: kv_bpt and kv_decode_const double, indexer scan unchanged");
  console.assert(withKvDtype(ds4, "fp16") === ds4 && withKvDtype(q38, "fp8") === q38 &&
                 withKvDtype(glm, "fp16").kv_bpt === 2*glm.kv_bpt,
    "withKvDtype: identity on refused-FP16 models and on fp8; GLM-5.3 doubles (BF16 servable)");
  // Qwen4-35B-A3B identities (research/model_qwen4_35ba3b.md; mirror _selfcheck)
  const q4 = CONFIG.MODELS["Q4A3B"];
  console.assert(q4.kv_bpt === 11*2*256*2 + 11*132/4 && q4.kv_index_bpt === 11*132/4,
    "Q4A3B kv_bpt = 10 QSA layers + the MTP layer's KV + ratio-4 compressed indexer keys");
  console.assert(q4.deltanet_state === CONFIG.MODELS["35BA3B"].deltanet_state,
    "Q4A3B per-session state = the 35B-A3B's (same DeltaNet widths)");
  console.assert(q4.w_route_pertok === 8*3146496*40 && q4.w_route_total === 256*3146496*40,
    "Q4A3B expert bytes (FP8 + f32 block scales); kink at n = 256/8 = 32");
  console.assert(q4.kv_decode_bpt === 10*128/4 && q4.kv_decode_const === 10*2048*1024 &&
                 q4.kv_decode_topk === 2048, "Q4A3B QSA sparse-decode pricing");
  console.assert(q4.w_decode_shared === 4633586200 && q4.w_resident + q4.w_engram === 60156564986,
    "Q4A3B shared read = the exact BF16 ledger sum; resident + n-gram table = total_size");
  console.assert(q4.nvfp4_w[3] === 256*1769496*40 && q4.nvfp4_w[1] === q4.w_decode_shared,
    "Q4A3B NVFP4 changes the routed experts only");
  // NVFP4 KV (mirror _selfcheck): only a model trained for it has the arm;
  // the page-wide toggle resolves to FP8 on every other model
  const q4n = withKvDtype(q4, "nvfp4");
  console.assert(q4n.kv_bpt === 6699 && q4n.kv_decode_const === 10*2048*1024*0.5625 &&
                 q4n.kv_index_bpt === q4.kv_index_bpt && q4n.kv_decode_bpt === q4.kv_decode_bpt &&
                 q4n.kv_dtype === "nvfp4" && withGpu(q4n, "H200") === q4n,
    "Q4A3B NVFP4 KV: K/V at 0.5625 B a value, the fp8 indexer unchanged, served on H200 too");
  console.assert(Object.keys(CONFIG.MODELS).filter(k => CONFIG.MODELS[k].kv_nvfp4).join() === "Q4A3B" &&
                 servableKv(CONFIG.MODELS["35BA3B"], "nvfp4", "B300") === "fp8" &&
                 servableKv(CONFIG.MODELS["GLM53F"], "nvfp4", "H200") === "fp16" &&
                 servableKv(q4, "nvfp4", "H200") === "nvfp4",
    "servableKv: NVFP4 KV only on Q4A3B; elsewhere the FP8 rule applies");
  let nvKvThrew = 0;
  for (const f of [() => withKvDtype(CONFIG.MODELS["35BA3B"], "nvfp4"), () => withKvDtype(q4n, "nvfp4")])
    try { f(); } catch(e){ nvKvThrew++; }
  console.assert(nvKvThrew === 2, "withKvDtype nvfp4 throws without kv_nvfp4 and on a converted arm");
  // GLM-5.3-Flash identities (research/model_glm53flash.md; mirror _selfcheck)
  const g53 = CONFIG.MODELS["GLM53F"];
  console.assert(g53.kv_bpt === 12*512 + 12*132/4,
    "GLM53F kv_bpt = 12 DSA stacks (11 main + MTP layer, the GLM-5.2 storage "
    + "convention) of nope-only latents + kpool-4 compressed indexer keys");
  console.assert(g53.deltanet_state === 34*64*128*128*2 + 34*3*8192*4*2,
    "GLM53F per-session state = bf16 KDA SSM + q/k/v conv state");
  console.assert(g53.w_route_pertok === 8*25171968*42 &&
                 g53.w_route_total === 288*25171968*42 &&
                 Math.abs(g53.w_route_total/g53.w_route_pertok - 36) < 1e-9,
    "GLM53F expert bytes (FP8 + F32 block scales); kink at n = 288/8 = 36");
  console.assert(g53.kv_decode_bpt === 11*132/4 &&
                 g53.kv_decode_const === 11*2048*512 &&
                 g53.kv_decode_topk === 2048, "GLM53F DSA sparse-decode pricing");
  console.assert(g53.w_decode_shared === 13957216504,
    "GLM53F shared per-step read = the exact ledger sum");
  console.assert(g53.w_decode_shared + g53.w_route_total
                 + 1268776960 + 7493399168 + 1127254016 === g53.w_resident,
    "GLM53F closing identity: shared + routed + embed + MTP + vision = total_size");
  // RedHatAI's NVFP4: 42 decode layers' experts x0.5625, MTP layer's FP8
  // experts kept, the rest upcast to BF16 (+2.75e9 on the fixed read)
  console.assert(g53.nvfp4_w[3] === 288*14155800*42 && g53.nvfp4_w[2] === 8*14155800*42,
    "GLM53F NVFP4 expert bytes are the measured 14,155,800 B/expert x 42 decode layers");
  console.assert(g53.nvfp4_w[1] - g53.w_decode_shared === 2748499332 && g53.nvfp4_w[0] < 0.61*g53.w_resident,
    "GLM53F NVFP4 upcasts the fixed read by the measured delta and cuts the resident 40%");
  console.assert(g53.kv_fp16_ok === true && g53.state_fp32_ok === true,
    "GLM53F: FP16-KV live (REQUIRED on Hopper) and fp32-state live");
  const g53fp16 = withKvDtype(g53, "fp16");
  console.assert(g53fp16.kv_bpt === 2*g53.kv_bpt &&
                 g53fp16.kv_decode_const === 2*g53.kv_decode_const &&
                 g53fp16.kv_decode_bpt === g53.kv_decode_bpt,
    "GLM53F FP16-KV: kv_bpt and kv_decode_const double, indexer scan unchanged");
  // Mistral-Large-4 (research/model_mistral_large4.md; mirror _selfcheck):
  // MLA + DSA on 72 layers, 63 of which store latents (9 share layer 35's)
  // and 44 of which run an indexer (28 reuse the previous one's top-k)
  const ml4 = CONFIG.MODELS["ML4"], ml4e = 3*6144**2 + 3*48**2*4, ml4e4 = 3*6144**2/2 + 3*6144**2/16 + 6*4;
  console.assert(ml4.kv_bpt === 63*656 + 44*132 && ml4.kv_decode_bpt === 44*132 &&
                 ml4.kv_decode_const === 72*2048*656 && ml4.kv_decode_topk === 2048,
    "ML4 caches: 63 latents + 44 indexers stored; 44 scans + 72 top-k gathers read");
  console.assert(ml4.deltanet_state === 3*2048*656 && state_traffic(ml4) === 0 && ml4.state_fp32_ok === false,
    "ML4 per-session state = the DSpark drafter's three 2,048-token latent windows, storage only");
  console.assert(ml4.w_route_pertok === 4*ml4e*71 && ml4.w_route_total === 128*ml4e*71 &&
                 ml4.w_route_total/ml4.w_route_pertok === 32,
    "ML4 expert bytes (FP8 + F32 block-128 scales); kink at n = 128/4 = 32");
  console.assert(ml4.nvfp4_w[2] === 4*ml4e4*71 && ml4.nvfp4_w[3] === 128*ml4e4*71 &&
                 ml4.nvfp4_w[1] === ml4.w_decode_shared &&
                 ml4.nvfp4_w[0] - ml4.w_resident === ml4.nvfp4_w[3] - ml4.w_route_total,
    "ML4 NVFP4: only the routed experts change (ModelOpt NVFP4, measured)");
  console.assert(ml4.kv_fp16_ok === false && !ml4.kv_fp8_blackwell_only,
    "ML4: fp8_ds_mla latent cache only, servable on Hopper and Blackwell");
  // Kimi-K3.1-Pro (research/model_kimi_k31pro.md; mirror _selfcheck): 69 KDA
  // + 24 DSA layers; the 5-layer dense DSpark drafter's latents share the row
  const k31 = CONFIG.MODELS["K31P"], k31e = 3*3072*3584/2 + 3*3072*3584/32;
  console.assert(k31.kv_bpt === 24*576 + 24*132 + 5*576 && k31.kv_decode_bpt === 24*132 + 5*576 &&
                 k31.kv_decode_const === 24*2048*576 && k31.kv_decode_topk === 2048 &&
                 k31.kv_hopper_fp8[0] === 24*656 + 24*132 + 5*656 && k31.kv_hopper_fp8[1] === 24*2048*656,
    "K31P caches: 24 latents + 24 indexers + 5 drafter latents stored; 24 scans + the drafter's dense read + 24 top-k gathers read");
  console.assert(k31.deltanet_state === 69*96*128*128*2 + 69*3*12288*4*2 && state_traffic(k31) === 2*k31.deltanet_state,
    "K31P per-session state = bf16 KDA state + q/k/v conv state, read and written each step");
  console.assert(k31.w_route_pertok === 16*k31e*92 && k31.w_route_total === 896*k31e*92 &&
                 k31.w_route_total/k31.w_route_pertok === 56 && k31.nvfp4_w === undefined,
    "K31P expert bytes (MXFP4 + UE8M0 group-32 scales); kink at n = 896/16 = 56; no NVFP4 checkpoint");
  console.assert(draftPasses(k31, 5) === 1 && draftPasses(k31, 0) === 0 && draftPasses(ml4, 3) === 3,
    "K31P drafts in one block pass; other drafters run one pass per draft token");
  // zero-pool honesty: weights that don't fit report ZERO warm even with a
  // large CPU-offload buffer (the guard fires before the workload is touched)
  const zr = warmCapacity(glmH, makeTopo("tp",1,"H200"), null, 512, 3, 1000);
  console.assert(zr.all[2] === 0 && zr.gpu[2] === 0,
    "no-fit config must stay at zero warm regardless of offload");
  // ---- prefill ceiling, deterministic part (mirrors scenario_model.py's
  // prefill section; the sampled-mean checks live in a second block AFTER the
  // RNG section — its `let _spare` state is TDZ-dead while this one runs) ----
  const t1H = CONFIG.TOPOLOGIES["1xH200"];
  console.assert(approx(prefillContextSeconds(CONFIG.MODELS["27B"], t1H, WARM_TURN_TOK, 0, 40141), 0.1464, 0.02),
    "27B/1xH200 warm hit (turn on 40.1k cached) ~146 ms");
  console.assert(prefillSeconds(CONFIG.MODELS["35BA3B"], t1H, PREFILL_CHUNK) * 5
                 < prefillSeconds(CONFIG.MODELS["27B"], t1H, PREFILL_CHUNK),
    "the MoE must prefill a chunk >5x faster than the smaller dense 27B (active params)");
  // chunk-size behaviour: one isolated pass is superlinear in its size; the
  // MARGINAL whole-context cost is chunk-size invariant (the pair-count
  // telescopes); the MISS cost is not — its per-pass overhead multiplies by
  // the pass count, so smaller chunks cost MORE total machine time
  console.assert(prefillSeconds(CONFIG.MODELS["27B"], t1H, 65536)
                 > 2 * prefillSeconds(CONFIG.MODELS["27B"], t1H, 32768),
    "isolated prefill pass must be superlinear in chunk size (quadratic term)");
  console.assert(approx(prefillContextSeconds(CONFIG.MODELS["27B"], t1H, 180000, 16384),
                        prefillContextSeconds(CONFIG.MODELS["27B"], t1H, 180000, 65536), 1e-9),
    "marginal whole-context cost must be chunk-size invariant (telescoping pairs)");
  console.assert(prefillSeconds(CONFIG.MODELS["27B"], t1H, PREFILL_CHUNK, PREFILL_CHUNK)
                 > prefillSeconds(CONFIG.MODELS["27B"], t1H, PREFILL_CHUNK),
    "a later chunk pays cross-attention over the cache");
  console.assert(prefillContextSeconds(CONFIG.MODELS["27B"], t1H, 180000)
                 === prefillContextSeconds(CONFIG.MODELS["27B"], t1H, 180000, PREFILL_CHUNK),
    "omitted chunk must default to the study's 32,768");
  // ---- MFU(chunk) model: anchor, monotonicity, and who pays most ----
  for (const mk of ["27B","35BA3B"])
    console.assert(approx(mfuEff(CONFIG.MODELS[mk], t1H, PREFILL_CHUNK), PREFILL_MFU, 1e-9),
      `${mk}: effective MFU at the 32,768 anchor must be exactly the calibrated 0.45`);
  console.assert(mfuEff(CONFIG.MODELS["27B"], t1H, 2048)
                 < mfuEff(CONFIG.MODELS["27B"], t1H, 8192)
              && mfuEff(CONFIG.MODELS["27B"], t1H, 8192)
                 < mfuEff(CONFIG.MODELS["27B"], t1H, 32768),
    "effective MFU must rise with chunk size (overhead amortises)");
  console.assert(mfuEff(CONFIG.MODELS["35BA3B"], t1H, 2048)
                 < mfuEff(CONFIG.MODELS["27B"], t1H, 2048),
    "the MoE must degrade harder at small chunks (little compute, full expert-bank stream)");
  console.assert(missContextSeconds(CONFIG.MODELS["27B"], t1H, 180000, 2048)
                 > missContextSeconds(CONFIG.MODELS["27B"], t1H, 180000, 16384)
              && missContextSeconds(CONFIG.MODELS["27B"], t1H, 180000, 16384)
                 > missContextSeconds(CONFIG.MODELS["27B"], t1H, 180000, 65536),
    "miss cost must fall as the chunk grows (fewer passes pay the overhead)");
  console.assert(approx(missContextSeconds(CONFIG.MODELS["27B"], t1H, 180000, PREFILL_CHUNK),
                        prefillContextSeconds(CONFIG.MODELS["27B"], t1H, 180000, PREFILL_CHUNK), 0.01),
    "at the 32,768 default the dense miss cost must reproduce the flat-45% model within 1%");
  console.assert(approx(missContextSeconds(CONFIG.MODELS["35BA3B"], t1H, 180000, PREFILL_CHUNK),
                        prefillContextSeconds(CONFIG.MODELS["35BA3B"], t1H, 180000, PREFILL_CHUNK), 0.02),
    "…and the MoE within 2% (under: its later passes run at the higher solved ceiling)");
  console.log("[unit checks] ACT_RESERVE=%s GiB | pools: 27B/1x=%s TP2=%s 35BA3B/1x=%s",
    (ACT_RESERVE/GIB).toFixed(2), p1.toExponential(3), p2.toExponential(3), p3.toExponential(3));
}


// prefill-ceiling unit checks, sampled part — a separate function because it
// draws from the RNG (unitChecks does not). Expected values are
// docs/scenarios.md § 8's table, so the tile can never silently drift from
// the numbers the study quotes. Runs from init, before the first render.
export function prefillSampledChecks(){
  const approx = (a,b,rt)=>Math.abs(a-b) <= Math.abs(b)*rt;
  // the reference workload (Python Workload defaults); the mean over 200k
  // draws has ~0.2% sampling error, so a 5% tolerance is all jitter headroom
  const wlRef = { user_median:31000, user_sigma:0.81, sub_median:8000, sub_sigma:0.9,
                  sub_ratio:0.10, sys_user:15000, sys_sub:3000, sub_shares_prefix:false,
                  invalidation:0.01, cap:180000 };
  const csRef = contextStats(wlRef, 200000);
  const t1H = CONFIG.TOPOLOGIES["1xH200"];
  console.assert(approx(1/coldRequestSeconds(CONFIG.MODELS["27B"], t1H, wlRef, csRef), 0.354, 0.05),
    "27B/1xH200 max cold rate ~0.35 req/s");
  const tp4H = makeTopo("tp", 4);
  const coldMM = coldRequestSeconds(CONFIG.MODELS["MM35"], tp4H, wlRef, csRef);
  const warmMM = prefillContextSeconds(CONFIG.MODELS["MM35"], tp4H, WARM_TURN_TOK, 0, csRef.mean);
  console.assert(approx(1/coldMM, 0.182, 0.05), "MM35/TP4 max cold rate ~0.18 req/s");
  console.assert(approx((1/REF_REQ_RATE - warmMM)/(coldMM - warmMM), 0.034, 0.15),
    "MM35/TP4 f* ~3% — prefill saturates in-slider-range (cache is ALSO <64 users there)");
  // ---- cold spikes (research/spike.md) ----
  const tp2H = CONFIG.TOPOLOGIES["2xH200-TP2"];
  const sp1 = spikeMetrics(CONFIG.MODELS["27B"], t1H, wlRef, csRef, REF_REQ_RATE);
  const sp2 = spikeMetrics(CONFIG.MODELS["27B"], tp2H, wlRef, csRef, REF_REQ_RATE);
  const spM = spikeMetrics(CONFIG.MODELS["35BA3B"], tp2H, wlRef, csRef, REF_REQ_RATE);
  const spX = spikeMetrics(CONFIG.MODELS["MM35"], tp4H, wlRef, csRef, REF_REQ_RATE);
  console.assert(approx(sp2.rho, 0.205, 0.05), "27B/TP2 prefill duty ~20.5% at f=1%");
  // service time is far more variable than exponential (cv^2 = 1): it runs as
  // L^2 on a lognormal L, which is why the queue diverges below f*
  const cv2 = sp2.mo.missSq*wlRef.invalidation + sp2.mo.hitSq*(1-wlRef.invalidation);
  const eS  = sp2.mo.miss*wlRef.invalidation + sp2.mo.hit*(1-wlRef.invalidation);
  console.assert(cv2/(eS*eS) - 1 > 3, "27B/TP2 service cv^2 ~5.5 (an M/M/1 would be 1)");
  console.assert(approx(sp2.bstar, 5.06, 0.08), "27B/TP2 B* ~5 simultaneous misses");
  console.assert(approx(sp1.bstar, 2.23, 0.08), "27B/1xH200 B* ~2 simultaneous misses");
  console.assert(approx(spM.bstar, 36.4, 0.08), "35B-A3B/TP2 B* ~36 simultaneous misses");
  console.assert(spX.bstar < 1, "MM35/TP4 cannot absorb ONE simultaneous miss in 10 s");
  // the MoE gap COMPOUNDS: B* ratio must exceed the raw prefill-speed ratio
  console.assert(spM.bstar/sp2.bstar > sp2.mo.miss/spM.mo.miss,
    "MoE spike tolerance must beat dense by MORE than its prefill-speed ratio");
  // the latency ceiling binds below the duty ceiling, always
  console.assert(approx(sp2.fsla, 0.215, 0.10), "27B/TP2 f_sla ~21% at a 10 s budget");
  console.assert(sp2.fsla < (1/REF_REQ_RATE - prefillContextSeconds(CONFIG.MODELS["27B"], tp2H, WARM_TURN_TOK, 0, csRef.mean))
                          / (coldRequestSeconds(CONFIG.MODELS["27B"], tp2H, wlRef, csRef) - prefillContextSeconds(CONFIG.MODELS["27B"], tp2H, WARM_TURN_TOK, 0, csRef.mean)),
    "f_sla must bind before f*");
  // a global flush = f 100%: only the MoE on TP2 can serve its own recovery
  console.assert(sp2.allCold > 1 && spX.allCold > 1 && spM.allCold < 1,
    "all-cold duty: dense configs must shed load on a flush, the MoE/TP2 serves it");
  // ---- the operating point (research/spike.md, the two-axis planner) ----
  // these run before any slider exists, so they price the PUBLISHED reference
  // values; the live mirrors start equal to them by construction
  console.assert(liveTurn === WARM_TURN_TOK && liveThink === 30,
    "unit checks must run at the published reference turn size and think time");
  console.assert(approx(requestRate(64, 30), REF_REQ_RATE, 0.01),
    "64 users at one turn per 30 s must reproduce the 2.13 req/s reference");
  // Population conversion is arithmetic above `users`: unit factors preserve
  // the default load, and DP divides total sessions between replica groups.
  console.assert(sessionsFromHeadcount(64, 1, 1) === 64
                 && sessionsFromHeadcount(2000, 0.35, 2)/8 === 175,
    "headcount conversion must preserve defaults and divide total sessions across DP");
  // the algebraic heart of the section: the queue diverges before the server,
  // so the latency ceiling is ALWAYS strictly inside saturation
  for (const [mk, tt] of [["27B", t1H], ["27B", tp2H], ["35BA3B", tp2H]]){
    const mo = prefillServiceMoments(CONFIG.MODELS[mk], tt, wlRef, csRef);
    const lat = maxUsersLatency(mo, wlRef.invalidation, 10, 30);
    const sat = maxUsersSaturation(mo, wlRef.invalidation, 30);
    console.assert(lat > 0 && lat < sat,
      `${mk}: latency ceiling ${lat.toFixed(0)} must sit inside saturation ${sat.toFixed(0)}`);
    console.assert(maxUsersLatency(mo, wlRef.invalidation, 10, 30, 'ps') < lat,
      "processor sharing must admit fewer users than FCFS on the MISS side");
    console.assert(maxUsersLatency(mo, wlRef.invalidation, mo.miss*0.5, 30) === 0,
      "a budget below one miss's own prefill cannot be met at any load");
    console.assert(approx(maxUsersLatency(mo, wlRef.invalidation, 10, 60)/lat, 2, 1e-9),
      "think time scales the user ceilings linearly");
    console.assert(approx(maxUsersSaturation(mo, wlRef.invalidation, 30, 0.10),
                          sat/1.10, 1e-9),
      "each main request tows sub_ratio subagent requests: ceilings / (1+r)");
    console.assert(approx(maxUsersLatency(mo, wlRef.invalidation, 10, 30,
                                          undefined, 0.10), lat/1.10, 1e-9),
      "the latency ceiling carries the same (1+r) as saturation");
    console.assert(approx(serverRate(64, 30, 0.10), REF_REQ_RATE*1.10, 0.01),
      "serverRate must be the (1+r)-scaled main-agent rate");
  }
  // ---- the hit rate at the configured users (model.py, issue #117) ----
  // f(U) = max(f0, 1 - W/U): the configured rate up to W/(1 - f0), the users
  // the cache cannot keep warm past it; no W is the unbounded cache
  console.assert(missShareAt(100, 400, 0.01) === 0.01
                 && Math.abs(missShareAt(800, 400, 0.01) - 0.5) < 1e-12
                 && missShareAt(800, undefined, 0.01) === 0.01
                 && missShareAt(5, 0, 0.01) === 1,
    "miss share past the warm pool must be max(f0, 1 - W/U)");
  {
    const f0 = wlRef.invalidation;
    const mo = prefillServiceMoments(CONFIG.MODELS["27B"], tp2H, wlRef, csRef);
    // tokens_per_step is baked on by render.js's modelFor at run time, so the
    // bare catalogue entry has none: price the step the way modelFor does
    const m27 = CONFIG.MODELS["27B"];
    const steps = slowedSteps({ ...m27, tokens_per_step: tokensPerStep(m27.acceptance, m27.spec_tokens) },
                              tp2H, csRef, PREFILL_CHUNK, 40);
    const W = 150, knee = W/(1 - f0);
    const lims = [x => maxUsersColdWait(mo, x, 5, 30, 0.10, '95'),
                  x => maxUsersSlowed(mo, steps, x, 0.15, 30, 0.10),
                  x => maxUsersSaturation(mo, x, 30, 0.10)];
    for (const at of lims){
      const free = at(f0), u = capacityLimit(at, W, f0);
      console.assert(u <= free && (u === free) === (free <= knee) && u >= knee - 1e-9,
        "a limit moves only when it sat past the knee, and lands past it");
      if (u < free)
        console.assert(Math.abs(at(missShareAt(u, W, f0))/u - 1) < 1e-9,
          "past the knee a limit is the fixed point U = at(f(U))");
      console.assert(capacityLimit(at, Infinity, f0) === free,
        "an unbounded cache leaves every limit at its configured-share value");
    }
    // slowed generation's closed form past the knee: W + K, K/f0 the old one
    const K = lims[1](f0)*f0, uS = capacityLimit(lims[1], W, f0);
    console.assert(Math.abs(uS - Math.min(K/f0, W + K)) < 1e-6*uS,
      "slowed limit past the knee must be W + K");
  }
  // The planner's two SAMPLED ceilings (cache, decode) are pinned against
  // section 7's published table in scenario_model.py's self-checks, not here:
  // this browser suite is deliberately the closed-form subset, since the
  // Monte-Carlo assertions run only in Python (docs/scenarios.md,
  // Reproducibility) — and warmCapacity's scratch buffer is not even
  // initialised this early in the file.
  // B* factored out of spikeMetrics must agree with it exactly
  console.assert(approx(bStar(sp2.mo, wlRef.invalidation, SPIKE_SLA_S, REF_REQ_RATE),
                        sp2.bstar, 1e-9), "bStar must agree with spikeMetrics");
}


// Steady-state decode point checks. They live HERE, not with the other sampled
// unit checks, because they need a real decode sweep — and the identities they
// pin are exact, so a coarse 24-sample sweep is enough to catch a sign error,
// a per-group/system unit slip, or a broken inversion.
export function steadyChecks(){
  const approx = (a,b,rt)=>Math.abs(a-b) <= Math.abs(b)*rt;
  const wlRef = { user_median:31000, user_sigma:0.81, sub_median:8000, sub_sigma:0.9,
                  sub_ratio:0.10, sys_user:15000, sys_sub:3000, sub_shares_prefix:false,
                  invalidation:0.01, cap:180000 };
  const m27 = CONFIG.MODELS["27B"], tp2 = CONFIG.TOPOLOGIES["2xH200-TP2"];
  // seeded by hand, not seedFor: samplingSig() reads `state`, which does not
  // exist this early. A fixed seed makes the pinned values below reproducible
  // rather than a function of whatever drew from the stream before this ran.
  seedRng(20260807);
  const dc = decodeCurves(m27, tp2, wlRef, 480, 20, 400);
  const OUT = AVG_OUT_TOK;
  // the reference load, as one replica group sees it (TP2 => replicas = 1)
  const rate = serverRate(64, 30, wlRef.sub_ratio);
  const sd = steadyDecodePoint(dc, tp2, rate, OUT);
  // 1. THE identity: at the fixed point the batch delivers exactly what the
  //    load demands. Everything else on the tile is a reading of this line.
  console.assert(approx(sd.n * sd.pu, rate*OUT, 1e-9),
    "steady point must balance: n x per-user speed = arrival rate x output tokens");
  // 2. ...which is Little's law read the other way: n = lambda x time decoding
  console.assert(approx(sd.n, rate * (OUT/sd.pu), 1e-9),
    "steady n must equal arrival rate x seconds spent decoding");
  // 3. the whole point of the tiles, PINNED: the 27B on TP2 at the published
  //    reference load (64 users, 30 s, r = 0.10, 400 output tokens) decodes
  //    ~2 sequences at a time at ~430 tok/s — against ~196 warm sessions at
  //    ~46 tok/s if they all decoded at once. Stable to ~1% from step 1 to
  //    step 40, so the tolerance is MC jitter only; a units slip in the
  //    arrival rate or the output length moves it by multiples.
  //    (Re-pinned with AVG_OUT_TOK 1000 -> 400: fewer decode-seconds per
  //    request, smaller faster batch. Was ~6.4 at ~365 —
  //    the JS pin; the Python mirror's historical pin was 370.)
  // Re-pinned for DECODE_MBU + the 27B's calibrated mtp: slower
  // decode holds each request in the batch longer, so the steady batch GROWS
  // and each member runs slower. 2.2 at 430 -> ~6.5 at ~135. Mirrors the
  // same re-pin in scenario_model.py's _selfcheck.
  // Re-pinned for the decode step equation (k = 3 at acceptance 0.971):
  // 6.8 at 138 -> ~4.2 at ~221, the same re-pin as model.py's _selfcheck.
  console.assert(approx(sd.n, 4.2, 0.08) && approx(sd.pu, 221, 0.09),
    "27B/TP2 at the reference load: ~4.2 sequences decoding, ~221 tok/s each");
  console.assert(sd.n < 480/5 && sd.pu > 4*interpAt(dc,'p50',480,true),
    "the steady batch must sit far left of the sweep, and far above its speed");
  // 4. monotone and linear in the load, exactly (demand is linear, and the
  //    inversion is of a fixed curve)
  console.assert(steadyDecodePoint(dc, tp2, 2*rate, OUT).n > sd.n
              && steadyDecodePoint(dc, tp2, rate, 2*OUT).n > sd.n,
    "steady concurrency must rise with both arrival rate and output length");
  console.assert(approx(steadyDecodePoint(dc, tp2, 2*rate, OUT).demand,
                        steadyDecodePoint(dc, tp2, rate, 2*OUT).demand, 1e-12),
    "only the PRODUCT rate x output tokens can move the demand");
  // 5. no load, no decoders — and no division by zero on the way there
  console.assert(steadyDecodePoint(dc, tp2, 0, OUT).n === 0,
    "zero arrival rate must leave the decode batch empty");
  // 6. a demand past the curve's top is CENSORED, not clamped silently
  const hot = steadyDecodePoint(dc, tp2, 1e6, OUT);
  console.assert(hot.saturated && hot.n === dc.ns[dc.ns.length-1],
    "demand beyond the decode curve must flag saturated rather than invent a batch");
  // the two aggregates are DIFFERENT quantities on the saturated path — that is
  // the whole point of splitting them, and chart D must plot the demand
  console.assert(hot.demanded > hot.delivered,
    "a saturated point demands more than it delivers");
  // 6b. and a demand past the GPU-RESIDENT population saturates at that
  //     population, not at the axis: a batch of n needs n contexts in HBM
  const capped = steadyDecodePoint(dc, tp2, 1e6, OUT, 150.7);
  console.assert(capped.saturated && capped.n === 150,
    "demand beyond the resident population must saturate at floor(resident)");
  console.assert(approx(steadyDecodePoint(dc, tp2, rate, OUT, 150.7).n, sd.n, 1e-9),
    "inside the resident population the cap must not move the point");
  console.assert(Math.abs(sd.demanded - sd.delivered) < 1e-6,
    "an unsaturated point delivers exactly what it demands");
  // 7. DP: the batch is PER GROUP, the aggregate is the system. A 2-group grid
  //    at the same per-group rate must report the same n and twice the tokens.
  // a bare {replicas} stub, not makeTopo: this block runs before `state`
  // exists, and steadyDecodePoint reads nothing else off the topology
  const sdDp = steadyDecodePoint({...dc, agg:dc.agg.map(v=>v*2)},
                                 {replicas:2}, rate, OUT);
  console.assert(approx(sdDp.n, sd.n, 1e-9)
              && approx(sdDp.demanded, 2*sd.demanded, 1e-9)
              && approx(sdDp.delivered, 2*sd.delivered, 1e-9),
    "steady n is per replica group; only the aggregates carry the replica count");
}
