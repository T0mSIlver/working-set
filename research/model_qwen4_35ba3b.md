# Qwen4-35B-A3B (35B-A3B, QSA + n-gram embeddings) — parameterization note

**Purpose:** the catalogue constants of **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B`,
Apache 2.0, released 2026-12-03), key `Q4A3B`.

> **Provenance (2026-12-04):** `config.json` of the base repo, and the raw
> safetensors headers of all 33 shards of the **FP8 serving checkpoint**
> (`Qwen/Qwen4-35B-A3B-FP8`, revision `4d35041fcd01`) and all 11 shards of
> `RadixArk/Qwen4-35B-A3B-NVFP4`, read with `ws catalog --save`. The
> per-module byte sums of each checkpoint equal its index's
> `metadata.total_size` exactly. The vLLM recipe
> (`recipes.vllm.ai/Qwen/Qwen4-35B-A3B`, read 2026-12-04) gives the serving
> flags.

The model is Qwen3.8-Flash-Next's architecture (`model_qwen38flashnext.md`)
at Qwen3.6-35B-A3B's size (`model_35ba3b.md`). Every mechanism it prices is
already in the study; only the constants are new.

## 1. Architecture (config.json, FP8 shard headers)

| Field | Value |
|---|---|
| `architectures` / `model_type` | `Qwen4MoeForConditionalGeneration` / `qwen4_moe` (text config `qwen4_moe_text`) |
| `num_hidden_layers` | **40** = 30 `linear_attention` (Gated DeltaNet) + 10 `full_attention` (`full_attention_interval: 4`) |
| `hidden_size` / `vocab_size` | 2,048 / 248,320 (embed and lm_head untied) |
| Attention (QSA) | GQA **16 Q heads / 2 KV heads × head_dim 256**, partial rotary 0.25 + a sparse indexer: 4 heads × 128 over a ratio-4 compressed key axis (1 kv head × 128), selection budget **2,048** |
| Gated DeltaNet | 16 QK heads × 128, **32 V heads × 128**, conv kernel 4 (conv dim 8,192) |
| MoE | **256 routed experts / 8 per token + 1 shared**, `moe_intermediate_size` 512, every layer |
| Hyper-connections | `hc_count` 4 branches × low-rank 256 on the attn and mlp sub-blocks of every layer, plus a top-level mixer |
| n-gram embeddings | one layer (`ple_layer_ids: [2]`): 10M-base bigram/trigram table (`ngram_size` 3, 8 heads/ngram, 128 shards of 1,250,028 × 128) = **20.48e9 params**, FP8 |
| MTP | 1 hybrid full-attention layer with its own 256-expert MoE |
| `max_position_embeddings` | **1,048,576** native (the card: "1,048,576 natively") |
| Total / active | card: **"35B with 3B activated, plus 20B n-gram embedding and 2B MTP"** |
| Vision tower | 27-block ViT, 0.45e9 params (0.89 GB BF16): resident on the GPUs, never run on the text workload the study prices |
| FP8 checkpoint dtypes | routed experts + n-gram table **FP8** (block 128, f32 scales); everything else **BF16** |

Against Qwen3.6-35B-A3B: same layer counts, head shapes, DeltaNet widths and
expert grid. New: QSA on the 10 attention layers, hyper-connections, the
n-gram table, and a BF16 (not FP8) always-active set in the FP8 checkpoint.

Param check (headers, params not bytes): active per token excluding embed,
lm_head and the n-gram lookups = attention 0.286 + DeltaNet 1.012 + shared
expert 0.126 + routers 0.021 + hyper-connections 0.343 + PLE projections
0.021 + 8 routed experts 1.007 = **2.81e9** (the card's "3B activated"
includes embed and lm_head lookups).

## 2. KV bytes per token

The 10 QSA layers and the MTP layer cache K/V and indexer keys, as on
Qwen3.8-Flash-Next (`model_qwen38flashnext.md` § 2, same conventions):

```
kv_bpt (fp8 KV + fp8 compressed indexer keys, per token):
  attention KV   11 layers x 2 KV heads x 256 x 2 (K,V) x 1 B = 11,264
  indexer keys   11 layers x 132 B / 4                         =    363
  ------------------------------------------------------------------------
  TOTAL                                                        = 11,627 B/token (11.4 KiB)

kv_index_bpt = 363 (the single-head indexer share, replicated x tp)

deltanet_state (per session, bf16):
  SSM state  30 x 32 vheads x 128 x 128 x 2 B = 31,457,280
  conv state 30 x 8,192 x 4 x 2 B             =  1,966,080
  TOTAL                                       = 33,423,360 B (31.9 MiB), = the 35B-A3B's
```

A 262k-token session holds 2.84 GiB of KV (the 35B-A3B: 2.5 GiB, its 10
layers without the MTP layer or an indexer); a 1M session 11.4 GiB.

**NVFP4 KV arm (`kv_nvfp4`).** The vLLM recipe serves `--kv-cache-dtype nvfp4`
with `--attention-config.indexer_kv_dtype fp8`, on H200 as on Blackwell: the
model is trained for an NVFP4 KV cache ("about 3.6x smaller than BF16 K/V").
NVFP4 holds 16 values in 8 B plus a 1-B FP8 scale, 0.5625 B a value: vLLM's
NVFP4 page packs a head as `head_size/2` data bytes plus `head_size/16` scale
bytes (`nvfp4_kv_cache_full_dim`, 144 B for a 256-wide head). The indexer
keys stay FP8:

```
kv_nvfp4[0] = 11 x 2 x 256 x 2 x 0.5625 + 363 =      6,699 B/token (1.74x below FP8)
kv_nvfp4[1] = 10 x 2,048 x 1,024 x 0.5625     = 11,796,480 B per active sequence per step
```

The ratio to BF16 K/V, 2 / 0.5625 = 3.56, is the recipe's "about 3.6x", so
the cache rows carry no padding the arithmetic misses. FP8 stays the base
row; the KV dtype control's NVFP4 arm prices this one (owner decision
2026-12-04, `nvfp4.md` #3). On one H200 the pool grows from 7.05M to 12.24M
tokens by this arithmetic; no startup log has measured it, and vLLM's launch
post states more (§ 6 #1).

## 3. Decode reads — QSA

```
kv_decode_bpt   = 10 x 128/4                         =        320 B per context token per step
kv_decode_const = 10 x 2,048 x (2 x 256 x 2 x 1 B)   = 20,971,520 B per active sequence per step
kv_decode_topk  = 2,048
```

At the 31k-token median a sequence reads ~10 MB of indexer keys and 21 MB
of selected K/V per step, against ~360 MB if it streamed the full cache at
`kv_bpt`.
The recipe's `index_share_for_mtp_iteration` lets the MTP passes reuse the
main model's selection; the draft pass prices no KV read either way.

## 4. Weight bytes

### FP8 checkpoint (`Qwen/Qwen4-35B-A3B-FP8`)

```
routed experts  40 x 256 x 3 x (512x2048 FP8 + 256 B f32 block scales)
                                                    = 32,220,119,040
n-gram table    128 x 1,250,028 x 128 FP8 + 2 B scale = 20,480,458,754
DeltaNet        30 layers, BF16                     =  2,023,107,840
lm_head         248,320 x 2,048 BF16                =  1,017,118,720
embed_tokens    248,320 x 2,048 BF16                =  1,017,118,720
vision tower    27 ViT blocks, BF16                 =    893,142,496
MTP experts     256 x 3,146,496                     =    805,502,976
hyper-conns     40 x 2 + mixer, BF16                =    686,047,232
attention (QSA) 10 layers incl. indexer, BF16       =    571,489,280
shared experts  40 layers, BF16                     =    251,822,080
MTP rest        attention, hyper-conns, fc, BF16    =    106,636,800
PLE projections key/value/conv/norms + index tables =     42,058,008
routers         40 x 256x2048 BF16                  =     41,943,040
--------------------------------------------------------------------
metadata.total_size                                 = 60,156,564,986 B
w_resident  (less the n-gram table)                 = 39,676,106,232 B
w_engram                                            = 20,480,458,754 B
```

The recipe states the same split: "GPU-resident weights take 39.7 GB (FP8)"
and "20.5 GB (FP8) ... for the N-gram table, which is offloaded to host RAM
by default".

```
per expert      3 x (1,048,576 FP8 + 256 B scales) = 3,146,496 B
w_route_pertok  8   x 3,146,496 x 40 =  1,006,878,720 B
w_route_total   256 x 3,146,496 x 40 = 32,220,119,040 B   (kink at n = 32)
w_decode_shared DeltaNet 2.023 + lm_head 1.017 + hyper-conns 0.686
                + attention 0.571 + shared 0.252 + PLE 0.042 + routers 0.042
                = 4,633,586,200 B   (all BF16)
w_draft         MTP rest 106,636,800 + lm_head 1,017,118,720 = 1.124e9 B
w_draft_route_pertok  8 x 3,146,496 = 25,171,968 B
```

The always-active read is 2.4x the 35B-A3B's 1.94e9: that entry priced its
shared set at 1 B/param, this checkpoint ships it BF16, and the
hyper-connections add 0.69 GB.

### NVFP4 (`RadixArk/Qwen4-35B-A3B-NVFP4`, ModelOpt, 2026-12-03)

Experts-only NVFP4 (W4A4) of the 40 main layers: 1,769,496 B per expert
(x0.5624 of FP8). Attention, DeltaNet, hyper-connections, heads and the
n-gram table are byte-identical to the FP8 checkpoint (the table's scale is
F32 here, +2 B). The MTP experts are **BF16** (1,610,612,736 B, twice the
FP8 checkpoint's), which the NVFP4 arm does not reprice: it changes only
the four `nvfp4_w` fields.

```
nvfp4_w = [26,380,735,992   (46,861,194,748 less the 20,480,458,756 table),
           4,633,586,200,
           566,238,720      (8 x 1,769,496 x 40),
           18,119,639,040]  (256 x 1,769,496 x 40)
```

RadixArk is a third-party quantizer; its card points to SGLang. vLLM loads
ModelOpt NVFP4 checkpoints, but no vLLM run of this one was found.

## 5. Serving (vLLM recipe, 2026-12-04)

`vllm serve Qwen/Qwen4-35B-A3B-FP8 --trust-remote-code --tensor-parallel-size 1
--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8
--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'`,
image `vllm/vllm-openai:qwen4`. One GPU: H200 or datacenter Blackwell.
`spec_tokens = 3` comes from it.

## 6. Open assumptions

1. **NVFP4 KV layout.** The 0.5625 B a value is vLLM's generic NVFP4
   packing and the recipe's 3.6x against BF16. Neither vLLM 0.33.0 nor main
   (82401714, 2026-12-04) has a QSA backend that accepts `nvfp4`, and the
   `vllm/vllm-openai:qwen4` image's code was not read. vLLM's launch post
   (`vllm.ai/blog/2026-12-04-qwen4-35b-a3b`) states "8 GiB of NVFP4 cache
   per 1M-token context"; these rows give 6.5 GiB (6,699 B x 1,048,576). The
   post's 80 GiB for BF16 K/V on all 40 layers is exact, so its 8 GiB may be
   a rounded tenth of it, but nothing here reconciles it. At 8 GiB per 1M
   the H200 pool would be about 10.0M tokens, not 12.24M. The first startup
   log settles it.
2. **Acceptance** 0.971 is the 27B's measurement carried over; MTP here was
   "trained with multi-steps" and the recipe drafts 3.
3. **Indexer entries** are priced at 132 B (a 4-B scale), as on
   Qwen3.8-Flash-Next. vLLM's QSA indexer stores them as plain e4m3 without
   a scale (`qwen4_exp` `indexer_qsa.py`, 0.33.0), 128 B per group of 4, so
   `kv_bpt` counts 11 B/token too many on both rows (0.1%); WS-53 corrects
   both models. vLLM also keeps a per-request BF16 ring of 8 raw keys per
   layer (~25 KB), not priced.
4. **MTP layer's cache** counted in `kv_bpt`, as Qwen3.8-Flash-Next.
5. **TP8/TP16 with the FP8 checkpoint:** `moe_intermediate_size` 512 splits
   into 64- and 32-wide shards, below the 128-wide FP8 blocks;
   `kv_tp_sharding.md` #6 does not check block alignment. The recipe only
   runs TP1.
6. **Multimodal, priced as text.** The checkpoint carries a 0.89 GB vision
   tower, counted in `w_resident` and left out of decode and prefill, as on
   DeepSeek-V4-Flash-Vision-Exp. Image encoding and image tokens are not
   priced.
7. **Quality.** Artificial Analysis ran Terminal-Bench **4.1** only (42/198
   = 21.2%, xhigh, read 2026-12-04; the card cites the same figure). The
   model sits on chart H's 4.1 axis, the default since it joined, and is
   absent from the 2.1 and 4.0 axes (`terminal_bench.md` § 4).

## Sources

- https://huggingface.co/Qwen/Qwen4-35B-A3B (config.json, README)
- https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 (shard headers)
- https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4 (shard headers, README)
- https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B
- https://artificialanalysis.ai/models/qwen4-35b-a3b
