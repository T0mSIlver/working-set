"""The run configuration: one file that names a deployment, a workload and an SLO.

This is the contract between the explorer, the CLI and the hypotheses. The
explorer writes it (`workingset.toml`, or JSON), `ws predict` prices it, `ws
test` measures it. Predictions are NEVER stored in the file: they are computed
from it by `workingset.model` at run time, so a file can never carry a number
the code did not produce.

Blocks (TOML tables) and their model counterparts:

  [deployment]  model key + dtype arms + GPU part + tp/dp + chunk + max_model_len
                -> (Model, Topology)                         [model.MODELS, topology_grid]
  [workload]    the closed-loop agentic workload             [model.Workload + turn/think/out]
  [slo]         what "served" means                          [operating_point kwargs]
  [endpoint]    where to send requests (measurement only)
  [calibration] decode and prefill constants, draft acceptance and depth
                (defaults = the model's priors; `ws calibrate` fits them)

Field names follow the explorer's generated CONFIG block one-for-one (the
harness's `workload` keys), so a CONFIG block from a harness downloaded
before the package maps onto this schema without renaming.
"""
from __future__ import annotations

import json
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from . import model as M

SCHEMA_VERSION = 1
GIB = 1024 ** 3
# [calibration] keys that carry vLLM's three reserve terms (model.ReserveTerms)
RESERVE_TERM_KEYS = ("gpu_memory_utilization", "gpu_total_gib", "activation_gib",
                     "non_torch_gib")
STATE_DTYPES = ("bf16", "fp32")
# [calibration] keys of the two decode pricings retired in 0.4 (one step
# equation replaced the MBU fold and the opt-in latency form)
_RETIRED_CALIBRATION = ("mbu", "mtp", "decode_pricing", "decode_bw_eff", "decode_fixed_ms")
KV_SHARDINGS = M.KV_SHARDS               # ("dcp", "replicate")


def _fp32_state_applies(m: M.Model) -> bool:
    """render.js modelFor()'s gate: a recurrent state exists and is a bf16
    buffer the toggle can meaningfully widen."""
    return m.deltanet_state > 0 and m.state_fp32_ok is not False


def _weight_overhead_applies(model_key: str | None) -> bool:
    """False for a model whose w_resident is already the as-deployed footprint
    (Model.weights_as_deployed): the +15% was measured against exactly that
    figure. Mirrors main.js enforceConstraints (woverOk)."""
    m = M.MODELS.get(model_key)
    return not (m is not None and m.weights_as_deployed)


@dataclass(frozen=True)
class Endpoint:
    base_url: str = "http://localhost:8000/v1"
    model: str = ""                      # served model id
    api_key_env: str = "VLLM_API_KEY"    # env var NAME, never the key
    metrics_url: str | None = None       # vLLM /metrics, when reachable


@dataclass(frozen=True)
class Deployment:
    # key into workingset.model.MODELS. None = not stated (a legacy harness
    # CONFIG names only the served checkpoint): to_model() refuses to guess.
    model: str | None = "27B"
    gpu: str = "H200"                    # key into workingset.model.GPUS
    tensor_parallel: int = 1
    replicas: int = 1                    # data-parallel replica groups
    weight_dtype: str = "fp8"            # fp8 | nvfp4
    kv_dtype: str = "fp8"                # fp8 | fp16 | nvfp4 (models with kv_nvfp4)
    max_num_batched_tokens: int = M.CHUNK_DEFAULT
    max_model_len: int = 180_000
    # vLLM's --max-num-seqs: the scheduler never runs more sequences than this
    # at once, so no decode batch — and therefore no decode ceiling — can
    # exceed it, whatever the bandwidth says. None = not stated: the ceiling
    # is then the roofline's alone, as in every published table.
    max_num_seqs: int | None = None
    ram_gib: float = 0.0                 # CPU KV offload per replica group (explorer's RAM knob)
    # Recurrent (Gated DeltaNet / KDA) state precision. "fp32" doubles the
    # per-session state bytes, which is a per-session charge against the KV
    # pool: the explorer's fp32-state control. No-op on a model with no
    # recurrent state, or whose state is not a bf16 buffer to widen
    # (state_fp32_ok=False) — validate() refuses those rather than no-opping.
    recurrent_state_dtype: str = "bf16"   # bf16 | fp32
    # Deployed-weight overhead over the checkpoint bytes, as a fraction:
    # the explorer's "+15% weights" arm is 0.15. Raises w_resident, which
    # costs KV pool and lengthens the prefill weight stream. Refused on the
    # 27B, whose 28.8 GiB is already the as-deployed footprint (that
    # measurement is where the 15% came from).
    weight_overhead: float = 0.0          # 0.0 = as published
    # How the KV cache is laid out across a group's TP ranks. "dcp" (the
    # default, and the layout every published number assumes): ranks beyond
    # the model's KV heads split the cache along the sequence — vLLM's
    # --decode-context-parallel-size, emitted by the explorer's recipe.
    # "replicate": plain tensor parallelism, every rank past the KV heads
    # keeps a full copy; the pool divides by tp / kv_heads and each rank
    # re-reads the whole cache per step. research/kv_tp_sharding.md.
    kv_sharding: str = "dcp"              # dcp | replicate
    # Where a model with Engram tables (DeepSeek-V4.1-Flash's Engram,
    # Qwen3.8-Flash-Next's n-gram table) keeps them. "cpu" (the default):
    # pinned host memory, vLLM's default (EngramConfig cpu_offload=True), so
    # they cost no HBM. "gpu": in HBM, where they shrink the pool and raise
    # the fit. Refused on a model without the tables.
    engram: str = "cpu"                   # cpu | gpu

    @property
    def gpus(self) -> str:
        return f"{self.tensor_parallel * self.replicas}x{self.gpu}"


@dataclass(frozen=True)
class WorkloadCfg:
    system_prefix_tokens: int = 15_000
    user_prompt_median_tokens: int = 31_000
    user_prompt_sigma: float = 0.81
    warm_turn_tokens: int = 2_000
    think_time_s: float = M.THINK_TIME_S
    subagent_ratio: float = 0.10
    subagent_median_tokens: int = 8_000
    subagent_sigma: float = 0.9
    subagent_prefix_tokens: int = 3_000
    sub_shares_prefix: bool = False
    miss_rate: float = 0.01
    max_output_tokens: int = M.OUT_TOKENS_DEFAULT
    # Optional population layer above the operating point. `headcount` is the
    # number of people with access; the other two factors turn it into
    # system-wide concurrent sessions. Both shares are operator-supplied and
    # unmeasured. When headcount is set, `users` must be omitted.
    headcount: int | None = None
    peak_active_share: float = 1.0
    sessions_per_active_user: float = 1.0
    # The operating point, PER REPLICA GROUP — and therefore fractional
    # whenever the load does not divide by the replica count. It is a LOAD, not
    # a population: everything downstream reads it as an arrival rate
    # (users / think_time_s), which is perfectly well defined at 0.5. Rounding
    # it here would double the rate a DP8 deployment is priced at when the page
    # shows 4 users across 8 groups. The two places that need a whole number of
    # sessions round it themselves, at the point they build one: the load
    # ladder (probe/ladder.build_ladder) and the burst's standing load
    # (hypotheses/context.RunContext._burst_pop).
    users: float | None = M.REF_USERS
    # Image requests, for load-testing a vision deployment (`ws test` only;
    # the model does not price images yet). `image_share` of the warm turns
    # attach `images_per_request` fresh PNGs of image_width x image_height,
    # which then stay in the session history. 0 = text only, and the four
    # keys are left out of every file and record so a text-only config
    # writes the bytes it always did.
    image_share: float = 0.0
    images_per_request: int = 1
    image_width: int = 1280
    image_height: int = 800


_IMAGE_KEYS = ("image_share", "images_per_request", "image_width", "image_height")
_SLO_LIMIT_KEYS = ("slowed_share_max", "cold_wait_budget_s")
TTFT_STATISTICS = ("percentile", "miss_mean")


@dataclass(frozen=True)
class SLO:
    # The TTFT budget the probe measures against and the TTFT ceiling `ws
    # predict` reports. It no longer decides the verdict: slowed_share_max
    # and cold_wait_budget_s below do (model.operating_point).
    ttft_budget_s: float = 10.0
    itl_floor_tok_s: float = M.DECODE_FLOOR_TOKS
    # the TTFT percentile the budget is read at: the probe's measured verdict
    # and, since the model honours it, the predicted latency ceiling
    percentile: int = 95
    # what the PREDICTED latency ceiling checks against the budget:
    # "percentile" = the p{percentile} TTFT over all requests (model proxy),
    # "miss_mean"  = a cache miss's mean TTFT, the reading before the
    # percentile existed (an explorer page in `mean` mode exports this).
    # The probe's measurement always reads the percentile.
    ttft_statistic: str = "percentile"
    # the most wall time decoding streams may spend in steps that carry a
    # cold-prefill chunk (model.slowed_share)
    slowed_share_max: float = 0.15
    # the longest a cold request may wait before its prefill starts, at
    # `percentile` (the mean under ttft_statistic "miss_mean")
    cold_wait_budget_s: float = 5.0


@dataclass(frozen=True)
class Calibration:
    """Overrides of the model's constants. Every decode figure comes from one
    step equation (model.decode_step_seconds); its constants default to the
    priors in workingset.model, which `ws calibrate` replaces with fits."""
    mfu: float = M.MFU_DEFAULT          # prefill kernel MFU; also prices c_tok
    eta: float = M.DECODE_ETA           # achieved fraction of raw HBM bandwidth
    tau_0_us: float | None = None       # per-layer launch cost; None = prior
    tau_ar_us: float | None = None      # per-layer TP all-reduce cost; None = prior
    tau_rec_us: float | None = None     # per recurrent update; None = prior
    union: str = "coverage"             # expert union: coverage | linear (upper bound)
    # Draft speculation: per-draft acceptance and depth (num_speculative_tokens).
    # None = the model's own (catalog.toml); spec_tokens 0 = speculation off.
    acceptance: float | None = None
    spec_tokens: int | None = None
    # Per-GPU bytes held back from the KV pool, in GiB, as the pool vLLM
    # reported implies (`ws calibrate`); None = the model's H200-solved
    # reserve. One read number for activations, workspace and any weight
    # overhead.
    reserve_gib: float | None = None
    # The same reserve as vLLM's three terms, per GPU, as its start-up log
    # reports them (`ws calibrate --vllm-log --reserve terms`;
    # research/reserve_terms.md). All four or none, and not with reserve_gib:
    #   gpu_memory_utilization  vLLM's --gpu-memory-utilization; the holdback
    #                           is (1 - it) x gpu_total_gib
    #   gpu_total_gib           the GPU's total memory as vLLM reads it
    #   activation_gib          vLLM's "peak activation" (profile peak + CUDA
    #                           graph estimate)
    #   non_torch_gib           vLLM's "consumed memory" less the weights
    gpu_memory_utilization: float | None = None
    gpu_total_gib: float | None = None
    activation_gib: float | None = None
    non_torch_gib: float | None = None
    # Provenance of each fitted value, keyed like the scalars above:
    # {value, stderr, n, status, source, date, note}. Written by
    # `ws calibrate --write`; [calibration.fit.<key>] in TOML.
    fit: dict = field(default_factory=dict)

    def reserve_terms(self) -> M.ReserveTerms | None:
        """The three reserve terms, or None when none is set. A partial set
        is refused: a missing term would otherwise price as zero."""
        vals = {k: getattr(self, k) for k in RESERVE_TERM_KEYS}
        given = [k for k, v in vals.items() if v is not None]
        if not given:
            return None
        missing = [k for k in RESERVE_TERM_KEYS if vals[k] is None]
        if missing:
            raise ValueError(
                f"calibration sets {', '.join(given)} but not "
                f"{', '.join(missing)}: the reserve terms go together. Read all "
                "four from a vLLM start-up log with `ws calibrate --vllm-log`, "
                "or drop them and set calibration.reserve_gib")
        if self.reserve_gib is not None:
            raise ValueError(
                "calibration sets both reserve_gib and the reserve terms "
                f"({', '.join(RESERVE_TERM_KEYS)}): keep one")
        return M.ReserveTerms(
            gpu_memory_utilization=vals["gpu_memory_utilization"],
            gpu_total=vals["gpu_total_gib"] * GIB,
            activation=vals["activation_gib"] * GIB,
            non_torch=vals["non_torch_gib"] * GIB)


@dataclass(frozen=True)
class RunConfig:
    deployment: Deployment = field(default_factory=Deployment)
    workload: WorkloadCfg = field(default_factory=WorkloadCfg)
    slo: SLO = field(default_factory=SLO)
    endpoint: Endpoint = field(default_factory=Endpoint)
    calibration: Calibration = field(default_factory=Calibration)
    schema_version: int = SCHEMA_VERSION

    # ---- model objects -------------------------------------------------
    def to_model(self) -> M.Model:
        d = self.deployment
        if d.model is None:
            raise ValueError("deployment.model is not set (a downloaded harness "
                             "names only the served checkpoint): pass --model KEY, "
                             f"one of {sorted(M.MODELS)}")
        if d.model not in M.MODELS:
            raise KeyError(f"unknown model key {d.model!r}; known: {sorted(M.MODELS)}")
        m = M.MODELS[d.model]
        if d.weight_dtype != "fp8":
            m = M.with_weight_dtype(m, d.weight_dtype)
        m = M.with_kv_dtype(m, d.kv_dtype)
        # the FP8 cache row this GPU serves (GLM-5.3: fp8_ds_mla on Hopper);
        # an unknown GPU is to_topology's error to raise
        if d.gpu in M.GPUS:
            m = M.with_gpu(m, d.gpu)
        # The explorer's three remaining model knobs, in modelFor()'s own
        # order and under its own gates (interactive/src/render.js). They are
        # `replace` on the Model rather than functions in workingset.model
        # because that is all the explorer does: no new pricing, three field
        # edits. validate() refuses the combinations modelFor() would skip, so
        # a gate can never turn into a silently unapplied knob here.
        if d.recurrent_state_dtype == "fp32" and _fp32_state_applies(m):
            m = replace(m, deltanet_state=m.deltanet_state * 2,
                        name=m.name + " [fp32 state]")
        if d.engram == "gpu":
            m = M.with_engram(m, "gpu")
        if d.weight_overhead and _weight_overhead_applies(d.model):
            m = replace(m, w_resident=m.w_resident * (1 + d.weight_overhead),
                        name=m.name + f" [+{d.weight_overhead:.0%} weights]")
        c = self.calibration
        if c.acceptance is not None:
            m = replace(m, acceptance=c.acceptance)
        if c.spec_tokens is not None:
            m = replace(m, spec_tokens=c.spec_tokens)
        return m

    def to_topology(self) -> M.Topology:
        d = self.deployment
        if d.gpu not in M.GPUS:
            raise KeyError(f"unknown GPU {d.gpu!r}; known: {sorted(M.GPUS)}")
        t = M.topology_grid(d.replicas, d.tensor_parallel, d.gpu, d.kv_sharding)
        r = self.calibration.reserve_gib
        if r is not None:
            t = replace(t, reserve=r * (1024 ** 3))
        terms = self.calibration.reserve_terms()
        return t if terms is None else replace(t, reserve_terms=terms)

    def to_workload(self) -> M.Workload:
        w = self.workload
        return M.Workload(
            user_median=w.user_prompt_median_tokens, user_sigma=w.user_prompt_sigma,
            sub_median=w.subagent_median_tokens, sub_sigma=w.subagent_sigma,
            sub_ratio=w.subagent_ratio, sys_user=w.system_prefix_tokens,
            sys_sub=w.subagent_prefix_tokens, sub_shares_prefix=w.sub_shares_prefix,
            invalidation=w.miss_rate, cap=self.deployment.max_model_len)

    def users_per_group(self) -> float:
        """The concurrent-session load one replica group must serve."""
        w = self.workload
        if w.headcount is not None:
            sessions = M.sessions_from_headcount(
                w.headcount, w.peak_active_share, w.sessions_per_active_user)
            return sessions / self.deployment.replicas
        if w.users is None:
            raise ValueError("workload must set either users or headcount")
        return w.users

    def decode_constants(self) -> M.DecodeConstants:
        """The step equation's constants this config prices decode with."""
        c = self.calibration
        us = lambda v: None if v is None else v * 1e-6
        return M.DecodeConstants(eta=c.eta, tau_0=us(c.tau_0_us),
                                 tau_ar=us(c.tau_ar_us), tau_rec=us(c.tau_rec_us),
                                 mfu=c.mfu, union=c.union)

    def validate(self) -> None:
        """Raise on anything the model refuses to price."""
        m, t, wl = self.to_model(), self.to_topology(), self.to_workload()
        M.check_dtype_supported(m, t)
        M.check_cap_allowed(m, wl)
        if self.deployment.weight_dtype not in M.WEIGHT_DTYPES:
            raise ValueError(f"weight_dtype must be one of {M.WEIGHT_DTYPES}")
        if self.deployment.kv_dtype not in M.KV_DTYPES:
            raise ValueError(f"kv_dtype must be one of {M.KV_DTYPES}")
        if self.slo.ttft_statistic not in TTFT_STATISTICS:
            raise ValueError(f"slo.ttft_statistic must be one of {TTFT_STATISTICS}, "
                             f"got {self.slo.ttft_statistic!r}")
        if not 0 < self.slo.percentile < 100:
            raise ValueError("slo.percentile must be in (0, 100), got "
                             f"{self.slo.percentile!r}")
        if not 0 < self.slo.slowed_share_max <= 1:
            raise ValueError("slo.slowed_share_max must be in (0, 1], got "
                             f"{self.slo.slowed_share_max!r}")
        if not self.slo.cold_wait_budget_s > 0:
            raise ValueError("slo.cold_wait_budget_s must be > 0, got "
                             f"{self.slo.cold_wait_budget_s!r}")
        w = self.workload
        if w.headcount is not None and w.users is not None:
            raise ValueError("workload.headcount and workload.users cannot both be set; "
                             "users is derived from headcount")
        if w.headcount is not None:
            M.sessions_from_headcount(w.headcount, w.peak_active_share,
                                      w.sessions_per_active_user)
        else:
            if w.users is None:
                raise ValueError("workload must set either users or headcount")
            if w.users < 0:
                raise ValueError("workload.users must be >= 0")
            # Without a headcount the two shares price nothing, and the TOML
            # writer drops them; accepting a non-default value here would
            # normalise it away silently on the next write
            if (w.peak_active_share, w.sessions_per_active_user) != (1.0, 1.0):
                raise ValueError("workload.peak_active_share and "
                                 "workload.sessions_per_active_user need "
                                 "workload.headcount; without it they price nothing")
        if not 0 <= w.image_share <= 1:
            raise ValueError("workload.image_share must be in [0, 1]")
        if w.images_per_request < 1:
            raise ValueError("workload.images_per_request must be >= 1")
        if not (1 <= w.image_width <= 8192 and 1 <= w.image_height <= 8192):
            raise ValueError("workload.image_width and image_height must be "
                             "in [1, 8192] pixels")
        if self.deployment.ram_gib < 0:
            raise ValueError("deployment.ram_gib must be >= 0")
        mns = self.deployment.max_num_seqs
        if mns is not None and mns < 1:
            raise ValueError("deployment.max_num_seqs must be >= 1")
        d = self.deployment
        if d.recurrent_state_dtype not in STATE_DTYPES:
            raise ValueError(f"deployment.recurrent_state_dtype must be one of "
                             f"{STATE_DTYPES}, got {d.recurrent_state_dtype!r}")
        if d.kv_sharding not in KV_SHARDINGS:
            raise ValueError(f"deployment.kv_sharding must be one of "
                             f"{KV_SHARDINGS}, got {d.kv_sharding!r}")
        # the explorer snaps these two back rather than mis-pricing (main.js
        # enforceConstraints); at the file boundary they are refusals, so a
        # hand-written config cannot ask for a knob that would do nothing
        if d.recurrent_state_dtype == "fp32" and not _fp32_state_applies(M.MODELS[d.model]):
            raise ValueError(
                f"{M.MODELS[d.model].name}: recurrent_state_dtype 'fp32' does "
                "nothing here — the model carries no bf16 recurrent state to "
                "widen (deltanet_state 0, or a fixed mixed-precision buffer)")
        if d.model in M.MODELS:
            refused = M.vllm_tp_refused(M.MODELS[d.model], d.tensor_parallel)
            if refused:
                raise ValueError(f"deployment.tensor_parallel: {refused}")
        if d.engram not in M.ENGRAM_PLACES:
            raise ValueError(f"deployment.engram must be one of "
                             f"{M.ENGRAM_PLACES}, got {d.engram!r}")
        if d.engram == "gpu" and not M.MODELS[d.model].w_engram:
            raise ValueError(
                f"{M.MODELS[d.model].name}: engram 'gpu' does nothing here — "
                "the model has no Engram tables")
        if d.weight_overhead < 0:
            raise ValueError("deployment.weight_overhead must be >= 0")
        if d.weight_overhead and not _weight_overhead_applies(d.model):
            raise ValueError(
                f"{d.model}: weight_overhead does not apply — its w_resident "
                "is already the as-deployed footprint, which is where the 15% "
                "figure came from")
        c = self.calibration
        if c.acceptance is not None and not 0 <= c.acceptance <= 1:
            raise ValueError("calibration.acceptance must be in [0, 1]")
        if c.spec_tokens is not None and c.spec_tokens < 0:
            raise ValueError("calibration.spec_tokens must be >= 0")
        if c.reserve_gib is not None and c.reserve_gib < 0:
            raise ValueError("calibration.reserve_gib must be >= 0")
        if c.reserve_terms() is not None:
            if not 0 < c.gpu_memory_utilization <= 1:
                raise ValueError("calibration.gpu_memory_utilization must be in (0, 1]")
            if not c.gpu_total_gib > 0:
                raise ValueError("calibration.gpu_total_gib must be > 0")
            if c.activation_gib < 0:
                raise ValueError("calibration.activation_gib must be >= 0")
        for k, v in c.fit.items():
            if not isinstance(v, dict) or "value" not in v:
                raise ValueError(f"calibration.fit.{k} must be a table with a value")
        self.decode_constants()     # raises on a constant out of range

    # ---- (de)serialisation --------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if not self.workload.image_share:
            for k in _IMAGE_KEYS:
                d["workload"].pop(k)
        # the two latency limits are left out at their defaults, like the
        # image keys, so a file written here still loads in a release that
        # predates them
        for k in _SLO_LIMIT_KEYS:
            if d["slo"][k] == getattr(SLO(), k):
                d["slo"].pop(k)
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RunConfig":
        raw = dict(raw)
        version = raw.pop("schema_version", SCHEMA_VERSION)
        if version != SCHEMA_VERSION:
            raise ValueError(f"config schema_version {version} not supported "
                             f"(this workingset reads {SCHEMA_VERSION})")
        raw.pop("predictions", None)      # a harness CONFIG carries these; ignored
        raw.pop("hypotheses", None)
        blocks = {"deployment": Deployment, "workload": WorkloadCfg, "slo": SLO,
                  "endpoint": Endpoint, "calibration": Calibration}
        kw: dict[str, Any] = {}
        for name, typ in blocks.items():
            block = dict(raw.pop(name, {}) or {})
            if name == "calibration" and (old := sorted(set(block) & set(_RETIRED_CALIBRATION))):
                raise ValueError(
                    f"[calibration] {', '.join(old)}: retired in workingset 0.4. Decode "
                    "is one step equation now: set eta, tau_0_us, tau_ar_us, "
                    "tau_rec_us, acceptance or spec_tokens instead, or run "
                    "`ws calibrate` on a decode sweep")
            _reject_unknown(block, typ, name)
            # The dataclass default keeps legacy direct-load configs at 64.
            # A headcount-only file selects the other representation, so make
            # the omitted direct load explicit before construction.
            if name == "workload" and "headcount" in block and "users" not in block:
                block["users"] = None
            kw[name] = typ(**block)
        if raw:
            raise ValueError(f"unknown top-level config keys: {sorted(raw)}")
        return cls(schema_version=version, **kw)

    def dumps(self, fmt: str = "toml") -> str:
        d = self.to_dict()
        # an unset override (None) means "the model's own": TOML has no null;
        # an empty provenance table is not written
        d["calibration"] = {k: v for k, v in d["calibration"].items()
                            if v is not None and v != {}}
        if fmt == "json":
            return json.dumps(d, indent=2) + "\n"
        if fmt == "toml":
            return _dump_toml(d)
        raise ValueError(f"unknown format {fmt!r}")


_SCALAR = {"int": (int,), "float": (int, float), "bool": (bool,), "str": (str,),
           "int | None": (int, type(None)), "str | None": (str, type(None)),
           "float | None": (int, float, type(None))}


def _reject_unknown(block: dict, typ, name: str) -> None:
    """Unknown keys and wrong scalar types fail HERE, at the file boundary,
    not three calls deep inside the model with a numpy error."""
    known = {f.name: f.type for f in fields(typ)}
    for k, v in block.items():
        if k not in known:
            raise ValueError(f"unknown key {name}.{k}; known: {sorted(known)}")
        want = _SCALAR.get(str(known[k]))
        if want is None:
            continue
        ok = isinstance(v, want) and not (isinstance(v, bool) and bool not in want)
        if not ok:
            raise ValueError(f"{name}.{k}: expected {known[k]}, got {v!r}")


def _toml_scalar(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if v is None:
        raise TypeError("TOML has no null; omit the key instead")
    return json.dumps(str(v))


def _dump_toml(d: dict[str, Any]) -> str:
    if d["deployment"].get("model") is None:
        # an omitted key would read back as the dataclass default: a guess
        raise ValueError("deployment.model is not set; a config file cannot "
                         "be written without a model key")
    out = [f"schema_version = {d['schema_version']}", ""]
    for block in ("deployment", "workload", "slo", "endpoint", "calibration"):
        out.append(f"[{block}]")
        for k, v in d[block].items():
            if v is None:
                continue
            # Keep the two workload representations distinct on disk. Direct
            # session configs retain their old shape; headcount configs retain
            # the product inputs and never collapse to derived users.
            if block == "workload":
                has_headcount = d[block].get("headcount") is not None
                if k in ("peak_active_share", "sessions_per_active_user") and not has_headcount:
                    continue
                if k == "users" and has_headcount:
                    continue
            if isinstance(v, dict):
                continue                     # sub-tables follow the block
            out.append(f"{k} = {_toml_scalar(v)}")
        out.append("")
        for k, v in d[block].items():
            if isinstance(v, dict):
                for name, row in v.items():
                    out.append(f"[{block}.{k}.{name}]")
                    out.extend(f"{rk} = {_toml_scalar(rv)}" for rk, rv in row.items()
                               if rv is not None)
                    out.append("")
    return "\n".join(out)


def load_config(path: str | Path) -> RunConfig:
    """Read a TOML or JSON config. A downloaded harness .py is accepted
    too: its CONFIG block is extracted, so an explorer download from before
    the package can still be priced."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".json":
        return RunConfig.from_dict(_legacy_to_schema(json.loads(text)))
    if p.suffix == ".py":
        return RunConfig.from_dict(_legacy_to_schema(_config_from_harness(text)))
    return RunConfig.from_dict(tomllib.loads(text))


def defaulted_deployment_keys(path: str | Path) -> list[str] | None:
    """The [deployment] keys the config file does not set (so RunConfig.from_dict
    filled them with the dataclass default); None for a harness .py, which
    names its deployment its own way."""
    import dataclasses
    p = Path(path)
    if p.suffix == ".py":
        return None
    text = p.read_text(encoding="utf-8")
    raw = json.loads(text) if p.suffix == ".json" else tomllib.loads(text)
    if p.suffix == ".json" and "deployment" not in raw:
        return None                       # a legacy JSON config
    given = set(raw.get("deployment") or {})
    return [f.name for f in dataclasses.fields(Deployment)
            if f.name not in given]


def _config_from_harness(src: str) -> dict:
    """The CONFIG between the harness's BEGIN/END markers: either the
    explorer's json.loads(r\"\"\"...\"\"\") form or the committed template's
    dict literal (comments and 4_096 underscores are fine for the AST)."""
    import ast
    import re
    m = re.search(r'CONFIG = json\.loads\(r"""\n([\s\S]*?)\n"""\)', src)
    if m:
        return json.loads(m.group(1))
    m = re.search(r"# --- BEGIN CONFIG[^\n]*\n([\s\S]*?)# --- END CONFIG", src)
    if not m:
        raise ValueError("no explorer CONFIG block found in this harness file")
    body = m.group(1)
    i = body.find("CONFIG = ")
    if i < 0:
        raise ValueError("CONFIG assignment not found inside the CONFIG block")
    try:
        return ast.literal_eval(body[i + len("CONFIG = "):].strip())
    except (ValueError, SyntaxError) as e:
        raise ValueError(f"could not parse the harness CONFIG literal: {e}") from e


def _legacy_to_schema(raw: dict) -> dict:
    """Map an explorer/harness CONFIG (workload keys identical, deployment
    described by a 'gpus' string) onto this schema. Only the keys this
    schema lacks are synthesised; everything else passes through."""
    raw = dict(raw)
    dep = dict(raw.get("deployment", {}) or {})
    if "model" not in dep:
        # the harness block names the served checkpoint, not the model key.
        # None makes to_model()/validate() refuse until --model says which.
        dep["model"] = None
    if "gpu" not in dep and "gpus" in dep:
        dep["gpu"] = str(dep["gpus"]).split("x", 1)[-1]
    dep.pop("gpus", None)
    raw["deployment"] = dep
    wl = dict(raw.get("workload", {}) or {})
    if "context_cap_tokens" in wl:
        dep.setdefault("max_model_len", wl.pop("context_cap_tokens"))
    # the load the harness's predictions were computed at lives only in its
    # predictions block; it is the operating point, not a prediction
    preds = raw.get("predictions") or {}
    if "users" not in wl and "operating_point_users" in preds:
        wl["users"] = float(preds["operating_point_users"])
    raw["workload"] = wl
    return raw
