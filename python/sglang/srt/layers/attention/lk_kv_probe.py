"""LK_KV_PROBE: is the K/V the attention reads bit-identical between repeats?

Everything the row recorder can see agrees between two runs of the same request:
the layer's input, the residual streams, the number of tokens the attention was
told to read, and even the slot addresses it wrote (measured: 0 collisions inside
a step over 33510 cells, and the addresses themselves identical at the fork step,
diverging only at steps 20 and 70 -- after the numbers forked, so they are a
consequence). Yet this rank's attention output differs at one (step, layer), and
the two tensor-parallel ranks part company INDEPENDENTLY of each other, which no
piece of shared state can do.

Every column recorded so far is a checksum of an ACTIVATION. Nothing has ever
looked at the KV cache itself: the K and V rows this step reads back. If those
bytes differ between two repeats, none of the existing columns would move at all,
and it would look exactly like the measurement above -- the size of the effect
(one or a few cache entries a fraction off) is the size measured.

So hash the cache the way attention reads it: for each position of the sequence,
take the row this request's position rail points at, and add up K and V over
POSITION BUCKETS rather than over the whole sequence, so that a difference comes
back with its location -- "bucket 100 of a 32000-token prompt" says whether the
divergence was written during prefill or during generation, which is the question
left.

The hashing happens in two captured kernels, so a replayed step hashes what the
replay actually read:

  * ``_kv_hash`` -- one program per bucket, fixed grid, no allocation, positions
    visited in ascending order. Deterministic by construction: same bytes, same
    bits, and both runs must be compared bitwise.
  * ``_kv_tick`` -- advances this layer's step counter. Separate and AFTER the
    hash in stream order on purpose: with a grid of NB programs there is no way
    for one program to bump a counter and tell the others the value it used, and
    a Python-side step number would not exist on a replayed step at all.

Buffers and the dump file belong to this module alone. Knobs:

    LK_KV_PROBE=DIR            turn it on, dump into DIR
    LK_KV_PROBE_LAYERS=3,27,35 which layers (default: the ones that forked)
    LK_KV_PROBE_BUCKETS=128    position buckets
    LK_KV_PROBE_MAX_POS=40960   positions covered; bucket width = it / buckets
    LK_KV_PROBE_STEPS=2048     steps kept per layer
"""

import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


def _capture_mode():
    """Whether a CUDA graph is being captured right now.

    Imported lazily on purpose: this module is reached from the attention backend,
    which the model executor itself imports, so a module-level import of it would
    be a cycle -- and the cycle used to swallow the whole probe through the
    backend's try/except, leaving a service that probed nothing and said so in no
    line of log.
    """
    from sglang.srt.model_executor.runner import get_is_capture_mode
    return get_is_capture_mode()

_DIR = os.environ.get("LK_KV_PROBE", "")
_LAYERS = sorted({int(x) for x in os.environ.get(
    "LK_KV_PROBE_LAYERS", "3,27,35").replace(" ", "").split(",") if x})
_NB = int(os.environ.get("LK_KV_PROBE_BUCKETS", "128"))
_CAP = int(os.environ.get("LK_KV_PROBE_STEPS", "2048"))
_MAX_POS = int(os.environ.get("LK_KV_PROBE_MAX_POS", "40960"))
_PER = -(-_MAX_POS // _NB)                      # positions per bucket
_COLS = 2 + 2 * _NB                             # rows-read, batch, K buckets, V buckets

_slot = {lay: i for i, lay in enumerate(_LAYERS)}
_seen = set()
_TOPK_COLS = int(os.environ.get("LK_KV_PROBE_TOPK_COLS", "512"))
_SEL_COLS = 4 + _TOPK_COLS                  # count, set-sum, seq, width, then the
_sring = None                               # selection itself
_ring = None
_ctr = None
_seq = 0
_off = 0


@triton.jit
def _kv_hash(
    k_ptr, v_ptr, r2t_ptr, rpi_ptr, seq_ptr, ring_ptr, ctr_ptr,
    r2t_stride,
    NB: tl.constexpr,        # position buckets
    PER: tl.constexpr,       # positions in a bucket
    HD: tl.constexpr,        # kv_heads * head_dim, i.e. one row
    BLOCK_P: tl.constexpr,   # positions per step of the inner loop
    CAP: tl.constexpr,       # steps kept
    COLS: tl.constexpr,      # fp64 columns per step
    SLOT: tl.constexpr,      # which layer this launch is for
    BS: tl.constexpr,        # rows in this batch
):
    b = tl.program_id(0)
    seq = tl.load(seq_ptr).to(tl.int32)      # batch row 0: the gate is one request
    rpi = tl.load(rpi_ptr).to(tl.int64)
    lo = b * PER
    hi = tl.minimum(lo + PER, seq)
    # fp64 accumulators, one lane per position in the block: adding 320 rows of
    # 256 bf16 values in fp32 would round at about the size of the difference this
    # probe exists to find, so each row's sum stays fp64 and the lanes reduce once,
    # in a fixed order, at the end.
    acc_k = tl.zeros([BLOCK_P], dtype=tl.float64)
    acc_v = tl.zeros([BLOCK_P], dtype=tl.float64)
    for p in range(lo, hi, BLOCK_P):
        pos = p + tl.arange(0, BLOCK_P)
        m = pos < hi
        row = tl.load(r2t_ptr + rpi * r2t_stride + pos, mask=m, other=0).to(tl.int64)
        off = row[:, None] * HD + tl.arange(0, HD)[None, :]
        acc_k += tl.sum(tl.load(k_ptr + off, mask=m[:, None], other=0.0).to(tl.float64),
                        axis=1)
        acc_v += tl.sum(tl.load(v_ptr + off, mask=m[:, None], other=0.0).to(tl.float64),
                        axis=1)
    empty = lo >= seq                        # past this sequence: no number, NaN
    st = tl.load(ctr_ptr + SLOT) % CAP
    base = (SLOT * CAP + st) * COLS
    tl.store(ring_ptr + base + 2 + b,
             tl.where(empty, float("nan"), tl.sum(acc_k, 0)))
    tl.store(ring_ptr + base + 2 + NB + b,
             tl.where(empty, float("nan"), tl.sum(acc_v, 0)))
    if b == 0:
        tl.store(ring_ptr + base + 0, seq.to(tl.float64))
        tl.store(ring_ptr + base + 1, float(BS))


@triton.jit
def _kv_tick(ctr_ptr, SLOT: tl.constexpr):
    tl.store(ctr_ptr + SLOT, tl.load(ctr_ptr + SLOT) + 1)


@triton.jit
def _sel_hash(
    idx_ptr, ring_ptr, ctr_ptr, seq_ptr, total, width,
    SLOT: tl.constexpr,     # which layer this launch is for
    CAP: tl.constexpr,      # steps kept
    COLS: tl.constexpr,     # fp64 columns per step
    HEAD: tl.constexpr,     # columns before the verbatim selection starts (= 4)
    BLOCK: tl.constexpr,
):
    """One step's selection: how much was picked, which set, and row 0 verbatim.

    The verbatim row is what makes this answerable at all. A sum of the picked
    indices cannot tell "the same blocks in another order" from "a different set
    of blocks", and those two have completely different causes -- the first is
    how the pick was ordered, the second is what the indexer scored. The count
    and the order-free sum are kept as well so a row whose selection is entirely
    different still shows up as a changed number.
    """
    acc_n = tl.zeros([BLOCK], dtype=tl.float64)
    acc_s = tl.zeros([BLOCK], dtype=tl.float64)
    for s in range(0, total, BLOCK):
        o = s + tl.arange(0, BLOCK)
        m = o < total
        x = tl.load(idx_ptr + o, mask=m, other=-1).to(tl.float64)
        ok = m & (x >= 0)                      # -1 is a tail slot past the row
        acc_n += tl.where(ok, 1.0, 0.0)
        acc_s += tl.where(ok, x + 1.0, 0.0)
    st = tl.load(ctr_ptr + SLOT) % CAP
    base = (SLOT * CAP + st) * COLS
    tl.store(ring_ptr + base + 0, tl.sum(acc_n, 0))
    tl.store(ring_ptr + base + 1, tl.sum(acc_s, 0))
    tl.store(ring_ptr + base + 2, tl.load(seq_ptr).to(tl.float64))
    tl.store(ring_ptr + base + 3, width.to(tl.float64))
    show = COLS - HEAD
    for s in range(0, show, BLOCK):
        o = s + tl.arange(0, BLOCK)
        m = o < width
        x = tl.load(idx_ptr + o, mask=m, other=0).to(tl.float64)
        tl.store(ring_ptr + base + HEAD + o,
                 tl.where(o < show, tl.where(m, x, float("nan")), 0.0))


def _alloc(dev):
    global _ring, _ctr, _sring
    _ring = torch.full((len(_LAYERS), _CAP, _COLS), float("nan"),
                       dtype=torch.float64, device=dev)
    _sring = torch.full((len(_LAYERS), _CAP, _SEL_COLS), float("nan"),
                        dtype=torch.float64, device=dev)
    _ctr = torch.zeros(len(_LAYERS), dtype=torch.int32, device=dev)


def lk_kv_probe_qsa(backend, layer, forward_batch, topk_indices, wrote_kv=True):
    """Record which blocks a QSA layer's attention was told to read.

    This is where the fork's attention actually runs: the service logs "Using QSA
    for sparse full-attention layers", so the full-attention layers -- the ones
    that fork -- never reach the flashinfer forward at all. Everything measured
    off that path (its plan, its workspace, its graph replay) was therefore
    measuring code this model does not execute at those layers.

    The selection is the first thing worth asking about there, because it is the
    one input to that attention that is not a function of the layer's input
    alone: it comes out of an indexer over a separate compressed key cache, and
    under MTP it is FROZEN and reused across an iteration's decode steps out of a
    persistent per-layer buffer indexed by request slot. A buffer of that shape
    carries each process's own history, which is the shape of what was measured:
    the two ranks of one parting company independently of each other.
    """
    if not _DIR:
        return
    mode = forward_batch.forward_mode
    cap = _capture_mode()
    key = ("qsa", layer.layer_id, str(mode), cap, wrote_kv)
    if key not in _seen:
        _seen.add(key)
        logger.warning("[kvprobe] qsa layer_id=%r mode=%s capture=%s wrote_kv=%s "
                       "-> %s", layer.layer_id, mode, cap, wrote_kv,
                       "probed" if layer.layer_id in _slot
                       else "prefill boundary"
                       if mode.is_extend_without_speculative() else "not probed")
    if mode.is_extend_without_speculative():
        if not cap:
            _dump()
        return
    if not wrote_kv or layer.layer_id not in _slot:
        return
    if cap and not _capture_ok():
        return
    if not isinstance(topk_indices, torch.Tensor) or topk_indices.dim() != 2:
        return
    if _ctr is None:
        _alloc(torch.cuda.current_device())
    seq_lens = forward_batch.seq_lens
    if not isinstance(seq_lens, torch.Tensor):
        return
    rows, width = topk_indices.shape
    if rows == 0 or width == 0:
        return
    idx = topk_indices if topk_indices.dtype == torch.int64 \
        else topk_indices.to(torch.int64)
    _sel_hash[(1,)](idx, _sring, _ctr, seq_lens, rows * width, width,
                    SLOT=_slot[layer.layer_id], CAP=_CAP, COLS=_SEL_COLS,
                    HEAD=4, BLOCK=512, num_warps=4)
    _kv_tick[(1,)](_ctr, SLOT=_slot[layer.layer_id])


def lk_kv_probe(backend, layer, forward_batch, wrote_kv=True):
    """Hash what ``layer``'s attention is about to read, per position bucket.

    ``wrote_kv`` says whether this step's own KV rows are already in the cache.
    The buckets cover positions [0, seq_lens[0]), which is the range the read
    length column says the attention reads, so on a decode step the token written
    by this very step is inside the range and the call has to come after the
    store; a verify step's draft rows are past it either way. The prefill call
    only carries the request boundary (wrote_kv=False), because a prefill's
    ragged path stores through a different helper.

    A request's first prefill chunk ships the previous request's file: the hashes
    live in this module's own buffer, so the dump does not touch the live cache
    and is unaffected by the new request already having rewritten it.
    """
    if not _DIR:
        return
    mode = forward_batch.forward_mode
    cap = _capture_mode()
    key = (layer.layer_id, str(mode), cap, wrote_kv)
    if key not in _seen:                       # one line per shape of call, ever
        _seen.add(key)
        logger.warning("[kvprobe] layer_id=%r mode=%s capture=%s wrote_kv=%s -> %s",
                       layer.layer_id, mode, cap, wrote_kv,
                       "probed" if layer.layer_id in _slot
                       else "prefill boundary"
                       if mode.is_extend_without_speculative() else "not probed")
        if len(_seen) == 40:
            logger.warning("[kvprobe] %d distinct call shapes so far; the layer set "
                           "to probe is %s", len(_seen), _LAYERS)
    if layer.layer_id not in _slot:
        return
    if mode.is_extend_without_speculative():
        if not cap:
            _dump()
        return
    if not wrote_kv:
        return
    if cap and not _capture_ok():
        return
    seq_lens = forward_batch.seq_lens
    pool = getattr(backend, "req_to_token_pool", None)
    r2t = getattr(pool, "req_to_token", None)
    rpi = getattr(forward_batch, "req_pool_indices", None)
    if r2t is None or rpi is None or not isinstance(seq_lens, torch.Tensor):
        return
    if _ring is None:
        _alloc(torch.cuda.current_device())
    kv = backend.kv_layers.read(layer.layer_id).kv()
    if kv is None or kv[0] is None or kv[0].dim() != 3:
        return
    k, v = kv[0], kv[1]
    if k.stride(1) != k.shape[2] or k.stride(2) != 1 or v.stride(1) != v.shape[2] \
            or v.stride(2) != 1:
        return                               # rows are not addressable as one span
    if k.stride(0) != k.shape[1] * k.shape[2]:
        return
    bs = rpi.shape[0]
    hd = k.shape[1] * k.shape[2]
    slot = _slot[layer.layer_id]
    _kv_hash[(_NB,)](
        k, v, r2t, rpi, seq_lens, _ring, _ctr, r2t.stride(0),
        NB=_NB, PER=_PER, HD=hd, BLOCK_P=8, CAP=_CAP, COLS=_COLS,
        SLOT=slot, BS=bs, num_warps=4)
    _kv_tick[(1,)](_ctr, SLOT=slot)


_skipped_capture = 0


def _capture_ok():
    """The ring has to exist before a capture, not during one."""
    global _skipped_capture
    if _ring is not None:
        return True
    _skipped_capture += 1
    return False


def _dump():
    global _seq
    if _ring is None or _ctr is None:
        return
    counts = _ctr.tolist()
    if max(counts) == 0:
        return                               # already shipped, or nothing recorded
    torch.cuda.synchronize()
    steps = min(max(counts), _CAP)
    try:
        from sglang.srt.distributed.parallel_state import get_tensor_model_parallel_rank
        rank = get_tensor_model_parallel_rank()
    except Exception:                        # pragma: no cover
        rank = torch.cuda.current_device()
    try:
        os.makedirs(_DIR, exist_ok=True)
        # Never overwrite: _seq restarts at 1 in every process, so two service
        # boots writing into the same directory used to land on the same names and
        # the later request silently replaced the earlier one -- which made "which
        # file belongs to which run?" unanswerable exactly when it mattered. Take
        # the first free index instead.
        _seq += 1
        path = os.path.join(_DIR, "kv%03d_rank%d.pt" % (_seq, rank))
        while os.path.exists(path):
            _seq += 1
            path = os.path.join(_DIR, "kv%03d_rank%d.pt" % (_seq, rank))
        torch.save(dict(ring=_ring[:, :steps].cpu(), sel=_sring[:, :steps].cpu(),
                        counts=counts, steps=steps, topk_cols=_TOPK_COLS,
                        layers=_LAYERS, nb=_NB, per=_PER, cap=_CAP,
                        truncated=int(max(counts) > _CAP), rank=rank),
                   path)
    except Exception as e:                   # noqa: BLE001
        global _off
        if _off == 0:
            import logging
            logging.getLogger(__name__).warning(
                "[kvprobe] dump failed (%r): turning the probe off", e)
        _off = 1
        return
    _ctr.zero_()


# ---------------------------------------------------------------------------
# Launch-plan recorder: which SplitKV count does decode actually get launched
# with, and does that count depend on how many rows share the call?
#
# This is the measurement the batch-context attribution needs and that no amount
# of reading the policy can settle: the count is chosen from total_mblocks, which
# grows with the number of rows in the call, so a neighbour can change a row's
# fp32 combine tree. Whether that happens at the geometry this service runs
# depends on num_n_blocks (a split count of 1 is batch-independent by definition),
# so record the real arguments instead of reasoning about them.
#
# Written as JSON-lines next to the rings, one line per DISTINCT plan, with the
# wall-clock time so a plan can be placed against the request timeline in the
# server log. Plans are resolved rarely (they are cached), so this is cheap and
# it never touches the rings.
# ---------------------------------------------------------------------------

_SPLIT_PATH = None
_SPLIT_SEEN = set()


def _arm_split_recorder():
    global _SPLIT_PATH
    if not _DIR:
        return
    try:
        from sglang.kernels.ops.attention.fa4_sm120.runtime import Sm120ForwardPolicy
    except Exception:                                       # noqa: BLE001
        return
    if getattr(Sm120ForwardPolicy, "_lk_split_recorded", False):
        return
    # staticmethod resolution differs across Python versions: 3.10+ hands back the
    # plain function, older hands back the descriptor. Take whichever we got.
    original = Sm120ForwardPolicy.__dict__["select_num_splits"]
    original = getattr(original, "__func__", original)

    def wrapped(**kwargs):
        value = original(**kwargs)
        try:
            key = tuple(sorted((k, v) for k, v in kwargs.items()
                               if isinstance(v, (int, bool))))
            if key not in _SPLIT_SEEN:
                _SPLIT_SEEN.add(key)
                import json
                import time
                rec = {k: v for k, v in kwargs.items() if isinstance(v, (int, bool))}
                rec["chosen"] = int(value)
                rec["t"] = round(time.time(), 3)
                rec["pid"] = os.getpid()
                with open(_SPLIT_PATH, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
        except Exception:                                   # noqa: BLE001
            pass
        return value

    Sm120ForwardPolicy.select_num_splits = staticmethod(wrapped)
    Sm120ForwardPolicy._lk_split_recorded = True
    _SPLIT_PATH = os.path.join(_DIR, "splitplans-%d.jsonl" % os.getpid())


_arm_split_recorder()
