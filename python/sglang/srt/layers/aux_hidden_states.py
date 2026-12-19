"""Aux hidden states captured for Eagle3/DFlash draft models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, List, Optional, Sequence, Tuple, Union

import torch

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# Two representations coexist: models migrated to AuxHiddenStatePacker pass one
# packed [tokens, K * hidden] tensor, the rest still pass a list of K tensors.
AuxHiddenStates = Union[torch.Tensor, List[torch.Tensor]]


class AuxHiddenStateList(list):
    """Retain aux snapshots independently of storage reused by later layers."""

    def capture(self, hidden: torch.Tensor, *, owned: bool = False) -> None:
        """Copy borrowed storage, or adopt a value whose ownership is transferred.

        Views and reusable communication buffers are borrowed even when they
        are different tensor objects from the source.
        """
        self.append(hidden if owned else hidden.clone())

    def slot(
        self, like: torch.Tensor, *, rows: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """The list form of AuxHiddenStatePacker.slot: hand back a private tensor
        shaped like ``like`` for the producer to write in place.

        Producers that fill their destination through ``slot`` (the DSPARK tap
        does) must not care which accumulator they were given: the packer writes
        into its packed buffer, the list allocates one tensor per capture. Same
        bytes either way; the list is the cheap form when the capture rows are a
        fraction of the batch (see deepseek_v4._dspark_capture).
        """
        if rows is not None:
            raise ValueError(
                "AuxHiddenStateList cannot take a capture in row bands; a banded "
                "producer needs an AuxHiddenStatePacker built with rows=CAP"
            )
        fresh = torch.empty_like(like)
        self.append(fresh)  # already private storage, so nothing to clone
        return fresh


class AuxHiddenStatePacker:
    """Drop-in for the ``[]`` a model collects Eagle3/DFlash captures into.

    Each ``.append()`` writes into one preallocated ``[tokens, K * hidden]``
    buffer, avoiding the list path's transient ~2x HBM at ``torch.cat``.
    Assumes all captures share leading shape and feature size.

    ``for_batch`` writes into a decode graph runner's buffer when the batch
    carries one, so every graph size aliases it instead of pinning its own.

    Built with ``rows=CAP`` it instead accepts each capture in row bands, for a
    model whose forward runs inside the super-chunk inner loop.

    ``area`` is standing packed storage reserved before the KV pool, sliced to the
    forward's rows; without it the pack is allocated inside the forward.
    """

    def __init__(
        self,
        num_captures: int,
        out: Optional[torch.Tensor] = None,
        rows: Optional[int] = None,
        area: Optional[torch.Tensor] = None,
    ) -> None:
        self._num_captures = int(num_captures)
        self._buffer = out
        self._feature_size: Optional[int] = None
        self._idx = 0
        # Set only when a capture reaches this packer in row bands, i.e. while
        # the super-chunk wrapper loops the forward in inner chunks: the buffer
        # is CAP rows tall, which the first chunk's leading shape cannot tell
        # us. ``_col`` is the capture being filled and ``_filled`` the rows it
        # has taken so far, so a full band pass advances to the next column.
        self._rows = None if rows is None else int(rows)
        self._col = 0
        self._filled = 0
        self._area = area
        # Set when the packed buffer is a view of standing storage, so the census
        # does not price the pack a second time as a step-held stream.
        self._standing = False

    @classmethod
    def for_batch(
        cls, forward_batch: ForwardBatch, num_captures: int, rows: Optional[int] = None
    ) -> AuxHiddenStatePacker:
        return cls(num_captures, out=forward_batch.aux_hidden_states_buffer, rows=rows)

    def slot(
        self, like: torch.Tensor, *, rows: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """Take the next capture's view of the packed buffer, shaped like ``like``,
        for a producer that writes it in place.

        ``rows=(lo, hi)`` instead takes the view of one row band of the capture
        being filled, for a model running inside the super-chunk inner loop, where
        a capture arrives piece by piece instead of as one CAP-shape copy per
        captured layer; the destination is the same single column either way.
        Bands of one capture have to *tile* it: grouped, in increasing row order,
        no gaps and no overlap -- which is what a layer loop over one token plan
        produces.

        Tiling is enforced, not assumed. Both ways of breaking it are otherwise
        silent, and both leave wrong bytes in the draft model's input: a band that
        skips rows leaves whatever the allocator had there, and one that overlaps
        rewrites rows that were already right. Either needs only a row count that
        disagrees with the buffer, which is exactly what a lost or stale
        super-chunk plan hands over.
        """
        feature_size = int(like.shape[-1])
        if rows is None:
            if self._rows is not None:
                raise RuntimeError(
                    "aux capture mixes whole-tensor and banded writes: this packer "
                    "was built with a row count, i.e. for the super-chunk inner "
                    "loop, where every capture arrives in bands"
                )
            if self._feature_size is None:
                self._feature_size = feature_size
                self._init_buffer(
                    like, (*like.shape[:-1], feature_size * self._num_captures)
                )
            start = self._idx * self._feature_size
            self._idx += 1
            return self._buffer[..., start : start + self._feature_size]

        lo, hi = int(rows[0]), int(rows[1])
        if self._rows is None:
            raise RuntimeError(
                "aux capture asked for a band but this packer was built without a "
                "row count, i.e. for the whole-tensor form"
            )
        if self._feature_size is None:
            self._feature_size = feature_size
            self._init_buffer(like, (int(self._rows), feature_size * self._num_captures))
        elif self._filled == self._rows:
            self._col += 1
            self._filled = 0
        if self._col >= self._num_captures:
            raise RuntimeError(
                f"aux capture bands out of order: column {self._col} of "
                f"{self._num_captures}, rows {self._filled} of {self._rows}"
            )
        # _filled is the row this column has filled up to, so it is also the row
        # the next band has to start at.
        if lo != self._filled or hi <= lo:
            raise RuntimeError(
                f"aux capture bands must tile one column in order: column {self._col} "
                f"is filled to row {self._filled}, got [{lo}, {hi})"
            )
        if self._filled + (hi - lo) > self._rows:
            raise RuntimeError(
                f"aux capture band [{lo}, {hi}) overruns column {self._col} of "
                f"{self._num_captures}, which holds {self._rows} rows"
            )
        start = self._col * self._feature_size
        self._filled += hi - lo
        return self._buffer[lo:hi, start : start + self._feature_size]
    def slot_of(self, shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
        """``slot`` for a capture of ``shape`` and ``dtype``; needs the ``out``
        buffer, for a producer that has no tensor of the capture's dtype. A packer
        built with a row count takes its captures through ``slot(rows=...)``."""
        if self._rows is not None or self._buffer is None:
            raise RuntimeError(
                "slot_of takes a whole capture; this packer was built with a row"
                " count, i.e. for bands, or has no buffer of its own"
            )
        feature_size = int(shape[-1])
        if self._feature_size is None:
            full = (*shape[:-1], feature_size * self._num_captures)
            if tuple(self._buffer.shape) != tuple(full) or self._buffer.dtype != dtype:
                raise ValueError(
                    f"aux hidden output buffer is {tuple(self._buffer.shape)} "
                    f"{self._buffer.dtype}, captures need {full} {dtype}"
                )
            self._feature_size = feature_size
        start = self._idx * self._feature_size
        self._idx += 1
        return self._buffer[..., start : start + self._feature_size]

    def _init_buffer(self, like: torch.Tensor, shape) -> None:
        """Aliasing rule shared by the three forms: the buffer a decode graph
        owns, else a slice of the standing area, else fresh storage; each says so
        loudly when it does not fit."""
        if self._buffer is None:
            if self._area is None:
                self._buffer = like.new_empty(shape)
            else:
                self._buffer = self._area_view(like, shape)
                self._standing = True
            self._declare_stream()
        elif (
            tuple(self._buffer.shape) != tuple(shape)
            or self._buffer.dtype != like.dtype
        ):
            raise ValueError(
                f"aux hidden output buffer is {tuple(self._buffer.shape)} "
                f"{self._buffer.dtype}, captures need {tuple(shape)} {like.dtype}"
            )

    def _area_view(self, like: torch.Tensor, shape) -> torch.Tensor:
        rows, width = int(shape[0]), int(shape[1])
        if int(self._area.shape[1]) != width or self._area.dtype != like.dtype:
            raise ValueError(
                f"the aux pack area is {tuple(self._area.shape)} "
                f"{self._area.dtype}, captures need {tuple(shape)} {like.dtype}"
            )
        if rows > int(self._area.shape[0]):
            raise RuntimeError(
                f"a forward of {rows} rows is wider than the "
                f"{int(self._area.shape[0])}-row pack area, which is sized as wide "
                "as one forward is allowed to be"
            )
        return self._area[:rows]

    def _declare_stream(self) -> None:
        """Say what the pack costs per token row: it is allocated inside this call, so it
        never appears in the argument list a step's streams are named from."""
        from sglang.srt.model_executor.step_streams import (
            declare_step_stream_bytes,
            report_site_width,
        )

        rows = int(self._buffer.shape[0])
        per_row = (
            self._feature_size * self._num_captures * self._buffer.element_size()
        )
        if not self._standing:
            declare_step_stream_bytes("aux_hidden_pack", per_row)
        # Standing storage was charged to the pool profile where it was reserved;
        # pricing it again here would be a second derivation of the same bytes.
        report_site_width("aux_hidden_pack", rows)

    def append(
        self, hidden: torch.Tensor, *, rows: Optional[Tuple[int, int]] = None
    ) -> None:
        """Store one capture: the whole tensor, or one ``[lo, hi)`` band of it."""
        self.slot(hidden, rows=rows).copy_(hidden)

    def extend(self, hiddens: Iterable[torch.Tensor]) -> None:
        for hidden in hiddens:
            self.append(hidden)

    def capture(
        self,
        hidden: torch.Tensor,
        *,
        owned: bool = False,
        rows: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Write directly to the final packed buffer, without an intermediate copy."""
        self.append(hidden, rows=rows)

    def _captures_done(self) -> int:
        """Captures fully stored, in either form."""
        if self._rows is None:
            return self._idx
        return self._col + (1 if self._filled == self._rows else 0)

    @property
    def banded(self) -> bool:
        """Whether captures arrive in row bands (built with ``rows=CAP``, i.e. the
        model runs its forward inside the super-chunk inner loop), or one whole
        CAP-shaped tensor at a time."""
        return self._rows is not None

    def __len__(self) -> int:
        return self._captures_done()

    def finalize(self) -> torch.Tensor:
        """Return the packed buffer; callers guard the empty case on ``len()``."""
        done = self._captures_done()
        if self._feature_size is None or done != self._num_captures:
            raise RuntimeError(
                f"captured {done} of {self._num_captures} aux hidden states"
            )
        return self._buffer


# Both collectors accept borrowed values through capture; storage belongs to aux.
AuxHiddenStateAccumulator = Union[AuxHiddenStateList, AuxHiddenStatePacker]


def pack_aux_hidden_states(aux_hidden_states: AuxHiddenStates) -> torch.Tensor:
    if isinstance(aux_hidden_states, torch.Tensor):
        return aux_hidden_states
    if isinstance(aux_hidden_states, AuxHiddenStatePacker):
        return aux_hidden_states.finalize()
    if len(aux_hidden_states) == 1:
        return aux_hidden_states[0]
    from sglang.srt.model_executor.step_streams import (
        declare_step_stream_bytes,
        report_site_width,
    )

    # The list path pays for both the K private captures and the packed result, alive together
    # at the cat; the packer path above pays once, which is why it exists.
    rows = int(aux_hidden_states[0].shape[0])
    per_row = sum(
        int(t.shape[-1]) * t.element_size() for t in aux_hidden_states
    )
    declare_step_stream_bytes("aux_hidden_captured", per_row)
    declare_step_stream_bytes("aux_hidden_cat", per_row)
    report_site_width("aux_hidden_cat", rows, rounds=len(aux_hidden_states))
    return torch.cat(aux_hidden_states, dim=-1)
