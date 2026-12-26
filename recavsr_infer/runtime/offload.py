"""DiT block weights kept in host memory and copied to the GPU just ahead of use.

The 30 blocks hold almost all of the 10.6 GB of weights, but a step only needs one block
at a time. With streaming on, each block's tensors live in one page-locked host buffer,
and the GPU holds two slots of one block each. While block i computes, a side stream
copies block i+1 into the other slot; after the last block it copies the first one, so
the next step starts from a loaded slot. The tensors point at the slot only between
``enter`` and ``leave``. The weights are copied bit for bit, so the output does not
change.

Adapted from the RelayVSR fork (https://github.com/sh202603/RelayVSR, Apache-2.0).
"""

from __future__ import annotations

import contextlib
import itertools
import warnings

import torch
import torch.nn as nn

from ..host_memory import locked_empty

_ALIGN = 512  # what the CUDA caching allocator guarantees, so kernels see the same alignment


def block_tensors(block: nn.Module, skip=()) -> list[torch.Tensor]:
    """The parameters and buffers of ``block`` except those of the modules in ``skip``."""
    skipped = {
        id(t)
        for module in skip
        for t in itertools.chain(module.parameters(), module.buffers())
    }
    return [
        t
        for t in itertools.chain(block.parameters(), block.buffers())
        if t is not None and id(t) not in skipped
    ]


def _layout(tensors):
    offsets, size = [], 0
    for t in tensors:
        offsets.append(size)
        size += -(-t.numel() * t.element_size() // _ALIGN) * _ALIGN
    return offsets, size


def _views(flat: torch.Tensor, tensors, offsets) -> list[torch.Tensor]:
    return [
        flat[offset : offset + t.numel() * t.element_size()].view(t.dtype).view(t.shape)
        for t, offset in zip(tensors, offsets)
    ]


class BlockStreamer:
    """Streams the weights of blocks through two GPU slots; see the module docstring.

    ``pack(block)`` moves the weights of one block, wherever they are, into page-locked
    host memory; ``start()`` then allocates the slots once every block is packed.
    Blocks may run in any order; in order, every copy overlaps the computation of the
    block before. The tensors of the modules in ``skip`` are left where they are and
    are not streamed.
    """

    def __init__(self, device: torch.device):
        self.device = torch.device(device)
        self.pinned = True
        self.tensors, self.layouts, self.host, self.host_views = [], [], [], []

    def pack(self, block: nn.Module, dtype: torch.dtype | None = None, skip=()) -> None:
        ts = block_tensors(block, skip)
        if dtype is not None:
            for t in ts:
                if t.is_floating_point() and t.dtype != dtype:
                    t.data = t.data.to(dtype)
        offsets, size = _layout(ts)
        flat = self._host_memory(size)
        views = _views(flat, ts, offsets)
        for t, view in zip(ts, views):
            view.copy_(t)
            # The original storage goes away once nothing else refers to it.
            t.data = view
        self.tensors.append(ts)
        self.layouts.append((offsets, size))
        self.host.append(flat)
        self.host_views.append(views)

    def start(self) -> None:
        torch.cuda.empty_cache()
        self.sizes = [size for _, size in self.layouts]
        slot_size = max(self.sizes)
        self.slots = [
            torch.empty(slot_size, dtype=torch.uint8, device=self.device)
            for _ in range(2)
        ]
        self.slot_views = [
            [
                _views(slot, ts, offsets)
                for ts, (offsets, _) in zip(self.tensors, self.layouts)
            ]
            for slot in self.slots
        ]
        main = torch.cuda.current_stream(self.device)
        self.side = torch.cuda.Stream(self.device)
        self.ready = [torch.cuda.Event() for _ in range(2)]
        # The first copy into a new slot waits for the work queued before the slot was
        # allocated: its memory may have belonged to a tensor that work still uses.
        self.free = [main.record_event() for _ in range(2)]
        self.loaded: list[int | None] = [None, None]
        self.current: int | None = None

    def _host_memory(self, size):
        if not self.pinned:
            return torch.empty(size, dtype=torch.uint8)
        try:
            return locked_empty((size,), torch.uint8)
        except (RuntimeError, OSError, ValueError) as error:
            # Locking can fail when the OS refuses that much memory. Pageable memory still
            # gives the same output, but every copy stalls the host until it is done.
            warnings.warn(
                f"Weight streaming could not lock host memory ({error}); "
                "using pageable memory, which is slower.",
                stacklevel=2,
            )
            self.pinned = False
            return torch.empty(size, dtype=torch.uint8)

    @property
    def host_bytes(self) -> int:
        return sum(self.sizes)

    @property
    def slot_bytes(self) -> int:
        return sum(slot.numel() for slot in self.slots)

    def _load(self, index: int, slot: int) -> None:
        with torch.cuda.stream(self.side):
            # Block until the main stream has finished reading the previous block in the slot.
            self.side.wait_event(self.free[slot])
            size = self.sizes[index]
            self.slots[slot][:size].copy_(self.host[index], non_blocking=True)
            self.ready[slot].record(self.side)
        self.loaded[slot] = index

    def enter(self, index: int) -> None:
        """Point the tensors of block ``index`` at a loaded slot and prefetch the next."""
        if index in self.loaded:
            slot = self.loaded.index(index)
        else:
            slot = 0 if self.current is None else 1 - self.current
            self._load(index, slot)
        torch.cuda.current_stream(self.device).wait_event(self.ready[slot])
        for t, view in zip(self.tensors[index], self.slot_views[slot][index]):
            t.data = view
        self.current = slot
        following = (index + 1) % len(self.tensors)
        if following != index and following not in self.loaded:
            self._load(following, 1 - slot)

    def leave(self, index: int) -> None:
        self.free[self.current].record(torch.cuda.current_stream(self.device))
        for t, view in zip(self.tensors[index], self.host_views[index]):
            t.data = view

    @contextlib.contextmanager
    def block(self, index: int):
        self.enter(index)
        try:
            yield
        finally:
            self.leave(index)
