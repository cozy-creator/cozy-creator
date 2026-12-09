"""The records varena's native calls return, by key: `_ext.pyi` names them, and their readers type
what they read with them. Plain dicts at run time."""

from typing import Literal, TypedDict


class ReclaimedByReason(TypedDict):
    allocator: int
    room: int


class DeviceStats(TypedDict):
    reserved_bytes: int
    resident_bytes: int
    ready_bytes: int
    pinned_bytes: int
    reclaimable_bytes: int
    regions: int
    fills: int
    hits: int
    evictions: int
    reclaimed_bytes: int
    prefetch_unused_bytes: int
    context_joins: int
    driver_physical_ooms: int
    event_waits: int
    #: this process's bytes on the card outside its books (context, kernel modules, local memory,
    #: libraries' handles), as last measured; 0 where it can't be
    out_of_books_bytes: int
    #: what every map leaves free for the driver's own allocations still expected
    driver_room_bytes: int
    #: that room as the last request began
    driver_room_begin_bytes: int
    #: this process's context's measured cost; 0 where NVML could not read the card
    context_bytes: int
    #: the most a process of this model set held outside its books here, as learned; 0 for a new set
    out_of_books_learned_bytes: int
    reclaimed_by_reason: ReclaimedByReason
    poisoned: bool


class PagesStats(TypedDict):
    scope: str
    pages: int
    bytes: int
    room: int
    cap: int
    headroom: int
    pressed: bool
    pinned: bool
    refused: str | None
    wanted: int
    pin_failed: int
    reserved: int
    reserved_ahead: int
    ahead_canceled: int
    ahead_failed: int
    keep_ns: int
    reserve_ns: int
    let_go_scope: str
    let_go: dict[str, int]
    making: int
    freeing: int
    store_reads_scope: str
    #: (set, block, O_DIRECT bytes, cached bytes, ns)
    store_reads: list[tuple[str, int, int, int, int]]
    read_ahead_scope: str
    read_ahead: int
    read_ahead_bytes: int
    read_ahead_refused: int
    persisted_scope: str
    persisted: int
    persisted_bytes: int
    persist_skipped: int
    persist_failed: int
    persist_ns: int


class PlanPhase(TypedDict):
    name: str
    regions: int
    bytes: int


class PlanFacts(TypedDict):
    device: int
    scope: str
    phases: list[PlanPhase]


class CacheStats(TypedDict):
    reserved_bytes: int
    mapped_bytes: int
    live_bytes: int
    pending_bytes: int
    ready_bytes: int


class HostCacheStats(TypedDict):
    reserved_bytes: int
    mapped_bytes: int


class HostAddressing(TypedDict):
    attribute: int | None
    attribute_error: str | None
    same_address: bool | None
    registration_error: str | None
    supported: bool
    in_place: bool
    why: str | None


class CacheOwnerFacts(TypedDict):
    id: int
    registered: bool
    requestable: bool
    closing: bool
    running: bool
    retired: bool
    callbacks: int
    returned: int
    declined: int
    deferred: int
    failed: str | None
    retirement_failed: str | None


class CacheRequestFacts(TypedDict):
    queued: int
    running: bool
    returned: int
    declined: int
    failed: int
    finished: bool
    cancelled: bool
    observed_release_bytes: int


class Room(TypedDict):
    capacity: int
    working_live: int
    pinned: int
    weights_resident: int
    free: int


class Refusal(TypedDict):
    requested: int
    capacity: int
    working_live: int
    pinned: int
    weights_resident: int
    pools: int
    caches: int
    offered: int
    #: host memory refused it too (varena's last resort): bytes wanted, free under the limit, the limit; 0 when not
    host_wanted: int
    host_free: int
    host_limit: int


class WorkingStats(TypedDict):
    weights_resident: int
    weights_filled: int
    driver_reservation: int
    allocated_bytes: int
    allocated_peak: int
    mapped_bytes: int
    mapped_peak: int
    pending_bytes: int
    pools_bytes: int
    allocated_capacity: int
    free_bytes: int
    reclaimable_bytes: int
    unassigned_bytes: int
    pools: int
    event_handles: int
    allocations: int
    frees: int
    ooms: int
    driver_memory_calls: int
    driver_physical_ooms: int
    driver_memory_ns: int
    driver_memory_longest_ns: int
    remapped_bytes: int
    remapped_chunks: int
    retire_unmap_ns: int
    retire_unmap_longest_ns: int
    pending_cross_stream: int
    pending_cross_stream_bytes: int
    observed_mapped: int
    observed_retired: int
    observed_ns: int
    reclaim_ns: int
    reclaim_longest_ns: int
    reclaim_longest_step: int
    reclaim_gpu_wait_ns: int
    reclaim_completed_working_ns: int
    reclaim_contentless_ns: int
    reclaim_idle_pools_ns: int
    reclaim_pending_working_ns: int
    reclaim_idle_peers_ns: int
    reclaim_weights_ns: int
    reclaim_join_ns: int
    reclaim_owner_caches_ns: int
    reclaim_peers_ns: int
    reclaim_high_weights_ns: int
    event_queries: int
    event_records: int
    event_waits: int
    context_joins: int
    prefetch_attempts: int
    prefetch_admissions: int
    prefetch_declines: int
    split_decisions: int
    split_lookups: int
    room_moves: int
    room_outside_moves: int
    cache_reserved_bytes: int
    cache_mapped_bytes: int
    cache_live_bytes: int
    cache_pending_bytes: int
    #: the last resort: pinned host memory its segments hold now and at most, segments pinned,
    #: allocations served there and their bytes, and those host memory refused too
    host_working_bytes: int
    host_working_peak: int
    host_working_allocs: int
    host_working_served: int
    host_working_served_bytes: int
    host_working_refusals: int
    #: refusals on a thread whose caller had a cheaper way out (`torch.fallback`), which answered them
    answered_ooms: int


class SplitContext(TypedDict):
    eligible: bool
    reason: str


class SplitSelection(TypedDict):
    stream: int
    allocation_backing_bytes: int
    choice_id: str
    eligible: list[str]
    required_bytes: int
    available_bytes: int
    basis: str
    plan_generation: int
    phase: str | None
    phase_weight_bytes: int
    budget_bytes: int
    capacity_bytes: int
    live_bytes: int


class SplitObservation(TypedDict):
    observation_id: int
    key: str
    choice_id: str
    peak_bytes: int | None
    backing_peak_bytes: int | None
    observed: bool
    pending: bool
    published: bool
    reason: str
    successful_passes: int
    refused_bytes: int


PhaseMode = Literal["eager", "capture", "replay", "preparation"]


class PhaseObservation(TypedDict):
    split_observations: list[SplitObservation]
    observation_id: int
    mode: PhaseMode
    key: str | None
    peak_bytes: int
    total_peak_bytes: int
    backing_peak_bytes: int
    published: bool
    invalidated: bool
    reason: str
    successful_peak_bytes: int
    successful_passes: int


class PhaseControllerFacts(TypedDict):
    transitions: int
    active: str | None
    observations: list[PhaseObservation]
    active_observations: int
    policy: str


class Verdict(TypedDict):
    """A pass refused (`_varena_pass_mark`): what it needed against the room."""

    need_bytes: int
    room_bytes: int
    held_bytes: int
    escaped_bytes: int
    transient_bytes: int
    floor_bytes: int
    learned: bool
    #: (site, bytes)
    sites: list[tuple[str, int]]


class EscapeRecord(TypedDict):
    head: str
    passes: int
    carried_bytes: int
    carried_sites: list[tuple[str, int]]
    escaped_bytes: int
    escaped_peak_bytes: int
    escaped_sites: list[tuple[str, int]]
    growth_bytes: int
    transient_bytes: int | None
    refused: Verdict | None
