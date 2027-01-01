//! Owning workspace: page-aligned, grow-only, reused per worker.
//!
//! A workspace belongs to exactly one owner — a `tcontract_exec::Pool` or a caller
//! that wants reuse — and is *lent* to the driver for one call at a time. There
//! is deliberately no process-global arena: storage handed to a team is
//! returned to the provider that issued it, and a second owner can never see
//! it.
//!
//! Two payload shapes:
//!
//! * **worker buffers** — the packed A block, the accumulator tile and the
//!   scratch vector of one thread. They are allocated by the thread that will
//!   write them, which is what makes their first touch local to the node that
//!   keeps using them. Each thread's slot also keeps the one-participant
//!   packed B panel and block-scatter vector, so a warm one-participant call
//!   takes no provider-wide lock.
//! * **team sets** — for a call with more than one participant, the shared
//!   packed B panel, the team's scatter vectors and its barriers. They are
//!   taken exclusively for the duration of a call and returned on drop, so two
//!   concurrent executes can never share one.
//!
//! On a token minted by a persistent [`threadteam::Team`] the drivers keep the
//! worker buffers and the packed B panels in the team's own workspace
//! (tcontract-rs#239): no worker slot is created, and a team set lends only
//! its scatter vectors and its per-domain barriers.
//!
//! # Exclusivity
//!
//! Each worker slot has its own lock, and the provider-wide state is only the
//! slot registry and the shared team-set free list. A thread finds its slot
//! through a non-owning thread-local cache of `Weak` handles keyed by the
//! provider's never-reused key; the cache entry stores the registry handle
//! when the slot is created, so a warm lookup does not touch the shared
//! registry `Arc` refcount. The storage is still the provider's and is freed
//! when it drops, and expired entries are pruned on every lookup. The
//! cache also removes its slot from the registry when the thread exits, so the
//! slots of departed threads do not accumulate; a slot with a part still
//! checked out (for example a lease moved to another thread) is removed when
//! that part returns. During thread teardown, after the cache has been
//! destroyed, a lookup falls back to an unregistered call-local slot instead
//! of panicking. A slot's contents are touched only while that slot's lock is
//! held, except for a checked-out part (`worker` or one-participant `single`
//! set): it is taken out of the slot, which becomes `None` so a re-entrant call
//! on the same thread finds nothing and allocates fresh call-local buffers
//! instead of aliasing the ones its outer call is using (waiting for itself
//! would deadlock). No slot lock is held across a callback or a preparation
//! that may re-enter or panic; `trim` and the accounting snapshot visit every
//! slot under its own lock and therefore never observe or free a checked-out
//! part.
//!
//! `ArenaProvider::traced()` additionally records every growth's thread and
//! size, which is how the tests prove that a worker's buffers were allocated by
//! the worker. Tracing is off by default and only covers buffers the owner
//! keeps; the fresh re-entrant path is not traced.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex, Weak};

/// The 4096-byte alignment every buffer in the workspace has.
const PAGE: usize = 4096;

/// Bytes and counts one execute needs. Buffer sizes are bytes because the
/// provider is element-type erased: the driver knows the element type and
/// converts its real counts once.
///
/// A zero entry never allocates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkspaceReq {
    /// This thread's packed A block.
    pub a_bytes: usize,
    /// This thread's accumulator tile, including any induced-method scratch.
    pub tile_bytes: usize,
    /// Elements reserved for this thread's scatter scratch.
    pub worker_scatter: usize,
    /// The team's shared packed B panel.
    pub b_bytes: usize,
    /// Elements reserved for the team's block-scatter vectors.
    pub team_scatter: usize,
    /// Barriers the team needs, or zero when nothing is shared.
    pub barriers: usize,
}

impl WorkspaceReq {
    /// The payload this request needs, in bytes: the buffers, the `i64` scatter
    /// elements and the barriers. It is the value a [`Workspace`] is sized to and
    /// the amount [`Workspace::have`] reports.
    ///
    /// # Examples
    ///
    /// ```
    /// use tcontract_exec::WorkspaceReq;
    /// let req = WorkspaceReq { a_bytes: 16, team_scatter: 2, ..Default::default() };
    /// assert_eq!(req.bytes(), 16 + 2 * core::mem::size_of::<i64>());
    /// ```
    pub fn bytes(&self) -> usize {
        self.a_bytes
            + self.tile_bytes
            + self.b_bytes
            + (self.worker_scatter + self.team_scatter) * core::mem::size_of::<i64>()
            + self.barriers * core::mem::size_of::<Barrier>()
    }

    /// How one participant's worker buffers sit in a single per-member slot
    /// of a persistent [`threadteam::Team`]'s workspace (tcontract-rs#239):
    /// the packed `A` block, the accumulator tile and the scatter windows, in
    /// that order, each page-aligned as the [`ArenaProvider`]'s buffers are.
    ///
    /// # Examples
    ///
    /// ```
    /// use tcontract_exec::WorkspaceReq;
    /// let req = WorkspaceReq { a_bytes: 100, tile_bytes: 8, worker_scatter: 3, ..Default::default() };
    /// let m = req.member_layout();
    /// assert_eq!((m.a, m.tile, m.scatter), (0, 4096, 8192));
    /// assert!(m.layout.size() >= m.scatter + 3 * 8);
    /// assert_eq!(m.layout.align(), 4096);
    /// ```
    pub fn member_layout(&self) -> MemberLayout {
        let up = |n: usize| n.next_multiple_of(PAGE);
        let tile = up(self.a_bytes);
        let scatter = up(tile + self.tile_bytes);
        let end = scatter + self.worker_scatter * core::mem::size_of::<i64>();
        MemberLayout {
            // A slot is never zero-sized (threadteam refuses that), so an
            // empty request still asks for one page.
            layout: std::alloc::Layout::from_size_align(end.max(1), PAGE)
                .expect("member slot layout"),
            a: 0,
            tile,
            scatter,
        }
    }

    /// Whether `have` covers every component of this request.
    ///
    /// Capacity is checked component-wise, never by the byte total: a large A
    /// block does not stand in for a missing B panel, and the driver would grow
    /// the arena for the shortage rather than refuse it. [`Workspace::reserve`]
    /// keeps the same component-wise maxima.
    pub fn covered_by(&self, have: &WorkspaceReq) -> bool {
        self.a_bytes <= have.a_bytes
            && self.tile_bytes <= have.tile_bytes
            && self.worker_scatter <= have.worker_scatter
            && self.b_bytes <= have.b_bytes
            && self.team_scatter <= have.team_scatter
            && self.barriers <= have.barriers
    }
}

/// One participant's worker buffers inside its per-member slot: byte offsets
/// from the slot's start and the slot's layout. Made by
/// [`WorkspaceReq::member_layout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemberLayout {
    /// The slot's size and alignment (`per_member` of a
    /// [`threadteam::WorkspaceReq`]).
    pub layout: std::alloc::Layout,
    /// Offset of the packed `A` block.
    pub a: usize,
    /// Offset of the accumulator tile.
    pub tile: usize,
    /// Offset of the `i64` scatter windows.
    pub scatter: usize,
}

/// What an owner currently holds and currently lends out.
///
/// Exactness: both values are settled at every checkout, return, team take,
/// lease drop and `trim`, so `ArenaProvider::stats` is exact whenever no
/// execution is in flight. While one is, a checked-out slot is counted at the
/// capacity it had when it was checked out, so `retained_bytes` is an unsettled
/// estimate that can lag growth or shrinkage until the call returns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkspaceStats {
    /// Capacity the owner holds: worker A/tile/scatter and team
    /// panel/scatter/barriers, idle or in use.
    pub retained_bytes: usize,
    /// The part of `retained_bytes` lent to a call right now.
    pub leased_bytes: usize,
}

/// Page-aligned, grow-only, never zeroed storage.
///
/// The caller writes before reading, which is the contract the packing and
/// kernel code already has; zeroing would only double the traffic.
#[derive(Default, Debug)]
struct PageBuf {
    ptr: *mut u8,
    cap: usize,
    /// Owner key this buffer reports growths under, or zero when untraced.
    traced: u64,
}

// SAFETY: the buffer owns its allocation and hands out pointers only through
// `&mut self` or an explicit, contracted call.
unsafe impl Send for PageBuf {}

impl PageBuf {
    /// A buffer that reports its growths under `owner`, for tests that prove
    /// where storage was first touched. Zero means untraced.
    fn traced(owner: u64) -> Self {
        Self {
            traced: owner,
            ..Self::default()
        }
    }

    /// A pointer to at least `bytes` writable, page-aligned bytes, growing the
    /// allocation if needed and reusing it otherwise. `ensure(0)` returns a
    /// dangling but well-aligned pointer and allocates nothing.
    fn ensure(&mut self, bytes: usize) -> *mut u8 {
        if bytes == 0 {
            return std::ptr::NonNull::<u8>::dangling().as_ptr();
        }
        if bytes > self.cap {
            // Grow by doubling, so a sequence of slightly larger calls does not
            // reallocate every time.
            let want = bytes.next_power_of_two();
            let layout = std::alloc::Layout::from_size_align(want, PAGE).expect("workspace layout");
            // SAFETY: `want` is nonzero, and any old block was allocated with
            // this same alignment and a power-of-two size.
            let new = unsafe {
                match self.ptr.is_null() {
                    true => std::alloc::alloc(layout),
                    false => {
                        let old = std::alloc::Layout::from_size_align_unchecked(self.cap, PAGE);
                        std::alloc::realloc(self.ptr, old, want)
                    }
                }
            };
            assert!(
                !new.is_null(),
                "workspace allocation of {want} bytes failed"
            );
            self.ptr = new;
            self.cap = want;
            if self.traced != 0 {
                record(self.traced, want);
            }
        }
        self.ptr
    }

    /// Pointer to the current allocation, or a dangling pointer when empty.
    fn as_ptr(&self) -> *mut u8 {
        if self.ptr.is_null() {
            std::ptr::NonNull::<u8>::dangling().as_ptr()
        } else {
            self.ptr
        }
    }

    /// Bytes currently allocated.
    fn cap_bytes(&self) -> usize {
        self.cap
    }

    /// Release the allocation. Callers must hold the buffer exclusively.
    fn trim(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: allocated with this alignment and a power-of-two size.
            unsafe {
                std::alloc::dealloc(
                    self.ptr,
                    std::alloc::Layout::from_size_align_unchecked(self.cap, PAGE),
                )
            };
            self.ptr = std::ptr::null_mut();
            self.cap = 0;
        }
    }
}

impl Drop for PageBuf {
    fn drop(&mut self) {
        self.trim();
    }
}

/// One thread's buffers, as the owner keeps them between calls.
#[derive(Debug)]
struct WorkerSlot {
    a: PageBuf,
    tile: PageBuf,
    scratch: Vec<i64>,
}

impl WorkerSlot {
    /// `owner` is the tracing key, or zero for an untraced owner.
    fn new(owner: u64) -> Self {
        Self {
            a: PageBuf::traced(owner),
            tile: PageBuf::traced(owner),
            scratch: Vec::new(),
        }
    }

    fn bytes(&self) -> usize {
        self.a.cap_bytes()
            + self.tile.cap_bytes()
            + self.scratch.capacity() * core::mem::size_of::<i64>()
    }

    fn trim(&mut self) {
        self.a.trim();
        self.tile.trim();
        self.scratch = Vec::new();
    }
}

/// A team's shared storage: one packed B panel, the scatter vectors and the
/// barriers that publish the panel between its threads.
///
/// On a persistent [`threadteam::Team`] the panel is normally not used: each
/// L3 domain packs its own panel in the team's per-domain storage, and a
/// domain-shaped set keeps only the scatter vectors, one barrier per domain and
/// the participant-to-domain table ([`TeamLease::domain_of`]); see
/// [`WorkspaceProvider::take_team_domains`]. A grid-shaped set keeps one barrier
/// per column group and no domain table; a planner grid spanning several
/// domains packs its column-group slices in the set's shared panel, which
/// [`Workspace::prepare_for`] warms.
#[derive(Debug, Default)]
struct TeamSet {
    /// The packed B panel.
    b: PageBuf,
    /// Block-scatter vectors for this call, capacity-reused.
    scatter: Vec<i64>,
    /// One barrier per column group when `pm > 1` (grid-shaped), or one per
    /// domain, as wide as the domain (domain-shaped); else empty.
    barriers: Vec<Barrier>,
    pm: usize,
    pn: usize,
    /// Domain-shaped: the width of each domain, in domain order. Empty while
    /// the set is grid-shaped.
    widths: Vec<usize>,
    /// Domain-shaped: each participant's domain, as an index into `widths`.
    ordinal: Vec<usize>,
}

impl TeamSet {
    fn prepare(&mut self, req: &WorkspaceReq, pm: usize, pn: usize) {
        self.scatter.clear();
        self.scatter.reserve(req.team_scatter);
        // A grid-shaped lease has no domain table, even on a set that a
        // domain-shaped lease used last.
        self.ordinal.clear();
        if !self.widths.is_empty() || (self.pm, self.pn) != (pm, pn) {
            // A barrier cannot be reset, so a differently shaped team needs new
            // ones; that is why the free list keeps sets and rebuilds here.
            self.barriers = (0..req.barriers).map(|_| Barrier::new(pm)).collect();
            self.pm = pm;
            self.pn = pn;
            self.widths.clear();
        }
    }

    /// The domain-shaped preparation: the participants' domains from the
    /// region's map, one barrier per domain as wide as the domain. A warm set
    /// whose domains have the same widths keeps its barriers and allocates
    /// nothing.
    fn prepare_domains(
        &mut self,
        req: &WorkspaceReq,
        places: &[threadteam::ParticipantPlace],
        domains: &[threadteam::DomainKey],
    ) {
        self.scatter.clear();
        self.scatter.reserve(req.team_scatter);
        self.ordinal.clear();
        let mut same = self.widths.len() == domains.len();
        for place in places {
            // Domains are few (one per L3 domain of the region), and the map
            // lists them in order of first appearance: a linear search is the
            // whole lookup.
            let d = domains
                .iter()
                .position(|&k| k == place.domain)
                .expect("a participant's domain is one of the region's domains");
            self.ordinal.push(d);
            same &= self.widths.get(d) == Some(&place.domain_width);
        }
        if !same {
            self.widths.clear();
            self.widths.resize(domains.len(), 0);
            for (place, &d) in places.iter().zip(&self.ordinal) {
                self.widths[d] = place.domain_width;
            }
            self.barriers = self.widths.iter().map(|&w| Barrier::new(w)).collect();
            // Not grid-shaped any more: the next grid call rebuilds.
            (self.pm, self.pn) = (0, 0);
        }
    }

    /// The one-participant preparation: only the block-scatter vector is used.
    /// A single participant has no barrier and no domain table, so neither is
    /// allocated for it.
    fn prepare_single(&mut self, req: &WorkspaceReq) {
        self.scatter.clear();
        self.scatter.reserve(req.team_scatter);
        self.barriers.clear();
        self.widths.clear();
        self.ordinal.clear();
    }

    /// Warm only the scatter capacity; used when a shared set's geometry is not
    /// known yet (the real preparation builds its own barriers).
    fn prepare_scatter(&mut self, req: &WorkspaceReq) {
        self.scatter.clear();
        self.scatter.reserve(req.team_scatter);
    }

    fn bytes(&self) -> usize {
        self.b.cap_bytes()
            + self.scatter.capacity() * core::mem::size_of::<i64>()
            + self.barriers.capacity() * core::mem::size_of::<Barrier>()
            + (self.widths.capacity() + self.ordinal.capacity()) * core::mem::size_of::<usize>()
    }
}

/// Where a lease's set returns on drop: the shared free list, or the
/// calling thread's worker slot for a one-participant call.
#[derive(Debug)]
enum LeaseDest {
    Shared,
    Worker(Arc<SlotCell>),
}

/// An exclusive loan of a team set, returned to its owner on drop.
///
/// The set is deliberately opaque: the panel grows only through
/// [`TeamLease::panel`], so every byte the owner hands out is accounted.
#[derive(Debug)]
pub struct TeamLease<'a> {
    owner: &'a ArenaProvider,
    set: Option<TeamSet>,
    dest: LeaseDest,
    /// Bytes this lease has added to the owner's leased total.
    billed: usize,
}

impl<'a> TeamLease<'a> {
    /// Size the shared panel and return its pointer, accounting the growth to
    /// the owner. The driver sizes it because only the driver knows the element
    /// type; the provider keeps the storage.
    pub fn panel(&mut self, bytes: usize) -> *mut u8 {
        let set = self.set.as_mut().expect("team lease holds its set");
        let before = set.b.cap_bytes();
        let ptr = set.b.ensure(bytes);
        let after = set.b.cap_bytes();
        if after != before {
            let delta = after as isize - before as isize;
            match &self.dest {
                LeaseDest::Shared => {
                    let mut pool = self.owner.teams_lock();
                    pool.owned = add_signed(pool.owned, delta, "retained bytes");
                    pool.leased = add_signed(pool.leased, delta, "leased bytes");
                    pool.panel = add_signed(pool.panel, delta, "panel bytes");
                }
                LeaseDest::Worker(cell) => {
                    let mut st = lock(&cell.state);
                    st.single_billed = add_signed(st.single_billed, delta, "leased bytes");
                    st.single_panel_billed =
                        add_signed(st.single_panel_billed, delta, "panel bytes");
                }
            }
            self.billed = add_signed(self.billed, delta, "billed bytes");
        }
        ptr
    }

    /// The team's block-scatter buffer, sized by the driver each call.
    pub fn scatter_mut(&mut self) -> &mut Vec<i64> {
        &mut self.set.as_mut().expect("team lease holds its set").scatter
    }

    /// The team's block-scatter buffer.
    pub fn scatter(&self) -> &[i64] {
        &self.set.as_ref().expect("team lease holds its set").scatter
    }

    /// One barrier per column group, empty when nothing is shared; on a lease
    /// from [`WorkspaceProvider::take_team_domains`], one barrier per domain,
    /// as wide as the domain.
    pub fn barriers(&self) -> &[Barrier] {
        &self
            .set
            .as_ref()
            .expect("team lease holds its set")
            .barriers
    }

    /// The domain of participant `p`, as an index into
    /// [`barriers`](Self::barriers), on a lease from
    /// [`WorkspaceProvider::take_team_domains`]; `None` past the region or on
    /// a grid-shaped lease.
    pub fn domain_of(&self, p: usize) -> Option<usize> {
        self.set
            .as_ref()
            .expect("team lease holds its set")
            .ordinal
            .get(p)
            .copied()
    }

    /// Every participant's domain, as [`domain_of`](Self::domain_of) gives
    /// it, in participant order; empty on a grid-shaped lease.
    pub fn domain_ordinals(&self) -> &[usize] {
        &self.set.as_ref().expect("team lease holds its set").ordinal
    }

    /// The widths of the domains, in domain order, on a lease from
    /// [`WorkspaceProvider::take_team_domains`]; empty on a grid-shaped lease.
    pub fn domain_widths(&self) -> &[usize] {
        &self.set.as_ref().expect("team lease holds its set").widths
    }
}

impl Drop for TeamLease<'_> {
    fn drop(&mut self) {
        if let Some(set) = self.set.take() {
            match &self.dest {
                LeaseDest::Shared => {
                    let mut pool = self.owner.teams_lock();
                    // The scatter vector may have been resized through `scatter_mut`
                    // without going through `panel`, so settle both directions.
                    let delta = set.bytes() as isize - self.billed as isize;
                    pool.owned = add_signed(pool.owned, delta, "retained bytes");
                    pool.leased = sub(pool.leased, self.billed, "leased bytes");
                    pool.teams.push(set);
                }
                LeaseDest::Worker(cell) => {
                    {
                        let mut st = lock(&cell.state);
                        // INVARIANT: this lease is the only holder of the slot's
                        // single set, so `single` is None here; the slot lock is
                        // never held across a callback that may re-enter.
                        st.single = Some(set);
                        st.single_billed = 0;
                        st.single_panel_billed = 0;
                    }
                    cell.reclaim_if_orphaned();
                }
            }
        }
    }
}

mod sealed {
    /// Only the crate's own owner implements [`WorkspaceProvider`](super::WorkspaceProvider):
    /// the driver writes through the raw pointers it hands out, so an
    /// implementation must honour the arena's buffer and exclusivity contracts.
    pub trait Sealed {}
    impl Sealed for super::ArenaProvider {}
}

/// Storage an execution may borrow. Implemented by the owner; the driver only
/// ever sees this trait, so nothing here depends on the driver.
///
/// Sealed: [`ArenaProvider`] is the supported way to lend reusable storage, and
/// the trait is deliberately not implementable outside this crate.
pub trait WorkspaceProvider: sealed::Sealed + Sync {
    /// Run `f` with this thread's A block, tile and scatter scratch. A
    /// re-entrant call on the same thread gets fresh buffers instead of the
    /// ones its outer call is using.
    fn with_worker(&self, req: &WorkspaceReq, f: &mut dyn FnMut(*mut u8, *mut u8, &mut Vec<i64>));

    /// Take the team set for `pm x pn`, exclusively, until the lease drops.
    ///
    /// A one-participant request (`pm == 1 && pn == 1`) uses the calling
    /// thread's worker slot (its packed `B` panel and block-scatter vector),
    /// falling back to the shared free list on a re-entrant call.
    fn take_team(&self, req: &WorkspaceReq, pm: usize, pn: usize) -> TeamLease<'_>;

    /// Take a team set shaped by a region's domains (tcontract-rs#239): the
    /// shared scatter vectors, one barrier per domain (as wide as the domain)
    /// and each participant's domain, exclusively, until the lease drops.
    ///
    /// This is the domain-shaped lease of the persistent-[`threadteam::Team`]
    /// path, where the packed `B` panel lives in the team's per-domain storage
    /// and the worker buffers in its per-member storage: the lease's panel
    /// stays unused, and `req.b_bytes` is not consulted. (A planner grid
    /// spanning several domains takes a grid-shaped lease through
    /// [`WorkspaceProvider::take_team`] instead, and uses its panel.) `places`
    /// and `domains` are the region's map ([`threadteam::Exec::places`],
    /// [`threadteam::Exec::domains`]).
    fn take_team_domains(
        &self,
        req: &WorkspaceReq,
        places: &[threadteam::ParticipantPlace],
        domains: &[threadteam::DomainKey],
    ) -> TeamLease<'_>;

    /// Release idle storage. Live leases and checked-out worker slots are kept.
    fn trim(&self);
}

/// The shared team-set free list and its accounting.
#[derive(Debug, Default)]
struct TeamPool {
    teams: Vec<TeamSet>,
    /// Capacity of the shared sets, idle or leased.
    owned: usize,
    /// The part of `owned` lent to a call right now.
    leased: usize,
    /// Capacity of the shared team panels alone, idle or leased.
    panel: usize,
}

/// One thread's slot. Its lock covers only this slot; a checked-out part is
/// removed from the slot (`None`) so the lock is never held across a callback.
#[derive(Debug)]
struct SlotCell {
    state: Mutex<SlotState>,
    /// Registry this cell belongs to; empty for a call-local fallback slot
    /// created after the thread-local cache has already been destroyed.
    registry: Weak<Mutex<Vec<Arc<SlotCell>>>>,
}

/// What one thread's slot holds: its worker buffers and the one-participant
/// team set (packed B panel and block scatter). Retained capacity is derived
/// from the stored parts, or from the billed capacity while a part is checked
/// out, so a checked-out part is counted at its checkout capacity until it
/// returns (the documented estimate).
#[derive(Debug)]
struct SlotState {
    worker: Option<WorkerSlot>,
    /// Capacity of the checked-out worker buffers, zero while idle.
    worker_billed: usize,
    single: Option<TeamSet>,
    /// Capacity of the checked-out one-participant set, zero while idle.
    single_billed: usize,
    /// Panel capacity of the checked-out one-participant set, zero while idle.
    single_panel_billed: usize,
    /// The owning thread exited while a part was checked out; remove the slot
    /// from the registry as soon as both parts are back.
    orphaned: bool,
}

impl SlotState {
    fn new(owner: u64) -> Self {
        Self {
            worker: Some(WorkerSlot::new(owner)),
            worker_billed: 0,
            single: Some(TeamSet::default()),
            single_billed: 0,
            single_panel_billed: 0,
            orphaned: false,
        }
    }

    fn retained(&self) -> usize {
        self.worker
            .as_ref()
            .map_or(self.worker_billed, WorkerSlot::bytes)
            + self
                .single
                .as_ref()
                .map_or(self.single_billed, TeamSet::bytes)
    }

    fn panel(&self) -> usize {
        self.single
            .as_ref()
            .map_or(self.single_panel_billed, |set| set.b.cap_bytes())
    }
}

impl SlotCell {
    fn new(owner: u64, registry: Weak<Mutex<Vec<Arc<SlotCell>>>>) -> Self {
        Self {
            state: Mutex::new(SlotState::new(owner)),
            registry,
        }
    }

    /// Drop an orphaned slot from the registry once both its parts are idle.
    /// The state lock is released before the registry lock: `totals` and
    /// `trim` take the registry lock, then each slot lock, never both at once.
    fn reclaim_if_orphaned(&self) {
        let reclaim = {
            let mut st = lock(&self.state);
            if st.orphaned && st.worker.is_some() && st.single.is_some() {
                st.orphaned = false;
                true
            } else {
                false
            }
        };
        if reclaim {
            if let Some(registry) = self.registry.upgrade() {
                let mut slots = lock(&registry);
                slots.retain(|c| !std::ptr::eq(Arc::as_ptr(c), self as *const SlotCell));
            }
        }
    }
}

/// A workspace owner: per-thread worker slots plus a free list of shared team
/// sets.
///
/// One per owner — never process-global — so a lease always returns to the
/// provider that issued it and no second owner can borrow it.
#[derive(Debug)]
pub struct ArenaProvider {
    /// Process-unique and never recycled, so a trace or a diagnostic can never
    /// be confused with another provider that happens to share an address.
    key: u64,
    /// Every live thread's slot, for `stats` and `trim` to visit. Warm calls
    /// find their own slot through the thread-local `Weak` cache below and do
    /// not touch this lock. The registry is shared with the cache entries only
    /// so a thread exit can remove its own slot; the provider still owns the
    /// slots and drops them when it drops.
    slots: Arc<Mutex<Vec<Arc<SlotCell>>>>,
    teams: Mutex<TeamPool>,
    traced: u64,
    #[cfg(test)]
    shared_acquisitions: AtomicU64,
    /// Counts shared-registry `Weak` creations (`Arc::downgrade`), so a test
    /// can prove the warm slot lookup does not touch the shared `Arc` refcount.
    #[cfg(test)]
    shared_ref_touches: AtomicU64,
}

impl Default for ArenaProvider {
    fn default() -> Self {
        Self::new()
    }
}

static NEXT_PROVIDER: AtomicU64 = AtomicU64::new(1);
static TRACE: Mutex<Vec<(u64, std::thread::ThreadId, usize)>> = Mutex::new(Vec::new());

/// One cached lookup of a provider's slot for this thread.
#[derive(Debug)]
struct SlotCacheEntry {
    key: u64,
    registry: Weak<Mutex<Vec<Arc<SlotCell>>>>,
    cell: Weak<SlotCell>,
}

impl SlotCacheEntry {
    /// Release this thread's slot when the thread exits. An idle slot is
    /// removed from the registry at once; a slot with a checked-out part is
    /// marked orphaned so the part's return removes it.
    fn release(&self) {
        let Some(cell) = self.cell.upgrade() else {
            return;
        };
        let idle = {
            let mut st = lock(&cell.state);
            if st.worker.is_some() && st.single.is_some() {
                true
            } else {
                st.orphaned = true;
                false
            }
        };
        if idle {
            if let Some(registry) = self.registry.upgrade() {
                let mut slots = lock(&registry);
                slots.retain(|c| !Arc::ptr_eq(c, &cell));
            }
        }
    }
}

/// The non-owning per-thread lookup cache: each entry holds only `Weak`
/// handles to a provider-owned slot and its registry, keyed by the provider's
/// never-reused key. It stores no storage and keeps no provider alive; expired
/// entries are pruned on every lookup, provider drop clears the last strong
/// handles, and a thread exit removes its slot from the registry. This is the
/// lookup index described by the old thread-to-slot map, without a lock on the
/// warm path. Its size is bounded by the live providers this thread has used.
struct SlotCache {
    entries: Vec<SlotCacheEntry>,
}

impl Drop for SlotCache {
    fn drop(&mut self) {
        for entry in self.entries.drain(..) {
            entry.release();
        }
    }
}

thread_local! {
    static SLOT_CACHE: RefCell<SlotCache> = const {
        RefCell::new(SlotCache { entries: Vec::new() })
    };
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// `value + delta`, rejecting a decrement below zero. Every caller establishes
/// the bound; this turns a mistake into a loud failure instead of a wrap.
fn add_signed(value: usize, delta: isize, what: &str) -> usize {
    value
        .checked_add_signed(delta)
        .unwrap_or_else(|| panic!("workspace {what} went out of range"))
}

/// `value - amount`, rejecting an underflow for the same reason.
fn sub(value: usize, amount: usize, what: &str) -> usize {
    value
        .checked_sub(amount)
        .unwrap_or_else(|| panic!("workspace {what} went out of range"))
}

fn record(owner: u64, bytes: usize) {
    lock(&TRACE).push((owner, std::thread::current().id(), bytes));
}

impl ArenaProvider {
    /// A fresh owner with no storage.
    pub fn new() -> Self {
        Self {
            key: NEXT_PROVIDER.fetch_add(1, Ordering::Relaxed),
            slots: Arc::new(Mutex::new(Vec::new())),
            teams: Mutex::new(TeamPool::default()),
            traced: 0,
            #[cfg(test)]
            shared_acquisitions: AtomicU64::new(0),
            #[cfg(test)]
            shared_ref_touches: AtomicU64::new(0),
        }
    }

    /// Lock the provider-wide slot registry, counting the acquisition in unit
    /// tests so a test can prove a warm one-participant call takes none.
    fn slots_lock(&self) -> std::sync::MutexGuard<'_, Vec<Arc<SlotCell>>> {
        #[cfg(test)]
        self.shared_acquisitions.fetch_add(1, Ordering::Relaxed);
        lock(&self.slots)
    }

    /// A `Weak` handle to the provider-wide slot registry. Only slot creation
    /// needs one: the cache entry stores it for its eventual release, so a
    /// warm lookup never touches the shared registry's `Arc` refcount.
    fn registry_weak(&self) -> Weak<Mutex<Vec<Arc<SlotCell>>>> {
        #[cfg(test)]
        self.shared_ref_touches.fetch_add(1, Ordering::Relaxed);
        Arc::downgrade(&self.slots)
    }

    /// Lock the provider-wide shared team pool (counted like `slots_lock`).
    fn teams_lock(&self) -> std::sync::MutexGuard<'_, TeamPool> {
        #[cfg(test)]
        self.shared_acquisitions.fetch_add(1, Ordering::Relaxed);
        lock(&self.teams)
    }

    /// A fresh owner that records where its storage is first touched, readable
    /// through [`ArenaProvider::trace_take`].
    pub fn traced() -> Self {
        let mut arena = Self::new();
        arena.traced = arena.key;
        arena
    }

    /// Take this owner's recorded buffer growths, leaving its log empty.
    ///
    /// Empty unless the owner was built with [`ArenaProvider::traced`].
    pub fn trace_take(&self) -> Vec<(std::thread::ThreadId, usize)> {
        let mut mine = Vec::new();
        lock(&TRACE).retain(|(owner, thread, bytes)| {
            if *owner == self.key {
                mine.push((*thread, *bytes));
                false
            } else {
                true
            }
        });
        mine
    }

    /// This thread's slot, created on its first call with this owner. The
    /// warm path upgrades a `Weak` to its own slot from the thread-local cache,
    /// creates no handle to the shared registry and takes no provider-wide
    /// lock. If the cache has already been destroyed (a TLS destructor running
    /// during thread exit), an unregistered call-local slot serves the call and
    /// is freed when it returns.
    fn slot_cell(&self) -> Arc<SlotCell> {
        let cached = SLOT_CACHE.try_with(|cache| {
            let mut cache = cache.borrow_mut();
            let mut found = None;
            cache.entries.retain(|entry| match entry.cell.upgrade() {
                Some(cell) => {
                    if entry.key == self.key && found.is_none() {
                        found = Some(cell);
                    }
                    true
                }
                None => false,
            });
            if let Some(cell) = found {
                return cell;
            }
            let registry = self.registry_weak();
            let cell = Arc::new(SlotCell::new(self.traced, registry.clone()));
            self.slots_lock().push(Arc::clone(&cell));
            cache.entries.push(SlotCacheEntry {
                key: self.key,
                registry,
                cell: Arc::downgrade(&cell),
            });
            cell
        });
        match cached {
            Ok(cell) => cell,
            Err(_) => Arc::new(SlotCell::new(self.traced, Weak::new())),
        }
    }

    fn totals(&self) -> (usize, usize, usize) {
        let cells = self.slots_lock().clone();
        let (mut retained, mut leased, mut panel) = (0usize, 0usize, 0usize);
        for cell in cells {
            let st = lock(&cell.state);
            retained += st.retained();
            leased += st.worker_billed + st.single_billed;
            panel += st.panel();
        }
        let pool = self.teams_lock();
        retained += pool.owned;
        leased += pool.leased;
        panel += pool.panel;
        (retained, leased, panel)
    }

    /// Bytes currently retained and leased, for accounting by the host.
    pub fn stats(&self) -> WorkspaceStats {
        let (retained_bytes, leased_bytes, _) = self.totals();
        WorkspaceStats {
            retained_bytes,
            leased_bytes,
        }
    }

    /// Bytes currently retained, for accounting in tests and diagnostics.
    pub fn retained_bytes(&self) -> usize {
        self.stats().retained_bytes
    }

    /// How many live threads currently have a worker slot with this owner, one
    /// per thread that has used it through `with_worker` or a one-participant
    /// team lease and has not exited yet. A departed thread's slot is released
    /// at thread exit. The persistent-[`threadteam::Team`] path keeps its
    /// worker buffers in the team's workspace, so it creates none
    /// (tcontract-rs#239).
    pub fn worker_slots(&self) -> usize {
        self.slots_lock().len()
    }

    /// Panel bytes retained, idle or leased, summed over the shared team sets
    /// and every worker slot's one-participant set. A one-participant call
    /// keeps its panel in the calling thread's slot, so the total follows the
    /// workers that have taken part; two runs with the same participating
    /// workers and shape reuse the same capacity.
    pub fn retained_panel_bytes(&self) -> usize {
        self.totals().2
    }
}

impl Drop for ArenaProvider {
    fn drop(&mut self) {
        // Trace records outlive the provider otherwise: `traced()` appends to a
        // process-global log that only `trace_take()` prunes, so a provider
        // that is dropped without a `trace_take()` would keep its records for
        // the life of the process.
        if self.traced != 0 {
            lock(&TRACE).retain(|(owner, _, _)| *owner != self.key);
        }
    }
}

/// Returns a checked-out worker slot even when the callback unwinds.
struct SlotGuard<'a> {
    cell: &'a SlotCell,
    slot: Option<WorkerSlot>,
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            {
                let mut st = lock(&self.cell.state);
                st.worker_billed = 0;
                st.worker = Some(slot);
            }
            self.cell.reclaim_if_orphaned();
        }
    }
}

impl ArenaProvider {
    /// Pop (or create) a shared team set, prepare it with `prepare`, and lend
    /// it, settling the accounting in both directions.
    fn lease_shared_with(&self, prepare: impl FnOnce(&mut TeamSet)) -> TeamLease<'_> {
        let (mut set, before, before_panel) = {
            let mut pool = self.teams_lock();
            let set = pool.teams.pop().unwrap_or_default();
            let (bytes, panel) = (set.bytes(), set.b.cap_bytes());
            (set, bytes, panel)
        };
        // `prepare` allocates, so it can panic. A panic drops `set` and its
        // pages, and the owner has to stop counting the capacity it had when it
        // was popped; the guard arms before `prepare` for that reason.
        let mut teardown = Teardown {
            owner: self,
            before,
            before_panel,
            armed: true,
        };
        prepare(&mut set);
        let after = set.bytes();
        teardown.armed = false;
        let mut pool = self.teams_lock();
        pool.owned = add_signed(
            pool.owned,
            after as isize - before as isize,
            "retained bytes",
        );
        // `prepare` touches the scatter vector and the barriers, never the panel.
        pool.leased += after;
        drop(pool);
        TeamLease {
            owner: self,
            set: Some(set),
            dest: LeaseDest::Shared,
            billed: after,
        }
    }

    /// Take the calling thread's one-participant set out of its slot. A
    /// re-entrant call on the same thread finds it absent and falls back to the
    /// shared free list, exactly as a nested team lease always did.
    fn lease_single(&self, req: &WorkspaceReq) -> TeamLease<'_> {
        let cell = self.slot_cell();
        let mut set = {
            let mut st = lock(&cell.state);
            match st.single.take() {
                Some(set) => {
                    st.single_billed = set.bytes();
                    st.single_panel_billed = set.b.cap_bytes();
                    set
                }
                None => {
                    drop(st);
                    return self.lease_shared_with(|set| set.prepare(req, 1, 1));
                }
            }
        };
        // `prepare_single` can panic; a dropped set must not leave the slot
        // with `single = None`, or the thread would lose its reusable set.
        struct SingleTeardown<'a> {
            cell: &'a SlotCell,
            armed: bool,
        }
        impl Drop for SingleTeardown<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let mut st = lock(&self.cell.state);
                    st.single = Some(TeamSet::default());
                    st.single_billed = 0;
                    st.single_panel_billed = 0;
                }
            }
        }
        let mut teardown = SingleTeardown {
            cell: &cell,
            armed: true,
        };
        set.prepare_single(req);
        let after = set.bytes();
        let panel = set.b.cap_bytes();
        {
            let mut st = lock(&cell.state);
            st.single_billed = after;
            st.single_panel_billed = panel;
        }
        teardown.armed = false;
        drop(teardown);
        TeamLease {
            owner: self,
            set: Some(set),
            dest: LeaseDest::Worker(cell),
            billed: after,
        }
    }
}

impl WorkspaceProvider for ArenaProvider {
    fn with_worker(&self, req: &WorkspaceReq, f: &mut dyn FnMut(*mut u8, *mut u8, &mut Vec<i64>)) {
        let cell = self.slot_cell();
        let slot = {
            let mut st = lock(&cell.state);
            match st.worker.take() {
                Some(worker) => {
                    st.worker_billed = worker.bytes();
                    worker
                }
                None => {
                    drop(st);
                    return fresh_worker(req, f);
                }
            }
        };
        // Armed before any growth, so a preparation unwind returns the slot too.
        let mut guard = SlotGuard {
            cell: &cell,
            slot: Some(slot),
        };
        let slot = guard.slot.as_mut().expect("guard holds its slot");
        slot.a.ensure(req.a_bytes);
        slot.tile.ensure(req.tile_bytes);
        slot.scratch.clear();
        slot.scratch.reserve(req.worker_scatter);
        let (a, tile) = (slot.a.as_ptr(), slot.tile.as_ptr());
        f(a, tile, &mut slot.scratch);
    }

    fn take_team(&self, req: &WorkspaceReq, pm: usize, pn: usize) -> TeamLease<'_> {
        if pm == 1 && pn == 1 {
            self.lease_single(req)
        } else {
            self.lease_shared_with(|set| set.prepare(req, pm, pn))
        }
    }

    fn take_team_domains(
        &self,
        req: &WorkspaceReq,
        places: &[threadteam::ParticipantPlace],
        domains: &[threadteam::DomainKey],
    ) -> TeamLease<'_> {
        self.lease_shared_with(|set| set.prepare_domains(req, places, domains))
    }

    fn trim(&self) {
        let cells = self.slots_lock().clone();
        for cell in cells {
            let mut st = lock(&cell.state);
            if let Some(slot) = st.worker.as_mut() {
                slot.trim();
            }
            if st.single.is_some() {
                st.single = Some(TeamSet::default());
            }
        }
        let mut pool = self.teams_lock();
        let idle_teams: usize = pool.teams.iter().map(TeamSet::bytes).sum();
        let idle_panels: usize = pool.teams.iter().map(|t| t.b.cap_bytes()).sum();
        pool.teams.clear();
        pool.owned = sub(pool.owned, idle_teams, "retained bytes");
        pool.panel = sub(pool.panel, idle_panels, "panel bytes");
    }
}

/// Returns a popped team set's accounting when `prepare` unwinds.
struct Teardown<'a> {
    owner: &'a ArenaProvider,
    before: usize,
    before_panel: usize,
    armed: bool,
}

impl Drop for Teardown<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut pool = self.owner.teams_lock();
        pool.owned = sub(pool.owned, self.before, "retained bytes");
        pool.panel = sub(pool.panel, self.before_panel, "panel bytes");
    }
}

/// Buffers for one call that either re-entered its owner or has none. They are
/// freed when the call returns, which is the price of re-entrancy, and they are
/// not traced or accounted: the owner never holds them.
fn fresh_worker(req: &WorkspaceReq, f: &mut dyn FnMut(*mut u8, *mut u8, &mut Vec<i64>)) {
    let mut a = PageBuf::default();
    let mut tile = PageBuf::default();
    let mut scratch = Vec::new();
    a.ensure(req.a_bytes);
    tile.ensure(req.tile_bytes);
    scratch.reserve(req.worker_scatter);
    f(a.as_ptr(), tile.as_ptr(), &mut scratch);
}

/// A caller-owned, bounded workspace: an [`ArenaProvider`] pre-sized to one
/// [`WorkspaceReq`], so a steady-state execute whose requirement is within the
/// bound allocates nothing.
///
/// A plan computes a conservative requirement (`Plan::workspace_req` in the
/// owning crate) and `execute_raw_in` checks it component-wise against
/// [`Workspace::req`] before any write. The bound is grow-only and component-wise:
/// [`Workspace::reserve`] keeps the maximum of each field, so a large A block
/// does not stand in for a missing B panel. A parallel executor must call
/// [`Workspace::prepare_for`] so every worker slot and one shared team set's
/// panel/scatter are warmed before the execute. A one-participant call keeps its packed B panel
/// and block scatter in the calling thread's slot, so a workspace executed on
/// a thread other than the one that created it warms that thread's slot on its
/// first call.
///
/// # Examples
///
/// ```
/// use tcontract_exec::{Workspace, WorkspaceReq};
/// let mut ws = Workspace::with_req(&WorkspaceReq { a_bytes: 64, ..Default::default() });
/// assert!(ws.req().a_bytes >= 64);
/// ws.reserve(&WorkspaceReq { b_bytes: 128, ..Default::default() });
/// // Component-wise: the A block is kept and the B panel is added.
/// assert!(ws.req().a_bytes >= 64 && ws.req().b_bytes >= 128);
/// let _provider = ws.as_provider();
/// ```
#[derive(Debug, Default)]
pub struct Workspace {
    arena: ArenaProvider,
    req: WorkspaceReq,
    /// Worker slots warmed for an executor; see [`Workspace::prepare_for`].
    slots: usize,
}

impl Workspace {
    /// A workspace sized and warmed for `req`: the worker slot of the calling
    /// thread (including its one-participant B panel and block scatter) is
    /// grown to hold it, so a later one-participant execute within the bound
    /// does not grow the arena.
    pub fn with_req(req: &WorkspaceReq) -> Self {
        let mut ws = Self {
            arena: ArenaProvider::new(),
            req: *req,
            slots: 0,
        };
        ws.warm();
        ws.slots = 1;
        ws
    }

    /// Grow the bound to cover `req` as well, component-wise. The bound never
    /// shrinks, and every field keeps its own maximum.
    pub fn reserve(&mut self, req: &WorkspaceReq) {
        let before = self.req;
        self.req.a_bytes = self.req.a_bytes.max(req.a_bytes);
        self.req.tile_bytes = self.req.tile_bytes.max(req.tile_bytes);
        self.req.worker_scatter = self.req.worker_scatter.max(req.worker_scatter);
        self.req.b_bytes = self.req.b_bytes.max(req.b_bytes);
        self.req.team_scatter = self.req.team_scatter.max(req.team_scatter);
        self.req.barriers = self.req.barriers.max(req.barriers);
        if self.req != before {
            self.warm();
            if self.slots > 1 {
                self.warm_shared_team();
            }
        }
    }

    /// The bound this workspace was sized to, in bytes.
    pub fn have(&self) -> usize {
        self.req.bytes()
    }

    /// The per-component bound this workspace was sized to.
    pub fn req(&self) -> &WorkspaceReq {
        &self.req
    }

    /// How many worker slots have been warmed. [`Workspace::prepare_for`] raises
    /// it to the executor's budget.
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Warm one worker slot per worker the executor may run on, so a parallel
    /// execute within the bound does not allocate a slot per lane. The token's
    /// `broadcast` runs the closure on `budget` distinct workers, one call to
    /// `with_worker` each; a context that cannot co-schedule (a token produced
    /// by `fork`, or a caller that is a worker of the pool) keeps the calling
    /// thread's slot only. For a parallel budget it also warms one shared team
    /// set's panel and scatter capacity (a batch lane call leases one set per
    /// lane, so lanes after the first still allocate their own on first use;
    /// barriers are built by the first real team geometry).
    ///
    /// A one-participant call keeps its panel and block scatter in the calling
    /// thread's slot; `prepare_for` warms the executor's worker slots, not a
    /// different calling thread's slot.
    ///
    /// A token minted by a persistent [`threadteam::Team`]
    /// ([`threadteam::Exec::carries_team`]) warms no provider worker slot: the
    /// drivers keep that route's worker buffers in the team's own workspace
    /// (tcontract-rs#239). A team token spanning more than one L3 domain warms
    /// one shared team set's panel and scatter capacity, because a planner grid
    /// spanning domains packs its column-group slices in that set's panel; a
    /// one-domain team token warms nothing.
    pub fn prepare_for(&mut self, exec: &mut crate::Exec<'_>) {
        if exec.token_ref().carries_team() {
            if exec.token_ref().domains().len() > 1 {
                self.warm_shared_team();
            }
            return;
        }
        let slots = exec.budget();
        if slots <= self.slots {
            return;
        }
        let (arena, req) = (&self.arena, &self.req);
        let warmed = exec
            .token()
            .broadcast(|_| arena.with_worker(req, &mut |_, _, _| {}));
        if warmed.is_ok() {
            self.slots = slots;
            if slots > 1 {
                self.warm_shared_team();
            }
        }
    }

    /// The provider a plan lends to the driver for one call.
    pub fn as_provider(&self) -> &dyn WorkspaceProvider {
        &self.arena
    }

    /// Bytes the owner currently retains, idle or in use. A test observes it to
    /// prove an execute did not grow the arena.
    pub fn retained_bytes(&self) -> usize {
        self.arena.retained_bytes()
    }

    /// First-touch this thread's worker buffers and one-participant team set
    /// so the first execute within the bound allocates only the arena's
    /// bookkeeping.
    fn warm(&self) {
        self.arena.with_worker(&self.req, &mut |_, _, _| {});
        let mut lease = self.arena.take_team(&self.req, 1, 1);
        if self.req.b_bytes > 0 {
            lease.panel(self.req.b_bytes);
        }
        drop(lease);
    }

    /// Warm one shared team set's panel and scatter capacity so a
    /// multi-participant execute within the bound does not grow the pool on
    /// its hot path.
    fn warm_shared_team(&self) {
        let req = &self.req;
        let mut lease = self.arena.lease_shared_with(|set| set.prepare_scatter(req));
        if req.b_bytes > 0 {
            lease.panel(req.b_bytes);
        }
        drop(lease);
    }
}

#[cfg(test)]
mod thread_entries;
