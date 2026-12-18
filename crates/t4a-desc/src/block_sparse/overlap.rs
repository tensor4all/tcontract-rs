//! Exact touched-element injectivity and pairwise disjointness checks for
//! non-empty strided and contiguous blocks.

use super::BlockSparseError;

/// Representation of a non-empty block's touched-element set for exact
/// disjointness checking.
pub(super) struct BlockGeom {
    id: usize,
    start: usize,
    end: usize,
    kind: GeomKind,
}

enum GeomKind {
    /// Touches every element of `[start, end)`.
    Contiguous,
    /// Hierarchical strided layout after sorting and coalescing active modes:
    /// every outer mode satisfies `s_k > seg_len - 1 + Σ_{j < k} (e_j - 1) · s_j`.
    /// Touches the disjoint union of contiguous segments `[base, base + seg_len)`
    /// as `base` ranges over `start + Σ i_j · s_j`.
    Hierarchical {
        seg_len: usize,
        /// `(extent, stride, outer_max_tail)` for outer modes, sorted by
        /// ascending stride (`extent >= 2`, `outer_max_tail = Σ_{j < k} (e_j - 1) · s_j`).
        outer: Vec<(usize, usize, usize)>,
    },
    /// Non-hierarchical (still proven injective) strided layout: coalesced
    /// active `(extent, stride)` pairs sorted by ascending stride.
    General { modes: Vec<(usize, usize)> },
}

impl BlockGeom {
    pub(super) fn contiguous(id: usize, start: usize, end: usize) -> Self {
        Self {
            id,
            start,
            end,
            kind: GeomKind::Contiguous,
        }
    }

    pub(super) fn from_strided(
        id: usize,
        start: usize,
        end: usize,
        extents: &[usize],
        strides: &[usize],
    ) -> Result<Self, BlockSparseError> {
        // Drop trivial unit-extent modes (they only take index 0).
        let mut active: Vec<(usize, usize)> = Vec::new();
        for (&e, &s) in extents.iter().zip(strides.iter()) {
            if e >= 2 {
                if s == 0 {
                    return Err(BlockSparseError::SelfOverlap { block: id });
                }
                active.push((e, s));
            }
        }

        if active.is_empty() {
            // Single element at `start`.
            return Ok(Self::contiguous(id, start, end));
        }

        // Sort by ascending stride, then ascending extent.
        active.sort_unstable_by_key(|&(e, s)| (s, e));

        // Coalesce contiguous adjacent modes where `s_next == e_prev * s_prev`.
        let mut coalesced: Vec<(usize, usize)> = Vec::with_capacity(active.len());
        for (e, s) in active {
            if let Some(last) = coalesced.last_mut() {
                if last.0.checked_mul(last.1) == Some(s) {
                    if let Some(merged) = last.0.checked_mul(e) {
                        last.0 = merged;
                        continue;
                    }
                }
            }
            coalesced.push((e, s));
        }

        if coalesced.len() == 1 && coalesced[0].1 == 1 {
            return Ok(Self::contiguous(id, start, end));
        }

        // Check whether the coalesced modes are strictly hierarchical:
        // for every k >= 1, s_k > Σ_{j < k} (e_j - 1) · s_j.
        let mut is_hierarchical = true;
        // INVARIANT: `strided_span` already checked `1 + Σ (e - 1) · s` fits `isize`.
        let mut running_max = (coalesced[0].0 - 1) * coalesced[0].1;
        for &(e, s) in &coalesced[1..] {
            if s <= running_max {
                is_hierarchical = false;
                break;
            }
            running_max += (e - 1) * s;
        }

        if is_hierarchical {
            let (seg_len, start_idx) = if coalesced[0].1 == 1 {
                (coalesced[0].0, 1)
            } else {
                (1, 0)
            };
            let mut outer = Vec::with_capacity(coalesced.len() - start_idx);
            let mut outer_max_tail = 0usize;
            for &(e, s) in &coalesced[start_idx..] {
                outer.push((e, s, outer_max_tail));
                outer_max_tail += (e - 1) * s;
            }
            return Ok(Self {
                id,
                start,
                end,
                kind: GeomKind::Hierarchical { seg_len, outer },
            });
        }

        // Non-hierarchical strided block: verify intra-block injectivity.
        check_general_injective(id, end - start, &coalesced)?;
        Ok(Self {
            id,
            start,
            end,
            kind: GeomKind::General { modes: coalesced },
        })
    }

    /// For a hierarchical or contiguous block, return the first touched segment
    /// `[s0, s1)` with `s1 > target` (overlapping or past `target`), in O(rank).
    fn next_segment_ge(&self, target: usize) -> Option<(usize, usize)> {
        if target >= self.end {
            return None;
        }
        match &self.kind {
            GeomKind::Contiguous => Some((self.start, self.end)),
            GeomKind::Hierarchical { seg_len, outer } => {
                // We need the smallest outer base `b >= target.saturating_sub(seg_len - 1)`.
                let base_target = target.saturating_sub(*seg_len - 1);
                let base = if base_target <= self.start {
                    self.start
                } else {
                    let rel = hierarchical_next_ge(outer, base_target - self.start)?;
                    self.start + rel
                };
                Some((base, base + *seg_len))
            }
            GeomKind::General { .. } => None,
        }
    }

    /// Materialize the sorted touched elements of a general (non-hierarchical)
    /// block from its coalesced active modes.
    fn materialize_general(&self, modes: &[(usize, usize)]) -> Vec<usize> {
        let mut out = vec![self.start];
        for &(e, s) in modes {
            let prev_len = out.len();
            out.reserve(prev_len * (e - 1));
            for i in 1..e {
                // INVARIANT: `strided_span` verified `start + Σ (e - 1) · s` fits `isize`.
                let step = i * s;
                for j in 0..prev_len {
                    out.push(out[j] + step);
                }
            }
        }
        out.sort_unstable();
        out
    }

    /// Collect all non-unit strides (`>= 2`) of this block for modular testing.
    fn push_non_unit_strides(&self, out: &mut Vec<usize>) {
        match &self.kind {
            GeomKind::Contiguous => {}
            GeomKind::Hierarchical { outer, .. } => {
                for &(_, s, _) in outer {
                    if s >= 2 {
                        out.push(s);
                    }
                }
            }
            GeomKind::General { modes } => {
                for &(_, s) in modes {
                    if s >= 2 {
                        out.push(s);
                    }
                }
            }
        }
    }

    /// Span of all modes whose stride is NOT divisible by `modulus`.
    /// Every element of this block lies in `[start % modulus, (start + span) % modulus)`
    /// modulo `modulus`.
    fn inner_span_mod(&self, modulus: usize) -> usize {
        match &self.kind {
            GeomKind::Contiguous => self.end - self.start,
            GeomKind::Hierarchical { seg_len, outer } => {
                let mut max_rel = *seg_len - 1;
                for &(e, s, _) in outer {
                    if s % modulus != 0 {
                        max_rel += (e - 1) * s;
                    }
                }
                max_rel + 1
            }
            GeomKind::General { modes } => {
                let mut max_rel = 0usize;
                for &(e, s) in modes {
                    if s % modulus != 0 {
                        max_rel += (e - 1) * s;
                    }
                }
                max_rel + 1
            }
        }
    }
}

/// Find the lexicographically smallest overlapping pair `(block, other)` with
/// `block < other` over all non-empty blocks.
pub(super) fn lowest_overlap(blocks: &mut [BlockGeom]) -> Option<(usize, usize)> {
    if blocks.len() < 2 {
        return None;
    }
    blocks.sort_unstable_by_key(|b| (b.start, b.id));

    let mut active: Vec<usize> = Vec::new();
    let mut best: Option<(usize, usize)> = None;

    for cur_idx in 0..blocks.len() {
        let cur_start = blocks[cur_idx].start;
        let cur_id = blocks[cur_idx].id;

        active.retain(|&idx| blocks[idx].end > cur_start);

        for &prev_idx in &active {
            let prev_id = blocks[prev_idx].id;
            let pair = if prev_id < cur_id {
                (prev_id, cur_id)
            } else {
                (cur_id, prev_id)
            };
            if best.is_some_and(|b| pair >= b) {
                continue;
            }
            if blocks_overlap(&blocks[prev_idx], &blocks[cur_idx]) {
                best = Some(pair);
            }
        }

        active.push(cur_idx);
    }

    best
}

/// Smallest `Σ i_k · s_k >= rem` over hierarchical outer modes
/// `(extent, stride, outer_max_tail)` sorted by ascending stride, in O(rank).
fn hierarchical_next_ge(outer: &[(usize, usize, usize)], rem: usize) -> Option<usize> {
    if rem == 0 {
        return Some(0);
    }
    if outer.is_empty() {
        return None;
    }
    let last = outer.len() - 1;
    let (e, s, outer_max_tail) = outer[last];
    let q = rem / s;
    if q >= e {
        return None;
    }
    let base = q * s;
    let sub_rem = rem - base;
    if sub_rem == 0 {
        return Some(base);
    }
    if sub_rem <= outer_max_tail {
        if let Some(sub) = hierarchical_next_ge(&outer[..last], sub_rem) {
            return Some(base + sub);
        }
    }
    // No completion with `i_last = q` reaches `rem`; take `i_last = q + 1` with
    // all lower coordinates 0.
    if q + 1 < e {
        Some((q + 1) * s)
    } else {
        None
    }
}

/// Exact intra-block injectivity check for a non-hierarchical block with
/// coalesced active modes (`e >= 2, s >= 1`).
fn check_general_injective(
    block: usize,
    span: usize,
    modes: &[(usize, usize)],
) -> Result<(), BlockSparseError> {
    // Pigeonhole principle: if logical element count exceeds the bounding span,
    // two distinct elements must collide.
    let mut num_elems = 1usize;
    for &(e, _) in modes {
        match num_elems.checked_mul(e) {
            Some(p) if p <= span => num_elems = p,
            _ => return Err(BlockSparseError::SelfOverlap { block }),
        }
    }

    // Exact O(log s) check for 2 active modes:
    // collision iff ∃ 0 < dx < e0, 0 < dy < e1 with dx * s0 == dy * s1,
    // i.e. s1 / gcd(s0, s1) < e0 and s0 / gcd(s0, s1) < e1.
    if modes.len() == 2 {
        let ((e0, s0), (e1, s1)) = (modes[0], modes[1]);
        let g = gcd(s0, s1);
        if s1 / g < e0 && s0 / g < e1 {
            return Err(BlockSparseError::SelfOverlap { block });
        }
        return Ok(());
    }

    // Fast pairwise check before full enumeration.
    for i in 0..modes.len() {
        for j in (i + 1)..modes.len() {
            let ((e0, s0), (e1, s1)) = (modes[i], modes[j]);
            let g = gcd(s0, s1);
            if s1 / g < e0 && s0 / g < e1 {
                return Err(BlockSparseError::SelfOverlap { block });
            }
        }
    }

    // Exact check for >= 3 non-hierarchical modes: materialize relative offsets.
    let mut offsets = Vec::with_capacity(num_elems);
    offsets.push(0usize);
    for &(e, s) in modes {
        let prev_len = offsets.len();
        for i in 1..e {
            let step = i * s;
            for j in 0..prev_len {
                offsets.push(offsets[j] + step);
            }
        }
    }
    offsets.sort_unstable();
    if offsets.windows(2).any(|w| w[0] == w[1]) {
        return Err(BlockSparseError::SelfOverlap { block });
    }
    Ok(())
}

/// Exact test for whether two blocks whose bounding intervals intersect share
/// any touched buffer element.
fn blocks_overlap(a: &BlockGeom, b: &BlockGeom) -> bool {
    if a.end <= b.start || b.end <= a.start {
        return false;
    }

    // Both contiguous: intersecting bounding intervals guarantees overlap.
    if matches!(a.kind, GeomKind::Contiguous) && matches!(b.kind, GeomKind::Contiguous) {
        return true;
    }

    // Fast O(rank) modular certificate: proves interleaved sector windows
    // disjoint in constant time regardless of outer extents.
    if modular_disjoint(a, b) {
        return false;
    }

    // Exact segment leapfrog when both blocks are Contiguous or Hierarchical.
    if !matches!(a.kind, GeomKind::General { .. }) && !matches!(b.kind, GeomKind::General { .. }) {
        return hierarchical_overlap(a, b);
    }

    // Fallback when at least one block is non-hierarchical: materialize its
    // sorted elements and test against the other block.
    match (&a.kind, &b.kind) {
        (GeomKind::General { modes: ma }, GeomKind::General { modes: mb }) => {
            let ea = a.materialize_general(ma);
            let eb = b.materialize_general(mb);
            sorted_slices_intersect(&ea, &eb)
        }
        (GeomKind::General { modes }, _) => {
            let ea = a.materialize_general(modes);
            sorted_elements_overlap_hierarchical(&ea, b)
        }
        (_, GeomKind::General { modes }) => {
            let eb = b.materialize_general(modes);
            sorted_elements_overlap_hierarchical(&eb, a)
        }
        _ => unreachable!(),
    }
}

/// Sound O(rank) modular disjointness certificate.
///
/// If there exists a modulus `M >= 2` such that the circular intervals
/// `[a.start % M, (a.start + inner_span_a) % M)` and
/// `[b.start % M, (b.start + inner_span_b) % M)` are disjoint modulo `M`,
/// then `a` and `b` share no touched element.
fn modular_disjoint(a: &BlockGeom, b: &BlockGeom) -> bool {
    let mut strides = Vec::new();
    a.push_non_unit_strides(&mut strides);
    b.push_non_unit_strides(&mut strides);
    if strides.is_empty() {
        return false;
    }
    strides.sort_unstable();
    strides.dedup();

    let test_modulus = |m: usize| -> bool {
        if m < 2 {
            return false;
        }
        let len_a = a.inner_span_mod(m);
        if len_a >= m {
            return false;
        }
        let len_b = b.inner_span_mod(m);
        if len_b >= m {
            return false;
        }
        circular_intervals_disjoint(a.start % m, len_a, b.start % m, len_b, m)
    };

    // Test each individual stride and each suffix gcd.
    let mut suffix_gcd = 0usize;
    for &s in strides.iter().rev() {
        if test_modulus(s) {
            return true;
        }
        suffix_gcd = gcd(suffix_gcd, s);
        if suffix_gcd != s && test_modulus(suffix_gcd) {
            return true;
        }
    }
    false
}

/// Whether two non-empty circular intervals `[a0, a0 + len_a)` and
/// `[b0, b0 + len_b)` modulo `m` (with `len_a < m`, `len_b < m`) are disjoint.
fn circular_intervals_disjoint(a0: usize, len_a: usize, b0: usize, len_b: usize, m: usize) -> bool {
    if a0 == b0 {
        return false;
    }
    let dist_ab = if b0 >= a0 { b0 - a0 } else { m - (a0 - b0) };
    let dist_ba = if a0 >= b0 { a0 - b0 } else { m - (b0 - a0) };
    dist_ab >= len_a && dist_ba >= len_b
}

/// Exact segment-by-segment leapfrog for two Contiguous/Hierarchical blocks.
fn hierarchical_overlap(a: &BlockGeom, b: &BlockGeom) -> bool {
    let mut cursor = a.start.max(b.start);
    while let Some((a0, a1)) = a.next_segment_ge(cursor) {
        if a0 >= b.end {
            return false;
        }
        let Some((b0, _b1)) = b.next_segment_ge(a0) else {
            return false;
        };
        if b0 < a1 {
            return true;
        }
        if b0 >= a.end {
            return false;
        }
        cursor = b0;
    }
    false
}

/// Two-pointer intersection test on two sorted slices.
fn sorted_slices_intersect(a: &[usize], b: &[usize]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            core::cmp::Ordering::Equal => return true,
            core::cmp::Ordering::Less => i += 1,
            core::cmp::Ordering::Greater => j += 1,
        }
    }
    false
}

/// Test whether any element in sorted slice `elems` lies in hierarchical block `b`.
fn sorted_elements_overlap_hierarchical(elems: &[usize], b: &BlockGeom) -> bool {
    let mut idx = elems.partition_point(|&x| x < b.start);
    while idx < elems.len() {
        let x = elems[idx];
        if x >= b.end {
            return false;
        }
        let Some((b0, b1)) = b.next_segment_ge(x) else {
            return false;
        };
        if b0 <= x && x < b1 {
            return true;
        }
        idx += elems[idx..].partition_point(|&v| v < b0);
    }
    false
}

const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}
