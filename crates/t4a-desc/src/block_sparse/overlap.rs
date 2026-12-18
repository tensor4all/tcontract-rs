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

    /// Append the active `(extent, stride)` modes (`extent >= 2`, `stride >= 1`)
    /// describing this block's touched elements relative to `self.start`.
    fn push_active_modes(&self, out: &mut Vec<(usize, usize)>) {
        match &self.kind {
            GeomKind::Contiguous => {
                let len = self.end - self.start;
                if len >= 2 {
                    out.push((len, 1));
                }
            }
            GeomKind::Hierarchical { seg_len, outer } => {
                if *seg_len >= 2 {
                    out.push((*seg_len, 1));
                }
                for &(e, s, _) in outer {
                    out.push((e, s));
                }
            }
            GeomKind::General { modes } => {
                out.extend_from_slice(modes);
            }
        }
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
/// `block < other` over all non-empty blocks, optionally skipping pairs whose
/// lower block index is `>= max_block`.
pub(super) fn lowest_overlap(
    blocks: &mut [BlockGeom],
    max_block: Option<usize>,
) -> Option<(usize, usize)> {
    if blocks.len() < 2 || max_block == Some(0) {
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
            if max_block.is_some_and(|lim| pair.0 >= lim) {
                continue;
            }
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
/// coalesced active modes (`e >= 2, s >= 1`), without allocating a
/// footprint-sized offset table.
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

    // Exact O(log s) check for 2 active modes.
    if modes.len() == 2 {
        return if pair_collides(modes[0], modes[1]) {
            Err(BlockSparseError::SelfOverlap { block })
        } else {
            Ok(())
        };
    }

    // Fast pairwise check before multi-mode reduction.
    for i in 0..modes.len() {
        for j in (i + 1)..modes.len() {
            if pair_collides(modes[i], modes[j]) {
                return Err(BlockSparseError::SelfOverlap { block });
            }
        }
    }

    // Exact iterative extent clamping:
    // A collision exists iff there is `d != 0` with `|d_k| < e_k` and
    // `Σ d_k · s_k == 0`. For each mode `k`,
    // `|d_k| · s_k == |Σ_{j != k} d_j · s_j| <= Σ_{j != k} (e_j - 1) · s_j`,
    // so `|d_k|` cannot exceed `other_max / s_k` (and modes with `max_diff == 0`
    // must have `d_k == 0` and can be dropped).
    let mut work: Vec<(usize, usize)> = modes.to_vec();
    loop {
        if work.len() <= 1 {
            return Ok(());
        }
        let mut common = 0usize;
        for &(_, s) in &work {
            common = gcd(common, s);
        }
        if common > 1 {
            for &mut (_, ref mut s) in &mut work {
                *s /= common;
            }
        }

        let mut total_max = 0u128;
        for &(e, s) in &work {
            let term = ((e - 1) as u128)
                .checked_mul(s as u128)
                .expect("mode span fits u128");
            total_max = total_max.checked_add(term).expect("total span fits u128");
        }

        let mut made_big_progress = false;
        let mut write = 0usize;
        for read in 0..work.len() {
            let (e, s) = work[read];
            let self_max = (e - 1) as u128 * s as u128;
            let other_max = total_max - self_max;
            let max_diff = other_max / (s as u128);
            if max_diff == 0 {
                made_big_progress = true;
                continue;
            }
            let clamped_e = if max_diff < (e - 1) as u128 {
                let next = (max_diff + 1) as usize;
                if next <= e / 2 {
                    made_big_progress = true;
                }
                next
            } else {
                e
            };
            work[write] = (clamped_e, s);
            write += 1;
        }
        work.truncate(write);
        if !made_big_progress {
            break;
        }
    }

    if work.len() <= 1 {
        return Ok(());
    }
    if work.len() == 2 {
        return if pair_collides(work[0], work[1]) {
            Err(BlockSparseError::SelfOverlap { block })
        } else {
            Ok(())
        };
    }

    // Place the two largest-extent modes in slots 0 and 1 so the O(log s)
    // 2-variable linear Diophantine base case absorbs the widest extents, and
    // sort the remaining modes by ascending stride so outer DFS levels prune
    // tightly.
    work.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    work[2..].sort_unstable_by_key(|&(e, s)| (s, e));

    let mut rem_max = vec![0i128; work.len()];
    let mut acc_max = 0i128;
    for (k, &(e, s)) in work.iter().enumerate() {
        rem_max[k] = acc_max;
        let term = ((e - 1) as i128)
            .checked_mul(s as i128)
            .expect("mode span fits i128");
        acc_max = acc_max.checked_add(term).expect("total span fits i128");
    }

    // By symmetry (`d -> -d`), any non-zero collision has a highest non-zero
    // coordinate `h >= 2` with `d_h >= 1` (pairs `(0, 1)` were already checked).
    for h in 2..work.len() {
        let (eh, sh) = work[h];
        let sh_i = sh as i128;
        let max_dh = ((eh - 1) as i128).min(rem_max[h] / sh_i);
        for dh in 1..=max_dh {
            let acc = dh.checked_mul(sh_i).expect("partial sum fits i128");
            if injective_dfs(&work, &rem_max, h - 1, acc) {
                return Err(BlockSparseError::SelfOverlap { block });
            }
        }
    }
    Ok(())
}

/// Exact 2-mode self-overlap test:
/// collision iff `∃ 0 < dx < e0, 0 < dy < e1` with `dx * s0 == dy * s1`,
/// i.e. `s1 / gcd(s0, s1) < e0` and `s0 / gcd(s0, s1) < e1`.
fn pair_collides((e0, s0): (usize, usize), (e1, s1): (usize, usize)) -> bool {
    let g = gcd(s0, s1);
    s1 / g < e0 && s0 / g < e1
}

/// Branch-and-bound search for `Σ_{j <= k} d_j · s_j == -acc` with
/// `|d_j| < e_j`, using `O(rank)` stack space and an `O(log s)` 2-variable
/// linear Diophantine base case at `k == 1`.
fn injective_dfs(work: &[(usize, usize)], rem_max: &[i128], k: usize, acc: i128) -> bool {
    if k == 1 {
        if acc == 0 {
            return true;
        }
        let (e0, s0) = work[0];
        let (e1, s1) = work[1];
        let lim0 = (e0 - 1) as i128;
        let lim1 = (e1 - 1) as i128;
        return has_linear_diophantine_2d(s0 as i128, -lim0, lim0, s1 as i128, -lim1, lim1, -acc);
    }

    let (ek, sk) = work[k];
    let sk_i = sk as i128;
    let lim_k = (ek - 1) as i128;
    let bound = rem_max[k];
    let lo = (-lim_k).max(div_ceil_i128(-bound - acc, sk_i));
    let hi = lim_k.min(div_floor_i128(bound - acc, sk_i));
    for dk in lo..=hi {
        let next_acc = acc
            .checked_add(dk.checked_mul(sk_i).expect("term fits i128"))
            .expect("partial sum fits i128");
        if injective_dfs(work, rem_max, k - 1, next_acc) {
            return true;
        }
    }
    false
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

    // Fallback when at least one block is non-hierarchical: solve the exact
    // linear Diophantine overlap equation without materializing element sets.
    general_blocks_overlap(a, b)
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

/// Exact overlap test when at least one block is non-hierarchical, solving
/// `Σ i_k · sa_k - Σ j_l · sb_l == b.start - a.start` without materializing
/// footprint-sized element sets.
fn general_blocks_overlap(a: &BlockGeom, b: &BlockGeom) -> bool {
    let mut modes_a = Vec::new();
    let mut modes_b = Vec::new();
    a.push_active_modes(&mut modes_a);
    b.push_active_modes(&mut modes_b);

    // Represent each term as `(lo, hi, stride)` with `stride > 0`, seeking
    // `Σ x_m · stride_m == target` with `lo_m <= x_m <= hi_m`.
    let mut terms: Vec<(i128, i128, i128)> = Vec::with_capacity(modes_a.len() + modes_b.len());
    for (e, s) in modes_a {
        terms.push((0, (e - 1) as i128, s as i128));
    }
    for (e, s) in modes_b {
        terms.push((-((e - 1) as i128), 0, s as i128));
    }
    let mut target = b.start as i128 - a.start as i128;

    // Merge terms sharing identical strides via exact Minkowski sum:
    // `{x + y : x in [lo1, hi1], y in [lo2, hi2]} == [lo1 + lo2, hi1 + hi2]`.
    terms.sort_unstable_by_key(|&(_, _, s)| s);
    let mut merged: Vec<(i128, i128, i128)> = Vec::with_capacity(terms.len());
    for (lo, hi, s) in terms {
        if let Some(last) = merged.last_mut() {
            if last.2 == s {
                last.0 += lo;
                last.1 += hi;
                continue;
            }
        }
        merged.push((lo, hi, s));
    }
    let mut terms = merged;

    // Iterative GCD reduction and domain tightening.
    loop {
        if terms.is_empty() {
            return target == 0;
        }
        let mut common = 0i128;
        for &(_, _, s) in &terms {
            common = gcd_i128(common, s);
        }
        if target % common != 0 {
            return false;
        }
        if common > 1 {
            target /= common;
            for &mut (_, _, ref mut s) in &mut terms {
                *s /= common;
            }
        }

        if terms.len() == 1 {
            let (lo, hi, s) = terms[0];
            return target % s == 0 && {
                let q = target / s;
                lo <= q && q <= hi
            };
        }

        let mut total_min = 0i128;
        let mut total_max = 0i128;
        for &(lo, hi, s) in &terms {
            total_min = total_min
                .checked_add(lo.checked_mul(s).expect("lower bound fits i128"))
                .expect("total min fits i128");
            total_max = total_max
                .checked_add(hi.checked_mul(s).expect("upper bound fits i128"))
                .expect("total max fits i128");
        }
        if target < total_min || target > total_max {
            return false;
        }

        let mut made_big_progress = false;
        let mut write = 0usize;
        for read in 0..terms.len() {
            let (lo, hi, s) = terms[read];
            let lo_term = lo * s;
            let hi_term = hi * s;
            let other_min = total_min - lo_term;
            let other_max = total_max - hi_term;
            let new_lo = lo.max(div_ceil_i128(target - other_max, s));
            let new_hi = hi.min(div_floor_i128(target - other_min, s));
            if new_lo > new_hi {
                return false;
            }
            if new_lo == new_hi {
                target -= new_lo * s;
                total_min -= lo_term;
                total_max -= hi_term;
                made_big_progress = true;
                continue;
            }
            if new_lo != lo || new_hi != hi {
                if (new_hi - new_lo) <= (hi - lo) / 2 {
                    made_big_progress = true;
                }
                total_min = total_min - lo_term + new_lo * s;
                total_max = total_max - hi_term + new_hi * s;
            }
            terms[write] = (new_lo, new_hi, s);
            write += 1;
        }
        terms.truncate(write);
        if !made_big_progress {
            break;
        }
    }

    match terms.len() {
        0 => target == 0,
        1 => {
            let (lo, hi, s) = terms[0];
            target % s == 0 && {
                let q = target / s;
                lo <= q && q <= hi
            }
        }
        2 => {
            let (lo0, hi0, s0) = terms[0];
            let (lo1, hi1, s1) = terms[1];
            has_linear_diophantine_2d(s0, lo0, hi0, s1, lo1, hi1, target)
        }
        _ => {
            // Put the two largest-range terms in slots 0 and 1 for the O(log s)
            // 2D Diophantine base case, and sort remaining terms by ascending
            // stride for tight branch-and-bound pruning.
            terms
                .sort_unstable_by(|a, b| (b.1 - b.0).cmp(&(a.1 - a.0)).then_with(|| a.2.cmp(&b.2)));
            terms[2..].sort_unstable_by_key(|&(lo, hi, s)| (s, hi - lo));

            let mut rem_min = vec![0i128; terms.len()];
            let mut rem_max = vec![0i128; terms.len()];
            let mut acc_min = 0i128;
            let mut acc_max = 0i128;
            for (k, &(lo, hi, s)) in terms.iter().enumerate() {
                rem_min[k] = acc_min;
                rem_max[k] = acc_max;
                acc_min += lo * s;
                acc_max += hi * s;
            }
            overlap_dfs(&terms, &rem_min, &rem_max, terms.len() - 1, target)
        }
    }
}

/// Branch-and-bound search for `Σ_{j <= k} x_j · s_j == rem_target` with
/// `lo_j <= x_j <= hi_j`, using an `O(log s)` 2-variable base case at `k == 1`.
fn overlap_dfs(
    terms: &[(i128, i128, i128)],
    rem_min: &[i128],
    rem_max: &[i128],
    k: usize,
    rem_target: i128,
) -> bool {
    if k == 1 {
        let (lo0, hi0, s0) = terms[0];
        let (lo1, hi1, s1) = terms[1];
        return has_linear_diophantine_2d(s0, lo0, hi0, s1, lo1, hi1, rem_target);
    }
    let (lo_k, hi_k, s_k) = terms[k];
    let x_lo = lo_k.max(div_ceil_i128(rem_target - rem_max[k], s_k));
    let x_hi = hi_k.min(div_floor_i128(rem_target - rem_min[k], s_k));
    for x_k in x_lo..=x_hi {
        let next_target = rem_target
            .checked_sub(x_k.checked_mul(s_k).expect("term fits i128"))
            .expect("remaining target fits i128");
        if overlap_dfs(terms, rem_min, rem_max, k - 1, next_target) {
            return true;
        }
    }
    false
}

/// Whether there exist integers `x in [x_lo, x_hi]` and `y in [y_lo, y_hi]`
/// satisfying `a * x + b * y == c`, where `a > 0` and `b > 0`.
fn has_linear_diophantine_2d(
    a: i128,
    x_lo: i128,
    x_hi: i128,
    b: i128,
    y_lo: i128,
    y_hi: i128,
    c: i128,
) -> bool {
    debug_assert!(a > 0 && b > 0);
    if x_lo > x_hi || y_lo > y_hi {
        return false;
    }
    let (g, u, _) = extended_gcd_i128(a, b);
    if c % g != 0 {
        return false;
    }
    let a1 = a / g;
    let b1 = b / g;
    let c1 = c / g;

    // Particular solution `(x0, y0)` with `0 <= x0 < b1` so intermediate
    // products stay strictly below `2^126` (all strides fit in `isize`).
    let u_mod = u.rem_euclid(b1);
    let c1_mod = c1.rem_euclid(b1);
    let x0 = u_mod.checked_mul(c1_mod).expect("u_mod * c1_mod fits i128") % b1;
    let a1_x0 = a1.checked_mul(x0).expect("a1 * x0 fits i128");
    let y0 = c1.checked_sub(a1_x0).expect("c1 - a1 * x0 fits i128") / b1;
    debug_assert_eq!(a1 * x0 + b1 * y0, c1);

    // General solution: `x(t) = x0 + t * b1`, `y(t) = y0 - t * a1`.
    let tx_lo = div_ceil_i128(x_lo - x0, b1);
    let tx_hi = div_floor_i128(x_hi - x0, b1);
    let ty_lo = div_ceil_i128(y0 - y_hi, a1);
    let ty_hi = div_floor_i128(y0 - y_lo, a1);

    let t_lo = tx_lo.max(ty_lo);
    let t_hi = tx_hi.min(ty_hi);
    if t_lo <= t_hi {
        let x = x0 + t_lo * b1;
        let y = y0 - t_lo * a1;
        debug_assert!(x_lo <= x && x <= x_hi);
        debug_assert!(y_lo <= y && y <= y_hi);
        debug_assert_eq!(a * x + b * y, c);
        true
    } else {
        false
    }
}

/// Extended Euclidean algorithm: returns `(g, u, v)` with `g = gcd(a, b) > 0`
/// and `u * a + v * b == g` for `a > 0, b > 0`.
const fn extended_gcd_i128(a: i128, b: i128) -> (i128, i128, i128) {
    let (mut old_r, mut r) = (a, b);
    let (mut old_s, mut s) = (1i128, 0i128);
    let (mut old_t, mut t) = (0i128, 1i128);
    while r != 0 {
        let q = old_r / r;
        let next_r = old_r - q * r;
        old_r = r;
        r = next_r;
        let next_s = old_s - q * s;
        old_s = s;
        s = next_s;
        let next_t = old_t - q * t;
        old_t = t;
        t = next_t;
    }
    (old_r, old_s, old_t)
}

/// Exact mathematical `floor(n / d)` for `d > 0`.
#[inline]
const fn div_floor_i128(n: i128, d: i128) -> i128 {
    n.div_euclid(d)
}

/// Exact mathematical `ceil(n / d)` for `d > 0`.
#[inline]
const fn div_ceil_i128(n: i128, d: i128) -> i128 {
    let q = n.div_euclid(d);
    let r = n.rem_euclid(d);
    if r == 0 {
        q
    } else {
        q + 1
    }
}

const fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}
