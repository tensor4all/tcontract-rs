//! Axis-order families shared by the contraction benches.
//!
//! `tcbench` declares all of them; the QC benches compile the same shared
//! engine modules but only ever declare the base order. Keeping the types and
//! the family enumeration here means the shared `engines::run`/`verify` and
//! `report` compile against one `Declared` type in every bin.
//!
//! A case only has to say which label string is C, A and B; its extents and
//! strides stay the corpus's own business. Every order is a permutation of the
//! operand's axes, so a variant keeps the labels, the extents and the
//! multiply-accumulate count of the case.

/// The parts of a corpus case the axis-order families read.
pub trait CaseAxes {
    fn case_name(&self) -> &'static str;
    fn case_group(&self) -> &'static str;
    fn axes_c(&self) -> &'static str;
    fn axes_a(&self) -> &'static str;
    fn axes_b(&self) -> &'static str;
}

/// One axis order per operand: `a[i]` is the position, in the case string's
/// order, of the operand axis that becomes the layout's `i`-th (fastest
/// varying) axis. `[0, 1, 2]` is the case's own column-major order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayoutOrder {
    pub a: Vec<usize>,
    pub b: Vec<usize>,
    pub c: Vec<usize>,
}

impl LayoutOrder {
    /// The case's own order: the base layout of every case.
    pub fn base(case: &impl CaseAxes) -> Self {
        let order = |s: &str| (0..s.len()).collect();
        Self {
            a: order(case.axes_a()),
            b: order(case.axes_b()),
            c: order(case.axes_c()),
        }
    }

    /// Whether this is the case's own order (the only variant whose id stays
    /// the bare case name).
    pub fn is_base(&self, case: &impl CaseAxes) -> bool {
        self == &Self::base(case)
    }

    /// The permuted label order, `A=<labels>;B=<labels>;C=<labels>`, which is
    /// the variant's record identity and the tag a suite family carries.
    pub fn tag(&self, case: &impl CaseAxes) -> String {
        let perm = |s: &str, order: &[usize]| -> String {
            order
                .iter()
                .map(|&axis| s.as_bytes()[axis] as char)
                .collect()
        };
        // Semicolons, not commas: `--family` is a comma-separated list, and a
        // suite's family id has to survive that split as one value.
        format!(
            "A={};B={};C={}",
            perm(case.axes_a(), &self.a),
            perm(case.axes_b(), &self.b),
            perm(case.axes_c(), &self.c)
        )
    }

    /// One position per axis, each in `0..rank`.
    fn valid_permutation(order: &[usize], rank: usize) -> bool {
        if order.len() != rank {
            return false;
        }
        let mut seen = vec![false; rank];
        order.iter().all(|&i| {
            i < rank && {
                let fresh = !seen[i];
                seen[i] = true;
                fresh
            }
        })
    }

    /// Whether all three orders are permutations of their operand's rank.
    pub fn is_valid(&self, case: &impl CaseAxes) -> bool {
        Self::valid_permutation(&self.a, case.axes_a().len())
            && Self::valid_permutation(&self.b, case.axes_b().len())
            && Self::valid_permutation(&self.c, case.axes_c().len())
    }
}

/// One declared cell of a run: a corpus case at one axis order.
#[derive(Clone, Debug)]
pub struct DeclaredCase<C> {
    pub case: C,
    pub order: LayoutOrder,
    /// `None` for the case's own order (the id stays the case name); the tag
    /// otherwise. Precomputed because the census and every row carry it.
    pub layout: Option<String>,
    /// A diagnostic's owned id; the base corpus never sets it.
    id: Option<String>,
}

impl<C: CaseAxes> DeclaredCase<C> {
    pub fn new(case: C, order: LayoutOrder) -> Self {
        let layout = (!order.is_base(&case)).then(|| order.tag(&case));
        Self {
            case,
            order,
            layout,
            id: None,
        }
    }

    /// Give a diagnostic cell an id distinct from its published base cell.
    pub fn identified(mut self, id: String) -> Self {
        self.id = Some(id);
        self
    }

    /// The identity the census and the rows record. The base variant keeps the
    /// bare case id so a default run's census is byte-identical to the one
    /// before the layout knob existed.
    pub fn id(&self) -> String {
        if let Some(id) = &self.id {
            return id.clone();
        }
        match &self.layout {
            None => self.case.case_name().to_string(),
            Some(tag) => format!("{}@{tag}", self.case.case_name()),
        }
    }

    /// The human/table name of the layout: `base` for the unpermuted variant.
    pub fn layout_name(&self) -> &str {
        self.layout.as_deref().unwrap_or("base")
    }

    pub fn group(&self) -> &'static str {
        self.case.case_group()
    }
}

/// Whether the `--family` entry `entry` selects the declared cell `id` of the
/// case named `base`.
///
/// An entry is an exact id: the bare case name is the base cell, and a
/// `case@tag` id is that one variant. `bare_is_family` is for a run that
/// declares the layout families with `--permute <mode>`: there a bare case
/// name means every variant the mode declares for that case. A run that names
/// no mode has no family to expand into, so there a bare name is one cell
/// whatever the other entries name: a tagged entry beside it must not change
/// what it selects.
pub fn family_selects(entry: &str, base: &str, id: &str, bare_is_family: bool) -> bool {
    entry == id || (bare_is_family && entry == base)
}

/// The entries of `families` that select none of `cases`, in the order given.
/// The filter a run applies and the refusal before a thread pool is built both
/// read entries through [`family_selects`], so the two cannot disagree.
pub fn unmatched_families<'a, C: CaseAxes>(
    families: &'a [String],
    cases: &[DeclaredCase<C>],
    bare_is_family: bool,
) -> Vec<&'a str> {
    families
        .iter()
        .map(String::as_str)
        .filter(|f| {
            !cases
                .iter()
                .any(|d| family_selects(f, d.case.case_name(), &d.id(), bare_is_family))
        })
        .collect()
}

/// Which declared axis-order families a run expands the corpus into.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Permute {
    /// The case's own column-major order only. The default, and the only mode
    /// whose census is the pre-knob 49-case grid.
    #[default]
    None,
    /// Every operand fully reversed: the classic transposed layout, and the
    /// only non-base order a rank-2 operand has.
    Reverse,
    /// Role-grouped orders: each operand's axes grouped by role (A: m|k,
    /// B: k|n, C: m|n) and the group order chosen per operand, giving up to
    /// `2^3` combinations with the case order inside each group.
    Grouped,
    /// The one grouped combination a GEMM wants: A = m,k; B = k,n; C = m,n.
    /// A named layout like any other, not a neutral reference: it is the order
    /// a GEMM-based engine is written for, so it favours those engines and
    /// says nothing about which order suits another. Every base-relative
    /// penalty is measured against the base.
    Canonical,
    /// One operand at a time rotated by one axis, then all three rotated. For
    /// a rank-2 operand the rotation is its transpose, so this family is also
    /// the "which operand is transposed" dimension that the full reverse
    /// family cannot isolate.
    Interleaved,
    /// Every family above, de-duplicated: the pilot grid.
    All,
}

impl Permute {
    pub fn parse(s: &str) -> Option<Permute> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" => Some(Permute::None),
            "reverse" | "rev" => Some(Permute::Reverse),
            "grouped" => Some(Permute::Grouped),
            "canonical" | "aligned" => Some(Permute::Canonical),
            "interleaved" | "rotate" => Some(Permute::Interleaved),
            "all" => Some(Permute::All),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Permute::None => "none",
            Permute::Reverse => "reverse",
            Permute::Grouped => "grouped",
            Permute::Canonical => "canonical",
            Permute::Interleaved => "interleaved",
            Permute::All => "all",
        }
    }
}

/// The index roles of one case, used to group an operand's axes by role.
#[derive(Clone, Debug)]
struct Roles {
    m: Vec<char>,
    n: Vec<char>,
    k: Vec<char>,
}

impl Roles {
    /// `m = C∩A`, `n = C∩B`, `k = A∩B`, and nothing else. A batch index (all
    /// three) or an outer-product axis (one operand) is outside the role
    /// taxonomy, so such a case has no grouped and no canonical order; the
    /// reverse order and the interleaved rotations need no roles and are
    /// declared for it as for any case.
    fn classify(case: &impl CaseAxes) -> Option<Roles> {
        let (c, a, b) = (case.axes_c(), case.axes_a(), case.axes_b());
        let mut labels: Vec<char> = Vec::new();
        for s in [c, a, b] {
            for ch in s.chars() {
                if !labels.contains(&ch) {
                    labels.push(ch);
                }
            }
        }
        let mut roles = Roles {
            m: Vec::new(),
            n: Vec::new(),
            k: Vec::new(),
        };
        for ch in labels {
            match (c.contains(ch), a.contains(ch), b.contains(ch)) {
                (true, true, false) => roles.m.push(ch),
                (true, false, true) => roles.n.push(ch),
                (false, true, true) => roles.k.push(ch),
                _ => return None,
            }
        }
        Some(roles)
    }

    /// `0` for m, `1` for n, `2` for k.
    fn role(&self, ch: char) -> Option<u8> {
        if self.m.contains(&ch) {
            Some(0)
        } else if self.n.contains(&ch) {
            Some(1)
        } else if self.k.contains(&ch) {
            Some(2)
        } else {
            None
        }
    }
}

/// One operand's positions grouped by role, the `first` role's positions
/// first and the other role's after, each in the case's own order.
fn grouped_positions(s: &str, roles: &Roles, first: u8) -> Option<Vec<usize>> {
    let mut head = Vec::new();
    let mut tail = Vec::new();
    for (i, ch) in s.chars().enumerate() {
        let role = roles.role(ch)?;
        if role == first {
            head.push(i);
        } else {
            tail.push(i);
        }
    }
    head.extend(tail);
    Some(head)
}

fn grouped_orders(case: &impl CaseAxes) -> Vec<LayoutOrder> {
    let Some(roles) = Roles::classify(case) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for a_m_first in [false, true] {
        for b_k_first in [false, true] {
            for c_m_first in [false, true] {
                let (Some(a), Some(b), Some(c)) = (
                    grouped_positions(case.axes_a(), &roles, if a_m_first { 0 } else { 2 }),
                    grouped_positions(case.axes_b(), &roles, if b_k_first { 2 } else { 1 }),
                    grouped_positions(case.axes_c(), &roles, if c_m_first { 0 } else { 1 }),
                ) else {
                    continue;
                };
                out.push(LayoutOrder { a, b, c });
            }
        }
    }
    out
}

fn canonical_order(case: &impl CaseAxes) -> Option<LayoutOrder> {
    let roles = Roles::classify(case)?;
    Some(LayoutOrder {
        a: grouped_positions(case.axes_a(), &roles, 0)?,
        b: grouped_positions(case.axes_b(), &roles, 2)?,
        c: grouped_positions(case.axes_c(), &roles, 0)?,
    })
}

fn reverse_order(case: &impl CaseAxes) -> LayoutOrder {
    let order = |s: &str| (0..s.len()).rev().collect();
    LayoutOrder {
        a: order(case.axes_a()),
        b: order(case.axes_b()),
        c: order(case.axes_c()),
    }
}

fn rotate(order: &[usize]) -> Vec<usize> {
    if order.len() < 2 {
        return order.to_vec();
    }
    let mut v = order[1..].to_vec();
    v.push(order[0]);
    v
}

fn interleaved_orders(case: &impl CaseAxes) -> Vec<LayoutOrder> {
    let base = LayoutOrder::base(case);
    vec![
        LayoutOrder {
            a: rotate(&base.a),
            b: base.b.clone(),
            c: base.c.clone(),
        },
        LayoutOrder {
            a: base.a.clone(),
            b: rotate(&base.b),
            c: base.c.clone(),
        },
        LayoutOrder {
            a: base.a.clone(),
            b: base.b.clone(),
            c: rotate(&base.c),
        },
        LayoutOrder {
            a: rotate(&base.a),
            b: rotate(&base.b),
            c: rotate(&base.c),
        },
    ]
}

fn push_unique(
    out: &mut Vec<LayoutOrder>,
    case: &impl CaseAxes,
    base: &LayoutOrder,
    order: LayoutOrder,
) {
    if order == *base {
        return;
    }
    let tag = order.tag(case);
    if out.iter().any(|o| o.tag(case) == tag) {
        return;
    }
    out.push(order);
}

/// Role-based orders without hiding taxonomy applicability behind a base-only
/// family. `grouped` returns the raw group combinations; `canonical` returns its
/// one order even when that is the base. Other modes are outside this query.
pub fn role_variants(case: &impl CaseAxes, mode: Permute) -> Option<Vec<LayoutOrder>> {
    match mode {
        Permute::Grouped => {
            Roles::classify(case)?;
            Some(grouped_orders(case))
        }
        Permute::Canonical => canonical_order(case).map(|order| vec![order]),
        _ => None,
    }
}

/// The declared axis orders for one case in `mode`, always with the case's own
/// order first.
pub fn variants(case: &impl CaseAxes, mode: Permute) -> Vec<LayoutOrder> {
    let base = LayoutOrder::base(case);
    let mut out = vec![base.clone()];
    match mode {
        Permute::None => {}
        Permute::Reverse => push_unique(&mut out, case, &base, reverse_order(case)),
        Permute::Grouped => {
            for order in grouped_orders(case) {
                push_unique(&mut out, case, &base, order);
            }
        }
        Permute::Canonical => {
            if let Some(order) = canonical_order(case) {
                push_unique(&mut out, case, &base, order);
            }
        }
        Permute::Interleaved => {
            for order in interleaved_orders(case) {
                push_unique(&mut out, case, &base, order);
            }
        }
        Permute::All => {
            push_unique(&mut out, case, &base, reverse_order(case));
            for order in grouped_orders(case) {
                push_unique(&mut out, case, &base, order);
            }
            for order in interleaved_orders(case) {
                push_unique(&mut out, case, &base, order);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A case with a batch index: `p` is in all three operands, so it has no
    /// role and the case is outside the role taxonomy.
    struct Batched;

    impl CaseAxes for Batched {
        fn case_name(&self) -> &'static str {
            "pij-pik-pjk"
        }
        fn case_group(&self) -> &'static str {
            "test"
        }
        fn axes_c(&self) -> &'static str {
            "pij"
        }
        fn axes_a(&self) -> &'static str {
            "pik"
        }
        fn axes_b(&self) -> &'static str {
            "pjk"
        }
    }

    #[test]
    fn a_case_outside_the_roles_keeps_reverse_and_interleaved() {
        // No grouped and no canonical order, so those families declare the base
        // alone.
        for mode in [Permute::Grouped, Permute::Canonical] {
            let orders = variants(&Batched, mode);
            assert_eq!(orders.len(), 1, "{}", mode.name());
            assert!(orders[0].is_base(&Batched));
        }
        // The reverse order and the four interleaved rotations need no roles:
        // with the base, `all` is the six of them.
        assert_eq!(variants(&Batched, Permute::Reverse).len(), 2);
        assert_eq!(variants(&Batched, Permute::Interleaved).len(), 5);
        assert_eq!(variants(&Batched, Permute::All).len(), 6);
        assert!(variants(&Batched, Permute::All)
            .iter()
            .all(|o| o.is_valid(&Batched)));
    }
}
