//! The TCCG benchmark corpus.
//!
//! The contraction set used by Springer & Bientinesi, "Design of a
//! High-Performance GEMM-like Tensor-Tensor Multiplication" (arXiv:1607.00145)
//! and by the accompanying `HPAC/tccg` repository's `benchmark/benchmark.py`.
//! They are drawn from CCSD, CCSD(T), AO-to-MO transformation, and
//! tensor-times-matrix workloads.
//!
//! # On the case count
//!
//! The brief for this project says "the TCCG set of 48 contractions". Reading
//! the upstream `benchmark.py` shows the exact structure is:
//!
//! * with `_fullbenchmark = 1`: 19 CCSD + 3 AO2MO + 8 InTensLi + 18 CCSD(T)
//!   + 1 transpose-C = **49 distinct** contractions;
//! * with `_fullbenchmark = 0`: a 25-case reduced set;
//! * `_sortedTCs` is **not** a separate group. It is those same reduced-set
//!   cases re-written in TCCG's normalised labels and ordered from
//!   bandwidth-bound to compute-bound. All 24 of its entries de-duplicate
//!   against the reduced set, which is why naively concatenating every list
//!   yields 25, not 49.
//!
//! This module therefore uses the **full 49-case set** as `corpus()` (a strict
//! superset of both published variants) and keeps `sorted_order()` as the
//! canonical presentation ordering for the 24 headline cases.
//!
//! # Extent selection
//!
//! Reproduced from `benchmark.py` so results are comparable with the
//! published numbers:
//!
//! * `avg = (tensor_size_bytes / sizeof(elem)) ** (1 / max_ndim)`
//! * an index that is stride-1 in *any* operand is rounded **up** to a
//!   multiple of 24;
//! * every other index is rounded to the **nearest** multiple of 4 (min 4);
//! * tensors are column-major, so the first label of each operand is the
//!   stride-1 one.
//!
//! One deliberate deviation: the element size used for sizing is *fixed* at
//! `f64` (8 bytes) for every data type. TCCG re-sizes per precision, which
//! would give complex runs smaller tensors than real ones and make the
//! real-vs-complex ratio — the headline metric of this project — meaningless.
//! Holding the shape fixed keeps the comparison apples-to-apples; it does mean
//! a `c64` run touches 2x the bytes of the `f64` run of the same case, which
//! is exactly the effect being measured.

/// Extents and strides of one tensor, in elements (`i64`, as the TCCG sizing
/// rule and the baselines' C APIs write them).
#[derive(Clone, Debug)]
pub struct Layout {
    extents: Vec<i64>,
    strides: Vec<i64>,
}

impl Layout {
    /// A layout from one stride per extent.
    pub fn new(extents: Vec<i64>, strides: Vec<i64>) -> Result<Self, String> {
        if extents.len() != strides.len() {
            return Err(format!(
                "{} extents but {} strides",
                extents.len(),
                strides.len()
            ));
        }
        Ok(Self { extents, strides })
    }

    /// Column-major strides (the first label is stride-1).
    pub fn col_major(extents: &[i64]) -> Self {
        let mut strides = Vec::with_capacity(extents.len());
        let mut acc = 1i64;
        for &e in extents {
            strides.push(acc);
            acc *= e.max(1);
        }
        Self {
            extents: extents.to_vec(),
            strides,
        }
    }

    pub fn extents(&self) -> &[i64] {
        &self.extents
    }

    pub fn strides(&self) -> &[i64] {
        &self.strides
    }

    /// Smallest allocation that backs the layout (non-negative strides).
    pub fn storage_len(&self) -> i64 {
        let mut n = 1i64;
        for (&e, &s) in self.extents.iter().zip(&self.strides) {
            if e > 0 {
                n += (e - 1) * s.abs();
            }
        }
        n
    }
}

/// One contraction: `C[idx_c] = A[idx_a] * B[idx_b]`, written the way
/// `benchmark.py` writes it, `"c-a-b"`.
#[derive(Clone, Debug)]
pub struct Case {
    pub name: &'static str,
    pub group: &'static str,
    pub c: &'static str,
    pub a: &'static str,
    pub b: &'static str,
}

impl crate::layout::CaseAxes for Case {
    fn case_name(&self) -> &'static str {
        self.name
    }
    fn case_group(&self) -> &'static str {
        self.group
    }
    fn axes_c(&self) -> &'static str {
        self.c
    }
    fn axes_a(&self) -> &'static str {
        self.a
    }
    fn axes_b(&self) -> &'static str {
        self.b
    }
}

pub use crate::layout::{variants, DeclaredCase, LayoutOrder, Permute};

/// One declared cell of a run: a corpus case at one axis order.
pub type Declared = DeclaredCase<Case>;

/// Every case at every declared order in `mode`, in corpus order.
pub fn declared_cases(mode: Permute) -> Vec<Declared> {
    let mut out = Vec::new();
    for case in corpus() {
        for order in variants(&case, mode) {
            out.push(Declared::new(case.clone(), order));
        }
    }
    out
}

/// Concrete shapes for a case.
#[derive(Clone, Debug)]
pub struct Sized {
    pub case: Case,
    /// The permuted axis order this variant used, `None` for the case's own
    /// column-major layout.
    pub layout: Option<String>,
    pub labels: Vec<char>,
    pub extents: Vec<i64>,
    pub la: Layout,
    pub lb: Layout,
    pub lc: Layout,
    pub idx_a: Vec<i64>,
    pub idx_b: Vec<i64>,
    pub idx_c: Vec<i64>,
    /// Label order of each operand in the layout it was built with, in the
    /// order the strides give them. TBLIS receives exactly these strings: its
    /// labels and its extents/strides must be in the same order. Read only by
    /// the `tblis` row, so a build without the baseline feature does not use
    /// them.
    #[allow(dead_code)]
    pub labels_a: String,
    #[allow(dead_code)]
    pub labels_b: String,
    #[allow(dead_code)]
    pub labels_c: String,
}

impl Sized {
    #[allow(dead_code)]
    pub fn extent_of(&self, ch: char) -> i64 {
        self.extents[self.labels.iter().position(|&c| c == ch).unwrap()]
    }

    /// The identity this variant is recorded under. The base variant keeps the
    /// bare case id so the unchanged corpus census stays byte-identical; a
    /// permuted variant appends its tag, `case@A=...;B=...;C=...`.
    pub fn case_id(&self) -> String {
        match &self.layout {
            None => self.case.name.to_string(),
            Some(tag) => format!("{}@{tag}", self.case.name),
        }
    }

    /// The human/table name of the layout: `base` for the unpermuted variant.
    pub fn layout_name(&self) -> &str {
        self.layout.as_deref().unwrap_or("base")
    }

    /// Multiply-accumulate count = product of all distinct index extents.
    pub fn macs(&self) -> u64 {
        self.extents.iter().map(|&e| e as u64).product()
    }

    /// Allocation size, which exceeds the logical extent product when the
    /// layout is a padded strided view.
    pub fn elems_a(&self) -> usize {
        self.la.storage_len() as usize
    }
    pub fn elems_b(&self) -> usize {
        self.lb.storage_len() as usize
    }
    pub fn elems_c(&self) -> usize {
        self.lc.storage_len() as usize
    }

    /// `m`, `n`, `k` of the equivalent matrix multiplication.
    pub fn mnk(&self) -> (u64, u64, u64) {
        let inm = |ch: char| self.case.c.contains(ch) && self.case.a.contains(ch);
        let inn = |ch: char| self.case.c.contains(ch) && self.case.b.contains(ch);
        let mut m = 1u64;
        let mut n = 1u64;
        let mut k = 1u64;
        for (i, &ch) in self.labels.iter().enumerate() {
            let e = self.extents[i] as u64;
            if inm(ch) {
                m *= e;
            } else if inn(ch) {
                n *= e;
            } else {
                k *= e;
            }
        }
        (m, n, k)
    }
}

const CCSD: &[&str] = &[
    "ij-ik-kj",
    "ij-ikl-ljk",
    "ij-kil-lkj",
    "ijk-ikl-lj",
    "ijk-il-jlk",
    "ijk-ilk-jl",
    "ijk-ilk-lj",
    "ijk-ilmk-mjl",
    "ijkl-imjn-lnkm",
    "ijkl-imjn-nlmk",
    "ijkl-imkn-jnlm",
    "ijkl-imkn-njml",
    "ijkl-imln-jnkm",
    "ijkl-imln-njmk",
    "ijkl-imnj-nlkm",
    "ijkl-imnk-njml",
    "ijkl-minj-nlmk",
    "ijkl-mink-jnlm",
    "ijkl-minl-njmk",
];

const AO2MO: &[&str] = &["aqrs-pa-pqrs", "abrs-qb-aqrs", "abcs-rc-abrs"];

const INTENSLI: &[&str] = &[
    "abj-bka-kj",
    "ajb-kba-jk",
    "abjc-cbka-kj",
    "ajbc-ckba-jk",
    "abjc-kbac-jk",
    "abjcd-dkbac-jk",
    "adbjc-cbdka-kj",
    "ajbdc-ckbad-jk",
];

const CCSD_T: &[&str] = &[
    "abcijk-ijma-mkbc",
    "abcijk-ijmb-mkac",
    "abcijk-ijmc-mkab",
    "abcijk-ikma-mjbc",
    "abcijk-ikmb-mjac",
    "abcijk-ikmc-mjab",
    "abcijk-jkma-mibc",
    "abcijk-jkmb-miac",
    "abcijk-jkmc-miab",
    "abcijk-eiab-jkec",
    "abcijk-eiac-jkeb",
    "abcijk-eibc-jkea",
    "abcijk-ejab-ikec",
    "abcijk-ejac-ikeb",
    "abcijk-ejbc-ikea",
    "abcijk-ekab-ijec",
    "abcijk-ekac-ijeb",
    "abcijk-ekbc-ijea",
];

const TRANS_C: &[&str] = &["abc-bk-akc"];

/// TCCG's `_sortedTCs`: the 24 headline cases in normalised labels, ordered
/// from bandwidth-bound to compute-bound as measured on a Haswell core. Used
/// for presentation order and for picking representative subsets; every entry
/// is the normalised form of a case already in [`corpus()`].
#[allow(dead_code)] // the canonical presentation order; `tcbench run` prints in corpus order
pub const SORTED_ORDER: &[&str] = &[
    "abcde-efbad-cf",
    "abcde-efcad-bf",
    "abcd-dbea-ec",
    "abcde-ecbfa-fd",
    "abcd-deca-be",
    "abc-bda-dc",
    "abcd-ebad-ce",
    "abcdef-dega-gfbc",
    "abcdef-dfgb-geac",
    "abcdef-degb-gfac",
    "abcdef-degc-gfab",
    "abc-dca-bd",
    "abcd-ea-ebcd",
    "abcd-eb-aecd",
    "abcd-ec-abed",
    "abc-adec-ebd",
    "ab-cad-dcb",
    "ab-acd-dbc",
    "abc-acd-db",
    "abc-adc-bd",
    "ab-ac-cb",
    "abcd-aebf-fdec",
    "abcd-eafd-fbec",
    "abcd-aebf-dfce",
];

/// The full 49-case corpus, de-duplicated after label normalisation.
pub fn corpus() -> Vec<Case> {
    let mut out = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    let groups: [(&'static str, &[&'static str]); 5] = [
        ("ccsd", CCSD),
        ("ao2mo", AO2MO),
        ("intensli", INTENSLI),
        ("ccsd_t", CCSD_T),
        ("transC", TRANS_C),
    ];
    for (group, specs) in groups {
        for spec in specs {
            let norm = normalize(spec);
            if seen.contains(&norm) {
                continue;
            }
            seen.push(norm);
            let mut it = spec.split('-');
            let c = it.next().unwrap();
            let a = it.next().unwrap();
            let b = it.next().unwrap();
            out.push(Case {
                name: spec,
                group,
                c,
                a,
                b,
            });
        }
    }
    out
}

/// The corpus ordered as TCCG presents it: bandwidth-bound first,
/// compute-bound last, per `_sortedTCs`. Cases with no `_sortedTCs` entry
/// (they only exist in the full set) are appended, keeping group order.
#[allow(dead_code)]
pub fn sorted_cases() -> Vec<Case> {
    let all = corpus();
    let rank = |c: &Case| -> usize {
        let n = normalize(c.name);
        SORTED_ORDER
            .iter()
            .position(|s| normalize(s) == n)
            .unwrap_or(usize::MAX)
    };
    let mut out = all;
    out.sort_by_key(rank);
    out
}

/// TCCG's label normalisation, used only for de-duplication.
fn normalize(spec: &str) -> String {
    let mut it = spec.split('-');
    let mut c: Vec<char> = it.next().unwrap().chars().collect();
    let mut a: Vec<char> = it.next().unwrap().chars().collect();
    let mut b: Vec<char> = it.next().unwrap().chars().collect();
    let mut next = 'A';
    let rename = |from: char, to: char, a: &mut Vec<char>, b: &mut Vec<char>, c: &mut Vec<char>| {
        for v in [a, b, c] {
            for x in v.iter_mut() {
                if *x == from {
                    *x = to;
                }
            }
        }
    };
    let cc = c.clone();
    for ch in cc {
        rename(ch, next, &mut a, &mut b, &mut c);
        next = (next as u8 + 1) as char;
    }
    let ac = a.clone();
    for ch in ac {
        if !c.contains(&ch) && ch.is_lowercase() {
            rename(ch, next, &mut a, &mut b, &mut c);
            next = (next as u8 + 1) as char;
        }
    }
    format!(
        "{}-{}-{}",
        c.iter().collect::<String>(),
        a.iter().collect::<String>(),
        b.iter().collect::<String>()
    )
    .to_lowercase()
}

/// How to perturb the TCCG extents.
///
/// TCCG deliberately rounds every stride-1 extent up to a multiple of 24, which
/// makes the extents regular **at a register block that divides 24** — and only
/// there. That is a narrower guarantee than it looks, and reading it as "the
/// corpus is fully regular" steered this project's conclusions for three phases.
/// The shipped `f32`/`c32` blocks are `MR` 16, 32 and 48, none of which divides
/// 24, so on the arm the orientation rule actually picks, `reg_a < 1.0` on
/// **42.9%** of the 392 case-dtype-methods at `--size 64` — 45 of them at
/// `reg_a = 0.0`, i.e. *entirely* on the gather path. Both qualifiers belong to
/// the number: it is 11.7% on an AVX2 node, where `MR = 8` for `f64` does divide
/// 24, and 40.6% at `tcbench orient`'s default size, because the extents scale
/// with it.
///
/// So the unperturbed corpus does exercise the gather path, and any claim about
/// awkward strides must name its [`Stress`] mode and quote the observed `reg_a`.
/// What TCCG cannot produce is *aperiodic* irregularity — the extents are round,
/// so a block either straddles a boundary on a fixed period or never does. That
/// is what the perturbations below are for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Stress {
    /// TCCG's own sizing, unmodified.
    #[default]
    None,
    /// Subtract one from every extent, so nothing divides the register block
    /// and every index-boundary crossing produces an irregular block.
    Ragged,
    /// TCCG sizing, but each tensor is a strided view into a larger buffer
    /// with its leading dimension padded by one element.
    Padded,
}

impl Stress {
    pub fn parse(s: &str) -> Option<Stress> {
        match s {
            "none" => Some(Stress::None),
            "ragged" => Some(Stress::Ragged),
            "padded" => Some(Stress::Padded),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Stress::None => "none",
            Stress::Ragged => "ragged",
            Stress::Padded => "padded",
        }
    }
}

/// Apply the TCCG sizing rule, unperturbed.
#[allow(dead_code)]
pub fn size_case(case: &Case, tensor_bytes: f64) -> Sized {
    size_case_stressed(case, tensor_bytes, Stress::None)
}

/// Apply the TCCG sizing rule, then the requested [`Stress`] perturbation.
pub fn size_case_stressed(case: &Case, tensor_bytes: f64, stress: Stress) -> Sized {
    size_variant(case, tensor_bytes, stress, &LayoutOrder::base(case))
}

/// Apply the TCCG sizing rule, then the requested [`Stress`] perturbation and
/// the declared axis order.
///
/// The extents are always solved from the **base** case: TCCG's rule rounds an
/// index that is stride-1 in any operand up to 24 and every other index to 4,
/// so solving from the permuted order would change the shape and turn a layout
/// comparison into a shape comparison. The order only reorders each operand's
/// extents, labels and strides. `Stress::Ragged` keeps the shapes equal across
/// variants for the same reason it keeps them equal across the corpus.
pub fn size_variant(case: &Case, tensor_bytes: f64, stress: Stress, order: &LayoutOrder) -> Sized {
    assert!(
        order.is_valid(case),
        "layout order is not a permutation of the case's axes"
    );
    let max_ndim = case.a.len().max(case.b.len()).max(case.c.len());
    // Sizing always uses 8 bytes/element so shapes are precision-independent.
    let avg = (tensor_bytes / 8.0).powf(1.0 / max_ndim as f64);

    let mut labels: Vec<char> = Vec::new();
    for s in [case.c, case.a, case.b] {
        for ch in s.chars() {
            if !labels.contains(&ch) {
                labels.push(ch);
            }
        }
    }
    // The base case's stride-1 labels, because the extents are solved once and
    // must not move with the layout under test.
    let stride1: Vec<char> = [case.c, case.a, case.b]
        .iter()
        .filter_map(|s| s.chars().next())
        .collect();

    let extents: Vec<i64> = labels
        .iter()
        .map(|&ch| {
            if stride1.contains(&ch) {
                (((avg + 23.0) / 24.0) as i64) * 24
            } else {
                let up = (((avg + 3.0) / 4.0) as i64) * 4;
                let down = (((avg / 4.0) as i64) * 4).max(4);
                if (avg - up as f64).abs() < (avg - down as f64).abs() {
                    up
                } else {
                    down
                }
            }
        })
        .collect();

    let extents: Vec<i64> = match stress {
        Stress::Ragged => extents.iter().map(|&e| (e - 1).max(1)).collect(),
        _ => extents,
    };

    let permuted = |s: &'static str, order: &[usize]| -> Vec<char> {
        order
            .iter()
            .map(|&axis| s.as_bytes()[axis] as char)
            .collect()
    };
    let labels_a = permuted(case.a, &order.a);
    let labels_b = permuted(case.b, &order.b);
    let labels_c = permuted(case.c, &order.c);

    let ext_of = |ch: char| extents[labels.iter().position(|&c| c == ch).unwrap()];
    let shape = |chars: &[char]| -> Vec<i64> { chars.iter().map(|&ch| ext_of(ch)).collect() };
    let idx = |chars: &[char]| -> Vec<i64> { chars.iter().map(|&ch| ch as i64).collect() };
    let lay = |chars: &[char]| -> Layout {
        let sh = shape(chars);
        match stress {
            // Pad the leading dimension so the tensor is a non-contiguous
            // strided view, as a slice of a bigger array would be.
            Stress::Padded if !sh.is_empty() => {
                let mut strides = Vec::with_capacity(sh.len());
                let mut acc = 1i64;
                for (d, &e) in sh.iter().enumerate() {
                    strides.push(acc);
                    acc *= if d == 0 { e + 1 } else { e };
                }
                Layout::new(sh, strides).expect("one stride pushed per extent")
            }
            _ => Layout::col_major(&sh),
        }
    };

    Sized {
        layout: (!order.is_base(case)).then(|| order.tag(case)),
        labels: labels.clone(),
        extents: extents.clone(),
        la: lay(&labels_a),
        lb: lay(&labels_b),
        lc: lay(&labels_c),
        idx_a: idx(&labels_a),
        idx_b: idx(&labels_b),
        idx_c: idx(&labels_c),
        labels_a: labels_a.iter().collect(),
        labels_b: labels_b.iter().collect(),
        labels_c: labels_c.iter().collect(),
        case: case.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corpus_is_the_full_49_case_set() {
        // 19 + 3 + 8 + 18 + 1, none colliding under TCCG normalisation.
        assert_eq!(corpus().len(), 49, "TCCG corpus size");
    }

    #[test]
    fn sorted_order_entries_are_all_in_the_corpus() {
        // `_sortedTCs` is a re-labelling of existing cases, not new ones.
        let norms: Vec<String> = corpus().iter().map(|c| normalize(c.name)).collect();
        for s in SORTED_ORDER {
            assert!(
                norms.contains(&normalize(s)),
                "{s} from _sortedTCs is not a corpus case"
            );
        }
    }

    #[test]
    fn sizing_matches_tccg_rule() {
        // "ij-ik-kj" is rank 2 everywhere, so avg = sqrt(200Mi/8) = 5120.
        // `i` is stride-1 in C and A, `k` is stride-1 in B: both round up to a
        // multiple of 24 -> 5136. `j` is never stride-1, so it rounds to the
        // nearest multiple of 4 -> 5120.
        let c = corpus().into_iter().find(|c| c.name == "ij-ik-kj").unwrap();
        let s = size_case(&c, 200.0 * 1024.0 * 1024.0);
        assert_eq!(s.extent_of('i'), 5136);
        assert_eq!(s.extent_of('k'), 5136);
        assert_eq!(s.extent_of('j'), 5120);
    }

    #[test]
    fn mnk_is_consistent_with_macs() {
        for c in corpus() {
            let s = size_case(&c, 8.0 * 1024.0 * 1024.0);
            let (m, n, k) = s.mnk();
            assert_eq!(m * n * k, s.macs(), "case {}", c.name);
        }
    }

    #[test]
    fn permute_mode_parses_its_spellings() {
        assert_eq!(Permute::parse("none"), Some(Permute::None));
        assert_eq!(Permute::parse("rev"), Some(Permute::Reverse));
        assert_eq!(Permute::parse("REVERSE"), Some(Permute::Reverse));
        assert_eq!(Permute::parse("grouped"), Some(Permute::Grouped));
        assert_eq!(Permute::parse("aligned"), Some(Permute::Canonical));
        assert_eq!(Permute::parse("rotate"), Some(Permute::Interleaved));
        assert_eq!(Permute::parse("all"), Some(Permute::All));
        assert_eq!(Permute::parse("random"), None);
    }

    #[test]
    fn default_permute_is_the_base_only() {
        for c in corpus() {
            let v = variants(&c, Permute::None);
            assert_eq!(v.len(), 1, "{}", c.name);
            assert!(v[0].is_base(&c));
            let s = size_case(&c, 8.0 * 1024.0 * 1024.0);
            assert_eq!(s.case_id(), c.name, "the base id stays the case name");
            assert_eq!(s.layout_name(), "base");
        }
    }

    #[test]
    fn every_variant_keeps_the_shape_and_the_logical_labels() {
        for c in corpus() {
            let bytes = 8.0 * 1024.0 * 1024.0;
            let base = size_case(&c, bytes);
            let permuted = |s: &str, order: &[usize]| -> String {
                order
                    .iter()
                    .map(|&axis| s.as_bytes()[axis] as char)
                    .collect()
            };
            for order in variants(&c, Permute::All) {
                assert!(order.is_valid(&c), "{}", c.name);
                let s = size_variant(&c, bytes, Stress::None, &order);
                // The sizing is solved once from the base case, so every
                // variant of a case has the same extents, macs and mnk.
                assert_eq!(s.labels, base.labels, "{}", c.name);
                assert_eq!(s.extents, base.extents, "{}", c.name);
                assert_eq!(s.macs(), base.macs(), "{}", c.name);
                assert_eq!(s.mnk(), base.mnk(), "{}", c.name);
                assert_eq!(s.elems_a(), base.elems_a(), "{}", c.name);
                assert_eq!(s.elems_b(), base.elems_b(), "{}", c.name);
                assert_eq!(s.elems_c(), base.elems_c(), "{}", c.name);
                // The labels move with the strides; TBLIS receives this order.
                assert_eq!(s.labels_a, permuted(c.a, &order.a), "{} A", c.name);
                assert_eq!(s.labels_b, permuted(c.b, &order.b), "{} B", c.name);
                assert_eq!(s.labels_c, permuted(c.c, &order.c), "{} C", c.name);
                assert_eq!(
                    s.idx_a,
                    s.labels_a.bytes().map(|b| b as i64).collect::<Vec<_>>(),
                    "{} A labels and idx",
                    c.name
                );
                // Only a non-base order is tagged; the base id is the case.
                assert_eq!(s.case_id() == c.name, order.is_base(&c), "{}", c.name);
            }
        }
    }

    #[test]
    fn reverse_is_the_operands_own_reversal() {
        let c = corpus().into_iter().find(|c| c.name == "ij-ik-kj").unwrap();
        let vs = variants(&c, Permute::Reverse);
        assert_eq!(vs.len(), 2, "the base and the full reversal");
        assert!(vs[0].is_base(&c));
        let s = size_variant(&c, 8.0 * 1024.0 * 1024.0, Stress::None, &vs[1]);
        assert_eq!(s.labels_a, "ki");
        assert_eq!(s.labels_b, "jk");
        assert_eq!(s.labels_c, "ji");
        assert!(s.case_id().starts_with("ij-ik-kj@"));
    }

    #[test]
    fn grouped_orders_all_group_first_combinations() {
        // A rank-2 case has one base grouped order and seven others.
        let c = corpus().into_iter().find(|c| c.name == "ij-ik-kj").unwrap();
        let vs = variants(&c, Permute::Grouped);
        assert_eq!(vs.len(), 8, "the base plus seven grouped combinations");
        // A rank-4 case whose base is not grouped has all eight in addition.
        let c = corpus()
            .into_iter()
            .find(|c| c.name == "ijkl-imjn-lnkm")
            .unwrap();
        assert_eq!(variants(&c, Permute::Grouped).len(), 9);
        // The canonical order is the A=m,k; B=k,n; C=m,n one.
        let canonical = variants(&c, Permute::Canonical);
        let s = size_variant(&c, 8.0 * 1024.0 * 1024.0, Stress::None, &canonical[1]);
        assert_eq!(s.labels_a, "ijmn");
        assert_eq!(s.labels_b, "nmlk");
        assert_eq!(s.labels_c, "ijkl");
    }

    #[test]
    fn interleaved_isolates_one_operand_on_a_rank_two_case() {
        // For rank-2 operands the rotation is the transpose, so the family is
        // the "which operand is transposed" dimension the reverse family
        // cannot isolate: A-only, B-only, C-only and all three.
        let c = corpus().into_iter().find(|c| c.name == "ij-ik-kj").unwrap();
        let vs = variants(&c, Permute::Interleaved);
        assert_eq!(vs.len(), 5, "the base plus four rotations");
        let tags: Vec<String> = vs.iter().map(|o| o.tag(&c)).collect();
        assert!(tags.contains(&"A=ik;B=kj;C=ji".to_string()), "{tags:?}");
        assert!(tags.contains(&"A=ik;B=jk;C=ij".to_string()), "{tags:?}");
        assert!(tags.contains(&"A=ki;B=kj;C=ij".to_string()), "{tags:?}");
        assert!(tags.contains(&"A=ki;B=jk;C=ji".to_string()), "{tags:?}");
    }

    #[test]
    fn layout_tags_are_single_cli_values() {
        // `--family` is a comma-separated list; a tag that carried a comma
        // would be split into three ids and could never name a variant.
        for c in corpus() {
            for order in variants(&c, Permute::All) {
                let tag = order.tag(&c);
                assert!(!tag.contains(','), "{} {tag}", c.name);
                assert!(!tag.contains(' '), "{} {tag}", c.name);
            }
        }
    }

    #[test]
    fn padded_pads_the_variants_first_axis() {
        let c = corpus()
            .into_iter()
            .find(|c| c.name == "ijkl-imjn-lnkm")
            .unwrap();
        let orders = variants(&c, Permute::Reverse);
        let s = size_variant(&c, 8.0 * 1024.0 * 1024.0, Stress::Padded, &orders[1]);
        // Column-major over the permuted extents, leading axis padded by one.
        assert_eq!(s.lc.strides()[0], 1);
        assert_eq!(s.lc.strides()[1], s.lc.extents()[0] + 1);
    }
}
