//! Shared tensor and layout types for the manifest-driven ZQCBench corpus.
//!
//! The active corpus is the compiled-in seed corpus
//! (`benchmarks/src/seed/static_corpus.rs`): 55 tier-1 rows and 15 tier-2
//! rows. No fixed family list or second static case set lives here.

// INVARIANT: compile-only: every caller is a fixed-corpus driver this binary never runs
// (`tcbench/engines/run.rs:49`, `tcbench/engines/verify.rs:32`); zqcbench compiles them by path
// and cannot drop a submodule, so the shells stay until the shared engines are split.
#![allow(dead_code)]

pub use crate::layout::Permute;
use crate::layout::{CaseAxes, DeclaredCase, LayoutOrder};
use tcontract_bench::seed::manifest::{Equation, Gemm};

/// Which orbital-count convention a case declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Spatial,
    Spinor,
}

#[derive(Clone, Copy, Debug)]
pub struct Extents {
    pub o: i64,
    pub v: i64,
    pub k: f64,
}

impl Extents {
    pub fn ao(&self, family: Family) -> i64 {
        match family {
            Family::Spatial => self.o + self.v,
            Family::Spinor => (self.o + self.v) / 2,
        }
    }

    pub fn nso(&self, family: Family) -> i64 {
        2 * self.ao(family)
    }

    pub fn naux(&self, family: Family) -> i64 {
        (self.k * self.ao(family) as f64).round() as i64
    }
}

/// Index domain of one einsum letter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dom {
    O,
    V,
    Naux,
    Ao,
    Nso,
}

macro_rules! doms {
    ($($ch:literal : $d:ident),* $(,)?) => {
        &[$(($ch, Dom::$d)),*]
    };
}

#[derive(Clone, Debug)]
pub struct Layout {
    extents: Vec<i64>,
    strides: Vec<i64>,
}

impl Layout {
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

    /// Row-major: the last axis is contiguous.
    pub fn row_major(extents: &[i64]) -> Self {
        Self::in_order(extents, &(0..extents.len()).collect::<Vec<_>>())
    }

    /// The logical axes in `order`, slowest first in memory.
    pub fn in_order(extents: &[i64], order: &[usize]) -> Self {
        let mut strides = vec![0i64; extents.len()];
        let mut acc = 1i64;
        for &axis in order.iter().rev() {
            strides[axis] = acc;
            acc *= extents[axis].max(1);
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

#[derive(Clone, Debug)]
pub struct Case {
    pub name: &'static str,
    pub group: &'static str,
    pub c: &'static str,
    pub a: &'static str,
    pub b: &'static str,
    pub extents: &'static Extents,
    pub family: Family,
    pub doms: &'static [(char, Dom)],
}

impl CaseAxes for Case {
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

#[derive(Clone, Debug)]
pub struct Sized {
    pub case: Case,
    pub layout: Option<String>,
    /// Operand labels in their actual storage-axis order, read by the shared
    /// TBLIS baseline's `Operand::new`. The default physical store is row-major;
    /// an L2 layout control permutes these labels with the corresponding extents
    /// and strides. The plan engine reads the same `idx_*` and `la`/`lb`/`lc`.
    #[cfg(feature = "tblis")]
    pub labels_a: String,
    #[cfg(feature = "tblis")]
    pub labels_b: String,
    #[cfg(feature = "tblis")]
    pub labels_c: String,
    pub labels: Vec<char>,
    pub extents: Vec<i64>,
    pub la: Layout,
    pub lb: Layout,
    pub lc: Layout,
    pub idx_a: Vec<i64>,
    pub idx_b: Vec<i64>,
    pub idx_c: Vec<i64>,
}

impl Sized {
    /// The base variant's id is the bare case name; this corpus declares no
    /// layout variants, so there is no tag to append.
    pub fn case_id(&self) -> String {
        self.case.name.to_string()
    }

    /// The base order's table name.
    pub fn layout_name(&self) -> &str {
        self.layout.as_deref().unwrap_or("base")
    }

    pub fn macs(&self) -> u64 {
        self.extents.iter().map(|&e| e as u64).product()
    }

    pub fn elems_a(&self) -> usize {
        self.la.storage_len() as usize
    }

    pub fn elems_b(&self) -> usize {
        self.lb.storage_len() as usize
    }

    pub fn elems_c(&self) -> usize {
        self.lc.storage_len() as usize
    }

    /// The GEMM sides by the labels' roles: the one derivation
    /// ([`tcontract_bench::seed::manifest::Gemm::of`]).
    pub fn gemm(&self) -> Gemm {
        let labels: Vec<(char, u64)> = self
            .labels
            .iter()
            .copied()
            .zip(self.extents.iter().map(|&e| e as u64))
            .collect();
        Gemm::of(
            &Equation {
                a: self.case.a,
                b: self.case.b,
                c: self.case.c,
            },
            &labels,
        )
        .expect("a planned call's extents fit")
    }

    pub fn mnk(&self) -> (u64, u64, u64) {
        let gemm = self.gemm();
        (gemm.m, gemm.n, gemm.k)
    }
}

/// The manifest, not this function, owns the active case set.
pub fn corpus() -> Vec<Case> {
    Vec::new()
}

/// One declared cell: this corpus declares the base order only.
pub type Declared = DeclaredCase<Case>;

/// The base order of every case, in corpus order.
pub fn declared_cases(_mode: Permute) -> Vec<Declared> {
    corpus()
        .into_iter()
        .map(|case| {
            let order = LayoutOrder::base(&case);
            Declared::new(case, order)
        })
        .collect()
}

/// The base order only; the manifest-driven corpus exposes no layout knob.
pub fn variants(case: &Case, _mode: Permute) -> Vec<LayoutOrder> {
    vec![LayoutOrder::base(case)]
}

/// The base layout; the manifest-driven corpus declares no axis-order families.
pub fn size_variant(case: &Case, tensor_bytes: f64, stress: Stress, order: &LayoutOrder) -> Sized {
    assert!(
        order.is_base(case),
        "the manifest-driven corpus declares the base order only"
    );
    size_case_stressed(case, tensor_bytes, stress)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Stress {
    #[default]
    None,
}

impl Stress {
    pub fn name(self) -> &'static str {
        "none"
    }
}

/// The known-value fixture used by the shared correctness code.
fn known_value_fixture() -> Sized {
    let case = Case {
        name: "known-value",
        group: "known-value",
        c: "ij",
        a: "ik",
        b: "kj",
        extents: &KNOWN_VALUE_EXTENTS,
        family: Family::Spatial,
        doms: doms!['i': O, 'j': V, 'k': O],
    };
    size_case_stressed(&case, 0.0, Stress::None)
}

static KNOWN_VALUE_EXTENTS: Extents = Extents { o: 2, v: 3, k: 1.0 };

/// Build a sized case from its declared domains.
pub fn size_case(case: &Case, tensor_bytes: f64) -> Sized {
    if tensor_bytes > 0.0 {
        known_value_fixture()
    } else {
        size_case_stressed(case, tensor_bytes, Stress::None)
    }
}

pub fn size_case_stressed(case: &Case, tensor_bytes: f64, stress: Stress) -> Sized {
    let _ = tensor_bytes;
    let Stress::None = stress;
    let domain = |ch: char| {
        case.doms
            .iter()
            .find_map(|&(c, d)| (c == ch).then_some(d))
            .unwrap_or_else(|| panic!("unknown QC index {ch} in {}", case.name))
    };
    let extent = |ch: char| {
        let e = case.extents;
        match domain(ch) {
            Dom::O => e.o,
            Dom::V => e.v,
            Dom::Naux => e.naux(case.family),
            Dom::Ao => e.ao(case.family),
            Dom::Nso => e.nso(case.family),
        }
    };
    let mut labels = Vec::new();
    for indices in [case.c, case.a, case.b] {
        for ch in indices.chars() {
            if !labels.contains(&ch) {
                labels.push(ch);
            }
        }
    }
    let extents: Vec<i64> = labels.iter().map(|&ch| extent(ch)).collect();
    let shape = |indices: &str| -> Vec<i64> { indices.chars().map(extent).collect() };
    let idx = |indices: &str| -> Vec<i64> { indices.chars().map(|ch| ch as i64).collect() };
    Sized {
        case: case.clone(),
        layout: None,
        #[cfg(feature = "tblis")]
        labels_a: case.a.to_string(),
        #[cfg(feature = "tblis")]
        labels_b: case.b.to_string(),
        #[cfg(feature = "tblis")]
        labels_c: case.c.to_string(),
        labels,
        extents,
        la: Layout::col_major(&shape(case.a)),
        lb: Layout::col_major(&shape(case.b)),
        lc: Layout::col_major(&shape(case.c)),
        idx_a: idx(case.a),
        idx_b: idx(case.b),
        idx_c: idx(case.c),
    }
}

#[cfg(test)]
mod tests;
