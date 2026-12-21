//! The fused loop of #186 against `mul` followed by `reduce_sum`.
//!
//! The reference is two independent routes of this crate: an all-batch
//! elementwise plan writes the product `A[h, k] * B[h, k]` into a compact
//! temporary, and `unary::add` sums its contracted axis. The fused step has to
//! agree with that pair, for f64 and f32, over contiguous, transposed, padded
//! and negatively strided layouts, odd extents and `k` in `{0, 1}`, and under
//! every lane split.

use super::super::{plan as inner_product_plan, Split, Write};
use crate::api::{CSpec, Labels, LayoutSpec, OperandSpec, Problem, Scalar};
use crate::unary::{add, Unary};
use crate::{Algorithm, Plan, PlanConfig};
use strided_view::{StridedView, StridedViewMut};
use tcontract_exec::{Exec, Pool};

/// The real dtypes the tests run on.
trait Real: Scalar + Into<f64> + core::fmt::Debug {
    const EPS: f64;
    fn of(x: f64) -> Self;
}

impl Real for f64 {
    const EPS: f64 = f64::EPSILON;
    fn of(x: f64) -> Self {
        x
    }
}

impl Real for f32 {
    const EPS: f64 = f32::EPSILON as f64;
    fn of(x: f64) -> Self {
        x as f32
    }
}

/// A shared four-worker pool.
fn pool() -> &'static Pool<'static> {
    static TP: std::sync::OnceLock<threadteam::Pool> = std::sync::OnceLock::new();
    static POOL: std::sync::OnceLock<Pool<'static>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let tp = TP.get_or_init(|| threadteam::Pool::builder().threads(4).build().unwrap());
        Pool::borrow(tp)
    })
}

/// One operand layout of a logical `[h, k]` tensor: strides, the offset of
/// logical index zero in its buffer, and the buffer length.
#[derive(Clone, Copy, Debug)]
struct Lay {
    sh: isize,
    sk: isize,
    off: usize,
    len: usize,
}

/// The layouts under test, by name.
const LAYOUTS: [&str; 5] = [
    // `pi`: column-major, the batch axis contiguous.
    "pi",    // `ip`: transposed, the contracted axis contiguous.
    "ip",    // Both axes strided, with padding between columns.
    "pad",   // The batch axis reversed.
    "rev_h", // The contracted axis reversed, the batch axis contiguous.
    "rev_k",
];

fn lay(kind: &str, h: usize, k: usize) -> Lay {
    let (sh, sk): (isize, isize) = match kind {
        "pi" => (1, h.max(1) as isize),
        "ip" => (k.max(1) as isize, 1),
        "pad" => (2, 2 * h.max(1) as isize + 3),
        "rev_h" => (-1, h.max(1) as isize),
        "rev_k" => (1, -(h.max(1) as isize)),
        _ => unreachable!(),
    };
    let reach = |n: usize, s: isize| n.saturating_sub(1) * s.unsigned_abs();
    let neg = |n: usize, s: isize| if s < 0 { reach(n, s) } else { 0 };
    Lay {
        sh,
        sk,
        off: neg(h, sh) + neg(k, sk),
        len: reach(h, sh) + reach(k, sk) + 1,
    }
}

/// Deterministic values, distinct per operand and per memory slot.
fn fill<T: Real>(len: usize, salt: usize) -> Vec<T> {
    (0..len)
        .map(|i| T::of((((i * 37 + salt * 101 + 13) % 251) as f64 / 251.0) - 0.5))
        .collect()
}

fn view<'a, T: Real>(buf: &'a [T], l: Lay, h: usize, k: usize) -> StridedView<'a, T> {
    StridedView::new(buf, &[h, k], &[l.sh, l.sk], l.off as isize).unwrap()
}

/// `mul` then `reduce_sum`: the elementwise product into a compact temporary,
/// then the unary sum over the contracted axis.
fn mul_then_reduce<T: Real>(a: (&[T], Lay), b: (&[T], Lay), h: usize, k: usize) -> Vec<T> {
    let (av, bv) = (view(a.0, a.1, h, k), view(b.0, b.1, h, k));
    let mut prod = vec![T::of(0.0); h * k];
    let mul = Plan::<T>::from_problem(
        Problem::from_labels(
            T::STORAGE,
            OperandSpec::new(
                LayoutSpec::new(&[h, k], &[a.1.sh, a.1.sk], a.1.off as isize).unwrap(),
            ),
            OperandSpec::new(
                LayoutSpec::new(&[h, k], &[b.1.sh, b.1.sk], b.1.off as isize).unwrap(),
            ),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&[h, k], &[1, h.max(1) as isize], 0).unwrap()),
            &Labels::new(&[0, 1], &[0, 1], &[0, 1]),
        )
        .unwrap(),
        &PlanConfig::default(),
    )
    .unwrap();
    {
        let mut pv = StridedViewMut::new(&mut prod, &[h, k], &[1, h.max(1) as isize], 0).unwrap();
        mul.execute_into(&mut Exec::serial(), T::of(1.0), &av, &bv, &mut pv)
            .unwrap();
    }
    let mut out = vec![T::of(0.0); h];
    let pv = StridedView::new(&prod, &[h, k], &[1, h.max(1) as isize], 0).unwrap();
    let mut ov = StridedViewMut::new(&mut out, &[h], &[1], 0).unwrap();
    add(
        &mut Exec::serial(),
        &Unary::new(&[0, 1], &[0]),
        T::of(1.0),
        &pv,
        T::of(0.0),
        &mut ov,
    )
    .unwrap();
    out
}

/// The reordering bound of a `k`-term sum, `(k + 1) * eps * sum|a b|`, per
/// item (one extra `eps` for `alpha`).
fn bounds<T: Real>(a: (&[T], Lay), b: (&[T], Lay), h: usize, k: usize) -> Vec<f64> {
    (0..h)
        .map(|i| {
            let mut m = 0.0f64;
            for kk in 0..k {
                let ia = a.1.off as isize + i as isize * a.1.sh + kk as isize * a.1.sk;
                let ib = b.1.off as isize + i as isize * b.1.sh + kk as isize * b.1.sk;
                let x: f64 = a.0[ia as usize].into();
                let y: f64 = b.0[ib as usize].into();
                m += (x * y).abs();
            }
            (k as f64 + 2.0) * T::EPS * m + f64::MIN_POSITIVE
        })
        .collect()
}

fn assert_close<T: Real>(got: &[T], want: &[T], bound: &[f64], what: &str) {
    for i in 0..want.len() {
        let (g, w): (f64, f64) = (got[i].into(), want[i].into());
        assert!(
            (g - w).abs() <= bound[i],
            "{what} item {i}: {g} against {w}, bound {:e}",
            bound[i]
        );
    }
}

const HS: [usize; 7] = [1, 2, 3, 17, 64, 65, 130];
const KS: [usize; 7] = [0, 1, 2, 4, 7, 63, 129];

/// The fused step through `Plan::execute_into`, serial and on a four-thread
/// context, agrees with `mul` + `reduce_sum` for every layout pair.
fn agrees_with_mul_then_reduce<T: Real>() {
    for &h in &HS {
        for &k in &KS {
            for la in LAYOUTS {
                for lb in LAYOUTS {
                    let (ya, yb) = (lay(la, h, k), lay(lb, h, k));
                    let a: Vec<T> = fill(ya.len, 1);
                    let b: Vec<T> = fill(yb.len, 2);
                    let want = mul_then_reduce((&a, ya), (&b, yb), h, k);
                    let bound = bounds((&a, ya), (&b, yb), h, k);
                    let p = Problem::from_labels(
                        T::STORAGE,
                        OperandSpec::new(
                            LayoutSpec::new(&[h, k], &[ya.sh, ya.sk], ya.off as isize).unwrap(),
                        ),
                        OperandSpec::new(
                            LayoutSpec::new(&[h, k], &[yb.sh, yb.sk], yb.off as isize).unwrap(),
                        ),
                        CSpec::Absent,
                        OperandSpec::new(LayoutSpec::new(&[h], &[1], 0).unwrap()),
                        &Labels::new(&[0, 1], &[0, 1], &[0]),
                    )
                    .unwrap();
                    let plan = Plan::<T>::from_problem(p, &PlanConfig::default()).unwrap();
                    // An empty contracted axis is not a dot product: it keeps
                    // its existing route, and the comparison still holds.
                    if k > 0 {
                        assert_eq!(
                            plan.report().algorithm,
                            Algorithm::InnerProduct,
                            "{la},{lb} h={h} k={k}"
                        );
                    }
                    let (av, bv) = (view(&a, ya, h, k), view(&b, yb, h, k));
                    for threads in [1usize, 4] {
                        let mut got = vec![T::of(f64::NAN); h];
                        let mut dv = StridedViewMut::new(&mut got, &[h], &[1], 0).unwrap();
                        let mut exec = if threads == 1 {
                            Exec::serial()
                        } else {
                            Exec::new(pool(), threads).unwrap()
                        };
                        plan.execute_into(&mut exec, T::of(1.0), &av, &bv, &mut dv)
                            .unwrap();
                        let what = format!("{la},{lb} h={h} k={k} {threads}T");
                        assert_close(&got, &want, &bound, &what);
                    }
                }
            }
        }
    }
}

#[test]
fn f64_agrees_with_mul_then_reduce() {
    agrees_with_mul_then_reduce::<f64>();
}

#[test]
fn f32_agrees_with_mul_then_reduce() {
    agrees_with_mul_then_reduce::<f32>();
}

/// The split is a function of the traversal, the extents and the width only.
#[test]
fn the_split_follows_traversal_extents_and_width() {
    let ip = |kind: &str, h: usize, k: usize| {
        let y = lay(kind, h, k);
        let p = Problem::from_labels(
            crate::api::DType::F64,
            OperandSpec::new(LayoutSpec::new(&[h, k], &[y.sh, y.sk], y.off as isize).unwrap()),
            OperandSpec::new(LayoutSpec::new(&[h, k], &[y.sh, y.sk], y.off as isize).unwrap()),
            CSpec::Absent,
            OperandSpec::new(LayoutSpec::new(&[h], &[1], 0).unwrap()),
            &Labels::new(&[0, 1], &[0, 1], &[0]),
        )
        .unwrap();
        inner_product_plan(&p).unwrap()
    };
    // One lane is serial whatever the shape.
    assert_eq!(ip("pi", 4096, 4096).split(1), Split::Serial);
    // Batch-inner: item ranges are whole blocks; below one block per lane the
    // contracted axis is split.
    let pi = ip("pi", 1024, 4);
    assert!(pi.h_inner);
    assert_eq!(
        pi.split(8),
        Split::Items {
            lanes: 8,
            chunk: 128
        }
    );
    assert_eq!(
        pi.split(3),
        Split::Items {
            lanes: 3,
            chunk: 384
        }
    );
    assert_eq!(
        ip("pi", 8, 131072).split(8),
        Split::Contracted {
            lanes: 8,
            chunk: 16384
        }
    );
    assert_eq!(
        ip("pi", 64, 1024).split(8),
        Split::Contracted {
            lanes: 8,
            chunk: 128
        }
    );
    // Contracted-inner: one item per lane is enough.
    let kc = ip("ip", 8, 131072);
    assert!(!kc.h_inner);
    assert_eq!(kc.split(8), Split::Items { lanes: 8, chunk: 1 });
    assert_eq!(
        ip("ip", 1024, 4).split(8),
        Split::Items {
            lanes: 8,
            chunk: 128
        }
    );
    assert_eq!(
        ip("ip", 3, 2).split(8),
        Split::Contracted { lanes: 2, chunk: 1 }
    );
    // A single dot of length one has nothing to split.
    assert_eq!(ip("ip", 1, 1).split(8), Split::Serial);
}

/// Every split at every width, under both write contracts, agrees with `mul` +
/// `reduce_sum`; the accumulation adds to what the destination held.
fn every_split_agrees<T: Real>() {
    for (h, k) in [
        (1usize, 9usize),
        (3, 2),
        (8, 300),
        (65, 33),
        (130, 5),
        (200, 1),
    ] {
        for la in LAYOUTS {
            for lb in ["pi", "ip", "rev_k"] {
                let (ya, yb) = (lay(la, h, k), lay(lb, h, k));
                let a: Vec<T> = fill(ya.len, 3);
                let b: Vec<T> = fill(yb.len, 4);
                let want = mul_then_reduce((&a, ya), (&b, yb), h, k);
                let bound = bounds((&a, ya), (&b, yb), h, k);
                let p = Problem::from_labels(
                    T::STORAGE,
                    OperandSpec::new(
                        LayoutSpec::new(&[h, k], &[ya.sh, ya.sk], ya.off as isize).unwrap(),
                    ),
                    OperandSpec::new(
                        LayoutSpec::new(&[h, k], &[yb.sh, yb.sk], yb.off as isize).unwrap(),
                    ),
                    CSpec::Absent,
                    OperandSpec::new(LayoutSpec::new(&[h], &[1], 0).unwrap()),
                    &Labels::new(&[0, 1], &[0, 1], &[0]),
                )
                .unwrap();
                let ip = inner_product_plan(&p).unwrap();
                for width in [1usize, 2, 3, 4, 8] {
                    for write in [Write::Overwrite, Write::Accumulate] {
                        let start = T::of(0.75);
                        let mut got = vec![start; h];
                        let mut exec = Exec::new(pool(), 4).unwrap();
                        // SAFETY: the origins are logical index zero of the
                        // validated layouts; `got` is compact and exclusive.
                        unsafe {
                            ip.run_width_for_test(
                                &mut exec,
                                width,
                                T::of(1.0),
                                a.as_ptr().add(ya.off),
                                b.as_ptr().add(yb.off),
                                got.as_mut_ptr(),
                                write,
                            )
                        }
                        .unwrap();
                        let shifted: Vec<T> = match write {
                            Write::Overwrite => want.clone(),
                            Write::Accumulate => want.iter().map(|&w| w + start).collect(),
                        };
                        let what = format!(
                            "{la},{lb} h={h} k={k} width={width} {write:?} {:?}",
                            ip.split(width)
                        );
                        // The accumulation rounds once more, at the start value.
                        let bound: Vec<f64> = bound.iter().map(|b| b + 2.0 * T::EPS).collect();
                        assert_close(&got, &shifted, &bound, &what);
                    }
                }
            }
        }
    }
}

#[test]
fn f64_every_split_agrees() {
    every_split_agrees::<f64>();
}

#[test]
fn f32_every_split_agrees() {
    every_split_agrees::<f32>();
}
