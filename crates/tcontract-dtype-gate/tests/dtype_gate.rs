//! A dtype whose feature is off declines the elementwise pass with a typed
//! `Unsupported`; with the feature on the same call computes. Meaningful in the
//! reduced-feature CI lane (`--no-default-features --features …`); in a default
//! build it asserts the enabled side. `dtype-c32` alone must still serve f32
//! (and `dtype-c64` f64): the feature implication mirrors `tcontract-kernel`'s.
use num_complex::Complex;
use strided_view::{StridedView, StridedViewMut};
use tcontract_exec::Exec;

macro_rules! gate_test {
    ($name:ident, $t:ty, $feat:literal, $one:expr, $two:expr) => {
        #[test]
        fn $name() {
            let a: [$t; 2] = [$one, $one];
            let mut c: [$t; 2] = [$one, $one];
            let av = StridedView::new(&a, &[2], &[1], 0).unwrap();
            let mut cv = StridedViewMut::new(&mut c, &[2], &[1], 0).unwrap();
            // `beta != 0` takes the elementwise hook.
            let r = tcontract::add(&mut Exec::serial(), $one, &av, $one, &mut cv);
            if cfg!(feature = $feat) {
                r.unwrap();
                assert_eq!(c, [$two, $two]);
            } else {
                let e = r.unwrap_err();
                assert!(e.is_unsupported(), "{e:?}");
                assert!(e.to_string().contains($feat), "{e}");
                // Declined before anything was written.
                assert_eq!(c, [$one, $one]);
            }
            // `add(beta = 0)` and `permute` never reach the hook: they work
            // for every dtype whatever the features.
            let mut c0: [$t; 2] = [$two, $two];
            let mut cv0 = StridedViewMut::new(&mut c0, &[2], &[1], 0).unwrap();
            let zero = $one - $one;
            tcontract::add(&mut Exec::serial(), $one, &av, zero, &mut cv0).unwrap();
            assert_eq!(c0, [$one, $one]);
            let mut cp: [$t; 2] = [$two, $two];
            let mut cvp = StridedViewMut::new(&mut cp, &[2], &[1], 0).unwrap();
            tcontract::permute(&mut Exec::serial(), &av, &[0], &mut cvp).unwrap();
            assert_eq!(cp, [$one, $one]);
        }
    };
}

gate_test!(f32_follows_feature, f32, "dtype-f32", 1.0, 2.0);
gate_test!(f64_follows_feature, f64, "dtype-f64", 1.0, 2.0);
gate_test!(
    c32_follows_feature,
    Complex<f32>,
    "dtype-c32",
    Complex::new(1.0, 0.0),
    Complex::new(2.0, 0.0)
);
gate_test!(
    c64_follows_feature,
    Complex<f64>,
    "dtype-c64",
    Complex::new(1.0, 0.0),
    Complex::new(2.0, 0.0)
);
