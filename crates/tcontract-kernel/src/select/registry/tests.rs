use super::*;

// The error path lists only the enabled dtypes' families: an unknown id is
// `UnknownId` in every feature set, including one with no dtype at all.
#[test]
fn unknown_id_in_every_feature_set() {
    assert!(matches!(
        Registry::select::<f64>("no-such-id", CpuFeatures::NONE),
        Err(SelectError::UnknownId { .. })
    ));
    assert!(matches!(
        Registry::select::<f32>("no-such-id", CpuFeatures::NONE),
        Err(SelectError::UnknownId { .. })
    ));
}

// A built f64 family asked for as f32 is still a dtype mismatch when both
// real dtypes are built.
#[cfg(all(feature = "dtype-f32", feature = "dtype-f64"))]
#[test]
fn built_family_of_another_dtype_is_a_mismatch() {
    let id = list_kernels::<f64>()
        .first()
        .expect("dtype-f64 builds at least one f64 family")
        .id;
    assert!(matches!(
        Registry::select::<f32>(id, CpuFeatures::NONE),
        Err(SelectError::DtypeMismatch { dtype: "f32", .. })
    ));
}
