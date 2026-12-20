use super::*;
use crate::seed::sha256::{hex, Sha256};

/// The vectors Random123 publishes (`tests/kat_vectors`): `(counter, key,
/// output)`.
const PUBLISHED: [([u64; 4], [u64; 2], [u64; 4]); 2] = [
    (
        [0, 0, 0, 0],
        [0, 0],
        [
            0x16554D9ECA36314C,
            0xDB20FE9D672D0FDC,
            0xD7E772CEE186176B,
            0x7E68B68AEC7BA23B,
        ],
    ),
    (
        [u64::MAX; 4],
        [u64::MAX; 2],
        [
            0x87B092C3013FE90B,
            0x438C3C67BE8D0224,
            0x9CC7D7C69CD777B6,
            0xA09CAEBF594F0BA0,
        ],
    ),
];

/// Philox with the key advanced before the first round too: the one other
/// schedule a reader might take from the paper.  The published vectors tell
/// the two apart.
fn bumping_first(counter: [u64; 4], key: Key) -> Words {
    let (m0, m1) = multipliers();
    let (w0, w1) = weyl();
    let (mut k0, mut k1) = (key.0[0], key.0[1]);
    let [mut c0, mut c1, mut c2, mut c3] = counter;
    for _ in 0..rounds() {
        k0 = k0.wrapping_add(w0);
        k1 = k1.wrapping_add(w1);
        let p0 = u128::from(c0) * u128::from(m0);
        let p1 = u128::from(c2) * u128::from(m1);
        [c0, c1, c2, c3] = [
            (p1 >> 64) as u64 ^ c1 ^ k0,
            p1 as u64,
            (p0 >> 64) as u64 ^ c3 ^ k1,
            p0 as u64,
        ];
    }
    Words([c0, c1, c2, c3])
}

#[test]
fn the_published_vectors() {
    for (counter, key, output) in PUBLISHED {
        assert_eq!(philox(counter, Key(key)), Words(output));
        assert_ne!(bumping_first(counter, Key(key)), Words(output));
    }
}

#[test]
fn the_parameters_resolved_once_reproduce_the_published_vectors() {
    // The generation path takes `Parameters` once per range and calls them
    // in its element loop; the wrapper `philox` resolves the contract per
    // call.  Both are the definition the oracle publishes.
    let parameters = Parameters::of_contract();
    for (counter, key, output) in PUBLISHED {
        assert_eq!(parameters.philox(counter, Key(key)), Words(output));
    }
    let key = Key([0x9E37_79B9_7F4A_7C15, 0xBB67_AE85_84CA_A73B]);
    for (j, attempt) in [(0u64, 0u32), (12345, 0), (7, 3), (u64::MAX, 1)] {
        assert_eq!(parameters.words(key, j, attempt), words(key, j, attempt));
    }
}

#[test]
fn the_constants_are_random123_1_14_0() {
    // The contract the implementation reads states the published constants.
    assert_eq!(multipliers(), (0xD2E7470EE14C6C93, 0xCA5A826395121157));
    assert_eq!(weyl(), (0x9E3779B97F4A7C15, 0xBB67AE8584CAA73B));
    assert_eq!(rounds(), 10);
    assert_eq!(stream_label(), "zqcbench-seed/1");
}

/// `(base seed, tensor id, key, SHA-256 of the label)` as the normative
/// package's `tensor_key` and Python's `hashlib` give them.  The labels are
/// 18 to 66 bytes: one block, two, and either side of the padding boundary.
const KEYS: [(u64, &str, [u64; 2], &str); 10] = [
    (
        20261128,
        "x",
        [0x2b0b1aaf70454322, 0xba7dfdacbbc3ba9a],
        "22434570af1a0b2b9abac3bbacfd7dba672d7f63f05db12c4720b28abc876777",
    ),
    (
        20261128,
        "golden:wide_c",
        [0x601a5cc81c609ab2, 0xe4f135d77a1b0623],
        "b29a601cc85c1a6023061b7ad735f1e4780b1541be947cfdb47fcfabe6a0cee4",
    ),
    (
        20261128,
        "periodic:p_iu@k0",
        [0x8836aca002d2cf6e, 0xc708f0638ed48306],
        "6ecfd202a0ac36880683d48e63f008c7dadbb0322dac61d737cfe76ab87cac4b",
    ),
    (
        0,
        "a@k0",
        [0xdbf196d4840d9201, 0xe179f123af87e8dc],
        "01920d84d496f1dbdce887af23f179e1ae071a474480612313b0f71f7fce8c43",
    ),
    (
        18446744073709551615,
        "q",
        [0x9fd101a8299abe40, 0x0d8853cd6cce32aa],
        "40be9a29a801d19faa32ce6ccd53880dbd1fe65e9c8e66db6ea0506d1c4903ef",
    ),
    (
        7,
        "",
        [0x0f6bf8414095c2de, 0x42699f64eebf262e],
        "dec2954041f86b0f2e26bfee649f6942f736a0a9e731ee94cbb336755e300848",
    ),
    (
        20261128,
        "periodic:ccsd.eris_vovv@call026",
        [0x426c072c7608a1df, 0x6eeb3f47e6492b51],
        "dfa108762c076c42512b49e6473feb6e38cf70795fb7cd903cda58ae83bddf1e",
    ),
    (
        20261128,
        "pbc_rccsd_t_corpus/tau.t1_outer@call026",
        [0x99f636e51b386980, 0x787da1c353c4ea26],
        "8069381be536f69926eac453c3a17d780ab56c860555bb952d42c7584e172c8b",
    ),
    (
        20261128,
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        [0xda78bf3ab1cef5e9, 0x0454b5b7969201a9],
        "e9f5ceb13abf78daa9019296b7b554041447d85109b23382b8c75696c6923ff1",
    ),
    (
        20261128,
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        [0x943f18349565fc51, 0xc02bfcbbea330a88],
        "51fc659534183f94880a33eabbfc2bc0e242d8d1458c39707d990a665ce20f7a",
    ),
];

#[test]
fn tensor_keys_match_the_package() {
    for (base, id, key, digest) in KEYS {
        assert_eq!(tensor_key(base, id), Key(key), "{base}|{id}");
        assert_eq!(
            crate::seed::sha256::hex(&sha256(
                format!("{}|{base}|{id}", stream_label()).as_bytes()
            )),
            digest,
            "{base}|{id}"
        );
    }
}

/// The four `(base seed, tensor id)` the sampled ranges are drawn under: the
/// default seed with a golden tensor, 0 with no id, the largest seed with a
/// manifest tensor, and a one-digit seed with a one-letter id.  They are the
/// groups the package's own `check_philox_definition` samples.
const GROUPS: [(u64, &str); 4] = [
    (20261128, "golden:wide"),
    (0, ""),
    (18446744073709551615, "periodic:c_occ@k26"),
    (7, "x"),
];

/// The seven `(start, attempt)` every group is sampled at: index 0, an
/// interior index, the wrap at 2**64 (at the first attempt and at a redraw),
/// 2**63 and 2**32.
const DRAWS: [(u64, u32); 7] = [
    (0, 0),
    (7, 0),
    (5, 3),
    (18446744073709551613, 0),
    (18446744073709551613, 6),
    (9223372036854775808, 1),
    (4294967296, 2),
];

/// The indices of every range: `start .. start + INDICES`, wrapping at 2**64.
const INDICES: usize = 5;

/// `DIGESTS[group][draw]`: the SHA-256 of the words of the range, the four
/// `u64` words of each of its indices in turn, each little-endian, as the
/// normative package's `rng.words_at` and Python's `hashlib` give them.
/// `benchmarks/scripts/zqcbench_oracle_digests.py` computes them and, with
/// `--check`, recomputes them against this table: no word of the package is
/// transcribed here.
const DIGESTS: [[&str; 7]; 4] = [
    [
        "5d59510f6fe7cff74d011ee5ad5062d53eb99fe9240f4827a43d8e300a561401",
        "8b9d011ea1a25227e223e2fee94a371d8a2aa0bd5aeb89a21c263738c14c4199",
        "7985a62ba897706735bba6c7edcbc3661c48f7877e1d7695f08d268bac02f649",
        "a95175aeb0fc137386aeddbee1c71b876b9e112f7704979890ff8a5ec648fb77",
        "33bbcd7b5629e36c694bf039e4788849cda00add0d458ea629a17e1a1bc2eba4",
        "96a5070d3ee5b22b154984cbf40861ab14d3863ba939826cd4f16a828c71d0aa",
        "389f973f86ac6d775a012531a80833d40419794aed996fb3afd8cade9c122618",
    ],
    [
        "6cc8cdceb889bcefe196025185341e1ad3ffb8b87f2769f6bae5e6789c3751d6",
        "75de80e2313fe02e29755634d6b1dbfa136754cf254d134d7501df704bc83e09",
        "c993312ff9f14e1e16f9565cfa13b184f0a8ab816c865fbc5c4979fcba29fb1a",
        "aeca3a7be7b035c8a80fbc279baebb260ea59a8469814e5cb745b30844c797da",
        "35bf0f27e25e017bd8b45b59a929ab17ccbc18582d93a637477dd4f21c58d177",
        "c5202b1d10f61564c5259cb01b80bea3d4d59cec2e63906b36d0263b5cd4dcaa",
        "e4de6431aa64703671b0b43edc62c70e44e25893b3ec6e057b98b81899cfb892",
    ],
    [
        "15aedd6937a1a2180e4605634d4428c1b0b7557d539217860c1cf4b090ec1efd",
        "7c4855cbab34bfdf70262053d0d1d737f49b77a944c5405bea273abd2c69d226",
        "574d7089c73962411df5e4bc33fee1491836c233f7db4d6d0abe5d073110ee35",
        "1ce764c32c3b109822462990fcdfcd84aea6430d22ececaab2393b98cff5ca92",
        "22d19ca0e4a39722151fc5510726a2543b6f82cdc0b65b46dd3d910f0f57081e",
        "f3908f6a2cd296b038ba8affbcdb02df46f8e8ba978a66f95b0ac83e5800ed31",
        "e881f35ba474d8c96e9cb0b9c5d9f344c30625ab746b4667bbae9f2223a6723c",
    ],
    [
        "74ce5c911672b04cecf8016f647a4b8d4f7bba2cfbd892159a74eacb6f884943",
        "82d8b5dc0197ac384b5150977199622104edcc7e9f814bf3ad93d122e261ac38",
        "fd2690b8e8814d26db863282974d3100038cea17977937b56edfc03791187e59",
        "0ed15d1723ed33ad3a367cf907b3d94ff749e0dfdb1d8d44f667a0a37b49c3bf",
        "43315256c910414fcc22d7aec136efb61f3dda41aea894e729a2843d16698afb",
        "01df83875bc7bee63a077a460d4fcf12b9007724f702a3515e078791d01c0593",
        "6b4f46b371b035fc974e8c8df4cbb469f33002fd351ff315e6310b25d2cd0770",
    ],
];

#[test]
fn sampled_ranges_match_the_package() {
    let parameters = Parameters::of_contract();
    let mut words = 0;
    for (group, (base, id)) in GROUPS.iter().enumerate() {
        let key = tensor_key(*base, id);
        for (draw, &(start, attempt)) in DRAWS.iter().enumerate() {
            let mut hash = Sha256::new();
            for i in 0..INDICES {
                let j = start.wrapping_add(i as u64);
                let drawn = super::words(key, j, attempt);
                assert_eq!(
                    parameters.words(key, j, attempt),
                    drawn,
                    "{base}|{id} j={j}"
                );
                for word in drawn.0 {
                    hash.update(&word.to_le_bytes());
                    words += 1;
                }
            }
            assert_eq!(
                hex(&hash.finish()),
                DIGESTS[group][draw],
                "{base}|{id} start={start} attempt={attempt}"
            );
        }
    }
    assert_eq!(words, 560);
}

/// The digests cover what the words they replace covered (the baseline
/// census): 28 ranges of 4 groups and 7 draws, 5 indices and 20 words each;
/// the wrap at 2**64 in 8 ranges, 2**63 and 2**32 in 4 each.
#[test]
fn the_digests_cover_every_sampled_range() {
    assert_eq!(GROUPS.len(), 4);
    assert_eq!(DRAWS.len(), 7);
    assert_eq!(DIGESTS.len(), GROUPS.len());
    assert!(DIGESTS.iter().flatten().all(|digest| digest.len() == 64));
    let mut identities = std::collections::BTreeSet::new();
    let (mut wrapping, mut at_2_63, mut at_2_32) = (0, 0, 0);
    for &(base, id) in &GROUPS {
        for &(start, attempt) in &DRAWS {
            identities.insert((base, id, start, attempt));
            wrapping += usize::from(start.checked_add(INDICES as u64).is_none());
            at_2_63 += usize::from(start == 1 << 63);
            at_2_32 += usize::from(start == 1 << 32);
        }
    }
    assert_eq!(identities.len(), 28);
    assert_eq!((wrapping, at_2_63, at_2_32), (8, 4, 4));
    assert_eq!(identities.len() * 4 * INDICES, 560);
}

#[test]
fn element_j_at_attempt_r_is_the_counter_j_r_0_0() {
    let key = tensor_key(20261128, "x");
    for (j, attempt) in [(0, 0), (7, 0), (5, 3), (u64::MAX, 6)] {
        let mut counter = [j, u64::from(attempt), 0, 0];
        assert_eq!(super::words(key, j, attempt), philox(counter, key));
        counter[1] += 1;
        assert_ne!(super::words(key, j, attempt), philox(counter, key));
    }
}
