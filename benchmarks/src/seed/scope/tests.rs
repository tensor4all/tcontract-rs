use num_complex::Complex;

use super::*;
use crate::seed::generator::generate_range;
use crate::seed::golden::Golden;
use crate::seed::manifest::SeedManifest;

/// Where a table of the reference vectors comes from.
#[derive(Clone, Copy)]
enum Table {
    /// A table of the golden fixture.
    Golden(&'static str),
    /// A tensor of the seed manifest.
    Tensor(&'static str),
}

/// The derived numbers of one table, in bits, as the normative package's
/// `ScopeSpec` gives them.
struct Derived {
    real_only: bool,
    imag_weight: u64,
    floor_zero_mass: u64,
    effective_zero_frac: u64,
    /// `mass_below` at the denormal floor, at 0, below the smallest
    /// quantile and at the largest.
    mass_below: [u64; 4],
    slope: [u64; 20],
    /// `mass_below` at the midpoint of every segment.
    probes: [u64; 20],
}

impl Derived {
    const ALL_ZERO: Derived = Derived {
        real_only: true,
        imag_weight: 0,
        floor_zero_mass: 0,
        effective_zero_frac: f64::to_bits(1.0),
        mass_below: [0; 4],
        slope: [0; 20],
        probes: [0; 20],
    };
}

fn table_of(table: Table) -> ScopeTable {
    match table {
        Table::Golden(name) => {
            Golden::vendored().expect("the vendored fixture").tables[name].clone()
        }
        Table::Tensor(id) => SeedManifest::vendored()
            .expect("the vendored manifest")
            .tensors[id]
            .table
            .clone(),
    }
}

/// The golden fixture's seven tables and six manifest tensors: a wide and a
/// narrow table, a real one, a flat one, a sparse one, an all-zero one, one
/// with a tail at the denormal floor, and tables with the smallest and the
/// largest imaginary fractions the manifest holds.
const PACKAGE: [(Table, Derived); 13] = [
    (
        Table::Golden("wide"),
        Derived {
            real_only: false,
            imag_weight: 0x3ff2b213408582f4,
            floor_zero_mass: 0x0000000000000000,
            effective_zero_frac: 0x3fc9ab9f559b3d08,
            mass_below: [
                0x0000000000000000,
                0x3fed00a1d26523da,
                0x0000000000000000,
                0x3ff0000000000000,
            ],
            slope: [
                0x410bb67c0eaaee1f,
                0x40e9a5c5d03db484,
                0x40b6fe3441ea4fcc,
                0x4088bfc1464e462e,
                0x406226d445ab0169,
                0x4050031f022a73fb,
                0x4042fb67df0ec2cf,
                0x403bb4a5b7570406,
                0x40371cc03643e226,
                0x40358d1c9e6a98b9,
                0x403638602f9be362,
                0x40371e471b0e0987,
                0x403bd83fdff257a5,
                0x404336734b9f2ce1,
                0x404f30086d75b4a2,
                0x4062bbf8c5f7a552,
                0x40874a2e58d93e44,
                0x40b55d1ec14de4db,
                0x40d39b1b660a2aa7,
                0x40d419b71e86567b,
            ],
            probes: [
                0x3ed4f8b588e368f1,
                0x3f0cd5f99c38b04b,
                0x3f4205bc01a36e2f,
                0x3f76872b020c49bd,
                0x3f9eb851eb851eb8,
                0x3fb3333333333332,
                0x3fc3333333333335,
                0x3fd0000000000000,
                0x3fd6666666666666,
                0x3fdccccccccccccd,
                0x3fe1999999999999,
                0x3fe4cccccccccccd,
                0x3fe8000000000000,
                0x3feb333333333334,
                0x3fed99999999999a,
                0x3fef0a3d70a3d70a,
                0x3fefd2f1a9fbe76c,
                0x3feffb7e90ff9725,
                0x3fefff8ca8198f1e,
                0x3feffff583a53b8f,
            ],
        },
    ),
    (
        Table::Golden("narrow"),
        Derived {
            real_only: false,
            imag_weight: 0x3ff01c959811b79a,
            floor_zero_mass: 0x0000000000000000,
            effective_zero_frac: 0x0000000000000000,
            mass_below: [
                0x0000000000000000,
                0x3ff0000000000000,
                0x0000000000000000,
                0x3ff0000000000000,
            ],
            slope: [
                0x40a4e6116013ba03,
                0x40a689842c66c2f8,
                0x407313a34f8d95e8,
                0x40425ef1a487c24b,
                0x401d66c9175badf6,
                0x4009224c289762b0,
                0x3ffebccafcd5c170,
                0x3ff5b3fc22d17991,
                0x3ff29eef275c850e,
                0x3ff1f1511f1e4601,
                0x3ff1c47c7f99c381,
                0x3ff2b0a4d4441101,
                0x3ff60d5f6c99c6fa,
                0x3ffe2641e0002f12,
                0x4009c11e9340704a,
                0x401c88e6477dd177,
                0x404295b863fc956e,
                0x4075ef25f25c1b7e,
                0x40a91ca0055d575e,
                0x40bf9576a5849784,
            ],
            probes: [
                0x3ed4f8b588e36769,
                0x3f0cd5f99c38b01e,
                0x3f4205bc01a36e2f,
                0x3f76872b020c49bb,
                0x3f9eb851eb851e96,
                0x3fb3333333333348,
                0x3fc3333333333323,
                0x3fcfffffffffffe8,
                0x3fd6666666666674,
                0x3fdccccccccccccd,
                0x3fe199999999999a,
                0x3fe4cccccccccccc,
                0x3fe8000000000000,
                0x3feb33333333332f,
                0x3fed99999999999a,
                0x3fef0a3d70a3d709,
                0x3fefd2f1a9fbe76c,
                0x3feffb7e90ff9724,
                0x3fefff8ca8198f1d,
                0x3feffff583a53b8e,
            ],
        },
    ),
    (
        Table::Golden("real"),
        Derived {
            real_only: true,
            imag_weight: 0x0000000000000000,
            floor_zero_mass: 0x0000000000000000,
            effective_zero_frac: 0x3fd3504816f0068e,
            mass_below: [
                0x0000000000000000,
                0x3fef09f0c78243e4,
                0x0000000000000000,
                0x3ff0000000000000,
            ],
            slope: [
                0x40a7f06de1c8f0e6,
                0x40c1e4f0780faee6,
                0x40ba0a283018df95,
                0x4079c439be69374e,
                0x405940d24760a8bc,
                0x4044d8c972aa83a8,
                0x40398f44322c105e,
                0x4032afc41472f46d,
                0x402ffb6dd771273b,
                0x402d97190660168a,
                0x402d4d600847e1e2,
                0x40301c6182e09caa,
                0x40321f528bab3b2b,
                0x4039511fda8dd6a2,
                0x40456a00952c6b59,
                0x4058791e3c6716ab,
                0x4080c19b7a1f0061,
                0x40a80a8ef91f83bc,
                0x40e1a16287bc0086,
                0x40dbaf158478a259,
            ],
            probes: [
                0x3ed4f8b588e36398,
                0x3f0cd5f99c38b04b,
                0x3f4205bc01a36e2f,
                0x3f76872b020c49bb,
                0x3f9eb851eb851eb8,
                0x3fb3333333333334,
                0x3fc3333333333336,
                0x3fd0000000000000,
                0x3fd6666666666668,
                0x3fdccccccccccccd,
                0x3fe199999999999a,
                0x3fe4cccccccccccd,
                0x3fe8000000000000,
                0x3feb333333333334,
                0x3fed999999999999,
                0x3fef0a3d70a3d70a,
                0x3fefd2f1a9fbe76d,
                0x3feffb7e90ff9725,
                0x3fefff8ca8198f1d,
                0x3feffff583a53b8e,
            ],
        },
    ),
    (
        Table::Golden("flat"),
        Derived {
            real_only: true,
            imag_weight: 0x0000000000000000,
            floor_zero_mass: 0x0000000000000000,
            effective_zero_frac: 0x0000000000000000,
            mass_below: [
                0x0000000000000000,
                0x3fec72de0582c48c,
                0x0000000000000000,
                0x3ff0000000000000,
            ],
            slope: [
                0x4032a0007a29dd80,
                0x4040a813f4a0e2c0,
                0x4046e597e770a79b,
                0x4046fcd1ca427cb1,
                0x404760e7cec6cbad,
                0x404649d217cc493c,
                0x4046b00efc2dbdde,
                0x4046259f36f39949,
                0x404696caef41fbb8,
                0x404649d397175420,
                0x40471b102c301d61,
                0x40469324cb863ec8,
                0x40460bec8f7a9ef1,
                0x404630d411f2301f,
                0x4046a1937e27b9aa,
                0x40467b2924bc9342,
                0x40462b418ece924a,
                0x404b170ac7a20862,
                0x403d716bd1c27ea7,
                0x404ed40094fe4ce7,
            ],
            probes: [
                0x3ed4f8b588e368f1,
                0x3f0cd5f99c38b04b,
                0x3f4205bc01a370fa,
                0x3f76872b020c49bb,
                0x3f9eb851eb851ece,
                0x3fb3333333333339,
                0x3fc3333333333330,
                0x3fd0000000000000,
                0x3fd6666666666666,
                0x3fdcccccccccccce,
                0x3fe199999999999a,
                0x3fe4cccccccccccd,
                0x3fe8000000000000,
                0x3feb333333333334,
                0x3fed99999999999a,
                0x3fef0a3d70a3d70a,
                0x3fefd2f1a9fbe76c,
                0x3feffb7e90ff9725,
                0x3fefff8ca8198f1d,
                0x3feffff583a53b8f,
            ],
        },
    ),
    (
        Table::Golden("sparse_unit"),
        Derived {
            real_only: true,
            imag_weight: 0x0000000000000000,
            floor_zero_mass: 0x0000000000000000,
            effective_zero_frac: 0x3fefd566cf41f213,
            mass_below: [
                0x0000000000000000,
                0x3ff0000000000000,
                0x0000000000000000,
                0x3ff0000000000000,
            ],
            slope: [
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
            ],
            probes: [
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
            ],
        },
    ),
    (Table::Golden("all_zero"), Derived::ALL_ZERO),
    (
        Table::Golden("tiny_tail"),
        Derived {
            real_only: true,
            imag_weight: 0x0000000000000000,
            floor_zero_mass: 0x3f9e7ba2f84e3778,
            effective_zero_frac: 0x3fdf8f14a4ff3af2,
            mass_below: [
                0x3f9e7ba2f84e3778,
                0x3fefff4fd933df15,
                0x0000000000000000,
                0x3ff0000000000000,
            ],
            slope: [
                0x410b769d0e7719e3,
                0x40f154fd68772635,
                0x40d25c02234b9964,
                0x40da50289e6dcc0b,
                0x40c7ff98034021d9,
                0x40a871d5c23cfd5f,
                0x408154899fdbf469,
                0x4062630c25c5301c,
                0x40514540395a5187,
                0x40457a1653397121,
                0x40406289678b3262,
                0x403c4a30df1be882,
                0x403bd988a287e4c6,
                0x404056d4fae38a32,
                0x40473dd2794280b4,
                0x405813b2b5967b1c,
                0x407794bdcf19353e,
                0x40a6064e0ac135a8,
                0x40d40485a05f6a48,
                0x41189ebfb8309902,
            ],
            probes: [
                0x3ed4f8b588e368f1,
                0x3f0cd5f99c38afd5,
                0x3f4205bc01a36e2e,
                0x3f76872b020c49bb,
                0x3f9eb851eb851eba,
                0x3fb3333333333334,
                0x3fc3333333333334,
                0x3fd0000000000000,
                0x3fd6666666666666,
                0x3fdccccccccccccd,
                0x3fe1999999999999,
                0x3fe4cccccccccccc,
                0x3fe8000000000000,
                0x3feb333333333334,
                0x3fed99999999999a,
                0x3fef0a3d70a3d70a,
                0x3fefd2f1a9fbe76c,
                0x3feffb7e90ff9724,
                0x3fefff8ca8198f1e,
                0x3feffff583a53b8e,
            ],
        },
    ),
    (
        Table::Tensor("periodic:p_iu@k0"),
        Derived {
            real_only: false,
            imag_weight: 0x3fe2515ca7b993c7,
            floor_zero_mass: 0x0000000000000000,
            effective_zero_frac: 0x0000000000000000,
            mass_below: [
                0x0000000000000000,
                0x3ff0000000000000,
                0x0000000000000000,
                0x3ff0000000000000,
            ],
            slope: [
                0x410edde0a5bcc95a,
                0x40d999f04e77baed,
                0x40a9bf20a07ae6c3,
                0x4080d77baddc841e,
                0x406d77eab8fed49e,
                0x4051d8e49e300e0e,
                0x406c1c84fc386ced,
                0x403baec5c88536fc,
                0x402d05ed12adcf7b,
                0x40273aa2db79124b,
                0x402481d265036ecb,
                0x4023140225b2460a,
                0x40232877eb1499e5,
                0x40265b24e22b2038,
                0x402f290c3b6af436,
                0x403f57b56fc8cb54,
                0x4061132860cf2b97,
                0x4098d13f44d0a87c,
                0x40b22dc565e36d3a,
                0x40a1720768abf1d9,
            ],
            probes: [
                0x3ed4f8b588e368e0,
                0x3f0cd5f99c38b05f,
                0x3f4205bc01a36e25,
                0x3f76872b020c49b3,
                0x3f9eb851eb851eb8,
                0x3fb3333333333337,
                0x3fc3333333333333,
                0x3fd0000000000000,
                0x3fd6666666666668,
                0x3fdcccccccccccce,
                0x3fe1999999999999,
                0x3fe4cccccccccccc,
                0x3fe8000000000000,
                0x3feb333333333333,
                0x3fed999999999999,
                0x3fef0a3d70a3d70a,
                0x3fefd2f1a9fbe76c,
                0x3feffb7e90ff9724,
                0x3fefff8ca8198f1e,
                0x3feffff583a53b8e,
            ],
        },
    ),
    (
        Table::Tensor("periodic:k_matrix@k0"),
        Derived {
            real_only: false,
            imag_weight: 0x39e0b112dfbd9a16,
            floor_zero_mass: 0x0000000000000000,
            effective_zero_frac: 0x0000000000000000,
            mass_below: [
                0x0000000000000000,
                0x3fecb857d3c812e5,
                0x0000000000000000,
                0x3ff0000000000000,
            ],
            slope: [
                0x0000000000000000,
                0x0000000000000000,
                0x40931d2fb6f6624f,
                0x406c2a9e9f54c264,
                0x404f15b8a29d1441,
                0x404fa75ce5ce68ec,
                0x40544455171ea388,
                0x4027fcf876437551,
                0x4026f0c3571beaee,
                0x40200c55ab613935,
                0x401ede63e36a918a,
                0x4010d2ac88ac9e89,
                0x402905f189c46bc6,
                0x407202e74f28a5ca,
                0x40351c80cb79e0b7,
                0x4040e57e1749e1b6,
                0x40715ee25378c76f,
                0x4073d353299e7fff,
                0x3dc5b38e38e38514,
                0x0000000000000000,
            ],
            probes: [
                0x3f1a36e2eb1c432d,
                0x3f1a36e2eb1c432d,
                0x3f4205bc01a36e14,
                0x3f76872b020c49cd,
                0x3f9eb851eb851ec8,
                0x3fb3333333333338,
                0x3fc3333333333334,
                0x3fd0000000000000,
                0x3fd6666666666666,
                0x3fdcccccccccccc9,
                0x3fe199999999999c,
                0x3fe4ccccccccccc9,
                0x3fe7ffffffffffff,
                0x3feb333333333334,
                0x3fed999999999999,
                0x3fef0a3d70a3d70a,
                0x3fefd2f1a9fbe76d,
                0x3feffb7e90ff9724,
                0x3fefff8ca8198f1e,
                0x3ff0000000000000,
            ],
        },
    ),
    (
        Table::Tensor("x2camf:l_ao"),
        Derived {
            real_only: true,
            imag_weight: 0x0000000000000000,
            floor_zero_mass: 0x3f9e7ba2f84e3778,
            effective_zero_frac: 0x3fdf8f14a4ff3af2,
            mass_below: [
                0x3f9e7ba2f84e3778,
                0x3fefff4fd933df15,
                0x0000000000000000,
                0x3ff0000000000000,
            ],
            slope: [
                0x410b769d0e7719e3,
                0x40f154fd68772635,
                0x40d25c02234b9964,
                0x40da50289e6dcc0b,
                0x40c7ff98034021d9,
                0x40a871d5c23cfd5f,
                0x408154899fdbf469,
                0x4062630c25c5301c,
                0x40514540395a5187,
                0x40457a1653397121,
                0x40406289678b3262,
                0x403c4a30df1be882,
                0x403bd988a287e4c6,
                0x404056d4fae38a32,
                0x40473dd2794280b4,
                0x405813b2b5967b1c,
                0x407794bdcf19353e,
                0x40a6064e0ac135a8,
                0x40d40485a05f6a48,
                0x41189ebfb8309902,
            ],
            probes: [
                0x3ed4f8b588e368f1,
                0x3f0cd5f99c38afd5,
                0x3f4205bc01a36e2e,
                0x3f76872b020c49bb,
                0x3f9eb851eb851eba,
                0x3fb3333333333334,
                0x3fc3333333333334,
                0x3fd0000000000000,
                0x3fd6666666666666,
                0x3fdccccccccccccd,
                0x3fe1999999999999,
                0x3fe4cccccccccccc,
                0x3fe8000000000000,
                0x3feb333333333334,
                0x3fed99999999999a,
                0x3fef0a3d70a3d70a,
                0x3fefd2f1a9fbe76c,
                0x3feffb7e90ff9724,
                0x3fefff8ca8198f1e,
                0x3feffff583a53b8e,
            ],
        },
    ),
    (
        Table::Tensor("ghf:v_inv"),
        Derived {
            real_only: true,
            imag_weight: 0x0000000000000000,
            floor_zero_mass: 0x0000000000000000,
            effective_zero_frac: 0x0000000000000000,
            mass_below: [
                0x0000000000000000,
                0x3fe8d6f73c568549,
                0x0000000000000000,
                0x3ff0000000000000,
            ],
            slope: [
                0x40e9775e1265bf4e,
                0x40ec66d65489af99,
                0x40a9ee7f717d4fd8,
                0x407800f0760a7f69,
                0x405199cc22966268,
                0x404171268b61572c,
                0x403bcd0d25165da8,
                0x403c05af8fa5adc6,
                0x40456588e6e6820a,
                0x406d5670adec9827,
                0x403bae4371026526,
                0x403165e628da7dd6,
                0x4032054ac0d87e2d,
                0x40371d61215ac0bf,
                0x4042f608da27d28f,
                0x40567f0ebfa35498,
                0x4087bc0c07c0f9bd,
                0x40b42b20395a4a30,
                0x40ae5b6ada70e822,
                0x40b626c33889b9df,
            ],
            probes: [
                0x3ed4f8b588e368a0,
                0x3f0cd5f99c38b042,
                0x3f4205bc01a36e2f,
                0x3f76872b020c49bb,
                0x3f9eb851eb851eb8,
                0x3fb333333333333b,
                0x3fc3333333333334,
                0x3fd0000000000002,
                0x3fd6666666666666,
                0x3fdccccccccccccd,
                0x3fe199999999999a,
                0x3fe4cccccccccccd,
                0x3fe8000000000000,
                0x3feb333333333333,
                0x3fed99999999999a,
                0x3fef0a3d70a3d70a,
                0x3fefd2f1a9fbe76d,
                0x3feffb7e90ff9724,
                0x3fefff8ca8198f1e,
                0x3feffff583a53b8e,
            ],
        },
    ),
    (
        Table::Tensor("ghf:p3c_spinor"),
        Derived {
            real_only: true,
            imag_weight: 0x0000000000000000,
            floor_zero_mass: 0x0000000000000000,
            effective_zero_frac: 0x3fe99c44bf2ffeb4,
            mass_below: [
                0x0000000000000000,
                0x3fefd7ec8f9d2893,
                0x0000000000000000,
                0x3ff0000000000000,
            ],
            slope: [
                0x4133146e984a02bd,
                0x410871c44003141b,
                0x40dbf7f8b28dc870,
                0x40a1c1bad85609c5,
                0x40833dc5b3c15383,
                0x4075c99b20078599,
                0x4065e7877ce52cb5,
                0x40535897d051451c,
                0x4047d99c67a684a6,
                0x40423a3da4e8547c,
                0x403fd693d5b63890,
                0x403e48e4167cd850,
                0x403e0dc50be90cb0,
                0x4040684d25464017,
                0x404532a48fd157b0,
                0x405279f04ae19cbd,
                0x40718d4683a80c90,
                0x40951823c10b51cf,
                0x40b1069b722247d1,
                0x40d1e34e1191a199,
            ],
            probes: [
                0x3ed4f8b588e368e4,
                0x3f0cd5f99c38b055,
                0x3f4205bc01a36e31,
                0x3f76872b020c49bb,
                0x3f9eb851eb851ebc,
                0x3fb3333333333334,
                0x3fc3333333333334,
                0x3fcfffffffffffff,
                0x3fd6666666666666,
                0x3fdccccccccccccc,
                0x3fe199999999999a,
                0x3fe4cccccccccccc,
                0x3fe8000000000000,
                0x3feb333333333334,
                0x3fed999999999999,
                0x3fef0a3d70a3d70a,
                0x3fefd2f1a9fbe76c,
                0x3feffb7e90ff9725,
                0x3fefff8ca8198f1d,
                0x3feffff583a53b8e,
            ],
        },
    ),
    (
        Table::Tensor("periodic:identity_metric"),
        Derived {
            real_only: true,
            imag_weight: 0x0000000000000000,
            floor_zero_mass: 0x0000000000000000,
            effective_zero_frac: 0x3fefcf3cf3cf3cf4,
            mass_below: [
                0x0000000000000000,
                0x3ff0000000000000,
                0x0000000000000000,
                0x3ff0000000000000,
            ],
            slope: [
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
                0x0000000000000000,
            ],
            probes: [
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
                0x3ff0000000000000,
            ],
        },
    ),
];

#[test]
fn derived_numbers_match_the_package() {
    for (table, want) in PACKAGE {
        let name = match table {
            Table::Golden(name) => name,
            Table::Tensor(id) => id,
        };
        let spec = ScopeSpec::new(&table_of(table)).expect(name);
        assert_eq!(spec.real_only, want.real_only, "{name}: real_only");
        assert_eq!(
            spec.imag_weight.to_bits(),
            want.imag_weight,
            "{name}: imag_weight"
        );
        assert_eq!(
            spec.floor_zero_mass.to_bits(),
            want.floor_zero_mass,
            "{name}: floor"
        );
        assert_eq!(
            spec.effective_zero_frac().to_bits(),
            want.effective_zero_frac,
            "{name}: effective zero fraction"
        );
        if spec.all_zero {
            assert_eq!(spec.quantile_log2(), None, "{name}");
            assert_eq!(spec.slope(), None, "{name}");
            continue;
        }
        let q = spec.quantile_log2().unwrap();
        for (level, &bits) in [floor_exp(), 0.0, q[0] - 1.0, q[20]]
            .into_iter()
            .zip(&want.mass_below)
        {
            assert_eq!(
                spec.mass_below(level).to_bits(),
                bits,
                "{name}: mass below {level}"
            );
        }
        for i in 0..20 {
            assert_eq!(
                spec.slope().unwrap()[i].to_bits(),
                want.slope[i],
                "{name}: slope {i}"
            );
            let mid = (q[i] + q[i + 1]) / 2.0;
            assert_eq!(
                spec.mass_below(mid).to_bits(),
                want.probes[i],
                "{name}: mass below the midpoint of segment {i}"
            );
        }
    }
}

#[test]
fn the_levels_are_the_package_tuple() {
    let tuple: [f64; 21] = [
        0.0, 1e-5, 1e-4, 1e-3, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99,
        0.999, 0.9999, 0.99999, 1.0,
    ];
    assert_eq!(qlev().len(), tuple.len());
    for (level, literal) in qlev().iter().zip(tuple) {
        assert_eq!(level.to_bits(), literal.to_bits());
    }
    assert_eq!(floor_exp(), -511.0);
}

/// The fixture's `wide` table as JSON, to alter one field at a time.
fn wide() -> serde_json::Value {
    let mut json: serde_json::Value =
        serde_json::from_str(crate::seed::vendored::GOLDEN).expect("the vendored fixture");
    json["tables"]["wide"].take()
}

fn table(json: &serde_json::Value) -> ScopeTable {
    serde_json::from_value(json.clone()).expect("a scope table")
}

/// One alteration of the `wide` table.
type Edit = fn(&mut serde_json::Value);

#[test]
fn what_the_package_refuses_is_refused() {
    let cases: [(&str, Edit, &str); 8] = [
        (
            "zero_frac above 1",
            |t| t["zero_frac"] = 1.5.into(),
            "zero_frac",
        ),
        (
            "zero_frac below 0",
            |t| t["zero_frac"] = (-0.1).into(),
            "zero_frac",
        ),
        ("im_frac 1", |t| t["im_frac"] = 1.0.into(), "im_frac"),
        (
            "exactly_real with a phase",
            |t| t["exactly_real"] = true.into(),
            "exactly-real",
        ),
        (
            "a round-off imaginary fraction",
            |t| t["im_frac"] = 1e-300.into(),
            "below 2**-200",
        ),
        (
            "no quantiles below zero_frac 1",
            |t| t["abs_quantiles_log2"] = serde_json::Value::Null,
            "no abs_quantiles_log2",
        ),
        (
            "twenty levels",
            |t| {
                let mut levels = t["abs_quantiles_log2"].as_array().unwrap().clone();
                levels.pop();
                t["abs_quantiles_log2"] = levels.into();
            },
            "one value per quantile level",
        ),
        (
            "a decreasing table",
            |t| t["abs_quantiles_log2"][5] = (-9.0).into(),
            "nondecreasing",
        ),
    ];
    for (what, alter, expected) in cases {
        let mut json = wide();
        ScopeSpec::new(&table(&json)).expect("the table as stored is accepted");
        alter(&mut json);
        let error = ScopeSpec::new(&table(&json)).expect_err(what).to_string();
        assert!(error.contains(expected), "{what}: {error}");
    }
    // A table that is missing a generator field, or holds a quantile that
    // is not a number, is not a scope table at all.
    let mut json = wide();
    json.as_object_mut().unwrap().remove("im_frac");
    assert!(serde_json::from_value::<ScopeTable>(json).is_err());
    let mut json = wide();
    json["abs_quantiles_log2"][7] = serde_json::Value::Null;
    assert!(serde_json::from_value::<ScopeTable>(json).is_err());
}

#[test]
fn an_all_zero_table_has_no_quantiles() {
    let json = serde_json::json!({
        "zero_frac": 1.0, "im_frac": 0.0, "exactly_real": false,
        "abs_quantiles": null, "abs_quantiles_log2": null,
    });
    let spec = ScopeSpec::new(&serde_json::from_value(json).unwrap()).unwrap();
    assert!(spec.all_zero);
    assert!(spec.real_only);
    assert_eq!(spec.quantile_log2(), None);
    assert_eq!(spec.slope(), None);
    assert_eq!(spec.imag_weight, 0.0);
    assert_eq!(spec.effective_zero_frac(), 1.0);
    assert_eq!(spec.mass_below(0.0), 0.0);
}

#[test]
fn a_table_of_one_value_gives_that_value() {
    // Every quantile of `sparse_unit` is 1: every segment has slope 0, and
    // the mass below a level is all or nothing.
    let spec = ScopeSpec::new(&table_of(Table::Golden("sparse_unit"))).unwrap();
    let q = spec.quantile_log2().unwrap();
    assert!(q.iter().all(|&level| level == 0.0));
    assert!(spec.slope().unwrap().iter().all(|&slope| slope == 0.0));
    let cases: [(f64, f64); 4] = [(floor_exp(), 0.0), (-1e-12, 0.0), (0.0, 1.0), (1e-12, 1.0)];
    for (level, mass) in cases {
        assert_eq!(
            spec.mass_below(level).to_bits(),
            mass.to_bits(),
            "below {level}"
        );
    }
    assert_eq!(spec.floor_zero_mass, 0.0);
    assert_eq!(
        spec.effective_zero_frac().to_bits(),
        spec.zero_frac.to_bits()
    );
    let values: Vec<Complex<f64>> = generate_range("t", &spec, 7, 0, 4096).unwrap();
    let zeros = values
        .iter()
        .filter(|value| **value == Complex::new(0.0, 0.0))
        .count();
    assert!(zeros > 4000 && zeros < 4096, "{zeros} zeros of 4096");
    for value in &values {
        let unit = value.re.abs() == 1.0 && value.im == 0.0;
        assert!(unit || *value == Complex::new(0.0, 0.0), "{value}");
    }
}

#[test]
fn a_real_only_table_needs_no_phase() {
    for table in [
        Table::Golden("real"),
        Table::Golden("all_zero"),
        Table::Tensor("ghf:v_inv"),
    ] {
        assert!(ScopeSpec::new(&table_of(table)).unwrap().real_only);
    }
}
