use serde::Deserialize;

use super::{Mesh, MeshError, REFERENCE};

/// The digests of the tables the package stored before 2026-12-16 (`int64`
/// little-endian, row-major): the 3x3x3 reference table (19,683 entries,
/// identical in the record and the manifest), the two-point table of the
/// fixtures ccsd-nk2 (`[2,1,1]`) and he2-112 (`[1,1,2]`), the three-point
/// cyclic table of ccsd-nk3 and the 2x2x2 table of ccsd-222 and t-222.
const PINNED: [([usize; 3], &str); 5] = [
    (
        [3, 3, 3],
        "526c4d9840e4bc7c513aed48aa585f542dbfb05bddda03b209fb2c0703723e5c",
    ),
    (
        [2, 2, 2],
        "d624d2d0f41fb7b9f1d841082b1721b10f79c3a423f18f220d0444d581eb1e98",
    ),
    (
        [2, 1, 1],
        "570d9df4d176b54b005541988a370cde5883b7e1abb340baff293cc0887228d3",
    ),
    (
        [1, 1, 2],
        "570d9df4d176b54b005541988a370cde5883b7e1abb340baff293cc0887228d3",
    ),
    (
        [3, 1, 1],
        "4d508971b40dd2adf4ebede13ef4399c4944661bed347436a4abcf51ef1235aa",
    ),
];

/// The two-point table as the corpus verifier's own `momentum_table(nkpts)`
/// writes it and as both fixtures stored it.
const CYCLIC_2: [usize; 8] = [0, 1, 1, 0, 1, 0, 0, 1];

/// The first entries of the reference table, row-major.
const FIRST_27: [usize; 27] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26,
];

fn table(mesh: Mesh) -> Vec<usize> {
    let nk = mesh.nk();
    (0..nk.pow(3))
        .map(|slot| mesh.kpoint_of(slot / (nk * nk), (slot / nk) % nk, slot % nk))
        .collect()
}

#[test]
fn every_mesh_gives_the_pinned_table() {
    for (extents, digest) in PINNED {
        let mesh = Mesh::new(&extents).expect("three extents");
        assert_eq!(
            mesh.digest().expect("a table that fits"),
            digest,
            "{extents:?}"
        );
        let nk = mesh.nk();
        assert_eq!(nk, extents.iter().product::<usize>());
        // The coordinates of every point, and back.
        for k in 0..nk {
            let (x, y, z) = mesh.coords(k);
            assert_eq!(mesh.index(x, y, z), k, "{extents:?}: point {k}");
        }
        // The group law, on every entry: K is the point at a - b + c, which
        // makes the Gamma point the identity and a point its own inverse.
        let t = table(mesh);
        let at = |a: usize, b: usize, c: usize| t[(a * nk + b) * nk + c];
        for a in 0..nk {
            assert_eq!(at(a, 0, 0), a, "{extents:?}: K(a,0,0)");
            assert_eq!(at(0, 0, a), a, "{extents:?}: K(0,0,a)");
            for b in 0..nk {
                for c in 0..nk {
                    let k = at(a, b, c);
                    let (ax, ay, az) = mesh.coords(a);
                    let (bx, by, bz) = mesh.coords(b);
                    let (cx, cy, cz) = mesh.coords(c);
                    let (kx, ky, kz) = mesh.coords(k);
                    assert_eq!(
                        (
                            (ax + extents[0] - bx + cx) % extents[0],
                            (ay + extents[1] - by + cy) % extents[1],
                            (az + extents[2] - bz + cz) % extents[2]
                        ),
                        (kx, ky, kz),
                        "{extents:?}: K({a},{b},{c}) is not a - b + c"
                    );
                    assert_eq!(at(a, a, c), c, "{extents:?}: K(a,a,c)");
                    assert_eq!(at(c, b, b), c, "{extents:?}: K(c,b,b)");
                    assert_eq!(at(k, c, b), a, "{extents:?}: K is invertible in b");
                    assert_eq!(at(a, k, c), b, "{extents:?}: K is invertible in c");
                }
            }
        }
        if extents == [2, 1, 1] || extents == [1, 1, 2] {
            assert_eq!(t, CYCLIC_2, "{extents:?}: the cyclic two-point table");
        }
        if extents == [3, 3, 3] {
            assert_eq!(
                t[..27],
                FIRST_27,
                "the first 27 entries of the reference table"
            );
        }
    }
}

#[test]
fn the_reference_mesh_is_the_manifest_s() {
    assert_eq!(REFERENCE.as_slice(), [3, 3, 3]);
    assert_eq!(REFERENCE.nk(), 27);
    assert_eq!(
        REFERENCE.digest().expect("the reference table"),
        "526c4d9840e4bc7c513aed48aa585f542dbfb05bddda03b209fb2c0703723e5c"
    );
    assert_eq!(Mesh::new(&[]), Err(MeshError::Shape));
    assert_eq!(Mesh::new(&[3, 3]), Err(MeshError::Shape));
    assert_eq!(Mesh::new(&[3, 0, 3]), Err(MeshError::Shape));
    assert_eq!(Mesh::new(&[3, 3, 3, 3]), Err(MeshError::Shape));
    assert_eq!(
        MeshError::Shape.to_string(),
        "is not three positive extents"
    );
}

#[test]
fn a_mesh_that_does_not_fit_is_refused_before_anything_is_indexed() {
    // The k-point count does not fit a usize: refused at construction, so
    // no product over the extents, and no index, can overflow.
    assert_eq!(Mesh::new(&[usize::MAX, 2, 2]), Err(MeshError::Overflow));
    assert_eq!(Mesh::new(&[usize::MAX; 3]), Err(MeshError::Overflow));
    assert_eq!(Mesh::new(&[1 << 32, 1 << 32, 4]), Err(MeshError::Overflow));
    assert_eq!(
        MeshError::Overflow.to_string(),
        "has more k-points than a usize holds"
    );
    // The k-point count fits; the table's entry count does not, and the
    // digest refuses it before it enumerates an entry.
    let nk: usize = 2642246;
    let cube = |n: usize| n.checked_mul(n).and_then(|square| square.checked_mul(n));
    assert!(cube(nk).is_none());
    assert!(cube(nk - 1).is_some());
    let mesh = Mesh::new(&[nk, 1, 1]).expect("a 1-D mesh of that many points");
    assert_eq!(mesh.nk(), nk);
    assert_eq!(mesh.digest(), Err(MeshError::Table));
    assert_eq!(
        MeshError::Table.to_string(),
        "has a table with more entries than a usize holds"
    );
    // One point fewer: the entry count fits, so the digest is not refused
    // for the table's size (it is not enumerated here).
    let fits = Mesh::new(&[nk - 1, 1, 1]).expect("a 1-D mesh");
    assert_eq!(fits.table_entries(), Ok(18446724184312856125));
    // A mesh of more points than a fourth power would let through, and of
    // fewer than the table's bound: its entry count fits.
    let large = Mesh::new(&[64, 64, 64]).expect("a 64x64x64 mesh");
    assert_eq!(large.table_entries(), Ok(262_144_usize.pow(3)));
}

/// The tables the package used to store, captured before they were removed:
/// `tmp/zqc-cleanup-capture/old_kconserv_tables.json` of the cleanup run.
/// When `ZQCBENCH_OLD_KCONSERV_TABLES` names it, every stored table is
/// compared entry for entry with the mesh's; the test is skipped elsewhere.
#[derive(Deserialize)]
struct Captured {
    manifest_momentum: CapturedMesh,
    reference_mesh: CapturedMesh,
    #[serde(default)]
    fixture_tables: Vec<CapturedFixture>,
}

#[derive(Deserialize)]
struct CapturedMesh {
    mesh: Vec<usize>,
    kconserv: Vec<usize>,
}

#[derive(Deserialize)]
struct CapturedFixture {
    name: String,
    nk: usize,
    kconserv: Vec<usize>,
}

#[test]
fn the_stored_tables_are_the_meshes() {
    let Ok(path) = std::env::var("ZQCBENCH_OLD_KCONSERV_TABLES") else {
        eprintln!("ZQCBENCH_OLD_KCONSERV_TABLES is not set: the stored tables were not compared");
        return;
    };
    let captured: Captured =
        serde_json::from_str(&std::fs::read_to_string(path).expect("the captured tables"))
            .expect("the capture's shape");
    // The fixture tables are those of the 1-D meshes their systems ran on:
    // ccsd-nk2 on [2,1,1], he2-112 on [1,1,2].
    let fixture_mesh = |name: &str, nk: usize| {
        match name {
            "ccsd-nk2" => Mesh::new(&[nk, 1, 1]),
            "he2-112" => Mesh::new(&[1, 1, nk]),
            _ => panic!("an unknown fixture system {name}"),
        }
        .expect("a 1-D mesh")
    };
    let mut compared = 0;
    for captured in [&captured.manifest_momentum, &captured.reference_mesh] {
        let mesh = Mesh::new(&captured.mesh).expect("the reference mesh");
        assert_eq!(captured.kconserv, table(mesh), "{:?}", captured.mesh);
        compared += captured.kconserv.len();
    }
    for fixture in &captured.fixture_tables {
        let mesh = fixture_mesh(&fixture.name, fixture.nk);
        assert_eq!(
            fixture.kconserv,
            table(mesh),
            "{} on {:?}",
            fixture.name,
            mesh
        );
        compared += fixture.kconserv.len();
    }
    eprintln!("{compared} stored entries compared with the meshes' tables");
}

/// The group law holds without overflow even on a mesh the full width of
/// `usize`, and a k-point outside the mesh panics instead of wrapping into
/// another mesh point in a release build.
#[test]
fn the_group_law_holds_on_a_full_width_mesh() {
    let mesh = Mesh::new(&[usize::MAX, 1, 1]).expect("nk fits usize");
    assert_eq!(mesh.kpoint_of(5, 3, 7), 9);
    assert_eq!(mesh.kpoint_of(0, 0, 0), 0);
    // (MAX-1) - 1 + (MAX-2) = MAX-4 modulo MAX: the u128 reduction cannot
    // overflow where `ax + nx - bx + cx` did.
    assert_eq!(
        mesh.kpoint_of(usize::MAX - 1, 1, usize::MAX - 2),
        usize::MAX - 4
    );
}

#[test]
#[should_panic(expected = "is not a point of the mesh")]
fn coords_of_a_k_point_outside_the_mesh_panics() {
    let mesh = Mesh::new(&[3, 3, 3]).expect("a mesh");
    let _ = mesh.coords(mesh.nk());
}
