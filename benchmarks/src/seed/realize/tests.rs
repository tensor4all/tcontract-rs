//! The realizations against the routes.  The vendored record holds, for two
//! small systems, the parents as the routes formed them and every captured
//! call's two operands -- the operands themselves for 20 calls, their
//! SHA-256 for all 545.  Each is built again here from the record's parents
//! through the manifest's realization, and must be the route's: element for
//! element where the record holds them, of one digest where it holds that.
//! The generated path is held to the generator's own element at the parent's
//! index, and the threads to one array.

use num_complex::Complex;
use tcontract_exec::Exec;

use super::{call_metadata, fill, operands, Generated, Mapping};
use crate::seed::generator::{element, to_le_bytes, TensorRequest, DEFAULT_CHUNK_ELEMS};
use crate::seed::manifest::{parse_domains, KConserv, Read, Realization, SeedManifest};
use crate::seed::record::{Call, Record, System};
use crate::seed::sha256::{hex, sha256};
use crate::seed::SeedError;

type C = Complex<f64>;

/// Runs `f` with an `Exec` of `threads` threads.
fn with_exec<R>(threads: usize, f: impl FnOnce(&mut Exec<'_>) -> R) -> R {
    crate::threads::BenchThreads::new(threads, |_| ()).with_exec(|exec, _| f(exec))
}

/// The fixture systems: their names, the calls the record holds of each,
/// and of how many the operands themselves.
const SYSTEMS: [(&str, usize, usize); 2] = [("ccsd-nk2", 17, 17), ("he2-112", 528, 3)];

/// The read at the extents of `system`: a label's extent is its domain's
/// there, and the parent is as the record holds it.
fn at_system(read: &Read, domains: &[(char, String)], system: &System) -> Read {
    let extent = |label: char| match domains
        .iter()
        .find(|&&(seen, _)| seen == label)
        .expect("a label of the equation")
        .1
        .as_str()
    {
        "nk" => u64::try_from(system.nk).expect("k-points"),
        "o" => system.o,
        "v" => system.v,
        other => panic!("domain {other} of label {label}"),
    };
    let extents: Vec<u64> = read.labels.chars().map(extent).collect();
    let elements = extents.iter().product();
    Read {
        parent: system.tensors[&read.tensor].extents.clone(),
        elements,
        bytes: elements * 16,
        extents,
        ..read.clone()
    }
}

/// The record's parent as the elements the engines take.
fn parent_of(system: &System, tensor: &str) -> Vec<C> {
    let values = &system.tensors[tensor].values;
    assert_eq!(values.len() % 2, 0, "{tensor}: [re, im, ...]");
    values
        .chunks_exact(2)
        .map(|pair| C::new(pair[0], pair[1]))
        .collect()
}

/// The operand of `read` at `metadata`, built from `parent`.  What the runs
/// say, position by position, is held to what the mapping says on the way.
fn built(
    exec: &mut Exec<'_>,
    read: &Read,
    metadata: &[u64],
    table: &KConserv,
    parent: &[C],
    granularity: usize,
    call: &Call,
    role: &str,
) -> Vec<C> {
    let mapping = Mapping::new(read, metadata, table).expect("the read maps");
    let mut out = vec![C::new(0.0, 0.0); mapping.total()];
    let values = |out: &mut [C], from: u64| -> Result<(), SeedError> {
        let from = usize::try_from(from).expect("an index");
        out.copy_from_slice(&parent[from..from + out.len()]);
        Ok(())
    };
    fill(&mut out, &mapping, &values, read.conj, granularity, exec).expect("the operand is built");
    let gathered = mapping.order.as_deref();
    for at in 0..out.len() {
        let run = mapping
            .runs
            .iter()
            .find(|run| run.start <= at && at < run.start + run.len)
            .expect("a run holds every position");
        let within = at - run.start;
        let said = match gathered {
            None => run.parent + within as u64,
            Some(order) => run.parent + order[within] as u64,
        };
        assert_eq!(
            mapping.parent_of(at, metadata, table),
            said,
            "{role} of {} at {at}",
            call.row
        );
    }
    out
}

/// The digest of an operand as the record holds it: per element the real
/// part, then the imaginary part, both little-endian.
fn digest(operand: &[C]) -> String {
    hex(&sha256(&to_le_bytes(operand)))
}

/// Every captured call of every fixture system, built from the record's
/// parents and compared with what the route handed the binary.  Returns the
/// calls checked.
fn check_calls(exec: &mut Exec<'_>, manifest: &SeedManifest, record: &Record) -> usize {
    let mut checked = 0;
    for (name, calls, held) in SYSTEMS {
        let system = record.system(name).expect("a fixture system");
        let table = system.table().expect("the system's k-point table");
        assert_eq!(system.calls.len(), calls, "{name}");
        assert_eq!(
            system.calls.iter().filter(|call| call.a.is_some()).count(),
            held,
            "{name}"
        );
        for call in &system.calls {
            let row = manifest
                .rows
                .iter()
                .find(|row| row.name() == call.row)
                .unwrap_or_else(|| panic!("{}: no row", call.row));
            let Some(Realization::Realized(realized)) = &row.realization else {
                panic!("{} is not realized", call.row)
            };
            assert_eq!(call.equation, row.equation, "{}", call.row);
            assert_eq!(call.metadata.len(), realized.metadata.len(), "{}", call.row);
            call_metadata(realized, &call.metadata, &table).expect("the call conserves momentum");
            let domains = parse_domains(&row.index_domains).expect("the row's domains");
            for (role, read, wanted, held) in [
                ("A", &realized.a, &call.a_sha256, &call.a),
                ("B", &realized.b, &call.b_sha256, &call.b),
            ] {
                let read = at_system(read, &domains, system);
                let parent = parent_of(system, &read.tensor);
                // Every fibre cut as fine as it can be, then whole: the same
                // operand, and the route's.
                let operand = built(exec, &read, &call.metadata, &table, &parent, 1, call, role);
                assert_eq!(
                    digest(&operand),
                    *wanted,
                    "{name} {} {role} at {:?}",
                    call.row,
                    call.metadata
                );
                let whole = built(
                    exec,
                    &read,
                    &call.metadata,
                    &table,
                    &parent,
                    usize::MAX,
                    call,
                    role,
                );
                assert_eq!(
                    operand, whole,
                    "{} {role}: the cutting changed it",
                    call.row
                );
                if let Some(held) = held {
                    assert_eq!(held.len(), 2 * operand.len(), "{} {role}", call.row);
                    for (got, held) in operand.iter().zip(held.chunks_exact(2)) {
                        assert_eq!(got.re.to_bits(), held[0].to_bits(), "{} {role}", call.row);
                        assert_eq!(got.im.to_bits(), held[1].to_bits(), "{} {role}", call.row);
                    }
                }
            }
            checked += 1;
        }
    }
    checked
}

#[test]
fn every_captured_call_is_built_as_the_route_built_it() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let record = Record::vendored().expect("the vendored record");
    let checked = with_exec(1, |exec| check_calls(exec, &manifest, &record));
    assert_eq!(checked, 545);
}

#[test]
fn the_same_on_four_threads() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let record = Record::vendored().expect("the vendored record");
    let checked = with_exec(4, |exec| check_calls(exec, &manifest, &record));
    assert_eq!(checked, 545);
}

/// The generated operand against the generator's own element at the index
/// the mapping gives, conjugated where the route conjugates.
fn check_generated(
    exec: &mut Exec<'_>,
    read: &Read,
    metadata: &[u64],
    table: &KConserv,
    manifest: &SeedManifest,
    base_seed: u64,
) {
    let mapping = Mapping::new(read, metadata, table).expect("the read maps");
    let spec = &manifest.tensors[&read.tensor].spec;
    let generated = Generated::new(manifest, base_seed, &read.tensor).expect("a tensor");
    let mut out = vec![C::new(0.0, 0.0); mapping.total()];
    fill(
        &mut out,
        &mapping,
        &|out: &mut [C], from| generated.values(out, from),
        read.conj,
        64,
        exec,
    )
    .expect("the operand is built");
    for (at, got) in out.iter().enumerate() {
        let mut want = element::<C>(
            &read.tensor,
            spec,
            base_seed,
            mapping.parent_of(at, metadata, table),
        )
        .expect("an element");
        if read.conj {
            want = want.conj();
        }
        assert_eq!(
            got.re.to_bits(),
            want.re.to_bits(),
            "{} at {at}",
            read.tensor
        );
        assert_eq!(
            got.im.to_bits(),
            want.im.to_bits(),
            "{} at {at}",
            read.tensor
        );
    }
}

#[test]
fn a_generated_operand_is_its_parents_elements() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let record = Record::vendored().expect("the vendored record");
    let base_seed = manifest.base_seed_default;
    with_exec(4, |exec| {
        // At the extent of each fixture system, at every metadata the route
        // called the row with there.
        for (name, ..) in SYSTEMS {
            let system = record.system(name).expect("a fixture system");
            let table = system.table().expect("the system's k-point table");
            for row in manifest.rows.iter().filter(|row| {
                row.realization
                    .as_ref()
                    .is_some_and(|r| r.name() == "realized")
                    && system.calls_of(&row.name()).next().is_some()
            }) {
                let Some(Realization::Realized(realized)) = &row.realization else {
                    continue;
                };
                let domains = parse_domains(&row.index_domains).expect("the row's domains");
                for call in system.calls_of(&row.name()) {
                    for read in [&realized.a, &realized.b] {
                        let read = at_system(read, &domains, system);
                        check_generated(exec, &read, &call.metadata, &table, &manifest, base_seed);
                    }
                }
            }
        }
        // At the reference extents, for every operand small enough to hold
        // here: the whole mesh at the Gamma point's channels.
        let table = &manifest.momentum.kconserv;
        let mut at_reference = 0;
        for row in manifest.rows.iter().filter(|row| row.tier == 1) {
            let Some(Realization::Realized(realized)) = &row.realization else {
                continue;
            };
            let metadata: Vec<u64> = realized.metadata.iter().map(|_| 0).collect();
            for read in [&realized.a, &realized.b] {
                if read.elements > 1 << 20 {
                    continue;
                }
                check_generated(exec, read, &metadata, table, &manifest, base_seed);
                at_reference += 1;
            }
        }
        assert_eq!(at_reference, 13, "the small operands of the realized rows");
    });
}

#[test]
fn the_metadata_is_checked_before_anything_is_read() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let table = &manifest.momentum.kconserv;
    let realized = |name: &str| match &manifest
        .rows
        .iter()
        .find(|row| row.name() == name)
        .expect("a row")
        .realization
    {
        Some(Realization::Realized(realized)) => realized,
        _ => panic!("{name} is not realized"),
    };
    let sector = realized("pbc_rccsd_t_corpus/T.connected.virtual");
    assert_eq!(sector.metadata.len(), 6);
    let error = call_metadata(sector, &[0, 0, 0, 0, 0], table).expect_err("five of six");
    assert!(error.contains("the row names"), "{error}");
    let error = call_metadata(sector, &[0, 0, 0, 0, 0, 27], table).expect_err("no k-point");
    assert!(error.contains("not one of the mesh's 27"), "{error}");
    // ki + kj + kk = 3 k-points of 3 is the Gamma point: kc = 0, not 2.
    let error = call_metadata(sector, &[1, 1, 0, 0, 0, 0], table).expect_err("no conservation");
    assert!(error.contains("does not conserve momentum"), "{error}");
    call_metadata(sector, &[1, 1, 0, 0, 0, 2], table).expect("ki + kj + kk - ka - kb");
    call_metadata(sector, &[1, 1, 1, 0, 0, 0], table).expect("three of three is the Gamma point");
    let channel = realized("pbc_rccsd_corpus/t1.svovv");
    assert_eq!(channel.metadata, ["ka"]);
    call_metadata(channel, &[13], table).expect("a channel");
    let whole = realized("pbc_rccsd_corpus/energy.w");
    assert!(whole.metadata.is_empty());
    call_metadata(whole, &[], table).expect("the whole mesh is one call");

    // A read at metadata it does not have is not mapped.
    let error = Mapping::new(&sector.a, &[0; 5], table).expect_err("too few names");
    assert!(
        error.to_string().contains("metadata name number 5, of 5"),
        "{error}"
    );
}

/// The operands of a call as `operands` makes them, against the parent
/// generated whole: T.disconnected reads the block (k, c) of `T1` at the
/// k-point `kk`, so its B is a stretch of the parent's own elements.
#[test]
fn the_operands_of_a_call_read_the_parent() {
    let manifest = SeedManifest::vendored().expect("the vendored manifest");
    let base_seed = manifest.base_seed_default;
    let row = manifest
        .rows
        .iter()
        .find(|row| row.name() == "pbc_rccsd_t_corpus/T.disconnected")
        .expect("a row");
    let Some(Realization::Realized(realized)) = &row.realization else {
        panic!("not realized")
    };
    assert!(!realized.alias);
    with_exec(4, |exec| {
        let tensor = &manifest.tensors[&realized.b.tensor];
        let parent = TensorRequest::new(
            &realized.b.tensor,
            tensor.reference_extents.as_deref().expect("extents"),
            &tensor.spec,
        )
        .generate::<C>(base_seed, exec, DEFAULT_CHUNK_ELEMS)
        .expect("the parent");
        let (o, v) = (4usize, 54usize);
        for (kk, metadata) in [(0, [0, 0, 0, 0, 0, 0]), (5, [1, 1, 5, 1, 1, 5])] {
            call_metadata(realized, &metadata, &manifest.momentum.kconserv)
                .expect("a conserving sextuple");
            let made = operands::<C>(realized, &metadata, &manifest, base_seed, exec)
                .expect("the operands");
            assert_eq!(made.arrays().len(), 2, "A and B are two tensors");
            assert_eq!(made.array(1).len(), o * v);
            assert_eq!(made.array(1), &parent[kk * o * v..(kk + 1) * o * v]);
        }
    });
}
