//! The manifest as stored, and the checks that admit one.
//!
//! The raw types mirror the file; [`parse`] reads one and refuses it with
//! every problem at once.  A row's realization ([`realization_of`]) is
//! checked against its equation, its operands and its system as far as a
//! reader can: that every read names a tensor of the shape it indexes, takes
//! the k-points of its momentum axes from the call's labels and metadata,
//! and builds an operand of the bytes the row counts.  Whether a read is
//! what the route does is the record's to say, and
//! [`super::SeedManifest::check_record`] holds the manifest to it.  The checks are those of the package's
//! `verify_generator.check_manifest` (what a manifest must hold together to
//! be itself), not the counts of the accepted manifest, which are
//! [`super::SeedManifest::check_accepted`]'s.

use super::*;

#[derive(Deserialize)]
struct Raw {
    schema: String,
    generator: RawGenerator,
    base_seed_default: u64,
    systems: BTreeMap<String, RawSystem>,
    quantile_levels: Vec<f64>,
    denormal_policy: RawDenormal,
    tensors: BTreeMap<String, RawTensor>,
    rows: Vec<RawRow>,
    anchor_bundle: RawBundle,
    coverage: RawCoverage,
    momentum: RawMomentum,
    #[serde(default)]
    recordings: RawRecordings,
}

/// The recordings' k-point bookkeeping, which says what a canonical call's
/// external momentum is.
#[derive(Deserialize, Default)]
struct RawRecordings {
    #[serde(default)]
    pyscf: BTreeMap<String, RawPyscfRecording>,
}

#[derive(Deserialize)]
struct RawPyscfRecording {
    #[serde(default)]
    reference_system: Option<String>,
    /// The k-point indices the recorder kept; `None` where it kept none.
    #[serde(default)]
    kptij: Option<Vec<i64>>,
}

#[derive(Deserialize)]
struct RawMomentum {
    domain: String,
    nk: usize,
    mesh: Vec<usize>,
    gamma_index: usize,
    table: String,
    kconserv: Vec<usize>,
    provenance: RawMomentumProvenance,
}

#[derive(Deserialize)]
struct RawMomentumProvenance {
    file: String,
    schema: String,
    sha256: String,
    fork_commit: String,
    fork_branch: String,
    pyscf: String,
    checked: RawChecked,
}

#[derive(Deserialize)]
struct RawChecked {
    systems: Vec<String>,
    calls_of_routes: u64,
    realized_calls: u64,
    stated_sites_checked: usize,
    stated_calls: u64,
    operands_apart: f64,
    hand_relative: f64,
}

#[derive(Deserialize)]
struct RawGenerator {
    id: String,
    constants: RawConstants,
}

#[derive(Deserialize)]
struct RawConstants {
    multipliers: Vec<String>,
    weyl: Vec<String>,
    rounds: u32,
    stream_label: String,
}

#[derive(Deserialize)]
struct RawSystem {
    extents: BTreeMap<String, u64>,
}

#[derive(Deserialize)]
struct RawDenormal {
    floor_log2: f64,
}

#[derive(Deserialize)]
struct RawTensor {
    system: String,
    labels: String,
    index_domains: Option<String>,
    reference_extents: Option<Vec<u64>>,
    structure: Structure,
    scope: ScopeTable,
    provenance: Provenance,
    per_site: bool,
    note: Option<String>,
    storage_dtype: Option<String>,
    recorded_shape: Option<Vec<u64>>,
}

#[derive(Deserialize)]
struct RawRow {
    corpus: String,
    case: String,
    equation: String,
    index_domains: String,
    tier: u8,
    entry_reason: String,
    calls: u64,
    footprint_bytes: u64,
    peak_bytes: u64,
    operand_bytes: RawBytes,
    gemm: Gemm,
    operands: RawOperands,
    scope_provenance: ProvenanceKind,
    recording: RawRecording,
    canonical_call: RawCanonicalCall,
    #[serde(default)]
    retired_sites: Vec<RawRetiredSite>,
    away_from_reference_extents: String,
    note: Option<String>,
    unrecorded_sites: Option<Unrecorded>,
    anchor: Anchor,
    #[serde(default)]
    realization: Option<RawRealization>,
}

/// A row's realization as stored: the index expressions are names, resolved
/// by [`realization_of`] against the operand's labels and the call's
/// metadata.
// The two variants are read once per row, and there are fourteen rows:
// their sizes are not worth a box.
#[allow(clippy::large_enum_variant)]
#[derive(Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum RawRealization {
    Realized {
        metadata: Vec<String>,
        r#loop: String,
        coefficient: String,
        #[serde(rename = "A")]
        a: RawRead,
        #[serde(rename = "B")]
        b: RawRead,
        alias: bool,
        kc: Option<RawExpr>,
    },
    PlanOnly {
        metadata: Vec<String>,
        reason: String,
        sites: Vec<RawStatedSite>,
    },
}

#[derive(Deserialize)]
struct RawStatedSite {
    equation: Option<String>,
    metadata: Vec<String>,
    #[serde(rename = "A")]
    a: RawRead,
    #[serde(rename = "B")]
    b: RawRead,
}

#[derive(Deserialize)]
struct RawRead {
    tensor: String,
    labels: String,
    extents: Vec<u64>,
    elements: u64,
    conj: bool,
    momenta: Vec<RawExpr>,
    axes: String,
    bytes: u64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum RawExpr {
    /// The Gamma point (`"0"`), a label of the operand, or a name of the
    /// call's metadata.
    Name(String),
    /// `["K", a, b, c]`.
    K(Vec<RawExpr>),
}

impl RawRow {
    fn name(&self) -> String {
        format!("{}/{}", self.corpus, self.case)
    }
}

#[derive(Deserialize)]
struct RawBytes {
    #[serde(rename = "A")]
    a: u64,
    #[serde(rename = "B")]
    b: u64,
    #[serde(rename = "C")]
    c: u64,
}

#[derive(Deserialize)]
struct RawOperands {
    #[serde(rename = "A")]
    a: Option<OperandRef>,
    #[serde(rename = "B")]
    b: Option<OperandRef>,
    #[serde(rename = "C")]
    c: Option<OperandRef>,
}

impl RawOperands {
    fn get(&self, role: Role) -> Option<&OperandRef> {
        match role {
            Role::A => self.a.as_ref(),
            Role::B => self.b.as_ref(),
            Role::C => self.c.as_ref(),
        }
    }
}

#[derive(Deserialize)]
struct RawRecording {
    status: RecordingStatus,
    sites: Vec<RecordedSite>,
}

#[derive(Deserialize)]
struct RawCanonicalCall {
    site: Option<String>,
    selection: Selection,
    external_momentum: ExternalMomentum,
}

#[derive(Deserialize)]
struct RawRetiredSite {
    tag: String,
    recording: Option<String>,
    dirac: Option<(String, u64)>,
    reason: String,
}

#[derive(Deserialize)]
struct RawBundle {
    name: String,
    rule: String,
    layout: String,
    total_bytes: u64,
    files: Vec<RawFile>,
}

#[derive(Deserialize)]
struct RawFile {
    row: String,
    site: String,
    role: RawRole,
    tensor: Option<String>,
    #[serde(default)]
    recording: Option<String>,
    view: Option<View>,
    file: String,
    shape: Vec<u64>,
    dtype: String,
    bytes: u64,
    layout: String,
    sha256: String,
    derived: Option<String>,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
enum RawRole {
    A,
    B,
    C,
}

#[derive(Deserialize)]
struct RawCoverage {
    rows: usize,
    rows_by_provenance: BTreeMap<String, usize>,
    rows_by_recording: BTreeMap<String, usize>,
    tensors: usize,
    tensors_by_provenance: BTreeMap<String, usize>,
    declared_by_basis_kind: BTreeMap<String, usize>,
    declared_by_confidence: BTreeMap<String, usize>,
    anchor_rows: usize,
    anchor_rows_with_every_operand_real: usize,
    anchor_rows_without_real_operands: Vec<String>,
    anchor_bundle_files: usize,
    anchor_bundle_bytes: u64,
    anchor_footprint_bytes: u64,
    rows_by_realization: BTreeMap<String, usize>,
    realized_operand_tensors: usize,
    canonical_call_selection: BTreeMap<String, usize>,
    canonical_call_external_momentum: BTreeMap<String, usize>,
    retired_sites: usize,
}

pub(super) fn parse(text: &str) -> Result<SeedManifest, SeedError> {
    let raw: Raw = serde_json::from_str(text)
        .map_err(|e| SeedError::Manifest(format!("not a manifest of schema {SCHEMA}: {e}")))?;
    let mut problems = Vec::new();
    check_header(&raw, &mut problems);
    let systems: BTreeMap<String, BTreeMap<String, u64>> = raw
        .systems
        .iter()
        .map(|(name, system)| (name.clone(), system.extents.clone()))
        .collect();
    let tensors: BTreeMap<String, Tensor> = raw
        .tensors
        .iter()
        .map(|(id, tensor)| (id.clone(), tensor_of(id, tensor, &raw, &mut problems)))
        .collect();
    let rows: Vec<Row> = raw
        .rows
        .iter()
        .map(|row| {
            row_of(
                row,
                &tensors,
                &systems,
                &raw.recordings.pyscf,
                &mut problems,
            )
        })
        .collect();
    let names: BTreeSet<String> = rows.iter().map(Row::name).collect();
    if names.len() != rows.len() {
        problems.push("two rows have one name".to_string());
    }
    let bundle = bundle_of(&raw.anchor_bundle, &rows, &tensors, &mut problems);
    let coverage = coverage_of(&rows, &tensors, &bundle);
    check_coverage(&raw.coverage, &coverage, &mut problems);
    let momentum = momentum_of(&raw, &systems, &mut problems);
    if problems.is_empty() {
        Ok(SeedManifest {
            base_seed_default: raw.base_seed_default,
            systems,
            tensors,
            rows,
            bundle,
            coverage,
            momentum,
        })
    } else {
        Err(SeedError::Manifest(problems.join("\n")))
    }
}

/// The schema line, and whether the manifest is written for this generator.
fn check_header(raw: &Raw, problems: &mut Vec<String>) {
    if raw.schema != SCHEMA {
        problems.push(format!("schema {}, not {SCHEMA}", raw.schema));
    }
    if raw.generator.id != GENERATOR_ID {
        problems.push(format!(
            "generator {}, not {GENERATOR_ID}",
            raw.generator.id
        ));
    }
    let constants = &raw.generator.constants;
    let words = |list: &[String]| -> Option<Vec<u64>> {
        list.iter()
            .map(|word| u64::from_str_radix(word.trim_start_matches("0x"), 16).ok())
            .collect()
    };
    let is = |list: &[String], want: (u64, u64)| {
        words(list).as_deref() == Some([want.0, want.1].as_slice())
    };
    if !is(&constants.multipliers, PHILOX_M)
        || !is(&constants.weyl, PHILOX_W)
        || constants.rounds as usize != PHILOX_ROUNDS
        || constants.stream_label != STREAM_LABEL
    {
        problems.push(
            "the generator's constants are not this port's (Philox4x64-10 with the Random123 \
             multipliers and Weyl constants, stream label zqcbench-seed/1)"
                .to_string(),
        );
    }
    if raw.quantile_levels != QLEV {
        problems.push("quantile_levels are not the generator's 21 levels".to_string());
    }
    if raw.denormal_policy.floor_log2 != FLOOR_EXP {
        problems.push(format!(
            "denormal_policy.floor_log2 is {}, not {FLOOR_EXP}",
            raw.denormal_policy.floor_log2
        ));
    }
}

/// The reference mesh and its k-point table, checked as a table of
/// `a - b + c`: of the mesh's size, with the Gamma point fixed by every
/// difference, and the extent of the momentum domain of every system.
fn momentum_of(
    raw: &Raw,
    systems: &BTreeMap<String, BTreeMap<String, u64>>,
    problems: &mut Vec<String>,
) -> Momentum {
    let stated = &raw.momentum;
    if stated.domain != "nk" {
        problems.push(format!(
            "momentum.domain is {:?}, not \"nk\"",
            stated.domain
        ));
    }
    let mesh: usize = stated.mesh.iter().product();
    if mesh != stated.nk {
        problems.push(format!(
            "momentum: a mesh of {:?} has {mesh} k-points, not {}",
            stated.mesh, stated.nk
        ));
    }
    let table = match KConserv::new(stated.nk, stated.kconserv.clone()) {
        Ok(table) => table,
        Err(problem) => {
            problems.push(format!("momentum.kconserv: {problem}"));
            KConserv::new(1, vec![0]).expect("one k-point is a table")
        }
    };
    let nk = table.nk();
    if nk == 0 || (0..nk).any(|a| (0..nk).any(|c| table.get(a, a, c) != c)) {
        problems.push(
            "momentum.kconserv is not a - b + c: kconserv[a, a, c] is not c for some a and c"
                .to_string(),
        );
    }
    if stated.gamma_index != 0 {
        problems.push(format!(
            "momentum: the Gamma point is k-point {}, where every realization writes it 0",
            stated.gamma_index
        ));
    }
    for (system, extents) in systems {
        if extents
            .get(&stated.domain)
            .is_some_and(|extent| usize::try_from(*extent) != Ok(table.nk()))
        {
            problems.push(format!(
                "system {system}: its extent of {} is not the reference mesh's {} k-points",
                stated.domain,
                table.nk()
            ));
        }
    }
    let lower_hex = |c: char| c.is_ascii_digit() || ('a'..='f').contains(&c);
    let provenance = &stated.provenance;
    if provenance.file.is_empty() {
        problems.push("momentum.provenance names no file".to_string());
    }
    if provenance.sha256.len() != 64 || !provenance.sha256.chars().all(lower_hex) {
        problems.push("momentum.provenance.sha256 is not a lower-case SHA-256".to_string());
    }
    if provenance.schema.is_empty() {
        problems.push("momentum.provenance names no schema".to_string());
    }
    let checked = &provenance.checked;
    if !checked.systems.is_empty() && checked.realized_calls > checked.calls_of_routes {
        problems.push(
            "momentum.provenance.checked counts more realized calls than the routes made"
                .to_string(),
        );
    }
    Momentum {
        domain: stated.domain.clone(),
        nk: stated.nk,
        mesh: stated.mesh.clone(),
        gamma_index: stated.gamma_index,
        table: stated.table.clone(),
        kconserv: table,
        provenance: MomentumProvenance {
            file: provenance.file.clone(),
            schema: provenance.schema.clone(),
            sha256: provenance.sha256.clone(),
            fork_commit: provenance.fork_commit.clone(),
            fork_branch: provenance.fork_branch.clone(),
            pyscf: provenance.pyscf.clone(),
            checked: Checked {
                systems: checked.systems.clone(),
                calls_of_routes: checked.calls_of_routes,
                realized_calls: checked.realized_calls,
                stated_sites_checked: checked.stated_sites_checked,
                stated_calls: checked.stated_calls,
                operands_apart: checked.operands_apart,
                hand_relative: checked.hand_relative,
            },
        },
    }
}

fn tensor_of(id: &str, raw: &RawTensor, file: &Raw, problems: &mut Vec<String>) -> Tensor {
    let spec = ScopeSpec::new(&raw.scope).unwrap_or_else(|error| {
        problems.push(format!("{id}: {error}"));
        ScopeSpec::new(&ScopeTable::all_zero()).expect("an all-zero table is valid")
    });
    if !file.systems.contains_key(&raw.system) {
        problems.push(format!("{id}: system {} is not declared", raw.system));
    }
    let structure = if spec.exactly_real {
        Structure::ExactlyReal
    } else {
        Structure::Complex
    };
    if raw.structure != structure {
        problems.push(format!(
            "{id}: structure {:?} disagrees with the table's exactly_real",
            raw.structure
        ));
    }
    let provenance = &raw.provenance;
    if provenance.kind == ProvenanceKind::Declared {
        let unstated = [
            provenance.relation.as_deref(),
            provenance.limitation.as_deref(),
            provenance.confidence.map(|_| "stated"),
        ];
        if unstated
            .iter()
            .any(|field| matches!(field, None | Some("")))
        {
            problems.push(format!(
                "{id}: declared without relation, limitation or confidence"
            ));
        }
        if provenance.basis_kind == Some(BasisKind::RelatedTensor)
            && (provenance.basis.is_empty()
                || !provenance.basis.iter().all(|base| {
                    file.tensors.get(base).is_some_and(|tensor| {
                        tensor.provenance.kind == ProvenanceKind::MeasuredReference
                    })
                }))
        {
            problems.push(format!(
                "{id}: declared from related tensors, but its basis does not name measured tensors"
            ));
        }
    }
    if let (Some(quantiles), Some(logs)) = (&raw.scope.abs_quantiles, &raw.scope.abs_quantiles_log2)
    {
        let off = logs.len() != quantiles.len()
            || logs
                .iter()
                .zip(quantiles)
                .any(|(&log, &value)| (log - value.abs().log2()).abs() > 1e-12);
        if off {
            problems.push(format!(
                "{id}: abs_quantiles_log2 is not log2 of abs_quantiles"
            ));
        }
    }
    let rank = raw.labels.chars().count();
    match (raw.index_domains.as_deref(), raw.reference_extents.as_ref()) {
        (Some(domains), Some(extents)) => match parse_domains(domains) {
            Ok(domains) => {
                if domains.len() != rank || extents.len() != rank {
                    problems.push(format!(
                        "{id}: labels, index_domains and reference_extents do not have one entry \
                         per axis"
                    ));
                } else if !domains
                    .iter()
                    .map(|&(label, _)| label)
                    .eq(raw.labels.chars())
                {
                    problems.push(format!(
                        "{id}: labels {:?} are not the labels of index_domains {:?}",
                        raw.labels, raw.index_domains
                    ));
                }
                if let Some(system) = file.systems.get(&raw.system) {
                    for ((_, domain), &extent) in domains.iter().zip(extents) {
                        if system.extents.get(domain) != Some(&extent) {
                            problems.push(format!(
                                "{id}: extent {extent} of domain {domain} is not the system's"
                            ));
                        }
                    }
                }
            }
            Err(problem) => problems.push(format!("{id}: {problem}")),
        },
        (None, None) => {}
        _ => problems.push(format!(
            "{id}: index_domains and reference_extents come together"
        )),
    }
    let storage_dtype = match raw.storage_dtype.as_deref() {
        None => None,
        Some(name) => match DType::parse(name) {
            Some(dtype) => Some(dtype),
            None => {
                problems.push(format!(
                    "{id}: storage_dtype {name:?} is not complex128 or float64"
                ));
                None
            }
        },
    };
    Tensor {
        system: raw.system.clone(),
        labels: raw.labels.clone(),
        index_domains: raw.index_domains.clone(),
        reference_extents: raw.reference_extents.clone(),
        structure: raw.structure,
        table: raw.scope.clone(),
        spec,
        provenance: raw.provenance.clone(),
        per_site: raw.per_site,
        storage_dtype,
        recorded_shape: raw.recorded_shape.clone(),
        note: raw.note.clone(),
    }
}

/// What a row's canonical call's external momentum is, read off what was
/// recorded -- the corpus's `registry.external_momentum`.  A Rule 2A row's
/// realization states it.  A row without a recorded site, or one whose
/// recording is not periodic (the reference system of its PySCF recording
/// entry; a Dirac run keeps no k-point index), has none to record.  Where
/// the recorder kept k-point indices (`kptij`), the site's tag carries them
/// (`recorded_site_tag`, the tag's digits are the kept list) or is only a
/// call number (`recorded_kptij`).  Where it kept none, a call made once
/// over the whole array has none to record, and one made several times is
/// a fixed representative of a momentum nothing records.
fn external_momentum_of(
    row: &RawRow,
    tag: Option<&str>,
    recordings: &BTreeMap<String, RawPyscfRecording>,
) -> ExternalMomentum {
    if row.realization.is_some() {
        return ExternalMomentum::RealizationMetadata;
    }
    let Some(site) = row.recording.sites.first() else {
        return ExternalMomentum::NotApplicable;
    };
    let recording = site
        .recording
        .as_deref()
        .and_then(|name| recordings.get(name));
    let periodic = recording.is_some_and(|rec| rec.reference_system.as_deref() == Some("periodic"));
    let Some(tag) = tag else {
        return ExternalMomentum::NotApplicable;
    };
    if !periodic {
        return ExternalMomentum::NotApplicable;
    }
    let kept: Vec<i64> = recording
        .and_then(|rec| rec.kptij.clone())
        .unwrap_or_default();
    if !kept.is_empty() {
        let named: Vec<i64> = if tag.starts_with('k') {
            tag.split(|c: char| !c.is_ascii_digit())
                .filter(|run| !run.is_empty())
                .filter_map(|run| run.parse().ok())
                .collect()
        } else {
            Vec::new()
        };
        if named == kept {
            ExternalMomentum::RecordedSiteTag
        } else {
            ExternalMomentum::RecordedKptij
        }
    } else if row.calls == 1 {
        ExternalMomentum::NotApplicable
    } else {
        ExternalMomentum::UnknownFixedRepresentative
    }
}

fn row_of(
    raw: &RawRow,
    tensors: &BTreeMap<String, Tensor>,
    systems: &BTreeMap<String, BTreeMap<String, u64>>,
    recordings: &BTreeMap<String, RawPyscfRecording>,
    problems: &mut Vec<String>,
) -> Row {
    let name = raw.name();
    let domains = match parse_domains(&raw.index_domains) {
        Ok(domains) => domains,
        Err(problem) => {
            problems.push(format!("{name}: {problem}"));
            Vec::new()
        }
    };
    if raw.away_from_reference_extents != "unverified" {
        problems.push(format!(
            "{name}: away_from_reference_extents is {:?}, not \"unverified\"",
            raw.away_from_reference_extents
        ));
    }
    if !matches!(raw.tier, 1 | 2) {
        problems.push(format!("{name}: tier {}", raw.tier));
    }
    if [
        raw.operand_bytes.a,
        raw.operand_bytes.b,
        raw.operand_bytes.c,
    ]
    .iter()
    .try_fold(0u64, |sum, &bytes| sum.checked_add(bytes))
        != Some(raw.footprint_bytes)
    {
        problems.push(format!(
            "{name}: the operands take {} bytes but the footprint is {}",
            raw.operand_bytes.a + raw.operand_bytes.b + raw.operand_bytes.c,
            raw.footprint_bytes
        ));
    }
    let tags: Vec<&str> = raw
        .recording
        .sites
        .iter()
        .map(|site| site.tag.as_str())
        .collect();
    if tags.len() as u64 > raw.calls {
        problems.push(format!(
            "{name}: {} recorded sites for {} calls",
            tags.len(),
            raw.calls
        ));
    }
    // One row is one call: at most one active site, and canonical_call names it.
    if raw.recording.sites.len() > 1 {
        problems.push(format!(
            "{name}: {} active recording sites; one row is one call and the manifest names the \
             canonical site only",
            raw.recording.sites.len()
        ));
    }
    let canonical_tag = raw.recording.sites.first().map(|site| site.tag.as_str());
    if raw.canonical_call.site.as_deref() != canonical_tag {
        problems.push(format!(
            "{name}: canonical_call.site {:?} is not the sole recorded site {:?}",
            raw.canonical_call.site, canonical_tag
        ));
    }
    let mut all_tags: Vec<&str> = raw
        .retired_sites
        .iter()
        .map(|site| site.tag.as_str())
        .collect();
    if let Some(tag) = canonical_tag {
        all_tags.push(tag);
    }
    if all_tags.iter().collect::<BTreeSet<_>>().len() != all_tags.len() {
        problems.push(format!("{name}: duplicate recorded site tags {all_tags:?}"));
    }
    if let Some(tag) = canonical_tag {
        if all_tags.iter().any(|other| *other < tag) {
            problems.push(format!(
                "{name}: canonical site {tag:?} is not the lexicographically smallest recorded \
                 tag {all_tags:?}"
            ));
        }
    }
    let expected_selection = if !raw.retired_sites.is_empty() {
        Selection::LexicographicallySmallestRecordedSiteTag
    } else if canonical_tag.is_some() {
        Selection::SoleRecordedSite
    } else {
        Selection::SiteLessHolder
    };
    if raw.canonical_call.selection != expected_selection {
        problems.push(format!(
            "{name}: canonical_call.selection {} but the row has {} active and {} retired sites",
            raw.canonical_call.selection.name(),
            raw.recording.sites.len(),
            raw.retired_sites.len()
        ));
    }
    for (index, site) in raw.retired_sites.iter().enumerate() {
        if site.recording.is_none() && site.dirac.is_none() {
            problems.push(format!(
                "{name}: retired site {index} has neither a recording nor a Dirac run"
            ));
        }
        if site.reason.is_empty() {
            problems.push(format!("{name}: retired site {index} says no reason"));
        }
    }
    // The two rows whose call is made several times with nothing recorded
    // are required outright; every other row's momentum is read off its
    // recording by the corpus's rule.
    let unknown_by_name = matches!(
        (raw.corpus.as_str(), raw.case.as_str()),
        ("pbc_r_ri_bse_corpus", "response.static") | ("pbc_r_ri_gw_corpus", "screened.left")
    );
    let expected_momentum = if unknown_by_name {
        ExternalMomentum::UnknownFixedRepresentative
    } else {
        external_momentum_of(raw, canonical_tag, recordings)
    };
    if raw.canonical_call.external_momentum != expected_momentum {
        problems.push(format!(
            "{name}: canonical_call.external_momentum {} but the row's is {}",
            raw.canonical_call.external_momentum.name(),
            expected_momentum.name()
        ));
    }
    // A row is checked at its canonical recorded site; one without, at its
    // site-less family holder.
    let at: Vec<Option<&str>> = if tags.is_empty() {
        vec![None]
    } else {
        tags.iter().map(|tag| Some(*tag)).collect()
    };
    let mut kinds = BTreeSet::new();
    let mut bases = BTreeSet::new();
    for role in Role::ALL {
        let Some(operand) = raw.operands.get(role) else {
            continue;
        };
        for tag in &at {
            let id = SeedManifest::resolve(&operand.tensor, *tag);
            match tensors.get(&id) {
                None => problems.push(format!("{name}: {id} is undefined")),
                Some(tensor) => {
                    if tag.is_none() && operand.tensor.contains("{site}") && !tensor.per_site {
                        problems.push(format!("{name}: {id} is not a per-site family"));
                    } else {
                        kinds.insert(tensor.provenance.kind);
                        bases.insert(tensor.provenance.basis_kind);
                    }
                }
            }
        }
    }
    let stated = raw.recording.status;
    let expected_status = if !tags.is_empty() {
        RecordingStatus::ExactReference
    } else if bases == BTreeSet::from([Some(BasisKind::OtherExtentsRecording)]) {
        RecordingStatus::OtherExtentsOnly
    } else {
        RecordingStatus::None
    };
    if stated != expected_status {
        problems.push(format!(
            "{name}: recording status {}, expected {} from the operand tensors",
            stated.name(),
            expected_status.name()
        ));
    }
    let measured = stated == RecordingStatus::ExactReference;
    let only_measured = kinds == BTreeSet::from([ProvenanceKind::MeasuredReference]);
    let expected_provenance = if measured && only_measured {
        ProvenanceKind::MeasuredReference
    } else {
        ProvenanceKind::Declared
    };
    if raw.scope_provenance != expected_provenance {
        problems.push(format!(
            "{name}: scope_provenance {}, expected {} for recording {}",
            raw.scope_provenance.name(),
            expected_provenance.name(),
            stated.name()
        ));
    }
    if measured
        && raw
            .recording
            .sites
            .first()
            .is_some_and(|site| site.recording.is_none() && site.dirac.is_none())
    {
        problems.push(format!(
            "{name}: a recorded site has neither a recording nor a Dirac run"
        ));
    }
    let unrecorded = raw
        .calls
        .saturating_sub(tags.len() as u64)
        .saturating_sub(raw.retired_sites.len() as u64);
    match &raw.unrecorded_sites {
        Some(sites) => {
            if sites.scope_provenance != ProvenanceKind::Declared {
                problems.push(format!("{name}: the unrecorded sites are not declared"));
            }
            if sites
                .scope_from
                .as_deref()
                .is_some_and(|from| !tags.contains(&from))
            {
                problems.push(format!(
                    "{name}: the unrecorded sites take their scope from {:?}, which is not a \
                     recorded site",
                    sites.scope_from
                ));
            }
            if sites.count != unrecorded {
                problems.push(format!(
                    "{name}: {} unrecorded sites for {} calls, {} recorded and {} retired",
                    sites.count,
                    raw.calls,
                    tags.len(),
                    raw.retired_sites.len()
                ));
            }
        }
        None if unrecorded > 0 => problems.push(format!(
            "{name}: {unrecorded} calls beyond the recorded sites and no unrecorded_sites"
        )),
        None => {}
    }
    let eligible = raw.footprint_bytes <= ANCHOR_MAX_BYTES;
    if raw.anchor.eligible != eligible {
        problems.push(format!(
            "{name}: anchor.eligible {} for a footprint of {} bytes (the rule is at most {})",
            raw.anchor.eligible, raw.footprint_bytes, ANCHOR_MAX_BYTES
        ));
    }
    Row {
        corpus: raw.corpus.clone(),
        case: raw.case.clone(),
        equation: raw.equation.clone(),
        index_domains: raw.index_domains.clone(),
        tier: raw.tier,
        entry_reason: raw.entry_reason.clone(),
        calls: raw.calls,
        footprint_bytes: raw.footprint_bytes,
        peak_bytes: raw.peak_bytes,
        operand_bytes: [
            raw.operand_bytes.a,
            raw.operand_bytes.b,
            raw.operand_bytes.c,
        ],
        gemm: raw.gemm,
        operands: [
            raw.operands.a.clone(),
            raw.operands.b.clone(),
            raw.operands.c.clone(),
        ],
        scope_provenance: raw.scope_provenance,
        recording: Recording {
            status: stated,
            sites: raw.recording.sites.clone(),
        },
        canonical_call: CanonicalCall {
            site: raw.canonical_call.site.clone(),
            selection: raw.canonical_call.selection,
            external_momentum: raw.canonical_call.external_momentum,
        },
        retired_sites: raw
            .retired_sites
            .iter()
            .map(|site| RetiredSite {
                tag: site.tag.clone(),
                recording: site.recording.clone(),
                dirac: site.dirac.clone(),
                reason: site.reason.clone(),
            })
            .collect(),
        unrecorded_sites: raw.unrecorded_sites.clone(),
        anchor: raw.anchor.clone(),
        note: raw.note.clone(),
        realization: raw.realization.as_ref().and_then(|realization| {
            realization_of(realization, raw, &domains, systems, tensors, problems)
        }),
    }
}

/// The domain of a momentum axis, as the manifest names it.
const MOMENTUM: &str = "nk";

/// A row's realization, checked against its equation, its operands and its
/// system; `None` names every problem and gives the row none.
fn realization_of(
    raw: &RawRealization,
    row: &RawRow,
    domains: &[(char, String)],
    systems: &BTreeMap<String, BTreeMap<String, u64>>,
    tensors: &BTreeMap<String, Tensor>,
    problems: &mut Vec<String>,
) -> Option<Realization> {
    let name = row.name();
    let equation = match Equation::parse(&row.equation) {
        Ok(equation) => equation,
        Err(problem) => {
            problems.push(format!("{name}: {problem}"));
            return None;
        }
    };
    match raw {
        RawRealization::PlanOnly {
            metadata: names,
            reason,
            sites,
        } => {
            check_metadata(names, &row.equation, &name, problems);
            if row.tier != 2 {
                problems.push(format!("{name}: a row that is only stated is of tier {}, not 2: it is never generated, and a tier-1 row is", row.tier));
            }
            if reason.is_empty() {
                problems.push(format!("{name}: the row is only stated and says no reason"));
            }
            for (index, site) in sites.iter().enumerate() {
                let text = site.equation.as_deref().unwrap_or(&row.equation);
                let stated = match Equation::parse(text) {
                    Ok(stated) => stated,
                    Err(problem) => {
                        problems.push(format!("{name}: call site {index}: {problem}"));
                        continue;
                    }
                };
                check_metadata(
                    &site.metadata,
                    text,
                    &format!("{name}, call site {index}"),
                    problems,
                );
                for role in [Role::A, Role::B] {
                    read_of(
                        role,
                        if role == Role::A { &site.a } else { &site.b },
                        stated.text(role),
                        &site.metadata,
                        domains,
                        systems,
                        tensors,
                        &format!("{name}, call site {index}"),
                        problems,
                    );
                }
            }
            Some(Realization::PlanOnly {
                reason: reason.clone(),
                sites: sites.len(),
            })
        }
        RawRealization::Realized {
            metadata: names,
            r#loop,
            coefficient,
            a,
            b,
            alias,
            kc,
        } => {
            check_metadata(names, &row.equation, &name, problems);
            if row.tier != 1 {
                problems.push(format!(
                    "{name}: a realized row is of tier {}, not 1: tier 2 is never generated",
                    row.tier
                ));
            }
            if r#loop.is_empty() || coefficient.is_empty() {
                problems.push(format!("{name}: the realization says neither how the calls are made nor its coefficient"));
            }
            let a = read_of(
                Role::A,
                a,
                equation.text(Role::A),
                names,
                domains,
                systems,
                tensors,
                &name,
                problems,
            );
            let b = read_of(
                Role::B,
                b,
                equation.text(Role::B),
                names,
                domains,
                systems,
                tensors,
                &name,
                problems,
            );
            if let (Some(a), Some(b)) = (&a, &b) {
                if tensors[&a.tensor].system != tensors[&b.tensor].system {
                    problems.push(format!(
                        "{name}: operand A is read from {} and B from {}, of another system",
                        a.tensor, b.tensor
                    ));
                }
                // One array: the same parent, read axis for axis the same
                // way, at the same extents.  The operands' own labels may
                // differ: the route hands one T1 array as `ria` and as
                // `sjb`.
                let one = a.tensor == b.tensor
                    && a.conj == b.conj
                    && a.momenta == b.momenta
                    && a.sources == b.sources
                    && a.extents == b.extents;
                if one != *alias {
                    problems.push(format!(
                        "{name}: the realization says A and B are {} one array, and the reads {}",
                        if *alias { "" } else { "not" },
                        if one { "are" } else { "are not" }
                    ));
                }
            }
            for role in [Role::A, Role::B] {
                let read = [a.as_ref(), b.as_ref()][role.index()];
                let declared = row.operands.get(role);
                let Some(read) = read else { continue };
                match declared {
                    Some(operand) if operand.tensor == read.tensor && operand.view.is_none() => {}
                    Some(operand) => problems.push(format!(
                        "{name}: operand {} is declared {:?}, but the realization reads {} with the conjugate written out",
                        role.name(),
                        (operand.tensor.as_str(), operand.view.map(View::name)),
                        read.tensor
                    )),
                    None => problems.push(format!(
                        "{name}: the realization reads an operand {}, which the row does not name",
                        role.name()
                    )),
                }
                let counted = [
                    row.operand_bytes.a,
                    row.operand_bytes.b,
                    row.operand_bytes.c,
                ][role.index()];
                if read.bytes != counted {
                    problems.push(format!(
                        "{name}: the realization builds {} bytes of operand {}, the row counts {counted}",
                        read.bytes,
                        role.name()
                    ));
                }
            }
            if row.operands.c.is_some() {
                problems.push(format!("{name}: a realized row names an output tensor"));
            }
            let sector = kc.as_ref().map(|of| Sector {
                name: "kc".to_string(),
                of: resolve(
                    of,
                    "",
                    names,
                    &mut Vec::new(),
                    &format!("{name}: the sector"),
                    problems,
                ),
            });
            if sector.is_some() && !names.iter().any(|n| n == "kc") {
                problems.push(format!("{name}: the realization gives the k-point of the metadata kc, which the call's metadata does not name"));
            }
            Some(Realization::Realized(Box::new(Realized {
                metadata: names.clone(),
                calls: r#loop.clone(),
                coefficient: coefficient.clone(),
                a: a?,
                b: b?,
                alias: *alias,
                sector,
            })))
        }
    }
}

/// The names of a call's metadata: none empty, no two equal, and none a
/// label of the equation it belongs to.
fn check_metadata(names: &[String], equation: &str, where_: &str, problems: &mut Vec<String>) {
    let labels: Vec<char> = equation
        .split("->")
        .next()
        .unwrap_or("")
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    if names.iter().any(String::is_empty) {
        problems.push(format!("{where_}: a name of the call's metadata is empty"));
    }
    let mut distinct = names.to_vec();
    distinct.sort();
    distinct.dedup();
    if distinct.len() != names.len() {
        problems.push(format!(
            "{where_}: the names of the call's metadata {names:?} are not distinct"
        ));
    }
    if let Some(label) = names
        .iter()
        .find(|label| label.chars().count() == 1 && labels.contains(&label.chars().next().unwrap()))
    {
        problems.push(format!(
            "{where_}: {label:?} is a name of the call's metadata and a label of the equation"
        ));
    }
}

/// One operand of a realized call or of a stated call site: resolved
/// against the operand's labels and the call's metadata, and checked against
/// its tensor, its equation and its system.
fn read_of(
    role: Role,
    raw: &RawRead,
    labels: &str,
    metadata: &[String],
    domains: &[(char, String)],
    systems: &BTreeMap<String, BTreeMap<String, u64>>,
    tensors: &BTreeMap<String, Tensor>,
    where_: &str,
    problems: &mut Vec<String>,
) -> Option<Read> {
    let operand: Vec<char> = labels.chars().collect();
    if raw.labels != labels {
        problems.push(format!(
            "{where_}: operand {}: the realization has labels {:?}, the equation's are {labels:?}",
            role.name(),
            raw.labels
        ));
        return None;
    }
    let Some(tensor) = tensors.get(&raw.tensor) else {
        problems.push(format!(
            "{where_}: operand {}: read from the undefined tensor {}",
            role.name(),
            raw.tensor
        ));
        return None;
    };
    // Names the operand and the tensor it reads in every problem below.
    macro_rules! refuse {
        ($what:expr $(,)?) => {
            refused(problems, where_, role, &raw.tensor, $what)
        };
    }
    let Some(parent) = tensor.reference_extents.as_deref() else {
        refuse!("no reference extents".to_string());
        return None;
    };
    let axes = tensor
        .index_domains
        .as_deref()
        .and_then(|d| parse_domains(d).ok());
    let momenta = raw.momenta.len();
    match axes.as_deref() {
        Some(axes)
            if axes.len() == parent.len()
                && axes
                    .iter()
                    .enumerate()
                    .all(|(axis, (_, domain))| (domain == MOMENTUM) == (axis < momenta)) => {}
        _ => {
            let counted = axes.as_deref().map_or(0, |axes| {
                axes.iter().filter(|(_, domain)| domain == MOMENTUM).count()
            });
            refuse!(format!(
                "{momenta} momentum axes are indexed, of the {counted} it has"
            ));
            return None;
        }
    }
    if parent.len() != momenta + raw.axes.len() {
        refuse!(format!(
            "{} axes are indexed, of the {} it has",
            momenta + raw.axes.len(),
            parent.len()
        ));
        return None;
    }
    let extents: Option<Vec<u64>> = operand
        .iter()
        .map(|&label| {
            domains
                .iter()
                .find(|&&(seen, _)| seen == label)
                .and_then(|(_, domain)| systems.get(&tensor.system).and_then(|s| s.get(domain)))
                .copied()
        })
        .collect();
    match extents {
        Some(extents) if extents == raw.extents => {}
        Some(extents) => {
            refuse!(format!(
                "the extents {:?} are given, which the reference extents make {extents:?}",
                raw.extents
            ));
            return None;
        }
        None => {
            refuse!(
                "a label has no extent in the system, or the extents given are not one per label"
                    .to_string(),
            );
            return None;
        }
    }
    let extents = raw.extents.clone();
    let mut taken = Vec::new();
    let mut sources: Vec<Expr> = Vec::with_capacity(parent.len());
    for expr in &raw.momenta {
        sources.push(resolve(
            expr, labels, metadata, &mut taken, where_, problems,
        ));
    }
    let left: Vec<usize> = (0..operand.len())
        .filter(|position| !taken.contains(position))
        .collect();
    let mut block: Vec<usize> = Vec::with_capacity(raw.axes.len());
    for label in raw.axes.chars() {
        match operand.iter().position(|&found| found == label) {
            Some(position) if !block.contains(&position) && left.contains(&position) => {
                block.push(position);
            }
            _ => {
                let left: String = left.iter().map(|&p| operand[p]).collect();
                refuse!(format!(
                    "the block axes are read as {:?}; they are the operand's labels {left:?}",
                    raw.axes
                ));
                return None;
            }
        }
    }
    // Distinct: a label may feed more than one momentum axis.
    let mut leading = taken.clone();
    leading.sort_unstable();
    leading.dedup();
    if leading != (0..leading.len()).collect::<Vec<usize>>() {
        refuse!(
            "the labels its momentum axes read are not a leading part of the operand".to_string()
        );
    }
    let elements = extents
        .iter()
        .try_fold(1u64, |total, &extent| total.checked_mul(extent));
    if elements != Some(raw.elements) || Some(raw.bytes) != raw.elements.checked_mul(16) {
        refuse!(format!(
            "{} elements of {} bytes are stated, where the extents give {elements:?} elements of \
             16 bytes",
            raw.elements, raw.bytes
        ));
    }
    Some(Read {
        tensor: raw.tensor.clone(),
        labels: raw.labels.clone(),
        extents,
        conj: raw.conj,
        momenta,
        sources: sources
            .into_iter()
            .chain(block.into_iter().map(Expr::Label))
            .collect(),
        parent: parent.to_vec(),
        elements: raw.elements,
        bytes: raw.bytes,
    })
}

/// A problem of an operand's read: the call, the operand, the tensor and
/// what is wrong.
fn refused(problems: &mut Vec<String>, where_: &str, role: Role, tensor: &str, what: String) {
    problems.push(format!(
        "{where_}: operand {} reads {tensor}: {what}",
        role.name()
    ));
}

/// An index expression as stored, resolved: the Gamma point, the position
/// of a label of the operand, the position of a name of the call's metadata,
/// or `kconserv[a, b, c]` of three.  The operand's labels the expression
/// reads are collected in `taken`; one that resolves to nothing is named and
/// read as the Gamma point.
fn resolve(
    raw: &RawExpr,
    labels: &str,
    metadata: &[String],
    taken: &mut Vec<usize>,
    where_: &str,
    problems: &mut Vec<String>,
) -> Expr {
    macro_rules! refuse {
        ($what:expr $(,)?) => {{
            problems.push(format!("{where_}: the realization: {}", $what));
            Expr::Gamma
        }};
    }
    match raw {
        RawExpr::Name(text) => {
            if text == "0" {
                Expr::Gamma
            } else if let Some(position) = metadata.iter().position(|name| name == text) {
                Expr::Meta(position)
            } else if let Some(position) =
                labels.chars().position(|label| label.to_string() == *text)
            {
                taken.push(position);
                Expr::Label(position)
            } else {
                refuse!(format!(
                    "{text:?} is neither the Gamma point, a name of the call's metadata \
                     {metadata:?}, nor a label of {labels:?}"
                ))
            }
        }
        RawExpr::K(parts) => match parts.as_slice() {
            [RawExpr::Name(k), a, b, c] if k == "K" => Expr::K(
                Box::new(resolve(a, labels, metadata, taken, where_, problems)),
                Box::new(resolve(b, labels, metadata, taken, where_, problems)),
                Box::new(resolve(c, labels, metadata, taken, where_, problems)),
            ),
            _ => refuse!(format!("{parts:?} is not [\"K\", a, b, c]")),
        },
    }
}

/// The bundle index, checked against the rows and tensors it belongs to.
fn bundle_of(
    raw: &RawBundle,
    rows: &[Row],
    tensors: &BTreeMap<String, Tensor>,
    problems: &mut Vec<String>,
) -> BundleIndex {
    if !raw.layout.starts_with(BUNDLE_LAYOUT) {
        problems.push(format!(
            "the anchor bundle's layout is {:?}, not the canonical {:?}",
            raw.layout, BUNDLE_LAYOUT
        ));
    }
    let mut files: Vec<BundleFile> = Vec::with_capacity(raw.files.len());
    let mut names: BTreeSet<&str> = BTreeSet::new();
    let mut bytes = 0u64;
    for entry in &raw.files {
        let mut bad = |what: String| problems.push(format!("bundle file {}: {what}", entry.file));
        if !names.insert(entry.file.as_str()) {
            bad("named twice".to_string());
        }
        let Some(dtype) = DType::parse(&entry.dtype) else {
            bad(format!(
                "dtype {:?} is not complex128 or float64",
                entry.dtype
            ));
            continue;
        };
        let role = match entry.role {
            RawRole::A => Role::A,
            RawRole::B => Role::B,
            RawRole::C => Role::C,
        };
        let elements: u64 = entry.shape.iter().product();
        if elements.checked_mul(dtype.size() as u64) != Some(entry.bytes) {
            bad(format!(
                "{} elements of {} do not take {} bytes",
                elements,
                dtype.name(),
                entry.bytes
            ));
        }
        if entry.layout != BUNDLE_LAYOUT {
            bad(format!("layout {:?} is not the bundle's", entry.layout));
        }
        let lower_hex = |c: char| c.is_ascii_digit() || ('a'..='f').contains(&c);
        if entry.sha256.len() != 64 || !entry.sha256.chars().all(lower_hex) {
            bad("has no lower-case SHA-256".to_string());
        }
        match rows.iter().find(|row| row.name() == entry.row) {
            None => bad(format!("belongs to no row ({})", entry.row)),
            Some(row) => {
                if !row.anchor.eligible {
                    bad(format!("belongs to {}, which is not an anchor", entry.row));
                }
                let tag = (!entry.site.is_empty()).then_some(entry.site.as_str());
                match (entry.tensor.as_deref(), &row.operands[role.index()]) {
                    (Some(tensor), Some(operand)) => {
                        let wanted = SeedManifest::resolve(&operand.tensor, tag);
                        if wanted != tensor {
                            bad(format!(
                                "holds {tensor}, but operand {} of {} is {wanted} there",
                                role.name(),
                                entry.row
                            ));
                        }
                        if entry.view != operand.view {
                            bad(format!(
                                "is the view {:?}, but the row's operand is the view {:?}",
                                entry.view, operand.view
                            ));
                        }
                        if tensors
                            .get(tensor)
                            .and_then(|tensor| tensor.reference_extents.as_deref())
                            != Some(entry.shape.as_slice())
                        {
                            bad(format!(
                                "has shape {:?}, but the reference extents of {tensor} differ",
                                entry.shape
                            ));
                        }
                    }
                    (None, None) if role == Role::C => {}
                    (tensor, operand) => bad(format!(
                        "is the tensor {tensor:?} of an operand that is {operand:?}"
                    )),
                }
            }
        }
        bytes += entry.bytes;
        files.push(BundleFile {
            row: entry.row.clone(),
            site: entry.site.clone(),
            role,
            tensor: entry.tensor.clone(),
            recording: entry.recording.clone().unwrap_or_default(),
            view: entry.view,
            file: entry.file.clone(),
            shape: entry.shape.clone(),
            dtype,
            bytes: entry.bytes,
            sha256: entry.sha256.clone(),
            derived: entry.derived.clone(),
        });
    }
    if bytes != raw.total_bytes {
        problems.push(format!(
            "the anchor bundle's files take {bytes} bytes, not {}",
            raw.total_bytes
        ));
    }
    // An available anchor has a file for each of its operands, at its
    // canonical recorded site (at its one site-less call otherwise).
    for row in rows.iter().filter(|row| row.anchor.eligible) {
        let at: Vec<&str> = match row.canonical_call.site.as_deref() {
            Some(tag) => vec![tag],
            None => vec![""],
        };
        let complete = at.iter().all(|site| {
            Role::ALL.iter().all(|role| {
                row.operands[role.index()].is_none()
                    || files.iter().any(|file| {
                        file.row == row.name() && file.site == *site && file.role == *role
                    })
            })
        });
        if complete != row.anchor.available {
            problems.push(format!(
                "{}: anchor.available {} but {} of its operands is in the bundle",
                row.name(),
                row.anchor.available,
                if complete { "every" } else { "not every" }
            ));
        }
    }
    BundleIndex {
        name: raw.name.clone(),
        rule: raw.rule.clone(),
        total_bytes: raw.total_bytes,
        files,
    }
}

/// The coverage block, counted from the rows and tensors.
fn coverage_of(rows: &[Row], tensors: &BTreeMap<String, Tensor>, bundle: &BundleIndex) -> Coverage {
    let mut coverage = Coverage {
        rows: rows.len(),
        rows_by_provenance: BTreeMap::new(),
        rows_by_recording: BTreeMap::new(),
        tensors: tensors.len(),
        tensors_by_provenance: BTreeMap::new(),
        declared_by_basis_kind: BTreeMap::new(),
        declared_by_confidence: BTreeMap::new(),
        anchor_rows: 0,
        anchor_rows_with_every_operand_real: 0,
        anchor_rows_without_real_operands: Vec::new(),
        anchor_bundle_files: bundle.files.len(),
        anchor_bundle_bytes: bundle.total_bytes,
        anchor_footprint_bytes: 0,
        rows_by_realization: BTreeMap::new(),
        realized_operand_tensors: 0,
        canonical_call_selection: BTreeMap::new(),
        canonical_call_external_momentum: BTreeMap::new(),
        retired_sites: 0,
    };
    for row in rows {
        if let Some(realization) = &row.realization {
            *coverage
                .rows_by_realization
                .entry(realization.name())
                .or_default() += 1;
        }
        *coverage
            .rows_by_provenance
            .entry(row.scope_provenance)
            .or_default() += 1;
        *coverage
            .rows_by_recording
            .entry(row.recording.status)
            .or_default() += 1;
        *coverage
            .canonical_call_selection
            .entry(row.canonical_call.selection)
            .or_default() += 1;
        *coverage
            .canonical_call_external_momentum
            .entry(row.canonical_call.external_momentum)
            .or_default() += 1;
        coverage.retired_sites += row.retired_sites.len();
        if row.anchor.eligible {
            coverage.anchor_rows += 1;
            coverage.anchor_footprint_bytes += row.footprint_bytes;
            if row.anchor.available {
                coverage.anchor_rows_with_every_operand_real += 1;
            } else {
                coverage.anchor_rows_without_real_operands.push(row.name());
            }
        }
    }
    for tensor in tensors.values() {
        let provenance = &tensor.provenance;
        *coverage
            .tensors_by_provenance
            .entry(provenance.kind)
            .or_default() += 1;
        if let Some(kind) = provenance.basis_kind {
            *coverage.declared_by_basis_kind.entry(kind).or_default() += 1;
        }
        if let Some(confidence) = provenance.confidence {
            *coverage
                .declared_by_confidence
                .entry(confidence)
                .or_default() += 1;
        }
    }
    let mut read: Vec<&str> = rows
        .iter()
        .filter_map(|row| match &row.realization {
            Some(Realization::Realized(realized)) => Some([&realized.a.tensor, &realized.b.tensor]),
            _ => None,
        })
        .flatten()
        .map(String::as_str)
        .collect();
    read.sort_unstable();
    read.dedup();
    coverage.realized_operand_tensors = read.len();
    coverage
}

/// Whether the manifest's account of itself is what was counted.
fn check_coverage(stated: &RawCoverage, counted: &Coverage, problems: &mut Vec<String>) {
    let mut expect = |what: &str, ok: bool| {
        if !ok {
            problems.push(format!("coverage.{what} is not what the manifest holds"));
        }
    };
    expect("rows", stated.rows == counted.rows);
    expect("tensors", stated.tensors == counted.tensors);
    expect(
        "rows_by_provenance",
        same_counts(
            &stated.rows_by_provenance,
            &counted.rows_by_provenance,
            |k| k.name(),
        ),
    );
    expect(
        "rows_by_recording",
        same_counts(&stated.rows_by_recording, &counted.rows_by_recording, |k| {
            k.name()
        }),
    );
    expect(
        "tensors_by_provenance",
        same_counts(
            &stated.tensors_by_provenance,
            &counted.tensors_by_provenance,
            |k| k.name(),
        ),
    );
    expect(
        "declared_by_basis_kind",
        same_counts(
            &stated.declared_by_basis_kind,
            &counted.declared_by_basis_kind,
            |k| k.name(),
        ),
    );
    expect(
        "declared_by_confidence",
        same_counts(
            &stated.declared_by_confidence,
            &counted.declared_by_confidence,
            |k| k.name(),
        ),
    );
    expect("anchor_rows", stated.anchor_rows == counted.anchor_rows);
    expect(
        "anchor_rows_with_every_operand_real",
        stated.anchor_rows_with_every_operand_real == counted.anchor_rows_with_every_operand_real,
    );
    expect(
        "anchor_rows_without_real_operands",
        stated.anchor_rows_without_real_operands == counted.anchor_rows_without_real_operands,
    );
    expect(
        "anchor_bundle_files",
        stated.anchor_bundle_files == counted.anchor_bundle_files,
    );
    expect(
        "anchor_bundle_bytes",
        stated.anchor_bundle_bytes == counted.anchor_bundle_bytes,
    );
    expect(
        "anchor_footprint_bytes",
        stated.anchor_footprint_bytes == counted.anchor_footprint_bytes,
    );
    expect(
        "rows_by_realization",
        same_counts(
            &stated.rows_by_realization,
            &counted.rows_by_realization,
            |k| k,
        ),
    );
    expect(
        "realized_operand_tensors",
        stated.realized_operand_tensors == counted.realized_operand_tensors,
    );
    expect(
        "canonical_call_selection",
        same_counts(
            &stated.canonical_call_selection,
            &counted.canonical_call_selection,
            |k| k.name(),
        ),
    );
    expect(
        "canonical_call_external_momentum",
        same_counts(
            &stated.canonical_call_external_momentum,
            &counted.canonical_call_external_momentum,
            |k| k.name(),
        ),
    );
    expect(
        "retired_sites",
        stated.retired_sites == counted.retired_sites,
    );
}

/// A map keyed by the manifest's names against one keyed by the kinds.
fn same_counts<K>(
    stated: &BTreeMap<String, usize>,
    counted: &BTreeMap<K, usize>,
    name: impl Fn(K) -> &'static str,
) -> bool
where
    K: Copy + Ord,
{
    stated.len() == counted.len()
        && counted
            .iter()
            .all(|(&kind, &count)| stated.get(name(kind)) == Some(&count))
}
