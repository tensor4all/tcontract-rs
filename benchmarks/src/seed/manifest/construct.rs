use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use crate::seed::generator::DType;
use crate::seed::momentum::Mesh;
use crate::seed::scope::ScopeTable;
use crate::seed::static_corpus as statics;

use super::realize::realization_of;
use super::specs::MOMENTUM;
use super::types::*;

fn is_sha256(text: &str) -> bool {
    text.len() == 64
        && text
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

impl SeedManifest {
    /// The seed corpus the harness compiles in: built once from the
    /// generated static specs ([`crate::seed::static_corpus`]) by the same construction
    /// the manifest reader performed -- every extent, byte count and GEMM
    /// side derived here; a tensor's scope floats are checked from their
    /// exact bits when its scope is first prepared ([`Tensor::scope_spec`]).
    /// A problem in the generated data is a panic naming it: the data was
    /// checked when it was generated, and the static consistency tests hold
    /// the accepted counts.
    pub fn corpus() -> &'static SeedManifest {
        static CORPUS: OnceLock<SeedManifest> = OnceLock::new();
        CORPUS.get_or_init(construct)
    }

    /// The shared tensor-level facts of the compiled-in corpus, built once:
    /// the systems' extents, every tensor, the momentum (mesh and record
    /// binding) and the default base seed.  `seed-gen` works from this
    /// alone; it constructs none of the rows and no row numbers.
    pub fn tensor_registry() -> &'static TensorRegistry {
        static REGISTRY: OnceLock<TensorRegistry> = OnceLock::new();
        REGISTRY.get_or_init(construct_registry)
    }
}

/// The axes of a tensor from its index domains: the labels, and the extents
/// the system gives their domains; a problem names the label and the domain.
/// The corpus from the generated static specs ([`crate::seed::static_corpus`]).  The
/// construction is the manifest reader's, minus the JSON: the same extents,
/// bytes and GEMM sides are derived, the same checks are made, and a
/// problem is a panic naming it, because the data is not a file a user
/// handed over but reviewed source the generator wrote.
pub(super) fn construct() -> SeedManifest {
    let registry = construct_registry();
    let rows = corpus_rows(&registry);
    SeedManifest {
        base_seed_default: registry.base_seed_default,
        systems: registry.systems,
        tensors: registry.tensors,
        rows,
        momentum: registry.momentum,
    }
}

fn construct_registry() -> TensorRegistry {
    assert_eq!(
        statics::MOMENTUM_DOMAIN,
        MOMENTUM,
        "the generated momentum domain"
    );
    assert_eq!(
        statics::MOMENTUM_GAMMA_INDEX,
        0,
        "the generated Gamma point"
    );
    let mesh = Mesh::new(statics::MOMENTUM_MESH)
        .expect("the generated reference mesh is three positive extents");
    assert_eq!(mesh.nk(), statics::MOMENTUM_NK, "the generated momentum.nk");
    assert!(
        is_sha256(statics::MOMENTUM_RECORD.sha256),
        "the generated momentum.record.sha256 is not a 64-digit lowercase digest"
    );
    let mut problems = Vec::new();
    let systems: BTreeMap<String, BTreeMap<String, u64>> = statics::SYSTEMS
        .iter()
        .map(|(system, domains)| {
            (
                system.to_string(),
                domains
                    .iter()
                    .map(|(domain, extent)| (domain.to_string(), *extent))
                    .collect(),
            )
        })
        .collect();
    let mut tensors: BTreeMap<String, Tensor> = BTreeMap::new();
    for tensor in statics::TENSORS {
        let id = tensor.id;
        let system = id.split(':').next().unwrap_or_default().to_string();
        if !systems.contains_key(&system) {
            problems.push(format!("{id}: its system {system:?} has no extents"));
        }
        let mut tensor_problems = Vec::new();
        let (labels, extents, index_domains) = match (tensor.domains, tensor.labels) {
            (Some(domains), None) => axes_of(domains, &system, &systems, &mut tensor_problems)
                .unwrap_or_else(|| (String::new(), Vec::new(), Vec::new())),
            (None, Some(labels)) if !labels.is_empty() && !tensor.extents.is_empty() => {
                if labels.chars().count() != tensor.extents.len() {
                    tensor_problems.push(format!(
                        "{id}: {} axis names for {} extents",
                        labels.chars().count(),
                        tensor.extents.len()
                    ));
                }
                (labels.to_string(), tensor.extents.to_vec(), Vec::new())
            }
            _ => {
                tensor_problems.push(format!(
                    "{id}: a tensor has index domains, or labels and extents, and not both or \
                     neither"
                ));
                (String::new(), Vec::new(), Vec::new())
            }
        };
        let Some(scope) = statics::SCOPES.get(tensor.scope) else {
            problems.push(format!(
                "{id}: scope {} names none of the {} scope tables",
                tensor.scope,
                statics::SCOPES.len()
            ));
            continue;
        };
        let table = ScopeTable {
            elements: None,
            denormal_frac: None,
            nonfinite: None,
            max_abs: None,
            rms: None,
            zero_frac: f64::from_bits(scope.zero_bits),
            im_frac: f64::from_bits(scope.im_bits),
            exactly_real: scope.exactly_real,
            abs_quantiles: None,
            abs_quantiles_log2: scope.quantiles.map(|bits| {
                bits.iter()
                    .map(|bits| f64::from_bits(*bits))
                    .collect::<Vec<f64>>()
            }),
        };
        let structure = if scope.exactly_real {
            Structure::ExactlyReal
        } else {
            Structure::Complex
        };
        let storage_dtype = tensor.storage.and_then(|dtype| {
            DType::parse(dtype).or_else(|| {
                tensor_problems.push(format!("{id}: storage dtype {dtype:?} is not c64 or f64"));
                None
            })
        });
        problems.append(&mut tensor_problems);
        tensors.insert(
            id.to_string(),
            Tensor {
                system,
                labels,
                index_domains: match tensor.domains {
                    Some(_) if !index_domains.is_empty() => Some(index_domains),
                    _ => None,
                },
                extents,
                structure,
                table,
                storage_dtype,
            },
        );
    }

    if !problems.is_empty() {
        panic!(
            "the generated seed corpus is inconsistent:\n  {}",
            problems.join("\n  ")
        );
    }
    TensorRegistry {
        base_seed_default: statics::BASE_SEED_DEFAULT,
        systems,
        tensors,
        momentum: Momentum {
            domain: statics::MOMENTUM_DOMAIN.to_string(),
            mesh,
            gamma_index: statics::MOMENTUM_GAMMA_INDEX,
            record: RecordBinding {
                file: statics::MOMENTUM_RECORD.file.to_string(),
                schema: statics::MOMENTUM_RECORD.schema.to_string(),
                sha256: statics::MOMENTUM_RECORD.sha256.to_string(),
            },
        },
    }
}

// Test-only: how many times this thread has constructed the corpus's rows.
// Thread-local, so parallel tests that do construct the rows cannot disturb
// another thread's count; no production code reads it and no production
// cache is added.
#[cfg(test)]
thread_local! {
    static ROWS_CONSTRUCTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn note_rows_construction() {
    ROWS_CONSTRUCTIONS.with(|count| count.set(count.get() + 1));
}

#[cfg(test)]
pub(crate) fn rows_constructions_on_this_thread() -> usize {
    ROWS_CONSTRUCTIONS.with(|count| count.get())
}

/// The corpus's 70 rows with their derived numbers, built from the registry
/// instance passed in: the one construction path of the generated data's
/// rows, split from the registry's construction by ownership -- rows are
/// checked against the tensors and systems the registry holds.
/// `SeedManifest::corpus` composes the two; `seed-gen` never calls this.
pub fn corpus_rows(registry: &TensorRegistry) -> Vec<Row> {
    #[cfg(test)]
    note_rows_construction();
    let mut problems = Vec::new();
    let mut rows: Vec<Row> = Vec::with_capacity(statics::ROWS.len());
    let mut names = BTreeSet::new();
    for raw_row in statics::ROWS {
        let name = raw_row.name;
        let parts = name.split_once('/');
        if !parts.is_some_and(|(corpus, case)| {
            !corpus.is_empty() && !case.is_empty() && !case.contains('/')
        }) {
            problems.push(format!("{name}: a row is `corpus/case` of non-empty parts"));
        }
        if !names.insert(name) {
            problems.push(format!("{name}: two rows have one name"));
        }
        if !matches!(raw_row.tier, 1 | 2) {
            problems.push(format!("{name}: tier {} is not 1 or 2", raw_row.tier));
        }
        let mut row_problems = Vec::new();
        let equation = Equation::split(raw_row.equation);
        let domains = parse_domains(raw_row.domains);
        let mut operands: [Option<OperandRef>; 3] = [None, None, None];
        let mut operand_system: Option<String> = None;
        for role in Role::ALL {
            let Some(operand) = raw_row.operands[role.index()].as_ref() else {
                continue;
            };
            let at = format!("{name}: operand {}", role.name());
            match registry.tensors.get(operand.tensor) {
                Some(tensor) => {
                    // Every operand of a row is of one system, the one
                    // the row's extents are derived at: an operand of
                    // another system would be given extents that are not
                    // its own.  A realized row's operands are parents the
                    // realization reads a part of, checked there.
                    match &operand_system {
                        None => operand_system = Some(tensor.system.clone()),
                        Some(first) if raw_row.realization.is_none() && *first != tensor.system => {
                            row_problems.push(format!(
                                "{at} is {} of system {:?}, but the row's first operand is of \
                                 system {first:?}: a row's operands are of one system, the one \
                                 its extents are derived at",
                                operand.tensor, tensor.system
                            ));
                        }
                        Some(_) => {}
                    }
                    operands[role.index()] = Some(OperandRef {
                        tensor: operand.tensor,
                        view: operand.view,
                    });
                }
                None => row_problems.push(format!(
                    "{at} names the undefined tensor {}",
                    operand.tensor
                )),
            }
        }
        let Some(system) = operand_system else {
            problems.push(format!("{name}: a row names no operand of the manifest"));
            continue;
        };
        let base = match registry.systems.get(&system) {
            Some(base) => base,
            None => {
                problems.push(format!("{name}: its system {system:?} has no extents"));
                continue;
            }
        };
        let (equation, domains) = match (equation, domains) {
            (Ok(equation), Ok(domains)) => (equation, domains),
            (Err(problem), _) => {
                problems.push(format!("{name}: {problem}"));
                continue;
            }
            (_, Err(problem)) => {
                problems.push(format!("{name}: {problem}"));
                continue;
            }
        };
        let mut row = Row {
            name,
            equation,
            labels: domains.clone(),
            tier: raw_row.tier,
            system,
            operands,
            numbers: Numbers {
                operand_bytes: [0; 3],
                footprint: 0,
                peak: 0,
                gemm: Gemm {
                    m: 0,
                    n: 0,
                    k: 0,
                    batch: 0,
                },
                macs: 0,
            },
            realization: None,
        };
        let plan = match row.at(|domain| base.get(domain).copied()) {
            Ok(plan) => plan,
            Err(plan_problems) => {
                problems.extend(plan_problems);
                problems.append(&mut row_problems);
                continue;
            }
        };
        row.numbers = plan.numbers;
        // Every operand tensor has the extents of its labels; a realized
        // or stated row's operands are parents the realization reads a
        // part of, checked by the realization instead.
        for role in Role::ALL
            .into_iter()
            .filter(|_| raw_row.realization.is_none())
        {
            let Some(operand) = &row.operands[role.index()] else {
                continue;
            };
            let text = row.equation.text(role);
            let wanted: Option<Vec<u64>> = text
                .chars()
                .map(|label| {
                    plan.labels
                        .iter()
                        .find(|&&(found, _)| found == label)
                        .map(|&(_, n)| n)
                })
                .collect();
            let tensor = &registry.tensors[operand.tensor];
            if wanted.as_ref() != Some(&tensor.extents) {
                row_problems.push(format!(
                    "{name}: operand {} is {} with extents {:?}, but its labels {text:?} have \
                     {wanted:?} at the reference extents",
                    role.name(),
                    operand.tensor,
                    tensor.extents
                ));
            }
        }
        let realization = raw_row.realization.as_ref().and_then(|realization| {
            realization_of(
                realization,
                name,
                raw_row.tier,
                &row.equation,
                &domains,
                &registry.systems,
                &registry.tensors,
                &row.numbers,
                &row.operands,
                &mut row_problems,
            )
        });
        if !row_problems.is_empty() {
            problems.append(&mut row_problems);
            continue;
        }
        row.realization = realization;
        rows.push(row);
    }
    if !problems.is_empty() {
        panic!(
            "the generated seed corpus is inconsistent:\n  {}",
            problems.join("\n  ")
        );
    }
    rows
}

/// A tensor's axes from its index domains: its labels, the extents the
/// system gives their domains, and the domains themselves.
type Axes = (String, Vec<u64>, Vec<(char, &'static str)>);

fn axes_of(
    domains: &'static str,
    system: &str,
    systems: &BTreeMap<String, BTreeMap<String, u64>>,
    problems: &mut Vec<String>,
) -> Option<Axes> {
    let parsed = match parse_domains(domains) {
        Ok(parsed) => parsed,
        Err(problem) => {
            problems.push(problem);
            return None;
        }
    };
    let base = systems.get(system);
    let mut labels = String::new();
    let mut extents = Vec::with_capacity(parsed.len());
    for (label, domain) in &parsed {
        labels.push(*label);
        match base.and_then(|base| base.get(*domain)) {
            Some(&extent) if extent > 0 => extents.push(extent),
            Some(_) => problems.push(format!(
                "{system}: domain {domain} has extent 0, for label {label}"
            )),
            None => problems.push(format!(
                "label {label} of domain {domain:?} has no extent in system {system}"
            )),
        }
    }
    Some((labels, extents, parsed))
}

#[cfg(test)]
mod tests;
