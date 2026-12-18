use std::collections::BTreeMap;

use super::specs::MOMENTUM;
use super::specs::{SpecExpr, SpecRead, SpecRealization};
use super::types::*;

/// One operand of a realized call or of a stated call site: resolved
/// against the operand's labels and the call's metadata, and checked against
/// its tensor, its equation and its system.
fn read_of(
    role: Role,
    raw: &SpecRead,
    labels: &'static str,
    metadata: &[&str],
    domains: &[(char, &'static str)],
    systems: &BTreeMap<String, BTreeMap<String, u64>>,
    tensors: &BTreeMap<String, Tensor>,
    counted: Option<u64>,
    where_: &str,
    problems: &mut Vec<String>,
) -> Option<Read> {
    let operand: Vec<char> = labels.chars().collect();
    let Some(tensor) = tensors.get(raw.tensor) else {
        problems.push(format!(
            "{where_}: operand {}: read from the undefined tensor {}",
            role.name(),
            raw.tensor
        ));
        return None;
    };
    macro_rules! refuse {
        ($what:expr $(,)?) => {
            refused(problems, where_, role, &raw.tensor, $what)
        };
    }
    let parent: &[u64] = &tensor.extents;
    let Some(axes) = tensor.index_domains.as_deref() else {
        refuse!("no index domains: a side file is not a parent".to_string());
        return None;
    };
    let momenta = raw.momenta.len();
    if axes.len() != parent.len()
        || !axes
            .iter()
            .enumerate()
            .all(|(axis, (_, domain))| (*domain == MOMENTUM) == (axis < momenta))
    {
        let counted = axes
            .iter()
            .filter(|&&(_, domain)| domain == MOMENTUM)
            .count();
        refuse!(format!(
            "{momenta} momentum axes are indexed, of the {counted} it has"
        ));
        return None;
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
                .and_then(|(_, domain)| systems.get(&tensor.system).and_then(|s| s.get(*domain)))
                .copied()
        })
        .collect();
    let Some(extents) = extents else {
        refuse!("a label has no extent in the system".to_string());
        return None;
    };
    let mut taken = Vec::new();
    let mut sources: Vec<Expr> = Vec::with_capacity(parent.len());
    for expr in raw.momenta {
        sources.push(resolve(
            *expr, labels, metadata, &mut taken, where_, problems,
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
        return None;
    }
    let elements = extents
        .iter()
        .try_fold(1u64, |total, &extent| total.checked_mul(extent));
    let Some(elements) = elements else {
        refuse!("the operand's elements do not fit 64 bits".to_string());
        return None;
    };
    let Some(bytes) = elements.checked_mul(BYTES_PER_ELEMENT) else {
        refuse!("the operand's bytes do not fit 64 bits".to_string());
        return None;
    };
    if let Some(counted) = counted {
        if bytes != counted {
            refuse!(format!(
                "the realization builds {bytes} bytes of operand {}, the row counts {counted}",
                role.name()
            ));
            return None;
        }
    }
    Some(Read {
        tensor: raw.tensor,
        labels,
        extents,
        conj: raw.conj,
        momenta,
        sources: sources
            .into_iter()
            .chain(block.into_iter().map(Expr::Label))
            .collect(),
        parent: parent.to_vec(),
        elements,
        bytes,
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

/// The names of a call's metadata: none empty, no two equal, and none a
/// label of the equation it belongs to.
fn check_metadata(names: &[&str], equation: &str, where_: &str, problems: &mut Vec<String>) {
    let labels: Vec<char> = equation
        .split("->")
        .next()
        .unwrap_or("")
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    if names.iter().any(|name| name.is_empty()) {
        problems.push(format!("{where_}: a name of the call's metadata is empty"));
    }
    let mut distinct = names.to_vec();
    distinct.sort_unstable();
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

/// A row's realization, checked against its equation, its labels' extents
/// and its tensors; `None` where the row has none.
pub(super) fn realization_of(
    raw: &SpecRealization,
    name: &str,
    tier: u8,
    equation: &Equation,
    domains: &[(char, &'static str)],
    systems: &BTreeMap<String, BTreeMap<String, u64>>,
    tensors: &BTreeMap<String, Tensor>,
    numbers: &Numbers,
    operands: &[Option<OperandRef>; 3],
    problems: &mut Vec<String>,
) -> Option<Realization> {
    let counted = numbers.operand_bytes;
    match raw {
        SpecRealization::PlanOnly {
            metadata: names,
            reason,
            sites,
        } => {
            check_metadata(names, &equation.to_string(), name, problems);
            if tier != 2 {
                problems.push(format!("{name}: a row that is only stated is of tier {tier}, not 2: it is never generated, and a tier-1 row is"));
            }
            if reason.is_empty() {
                problems.push(format!("{name}: the row is only stated and says no reason"));
            }
            for (index, site) in sites.iter().enumerate() {
                let stated = match site.equation {
                    Some(text) => match Equation::split(text) {
                        Ok(stated) => stated,
                        Err(problem) => {
                            problems.push(format!("{name}: call site {index}: {problem}"));
                            continue;
                        }
                    },
                    None => *equation,
                };
                let text = site
                    .equation
                    .map_or_else(|| equation.to_string(), str::to_string);
                check_metadata(
                    site.metadata,
                    &text,
                    &format!("{name}, call site {index}"),
                    problems,
                );
                for role in [Role::A, Role::B] {
                    read_of(
                        role,
                        if role == Role::A { &site.a } else { &site.b },
                        stated.text(role),
                        site.metadata,
                        domains,
                        systems,
                        tensors,
                        None,
                        &format!("{name}, call site {index}"),
                        problems,
                    );
                }
            }
            Some(Realization::PlanOnly {
                reason,
                sites: sites.len(),
            })
        }
        SpecRealization::Realized {
            metadata: names,
            r#loop,
            coefficient,
            a,
            b,
            alias,
            kc,
        } => {
            check_metadata(names, &equation.to_string(), name, problems);
            if tier != 1 {
                problems.push(format!(
                    "{name}: a realized row is of tier {tier}, not 1: tier 2 is never generated"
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
                Some(counted[0]),
                name,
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
                Some(counted[1]),
                name,
                problems,
            );
            if let (Some(a), Some(b)) = (&a, &b) {
                if tensors[a.tensor].system != tensors[b.tensor].system {
                    problems.push(format!(
                        "{name}: operand A is read from {} and B from {}, of another system",
                        a.tensor, b.tensor
                    ));
                }
                // One array: the same parent, read axis for axis the same
                // way, at the same extents.  The operands' own labels may
                // differ: the route hands one T1 array as `ria` and as `sjb`.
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
                let Some(read) = read else { continue };
                match operands[role.index()].as_ref() {
                    Some(operand) if operand.tensor == read.tensor && operand.view.is_none() => {}
                    Some(operand) => problems.push(format!(
                        "{name}: operand {} is declared {:?}, but the realization reads {} with the conjugate written out",
                        role.name(),
                        (operand.tensor, operand.view.map(View::name)),
                        read.tensor
                    )),
                    None => problems.push(format!(
                        "{name}: the realization reads an operand {}, which the row does not name",
                        role.name()
                    )),
                }
            }
            if operands[Role::C.index()].is_some() {
                problems.push(format!("{name}: a realized row names an output tensor"));
            }
            let sector = kc.map(|of| Sector {
                name: "kc",
                of: resolve(
                    *of,
                    "",
                    names,
                    &mut Vec::new(),
                    &format!("{name}: the sector"),
                    problems,
                ),
            });
            if sector.is_some() && !names.contains(&"kc") {
                problems.push(format!("{name}: the realization gives the k-point of the metadata kc, which the call's metadata does not name"));
            }
            Some(Realization::Realized(Box::new(Realized {
                metadata: names.to_vec(),
                calls: r#loop,
                coefficient,
                a: a?,
                b: b?,
                alias: *alias,
                sector,
            })))
        }
    }
}

/// An index expression as stored, resolved: the Gamma point, the position
/// of a label of the operand, the position of a name of the call's metadata,
/// or `kconserv[a, b, c]` of three.  The operand's labels the expression
/// reads are collected in `taken`; one that resolves to nothing is named and
/// read as the Gamma point.
fn resolve(
    raw: SpecExpr,
    labels: &str,
    metadata: &[&str],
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
        SpecExpr::Name(text) => {
            if text == "0" {
                Expr::Gamma
            } else if let Some(position) = metadata.iter().position(|name| **name == *text) {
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
        SpecExpr::K(parts) => match parts {
            [SpecExpr::Name(k), a, b, c] if *k == "K" => Expr::K(
                Box::new(resolve(*a, labels, metadata, taken, where_, problems)),
                Box::new(resolve(*b, labels, metadata, taken, where_, problems)),
                Box::new(resolve(*c, labels, metadata, taken, where_, problems)),
            ),
            _ => refuse!(format!("{parts:?} is not [\"K\", a, b, c]")),
        },
    }
}
