use super::types::*;

impl Row {
    /// The call at the extents `extent_of` gives each domain: a realized
    /// row's operands are what its reads build; any other row's are its
    /// tensor per role, at the extents of the role's labels.  The numbers
    /// are derived from the same labels.
    ///
    /// # Errors
    ///
    /// Every reason the row's labels have no extents at this system.
    pub fn at(&self, extent_of: impl Fn(&str) -> Option<u64>) -> Result<SitePlan, Vec<String>> {
        let name = self.name;
        let refused = |problem: String| vec![format!("{name}: {problem}")];
        let mut labels: Vec<(char, u64)> = Vec::new();
        for role in [Role::C, Role::A, Role::B] {
            for label in self.equation.text(role).chars() {
                if labels.iter().any(|&(seen, _)| seen == label) {
                    continue;
                }
                let extent = self
                    .labels
                    .iter()
                    .find(|&&(found, _)| found == label)
                    .and_then(|&(_, domain)| extent_of(domain))
                    .ok_or_else(|| {
                        refused(format!(
                            "label {label} has no extent in system {}",
                            self.system
                        ))
                    })?;
                labels.push((label, extent));
            }
        }
        let of_labels = |text: &str| -> Vec<u64> {
            text.chars()
                .map(|label| {
                    labels
                        .iter()
                        .find(|&&(seen, _)| seen == label)
                        .map(|&(_, extent)| extent)
                        // Row::at filled every label of the equation.
                        .expect("a planned call has the extent of every label")
                })
                .collect()
        };
        let operands = match &self.realization {
            Some(Realization::Realized(realized)) => [
                Some(PlannedOperand {
                    tensor: realized.a.tensor,
                    view: None,
                    extents: of_labels(realized.a.labels),
                }),
                Some(PlannedOperand {
                    tensor: realized.b.tensor,
                    view: None,
                    extents: of_labels(realized.b.labels),
                }),
                None,
            ],
            _ => Role::ALL.map(|role| {
                self.operands[role.index()]
                    .as_ref()
                    .map(|operand| PlannedOperand {
                        tensor: operand.tensor,
                        view: operand.view,
                        extents: of_labels(self.equation.text(role)),
                    })
            }),
        };
        let numbers = Numbers::of(&self.equation, &labels).map_err(refused)?;
        Ok(SitePlan {
            name,
            equation: self.equation,
            labels,
            operands,
            numbers,
        })
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedOperand {
    pub tensor: &'static str,
    pub view: Option<View>,
    /// In the equation's label order for the role.
    pub extents: Vec<u64>,
}

/// A call resolved into what an engine runs, at given extents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SitePlan {
    /// `corpus/case`.
    pub name: &'static str,
    pub equation: Equation,
    /// Every label of the row and the extent it has, in order of first
    /// appearance over the output, A and B.
    pub labels: Vec<(char, u64)>,
    /// Per role: the tensor, its view and its extents; `None` where the
    /// manifest names no tensor for the role.
    pub operands: [Option<PlannedOperand>; 3],
    /// The row's numbers at this plan's extents.
    pub numbers: Numbers,
}

impl SitePlan {
    /// The extent of each of a role's labels, in the equation's order.  An
    /// operand that names no tensor — the output of most rows, or the scalar
    /// output of a scalar row — takes the extents of its labels.
    pub fn extents(&self, role: Role) -> Vec<u64> {
        match &self.operands[role.index()] {
            Some(operand) => operand.extents.clone(),
            None => self
                .equation
                .text(role)
                .chars()
                .map(|label| {
                    self.labels
                        .iter()
                        .find(|&&(found, _)| found == label)
                        .map(|&(_, n)| n)
                        // A call with a label that has no extent is refused.
                        .expect("a planned call has the extent of every label")
                })
                .collect(),
        }
    }

    /// The same planned call at the extents `scale` gives each of this
    /// plan's extents: the row, the equation, the operand tensors and their
    /// views stay as planned; every label extent and every stored operand
    /// extent is transformed, and the numbers are derived again from the
    /// scaled labels ([`Numbers::of`]).  A realized row's operands are
    /// transformed from the extents the plan already holds -- the per-label
    /// extents [`Row::at`] read -- so no read is reinterpreted and no
    /// operand extent is rebuilt from a row operand declaration.
    ///
    /// # Errors
    ///
    /// [`Numbers::of`]'s words: a scaled product does not fit 64 bits, or
    /// the sides do not multiply to the multiply-add count.
    pub fn with_extents(&self, scale: impl Fn(u64) -> u64) -> Result<SitePlan, Vec<String>> {
        let labels: Vec<(char, u64)> = self
            .labels
            .iter()
            .map(|&(label, extent)| (label, scale(extent)))
            .collect();
        let operands = std::array::from_fn(|index| {
            self.operands[index].clone().map(
                |PlannedOperand {
                     tensor,
                     view,
                     mut extents,
                 }| {
                    for extent in &mut extents {
                        *extent = scale(*extent);
                    }
                    PlannedOperand {
                        tensor,
                        view,
                        extents,
                    }
                },
            )
        });
        let numbers = Numbers::of(&self.equation, &labels)
            .map_err(|problem| vec![format!("{}: {problem}", self.name)])?;
        Ok(SitePlan {
            name: self.name,
            equation: self.equation,
            labels,
            operands,
            numbers,
        })
    }
}

impl SeedManifest {
    /// Resolves a row's call into the tensors and extents an engine runs, at
    /// the manifest's reference extents; otherwise, every reason it cannot.
    ///
    /// An operand's labels are the equation's, positionally: a tensor's own
    /// labels only name its stored axes.  The call is refused when a label
    /// has no reference extent, or a tensor's extents differ from the
    /// equation's (checked when the corpus is built); such a row is not
    /// generated, with any extents.
    pub fn plan(&self, index: usize) -> Result<SitePlan, Vec<String>> {
        let row = &self.rows[index];
        if let Some(Realization::PlanOnly { reason, sites }) = &row.realization {
            return Err(vec![format!(
                "{}: plan only, tier 2 ({sites} call site(s) stated): {reason}",
                row.name()
            )]);
        }
        let base = &self.systems[&row.system];
        row.at(|domain| base.get(domain).copied())
    }
}

#[cfg(test)]
mod tests;
