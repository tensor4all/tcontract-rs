//! ZQCBench's L2 control spelling and its small layout adapter.
//!
//! Axis orders themselves are [`crate::layout::LayoutOrder`], shared with
//! tcbench. This module only accounts for zqcbench's row-major reference store
//! and translates explicit per-operand orders; it has no second layout taxonomy.

use tcontract_bench::seed::generator::DType;
use tcontract_bench::seed::solver::{DomainPolicy, ExtentTarget};

use crate::corpus::Case;
use crate::layout::{self, LayoutOrder, Permute};

/// ZQCBench's declared abstract domains, not label-name heuristics.
pub const ZQC_POLICY: DomainPolicy = DomainPolicy {
    occupied: "o",
    virtual_: "v",
    auxiliary: "naux",
    momentum: "nk",
    scalable: &["o", "v", "ao", "nso", "naux", "nk"],
    fixed: &["component"],
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlKind {
    Scale,
    Work,
    Footprint,
    Aspect,
    Layout,
    DType,
}

impl ControlKind {
    pub fn name(self) -> &'static str {
        match self {
            ControlKind::Scale => "scale",
            ControlKind::Work => "work",
            ControlKind::Footprint => "footprint",
            ControlKind::Aspect => "aspect",
            ControlKind::Layout => "layout",
            ControlKind::DType => "dtype",
        }
    }

    fn has_extent_target(self) -> bool {
        matches!(
            self,
            ControlKind::Scale | ControlKind::Work | ControlKind::Footprint | ControlKind::Aspect
        )
    }
}

/// A layout request before its per-case labels become axis positions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayoutRequest {
    /// ZQCBench's reference row-major store.
    Base,
    /// The old L2 spelling: only B changes from row-major to column-major.
    ReverseB,
    /// Reverse every operand relative to the row-major reference store.
    Reverse,
    /// Rotate all operands once through the shared interleaved family.
    Interleaved,
    /// One raw zero-based member of the shared grouped family, rebased to ZQCBench.
    /// Indices are row-local compatibility labels, not stable cross-row probes.
    Grouped(usize),
    Canonical,
    Explicit {
        a: String,
        b: String,
        c: String,
    },
}

impl LayoutRequest {
    /// Parse `base`, `reverse-b`, `reverse`, `interleaved`, `grouped:N`,
    /// `canonical`, or `a=…;b=…;c=…` (labels fastest first).
    ///
    /// # Errors
    ///
    /// [`ControlError::Invalid`] for an unknown name, malformed grouped index,
    /// missing/duplicate role, or unexpected field.
    pub fn parse(text: &str) -> Result<Self, ControlError> {
        let text = text.trim();
        if let Some(index) = text.strip_prefix("grouped:") {
            return index.parse().map(LayoutRequest::Grouped).map_err(|_| {
                ControlError::Invalid(format!(
                    "layout {text:?}: grouped index is not a non-negative integer"
                ))
            });
        }
        let request = match text {
            "base" | "row-major" => LayoutRequest::Base,
            "reverse-b" | "reverse_b" => LayoutRequest::ReverseB,
            "reverse" => LayoutRequest::Reverse,
            "interleaved" => LayoutRequest::Interleaved,
            "canonical" | "aligned" => LayoutRequest::Canonical,
            _ => {
                let mut labels = [None, None, None];
                for part in text.split(';') {
                    let (role, value) = part.trim().split_once('=').ok_or_else(|| {
                        ControlError::Invalid(format!("layout {text:?}: expected a=…;b=…;c=…"))
                    })?;
                    let index = match role {
                        "a" => 0,
                        "b" => 1,
                        "c" => 2,
                        _ => {
                            return Err(ControlError::Invalid(format!(
                                "layout {text:?}: unknown role {role:?}"
                            )))
                        }
                    };
                    if labels[index].replace(value.to_string()).is_some() {
                        return Err(ControlError::Invalid(format!(
                            "layout {text:?}: role {role} is named twice"
                        )));
                    }
                }
                let [Some(a), Some(b), Some(c)] = labels else {
                    return Err(ControlError::Invalid(format!(
                        "layout {text:?}: expected a=…;b=…;c=…"
                    )));
                };
                LayoutRequest::Explicit { a, b, c }
            }
        };
        Ok(request)
    }

    pub fn name(&self) -> String {
        match self {
            LayoutRequest::Base => "base".to_string(),
            LayoutRequest::ReverseB => "reverse-b".to_string(),
            LayoutRequest::Reverse => "reverse".to_string(),
            LayoutRequest::Interleaved => "interleaved".to_string(),
            LayoutRequest::Grouped(index) => format!("grouped:{index}"),
            LayoutRequest::Canonical => "canonical".to_string(),
            LayoutRequest::Explicit { a, b, c } => {
                format!("explicit:a={a};b={b};c={c}")
            }
        }
    }

    /// Resolve and validate the per-operand permutations for `case`.
    ///
    /// # Errors
    ///
    /// Returns [`ControlError::NotApplicable`] when grouped/canonical taxonomy
    /// cannot classify an axis, [`ControlError::InvalidLayout`] for a malformed
    /// explicit permutation, and [`ControlError::Invalid`] for a grouped index
    /// outside the shared family.
    pub fn resolve(&self, case: &Case) -> Result<LayoutOrder, ControlError> {
        let base = base_order(case);
        let order = match self {
            LayoutRequest::Base => base,
            LayoutRequest::ReverseB => LayoutOrder {
                a: base.a,
                b: (0..case.b.len()).collect(),
                c: base.c,
            },
            LayoutRequest::Reverse => LayoutOrder::base(case),
            LayoutRequest::Interleaved => {
                let variant = layout::variants(case, Permute::Interleaved)
                    .last()
                    .cloned()
                    .ok_or_else(|| {
                        ControlError::Invalid("interleaved family is empty".to_string())
                    })?;
                relative_to_base(&base, &variant)
            }
            LayoutRequest::Grouped(index) => {
                let grouped = layout::role_variants(case, Permute::Grouped)
                    .ok_or_else(|| taxonomy_not_applicable(case, "grouped"))?;
                let variant = grouped.get(*index).ok_or_else(|| {
                    ControlError::Invalid(format!(
                        "grouped index {index} is outside the {} raw role-group combinations",
                        grouped.len()
                    ))
                })?;
                relative_to_base(&base, variant)
            }
            LayoutRequest::Canonical => {
                let variant = layout::role_variants(case, Permute::Canonical)
                    .and_then(|orders| orders.into_iter().next())
                    .ok_or_else(|| taxonomy_not_applicable(case, "canonical"))?;
                relative_to_base(&base, &variant)
            }
            LayoutRequest::Explicit { a, b, c } => {
                let positions =
                    |text: &str, labels: &str, role: &str| -> Result<Vec<usize>, ControlError> {
                        text.chars()
                            .map(|label| {
                                labels
                                    .chars()
                                    .position(|seen| seen == label)
                                    .ok_or_else(|| ControlError::InvalidLayout {
                                        case: case.name,
                                        layout: self.name(),
                                        reason: format!(
                                        "label {label} is not an axis of {role} operand {labels:?}"
                                    ),
                                    })
                            })
                            .collect()
                    };
                LayoutOrder {
                    a: positions(a, case.a, "A")?,
                    b: positions(b, case.b, "B")?,
                    c: positions(c, case.c, "C")?,
                }
            }
        };
        if !order.is_valid(case) {
            return Err(ControlError::InvalidLayout {
                case: case.name,
                layout: self.name(),
                reason: "each role must contain every equation label exactly once".to_string(),
            });
        }
        Ok(order)
    }

    /// How this named request relates to the first named preset with the same
    /// realized order. The request remains a declared cell even when duplicated.
    pub fn relation(&self, order: &LayoutOrder, case: &Case) -> String {
        if *self == LayoutRequest::Base {
            return "base".to_string();
        }
        if *order == base_order(case) {
            return "same_as_base".to_string();
        }
        let mut presets = vec![
            LayoutRequest::Reverse,
            LayoutRequest::Interleaved,
            LayoutRequest::Canonical,
        ];
        if let Some(grouped) = layout::role_variants(case, Permute::Grouped) {
            presets.extend((0..grouped.len()).map(LayoutRequest::Grouped));
        }
        for preset in presets.into_iter().take_while(|preset| preset != self) {
            if preset
                .resolve(case)
                .is_ok_and(|candidate| candidate == *order)
            {
                return format!("duplicate_of:{}", preset.name());
            }
        }
        "distinct".to_string()
    }
}

fn taxonomy_not_applicable(case: &Case, layout: &str) -> ControlError {
    ControlError::NotApplicable {
        case: case.name,
        layout: layout.to_string(),
        reason: "an axis lies outside the m/n/k role taxonomy (batch, outer-product or one-operand axis)"
            .to_string(),
    }
}

/// The absolute order of the reference row-major store. `LayoutOrder` lists
/// fastest axes first, hence the reversal of equation order.
pub fn base_order(case: &Case) -> LayoutOrder {
    let order = |text: &str| (0..text.len()).rev().collect();
    LayoutOrder {
        a: order(case.a),
        b: order(case.b),
        c: order(case.c),
    }
}

/// Shared variants permute an identity base. Compose one with ZQCBench's real
/// base so position `k` holds base position `variant[k]`.
fn relative_to_base(base: &LayoutOrder, variant: &LayoutOrder) -> LayoutOrder {
    let apply = |base: &[usize], variant: &[usize]| {
        variant.iter().map(|&position| base[position]).collect()
    };
    LayoutOrder {
        a: apply(&base.a, &variant.a),
        b: apply(&base.b, &variant.b),
        c: apply(&base.c, &variant.c),
    }
}

/// One diagnostic control and its fixed base inputs.
#[derive(Clone, Debug)]
pub struct Control {
    pub kind: ControlKind,
    pub extent: Option<ExtentTarget>,
    pub base: Option<ExtentTarget>,
    pub layout: LayoutRequest,
    pub dtype: Option<DType>,
    legacy: bool,
}

impl Control {
    /// The old `--l2 FACTOR` contract.
    pub fn legacy(factor: f64) -> Self {
        Control {
            kind: ControlKind::Scale,
            extent: Some(ExtentTarget::Scale(factor)),
            base: None,
            layout: LayoutRequest::ReverseB,
            dtype: None,
            legacy: true,
        }
    }

    /// Parse one `--control` value.
    ///
    /// # Errors
    ///
    /// [`ControlError::Invalid`] for malformed or unknown controls and values;
    /// layout parsing uses the same variant for malformed order declarations.
    pub fn parse(text: &str) -> Result<Self, ControlError> {
        let (name, value) = text.split_once('=').ok_or_else(|| {
            ControlError::Invalid(format!(
                "control {text:?}: expected scale=F|work=N|footprint=N|aspect=R|layout=ORDER|dtype=c64|f64"
            ))
        })?;
        let number = || {
            value
                .parse::<f64>()
                .map_err(|_| ControlError::Invalid(format!("control {text:?}: expected a number")))
        };
        let whole = || {
            value.parse::<u64>().map_err(|_| {
                ControlError::Invalid(format!("control {text:?}: expected a positive integer"))
            })
        };
        let mut control = Control {
            kind: ControlKind::Scale,
            extent: None,
            base: None,
            layout: LayoutRequest::Base,
            dtype: None,
            legacy: false,
        };
        match name.trim().to_ascii_lowercase().as_str() {
            "scale" => {
                control.kind = ControlKind::Scale;
                control.extent = Some(ExtentTarget::Scale(number()?));
            }
            "work" | "mac" => {
                control.kind = ControlKind::Work;
                control.extent = Some(ExtentTarget::Work(whole()?));
            }
            "footprint" | "mem" => {
                control.kind = ControlKind::Footprint;
                control.extent = Some(ExtentTarget::Footprint(whole()?));
            }
            "aspect" | "ov" => {
                control.kind = ControlKind::Aspect;
                control.extent = Some(ExtentTarget::Aspect { ratio: number()? });
            }
            "layout" => {
                control.kind = ControlKind::Layout;
                control.layout = LayoutRequest::parse(value)?;
            }
            "dtype" => {
                control.kind = ControlKind::DType;
                control.dtype = Some(DType::parse(value.trim()).ok_or_else(|| {
                    ControlError::Invalid(format!(
                        "control {text:?}: dtype must be c64 or f64"
                    ))
                })?);
            }
            _ => {
                return Err(ControlError::Invalid(format!(
                    "unknown control {name:?}; expected scale, work, footprint, aspect, layout or dtype"
                )))
            }
        }
        Ok(control)
    }

    /// Parse the extent-only value accepted by `--base`.
    ///
    /// # Errors
    ///
    /// [`ControlError::Invalid`] for malformed input or a layout/dtype target,
    /// which is not an extent base.
    pub fn parse_base(text: &str) -> Result<ExtentTarget, ControlError> {
        let control = Self::parse(text)?;
        if control.kind.has_extent_target() {
            if let Some(target) = control.extent {
                return Ok(target);
            }
        }
        Err(ControlError::Invalid(format!(
            "base {text:?}: expected scale=F, work=N, footprint=N or aspect=R"
        )))
    }

    /// Fix the extents beneath a layout or dtype control.
    ///
    /// # Errors
    ///
    /// [`ControlError::Invalid`] for an extent primary control or a second base.
    pub fn set_base(&mut self, base: ExtentTarget) -> Result<(), ControlError> {
        if self.kind.has_extent_target() || self.base.is_some() {
            return Err(ControlError::Invalid(
                "--base is accepted once, and only for --control layout or dtype".to_string(),
            ));
        }
        self.base = Some(base);
        Ok(())
    }

    pub fn is_legacy(&self) -> bool {
        self.legacy
    }

    /// The primary extent target, or the fixed base of layout/dtype.
    pub fn extent_target(&self) -> Option<ExtentTarget> {
        if self.kind.has_extent_target() {
            self.extent
        } else {
            self.base
        }
    }

    pub fn target(&self) -> String {
        match self.kind {
            ControlKind::Layout => self.layout.name(),
            ControlKind::DType => self.dtype_name().unwrap_or("").to_string(),
            _ => self
                .extent
                .map_or_else(|| "".to_string(), ExtentTarget::value),
        }
    }

    /// A diagnostic's complete identity: primary target, fixed base, cap/tier
    /// policy, and the actual or explicitly unresolved layout.
    pub fn id(&self, order: Option<&LayoutOrder>, case: &Case) -> String {
        let policy = if self.legacy {
            "legacy-reference"
        } else {
            "realized"
        };
        let mut id = format!(
            "l2={}:{};base={};policy={policy}",
            self.kind.name(),
            self.target(),
            self.base_evidence()
        );
        match (self.kind, order) {
            (ControlKind::Layout, Some(order)) => {
                id.push_str(&format!(";resolved={}", order.tag(case)));
            }
            (ControlKind::Layout, None) => {
                id.push_str(&format!(";unresolved={}", self.layout.name()));
            }
            (_, Some(order)) => id.push_str(&format!(";layout={}", order.tag(case))),
            (_, None) => id.push_str(";layout=unavailable"),
        }
        id
    }

    /// The actual layout tag, or the reason no layout was resolved. Shared by
    /// cell declaration and evidence so a blocked layout cannot borrow the base.
    pub fn layout_evidence(&self, order: Option<&LayoutOrder>, case: &Case) -> String {
        match order {
            Some(order) => order.tag(case),
            None if self.kind == ControlKind::Layout => {
                format!("not_applicable:{}", self.layout.name())
            }
            None => "unavailable".to_string(),
        }
    }

    pub fn base_evidence(&self) -> String {
        self.base.map_or_else(
            || "reference".to_string(),
            |base| format!("{}={}", base.name(), base.value()),
        )
    }

    pub fn dtype_name(&self) -> Option<&'static str> {
        self.dtype.map(|dtype| match dtype {
            DType::F64 => "f64",
            DType::C128 => "c64",
        })
    }
}

/// Invalid control syntax or a layout that does not apply to a case.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ControlError {
    #[error("{0}")]
    Invalid(String),
    #[error("layout {layout} is not applicable to {case}: {reason}")]
    NotApplicable {
        case: &'static str,
        layout: String,
        reason: String,
    },
    #[error("layout {layout} is invalid for {case}: {reason}")]
    InvalidLayout {
        case: &'static str,
        layout: String,
        reason: String,
    },
}

#[cfg(test)]
mod tests;
