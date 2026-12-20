//! The operands of a realized call, built from their parents.
//!
//! A parent carries every momentum axis the route indexes its quantity by,
//! before its block axes, and is never held as an array: at the reference
//! extents a block is a few hundred megabytes and the whole parent of the
//! largest rows 14.7 GB, of which one call reads a slice.  What one call
//! reads is said by the row's realization, per operand ([`Read`]): the
//! k-point of each momentum axis as an expression of the operand's labels
//! and the call's metadata, and which label of the operand each block axis
//! carries.  An operand's element at a position is then a pure function of
//! the position -- which element of the parent it is -- and the generator
//! gives that element's value.  So the operand is built in place, and
//! nothing the size of a parent exists.
//!
//! A [`Mapping`] is the read resolved at one call.  The operand's positions
//! whose labels feed momentum axes come first (the reader refused a read
//! where they do not), so the operand is a sequence of *fibres*, each at
//! fixed coordinates of those positions, and within a fibre only block
//! positions move.  Where the operand carries the block's axes in the
//! parent's order, a fibre is a run of the parent that is contiguous and a
//! run of the operand that is ([`Run`]): it is filled by one call of the
//! generator over a canonical range, as a plain tensor is, and may be cut
//! further for the threads.  Where the operand carries them in another
//! order (the (T) rows), the fibre is filled into a block in the parent's
//! order and gathered by a permutation.
//!
//! What the route conjugates is built conjugated: the operand holds the
//! conjugated block, and an engine reads it plainly.
//!
//! The mapping is checked against the routes in the tests: every call the
//! corpus's record fixture holds (kept by the corpus repository, read from
//! a checkout through `ZQCBENCH_CALL_REALIZATIONS`, never vendored here) is
//! built again from the record's parents and compared with what the route
//! handed the binary.

use std::sync::{Mutex, OnceLock};

use tcontract_exec::Exec;

use crate::seed::generator::{fill_words, Operands, SeedElem, DEFAULT_CHUNK_ELEMS};
use crate::seed::manifest::{Expr, Read, Realized, SeedManifest};
use crate::seed::momentum::Mesh;
use crate::seed::philox::{tensor_key, Key};
use crate::seed::scope::ScopeSpec;
use crate::seed::SeedError;

/// A contiguous run of an operand that is a contiguous run of its parent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    /// Where the run starts in the operand.
    pub start: usize,
    pub len: usize,
    /// The parent's canonical index the run starts at.
    pub parent: u64,
}

/// How an operand's positions read their parent at one call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mapping {
    /// The operand's extents.
    pub extents: Vec<usize>,
    /// Per momentum axis of the parent, the operand's positions its
    /// k-point reads.
    pub depends: Vec<Vec<usize>>,
    momenta: Vec<Expr>,
    /// Per block axis of the parent, the operand's position whose label it
    /// carries.
    block: Vec<usize>,
    /// The parent's canonical strides.
    strides: Vec<usize>,
    /// How many of the operand's leading positions feed momentum axes.
    head: usize,
    /// Where the operand's block lies in another order than the parent's:
    /// per position of a fibre, its position in the parent's block.
    order: Option<Vec<usize>>,
    /// The fibres, in the operand's order: runs of the operand that are
    /// runs of the parent.
    pub runs: Vec<Run>,
}

impl Mapping {
    /// The read at a call: `metadata` are the k-points of the call's
    /// metadata names, in their order, and `mesh` the mesh they are k-points
    /// of (kconserv is derived from it).
    ///
    /// # Errors
    ///
    /// [`SeedError::Manifest`] when a momentum axis reads a metadata name
    /// or a k-point that is not there, when the operand's momentum labels
    /// are not a leading part of it, or when the operand or its parent does
    /// not fit the address space.
    pub fn new(read: &Read, metadata: &[u64], mesh: &Mesh) -> Result<Mapping, SeedError> {
        let refused = |what: String| {
            SeedError::Manifest(format!(
                "{} cannot be read as realized: {what}",
                read.tensor
            ))
        };
        let narrow = |extents: &[u64]| -> Result<Vec<usize>, SeedError> {
            extents
                .iter()
                .map(|&extent| {
                    usize::try_from(extent).map_err(|_| {
                        refused("an extent does not fit the address space".to_string())
                    })
                })
                .collect()
        };
        let extents = narrow(&read.extents)?;
        let parent = narrow(&read.parent)?;
        let product = |extents: &[usize]| -> Result<usize, SeedError> {
            extents.iter().try_fold(1usize, |total, &extent| {
                total
                    .checked_mul(extent)
                    .ok_or_else(|| refused("it does not fit the address space".to_string()))
            })
        };
        let (momenta, axes) = read.sources.split_at(read.momenta);
        if momenta.len() + axes.len() != parent.len() {
            return Err(refused(format!(
                "{} axes are indexed, of the {} it has",
                read.sources.len(),
                parent.len()
            )));
        }
        product(&parent)?;
        product(&extents)?;
        // The parent's canonical strides.
        let mut strides = vec![0usize; parent.len()];
        let mut stride = 1usize;
        for (slot, &extent) in strides.iter_mut().zip(&parent).rev() {
            *slot = stride;
            stride *= extent;
        }
        // What each momentum axis reads, and the operand's positions read.
        let mut depends = Vec::with_capacity(momenta.len());
        let mut taken: Vec<usize> = Vec::new();
        if let Some(position) = momenta.iter().find_map(|expr| beyond(expr, metadata.len())) {
            return Err(refused(format!(
                "a momentum axis reads the call's metadata name number {position}, of {}",
                metadata.len()
            )));
        }
        for expr in momenta {
            let mut labels = Vec::new();
            expr.labels(&mut labels);
            for &position in &labels {
                if !taken.contains(&position) {
                    taken.push(position);
                }
            }
            depends.push(labels);
        }
        let head = taken.len();
        if head > extents.len() || (0..head).any(|position| !taken.contains(&position)) {
            return Err(refused(
                "the labels its momentum axes read are not a leading part of the operand"
                    .to_string(),
            ));
        }
        if let Some(&k) = metadata.iter().find(|&&k| k >= mesh.nk() as u64) {
            return Err(refused(format!(
                "k-point {k} of the call's metadata is not one of the mesh's {}",
                mesh.nk()
            )));
        }
        let block: Vec<usize> = axes
            .iter()
            .map(|source| match source {
                Expr::Label(position) => Ok(*position),
                _ => Err(refused(
                    "a block axis does not carry a label of the operand".to_string(),
                )),
            })
            .collect::<Result<_, _>>()?;
        let fibres = product(&extents[..head])?;
        let fibre = product(&extents[head..])?;
        // The parent's first element of fibre `f`: its momentum k-points at
        // the fibre's leading coordinates, its block coordinates all zero.
        let first = |f: usize| -> usize {
            let mut coords = vec![0usize; head];
            let mut rest = f;
            for (&extent, slot) in extents[..head].iter().zip(&mut coords).rev() {
                *slot = rest % extent;
                rest /= extent;
            }
            momenta
                .iter()
                .enumerate()
                .map(|(axis, expr)| eval(expr, &coords, metadata, mesh) * strides[axis])
                .sum()
        };
        let runs: Vec<Run> = (0..fibres)
            .map(|f| Run {
                start: f * fibre,
                len: fibre,
                parent: first(f) as u64,
            })
            .collect();
        // The block lies as the parent's does when the operand's position
        // `head + i` carries the parent's block axis `i`, for every `i`.
        let plain = block
            .iter()
            .enumerate()
            .all(|(i, &position)| position == head + i);
        let order =
            (!plain).then(|| gather(&extents[head..], &block, &strides[read.momenta..], head));
        Ok(Mapping {
            extents,
            depends,
            momenta: momenta.to_vec(),
            block,
            strides,
            head,
            order,
            runs,
        })
    }

    /// The operand's elements.
    pub fn total(&self) -> usize {
        self.runs.iter().map(|run| run.len).sum()
    }

    /// Whether the operand carries its block in the parent's order, so that
    /// a fibre is a run of both.
    pub fn contiguous(&self) -> bool {
        self.order.is_none()
    }

    /// The parent's canonical index at the operand's position `at`, figured
    /// from the position alone: what the runs say, computed another way.
    ///
    /// # Panics
    ///
    /// When `at` is not a position of the operand.
    pub fn parent_of(&self, at: usize, metadata: &[u64], mesh: &Mesh) -> u64 {
        assert!(at < self.total(), "{at} is not a position of the operand");
        let mut coords = vec![0usize; self.extents.len()];
        let mut rest = at;
        for (&extent, slot) in self.extents.iter().zip(&mut coords).rev() {
            *slot = rest % extent;
            rest /= extent;
        }
        let momentum: usize = self
            .momenta
            .iter()
            .enumerate()
            .map(|(axis, expr)| {
                eval(expr, &coords[..self.head], metadata, mesh) * self.strides[axis]
            })
            .sum();
        let block: usize = self
            .block
            .iter()
            .enumerate()
            .map(|(axis, &position)| coords[position] * self.strides[self.momenta.len() + axis])
            .sum();
        (momentum + block) as u64
    }
}

/// The first metadata position an expression reads that is not among `given`
/// names.
fn beyond(expr: &Expr, given: usize) -> Option<usize> {
    match expr {
        Expr::Gamma | Expr::Label(_) => None,
        Expr::Meta(position) => (*position >= given).then_some(*position),
        Expr::K(a, b, c) => beyond(a, given)
            .or_else(|| beyond(b, given))
            .or_else(|| beyond(c, given)),
    }
}

/// Where each position of a fibre reads in the parent's block, when the
/// operand carries the block's axes in another order than the parent does.
/// `tail` are the extents of the operand's trailing positions and `head`
/// how many positions precede them; `block` says, per axis of the parent's
/// block, which position of the operand carries it; `strides` are the
/// canonical strides of the parent's block axes.
fn gather(tail: &[usize], block: &[usize], strides: &[usize], head: usize) -> Vec<usize> {
    let axis_of = |i: usize| {
        block
            .iter()
            .position(|&carried| carried == head + i)
            .expect("every trailing position of the operand carries a block axis")
    };
    let total: usize = tail.iter().product();
    let mut order = Vec::with_capacity(total);
    let mut coords = vec![0usize; tail.len()];
    for _ in 0..total {
        order.push(
            (0..tail.len())
                .map(|i| coords[i] * strides[axis_of(i)])
                .sum(),
        );
        // Step the coordinates, the last first.
        for (slot, &extent) in coords.iter_mut().zip(tail).rev() {
            *slot += 1;
            if *slot < extent {
                break;
            }
            *slot = 0;
        }
    }
    order
}

/// The k-point an expression gives at the coordinates `coords` of the
/// operand's leading positions and the k-points `metadata` of the call's
/// metadata names.
fn eval(expr: &Expr, coords: &[usize], metadata: &[u64], mesh: &Mesh) -> usize {
    match expr {
        Expr::Gamma => 0,
        Expr::Label(position) => coords[*position],
        Expr::Meta(position) => metadata[*position] as usize,
        Expr::K(a, b, c) => mesh.kpoint_of(
            eval(a, coords, metadata, mesh),
            eval(b, coords, metadata, mesh),
            eval(c, coords, metadata, mesh),
        ),
    }
}

/// The k-points of a call's metadata: one per name the realization gives,
/// each a k-point of the mesh, and the sector's k-point where the row has
/// one.
///
/// # Errors
///
/// Every problem, in a message.
pub fn call_metadata(realized: &Realized, values: &[u64], mesh: &Mesh) -> Result<Vec<u64>, String> {
    if values.len() != realized.metadata.len() {
        return Err(format!(
            "the call's metadata is {} k-point(s) {:?}; the row names {:?}",
            values.len(),
            values,
            realized.metadata
        ));
    }
    if let Some(&k) = values.iter().find(|&&k| k >= mesh.nk() as u64) {
        return Err(format!(
            "k-point {k} of the call's metadata is not one of the mesh's {}",
            mesh.nk()
        ));
    }
    if let Some(sector) = &realized.sector {
        let at = realized
            .metadata
            .iter()
            .position(|name| *name == sector.name)
            .expect("the reader refused a sector that is not a metadata name");
        let k = eval(&sector.of, &[], values, mesh);
        if k as u64 != values[at] {
            return Err(format!(
                "the call does not conserve momentum: {} is k-point {}, where its other k-points \
                 give {k}",
                sector.name, values[at]
            ));
        }
    }
    Ok(values.to_vec())
}

/// Fills `out`, which must hold the operand's elements, in their stored
/// order: `values` writes a run of the parent from a canonical index on.
/// The work is cut into runs for the threads of `exec`, a contiguous fibre
/// no finer than `granularity` elements, and the array is the same on any
/// thread count.  `conj` builds the conjugated block.
///
/// # Errors
///
/// [`SeedError::Generate`] when `values` refuses or `out` is not the
/// operand's length.
pub fn fill<T: SeedElem>(
    out: &mut [T],
    mapping: &Mapping,
    values: &(impl Fn(&mut [T], u64) -> Result<(), SeedError> + Sync),
    conj: bool,
    granularity: usize,
    exec: &mut Exec<'_>,
) -> Result<(), SeedError> {
    let total = mapping.total();
    if out.len() != total {
        return Err(SeedError::Generate(format!(
            "out holds {} elements but the operand has {total}",
            out.len()
        )));
    }
    if total == 0 {
        return Ok(());
    }
    let mut runs = mapping.runs.clone();
    if mapping.contiguous() {
        // Cut the longest runs in half until the threads have work, or no
        // run is longer than the granularity.  A half of a run that is a run
        // of the parent is one too.
        let wanted = (total / granularity.max(1)).clamp(1, exec.budget().max(1));
        while runs.len() < wanted {
            let longest = runs
                .iter()
                .enumerate()
                .max_by_key(|&(k, run)| (run.len, std::cmp::Reverse(k)))
                .map(|(k, _)| k)
                .expect("at least one run");
            if runs[longest].len < 2 {
                break;
            }
            let half = runs[longest].len / 2;
            let right = Run {
                start: runs[longest].start + half,
                len: runs[longest].len - half,
                parent: runs[longest].parent + half as u64,
            };
            runs[longest].len = half;
            runs.insert(longest + 1, right);
        }
    }
    // Each run is written through its own mutex, locked once by the job
    // that owns it: disjoint mutable output without raw pointers.
    let mut parts: Vec<Mutex<&mut [T]>> = Vec::with_capacity(runs.len());
    let mut rest = out;
    for run in &runs {
        let (head, tail) = rest.split_at_mut(run.len);
        parts.push(Mutex::new(head));
        rest = tail;
    }
    let order = mapping.order.as_deref();
    // `fork` has no error channel; the first refusal is kept here.
    let mut failure: OnceLock<SeedError> = OnceLock::new();
    exec.token().fork(runs.len(), |k, _| {
        if failure.get().is_some() {
            return;
        }
        let mut part = parts[k].lock().unwrap_or_else(|poison| poison.into_inner());
        let run = runs[k];
        let filled = match order {
            // A run of the parent is the run of the operand.
            None => values(&mut part, run.parent),
            // The fibre of the parent, in the parent's order, gathered into
            // the operand's.
            Some(order) => values(&mut part, run.parent).map(|()| {
                let mut block = vec![T::parts(0.0, 0.0); order.len()];
                block.copy_from_slice(&part);
                for (slot, &at) in part.iter_mut().zip(order) {
                    *slot = block[at];
                }
            }),
        };
        match filled {
            Err(error) => {
                let _ = failure.set(error);
            }
            Ok(()) if conj => {
                for value in part.iter_mut() {
                    let (re, im) = value.as_parts();
                    *value = T::parts(re, -im);
                }
            }
            Ok(()) => {}
        }
    });
    match failure.take() {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

/// A parent's values as the generator makes them: the element at a
/// canonical index is a pure function of the base seed, the parent's id and
/// the index.
#[derive(Clone, Debug)]
pub struct Generated {
    key: Key,
    spec: ScopeSpec,
}

impl Generated {
    /// The parent `tensor` at `base_seed`; `Ok(None)` for a tensor the
    /// manifest does not hold.
    ///
    /// # Errors
    ///
    /// [`SeedError::Scope`] when the tensor's scope table is invalid.
    pub fn new(
        manifest: &SeedManifest,
        base_seed: u64,
        tensor: &str,
    ) -> Result<Option<Generated>, SeedError> {
        let Some(entry) = manifest.tensors.get(tensor) else {
            return Ok(None);
        };
        Ok(Some(Generated {
            key: tensor_key(base_seed, tensor),
            spec: entry.scope_spec()?,
        }))
    }

    /// Writes the parent's elements from the canonical index `from` on into
    /// `out`.
    pub fn values<T: SeedElem>(&self, out: &mut [T], from: u64) -> Result<(), SeedError> {
        fill_words(out, self.key, &self.spec, from)
    }
}

/// The operands of a realized call, generated from their parents at
/// `base_seed`: A then B, or the one array where the row is an alias.
/// Nothing of a parent's size is allocated.
///
/// # Errors
///
/// [`SeedError::Manifest`] when the call's metadata does not fit the row or
/// the mesh or a read cannot be mapped, [`SeedError::Generate`] when the
/// generator refuses.
pub fn operands<T: SeedElem>(
    realized: &Realized,
    metadata: &[u64],
    manifest: &SeedManifest,
    base_seed: u64,
    exec: &mut Exec<'_>,
) -> Result<Operands<T>, SeedError> {
    let mesh = &manifest.momentum.mesh;
    let metadata = call_metadata(realized, metadata, mesh).map_err(SeedError::Manifest)?;
    let mut one = |read: &Read| -> Result<Vec<T>, SeedError> {
        let mapping = Mapping::new(read, &metadata, mesh)?;
        let generated = Generated::new(manifest, base_seed, read.tensor)?.ok_or_else(|| {
            SeedError::Manifest(format!("{} is not a tensor of the manifest", read.tensor))
        })?;
        let mut out = vec![T::parts(0.0, 0.0); mapping.total()];
        fill(
            &mut out,
            &mapping,
            &|out: &mut [T], from| generated.values(out, from),
            read.conj,
            DEFAULT_CHUNK_ELEMS,
            exec,
        )?;
        Ok(out)
    };
    if realized.alias {
        Ok(Operands::from_parts(vec![one(&realized.a)?], vec![0, 0]))
    } else {
        Ok(Operands::from_parts(
            vec![one(&realized.a)?, one(&realized.b)?],
            vec![0, 1],
        ))
    }
}

#[cfg(test)]
mod tests;
