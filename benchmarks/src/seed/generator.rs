//! The ZQCBench seed generator: one entry point for the L1 and L2 data
//! paths (`generator.py`).
//!
//! A generated tensor has one value per canonical index, and each is a pure
//! function of the base seed, the tensor id and the element's own index.
//! L1 passes the reference extents of the manifest for the tensors that have
//! no real recording, L2 the extents a solver produced; both get the same
//! tensor, the same stream and the same scope provenance, only the shape
//! differs.
//!
//! Element mapping (the definition a port implements; `words` are
//! [`crate::seed::philox::Parameters::words`], the contract's parameters):
//!
//! ```text
//! u  = (w0 >> 11) 2**-53                        uniform in [0, 1)
//! x  = 0                                         if u < zero_frac
//! p  = (u - zero_frac) / (1 - zero_frac)
//! y  = log2|x| on the piecewise-linear inverse CDF of the table:
//!      on [QLEV[i], QLEV[i+1]], y = q[i] + (q[i+1] - q[i]) (p - QLEV[i]) /
//!      (QLEV[i+1] - QLEV[i]) with q = abs_quantiles_log2
//! x  = 0                                         if y < -511 (FLOOR_EXP)
//! m  = 2**y
//! exactly-real scope:    x = (-1)**(w1 & 1) m
//! complex scope:         (a, b) = (2 u1 - 1, 2 u2 - 1), u1, u2 from w1 and
//!                        w2 as u from w0, drawn again from the words of
//!                        attempt 1, 2, ... while a*a + b*b is 0 or above 1
//!                        (a uniform point of the unit disk);
//!                        g = im_frac**2 / (1 - im_frac**2)
//!                        x = m (a, g b) / sqrt(a*a + g*g b*b)
//! ```
//!
//! `m` is `|x|`: the table describes `|x|` (its quantiles, its maximum), so
//! the drawn modulus is the modulus of the element.  Over the disk the mean
//! of `(Im x / |x|)**2` is `g / (1 + g) = im_frac**2`, so a tensor's
//! `||Im x|| / ||x||` is the table's `im_frac` in expectation; at `im_frac`
//! `1/sqrt(2)` the direction is the uniform phase.  The phase of the
//! recording is not reproduced element by element.
//!
//! Denormal policy: the floor is on the drawn modulus.  An element whose
//! modulus falls below `2**-511` is an exact zero, both parts, so no product
//! of two generated moduli is denormal; a kept element may have one
//! component below the floor when its direction puts the modulus in the
//! other, and every generated component is zero or a normal number (never
//! denormal, inf or NaN).  [`ScopeSpec::effective_zero_frac`] gives the zero
//! fraction the floor adds to the table's.
//!
//! Storage: complex128 is the canonical storage.  float64 of an exactly-real
//! scope is bitwise the real part of the complex128 tensor.  float64 of a
//! complex scope is a declared lossy view: the same moduli and zeros with
//! the sign rule of the real case, no phase.
//!
//! Layout: `canonical_layout` lists the logical axes slowest first in
//! memory, as a permutation of `0..ndim`; `None` is row-major in canonical
//! axis order.  The stream runs over the canonical axes, so the value at a
//! logical index does not depend on the layout, and the layout is applied by
//! writing strided.
//!
//! Memory: the output array and nothing else.  The source writes through
//! slabs of `chunk_elems` elements (`_slabs`); this port writes the caller's
//! array directly, and `chunk_elems` only sizes the segments of the output
//! the threads take.  Ranges of the canonical index are independent:
//! disjoint ranges are generated in any order, on any number of threads
//! ([`tcontract_exec::Exec`], the project's only parallelism), and nothing
//! is written to disk.
//!
//! Port provenance: a close translation of `generate`, `generate_range`,
//! `generate_operands`, `_modulus` and `_disk` of
//! `corpus/seed_generator/generator.py`; see the module docs.  Every
//! arithmetic operation is the source's, in the source's order, as a
//! separately rounded IEEE operation: no fused multiply-add.  The source's
//! slab shapes (`_slabs`) bound its temporaries and are not reproduced:
//! a value depends on its canonical index alone, so where it is written
//! does not change it.

use std::sync::{Mutex, OnceLock};

use num_complex::Complex;
use tcontract_exec::Exec;

use crate::seed::exp2::exp2;
use crate::seed::philox::{tensor_key, Key, Parameters, Words};
use crate::seed::scope::ScopeSpec;
use crate::seed::SeedError;

/// Size of the segments the threads take, in elements, unless a caller
/// names one.
pub const DEFAULT_CHUNK_ELEMS: usize = 1 << 18;

/// Redraws of a phase before the words are declared corrupted; the
/// probability of reaching it is `(1 - pi/4)**256`, below `1e-169`.
const MAX_PHASE_ATTEMPTS: u32 = 256;

/// Storage type of a generated tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    /// `complex128`: the canonical storage.
    C128,
    /// `float64`: exact for exactly-real scopes, a declared real view
    /// otherwise.
    F64,
}

impl DType {
    /// The name the manifest and the golden fixture use.
    pub fn name(self) -> &'static str {
        match self {
            DType::C128 => "complex128",
            DType::F64 => "float64",
        }
    }

    /// The storage type from its name; a reduced-precision dtype needs its
    /// own rounding rule in the manifest first.
    pub fn parse(name: &str) -> Option<DType> {
        match name {
            "complex128" | "c64" => Some(DType::C128),
            "float64" | "f64" => Some(DType::F64),
            _ => None,
        }
    }

    /// Bytes per element, as stored on disk (little-endian real part, then
    /// imaginary part).
    pub const fn size(self) -> usize {
        match self {
            DType::C128 => 16,
            DType::F64 => 8,
        }
    }
}

/// An element type a tensor is generated into.
pub trait SeedElem: Copy + Send + Sync + 'static {
    /// The storage type: it selects the float64 view where the scope has a
    /// phase.
    const DTYPE: DType;
    /// The element of the given real and imaginary parts.
    fn parts(re: f64, im: f64) -> Self;
    /// The real and imaginary parts.
    fn as_parts(self) -> (f64, f64);
}

impl SeedElem for Complex<f64> {
    const DTYPE: DType = DType::C128;
    fn parts(re: f64, im: f64) -> Complex<f64> {
        Complex::new(re, im)
    }
    fn as_parts(self) -> (f64, f64) {
        (self.re, self.im)
    }
}

impl SeedElem for f64 {
    const DTYPE: DType = DType::F64;
    fn parts(re: f64, _: f64) -> f64 {
        re
    }
    fn as_parts(self) -> (f64, f64) {
        (self, 0.0)
    }
}

/// One request for a seeded tensor: everything but the base seed, the
/// threads and the slab size.
#[derive(Clone, Copy, Debug)]
pub struct TensorRequest<'a> {
    /// The stable id of the tensor, as in the manifest (a k-point or
    /// call-site tensor carries its site in its id).
    pub tensor_id: &'a str,
    /// The extents in canonical axis order.
    pub extents: &'a [u64],
    pub spec: &'a ScopeSpec,
    /// Memory order of the logical axes, slowest first; `None` is row-major.
    pub canonical_layout: Option<&'a [usize]>,
}

impl<'a> TensorRequest<'a> {
    /// A row-major request.
    pub fn new(tensor_id: &'a str, extents: &'a [u64], spec: &'a ScopeSpec) -> TensorRequest<'a> {
        TensorRequest {
            tensor_id,
            extents,
            spec,
            canonical_layout: None,
        }
    }

    /// The same tensor stored with its logical axes in `layout` order.
    pub fn with_layout(mut self, layout: &'a [usize]) -> TensorRequest<'a> {
        self.canonical_layout = Some(layout);
        self
    }

    /// The number of elements.
    ///
    /// # Errors
    ///
    /// [`SeedError::Generate`] when the extents do not fit the address space.
    pub fn total(&self) -> Result<usize, SeedError> {
        if self.extents.contains(&0) {
            return Ok(0);
        }
        self.extents.iter().try_fold(1usize, |total, &extent| {
            usize::try_from(extent)
                .ok()
                .and_then(|extent| total.checked_mul(extent))
                .ok_or_else(|| Self::too_large(self))
        })
    }

    /// Whether two requests name one tensor: same id, extents and layout.
    /// They are generated once and share one array, which is what an alias
    /// row needs.
    pub fn same_tensor(&self, other: &TensorRequest<'_>) -> bool {
        self.tensor_id == other.tensor_id
            && self.extents == other.extents
            && self.canonical_layout == other.canonical_layout
    }

    /// The request's inputs, refused as the source refuses them; returns
    /// the element count.
    fn check(&self, chunk_elems: usize) -> Result<usize, SeedError> {
        if self.tensor_id.is_empty() {
            return Err(SeedError::Generate(
                "tensor_id must be the non-empty stable id string of the manifest".to_string(),
            ));
        }
        if self.extents.is_empty() {
            return Err(SeedError::Generate(
                "extents are empty; pass a non-empty tuple of non-negative extents in canonical \
                 axis order"
                    .to_string(),
            ));
        }
        if let Some(layout) = self.canonical_layout {
            if layout.len() != self.extents.len() || !is_permutation(layout) {
                return Err(SeedError::Generate(format!(
                    "canonical_layout {layout:?} is not a permutation of the {} logical axes; \
                     list the axes slowest first in memory, or pass None for row-major canonical \
                     order",
                    self.extents.len()
                )));
            }
        }
        if chunk_elems == 0 {
            return Err(SeedError::Generate(
                "chunk_elems must be at least 1; it is the slab size in elements".to_string(),
            ));
        }
        self.total()
    }

    fn too_large(request: &TensorRequest<'_>) -> SeedError {
        SeedError::Generate(format!(
            "extents {:?} of {} do not fit the address space",
            request.extents, request.tensor_id
        ))
    }

    /// A new seeded tensor.
    pub fn generate<T: SeedElem>(
        self,
        base_seed: u64,
        exec: &mut Exec<'_>,
        chunk_elems: usize,
    ) -> Result<Vec<T>, SeedError> {
        let total = self.check(chunk_elems)?;
        let mut out = vec![T::parts(0.0, 0.0); total];
        self.fill(&mut out, base_seed, exec, chunk_elems)?;
        Ok(out)
    }

    /// Fills `out`, which must hold exactly the tensor's elements in its
    /// stored order.
    pub fn generate_into<T: SeedElem>(
        self,
        out: &mut [T],
        base_seed: u64,
        exec: &mut Exec<'_>,
        chunk_elems: usize,
    ) -> Result<(), SeedError> {
        let total = self.check(chunk_elems)?;
        if out.len() != total {
            return Err(SeedError::Generate(format!(
                "out holds {} elements but the tensor has {total}",
                out.len()
            )));
        }
        self.fill(out, base_seed, exec, chunk_elems)
    }

    /// The generation proper, on `out.len()` checked elements.
    fn fill<T: SeedElem>(
        self,
        out: &mut [T],
        base_seed: u64,
        exec: &mut Exec<'_>,
        chunk_elems: usize,
    ) -> Result<(), SeedError> {
        let key = tensor_key(base_seed, self.tensor_id);
        let total = out.len();
        if total == 0 {
            return Ok(());
        }
        let segments = total.div_ceil(chunk_elems).min(exec.budget());
        let segment_len = total.div_ceil(segments);
        let stored = self
            .canonical_layout
            .map(|layout| Storage::new(self.extents, layout));
        // Each segment is written through its own mutex, locked once by the
        // job that owns it: disjoint mutable output without raw pointers.
        let parts: Vec<Mutex<&mut [T]>> = out.chunks_mut(segment_len).map(Mutex::new).collect();
        // `fork` has no error channel; the first refusal is kept here.
        let mut failure = OnceLock::new();
        let spec = self.spec;
        exec.token().fork(parts.len(), |k, _| {
            let mut part = parts[k].lock().unwrap_or_else(|poison| poison.into_inner());
            let start = k * segment_len;
            let filled = match &stored {
                // Row-major: the segment is a run of the canonical index.
                None => fill_words(&mut part, key, spec, start as u64),
                // Another memory order: the segment is a run of the stored
                // positions, and each takes the value of the canonical index
                // it holds.
                Some(storage) => fill_stored(&mut part, key, spec, storage, start),
            };
            if let Err(error) = filled {
                let _ = failure.set(error);
            }
        });
        match failure.take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

fn is_permutation(axes: &[usize]) -> bool {
    let mut sorted = axes.to_vec();
    sorted.sort_unstable();
    (0..axes.len()).eq(sorted)
}

/// `(shape, strides)` of a tensor of `extents` whose logical axes are stored
/// in `layout` order: the strides, in elements, of the logical axes.
///
/// `layout` must be a permutation of the axes ([`TensorRequest::check`]).
fn stored_shape(extents: &[u64], layout: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let shape: Vec<usize> = extents.iter().map(|&n| n as usize).collect();
    let mut strides = vec![0usize; layout.len()];
    let mut stride = 1usize;
    for &axis in layout.iter().rev() {
        strides[axis] = stride;
        // INVARIANT: a prefix product of the extents, so at most the element
        // count, which `TensorRequest::check` has verified to fit usize.
        stride *= shape[axis];
    }
    (shape, strides)
}

/// How a tensor is stored whose logical axes lie in another order than the
/// canonical one.
struct Storage {
    shape: Vec<usize>,
    /// The canonical (row-major) strides of the logical axes.
    canonical: Vec<usize>,
    /// The logical axes, slowest first in memory.
    order: Vec<usize>,
}

impl Storage {
    /// The storage of a tensor of `extents`; `layout` must be a permutation
    /// of its axes ([`TensorRequest::check`]).
    fn new(extents: &[u64], layout: &[usize]) -> Storage {
        let shape: Vec<usize> = extents.iter().map(|&n| n as usize).collect();
        let mut canonical = vec![0usize; shape.len()];
        let mut stride = 1usize;
        for (canonical, &extent) in canonical.iter_mut().rev().zip(shape.iter().rev()) {
            *canonical = stride;
            // INVARIANT: a prefix product of the extents, as above.
            stride *= extent;
        }
        Storage {
            shape,
            canonical,
            order: layout.to_vec(),
        }
    }
}

/// The values of one contiguous run of stored positions, from `start` on.
fn fill_stored<T: SeedElem>(
    out: &mut [T],
    key: Key,
    spec: &ScopeSpec,
    storage: &Storage,
    start: usize,
) -> Result<(), SeedError> {
    let mut walk = StoredWalk::at(storage, start);
    for slot in out.iter_mut() {
        *slot = element_at(key, spec, walk.j)?;
        walk.step();
    }
    Ok(())
}

/// A walk over the stored positions of a tensor in another memory order,
/// holding the canonical index of the current element.
struct StoredWalk {
    shape: Vec<usize>,
    canonical: Vec<usize>,
    order: Vec<usize>,
    /// The coordinates of the current element, per logical axis.
    index: Vec<usize>,
    /// The canonical index of the current element.
    j: u64,
}

impl StoredWalk {
    /// The walker at stored position `offset`, which the caller has checked
    /// to be inside the tensor.
    fn at(storage: &Storage, offset: usize) -> StoredWalk {
        let mut index = vec![0usize; storage.shape.len()];
        let mut stride = 1usize;
        for &axis in storage.order.iter().rev() {
            index[axis] = (offset / stride) % storage.shape[axis];
            stride *= storage.shape[axis];
        }
        let j: usize = index
            .iter()
            .zip(&storage.canonical)
            .map(|(&i, &s)| i * s)
            .sum();
        StoredWalk {
            shape: storage.shape.clone(),
            canonical: storage.canonical.clone(),
            order: storage.order.clone(),
            index,
            j: j as u64,
        }
    }

    /// Moves to the next stored position.
    fn step(&mut self) {
        for &axis in self.order.iter().rev() {
            self.index[axis] += 1;
            self.j += self.canonical[axis] as u64;
            if self.index[axis] < self.shape[axis] {
                return;
            }
            self.index[axis] = 0;
            self.j -= (self.shape[axis] * self.canonical[axis]) as u64;
        }
    }
}

/// A walk over the canonical (row-major, logical) index of a stored tensor,
/// holding the stored offset of the current element: the read-side
/// counterpart of `StoredWalk`.
struct Odometer {
    shape: Vec<usize>,
    strides: Vec<usize>,
    index: Vec<usize>,
    offset: usize,
}

impl Odometer {
    /// The walker at canonical index `j0`; `shape` and `strides` are from
    /// [`stored_shape`].
    fn at(shape: &[usize], strides: &[usize], j0: usize) -> Odometer {
        let mut index = vec![0usize; shape.len()];
        let mut rest = j0;
        for (axis, &extent) in index.iter_mut().zip(shape).rev() {
            *axis = rest % extent;
            rest /= extent;
        }
        let offset = index.iter().zip(strides).map(|(&i, &s)| i * s).sum();
        Odometer {
            shape: shape.to_vec(),
            strides: strides.to_vec(),
            index,
            offset,
        }
    }

    /// Moves to the next canonical index.
    fn step(&mut self) {
        let mut axis = self.shape.len() - 1;
        loop {
            self.offset += self.strides[axis];
            if self.index[axis] + 1 < self.shape[axis] {
                self.index[axis] += 1;
                return;
            }
            self.offset -= self.strides[axis] * self.shape[axis];
            self.index[axis] = 0;
            if axis == 0 {
                return;
            }
            axis -= 1;
        }
    }
}

/// The stored offsets of a tensor's elements in canonical index order.
///
/// # Errors
///
/// [`SeedError::Generate`] when `layout` is not a permutation of the axes.
pub fn logical_offsets(extents: &[u64], layout: &[usize]) -> Result<LogicalOffsets, SeedError> {
    // The empty tuple is refused, as `TensorRequest::check` refuses it.
    if extents.is_empty() {
        return Err(SeedError::Generate(
            "extents are empty; pass a non-empty tuple of non-negative extents in canonical \
             axis order"
                .to_string(),
        ));
    }
    if layout.len() != extents.len() || !is_permutation(layout) {
        return Err(SeedError::Generate(format!(
            "canonical_layout {layout:?} is not a permutation of the {} logical axes",
            extents.len()
        )));
    }
    // A zero extent makes the tensor empty, as `TensorRequest::total` counts
    // it: no offsets, and no walk (a zero axis cannot be stepped).
    let total = if extents.contains(&0) {
        0
    } else {
        let total = extents
            .iter()
            .try_fold(1u64, |total, &extent| total.checked_mul(extent))
            .ok_or_else(|| {
                SeedError::Generate(format!("extents {extents:?} overflow the element count"))
            })?;
        usize::try_from(total).map_err(|_| {
            SeedError::Generate(format!("extents {extents:?} do not fit the address space"))
        })?
    };
    let (shape, strides) = stored_shape(extents, layout);
    Ok(LogicalOffsets {
        walker: (total != 0).then(|| Odometer::at(&shape, &strides, 0)),
        remaining: total,
    })
}

/// Iterator of [`logical_offsets`].
pub struct LogicalOffsets {
    walker: Option<Odometer>,
    remaining: usize,
}

impl Iterator for LogicalOffsets {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        let walker = self.walker.as_mut()?;
        if self.remaining == 0 {
            // Walked out: the walker stays, but nothing is left to visit.
            return None;
        }
        self.remaining -= 1;
        let offset = walker.offset;
        walker.step();
        Some(offset)
    }
}

/// `stored` in canonical index order, for a tensor stored with `layout`.
/// The same tensor with another layout gives the same sequence.
pub fn logical_order<'a, T: Copy>(
    stored: &'a [T],
    extents: &[u64],
    layout: Option<&[usize]>,
) -> Result<impl Iterator<Item = T> + 'a, SeedError> {
    match layout {
        None => Ok(Either::Left(stored.iter().copied())),
        Some(layout) => Ok(Either::Right(
            logical_offsets(extents, layout)?.map(move |offset| stored[offset]),
        )),
    }
}

/// One of two iterators of the same item type.
enum Either<L, R> {
    Left(L),
    Right(R),
}

impl<L: Iterator, R: Iterator<Item = L::Item>> Iterator for Either<L, R> {
    type Item = L::Item;

    fn next(&mut self) -> Option<L::Item> {
        match self {
            Either::Left(left) => left.next(),
            Either::Right(right) => right.next(),
        }
    }
}

/// The storage bytes of `values`, little-endian: real part, then imaginary
/// part.  The form the golden fixture uses.
pub fn to_le_bytes<T: SeedElem>(values: &[T]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * T::DTYPE.size());
    for &value in values {
        let (re, im) = value.as_parts();
        out.extend_from_slice(&re.to_le_bytes());
        if T::DTYPE == DType::C128 {
            out.extend_from_slice(&im.to_le_bytes());
        }
    }
    out
}

/// The values of storage bytes in little-endian order, as [`to_le_bytes`]
/// writes them: `count` elements of `dtype`.
pub fn from_le_bytes<T: SeedElem>(
    bytes: &[u8],
    dtype: DType,
    count: usize,
) -> Result<Vec<T>, SeedError> {
    let width = dtype.size();
    if bytes.len() != count * width {
        return Err(SeedError::Generate(format!(
            "{count} elements of {} take {} bytes, not {}",
            dtype.name(),
            count * width,
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(width)
        .map(|element| {
            let re = f64::from_le_bytes(element[..8].try_into().expect("eight bytes"));
            let im = if width == 16 {
                f64::from_le_bytes(element[8..16].try_into().expect("eight bytes"))
            } else {
                0.0
            };
            T::parts(re, im)
        })
        .collect())
}

/// The value of one canonical index.
pub fn element<T: SeedElem>(
    tensor_id: &str,
    spec: &ScopeSpec,
    base_seed: u64,
    j: u64,
) -> Result<T, SeedError> {
    check_id(tensor_id)?;
    element_at(tensor_key(base_seed, tensor_id), spec, j)
}

fn check_id(tensor_id: &str) -> Result<(), SeedError> {
    if tensor_id.is_empty() {
        return Err(SeedError::Generate(
            "tensor_id must be the non-empty stable id string of the manifest".to_string(),
        ));
    }
    Ok(())
}

fn element_at<T: SeedElem>(key: Key, spec: &ScopeSpec, j: u64) -> Result<T, SeedError> {
    let mut out = [T::parts(0.0, 0.0)];
    let [slot] = &mut out;
    fill_words(std::slice::from_mut(slot), key, spec, j)?;
    Ok(*slot)
}

/// `2**-53`.
const TWO_POW_MINUS_53: f64 = f64::from_bits(0x3ca0000000000000);

/// `u = (w0 >> 11) 2**-53`: uniform in `[0, 1)`.
#[inline]
fn uniform(word: u64) -> f64 {
    (word >> 11) as f64 * TWO_POW_MINUS_53
}

/// `searchsorted(levels, p, 'right') - 1` clipped to the last segment: the
/// segment of a coordinate below the top level.
#[inline]
fn segment(levels: &[f64; 21], p: f64) -> usize {
    let mut seg = 0;
    while seg < 20 && levels[seg + 1] <= p {
        seg += 1;
    }
    seg
}

/// The drawn modulus (0 where the element is zero) and its zero flag.
#[inline]
fn modulus(w0: u64, spec: &ScopeSpec, quantile_log2: &[f64; 21], slope: &[f64; 20]) -> (f64, bool) {
    let u = uniform(w0);
    if u < spec.zero_frac {
        return (0.0, true);
    }
    let p = (u - spec.zero_frac) / (1.0 - spec.zero_frac);
    let seg = segment(&spec.qlev, p);
    let y = quantile_log2[seg] + slope[seg] * (p - spec.qlev[seg]);
    if y < spec.floor_exp {
        (0.0, true)
    } else {
        (exp2(y), false)
    }
}

/// `(a, b)`: a uniform point of the open unit disk, by rejection from the
/// square, redrawn from the words of attempts 1, 2, ...
#[inline]
fn disk_point(philox: Parameters, key: Key, j: u64, first: Words) -> Result<(f64, f64), SeedError> {
    let mut drawn = first;
    let mut attempt = 0u32;
    loop {
        let a = 2.0 * uniform(drawn.0[1]) - 1.0;
        let b = 2.0 * uniform(drawn.0[2]) - 1.0;
        let radius2 = a * a + b * b;
        if radius2 > 0.0 && radius2 <= 1.0 {
            return Ok((a, b));
        }
        attempt += 1;
        if attempt > MAX_PHASE_ATTEMPTS {
            return Err(SeedError::Generate(format!(
                "the phase of element {j} was still rejected after {MAX_PHASE_ATTEMPTS} draws; \
                 this cannot happen under Philox (probability below 1e-169), so the words are \
                 corrupted: check the Philox port"
            )));
        }
        drawn = philox.words(key, j, attempt);
    }
}

/// The values of the contiguous canonical range `j0 .. j0 + out.len()`.
pub(crate) fn fill_words<T: SeedElem>(
    out: &mut [T],
    key: Key,
    spec: &ScopeSpec,
    j0: u64,
) -> Result<(), SeedError> {
    if spec.all_zero {
        out.fill(T::parts(0.0, 0.0));
        return Ok(());
    }
    let real_path = spec.real_only || T::DTYPE == DType::F64;
    // `None` only for an all-zero scope, returned above.
    let quantile_log2 = spec.quantile_log2().expect("a table with quantiles");
    let slope = spec.slope().expect("a table with quantiles");
    // The Philox parameters are the contract's, resolved once for the whole
    // range: the loop below never reaches for the contract.
    let philox = Parameters::of_contract();
    let mut j = j0;
    for slot in out.iter_mut() {
        let first = philox.words(key, j, 0);
        let (modulus, zero) = modulus(first.0[0], spec, quantile_log2, slope);
        *slot = if zero {
            T::parts(0.0, 0.0)
        } else if real_path {
            T::parts(modulus * (1.0 - 2.0 * ((first.0[1] & 1) as f64)), 0.0)
        } else {
            let (a, b) = disk_point(philox, key, j, first)?;
            let scaled = spec.imag_weight * b;
            let norm = (a * a + scaled * scaled).sqrt();
            T::parts(modulus * (a / norm), modulus * (scaled / norm))
        };
        j = j.wrapping_add(1);
    }
    Ok(())
}

/// The values of the canonical index range `j0 .. j0 + count`, as a flat
/// array.
///
/// This is the unit of work an engine may hand to a thread: ranges are
/// independent, so disjoint ranges generated in any order, by any number of
/// threads, concatenate to the same tensor as [`TensorRequest::generate`]
/// returns.
pub fn generate_range<T: SeedElem>(
    tensor_id: &str,
    spec: &ScopeSpec,
    base_seed: u64,
    j0: u64,
    count: usize,
) -> Result<Vec<T>, SeedError> {
    let mut out = vec![T::parts(0.0, 0.0); count];
    fill_range(&mut out, tensor_id, spec, base_seed, j0)?;
    Ok(out)
}

/// [`generate_range`] into caller storage: the first `out.len()` values
/// from `j0`.
pub fn fill_range<T: SeedElem>(
    out: &mut [T],
    tensor_id: &str,
    spec: &ScopeSpec,
    base_seed: u64,
    j0: u64,
) -> Result<(), SeedError> {
    check_id(tensor_id)?;
    fill_words(out, tensor_key(base_seed, tensor_id), spec, j0)
}

/// The arrays of a list of operand requests.
///
/// Requests that name the same tensor, extents and layout are generated
/// once and share one array ([`Operands::array_index`] is equal), which is
/// what an alias row needs: the two operands of `ao.eri_direct` are the same
/// Cholesky tensor, and `exchange.matrix` uses one array and its conjugate
/// (a view the caller takes).
#[derive(Debug)]
pub struct Operands<T> {
    arrays: Vec<Vec<T>>,
    /// For each request, the index of its array in `arrays`.
    of_request: Vec<usize>,
}

impl<T> Operands<T> {
    /// The array of request `request`.
    pub fn array(&self, request: usize) -> &[T] {
        &self.arrays[self.of_request[request]]
    }

    /// Which shared array request `request` uses: equal for two operands
    /// that are one tensor.
    pub fn array_index(&self, request: usize) -> usize {
        self.of_request[request]
    }

    /// The distinct arrays, in order of first use.
    pub fn arrays(&self) -> &[Vec<T>] {
        &self.arrays
    }

    /// The generated arrays, moved: what a caller that takes the operands
    /// apart needs, without a deep clone of every generated slab.
    pub fn into_arrays(self) -> Vec<Vec<T>> {
        self.arrays
    }

    /// The operands over arrays made elsewhere, in order of first use;
    /// `of_request` says which array each of the requests uses.
    pub(crate) fn from_parts(arrays: Vec<Vec<T>>, of_request: Vec<usize>) -> Operands<T> {
        Operands { arrays, of_request }
    }
}

/// Generates the arrays of `requests`, one per distinct tensor.
pub fn generate_operands<T: SeedElem>(
    requests: &[TensorRequest<'_>],
    base_seed: u64,
    exec: &mut Exec<'_>,
    chunk_elems: usize,
) -> Result<Operands<T>, SeedError> {
    let mut arrays: Vec<Vec<T>> = Vec::new();
    let mut owners: Vec<usize> = Vec::new();
    let mut of_request = Vec::with_capacity(requests.len());
    for (request, spec) in requests.iter().enumerate() {
        let owner = match owners
            .iter()
            .position(|&first| requests[first].same_tensor(spec))
        {
            Some(owner) => owner,
            None => {
                owners.push(request);
                arrays.push(spec.generate(base_seed, exec, chunk_elems)?);
                arrays.len() - 1
            }
        };
        of_request.push(owner);
    }
    Ok(Operands { arrays, of_request })
}

#[cfg(test)]
mod tests;
