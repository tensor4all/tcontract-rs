//! Where the gate's operands are while they are timed.
//!
//! Every measurement of a call reads its operands from one block of
//! page-aligned memory, the *slot* ([`Slot`]): before the measurement the
//! values of an arm are copied into it, outside anything timed, and what
//! was written is checked against its source, bit for bit.  So the recorded
//! and
//! the seeded operands of a call are timed at the same addresses, with the
//! same alignment and the same page boundaries, and where a buffer was put
//! cannot make one of them time differently from the other.
//!
//! The gate writes the output into one buffer of the call's, allocated when
//! the call is prepared, and records where it was; before it did, the runner
//! allocated the output afresh for each measurement.
//! What the kernel says of a block's memory ([`resident`]) is reported
//! beside the times: anonymous huge pages, and the node of the pages where
//! the kernel tells.  What the values are like ([`Census`]) is too: a time
//! can depend on a value, where an operand holds zeros or subnormals.

use std::alloc::{alloc, dealloc, Layout};
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::slice;

use tcontract_bench::seed::generator::{DType, SeedElem};
use tcontract_bench::seed::sha256::{hex, Sha256};

/// Every array of a slot starts at a page boundary.
pub const PAGE: usize = 4096;

/// The buffers a call's operands are read from: one contiguous,
/// page-aligned block holding the call's distinct arrays in order, each at
/// a page boundary.
pub struct Slot<T> {
    ptr: *mut T,
    layout: Layout,
    /// Per array: where it starts in the block, in elements, and its
    /// length.
    parts: Vec<(usize, usize)>,
    element: PhantomData<T>,
}

// The block is owned and moved with the slot; nothing else points at it
// while it is.
unsafe impl<T: Send> Send for Slot<T> {}
unsafe impl<T: Sync> Sync for Slot<T> {}

impl<T> Slot<T> {
    /// A slot for arrays of `lens` elements.
    ///
    /// # Errors
    ///
    /// An array's bytes do not fit the address space, or the block could
    /// not be allocated.
    pub fn new(lens: &[usize]) -> Result<Self, String> {
        let bytes = |len: usize| {
            len.checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| "an array's bytes do not fit".to_string())
        };
        let mut parts = Vec::with_capacity(lens.len());
        let mut total = 0usize;
        for &len in lens {
            let bytes = round_up(bytes(len)?)?;
            parts.push((total / std::mem::size_of::<T>(), len));
            total = total
                .checked_add(bytes)
                .ok_or_else(|| "the block's bytes do not fit".to_string())?;
        }
        let layout = Layout::from_size_align(total.max(PAGE), PAGE)
            .map_err(|error| format!("a slot of {total} bytes: {error}"))?;
        // SAFETY: `layout` has a non-zero size.
        let ptr = unsafe { alloc(layout) } as *mut T;
        if ptr.is_null() {
            return Err(format!(
                "cannot allocate the {} bytes of a slot",
                layout.size()
            ));
        }
        Ok(Slot {
            ptr,
            layout,
            parts,
            element: PhantomData,
        })
    }

    /// The arrays of the block.
    pub fn arrays(&self) -> usize {
        self.parts.len()
    }

    /// The array `i` of the block, as the engines read it.
    pub fn part(&self, i: usize) -> &[T] {
        let (at, len) = self.parts[i];
        // SAFETY: the block holds `at + len` elements from its start.
        unsafe { slice::from_raw_parts(self.ptr.add(at), len) }
    }

    /// Where the array `i` of the block is.
    pub fn address(&self, i: usize) -> usize {
        self.part(i).as_ptr() as usize
    }

    /// The bytes of the block.
    pub fn bytes(&self) -> usize {
        self.layout.size()
    }
}

impl<T: SeedElem> Slot<T> {
    /// Copies `arrays[which[i]]` into array `i` of the block, and checks
    /// what was written against its source, bit for bit.
    ///
    /// # Errors
    ///
    /// An array is not the length the slot was made for, a source is not
    /// named, or what was written is not its source.
    pub fn fill(&mut self, arrays: &[Vec<T>], which: &[usize]) -> Result<(), String> {
        for (i, &(at, len)) in self.parts.iter().enumerate() {
            let from = *which
                .get(i)
                .ok_or_else(|| format!("no source named for array {i}"))?;
            let source = arrays
                .get(from)
                .ok_or_else(|| format!("no source array {from}"))?;
            if source.len() != len {
                return Err(format!(
                    "array {i} of the block holds {len} elements, its source {}",
                    source.len()
                ));
            }
            // SAFETY: the block holds `at + len` elements from its start,
            // and `&mut self` lends no other pointer or reference into it.
            let to = unsafe { slice::from_raw_parts_mut(self.ptr.add(at), len) };
            to.copy_from_slice(source);
            if !same(to, source) {
                return Err(format!("array {i} of the block is not its source"));
            }
        }
        Ok(())
    }
}

impl<T> Drop for Slot<T> {
    fn drop(&mut self) {
        // SAFETY: the block was allocated by `alloc` with `self.layout`, and
        // this slot owns it.
        unsafe { dealloc(self.ptr as *mut u8, self.layout) }
    }
}

/// `bytes` rounded up to a multiple of [`PAGE`].
pub(super) fn round_up(bytes: usize) -> Result<usize, String> {
    bytes
        .checked_add(PAGE - 1)
        .map(|bytes| bytes / PAGE * PAGE)
        .ok_or_else(|| "the block's bytes do not fit".to_string())
}

/// Whether two arrays hold the same bits.  `[0.0]` and `[-0.0]` differ, as
/// the bytes an engine reads differ.
pub fn same<T: SeedElem>(left: &[T], right: &[T]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left, right)| {
            let (re, im) = left.as_parts();
            let (other_re, other_im) = right.as_parts();
            re.to_bits() == other_re.to_bits() && im.to_bits() == other_im.to_bits()
        })
}

/// The SHA-256 of values as they are stored: per element the real part,
/// then for a complex type the imaginary part, both little-endian binary64
/// (the generator's `to_le_bytes`).
pub fn digest<T: SeedElem>(values: &[T]) -> String {
    let mut hash = Sha256::new();
    for &value in values {
        let (re, im) = value.as_parts();
        hash.update(&re.to_le_bytes());
        if T::DTYPE == DType::C128 {
            hash.update(&im.to_le_bytes());
        }
    }
    hex(&hash.finish())
}

/// What the values of an arm's operands are, where a value can change a
/// time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Census {
    /// The elements counted.
    pub elements: u64,
    /// The elements that are zero, every part of them.
    pub zero: u64,
    /// The elements with a subnormal part: nonzero, and smaller in
    /// magnitude than `f64::MIN_POSITIVE`.  Arithmetic on a subnormal is
    /// slow on many processors, an engine does not skip one, and whether an
    /// operand holds any is a property of its values alone.
    pub subnormal: u64,
}

impl Census {
    /// The census of `arrays`.
    pub fn of<T: SeedElem>(arrays: &[&[T]]) -> Census {
        let mut census = Census::default();
        for array in arrays {
            for value in *array {
                let (re, im) = value.as_parts();
                census.elements += 1;
                if re == 0.0 && im == 0.0 {
                    census.zero += 1;
                }
                if subnormal(re) || subnormal(im) {
                    census.subnormal += 1;
                }
            }
        }
        census
    }

    /// The census as a CSV gives it: `elements/zero/subnormal`.
    pub fn cells(self) -> [String; 3] {
        [self.elements, self.zero, self.subnormal].map(|n| n.to_string())
    }
}

fn subnormal(part: f64) -> bool {
    part != 0.0 && part.abs() < f64::MIN_POSITIVE
}

/// What the kernel says of a block's memory.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Resident {
    /// kB backed by anonymous huge pages.
    pub anon_huge_kb: Option<u64>,
    /// kB resident on each NUMA node, by node number; a node with no page
    /// of the block is absent.
    pub nodes: Option<Vec<(usize, u64)>>,
}

impl Resident {
    /// The two facts as CSV cells; empty where the kernel does not tell.
    pub fn cells(&self) -> [String; 2] {
        [
            self.anon_huge_kb
                .map_or_else(String::new, |kb| kb.to_string()),
            self.nodes.as_ref().map_or_else(String::new, |nodes| {
                nodes
                    .iter()
                    .map(|&(node, kb)| format!("N{node}={kb}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            }),
        ]
    }

    /// The facts for a report line.
    pub fn describe(&self) -> String {
        match (self.anon_huge_kb, &self.nodes) {
            (None, None) => "the kernel does not say".to_string(),
            _ => format!(
                "{} on anonymous huge pages; resident {}",
                self.anon_huge_kb
                    .map_or("not told".to_string(), |kb| format!("{kb} kB")),
                self.nodes.as_ref().map_or_else(
                    || "not told".to_string(),
                    |nodes| {
                        nodes
                            .iter()
                            .map(|&(node, kb)| format!("N{node}: {kb} kB"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    }
                )
            ),
        }
    }
}

/// What `/proc/self/smaps` says of the memory from `address` over `bytes`:
/// every address range that meets the block is read, and what it says is
/// summed.  `None` for a fact the kernel does not give, or when the file
/// cannot be read or no range covers the block.
pub fn resident(address: usize, bytes: usize) -> Resident {
    match std::fs::read_to_string("/proc/self/smaps") {
        Ok(text) => of_smaps(&text, address, address.saturating_add(bytes)),
        Err(_) => Resident::default(),
    }
}

/// [`resident`] of the text of an `smaps`: the ranges within `from..to`.
fn of_smaps(text: &str, from: usize, to: usize) -> Resident {
    let mut out = Resident::default();
    let mut huge: Option<u64> = None;
    let mut nodes: Option<BTreeMap<usize, u64>> = None;
    let mut covered = false;
    let mut inside = false;
    for line in text.lines() {
        match range_of(line) {
            Some((start, end)) => {
                inside = start < to && from < end;
                covered |= inside;
            }
            None if inside => {
                if let Some(kb) = after(line, "AnonHugePages:") {
                    huge = Some(huge.unwrap_or(0) + kb);
                } else if let Some(node) = line.trim().strip_prefix('N') {
                    if let Some((node, kb)) = node_kb(node) {
                        nodes
                            .get_or_insert_with(BTreeMap::new)
                            .entry(node)
                            .and_modify(|sum| *sum += kb)
                            .or_insert(kb);
                    }
                }
            }
            None => {}
        }
    }
    if !covered {
        return out;
    }
    out.anon_huge_kb = huge;
    out.nodes = nodes.map(|nodes| nodes.into_iter().collect());
    out
}

/// The `start-end` of an `smaps` line that opens an address range.
fn range_of(line: &str) -> Option<(usize, usize)> {
    let (start, end) = line.split_once(' ')?.0.split_once('-')?;
    Some((
        usize::from_str_radix(start, 16).ok()?,
        usize::from_str_radix(end, 16).ok()?,
    ))
}

/// The kB a stat line of the form `Name:  1234 kB` gives.
fn after(line: &str, name: &str) -> Option<u64> {
    let rest = line.strip_prefix(name)?.trim();
    let (kb, unit) = rest.split_once(' ')?;
    (unit.trim() == "kB").then(|| kb.trim().parse().ok())?
}

/// The node and kB of a stat line of the form `N0=  1234 kB`, given what
/// follows the `N`.
fn node_kb(after_n: &str) -> Option<(usize, u64)> {
    let (node, kb) = after_n.trim().split_once('=')?;
    let kb = kb.trim().strip_suffix(" kB")?.trim();
    Some((node.trim().parse().ok()?, kb.parse().ok()?))
}

#[cfg(test)]
mod tests;
