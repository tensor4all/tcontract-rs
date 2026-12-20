//! `kconserv` of a Gamma-centred k-point mesh, from the mesh itself
//! (`momentum.py` of the corpus package).
//!
//! `kconserv[a, b, c]` is the index of the k-point at `k_a - k_b + k_c` on a
//! mesh `[nx, ny, nz]` of Gamma-centred points in PySCF's `make_kpts` order:
//! the last axis is the fastest, so the point `x*ny*nz + y*nz + z` sits at the
//! fractional coordinates `(x/nx, y/ny, z/nz)`, zero-based, and the Gamma
//! point is index 0.  The point at `f_a - f_b + f_c` is therefore the one whose
//! coordinates are `(coords(a) - coords(b) + coords(c)) mod n`, component by
//! component.
//!
//! Nothing is stored.  The manifest names the reference mesh ([`Mesh`]), the
//! record pins the digest of the table it gives ([`Mesh::digest`]), and the
//! port of a realization evaluates `K(a, b, c)` on the mesh
//! ([`crate::seed::realize`]).  The tests pin every mesh the package uses by
//! the digest of the table it used to store and check the group law on every
//! entry.
//!
//! A mesh is built only through [`Mesh::new`], which refuses a list that is
//! not three positive extents and one whose k-point count does not fit a
//! `usize` ([`MeshError`]); every product over a mesh's extents is then
//! known to fit, and no operation on it can overflow.  The table's digest
//! streams the entries into the hash and refuses a table with more entries
//! than a `usize` counts before it enumerates any.

use std::fmt;

use crate::seed::sha256::{hex, Sha256};

/// A Gamma-centred k-point mesh: its extent in each direction, and its
/// k-point count, which [`Mesh::new`] checked to fit a `usize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Mesh {
    nx: usize,
    ny: usize,
    nz: usize,
    /// `nx * ny * nz`.
    nk: usize,
}

/// The reference mesh of the selection: 3x3x3, 27 k-points.
pub const REFERENCE: Mesh = Mesh {
    nx: 3,
    ny: 3,
    nz: 3,
    nk: 27,
};

/// Why `[nx, ny, nz]` is not a mesh this harness can index, or whose table
/// it cannot enumerate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshError {
    /// Not three extents, or one of them is 0.
    Shape,
    /// The k-point count `nx * ny * nz` does not fit a `usize`.
    Overflow,
    /// The table `kconserv[a, b, c]` has more entries than a `usize` counts.
    Table,
}

impl fmt::Display for MeshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            MeshError::Shape => "is not three positive extents",
            MeshError::Overflow => "has more k-points than a usize holds",
            MeshError::Table => "has a table with more entries than a usize holds",
        })
    }
}

impl std::error::Error for MeshError {}

impl Mesh {
    /// The mesh `[nx, ny, nz]`: three positive extents whose product fits a
    /// `usize`.
    ///
    /// # Errors
    ///
    /// [`MeshError::Shape`] when the list is not three long or an extent is
    /// 0; [`MeshError::Overflow`] when `nx * ny * nz` does not fit.
    pub fn new(extents: &[usize]) -> Result<Mesh, MeshError> {
        let [nx, ny, nz] = extents else {
            return Err(MeshError::Shape);
        };
        if *nx == 0 || *ny == 0 || *nz == 0 {
            return Err(MeshError::Shape);
        }
        let nk = nx
            .checked_mul(*ny)
            .and_then(|n| n.checked_mul(*nz))
            .ok_or(MeshError::Overflow)?;
        Ok(Mesh {
            nx: *nx,
            ny: *ny,
            nz: *nz,
            nk,
        })
    }

    /// The number of k-points of the mesh.
    pub fn nk(&self) -> usize {
        self.nk
    }

    /// The mesh as the manifest writes it.
    pub fn as_slice(&self) -> [usize; 3] {
        [self.nx, self.ny, self.nz]
    }

    /// The zero-based coordinates `(x, y, z)` of point `k`; the last axis is
    /// the fastest.
    ///
    /// # Panics
    ///
    /// When `k` is not a point of the mesh, in every profile: a k-point
    /// outside it was refused where it was read, so one that is not came
    /// from outside the mesh, and a modular reduction of it would silently
    /// produce another mesh point in a release build.
    pub fn coords(&self, k: usize) -> (usize, usize, usize) {
        assert!(k < self.nk, "{k} is not a point of the mesh");
        // `ny * nz` fits: `nx * ny * nz` does, and `nx` is at least 1.
        (
            k / (self.ny * self.nz),
            (k / self.nz) % self.ny,
            k % self.nz,
        )
    }

    /// The point at zero-based coordinates; each is taken modulo the axis.
    /// The result is below `nk`, and every product in it fits, since
    /// `nx * ny * nz` does.
    pub fn index(&self, x: usize, y: usize, z: usize) -> usize {
        (x % self.nx) * self.ny * self.nz + (y % self.ny) * self.nz + z % self.nz
    }

    /// `kconserv[a, b, c]`: the k-point of `k_a - k_b + k_c`.
    ///
    /// The per-axis sum is reduced modulo the extent in `u128`: even a mesh
    /// of [`usize::MAX`] along an axis cannot overflow it, so the group law
    /// holds for every valid mesh without a wrapped coordinate.
    pub fn kpoint_of(&self, a: usize, b: usize, c: usize) -> usize {
        let (ax, ay, az) = self.coords(a);
        let (bx, by, bz) = self.coords(b);
        let (cx, cy, cz) = self.coords(c);
        let axis = |x: usize, y: usize, z: usize, extent: usize| -> usize {
            // `x - y + z` modulo `extent`: the coordinates are below the
            // extent, so `extent - y` keeps the difference non-negative.
            ((x as u128 + z as u128 + (extent - y) as u128) % extent as u128) as usize
        };
        self.index(
            axis(ax, bx, cx, self.nx),
            axis(ay, by, cy, self.ny),
            axis(az, bz, cz, self.nz),
        )
    }

    /// SHA-256 over the table's entries as little-endian `u64`, row-major
    /// over `(a, b, c)`: what the record pins in place of the table.  The
    /// package's own digest is over `int64`; the entries are k-point indices,
    /// which are the same bytes.  The entries are streamed into the hash one
    /// at a time; the table is never held.
    ///
    /// # Errors
    ///
    /// [`MeshError::Table`] when the table has more entries than a `usize`
    /// counts, before any entry is enumerated.
    pub fn digest(&self) -> Result<String, MeshError> {
        self.table_entries()?;
        let nk = self.nk;
        let mut hash = Sha256::new();
        for a in 0..nk {
            for b in 0..nk {
                for c in 0..nk {
                    hash.update(&(self.kpoint_of(a, b, c) as u64).to_le_bytes());
                }
            }
        }
        Ok(hex(&hash.finish()))
    }

    /// The number of entries of the table, `nk^3`.
    fn table_entries(&self) -> Result<usize, MeshError> {
        self.nk
            .checked_mul(self.nk)
            .and_then(|square| square.checked_mul(self.nk))
            .ok_or(MeshError::Table)
    }
}

#[cfg(test)]
pub(crate) mod tests;
