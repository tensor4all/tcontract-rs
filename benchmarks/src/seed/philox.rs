//! Counter-based random words and the tensor key (`rng.py`).
//!
//! Philox4x64-10 (Salmon, Moraes, Dror and Shaw, "Parallel random numbers:
//! as easy as 1, 2, 3", SC11, doi:10.1145/2063384.2063405): every element is
//! a pure function of its own index, so a tensor is the same array whether
//! it is generated slab by slab, on any thread count, in any order.
//!
//! Port provenance: a close translation of `philox_reference`, `tensor_key`
//! and `_indices` of `corpus/seed_generator/rng.py`; see the module docs.
//! The multipliers, the Weyl constants and the round are those of the
//! reference implementation Random123 v1.14.0 (`include/Random123/philox.h`):
//! the key is advanced before every round but the first.

use crate::seed::sha256::sha256;

/// The versioned first field of every tensor label.
pub const STREAM_LABEL: &str = "zqcbench-seed/1";

pub const PHILOX_M: (u64, u64) = (0xD2E7470EE14C6C93, 0xCA5A826395121157);
pub const PHILOX_W: (u64, u64) = (0x9E3779B97F4A7C15, 0xBB67AE8584CAA73B);
pub const PHILOX_ROUNDS: usize = 10;

/// The 128-bit Philox key of a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key(pub [u64; 2]);

/// The four output words of one counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Words(pub [u64; 4]);

/// The key of a tensor: the first 16 bytes of SHA-256 of the versioned
/// label, little-endian.
///
/// It depends on nothing but the base seed and the tensor's stable id: not
/// on its extents, layout, dtype, the row that uses it or its slabbing.
pub fn tensor_key(base_seed: u64, tensor_id: &str) -> Key {
    let label = format!("{STREAM_LABEL}|{base_seed}|{tensor_id}");
    let digest = sha256(label.as_bytes());
    let (first, _) = digest.split_at(16);
    let (k0, k1) = first.split_at(8);
    Key([
        u64::from_le_bytes(k0.try_into().expect("eight bytes")),
        u64::from_le_bytes(k1.try_into().expect("eight bytes")),
    ])
}

/// The high and low 64-bit halves of the 128-bit product of two words.
#[inline]
fn mulhilo(a: u64, b: u64) -> (u64, u64) {
    let product = u128::from(a) * u128::from(b);
    ((product >> 64) as u64, product as u64)
}

/// Philox4x64-10 of one counter: the definition of the stream.
///
/// One round is `hi0, lo0 = mulhilo(M0, c0); hi1, lo1 = mulhilo(M1, c2);
/// out = (hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0)`, with the key advanced
/// by the Weyl constants before every round but the first.
pub fn philox(counter: [u64; 4], key: Key) -> Words {
    let (mut k0, mut k1) = (key.0[0], key.0[1]);
    let [mut c0, mut c1, mut c2, mut c3] = counter;
    for round in 0..PHILOX_ROUNDS {
        if round != 0 {
            k0 = k0.wrapping_add(PHILOX_W.0);
            k1 = k1.wrapping_add(PHILOX_W.1);
        }
        let (hi0, lo0) = mulhilo(c0, PHILOX_M.0);
        let (hi1, lo1) = mulhilo(c2, PHILOX_M.1);
        let out = [hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0];
        [c0, c1, c2, c3] = out;
    }
    Words([c0, c1, c2, c3])
}

/// The four words of the canonical index `j` at rejection attempt
/// `attempt`: element `j` at attempt `r` is the counter `(j, r, 0, 0)`.
#[inline]
pub fn words(key: Key, j: u64, attempt: u32) -> Words {
    philox([j, u64::from(attempt), 0, 0], key)
}

#[cfg(test)]
mod tests;
