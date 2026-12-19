//! Counter-based random words and the tensor key (`rng.py`).
//!
//! Philox4x64-10 (Salmon, Moraes, Dror and Shaw, "Parallel random numbers:
//! as easy as 1, 2, 3", SC11, doi:10.1145/2063384.2063405): every element is
//! a pure function of its own index, so a tensor is the same array whether
//! it is generated slab by slab, on any thread count, in any order.
//!
//! Port provenance: a close translation of `philox_reference`, `tensor_key`
//! and `_indices` of `corpus/seed_generator/rng.py`; see the module docs.
//! The multipliers, the Weyl constants, the round and the stream label are
//! the vendored generator contract's ([`crate::seed::contract`]), which
//! states those of the reference implementation Random123 v1.14.0
//! (`include/Random123/philox.h`): the key is advanced before every round
//! but the first.  The contract is resolved once into a [`Parameters`]
//! value, `Copy`, which the generation path takes once per range (the
//! element loop of `fill_words` in [`crate::seed::generator`]) and never
//! per element.  The tests check the stream against the known-answer
//! vectors Random123 publishes, an oracle for those values.

use crate::seed::contract::contract;
use crate::seed::sha256::sha256;

/// The versioned first field of every tensor label.
pub fn stream_label() -> &'static str {
    contract().generator.stream_label.as_str()
}

/// The two Philox multipliers.
pub fn multipliers() -> (u64, u64) {
    contract().generator.philox.multipliers
}

/// The two Weyl constants the key is advanced by.
pub fn weyl() -> (u64, u64) {
    contract().generator.philox.weyl
}

/// The round count.
pub fn rounds() -> usize {
    contract().generator.philox.rounds
}

/// The Philox parameters the stream is defined by: the two multipliers, the
/// two Weyl constants and the round count, read from the contract once
/// ([`Parameters::of_contract`]) and carried by value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parameters {
    multipliers: (u64, u64),
    weyl: (u64, u64),
    rounds: usize,
}

impl Parameters {
    /// The contract's parameters.
    pub fn of_contract() -> Parameters {
        let philox = &contract().generator.philox;
        Parameters {
            multipliers: philox.multipliers,
            weyl: philox.weyl,
            rounds: philox.rounds,
        }
    }

    /// Philox4x64 of one counter under these parameters: the definition of
    /// the stream.
    ///
    /// One round is `hi0, lo0 = mulhilo(M0, c0); hi1, lo1 = mulhilo(M1, c2);
    /// out = (hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0)`, with the key advanced
    /// by the Weyl constants before every round but the first.
    #[inline]
    pub fn philox(self, counter: [u64; 4], key: Key) -> Words {
        let (m0, m1) = self.multipliers;
        let (w0, w1) = self.weyl;
        let (mut k0, mut k1) = (key.0[0], key.0[1]);
        let [mut c0, mut c1, mut c2, mut c3] = counter;
        for round in 0..self.rounds {
            if round != 0 {
                k0 = k0.wrapping_add(w0);
                k1 = k1.wrapping_add(w1);
            }
            let (hi0, lo0) = mulhilo(c0, m0);
            let (hi1, lo1) = mulhilo(c2, m1);
            let out = [hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0];
            [c0, c1, c2, c3] = out;
        }
        Words([c0, c1, c2, c3])
    }

    /// The four words of the canonical index `j` at rejection attempt
    /// `attempt`: element `j` at attempt `r` is the counter `(j, r, 0, 0)`.
    #[inline]
    pub fn words(self, key: Key, j: u64, attempt: u32) -> Words {
        self.philox([j, u64::from(attempt), 0, 0], key)
    }
}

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
    let label = format!("{}|{base_seed}|{tensor_id}", stream_label());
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

/// Philox4x64-10 of one counter under the contract's parameters: the
/// definition of the stream.  The parameters are resolved here for a caller
/// outside the generation path; a loop over elements takes a
/// [`Parameters`] once and calls [`Parameters::philox`].
pub fn philox(counter: [u64; 4], key: Key) -> Words {
    Parameters::of_contract().philox(counter, key)
}

/// The four words of the canonical index `j` at rejection attempt
/// `attempt`: element `j` at attempt `r` is the counter `(j, r, 0, 0)`.
/// Resolves the contract's parameters for each call; the generation path
/// uses [`Parameters::words`].
#[inline]
pub fn words(key: Key, j: u64, attempt: u32) -> Words {
    Parameters::of_contract().words(key, j, attempt)
}

#[cfg(test)]
mod tests;
