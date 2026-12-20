use super::*;

/// `(length, digest)` of a run of `a` bytes, as Python's `hashlib` gives
/// them: both sides of every block boundary the padding crosses.
const RUNS_OF_A: [(usize, &str); 10] = [
    (
        0,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        3,
        "9834876dcfb05cb167a5c24953eba58c4ac89b1adf57f28f2f9d09af107ee8f0",
    ),
    (
        55,
        "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318",
    ),
    (
        56,
        "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a",
    ),
    (
        63,
        "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34",
    ),
    (
        64,
        "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb",
    ),
    (
        65,
        "635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0",
    ),
    (
        119,
        "31eba51c313a5c08226adf18d4a359cfdfd8d2e816b13f4af952f7ea6584dcfb",
    ),
    (
        120,
        "2f3d335432c70b580af0e8e1b3674a7c020d683aa5f73aaaedfdc55af904c21c",
    ),
    (
        1000,
        "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3",
    ),
];

#[test]
fn fips_180_4_examples() {
    for (text, digest) in [
        (
            &b""[..],
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            &b"abc"[..],
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            &b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"[..],
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
    ] {
        assert_eq!(hex(&sha256(text)), digest);
    }
}

#[test]
fn one_million_a_through_pieces() {
    let mut hash = Sha256::new();
    for _ in 0..1000 {
        hash.update(&[b'a'; 1000]);
    }
    assert_eq!(
        hex(&hash.finish()),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
}

#[test]
fn runs_across_the_block_boundaries() {
    for (len, digest) in RUNS_OF_A {
        assert_eq!(hex(&sha256(&vec![b'a'; len])), digest, "{len} bytes");
    }
}

#[test]
fn pieces_give_the_digest_of_the_whole() {
    let message: Vec<u8> = (0..300u32).map(|n| n as u8).collect();
    let whole = hex(&sha256(&message));
    for cut in 0..=message.len() {
        let mut hash = Sha256::new();
        hash.update(&message[..cut]);
        hash.update(&message[cut..]);
        assert_eq!(hex(&hash.finish()), whole, "cut at {cut}");
    }
    let mut thirds = Sha256::new();
    for piece in message.chunks(37) {
        thirds.update(piece);
    }
    assert_eq!(hex(&thirds.finish()), whole);
    assert_eq!(hex(&[0xab, 0xcd]), "abcd");
}

#[test]
fn small_pieces_give_the_digest_of_the_whole() {
    // A piece that the block being filled takes whole must not be lost:
    // the scope-table digests hash eight bytes at a time.
    let message: Vec<u8> = (0..300u32).map(|n| n as u8).collect();
    let whole = hex(&sha256(&message));
    for piece_len in [1usize, 2, 3, 5, 7, 8, 9, 16, 31, 33, 63, 64, 65] {
        let mut hash = Sha256::new();
        for piece in message.chunks(piece_len) {
            hash.update(piece);
        }
        assert_eq!(hex(&hash.finish()), whole, "pieces of {piece_len}");
    }
    let mut pieces = Sha256::new();
    for &byte in &message {
        pieces.update(&[byte]);
    }
    pieces.update(&[]);
    assert_eq!(hex(&pieces.finish()), whole);
}
