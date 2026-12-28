//! The checked example for issue #289: streamed contraction over a tiled
//! reduction axis with plan reuse, origin-based A slices, reused B tile
//! storage, and overwrite-to-accumulation on a sentinel destination.

#[path = "../examples/streamed_tiles.rs"]
mod streamed_tiles;

#[test]
fn streamed_tiles_example_matches_its_reference() {
    streamed_tiles::run().unwrap();
}
