use std::collections::HashMap;
use std::hash::{BuildHasher, Hash, Hasher};
use std::time::Instant;
use tcontract_kernel::scatter::ScatterMap;
fn main() {
    for rank in [1usize, 3, 7, 30] {
        let ext: Vec<i64> = (0..rank).map(|i| 2 + (i as i64 % 3)).collect();
        let mut st = vec![1i64; rank];
        for i in 1..rank { st[i] = st[i - 1] * ext[i - 1]; }
        let n = 2_000_000u32;
        let t = Instant::now();
        let mut sink = 0usize;
        for _ in 0..n { let m = ScatterMap::new(std::hint::black_box(&ext), std::hint::black_box(&st)); sink += m.len(); }
        let derive = t.elapsed().as_nanos() as f64 / n as f64;
        let rs = std::collections::hash_map::RandomState::new();
        let t = Instant::now();
        for _ in 0..n { let mut h = rs.build_hasher(); std::hint::black_box(&ext).hash(&mut h); std::hint::black_box(&st).hash(&mut h); sink ^= h.finish() as usize; }
        let hash = t.elapsed().as_nanos() as f64 / n as f64;
        // full intern lookup (hit): hash + probe + key compare
        let mut map: HashMap<(Vec<i64>, Vec<i64>), usize> = HashMap::new();
        map.insert((ext.clone(), st.clone()), 1);
        let t = Instant::now();
        for _ in 0..n { sink += *map.get(&(std::hint::black_box(ext.clone()), st.clone())).unwrap(); }
        let lookup_with_alloc = t.elapsed().as_nanos() as f64 / n as f64;
        println!("rank {rank:2}: ScatterMap::new {derive:6.1} ns | SipHash key {hash:6.1} ns | map lookup incl. key build(2 Vec allocs) {lookup_with_alloc:6.1} ns  ({sink})");
    }
}
