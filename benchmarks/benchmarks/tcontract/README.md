# tcontract benchmarks

Benchmarks for the new tcontract parts. Every binary takes `--threads N`,
builds its `tcontract_exec::Exec` from it (a serial context lending the run's own
`ArenaProvider` for 1, a bounded pool borrowed through `Exec` otherwise),
rejects conflicting thread environment
variables, and prints the verified width. Measure 1T and 4T in the same
session, pinned with `taskset` inside one L3 domain on idle cores.

| Binary | Page |
| --- | --- |
| `exec_entry` | [exec_entry](exec_entry/README.md): tcontract-exec entry cost, strided map and packed GEMM through `Exec` |
| `contract` | [contract](contract/README.md): binary contraction corpus, permute+GEMM vs TBLIS-style |
| `inner_product` | [inner_product](inner_product/README.md): the batched inner product against `mul` + `reduce_sum` |
