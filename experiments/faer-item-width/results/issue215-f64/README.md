# Published rows of tensor4all/tcontract-rs#215 (2026-12-28)

Transcribed from the tables of
<https://github.com/tensor4all/tcontract-rs/issues/215#issuecomment-8135614189>
(measured by Ryo-wtnb11). The raw `ROW` lines are not here.

2 x Xeon Platinum 9242, exclusive node, Linux 4.18, Rust 1.100.0, f64;
tcontract 0.23.0, tcontract-exec 0.18.0, threadteam 0.7.4, colmat 0.37.0,
t4a-private-gemm-x86 0.1.34, nothing set.

- `square.csv`: `N x N x N` on a team of `budget`. Times are the median over 5
  processes of each process's median warm call, with the minimum and maximum;
  `old_*` is the decision and the prediction of the row before #215.
- `one-row-block.csv`: widths 1 and 2 of the two one-row-block shapes on a team
  of 96, one process per line (`rev` reverses the order, `numa0` is a control
  with `PRIVATE_GEMM_X86_NUMA=0`).
