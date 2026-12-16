/// The realized rows, in the registry's order: their calls are made from
/// parent tensors, the operands slices, gathered sectors and blocks of
/// tensors larger than they are, as the route makes them.
const REALIZED: [&str; 12] = [
    "pbc_rccsd_corpus/t2.wvoov_exchange",
    "pbc_rccsd_corpus/energy.w",
    "pbc_rccsd_corpus/t1.svovv",
    "pbc_rccsd_corpus/t2.lvv",
    "pbc_rccsd_corpus/wvovo.t1_virtual",
    "pbc_rccsd_corpus/t2.occupied",
    "pbc_rccsd_corpus/lac.vovv",
    "pbc_rccsd_corpus/t1.fov_theta",
    "pbc_rccsd_corpus/tau.t1_outer",
    "pbc_rccsd_t_corpus/T.connected.virtual",
    "pbc_rccsd_t_corpus/T.connected.occupied",
    "pbc_rccsd_t_corpus/T.disconnected",
];

/// The two rows of the fourteen that are stated and not realized.
const PLAN_ONLY: [&str; 2] = ["pbc_rccsd_corpus/t2.vvvv", "pbc_rccsd_corpus/wvvvv.t1"];
