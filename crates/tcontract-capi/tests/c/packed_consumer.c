/* A consumer of the pinned upstream headers that takes the packed route: a
   c64 contraction whose contracted axes do not fuse in A, so the planner
   declines faer and runs the packed driver, which needs the built-in kernel
   families of the library's production build. */
#include <stdio.h>
#include <tapp.h>

#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); return 1; } } while (0)

int main(void) {
  TAPP_handle handle;
  CHECK(TAPP_check_success(TAPP_create_handle(&handle)), "create handle");

  /* D[i,l] = sum_{j,k} A[i,j,k] B[j,k,l], with A stored so the contracted axes
     j (extent 2, stride 64) and k (extent 4, stride 8) do not chain: a fused
     j*k axis would need stride 8 * 4 = 32, not 64, so there is no copy-free
     fusion and the packed driver runs. A's strides are disjoint (i spans 0..7,
     k spans 0..31 in blocks of 8, j spans 64..95); B and D are compact. Complex
     values are interleaved (re, im) doubles. */
  enum { NI = 8, NJ = 2, NK = 4, NL = 8 };
  int64_t ea[3] = {NI, NJ, NK}, sa[3] = {1, 64, 8};
  int64_t eb[3] = {NJ, NK, NL}, sb[3] = {1, 2, 8};
  int64_t ed[2] = {NI, NL}, sd[2] = {1, 8};
  TAPP_tensor_info ia, ib, id;
  CHECK(TAPP_check_success(TAPP_create_tensor_info(&ia, TAPP_C64, 3, ea, sa)), "info A");
  CHECK(TAPP_check_success(TAPP_create_tensor_info(&ib, TAPP_C64, 3, eb, sb)), "info B");
  CHECK(TAPP_check_success(TAPP_create_tensor_info(&id, TAPP_C64, 2, ed, sd)), "info D");
  int64_t la[3] = {'i', 'j', 'k'}, lb[3] = {'j', 'k', 'l'}, ld[2] = {'i', 'l'};
  TAPP_tensor_product pplan;
  CHECK(TAPP_check_success(TAPP_create_tensor_product(
            &pplan, handle, TAPP_IDENTITY, ia, la, TAPP_IDENTITY, ib, lb,
            TAPP_IDENTITY, id, ld, TAPP_IDENTITY, id, ld, TAPP_DEFAULT_PREC)),
        "create packed product");
  enum { NA = 96, NB = 64, ND = 64 };
  static double ca[2 * NA], cb[2 * NB], cd[2 * ND];
  for (int e = 0; e < 2 * NA; e++) ca[e] = 0.0;
  for (int i = 0; i < NI; i++)
    for (int j = 0; j < NJ; j++)
      for (int k = 0; k < NK; k++) {
        int off = i + 64 * j + 8 * k;
        ca[2 * off] = i + j + k + 1;
        ca[2 * off + 1] = i + 2 * j + 3 * k + 1;
      }
  for (int j = 0; j < NJ; j++)
    for (int k = 0; k < NK; k++)
      for (int l = 0; l < NL; l++) {
        int off = j + 2 * k + 8 * l;
        cb[2 * off] = j + 2 * k + 3 * l + 1;
        cb[2 * off + 1] = 2 * j - k + l - 1;
      }
  for (int e = 0; e < 2 * ND; e++) cd[e] = -1.0;
  double calpha[2] = {1.0, 0.0}, cbeta[2] = {0.0, 0.0};
  CHECK(TAPP_check_success(TAPP_execute_product(pplan, 0, NULL, calpha, ca, cb, cbeta, TAPP_IN_PLACE, cd)),
        "execute packed");
  for (int l = 0; l < NL; l++)
    for (int i = 0; i < NI; i++) {
      double re = 0.0, im = 0.0;
      for (int j = 0; j < NJ; j++)
        for (int k = 0; k < NK; k++) {
          int aoff = i + 64 * j + 8 * k;
          int boff = j + 2 * k + 8 * l;
          double ar = ca[2 * aoff], ai = ca[2 * aoff + 1];
          double br = cb[2 * boff], bi = cb[2 * boff + 1];
          re += ar * br - ai * bi;
          im += ar * bi + ai * br;
        }
      int off = i + NI * l; /* D compact column-major */
      CHECK(cd[2 * off] == re && cd[2 * off + 1] == im, "packed c64 values");
    }
  CHECK(TAPP_check_success(TAPP_destroy_tensor_product(pplan)), "destroy packed product");
  CHECK(TAPP_check_success(TAPP_destroy_tensor_info(ia)), "destroy A info");
  CHECK(TAPP_check_success(TAPP_destroy_tensor_info(ib)), "destroy B info");
  CHECK(TAPP_check_success(TAPP_destroy_tensor_info(id)), "destroy D info");

  CHECK(TAPP_check_success(TAPP_destroy_handle(handle)), "destroy handle");
  printf("packed_consumer ok\n");
  return 0;
}
