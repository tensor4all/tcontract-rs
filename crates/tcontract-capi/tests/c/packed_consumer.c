/* A consumer of the pinned upstream headers that takes the packed route: a c64
   contraction above the default faer bound, which runs the packed driver and so
   needs the built-in kernel families of the library's production build. */
#include <stdio.h>
#include <tapp.h>

#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); return 1; } } while (0)

int main(void) {
  TAPP_handle handle;
  CHECK(TAPP_check_success(TAPP_create_handle(&handle)), "create handle");
  int64_t la[2] = {'i', 'k'}, lb[2] = {'k', 'j'}, ld[2] = {'i', 'j'};

  /* The packed route: a c64 contraction above the default faer bound
     (m*n*k = 64^3 > 2^17) runs the packed driver, which needs the built-in
     kernel families of the library's production build. A = identity, so
     D must equal B. Complex values are interleaved (re, im) doubles. */
  enum { N = 64 };
  int64_t en[2] = {N, N}, sn[2] = {1, N};
  TAPP_tensor_info ic;
  CHECK(TAPP_check_success(TAPP_create_tensor_info(&ic, TAPP_C64, 2, en, sn)), "info c64");
  TAPP_tensor_product pplan;
  CHECK(TAPP_check_success(TAPP_create_tensor_product(
            &pplan, handle, TAPP_IDENTITY, ic, la, TAPP_IDENTITY, ic, lb,
            TAPP_IDENTITY, ic, ld, TAPP_IDENTITY, ic, ld, TAPP_DEFAULT_PREC)),
        "create packed product");
  static double ca[2 * N * N], cb[2 * N * N], cd[2 * N * N];
  for (int j = 0; j < N; j++)
    for (int i = 0; i < N; i++) {
      ca[2 * (i + N * j)] = (i == j) ? 1.0 : 0.0;
      ca[2 * (i + N * j) + 1] = 0.0;
      cb[2 * (i + N * j)] = i + 2 * j;
      cb[2 * (i + N * j) + 1] = i - j;
      cd[2 * (i + N * j)] = cd[2 * (i + N * j) + 1] = -1.0;
    }
  double calpha[2] = {1.0, 0.0}, cbeta[2] = {0.0, 0.0};
  CHECK(TAPP_check_success(TAPP_execute_product(pplan, 0, NULL, calpha, ca, cb, cbeta, TAPP_IN_PLACE, cd)),
        "execute packed");
  for (int e = 0; e < 2 * N * N; e++) CHECK(cd[e] == cb[e], "packed c64 values");
  CHECK(TAPP_check_success(TAPP_destroy_tensor_product(pplan)), "destroy packed product");
  CHECK(TAPP_check_success(TAPP_destroy_tensor_info(ic)), "destroy c64 info");

  CHECK(TAPP_check_success(TAPP_destroy_handle(handle)), "destroy handle");
  printf("packed_consumer ok\n");
  return 0;
}
