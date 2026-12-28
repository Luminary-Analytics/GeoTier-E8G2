A faster small-batch E8G2 kernel for MUL_MAT with 1 to 8 columns, for GeoTier-E8G2 v13.0. Same results, bit for bit.
From Steve Heller, StreamingKV LLC, 2026-12-24

WHAT IT DOES
  This is a second step on top of e8g2_rotate_once.patch (sent 2026-12-24), for plain MUL_MAT with 1 to 8 columns and no fused gate:
  the attention projections while writing. After the input has been rotated once, the kernel that walks the rows is replaced by
  mul_mat_vec_e8g2_rotated_fast_kernel. The floating-point operations and their order are the same as before (per row and lane a chain
  of 8 fused multiply-adds from 0, then sum = fma(d/16, acc, sum) over the blocks, then the five shuffle additions), so the output has
  the same bits. No lower precision anywhere. MUL_MAT_ID and the fused gate + up path are not touched.
  What is different:
  1. Sign bits. The index byte of the code is cleared, then one multiplication per pair of fp16 weights puts bit 8+2p on bit 15 and
     bit 9+2p on bit 31. With the index byte cleared the two shifted copies cannot overlap, so there are no carries. That is 2
     instructions per pair instead of about 4.
  2. 5 to 7 rows per warp instead of 4, so the input loads and the loop are shared by more rows.
  3. For some column counts the codes and scales of the next block are loaded before the current block is computed, and for some the
     loop handles two blocks per turn (less address arithmetic).
  Points 2 and 3 are template parameters. Which combination is fastest depends on the number of columns, mostly through the number of
  registers the compiler uses (56 to 255 per thread, which sets how many blocks fit on an SM). We measured all 32 combinations on an
  RTX 3090 and put the fastest per column count into a small table in the launch function. Every entry gives the same bits, so the
  table can be changed freely.

HOW TO APPLY
  In the source tree that build_llama_cpp_e8g2.sh makes (GeoTier-E8G2 commit 508be3b, llama.cpp 98c03e1), AFTER e8g2_rotate_once.patch,
  with or without our first patch (the batched kernel for prompt reading):
      git apply e8g2_fast.patch
  Then build again. It changes ggml/src/ggml-cuda/e8g2.cu and tests/test-e8g2-rotate-once.cpp only. No new files in the build.
  To switch it off at run time: GGML_CUDA_E8G2_FAST=0   (the kernel of e8g2_rotate_once.patch is used again)
  GGML_CUDA_E8G2_ROTATE_ONCE=0 still switches both off.

SPEED OF ONE CALL, RTX 3090 (the card the table was chosen on)
  RTX 3090 24 GB, 300 W power limit, PCIe gen4 x16, nothing else on the card, CUDA 13.2. The kernel alone in a standalone bench of ours
  (not in the patch): random E8G2 blocks, input already rotated, launches back to back over 6 copies of the matrix, best of 7 passes.
  Microseconds per launch, kernel of e8g2_rotate_once.patch -> this one:
      columns        7168 -> 12288                 12288 -> 7168
         1          59.7 ->  50.5   1.18x          57.7 ->  58.1   0.99x
         2         103.2 ->  64.0   1.61x          90.3 ->  64.8   1.39x
         3          91.5 ->  70.2   1.30x         133.6 ->  96.8   1.38x
         4          99.6 ->  86.2   1.16x         119.8 -> 112.1   1.07x
         5         111.0 -> 100.7   1.10x         113.3 -> 105.4   1.07x
         6         124.4 -> 109.3   1.14x         144.6 -> 116.3   1.24x
         7         145.4 -> 129.2   1.13x         164.5 -> 115.0   1.43x
         8         178.6 -> 151.5   1.18x         197.7 -> 127.5   1.55x
  (Nx = N times as fast.) The table was chosen for the mix of a Kimi-K3.1-Pro attention layer, 4 x (7168 -> 12288) plus
  1 x (12288 -> 7168). Smaller matrices gain less, and three cases were a little slower: 3584 -> 3072 at 4 and 6 columns
  (19.0 -> 20.8 and 22.1 -> 23.2 us) and 7168 -> 7168 at 1 column (34.9 -> 36.4 us).

SPEED OF ONE CALL, RTX 5090 Laptop GPU (not the card the table was chosen on)
  RTX 5090 Laptop GPU 24 GB, PCIe gen5 x16, no power limit set, a desktop session running on the same card.
  tests/test-e8g2-rotate-once.cpp, average of 30 calls, one run, including the rotation kernel:
      7168 -> 12288:  1 column 49.7 -> 42.5 us, 2: 67.4 -> 61.8, 3: 74.6 -> 67.6, 4: 79.0 -> 68.7, 8: 120.5 -> 123.2
      12288 -> 7168:  1 column 51.4 -> 47.5 us, 2: 62.8 -> 71.4, 3: 75.6 -> 70.9, 4: 95.6 -> 90.9, 8: 126.2 -> 106.7
  13 of the 16 large cases were faster (1.02x to 1.44x), 3 were slower (0.88x to 0.98x). Times on this card vary by 10 to 20 % from run
  to run, so read these as "smaller gain than on the 3090", not as exact numbers.

WHAT WE LEARNED ABOUT THE KERNEL ON THE WAY (RTX 3090)
  - It is limited by the number of instructions, not by memory: with every row reading the same row it was only 13 to 32 % faster.
  - A float codebook in shared memory (no fp16 conversion, fewer instructions) took about twice the time. The 4 KB fp16 codebook stays.
  - 2 or 3 rows per warp were slower than 4.
  - Instructions per row and block of 256 weights (sm_86): 1 column 48.5 -> 38, 2 columns 57.5 -> 53, 3 columns 69 -> 61. At 2 and 3
    columns most of the gain is not the instruction count: the earlier kernel's code for these column counts needs more time per
    instruction than the best combinations do. We did not establish why.

TESTS
  On v13.0 + e8g2_rotate_once.patch + this patch, tree made only with git apply, built for sm_86 and sm_120
  (RTX 5090 Laptop GPU, CUDA 13.2):
    tests/test-e8g2-rotate-once.cpp (extended by this patch to three settings: your kernel, rotate once, fast): 81 of 81 cases
    bit-identical in all three (28 million values), and within the 5e-4 limit of the CPU backend.
    test-backend-ops, E8G2 MUL_MAT and MUL_MAT_ID: 16 of 16 pass, with GGML_CUDA_E8G2_FAST on and off.
  On the RTX 3090 (in our own tree, same kernel text): the same test, 81 of 81 bit-identical; and in the bench all 32 combinations
  x 4 matrix sizes x 1 to 8 columns bit-identical to the earlier kernel (1,024 of 1,024), which itself was bit-identical to a plain
  C version of the same sums on the CPU.
  When we broke the new kernel on purpose (one sign bit from the wrong bit of the code; the lanes added in another order), the
  comparisons failed.
  Compiles for sm_80, sm_86, sm_89, sm_90 and sm_120.

NOT TESTED, AND LIMITS
  - v13.1: both patches (e8g2_rotate_once.patch, then this one) apply cleanly with git apply to the v13.1 source (v13.0 tree plus your
    three new apply scripts of commit e6bf121). We did NOT build or run that tree. In v13.1 plain MUL_MAT with up to 8 columns still
    goes to this kernel as far as we can read mm.cu.
  - Run only on sm_86 (RTX 3090) and sm_120 (RTX 5090 Laptop GPU). For sm_80, sm_89 and sm_90 it is compiled only. On sm_80 the
    compiler spills 4 to 40 bytes of registers in the kernels for 5, 7 and 8 columns; speed there is unknown.
  - The table is tuned on one RTX 3090 for two matrix sizes. Other cards and sizes get the same table without measurement. If a
    card does worse, GGML_CUDA_E8G2_FAST=0 is the way back, and the table is 8 lines.
  - Whole-model speed depends on how much of a step the attention projections are; we give no whole-model number here.
  - E8G2 only, MUL_MAT only. The same three changes should carry over to MUL_MAT_ID and to E8RM13. We did not try.

WHO WROTE IT
  Claude (Anthropic's AI model) wrote the code and ran the tests, working for Steve Heller. Steve does not write or review CUDA, so
  please review it as you would any outside contribution.

LICENSE
  MIT, the same as GeoTier-E8G2 and llama.cpp. Copyright (c) 2026 StreamingKV LLC. The MIT text in your LICENSE file applies.
