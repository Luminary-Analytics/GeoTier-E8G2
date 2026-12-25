Faster small-batch E8G2 kernels for CUDA, for GeoTier-E8G2 v13.0. Same results, bit for bit.
From Steve Heller, StreamingKV LLC, 2026-12-24

WHAT IT DOES
  Your small-batch kernel (mul_mat_vec_e8g2_kernel: MUL_MAT with up to 8 columns, MUL_MAT_ID with up to 128 tokens) rotates the
  activations (sign flips + FWHT-256) inside the row loop, so the same input is rotated again for every two rows of the weights.
  This patch rotates each input once, in a small kernel of its own, and the rows then read the rotated copy. Everything after that is
  your arithmetic in your order, so the output has the same bits.
  It covers MUL_MAT and MUL_MAT_ID, with and without the fused gate + up + GLU, F32 and BF16.
  This is the writing side. The batched kernel we sent on 2026-12-23 is for prompt reading. Each patch works without the other.

HOW TO APPLY
  In the source tree that build_llama_cpp_e8g2.sh makes (GeoTier-E8G2 commit 508be3b, llama.cpp 98c03e1), with or without our first patch:
      git apply e8g2_rotate_once.patch
  Then build again. No new files in the build, so no new cmake configure step.
  To switch it off at run time: GGML_CUDA_E8G2_ROTATE_ONCE=0

SPEED OF ONE CALL (tests/test-e8g2-rotate-once.cpp, average of 30 calls; your kernel -> this one)
                                                       RTX 3090                      RTX 5090 Laptop GPU
  MUL_MAT 7168 -> 12288 (attention of Kimi-K3.1-Pro)
      1 token                                          153 ->  61 us   2.5x as fast  103 ->  46 us   2.2x as fast
      3 tokens                                         372 ->  87 us   4.3x          261 ->  71 us   3.7x
      8 tokens                                         933 -> 164 us   5.7x          665 -> 110 us   6.0x
  MUL_MAT_ID, routed experts of Kimi-K3.1-Pro, 16 per token
      gate + up fused, 1 token                         295 -> 169 us   1.7x          245 -> 160 us   1.5x
      gate + up fused, 8 tokens                        2.7 -> 1.4 ms   1.9x          2.1 -> 1.2 ms   1.7x
      gate + up fused, 128 tokens                       68 ->  24 ms   2.8x           57 ->  22 ms   2.6x
      down, 1 token                                    224 ->  92 us   2.4x          172 ->  71 us   2.4x
      down, 8 tokens                                   2.0 -> 0.62 ms  3.2x          1.5 -> 0.58 ms  2.6x
  The gain grows with the size. Small matrices (up to about 1,000 rows of 512) gain little or nothing with a few tokens, and some calls are
  about 2 us slower.

SPEED OF FULL KIMI
  Full 896-expert Kimi-K3.1-Pro-E8G2, RTX 3090 24 GB, PCIe gen4 x16, 300 W limit, all experts computed by the CPU from Optane, your DSpark
  draft model, 3 prompts x 128 tokens, the same text written both times, one run each:
      1.397 -> 1.494 tok/s   1.07x as fast (0.106 s less per step). Same drafts and same accepted tokens in both runs.
  Here the experts are on the CPU, so only the attention part gains. We have not measured a whole model with experts on the card,
  where the MUL_MAT_ID numbers above count too.

TESTS ON v13.0 + ONLY THIS PATCH (RTX 5090 Laptop GPU 24 GB, CUDA 13.2)
  tests/test-e8g2-rotate-once.cpp (in the patch): 81 of 81 cases bit-identical to your kernel (28 million values), and within the
  5e-4 limit of the CPU backend. It covers row counts that do not divide by 4, broadcasting, pruned experts (id -1) and BF16. The same test
  passes on the RTX 3090. When we broke an earlier version of the new kernel on purpose, the comparison failed.
  test-backend-ops, E8G2 MUL_MAT and MUL_MAT_ID: 16 of 16 pass, with the switch on and off.

LIMITS
  - It needs a little scratch memory on the card: 4 bytes per activation value (0.2 MB for 8 tokens of 7168).
  - E8G2 only. Your E8RM13 kernel also rotates the input inside the row loop, so the same change should help there. We did not try it.
  - Tested on one RTX 3090 and one RTX 5090 Laptop GPU, one card at a time.

WHO WROTE IT
  Claude (Anthropic's AI model) wrote the code and ran the tests, working for Steve Heller. Steve does not write or review CUDA, so
  please review it as you would any outside contribution.

LICENSE
  MIT, the same as GeoTier-E8G2 and llama.cpp. Copyright (c) 2026 StreamingKV LLC. The MIT text in your LICENSE file applies.
