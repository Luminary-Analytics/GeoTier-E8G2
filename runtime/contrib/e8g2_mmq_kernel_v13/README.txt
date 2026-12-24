Batched E8G2 matrix multiply for CUDA (MMQ), for GeoTier-E8G2 v13.0
From Steve Heller, StreamingKV LLC, 2026-12-23

WHAT IT DOES
  In v13.0, an E8G2 MUL_MAT_ID with more than 128 tokens (or a MUL_MAT with more than 8) falls back to one step per expert: turn
  the expert into an fp16 copy, then call cuBLAS. This patch sends those batches through llama.cpp's own batched quantized path
  (MMQ) instead. The kernel reads the 2-bit codes directly, groups the tokens by expert on the card, and makes no fp16 copy.
  It speeds up prompt reading.
  Smaller batches still use your kernel, so ordinary one-token writing does not change.

HOW TO APPLY
  1. Let build_llama_cpp_e8g2.sh make the patched source tree (GeoTier-E8G2 commit 508be3b, llama.cpp 98c03e1).
  2. In that tree:   git apply e8g2_mmq_kernel.patch
  3. Build again. The patch adds a new .cu file, so run the cmake configure step again, not only the build.
  To switch it off at run time: GGML_CUDA_E8G2_MMQ=0

SPEED ON v13.0
  Full 896-expert Kimi-K3.1-Pro-E8G2, RTX 3090 24 GB, PCIe gen4 x16, 300 W limit, all experts in Optane (fsdax), one run each.
  -b 4096 -ub 4096 -t 32 --moe-cache-mib 1024 --moe-cache-cpu-share 1.0, and LLAMA_MOE_IOURING=0 (see the next section).
      3,959-token prompt, kernel off -> on           39.7 -> 72.2 tok/s    1.8x as fast
      with your DSpark draft model, 3,701 tokens     reads 67.7 tok/s, writes 1.76 tok/s (295 of 380 draft tokens accepted)
      6 of 6 planted facts found at 4K with the draft model on.

IMPORTANT ON OPTANE: TURN THE NEW io_uring READER OFF
  With v13.0's default reader the same runs read only 15.7 tok/s (kernel off) and 17.6 tok/s (kernel on), because the card waits
  for data: it was only 15-20% busy. With LLAMA_MOE_IOURING=0 (your thread pool) reading is 2.5x as fast with the kernel off and 4x as fast
  with it on. Writing is about the same.
  We have not looked for the cause in the code. Our guess: on Optane in fsdax mode, direct reads through io_uring finish inside the
  submitting thread, so one thread does all the reading. We did not test NVMe drives, where your reader may well be faster.

SPEED WITH YOUR 2026-12-17 CODE + THIS KERNEL (longer prompts, not repeated on v13.0)
  Same machine and model, --moe-cache-mib 1024.
      8,000-token prompt, -ub 4096    41.6 -> 73.1 tok/s    1.76x as fast
      8,000-token prompt, -ub 8192    107.6 tok/s           (without the kernel these flags ran out of card memory)
      4K, 32K and 128K prompts, -ub 2048                    1.5x as fast
  With -ub 8192 it used all but 0.6 GB of the card.

ACCURACY: NOT BIT-IDENTICAL TO YOUR CARD PATH
  It uses your int8 codebook (the one your CPU path uses) and int8 activations with one scale per 32 values. Sums are fp32.
  Error against an exact double-precision reference (NMSE): your fp16 card path about 1e-5, this kernel 7e-5, your CPU path 9e-5.
  The llama.cpp test limit is 5e-4. On Kimi, 92 of 94 compared next-token choices were the same as with your card path.
  6 of 6 planted facts were found at 4K, 32K and 128K tokens.

TESTS ON v13.0
  RTX 5090 Laptop GPU 24 GB, CUDA 13.2. The two tests below also pass on the RTX 3090.
  test-backend-ops, E8G2 MUL_MAT and MUL_MAT_ID: 42 of 42 pass, with the kernel on and with it off.
  tests/test-e8g2-mmq-exact.cpp (in the patch): all 4 cases pass, this kernel about 7e-5, your CPU path 9e-5, limit 5e-4.
  Time for one MUL_MAT_ID, 128 experts, 16 used per token, 3584 x 3072 (test-backend-ops perf, average of up and down shapes):
      tokens     kernel off    kernel on
         256        8.8 ms       2.1 ms     4.2x as fast
         584       11.9 ms       2.5 ms     4.7x as fast
       1,168       17.1 ms       4.8 ms     3.6x as fast

A SUGGESTION: LOWER THE 128-TOKEN LIMIT FOR E8G2
  v13.0 sends an E8G2 MUL_MAT_ID with up to 128 tokens to ggml_cuda_mul_mat_vec_e8g2. This patch does not change that rule. As an
  experiment we set the limit to 8, so that those batches also use the new kernel. Same card, same test:
      tokens     your path     new kernel
           9        2.5 ms       0.8 ms
          16        4.5 ms       1.0 ms
          32        9.0 ms       1.1 ms
          64       18.1 ms       1.5 ms
         128       36.3 ms       1.8 ms
  It should help short prompts and the last piece of a long one. The rule is in two places in ggml-cuda/mm.cu ("<= 128") and
  E8RM13 shares it, so change it for E8G2 only. Your path for these batches is practically exact (NMSE 2e-14), the new kernel is not
  (7e-5). On v13.0 we only timed this change; we did not run the accuracy tests with it.

LIMITS
  - E8G2 only. E8RM13 and Matryoshka blocks do not use it.
  - NVIDIA Turing or newer. Not tested with several cards.
  - No fused gate + up + GLU version of the batched path.

WHO WROTE IT
  Claude (Anthropic's AI model) wrote the code and ran the tests, working for Steve Heller. Steve does not write or review CUDA, so
  please review it as you would any outside contribution.

LICENSE
  MIT, the same as GeoTier-E8G2 and llama.cpp. Copyright (c) 2026 StreamingKV LLC. The MIT text in your LICENSE file applies.
