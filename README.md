# How Low Can We Go? Quantizing Qwen3-4B

## Goal
Find how far Qwen3-4B can be quantized before quality breaks, using:
1. a blockwise quantizer written from scratch in PyTorch, and
2. the real llama.cpp GGUF formats (Q8_0 down to IQ1_S).

## Setup
- Model: `Qwen/Qwen3-4B` (about 4.02B parameters, 36 layers, fp16 baseline about 8 GB)
- Hardware: Google Colab, Tesla T4 (15 GB)
- llama.cpp commit: `4fd791031e645eb8627aeac5fcc720a0826fe276` (CUDA build, arch 75)
- Eval data: WikiText-2 (test split). The imatrix calibration text comes from the train split.

## Part 1: Quantization from scratch
Built step by step, with each result checked against expectations.

1. **Per-tensor absmax quantization:** MSE falls about 4x per extra bit. At 2 bits, one outlier sets the scale and most weights round to zero.
2. **Blockwise quantization (block 32):** each block gets its own scale. Real cost is `bits + 16/32` bits per weight.
3. **Block size sweep (4-bit):** block 32 is roughly the break-even point. Smaller blocks cost more storage than they gain in accuracy, and spending bits on a wider integer is better value.
4. **Real Qwen3-4B layer (`layers.10.mlp.down_proj`):** max/std is 45.5 (Gaussian is about 4). Per-tensor 4-bit zeroed 99.8% of weights, while block-32 4-bit gave relative error of about 0.01.
5. **Asymmetric (scale + min) quantization:** fixes the wasted level at 2 bits but costs extra metadata. It is slightly worse than symmetric at equal bits per weight.
6. **Scale precision:** storing scales in fp16 or bf16 changes error by less than 0.1%.

## Part 2: Whole-model fake quantization (own quantizer)
All `nn.Linear` layers inside the 36 blocks were quantized (block 32, symmetric). Embeddings, `lm_head` (tied) and norms stay fp16. Weights are quantized, dequantized and written back in fp16. A control run of the unquantized model against its own reference logits gave KL = 0.0, which validates the pipeline.

| Bits | bpw (layers) | PPL | KL vs fp16 |
|---|---|---|---|
| fp16 | 16 | 13.64 | 0 |
| 8 | 8.5 | 13.68 | 0.00076 |
| 6 | 6.5 | 13.86 | 0.0109 |
| 5 | 5.5 | 13.69 | 0.0379 |
| 4 | 4.5 | 14.78 | 0.155 |
| 3 | 3.5 | 27.87 | 1.064 |
| 2 | 2.5 | 799,311 | 11.28 |

Perplexity was noisy at high bits (6-bit looked worse than 5-bit), while KL rose at every step.

## Part 3: llama.cpp formats
Quantized from an fp16 GGUF. Formats from Q3_K_M down use an imatrix. KL and PPL come from `llama-perplexity` on 32 chunks of 512 tokens (about 16k tokens).

| Format | bpw | Size (GB) | PPL | KL | Top-token agreement |
|---|---|---|---|---|---|
| Q8_0 | 8.51 | 4.28 | 12.075 | 0.0025 | 97.6% |
| Q6_K | 6.57 | 3.31 | 12.089 | 0.0084 | 96.0% |
| Q5_K_M | 5.74 | 2.89 | 11.989 | 0.0196 | 94.2% |
| Q4_K_M | 4.96 | 2.50 | 12.365 | 0.0710 | 89.9% |
| Q3_K_M | 4.12 | 2.08 | 13.236 | 0.1561 | 85.1% |

## Findings so far
- Quality falls gradually down to about 5 bpw, then faster below about 4 bpw.
- Real formats beat the naive quantizer at 4 to 6 bpw, with roughly 8 to 15x lower KL at a similar size.
- At 8 bits there is no clear difference (Q8_0 KL 0.0025 vs naive 0.00076). The comparison is inconclusive because the setups differ.
- KL and top-token agreement were more reliable than perplexity for ranking formats.

## Caveats
- The llama.cpp PPL (about 12) and the PyTorch PPL (13.64) are not comparable: different tokenization path and eval length.
- The naive-vs-llama.cpp plot is approximate: different text and chunks, and the naive bpw conversion assumes the embedding stays fp16.
- All results are for Qwen3-4B only.

## Pending
- Evaluate IQ3_XXS (file already quantized, about 3.1 bpw)
- Quantize and evaluate Q2_K, IQ2_XXS, IQ1_M, IQ1_S (the 2-bit and 1.5-bit range)
- fp16 baseline PPL on the llama.cpp setup
- Optional: GSM8K / MMLU, tokens/sec
- Final report

## Files (Google Drive: `quant_project/`)
- `kl_results.csv` (own quantizer KL), `llamacpp_results.csv` (llama.cpp results), `kl_vs_bpw.png` (comparison plot)
- `ref_logits/` (fp16 reference logits), `imatrix.dat` (if copied), `llama_bin.tar.gz` (if saved)