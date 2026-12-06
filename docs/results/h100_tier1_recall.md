## Table 1 — Pure-GPU Apples-to-Apples (`unified_zero_copy` vs. `dense_fa2`)

| Model | Ctx | Task | Mode | Mitigation | Status | Acc | Prefill TTFT (s) | Prefill (tok/s) | Decode (ms/tok) | Peak VRAM (GiB) |
| :--- | ---: | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | multi_niah | ssa_fp8 | none | OK | 0.0% | 17.49 | 1873.9 | 225.65 | 16.63 |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | multi_niah | ssa_fp8 | freq_mask | OK | 0.0% | 1.29 | 25333.4 | 111.83 | 16.63 |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | multi_niah | ssa_fp8 | pair_norm | OK | 0.0% | 1.35 | 24317.9 | 122.42 | 16.63 |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | multi_niah | ssa_fp8 | hybrid_center | OK | 0.0% | 1.23 | 26704.2 | 113.19 | 16.63 |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | multi_niah | ssa_fp8 | none | OK | 0.0% | 1.21 | 26988.7 | 103.97 | 16.63 |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | multi_niah | ssa_fp8 | freq_mask | OK | 0.0% | 1.31 | 25009.8 | 110.44 | 16.63 |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | multi_niah | ssa_fp8 | pair_norm | OK | 0.0% | 1.36 | 24087.2 | 122.63 | 16.63 |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | multi_niah | ssa_fp8 | hybrid_center | OK | 0.0% | 1.22 | 26752.9 | 112.17 | 16.63 |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | ruler_vt | ssa_fp8 | none | OK | 0.0% | 1.20 | 27339.5 | 103.25 | 16.63 |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | ruler_vt | ssa_fp8 | freq_mask | OK | 0.0% | 1.29 | 25393.8 | 111.50 | 16.63 |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | ruler_vt | ssa_fp8 | pair_norm | OK | 0.0% | 1.34 | 24438.6 | 121.58 | 16.63 |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | ruler_vt | ssa_fp8 | hybrid_center | OK | 0.0% | 1.20 | 27196.6 | 111.93 | 16.63 |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | ruler_vt | ssa_fp8 | none | OK | 0.0% | 1.22 | 26957.1 | 105.41 | 16.63 |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | ruler_vt | ssa_fp8 | freq_mask | OK | 0.0% | 1.31 | 25026.3 | 111.76 | 16.63 |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | ruler_vt | ssa_fp8 | pair_norm | OK | 0.0% | 1.37 | 23930.3 | 120.76 | 16.63 |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | ruler_vt | ssa_fp8 | hybrid_center | OK | 0.0% | 1.22 | 26777.5 | 110.56 | 16.63 |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | multi_niah | ssa_fp8 | none | OK | 0.0% | 4.89 | 26797.6 | 107.51 | 20.11 |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | multi_niah | ssa_fp8 | freq_mask | OK | 0.0% | 5.24 | 24995.4 | 110.02 | 20.11 |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | multi_niah | ssa_fp8 | pair_norm | OK | 0.0% | 5.45 | 24066.6 | 122.47 | 20.11 |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | multi_niah | ssa_fp8 | hybrid_center | OK | 0.0% | 4.94 | 26552.5 | 111.48 | 20.11 |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | multi_niah | ssa_fp8 | none | OK | 0.0% | 4.98 | 26339.8 | 104.23 | 20.12 |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | multi_niah | ssa_fp8 | freq_mask | OK | 0.0% | 5.32 | 24625.1 | 109.08 | 20.12 |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | multi_niah | ssa_fp8 | pair_norm | OK | 0.0% | 5.53 | 23685.1 | 124.16 | 20.12 |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | multi_niah | ssa_fp8 | hybrid_center | OK | 0.0% | 5.02 | 26092.0 | 111.07 | 20.12 |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | ruler_vt | ssa_fp8 | none | OK | 0.0% | 4.92 | 26651.2 | 104.77 | 20.11 |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | ruler_vt | ssa_fp8 | freq_mask | OK | 0.0% | 5.27 | 24888.4 | 108.71 | 20.11 |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | ruler_vt | ssa_fp8 | pair_norm | OK | 0.0% | 5.45 | 24031.6 | 121.50 | 20.11 |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | ruler_vt | ssa_fp8 | hybrid_center | OK | 0.0% | 4.95 | 26475.5 | 111.55 | 20.11 |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | ruler_vt | ssa_fp8 | none | OK | 0.0% | 4.96 | 26403.9 | 105.14 | 20.12 |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | ruler_vt | ssa_fp8 | freq_mask | OK | 0.0% | 5.33 | 24593.6 | 110.70 | 20.12 |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | ruler_vt | ssa_fp8 | pair_norm | OK | 0.0% | 5.53 | 23695.8 | 122.86 | 20.12 |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | ruler_vt | ssa_fp8 | hybrid_center | OK | 0.0% | 5.01 | 26140.7 | 111.21 | 20.12 |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | multi_niah | ssa_fp8 | none | OK | 0.0% | 9.93 | 26390.1 | 323.71 | 24.76 |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | multi_niah | ssa_fp8 | freq_mask | OK | 0.0% | 10.61 | 24706.8 | 126.95 | 24.76 |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | multi_niah | ssa_fp8 | pair_norm | OK | 0.0% | 10.95 | 23935.0 | 152.16 | 24.76 |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | multi_niah | ssa_fp8 | hybrid_center | OK | 0.0% | 10.09 | 25989.4 | 129.29 | 24.76 |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | multi_niah | ssa_fp8 | none | OK | 0.0% | 10.07 | 26026.9 | 149.28 | 24.77 |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | multi_niah | ssa_fp8 | freq_mask | OK | 0.0% | 10.76 | 24362.6 | 127.02 | 24.77 |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | multi_niah | ssa_fp8 | pair_norm | OK | 0.0% | 11.13 | 23551.6 | 149.75 | 24.77 |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | multi_niah | ssa_fp8 | hybrid_center | OK | 0.0% | 10.23 | 25632.0 | 134.04 | 24.77 |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | ruler_vt | ssa_fp8 | none | OK | 0.0% | 9.93 | 26399.6 | 116.05 | 24.76 |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | ruler_vt | ssa_fp8 | freq_mask | OK | 0.0% | 10.61 | 24699.5 | 127.36 | 24.76 |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | ruler_vt | ssa_fp8 | pair_norm | OK | 0.0% | 10.99 | 23859.8 | 151.24 | 24.76 |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | ruler_vt | ssa_fp8 | hybrid_center | OK | 0.0% | 10.08 | 25999.4 | 130.91 | 24.76 |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | ruler_vt | ssa_fp8 | none | OK | 0.0% | 10.07 | 26037.7 | 117.66 | 24.77 |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | ruler_vt | ssa_fp8 | freq_mask | OK | 0.0% | 10.77 | 24350.2 | 126.53 | 24.77 |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | ruler_vt | ssa_fp8 | pair_norm | OK | 0.0% | 11.14 | 23539.5 | 149.76 | 24.77 |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | ruler_vt | ssa_fp8 | hybrid_center | OK | 0.0% | 10.21 | 25666.7 | 132.08 | 24.77 |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | multi_niah | ssa_fp8 | none | OK | 0.0% | 20.80 | 25207.6 | 116.88 | 34.04 |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | multi_niah | ssa_fp8 | freq_mask | OK | 0.0% | 21.88 | 23962.7 | 126.79 | 34.04 |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | multi_niah | ssa_fp8 | pair_norm | OK | 0.0% | 23.03 | 22764.5 | 153.50 | 34.04 |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | multi_niah | ssa_fp8 | hybrid_center | OK | 0.0% | 21.72 | 24139.9 | 133.99 | 34.22 |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | multi_niah | ssa_fp8 | none | OK | 0.0% | 20.83 | 25170.7 | 116.72 | 34.06 |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | multi_niah | ssa_fp8 | freq_mask | OK | 0.0% | 22.21 | 23602.0 | 126.12 | 34.06 |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | multi_niah | ssa_fp8 | pair_norm | OK | 0.0% | 23.33 | 22474.9 | 153.63 | 34.06 |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | multi_niah | ssa_fp8 | hybrid_center | OK | 0.0% | 20.99 | 24983.7 | 135.96 | 34.06 |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | ruler_vt | ssa_fp8 | none | OK | 0.0% | 20.23 | 25916.5 | 117.51 | 34.04 |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | ruler_vt | ssa_fp8 | freq_mask | OK | 0.0% | 21.89 | 23948.6 | 127.42 | 34.04 |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | ruler_vt | ssa_fp8 | pair_norm | OK | 0.0% | 23.06 | 22732.8 | 153.29 | 34.04 |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | ruler_vt | ssa_fp8 | hybrid_center | OK | 0.0% | 21.72 | 24136.7 | 135.61 | 34.22 |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | ruler_vt | ssa_fp8 | none | OK | 0.0% | 20.39 | 25709.3 | 117.72 | 34.06 |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | ruler_vt | ssa_fp8 | freq_mask | OK | 0.0% | 22.22 | 23597.3 | 128.23 | 34.06 |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | ruler_vt | ssa_fp8 | pair_norm | OK | 0.0% | 23.31 | 22487.3 | 151.96 | 34.06 |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | ruler_vt | ssa_fp8 | hybrid_center | OK | 0.0% | 20.98 | 24985.6 | 132.37 | 34.06 |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | multi_niah | ssa_fp8 | none | OK | 0.0% | 41.63 | 25187.1 | 115.65 | 52.61 |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | multi_niah | ssa_fp8 | freq_mask | OK | 0.0% | 45.87 | 22858.4 | 126.17 | 52.61 |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | multi_niah | ssa_fp8 | pair_norm | OK | 0.0% | 48.48 | 21630.5 | 149.82 | 52.61 |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | multi_niah | ssa_fp8 | hybrid_center | OK | 0.0% | 46.41 | 22595.7 | 128.04 | 52.80 |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | multi_niah | ssa_fp8 | none | OK | 0.0% | 42.57 | 24629.9 | 114.88 | 52.65 |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | multi_niah | ssa_fp8 | freq_mask | OK | 0.0% | 46.46 | 22567.3 | 126.33 | 52.65 |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | multi_niah | ssa_fp8 | pair_norm | OK | 0.0% | 49.04 | 21383.3 | 147.97 | 52.65 |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | multi_niah | ssa_fp8 | hybrid_center | OK | 0.0% | 44.08 | 23789.7 | 130.57 | 52.65 |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | ruler_vt | ssa_fp8 | none | OK | 0.0% | 42.07 | 24922.3 | 118.11 | 52.61 |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | ruler_vt | ssa_fp8 | freq_mask | OK | 0.0% | 45.86 | 22866.7 | 124.60 | 52.61 |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | ruler_vt | ssa_fp8 | pair_norm | OK | 0.0% | 48.30 | 21711.7 | 149.43 | 52.61 |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | ruler_vt | ssa_fp8 | hybrid_center | OK | 0.0% | 46.40 | 22597.0 | 128.41 | 52.80 |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | ruler_vt | ssa_fp8 | none | OK | 0.0% | 42.58 | 24623.3 | 114.35 | 52.65 |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | ruler_vt | ssa_fp8 | freq_mask | OK | 0.0% | 46.33 | 22633.8 | 123.67 | 52.65 |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | ruler_vt | ssa_fp8 | pair_norm | OK | 0.0% | 48.97 | 21411.7 | 148.27 | 52.65 |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | ruler_vt | ssa_fp8 | hybrid_center | OK | 0.0% | 44.08 | 23787.5 | 130.27 | 52.65 |

## Table 2 — Beyond-VRAM CPU-Offload (`offload_lossless`, Tagged Separately)

_No CPU-offload trials recorded._

## Table 3 — Exact Router Recall & 2-Level Funnel

| Model | Ctx | Task | Storage | Mitigation | SB | K0 | Recall@K | Far Mass | Total Mass | L0 Chapter | L1 Cond | Needle Hit |
| :--- | ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | multi_niah | pure_gpu | none | 4096 | 16 | 46.8% | 42.2% | 73.3% | 100.0% | 46.8% | 85.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | multi_niah | pure_gpu | freq_mask | 4096 | 16 | 47.7% | 41.9% | 74.4% | 100.0% | 47.7% | 75.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | multi_niah | pure_gpu | pair_norm | 4096 | 16 | 46.4% | 42.4% | 73.9% | 100.0% | 46.4% | 80.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | multi_niah | pure_gpu | hybrid_center | 4096 | 16 | 52.4% | 45.5% | 75.4% | 100.0% | 52.4% | 70.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | multi_niah | pure_gpu | none | 1024 | 16 | 46.8% | 42.2% | 73.3% | 100.0% | 46.8% | 85.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | multi_niah | pure_gpu | freq_mask | 1024 | 16 | 47.7% | 41.9% | 74.4% | 100.0% | 47.7% | 75.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | multi_niah | pure_gpu | pair_norm | 1024 | 16 | 46.4% | 42.4% | 73.9% | 100.0% | 46.4% | 80.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 32,768 | multi_niah | pure_gpu | hybrid_center | 1024 | 16 | 52.4% | 45.5% | 75.4% | 100.0% | 52.4% | 70.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | multi_niah | pure_gpu | none | 4096 | 16 | 38.4% | 28.2% | 64.3% | 100.0% | 38.4% | 55.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | multi_niah | pure_gpu | freq_mask | 4096 | 16 | 40.4% | 29.8% | 65.5% | 100.0% | 40.4% | 65.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | multi_niah | pure_gpu | pair_norm | 4096 | 16 | 40.2% | 29.6% | 64.7% | 100.0% | 40.2% | 60.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | multi_niah | pure_gpu | hybrid_center | 4096 | 16 | 44.8% | 30.4% | 63.5% | 100.0% | 44.8% | 55.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | multi_niah | pure_gpu | none | 1024 | 16 | 38.4% | 28.2% | 64.3% | 100.0% | 38.4% | 55.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | multi_niah | pure_gpu | freq_mask | 1024 | 16 | 40.4% | 29.8% | 65.5% | 100.0% | 40.4% | 65.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | multi_niah | pure_gpu | pair_norm | 1024 | 16 | 40.2% | 29.6% | 64.7% | 100.0% | 40.2% | 60.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 131,072 | multi_niah | pure_gpu | hybrid_center | 1024 | 16 | 44.8% | 30.4% | 63.5% | 100.0% | 44.8% | 55.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | multi_niah | pure_gpu | none | 4096 | 16 | 35.3% | 22.3% | 50.8% | 100.0% | 35.3% | 30.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | multi_niah | pure_gpu | freq_mask | 4096 | 16 | 34.9% | 24.8% | 54.9% | 100.0% | 34.9% | 40.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | multi_niah | pure_gpu | pair_norm | 4096 | 16 | 35.7% | 25.9% | 56.3% | 100.0% | 35.7% | 25.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | multi_niah | pure_gpu | hybrid_center | 4096 | 16 | 44.3% | 27.4% | 51.9% | 100.0% | 44.3% | 35.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | multi_niah | pure_gpu | none | 1024 | 16 | 35.3% | 22.3% | 50.8% | 100.0% | 35.3% | 30.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | multi_niah | pure_gpu | freq_mask | 1024 | 16 | 34.9% | 24.8% | 54.9% | 100.0% | 34.9% | 40.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | multi_niah | pure_gpu | pair_norm | 1024 | 16 | 35.7% | 25.9% | 56.3% | 100.0% | 35.7% | 25.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 262,144 | multi_niah | pure_gpu | hybrid_center | 1024 | 16 | 44.3% | 27.4% | 51.9% | 100.0% | 44.3% | 35.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | multi_niah | pure_gpu | none | 4096 | 16 | 27.1% | 15.2% | 36.6% | 53.6% | 53.3% | 5.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | multi_niah | pure_gpu | freq_mask | 4096 | 16 | 29.6% | 16.6% | 39.0% | 59.0% | 51.7% | 5.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | multi_niah | pure_gpu | pair_norm | 4096 | 16 | 27.7% | 17.7% | 44.4% | 54.3% | 52.4% | 5.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | multi_niah | pure_gpu | hybrid_center | 4096 | 16 | 31.2% | 16.6% | 37.1% | 57.3% | 57.5% | 5.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | multi_niah | pure_gpu | none | 1024 | 16 | 23.4% | 14.2% | 34.2% | 31.9% | 77.8% | 15.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | multi_niah | pure_gpu | freq_mask | 1024 | 16 | 23.5% | 14.1% | 36.4% | 33.7% | 72.0% | 15.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | multi_niah | pure_gpu | pair_norm | 1024 | 16 | 24.6% | 15.4% | 34.2% | 34.1% | 74.5% | 20.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 524,288 | multi_niah | pure_gpu | hybrid_center | 1024 | 16 | 26.2% | 15.2% | 34.9% | 33.3% | 83.0% | 20.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | multi_niah | pure_gpu | none | 4096 | 16 | 20.0% | 11.3% | 30.2% | 41.5% | 55.6% | 0.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | multi_niah | pure_gpu | freq_mask | 4096 | 16 | 18.0% | 10.8% | 29.2% | 39.7% | 51.3% | 0.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | multi_niah | pure_gpu | pair_norm | 4096 | 16 | 19.9% | 11.1% | 30.4% | 39.6% | 58.9% | 0.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | multi_niah | pure_gpu | hybrid_center | 4096 | 16 | 22.7% | 13.5% | 31.1% | 43.4% | 58.9% | 0.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | multi_niah | pure_gpu | none | 1024 | 16 | 18.3% | 10.2% | 30.2% | 26.7% | 72.7% | 0.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | multi_niah | pure_gpu | freq_mask | 1024 | 16 | 17.9% | 9.3% | 28.6% | 24.5% | 77.7% | 0.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | multi_niah | pure_gpu | pair_norm | 1024 | 16 | 18.0% | 9.6% | 27.9% | 25.6% | 75.8% | 0.0% |
| Qwen/Qwen2.5-7B-Instruct-1M | 1,048,576 | multi_niah | pure_gpu | hybrid_center | 1024 | 16 | 25.1% | 14.4% | 30.6% | 32.2% | 81.2% | 0.0% |
