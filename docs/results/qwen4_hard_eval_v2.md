| Benchmark | Native Qwen4-35B-FP8 | Qwen4-35B-FP8 + Open-SSA | Speedup / Delta |
| :--- | :--- | :--- | :--- |
| Real-Code PPL (16K) | 1.4635 | 1.4903 | ratio=1.0183 |
| GSM8K (10, 2-shot) | 90.0% | 90.0% | +0.0% |
| Common-Words @ 32768 | 100.0% (24.4s) | 100.0% (17.9s) | 1.36x TTFT |
| Common-Words @ 131072 | 100.0% (161.4s) | 0.0% (71.8s) | 2.25x TTFT |
