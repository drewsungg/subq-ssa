| Benchmark | Native Qwen4-35B-FP8 | Qwen4-35B-FP8 + Open-SSA | Speedup / Delta |
| :--- | :--- | :--- | :--- |
| Real-Code PPL (16K) | 1.4472 | 1.4812 | ratio=1.0235 |
| ARC-Easy (25) | 100.0% | 100.0% | +0.0% |
| GSM8K (10, 2-shot) | 90.0% | 70.0% | -20.0% |
| VT 4-hop @ 32768 | 100.0% (28.8s) | 100.0% (20.1s) | 1.43x TTFT |
| VT 4-hop @ 131072 | 0.0% (202.6s) | 100.0% (81.7s) | 2.48x TTFT |
| Common-Words @ 32768 | 0.0% (21.9s) | 0.0% (16.2s) | 1.35x TTFT |
| Common-Words @ 131072 | 0.0% (151.8s) | 0.0% (67.7s) | 2.24x TTFT |
| Codebase-QA @ 32768 | 25.0% (27.9s) | 75.0% (20.8s) | 1.34x TTFT |
| Codebase-QA @ 131072 | 100.0% (201.9s) | 100.0% (81.4s) | 2.48x TTFT |
