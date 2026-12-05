"""Evaluation & benchmarking suite for Open-SSA."""

from evals.bench_kernels import (
    benchmark_ssa_vs_sdpa,
    theoretical_attention_flops_ratio,
    write_benchmark_reports,
)
from evals.hard_benchmarks import (
    build_codebase_qa_prompt,
    build_common_words_prompt,
    build_variable_tracking_prompt,
    score_codebase_qa,
    score_common_words,
    score_numeric_answer,
)
from evals.perplexity import compare_dense_vs_ssa_perplexity, evaluate_perplexity
from evals.ruler_niah import (
    chunked_prefill_and_greedy_decode,
    evaluate_ruler_hf,
    evaluate_ruler_synthetic,
)

__all__ = [
    "benchmark_ssa_vs_sdpa",
    "build_codebase_qa_prompt",
    "build_common_words_prompt",
    "build_variable_tracking_prompt",
    "chunked_prefill_and_greedy_decode",
    "compare_dense_vs_ssa_perplexity",
    "evaluate_perplexity",
    "evaluate_ruler_hf",
    "evaluate_ruler_synthetic",
    "score_codebase_qa",
    "score_common_words",
    "score_numeric_answer",
    "theoretical_attention_flops_ratio",
    "write_benchmark_reports",
]
