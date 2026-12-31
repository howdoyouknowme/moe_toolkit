# Qualification status

The toolkit is a working prototype for the supported floating-point layouts.
It is not release-qualified under the requested zero-diagnostic gates.

## Local checks

The checks ran on Windows 11, Python 3.14.2 and PyTorch 2.16.0 CPU. The
Transformers reference runtime was 4.51.3.

| Check | Result |
|---|---|
| pytest with warnings treated as errors | 15 passed |
| Ruff configured rules | Passed |
| mypy strict | Passed |
| Pyright strict with warnings enabled | Passed |
| wemake-python-styleguide through Flake8 | Failed, 267 diagnostics |

The Wemake diagnostics include function complexity, local variable counts,
module import counts and naming rules. The configuration retains the
styleguide's default checks without diagnostic suppressions. The full output
is in `qualification/wemake.txt`.

Tests cover synthetic separate, packed and sharded layouts, byte-preserving
round trips, edited bundles, standalone loading, trace replay, hidden caches,
fixed-baseline interventions and tiny reference models of both families.

## Performance

`qualification-benchmark.json` contains raw timings for a tiny CPU Mixtral
fixture, including 30 measured compute iterations after five warm-ups.
The fixture is too small to qualify throughput or latency on production
checkpoints. Sampled RSS is not peak RSS. Filesystem caches were not cleared.

GPU execution, real large checkpoints, cold I/O, peak memory, the 70% export
throughput target and production tracing overhead remain unqualified. The
runtime benchmark measures selected capture without disk I/O. Run
`moe-tool benchmark` on the intended hardware and checkpoint to collect
workload-specific measurements.

## Repeating the checks

```text
python -m moe_toolkit.qualify --output NEW_REPORT_DIRECTORY
```

This command exits nonzero if any check fails and saves each check's output.
The qualification requirements file pins the top-level packages used locally.
GPU and other platforms need their own dependency locks and qualification.
