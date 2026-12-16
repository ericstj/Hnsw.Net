# On-demand vector storage

Heap vector storage grows the final chunk geometrically instead of allocating a
full approximately 256 MiB chunk for the first vector. Full chunks retain the same
slot addressing and maximum size. Stream loads reserve their known vector count;
later additions can grow that partial chunk. Distance kernels, graph construction,
search algorithms and persistence bytes are unchanged.

BenchmarkDotNet 0.15.8, .NET 10.0.16, Windows 11, Intel i7-13800H,
`DOTNET_PROCESSOR_COUNT=1`. Each build adds seeded 64-dimensional dot-product
vectors, M=16, construction ef=80, seed=42, and disposes the index. Input creation
is outside timing. Only one port validation/benchmark job ran at a time.
These are managed before/after measurements, not comparisons with native hnswlib.

| Vectors | Before mean ms (SD) | After mean ms (SD) | Before allocated MiB | After allocated KiB |
| --- | ---: | ---: | ---: | ---: |
| 1 | 16.88 (.540) | .02130 (.01943) | 256.00 | 5.28 |
| 128 | 53.17 (1.101) | 48.39155 (1.91320) | 256.12 | 187.91 |
| 2,048 | 459.65 (4.133) | 521.76934 (41.38311) | 257.73 | 2,778.53 |

The small-index allocation reduction is deterministic, but this is **not an
across-the-board build latency improvement**: the largest case was slower in this
window. It also has much greater timing variance. Tiny after-growth builds have
short-iteration warnings and should not be used for precise speedup ratios.
Eight measured iterations, three warmups, one invocation per iteration; every
sample is retained, including outliers. JSON files contain the full samples.

```powershell
$env:DOTNET_PROCESSOR_COUNT = '1'
dotnet run -c Release --project bench\Hnsw.Net.Benchmarks -- --filter '*StorageGrowthBenchmarks*' --inProcess --warmupCount 3 --iterationCount 8 --invocationCount 1 --unrollFactor 1 --outliers DontRemove --exporters json --artifacts <output-directory>
```

Both runs rebuild the benchmark consumer against the corresponding library.
The before implementation already includes the separate stop-condition scratch
reuse optimization. Only heap storage growth differs here. The 74-test Release
suite was run normally and with hardware intrinsics disabled. Focused regressions
check bounded small-index allocation and exact vector preservation through growth
after a 33-vector stream load, subsequent additions to 257 vectors, and another
persistence round trip at dimensions 3 and 64. Existing mapped-load, deletion,
concurrency and numerical-oracle tests remain in that suite.
