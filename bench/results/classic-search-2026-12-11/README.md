# Classic search allocation and sorting

The ordinary `Search` overload reuses a query snapshot and does not create a
filter closure when no filter or deleted nodes are present. Top-one selection
uses the same distance/ID comparison without sorting the candidate list.
Construction sorts candidates once, during neighbor selection. Distance
reductions, tie ordering, search budgets and result ownership are unchanged.

BenchmarkDotNet 0.15.8, .NET 10.0.16, Windows x64, Intel i7-13800H. Search
uses a seeded 128-vector, 64-dimensional graph (M=32, construction ef=200,
search ef=16). Builds use the same workload as the
[storage growth comparison](../storage-growth-2026-12-11/README.md).
The before implementation already includes geometric storage growth.

| Metric | k | Before mean (µs) | After mean (µs) | Bytes/query before → after |
|---|---:|---:|---:|---:|
| Cosine | 1 | 8.203 | 6.387 | 352 → 40 |
| Cosine | 10 | 7.147 | 6.910 | 496 → 184 |
| Euclidean L2 | 1 | 7.429 | 8.951 | 352 → 40 |
| Euclidean L2 | 10 | 8.001 | 9.706 | 496 → 184 |
| Dot product | 1 | 7.010 | 6.457 | 352 → 40 |
| Dot product | 10 | 8.086 | 7.204 | 496 → 184 |

Build means at 128 and 2,048 vectors were 16.96 → 15.11 ms and
682.26 → 694.38 ms. The allocation savings are consistent across metrics;
latency is not. Both L2 search cases were slower in these runs, and the large
build did not improve. These are managed before/after measurements, not
comparisons against native hnswlib.

```powershell
$env:DOTNET_PROCESSOR_COUNT = '1'
$env:DOTNET_TieredCompilation = '0'
dotnet run -c Release --project bench\Hnsw.Net.Benchmarks -- --filter '*AssignmentSearchBenchmarks*' '*StorageGrowthBenchmarks*' --inProcess --warmupCount 3 --iterationCount 6 --iterationTime 200 --outliers DontRemove --exporters json --artifacts <output-directory>
```

The JSON retains every sample. All 80 Release tests passed with hardware
intrinsics both enabled and disabled, including top-one tie ordering and
query-snapshot and result-ownership regression coverage.
