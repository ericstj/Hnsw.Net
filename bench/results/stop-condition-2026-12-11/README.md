# Stop-condition scratch reuse

BenchmarkDotNet 0.15.8, .NET 10.0.16, Windows 11, Intel i7-13800H.
`DOTNET_PROCESSOR_COUNT=1`; only one port validation/benchmark job ran at a time.
This compares the managed stop-condition implementation before and after scratch
reuse, not Hnsw.Net against native hnswlib.

Each case uses 2,048 seeded dot-product vectors, M=16, construction ef=80,
search ef=64, k=10, and dimensions 16/64/256. The policy preserves its stable
distance/insertion-order priorities. The ordinary `Search` implementation and
distance reductions are unchanged. Query snapshots, policy queues and sorting
scratch are reused; returned result lists remain independently owned.

| Dimensions | Policy before, mean us (SD) | Policy after, mean us (SD) | Allocated before/after, bytes/query |
| --- | ---: | ---: | ---: |
| 16 | 74.10 (23.148) | 36.89 (0.454) | 29,681 / 1,083 |
| 64 | 36.79 (3.593) | 30.46 (0.392) | 29,872 / 1,080 |
| 256 | 68.97 (2.965) | 62.28 (2.876) | 30,641 / 1,081 |

Allocation falls by approximately 96%. Timing is indicative, not a universal
speedup claim: the 16-dimensional baseline is particularly noisy, and the
unchanged ordinary-search control also varies between runs (83.45/87.21,
28.02/40.75, and 59.02/58.77 us before/after). Short iteration warnings apply.
Pooled buffers retain peak capacity per scratch instance, trading retained memory
for less per-query allocation. The raw JSON files retain every sample; no outliers
were removed. They also contain all ordinary-search control measurements.

Command used for both revisions, with distinct artifact directories:

```powershell
$env:DOTNET_PROCESSOR_COUNT = '1'
dotnet run -c Release --project bench\Hnsw.Net.Benchmarks -- --filter '*StopConditionBenchmarks*' --inProcess --warmupCount 3 --iterationCount 6 --iterationTime 200 --outliers DontRemove --exporters json --artifacts <output-directory>
```

The before run used the same benchmark with fresh policy queues/query storage and
LINQ sorting per search. The after run uses the pooled implementation. Existing
metric/filter/deletion parity, callback-exception recovery and concurrency tests
cover the traversal; the snapshot/ownership regression also exercises reuse of
the policy and scratch without mutating earlier returned results.
