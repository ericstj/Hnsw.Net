using BenchmarkDotNet.Attributes;
using HnswNet;

namespace HnswNet.Benchmarks;

[MemoryDiagnoser]
public class StorageGrowthBenchmarks
{
    private float[][] _vectors = null!;

    [Params(1, 128, 2048)]
    public int Count { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        Random random = new(1234);
        _vectors = new float[Count][];
        for (int id = 0; id < Count; id++)
        {
            _vectors[id] = new float[64];
            for (int d = 0; d < 64; d++)
            {
                _vectors[id][d] = random.NextSingle() * 2 - 1;
            }
        }
    }

    [Benchmark]
    public int Build()
    {
        using HnswIndex index = new(64, DistanceMetric.DotProduct, m: 16, efConstruction: 80, seed: 42);
        for (int id = 0; id < Count; id++)
        {
            index.Add(id, _vectors[id]);
        }

        return index.Count;
    }
}
