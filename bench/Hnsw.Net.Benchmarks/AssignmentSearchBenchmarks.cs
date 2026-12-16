using BenchmarkDotNet.Attributes;
using HnswNet;

namespace HnswNet.Benchmarks;

[MemoryDiagnoser]
public class AssignmentSearchBenchmarks
{
    private HnswIndex _index = null!;
    private float[] _query = null!;

    [Params(DistanceMetric.Cosine, DistanceMetric.EuclideanL2, DistanceMetric.DotProduct)]
    public DistanceMetric Metric { get; set; }

    [Params(1, 10)]
    public int K { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        Random random = new(1234);
        _index = new HnswIndex(64, Metric, m: 32, efConstruction: 200, seed: 42) { Ef = 16 };
        float[] vector = new float[64];
        for (int id = 0; id < 128; id++)
        {
            for (int d = 0; d < vector.Length; d++)
            {
                vector[d] = random.NextSingle() * 2 - 1;
            }

            _index.Add(id, vector);
        }

        _query = new float[64];
        for (int d = 0; d < _query.Length; d++)
        {
            _query[d] = random.NextSingle() * 2 - 1;
        }
    }

    [GlobalCleanup]
    public void Cleanup() => _index.Dispose();

    [Benchmark]
    public IReadOnlyList<(long Id, float Distance)> Search() => _index.Search(_query, K);
}
