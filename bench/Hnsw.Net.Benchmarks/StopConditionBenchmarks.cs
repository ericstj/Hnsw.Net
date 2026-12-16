using BenchmarkDotNet.Attributes;
using HnswNet;

namespace HnswNet.Benchmarks;

[MemoryDiagnoser]
public class StopConditionBenchmarks
{
    private HnswIndex _index = null!;
    private float[] _query = null!;
    private FixedBeamCondition _condition = null!;

    [Params(16, 64, 256)]
    public int Dimension { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        Random random = new(1234);
        _index = new HnswIndex(Dimension, DistanceMetric.DotProduct, m: 16, efConstruction: 80, seed: 42)
        {
            Ef = 64,
        };
        float[] vector = new float[Dimension];
        for (int id = 0; id < 2048; id++)
        {
            for (int d = 0; d < Dimension; d++)
            {
                vector[d] = random.NextSingle() * 2 - 1;
            }

            _index.Add(id, vector);
        }

        _query = new float[Dimension];
        for (int d = 0; d < Dimension; d++)
        {
            _query[d] = random.NextSingle() * 2 - 1;
        }

        _condition = new FixedBeamCondition(64, 10);
    }

    [GlobalCleanup]
    public void Cleanup() => _index.Dispose();

    [Benchmark(Baseline = true)]
    public IReadOnlyList<(long Id, float Distance)> FixedBeam() => _index.Search(_query, 10);

    [Benchmark]
    public IReadOnlyList<(long Id, float Distance)> StopCondition() => _index.SearchStopConditionClosest(_query, _condition);

    private sealed class FixedBeamCondition(int ef, int k) : BaseSearchStopCondition
    {
        private int _count;

        protected override void OnSearchStarted() => _count = 0;

        public override void AddPointToResult(long id, ReadOnlySpan<float> vector, float distance) => _count++;

        public override void RemovePointFromResult(long id, ReadOnlySpan<float> vector, float distance) => _count--;

        public override bool ShouldStopSearch(float candidateDistance, float lowerBound) => candidateDistance > lowerBound;

        public override bool ShouldConsiderCandidate(float candidateDistance, float lowerBound) => _count < ef || candidateDistance < lowerBound;

        public override bool ShouldRemoveExtra() => _count > ef;

        public override void FilterResults(List<(long Id, float Distance)> results)
        {
            if (results.Count > k)
            {
                results.RemoveRange(k, results.Count - k);
            }
        }
    }
}
