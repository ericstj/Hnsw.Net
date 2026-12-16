using HnswNet;
using Xunit;

namespace Hnsw.Net.Tests;

public sealed class SearchStopConditionTests
{
    [Theory]
    [InlineData(DistanceMetric.Cosine)]
    [InlineData(DistanceMetric.EuclideanL2)]
    [InlineData(DistanceMetric.DotProduct)]
    public void FixedBeamPolicyMatchesLegacySearchAndDoesNotMutateEf(DistanceMetric metric)
    {
        using HnswIndex index = CreateIndex(metric);
        var condition = new RecordingCondition(41, 9);
        Random random = new(191);
        foreach (bool filtered in new[] { false, true })
        {
            if (filtered)
            {
                index.MarkDeleted(17);
                index.MarkDeleted(53);
            }

            Func<long, bool>? filter = filtered ? id => id % 3 != 0 : null;
            for (int q = 0; q < 20; q++)
            {
                float[] query = Enumerable.Range(0, 8).Select(_ => random.NextSingle() * 2 - 1).ToArray();
                var legacy = index.Search(query, 9, filter);
                Assert.Equal(legacy, index.SearchStopConditionClosest(query, condition, filter));
                Assert.Equal(41, index.Ef);
                Assert.True(condition.Added > 0);
                Assert.Equal(condition.Added - condition.Removed, condition.ResultCount);
            }
        }
    }

    [Fact]
    public void PolicyOwnsBudgetsAndCanCancelExpansionBeforeStopping()
    {
        using HnswIndex index = CreateIndex();
        var limited = new RecordingCondition(3, 10);
        Assert.Equal(3, index.SearchStopConditionClosest(new float[8], limited).Count);
        var canceled = new RecordingCondition(30, 30) { CancelExpansion = true };
        Assert.Single(index.SearchStopConditionClosest(new float[8], canceled));
        Assert.Equal(1, canceled.ExpansionChecks);
        Assert.Equal(0, canceled.StoppingChecks);
        Assert.Equal(0, canceled.Considered);
    }

    [Fact]
    public void EmptyAndExcludedResultsDoNotLeakQueryState()
    {
        using var empty = new HnswIndex(8, DistanceMetric.DotProduct);
        var condition = new RecordingCondition(10, 4);
        Assert.Empty(empty.SearchStopConditionClosest(new float[8], condition));
        Assert.Equal(0, condition.Added);
        using HnswIndex index = CreateIndex();
        Assert.Empty(index.SearchStopConditionClosest(new float[8], condition, _ => false));
        Assert.Equal(0, condition.Added);
        Assert.Equal(4, index.SearchStopConditionClosest(new float[8], condition).Count);
        Assert.Throws<ArgumentNullException>(() => index.SearchStopConditionClosest(new float[8], null!));
        Assert.Throws<ArgumentException>(() => index.SearchStopConditionClosest([1], condition));
    }

    [Theory]
    [InlineData("start")]
    [InlineData("add")]
    [InlineData("remove")]
    [InlineData("prune")]
    [InlineData("consider")]
    [InlineData("stop")]
    [InlineData("expand")]
    [InlineData("filter")]
    public void CallbackErrorsReleaseIndexScratchAndCondition(string stage)
    {
        using HnswIndex index = CreateIndex();
        float[] query = [0.2f, -0.5f, 0.1f, 0.7f, -0.3f, 0.6f, -0.9f, 0.4f];
        var expected = index.Search(query, 4);
        var condition = new RecordingCondition(41, 4) { ThrowStage = stage };
        Assert.Equal("policy failure", Assert.Throws<ArithmeticException>(() => index.SearchStopConditionClosest(query, condition)).Message);
        condition.ThrowStage = null;
        Assert.Equal(expected, index.SearchStopConditionClosest(query, condition));
        Assert.Equal(expected, index.Search(query, 4));
    }

    [Fact]
    public void QueryIsSnapshottedBeforeStartCallbackAndResultsOwnTheirStorage()
    {
        using HnswIndex index = CreateIndex();
        float[] query = [0.2f, -0.5f, 0.1f, 0.7f, -0.3f, 0.6f, -0.9f, 0.4f];
        var expected = index.Search(query, 4);
        var condition = new RecordingCondition(41, 4) { Started = () => Array.Fill(query, 1000f) };
        var results = index.SearchStopConditionClosest(query, condition);
        Assert.Equal(expected, results);
        condition.Started = null;
        index.SearchStopConditionClosest(query, condition);
        Assert.Equal(expected, results);
    }

    [Fact]
    public void InvalidPruningPolicyFailsWithoutPoisoningTheIndex()
    {
        using HnswIndex index = CreateIndex();
        var invalid = new RecordingCondition(0, 0) { PruneForever = true };
        Assert.Throws<InvalidOperationException>(() => index.SearchStopConditionClosest(new float[8], invalid));
        Assert.Equal(4, index.Search(new float[8], 4).Count);
    }

    [Fact]
    public void IndependentPoliciesAndLegacySearchesRunConcurrently()
    {
        using HnswIndex index = CreateIndex();
        float[][] queries = Enumerable.Range(0, 20).Select(i => Enumerable.Range(0, 8)
            .Select(d => MathF.Sin(i * 7 + d)).ToArray()).ToArray();
        var expected = queries.Select(q => index.Search(q, 9)).ToArray();
        Parallel.For(0, 200, i => Assert.Equal(expected[i % queries.Length], i % 2 == 0
            ? index.SearchStopConditionClosest(queries[i % queries.Length], new RecordingCondition(41, 9))
            : index.Search(queries[i % queries.Length], 9)));
    }

    [Fact]
    public async Task OverlappingConditionReuseIsRejectedAndSequentialReuseWorks()
    {
        using HnswIndex index = CreateIndex();
        using ManualResetEventSlim entered = new();
        using ManualResetEventSlim release = new();
        var condition = new BlockingCondition(entered, release);
        Task<IReadOnlyList<(long Id, float Distance)>> first = Task.Run(() => index.SearchStopConditionClosest(new float[8], condition));
        try
        {
            Assert.True(entered.Wait(TimeSpan.FromSeconds(10)));
            Assert.Throws<InvalidOperationException>(() => index.SearchStopConditionClosest(new float[8], condition));
        }
        finally
        {
            release.Set();
        }

        var expected = await first;
        Assert.Equal(expected, index.SearchStopConditionClosest(new float[8], condition));
    }

    private static HnswIndex CreateIndex(DistanceMetric metric = DistanceMetric.EuclideanL2)
    {
        var index = new HnswIndex(8, metric, m: 8, efConstruction: 60, seed: 27) { Ef = 41 };
        Random random = new(37);
        for (int i = 0; i < 160; i++)
        {
            index.Add(i, Enumerable.Range(0, 8).Select(_ => random.NextSingle() * 2 - 1).ToArray());
        }

        return index;
    }

    private class RecordingCondition(int ef, int k) : BaseSearchStopCondition
    {
        private readonly Dictionary<long, float> _distances = new();
        public string? ThrowStage { get; set; }
        public Action? Started { get; set; }
        public bool CancelExpansion { get; init; }
        public bool PruneForever { get; init; }
        public int Added { get; private set; }
        public int Removed { get; private set; }
        public int ResultCount => _distances.Count;
        public int ExpansionChecks { get; private set; }
        public int StoppingChecks { get; private set; }
        public int Considered { get; private set; }

        protected override void OnSearchStarted()
        {
            ThrowIfRequested("start");
            _distances.Clear();
            Added = Removed = ExpansionChecks = StoppingChecks = Considered = 0;
            Started?.Invoke();
        }

        public override void AddPointToResult(long id, ReadOnlySpan<float> vector, float distance)
        {
            ThrowIfRequested("add");
            Assert.Equal(8, vector.Length);
            _distances.Add(id, distance);
            Added++;
        }

        public override void RemovePointFromResult(long id, ReadOnlySpan<float> vector, float distance)
        {
            ThrowIfRequested("remove");
            Assert.Equal(8, vector.Length);
            Assert.Equal(_distances[id], distance);
            Assert.True(_distances.Remove(id));
            Removed++;
        }

        public override bool ShouldStopSearch(float candidateDistance, float lowerBound)
        {
            ThrowIfRequested("stop");
            StoppingChecks++;
            return candidateDistance > lowerBound;
        }

        public override bool ShouldConsiderCandidate(float candidateDistance, float lowerBound)
        {
            ThrowIfRequested("consider");
            Considered++;
            return _distances.Count < ef || candidateDistance < lowerBound;
        }

        public override bool ShouldRemoveExtra()
        {
            ThrowIfRequested("prune");
            return PruneForever || _distances.Count > ef;
        }

        public override bool ShouldExpandCandidate(long id, float distance)
        {
            ThrowIfRequested("expand");
            ExpansionChecks++;
            return !CancelExpansion;
        }

        public override void FilterResults(List<(long Id, float Distance)> results)
        {
            ThrowIfRequested("filter");
            Assert.True(results.Zip(results.Skip(1)).All(pair => pair.First.Distance <= pair.Second.Distance));
            if (results.Count > k)
            {
                results.RemoveRange(k, results.Count - k);
            }
        }

        private void ThrowIfRequested(string stage)
        {
            if (ThrowStage == stage)
            {
                throw new ArithmeticException("policy failure");
            }
        }
    }

    private sealed class BlockingCondition(ManualResetEventSlim entered, ManualResetEventSlim release) : RecordingCondition(41, 4)
    {
        protected override void OnSearchStarted()
        {
            base.OnSearchStarted();
            entered.Set();
            if (!release.Wait(TimeSpan.FromSeconds(20)))
            {
                throw new TimeoutException();
            }
        }
    }
}
