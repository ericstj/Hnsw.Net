namespace HnswNet;

/// <summary>Controls a single ground-layer search, following hnswlib's search-stop-condition lifecycle.</summary>
/// <remarks>
/// The index does not retain this object. Different instances can run concurrently; overlapping use of
/// the same instance throws. Stateful implementations must reset their state in <see cref="OnSearchStarted" />.
/// Traversal callbacks run under the index's read lock and must not call back into that index.
/// <see cref="OnSearchStarted" /> runs before acquiring the lock. Distances use the
/// index's metric (in particular, dot-product distance is negative inner product, not one minus it).
/// </remarks>
public abstract class BaseSearchStopCondition
{
    private int _inUse;

    /// <summary>Resets per-query state before traversal, including searches of an empty index.</summary>
    protected virtual void OnSearchStarted() { }

    /// <summary>Observes an accepted, live result. The vector span is valid only during the callback.</summary>
    public abstract void AddPointToResult(long id, ReadOnlySpan<float> vector, float distance);

    /// <summary>Observes removal of the worst result, with that removed point's actual distance.</summary>
    public abstract void RemovePointFromResult(long id, ReadOnlySpan<float> vector, float distance);

    /// <summary>Decides whether to terminate before expanding the closest pending candidate.</summary>
    public abstract bool ShouldStopSearch(float candidateDistance, float lowerBound);

    /// <summary>Decides whether a newly scored neighbor enters the frontier and, if allowed, the results.</summary>
    public abstract bool ShouldConsiderCandidate(float candidateDistance, float lowerBound);

    /// <summary>Decides whether to remove another worst result. Must return false when no results remain.</summary>
    public abstract bool ShouldRemoveExtra();

    /// <summary>Filters or reorders the closest-first results after traversal. Do not add new points.</summary>
    public abstract void FilterResults(List<(long Id, float Distance)> results);

    /// <summary>
    /// Optionally skips a pending candidate before the stopping check. Returning true does not override
    /// <see cref="ShouldStopSearch" />. Unlike a result filter, this can cancel an evicted frontier entry.
    /// </summary>
    public virtual bool ShouldExpandCandidate(long id, float distance) => true;

    internal void BeginSearch()
    {
        if (Interlocked.CompareExchange(ref _inUse, 1, 0) != 0)
        {
            throw new InvalidOperationException("A search stop condition cannot be used by overlapping searches.");
        }

        try
        {
            OnSearchStarted();
        }
        catch
        {
            EndSearch();
            throw;
        }
    }

    internal void EndSearch() => Volatile.Write(ref _inUse, 0);
}
