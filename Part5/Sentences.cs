namespace Part5;

/// <summary>A tiny world: every sentence that can be made from 40 words.</summary>
internal static class Sentences
{
    private static readonly string[] Sizes = ["", "small ", "big ", "old "];
    public static readonly string[] Animals = ["cat", "dog", "bird", "horse", "cow", "duck", "frog", "goat"];
    public static readonly string[] Verbs = ["eat", "see", "like", "find", "want", "smell"];
    private static readonly string[] Things =
        ["fish", "bread", "milk", "water", "apples", "grass", "the ball", "the tree"];

    /// <summary>One animal eats, but two animals eat: the "s" changes place.</summary>
    public static string[] All()
    {
        return (from size in Sizes
                from animal in Animals
                from verb in Verbs
                from thing in Things
                from sentence in new[]
                {
                    $"the {size}{animal} {verb}s {thing}.",
                    $"the {size}{animal}s {verb} {thing}.",
                }
                select sentence).ToArray();
    }
}
