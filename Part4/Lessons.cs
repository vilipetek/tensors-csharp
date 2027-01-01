namespace Part4;

/// <summary>
/// Beginnings of sentences, like "the cat near the trees". Who could eat here:
/// one animal, many animals, or nobody?
/// </summary>
internal static class Lessons
{
    private static readonly string[] Animals = ["cat", "dog", "bird", "horse"];
    private static readonly string[] Places = ["tree", "house", "lake", "road"];
    private static readonly string[] Endings = ["", "s"];

    /// <summary>
    /// All sentences with their answers: -1 for one animal, 1 for many and 0
    /// for none. How many trees or houses there are does not matter.
    /// </summary>
    public static (string Text, double Answer)[] All()
    {
        return (from first in Animals.Concat(Places)
                from place in Places
                where first != place
                from s1 in Endings
                from s2 in Endings
                select ($"the {first}{s1} near the {place}{s2}",
                        !Animals.Contains(first) ? 0.0 : s1 == "" ? -1 : 1)).ToArray();
    }
}
