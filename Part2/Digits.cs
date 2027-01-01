namespace Part2;

/// <summary>The digits 0 to 9 as 5x7 pixel pictures.</summary>
internal static class Digits
{
    private const int Width = 5;
    public const int Height = 7;
    public const int PixelCount = Width * Height;

    // The digits 0 to 9 side by side: # is ink and . is paper.
    private static readonly string[] Pictures =
    [
        ".###.  ..#..  .###.  #####  ...#.  #####  ..##.  #####  .###.  .###.",
        "#...#  .##..  #...#  ...#.  ..##.  #....  .#...  ....#  #...#  #...#",
        "#..##  ..#..  ....#  ..#..  .#.#.  ####.  #....  ...#.  #...#  #...#",
        "#.#.#  ..#..  ...#.  ...#.  #..#.  ....#  ####.  ..#..  .###.  .####",
        "##..#  ..#..  ..#..  ....#  #####  ....#  #...#  .#...  #...#  ....#",
        "#...#  ..#..  .#...  #...#  ...#.  #...#  #...#  .#...  #...#  ...#.",
        ".###.  .###.  #####  .###.  ...#.  .###.  .###.  .#...  .###.  .##..",
    ];

    /// <summary>One value per pixel: 1 for ink, 0 for paper.</summary>
    public static double[] Pixels(int digit)
    {
        // Take the part of every row that belongs to this digit.
        return Pictures.SelectMany(row => row.Split("  ")[digit])
                       .Select(c => c == '#' ? 1.0 : 0.0)
                       .ToArray();
    }

    /// <summary>A copy in which some random pixels are inverted.</summary>
    public static double[] Flip(double[] pixels, int count, Random random)
    {
        var result = (double[])pixels.Clone();
        int[] order = Enumerable.Range(0, PixelCount).ToArray();
        random.Shuffle(order);
        foreach (int i in order.Take(count))
        {
            result[i] = 1 - result[i];
        }
        return result;
    }

    public static string Row(double[] pixels, int row)
    {
        return string.Concat(pixels.Skip(row * Width).Take(Width).Select(p => p > 0.5 ? '#' : '.'));
    }
}
