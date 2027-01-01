using Tensors;

namespace Part1;

/// <summary>Pictures as tables of brightness, from 0 (black) to 1 (white).</summary>
internal static class Pictures
{
    private const int Height = 11;
    private const int Width = 23; // characters are about twice as high as wide

    /// <summary>A ball with a light shining on it from the top left.</summary>
    public static Tensor Ball()
    {
        Tensor picture = Tensor.Zeros(Height, Width);
        for (int row = 0; row < Height; row++)
        {
            for (int column = 0; column < Width; column++)
            {
                // From -1 to 1, with 0 in the middle of the picture.
                double y = (2.0 * row + 1) / Height - 1;
                double x = (2.0 * column + 1) / Width - 1;
                double depth = 1 - x * x - y * y;
                if (depth >= 0)
                {
                    double light = -0.6 * x - 0.5 * y + 0.6 * Math.Sqrt(depth);
                    picture[row, column] = Math.Clamp(light, 0.1, 1);
                }
            }
        }
        return picture;
    }

    public static Tensor Mirror(Tensor picture)
    {
        int height = picture.Shape[0];
        int width = picture.Shape[1];
        Tensor result = Tensor.Zeros(height, width);
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                result[row, column] = picture[row, width - 1 - column];
            }
        }
        return result;
    }

    /// <summary>Prints pictures next to each other, with darker to lighter characters.</summary>
    public static void Show(params (string Title, Tensor Picture)[] pictures)
    {
        const string shades = " .:-=+*#%@";
        Console.WriteLine("  " + string.Join("   ", pictures.Select(p => p.Title.PadRight(Width))).TrimEnd());
        for (int row = 0; row < Height; row++)
        {
            Console.WriteLine("  " + string.Join("   ", pictures.Select(p => string.Concat(
                p.Picture.Part(row).Values.Select(v =>
                    shades[(int)Math.Round(Math.Clamp(v, 0, 1) * (shades.Length - 1))])))).TrimEnd());
        }
    }
}
