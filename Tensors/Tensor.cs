namespace Tensors;

/// <summary>
/// A box of numbers with a shape. The shape can have any number of dimensions:
/// none for a single number, one for a list, two for a table, and so on.
/// </summary>
public sealed class Tensor
{
    // However many dimensions there are, the numbers sit in one long list.
    private readonly double[] _values;
    private readonly int[] _shape;

    // How far to move in the list to get to the next index of each dimension.
    private readonly int[] _steps;

    /// <param name="shape">The size of each dimension, for example [2, 3] for
    /// two rows of three numbers.</param>
    /// <param name="values">All numbers in reading order: row by row, from left
    /// to right.</param>
    public Tensor(int[] shape, params double[] values)
    {
        int count = CountOf(shape);
        if (values.Length != count)
        {
            throw new ArgumentException(
                $"Shape {Describe(shape)} needs {count} numbers but got {values.Length}", nameof(values));
        }

        _shape = (int[])shape.Clone();
        _values = (double[])values.Clone();

        // The last dimension moves one step at a time. Every dimension before
        // it has to skip everything that comes after.
        _steps = new int[shape.Length];
        int step = 1;
        for (int d = shape.Length - 1; d >= 0; d--)
        {
            _steps[d] = step;
            step *= shape[d];
        }
    }

    /// <summary>A tensor in which every number is 0.</summary>
    public static Tensor Zeros(params int[] shape)
    {
        return new Tensor(shape, new double[CountOf(shape)]);
    }

    /// <summary>Puts tensors of the same shape on top of each other.</summary>
    public static Tensor Stack(params Tensor[] parts)
    {
        if (parts.Length == 0)
        {
            throw new ArgumentException("Nothing to stack", nameof(parts));
        }
        foreach (Tensor part in parts)
        {
            CheckSameShape(parts[0], part);
        }
        return new Tensor([parts.Length, .. parts[0]._shape], parts.SelectMany(p => p._values).ToArray());
    }

    /// <summary>The size of each dimension.</summary>
    public IReadOnlyList<int> Shape => _shape;

    /// <summary>All numbers in reading order.</summary>
    public IReadOnlyList<double> Values => _values;

    /// <summary>One number. Needs one index per dimension, counted from 0.</summary>
    public double this[params int[] index]
    {
        get => _values[Position(index)];
        set => _values[Position(index)] = value;
    }

    /// <summary>Where in the long list the number with this index is.</summary>
    public int Position(params int[] index)
    {
        if (index.Length != _shape.Length)
        {
            throw new ArgumentException($"Shape {Describe(_shape)} needs {_shape.Length} indexes");
        }
        int position = 0;
        for (int d = 0; d < index.Length; d++)
        {
            if (index[d] < 0 || index[d] >= _shape[d])
            {
                throw new ArgumentOutOfRangeException(
                    nameof(index), $"{Describe(index)} is outside of shape {Describe(_shape)}");
            }
            position += index[d] * _steps[d];
        }
        return position;
    }

    /// <summary>One part of the first dimension, for example one row of a table.</summary>
    public Tensor Part(int index)
    {
        if (_shape.Length == 0 || index < 0 || index >= _shape[0])
        {
            throw new ArgumentOutOfRangeException(nameof(index));
        }
        return new Tensor(_shape[1..], _values.AsSpan(index * _steps[0], _steps[0]).ToArray());
    }

    /// <summary>The same numbers in the same order, in a box of another shape.</summary>
    public Tensor Reshape(params int[] shape) => new(shape, _values);

    /// <summary>Applies a function to every number.</summary>
    public Tensor Map(Func<double, double> function)
    {
        return new Tensor(_shape, _values.Select(function).ToArray());
    }

    public static Tensor operator +(Tensor a, double b) => a.Map(v => v + b);
    public static Tensor operator -(Tensor a, double b) => a.Map(v => v - b);
    public static Tensor operator *(Tensor a, double b) => a.Map(v => v * b);
    public static Tensor operator +(Tensor a, Tensor b) => Combine(a, b, (x, y) => x + y);
    public static Tensor operator -(Tensor a, Tensor b) => Combine(a, b, (x, y) => x - y);
    public static Tensor operator *(Tensor a, Tensor b) => Combine(a, b, (x, y) => x * y);

    /// <summary>
    /// Matrix multiplication. Combines every row of this table with every
    /// column of the other one: multiply the numbers in pairs and add them up.
    /// </summary>
    /// <remarks>
    /// [rows, n] times [n, columns] gives [rows, columns]. The rows here have
    /// to be as long as the columns there, or the pairs do not work out.
    /// </remarks>
    public Tensor MatMul(Tensor other)
    {
        if (_shape.Length != 2 || other._shape.Length != 2 || _shape[1] != other._shape[0])
        {
            throw new ArgumentException($"Cannot multiply {this} by {other}");
        }

        int rows = _shape[0], length = _shape[1], columns = other._shape[1];
        Tensor result = Zeros(rows, columns);
        for (int row = 0; row < rows; row++)
        {
            for (int column = 0; column < columns; column++)
            {
                // The same as adding up this[row, i] * other[i, column], but
                // directly in the long lists, which is much faster.
                double sum = 0;
                for (int i = 0; i < length; i++)
                {
                    sum += _values[row * length + i] * other._values[i * columns + column];
                }
                result._values[row * columns + column] = sum;
            }
        }
        return result;
    }

    /// <summary>Swaps the rows and columns of a table.</summary>
    public Tensor Transpose()
    {
        if (_shape.Length != 2)
        {
            throw new ArgumentException($"{this} is not a table");
        }
        Tensor result = Zeros(_shape[1], _shape[0]);
        for (int row = 0; row < _shape[0]; row++)
        {
            for (int column = 0; column < _shape[1]; column++)
            {
                result[column, row] = this[row, column];
            }
        }
        return result;
    }

    /// <summary>Where the largest number is, counted in reading order.</summary>
    public int PositionOfLargest() => Array.IndexOf(_values, _values.Max());

    /// <summary>The shape as text, for example "[2, 3]".</summary>
    public override string ToString() => Describe(_shape);

    // How many numbers a box of this shape holds: all sizes multiplied.
    private static int CountOf(int[] shape)
    {
        int count = 1;
        foreach (int size in shape)
        {
            if (size < 1)
            {
                throw new ArgumentException("Every dimension needs a size of at least 1", nameof(shape));
            }
            if (size > Array.MaxLength / count)
            {
                throw new ArgumentException($"Shape {Describe(shape)} is too large", nameof(shape));
            }
            count *= size;
        }
        return count;
    }

    // Pairs up the numbers that are in the same place.
    private static Tensor Combine(Tensor a, Tensor b, Func<double, double, double> function)
    {
        CheckSameShape(a, b);
        return new Tensor(a._shape, a._values.Zip(b._values, function).ToArray());
    }

    private static void CheckSameShape(Tensor a, Tensor b)
    {
        if (!a._shape.SequenceEqual(b._shape))
        {
            throw new ArgumentException($"Shapes {a} and {b} are different");
        }
    }

    private static string Describe(int[] numbers) => $"[{string.Join(", ", numbers)}]";
}
