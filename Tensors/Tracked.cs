namespace Tensors;

/// <summary>
/// A tensor that remembers how it was calculated. That way it can find out how
/// every number that went into a result should change to make the result smaller.
/// </summary>
public sealed class Tracked
{
    private readonly Tracked[] _sources;
    private readonly Action<Tensor> _passBack;

    /// <summary>A starting point, for example the inputs or the weights.</summary>
    public Tracked(Tensor value) : this(value, [], _ => { })
    {
    }

    // The result of a calculation. passBack gets the gradient of the result and
    // hands each source its share.
    private Tracked(Tensor value, Tracked[] sources, Action<Tensor> passBack)
    {
        Value = value;
        Gradient = value.Map(_ => 0);
        _sources = sources;
        _passBack = passBack;
    }

    public Tensor Value { get; private set; }

    /// <summary>
    /// How much the result changes when a number in Value grows a little, per
    /// unit. Filled in by <see cref="Backward"/>.
    /// </summary>
    public Tensor Gradient { get; private set; }

    // Every operation below knows only two things: how to calculate its result,
    // and how to pass a gradient back to the numbers it used.

    public static Tracked operator +(Tracked a, Tracked b)
    {
        return new Tracked(a.Value + b.Value, [a, b], gradient =>
        {
            a.Gradient += gradient;
            b.Gradient += gradient;
        });
    }

    public static Tracked operator -(Tracked a, Tracked b)
    {
        return new Tracked(a.Value - b.Value, [a, b], gradient =>
        {
            a.Gradient += gradient;
            b.Gradient -= gradient;
        });
    }

    /// <summary>Multiplies place by place.</summary>
    public static Tracked operator *(Tracked a, Tracked b)
    {
        Tensor x = a.Value, y = b.Value;
        return new Tracked(x * y, [a, b], gradient =>
        {
            a.Gradient += gradient * y;
            b.Gradient += gradient * x;
        });
    }

    public static Tracked operator *(Tracked a, double factor)
    {
        return new Tracked(a.Value * factor, [a], gradient => a.Gradient += gradient * factor);
    }

    public Tracked MatMul(Tracked other)
    {
        Tensor x = Value, y = other.Value;
        return new Tracked(x.MatMul(y), [this, other], gradient =>
        {
            Gradient += gradient.MatMul(y.Transpose());
            other.Gradient += x.Transpose().MatMul(gradient);
        });
    }

    /// <summary>Swaps the rows and columns of a table.</summary>
    public Tracked Transpose()
    {
        return new Tracked(Value.Transpose(), [this], gradient => Gradient += gradient.Transpose());
    }

    /// <summary>Adds the same list of numbers to every row of a table.</summary>
    public Tracked AddToRows(Tracked list)
    {
        CheckIsTable();
        int rows = Value.Shape[0];
        Tensor result = Tensor.Stack(Enumerable.Range(0, rows)
            .Select(row => Value.Part(row) + list.Value).ToArray());
        return new Tracked(result, [this, list], gradient =>
        {
            Gradient += gradient;
            for (int row = 0; row < rows; row++)
            {
                list.Gradient += gradient.Part(row);
            }
        });
    }

    /// <summary>Squeezes every number between 0 and 1.</summary>
    public Tracked Sigmoid()
    {
        Tensor y = Value.Map(x => 1 / (1 + Math.Exp(-x)));
        return new Tracked(y, [this], gradient => Gradient += gradient * y * (y * -1 + 1));
    }

    /// <summary>Replaces every negative number with 0.</summary>
    public Tracked Relu()
    {
        Tensor isPositive = Value.Map(x => x > 0 ? 1 : 0);
        return new Tracked(Value * isPositive, [this], gradient => Gradient += gradient * isPositive);
    }

    /// <summary>Takes the natural logarithm of every number.</summary>
    public Tracked Log()
    {
        Tensor x = Value;
        return new Tracked(x.Map(Math.Log), [this], gradient => Gradient += gradient * x.Map(v => 1 / v));
    }

    /// <summary>
    /// Turns the scores in every row into shares: all positive, adding up to 1,
    /// and the higher the score, the larger the share.
    /// </summary>
    /// <param name="onlyEarlier">Row 0 may only use column 0, row 1 only
    /// columns 0 and 1, and so on. The others get a share of 0.</param>
    public Tracked Softmax(bool onlyEarlier = false)
    {
        CheckIsTable();
        Tensor scores = Value;
        int rows = scores.Shape[0], columns = scores.Shape[1];
        Tensor shares = Tensor.Stack(Enumerable.Range(0, rows)
            .Select(row => Shares(scores.Part(row), onlyEarlier ? row + 1 : columns)).ToArray());

        return new Tracked(shares, [this], gradient =>
        {
            // More for one means less for the others, so what counts is how
            // much better a number is than the average of its row.
            Gradient += Tensor.Stack(Enumerable.Range(0, rows).Select(row =>
            {
                Tensor share = shares.Part(row);
                Tensor wanted = gradient.Part(row);
                double average = (share * wanted).Values.Sum();
                return share * (wanted - average);
            }).ToArray());
        });
    }

    private static Tensor Shares(Tensor scores, int count)
    {
        // Taking away the largest score first changes nothing in the result
        // but keeps the numbers from getting too large.
        double largest = scores.Values.Take(count).Max();
        double[] sizes = scores.Values.Select((v, i) => i < count ? Math.Exp(v - largest) : 0).ToArray();
        return new Tensor([sizes.Length], sizes) * (1 / sizes.Sum());
    }

    /// <summary>The average of all numbers, as a single number.</summary>
    public Tracked Mean()
    {
        int count = Value.Values.Count;
        return new Tracked(new Tensor([], Value.Values.Average()), [this],
            gradient => Gradient += Value.Map(_ => gradient.Values[0] / count));
    }

    /// <summary>
    /// Works out the gradient of every number that was used for this result,
    /// by going through the calculation from the end to the beginning.
    /// </summary>
    public void Backward()
    {
        if (Value.Shape.Count != 0)
        {
            throw new InvalidOperationException($"Needs a single number but this has the shape {Value}");
        }

        var steps = new List<Tracked>();
        CollectSteps(this, steps, []);
        foreach (Tracked step in steps)
        {
            step.Gradient = step.Value.Map(_ => 0);
        }

        Gradient = new Tensor([], 1);
        for (int i = steps.Count - 1; i >= 0; i--)
        {
            steps[i]._passBack(steps[i].Gradient);
        }
    }

    /// <summary>Takes a small step in the direction that makes the result smaller.</summary>
    public void Learn(double rate) => Value -= Gradient * rate;

    private void CheckIsTable()
    {
        if (Value.Shape.Count != 2)
        {
            throw new InvalidOperationException($"Needs a table but this has the shape {Value}");
        }
    }

    // Lists every step after the ones it depends on.
    private static void CollectSteps(Tracked step, List<Tracked> steps, HashSet<Tracked> seen)
    {
        if (seen.Add(step))
        {
            foreach (Tracked source in step._sources)
            {
                CollectSteps(source, steps, seen);
            }
            steps.Add(step);
        }
    }
}
