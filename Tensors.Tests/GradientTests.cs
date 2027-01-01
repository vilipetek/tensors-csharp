namespace Tensors.Tests;

/// <summary>
/// Makes every number a tiny bit larger and smaller, measures how the result
/// changes, and compares that with the gradient.
/// </summary>
public class GradientTests
{
    private readonly Random _random = new(1);
    private readonly Tracked _a, _b, _c, _list, _square, _other;

    public GradientTests()
    {
        _a = Numbers(3, 2);
        _b = Numbers(3, 2);
        _c = Numbers(2, 4);
        _list = Numbers(2);
        _square = Numbers(3, 3);
        _other = Numbers(3, 3);
    }

    [Fact]
    public void Plus() => Check(() => ((_a + _b) * _b).Mean(), _a, _b);

    [Fact]
    public void Minus() => Check(() => ((_a - _b) * _b).Mean(), _a, _b);

    [Fact]
    public void Times() => Check(() => (_a * _b).Mean(), _a, _b);

    [Fact]
    public void TimesANumber() => Check(() => (_a * 3).Mean(), _a);

    [Fact]
    public void TheSameNumberUsedThreeTimes() => Check(() => (_a * _a * _a).Mean(), _a);

    [Fact]
    public void MatrixMultiplication() => Check(() => _a.MatMul(_c).Sigmoid().Mean(), _a, _c);

    [Fact]
    public void Transpose() => Check(() => _a.Transpose().MatMul(_b).Sigmoid().Mean(), _a, _b);

    [Fact]
    public void AddingToRows() => Check(() => (_a.AddToRows(_list) * _b).Mean(), _a, _b, _list);

    [Fact]
    public void Sigmoid() => Check(() => _a.Sigmoid().Mean(), _a);

    [Fact]
    public void Relu() => Check(() => (_a.Relu() * _b).Mean(), _a, _b);

    [Fact]
    public void Log() => Check(() => _a.Sigmoid().Log().Mean(), _a);

    [Fact]
    public void Softmax() => Check(() => (_square.Softmax() * _other).Mean(), _square, _other);

    [Fact]
    public void SoftmaxOfEarlierNumbers()
    {
        Check(() => (_square.Softmax(onlyEarlier: true) * _other).Mean(), _square, _other);
    }

    [Fact]
    public void ACompleteNetwork()
    {
        Tracked weights = Numbers(4, 1), bias1 = Numbers(4), bias2 = Numbers(1), targets = Numbers(3, 1);

        Check(() =>
        {
            Tracked output = _a.MatMul(_c).AddToRows(bias1).Sigmoid().MatMul(weights).AddToRows(bias2).Sigmoid();
            Tracked difference = output - targets;
            return (difference * difference).Mean();
        }, _a, _c, bias1, weights, bias2);
    }

    // Random numbers between -1 and 1.
    private Tracked Numbers(params int[] shape)
    {
        return new Tracked(Tensor.Zeros(shape).Map(_ => _random.NextDouble() * 2 - 1));
    }

    private static void Check(Func<Tracked> calculate, params Tracked[] numbers)
    {
        const double Nudge = 1e-5;
        calculate().Backward();
        foreach (Tracked tracked in numbers)
        {
            Tensor values = tracked.Value;
            int columns = values.Shape[^1];
            for (int i = 0; i < values.Values.Count; i++)
            {
                int[] index = values.Shape.Count == 1 ? [i] : [i / columns, i % columns];
                double before = values[index];
                values[index] = before + Nudge;
                double higher = calculate().Value.Values[0];
                values[index] = before - Nudge;
                double lower = calculate().Value.Values[0];
                values[index] = before;

                Assert.Equal((higher - lower) / (2 * Nudge), tracked.Gradient[index], 1e-7);
            }
        }
    }
}
