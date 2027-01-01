namespace Tensors.Tests;

public class TrackedTests
{
    private readonly Tracked _price = new(new Tensor([], 1));

    // 2 breads cost $6. How far off is the price?
    private Tracked PriceError()
    {
        Tracked difference = new Tracked(new Tensor([], 2)) * _price - new Tracked(new Tensor([], 6));
        return difference * difference;
    }

    [Fact]
    public void FindsTheGradientOfTheBreadPrice()
    {
        // Worked by hand: (2 * 1 - 6)^2 = 16, and its slope is 2 * (2 * 1 - 6) * 2 = -16.
        Tracked error = PriceError();
        error.Backward();

        Assert.Equal(16, error.Value.Values[0]);
        Assert.Equal(-16, _price.Gradient.Values[0]);
    }

    [Fact]
    public void GoingBackTwiceDoesNotCountTwice()
    {
        Tracked error = PriceError();
        error.Backward();
        error.Backward();

        Assert.Equal(-16, _price.Gradient.Values[0]);
    }

    [Fact]
    public void OneStepMakesTheErrorSmaller()
    {
        PriceError().Backward();
        _price.Learn(0.1);

        Assert.Equal(2.6, _price.Value.Values[0], 1e-12);
        Assert.Equal(0.64, PriceError().Value.Values[0], 1e-12);
    }

    [Fact]
    public void RejectsGoingBackFromATable()
    {
        Assert.Throws<InvalidOperationException>(() => new Tracked(Tensor.Zeros(2, 2)).Backward());
    }

    [Fact]
    public void AddsTheListToEveryRow()
    {
        var table = new Tracked(new Tensor([2, 2], 1, 2, 3, 4));
        var list = new Tracked(new Tensor([2], 10, 20));

        TensorAssert.Equal([2, 2], [11, 22, 13, 24], table.AddToRows(list).Value);
    }

    [Fact]
    public void ReluReplacesNegativeNumbersWithZero()
    {
        TensorAssert.Equal([3], [0, 0, 2], new Tracked(new Tensor([3], -1, 0, 2)).Relu().Value);
    }

    [Fact]
    public void SoftmaxGivesSharesThatAddUpToOne()
    {
        // Worked by hand: scores 0, 3, 0 have the sizes 1, 20.09, 1, so the
        // middle one gets 20.09 / 22.09 = 0.909.
        var scores = new Tracked(new Tensor([1, 3], 0, 3, 0));

        TensorAssert.Equal([1, 3], [0.0453, 0.9094, 0.0453], scores.Softmax().Value, 0.0001);
    }

    [Fact]
    public void SoftmaxCopesWithLargeScores()
    {
        var scores = new Tracked(new Tensor([1, 2], 1000, 1000));

        TensorAssert.Equal([1, 2], [0.5, 0.5], scores.Softmax().Value);
    }

    [Fact]
    public void SoftmaxCanLeaveOutWhatComesLater()
    {
        var scores = new Tracked(new Tensor([2, 3], 1, 2, 3,
                                                    5, 5, 9));

        TensorAssert.Equal([2, 3], [1, 0, 0, 0.5, 0.5, 0], scores.Softmax(onlyEarlier: true).Value);
    }

    [Fact]
    public void RejectsAListWhereATableIsNeeded()
    {
        var list = new Tracked(new Tensor([3], 1, 2, 3));

        Assert.Throws<InvalidOperationException>(() => list.Softmax());
        Assert.Throws<InvalidOperationException>(() => list.AddToRows(list));
    }

    [Fact]
    public void LearnsPricesFromReceipts()
    {
        var baskets = new Tracked(new Tensor([4, 3], 2, 1, 3,
                                                     1, 2, 0,
                                                     0, 1, 2,
                                                     3, 0, 1));
        var known = new Tensor([3, 2], 3, 2,
                                       1, 2,
                                       1, 1);
        var totals = new Tracked(baskets.Value.MatMul(known));
        var prices = new Tracked(Tensor.Zeros(3, 2));

        for (int i = 0; i < 300; i++)
        {
            Tracked difference = baskets.MatMul(prices) - totals;
            (difference * difference).Mean().Backward();
            prices.Learn(0.1);
        }

        TensorAssert.Equal([3, 2], [3, 2, 1, 2, 1, 1], prices.Value, 1e-6);
    }
}
