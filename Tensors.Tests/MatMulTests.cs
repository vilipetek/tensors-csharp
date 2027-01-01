namespace Tensors.Tests;

public class MatMulTests
{
    // Two baskets with bread, milk and apples, and their prices in two shops.
    private readonly Tensor _baskets = new([2, 3], 2, 1, 3,
                                                   1, 2, 0);
    private readonly Tensor _prices = new([3, 2], 3, 2,
                                                  1, 2,
                                                  1, 1);

    [Fact]
    public void BasketsTimesPricesGivesTheTotals()
    {
        // Worked by hand: 2 * 3 + 1 * 1 + 3 * 1 = 10, and so on.
        TensorAssert.Equal([2, 2], [10, 9, 5, 6], _baskets.MatMul(_prices));
    }

    [Fact]
    public void TheOtherWayRoundGivesSomethingElse()
    {
        TensorAssert.Equal([3, 3], [8, 7, 9, 4, 5, 3, 3, 3, 3], _prices.MatMul(_baskets));
    }

    [Fact]
    public void OnesOnTheDiagonalChangeNothing()
    {
        var one = new Tensor([3, 3], 1, 0, 0,
                                     0, 1, 0,
                                     0, 0, 1);

        TensorAssert.Equal([2, 3], [2, 1, 3, 1, 2, 0], _baskets.MatMul(one));
    }

    [Fact]
    public void RejectsTablesThatDoNotFit()
    {
        Assert.Throws<ArgumentException>(() => _baskets.MatMul(_baskets));
    }

    [Fact]
    public void RejectsMultiplyingByAList()
    {
        Assert.Throws<ArgumentException>(() => _baskets.MatMul(new Tensor([3], 1, 2, 3)));
    }

    [Fact]
    public void TransposingSwapsRowsAndColumns()
    {
        TensorAssert.Equal([3, 2], [2, 1, 1, 2, 3, 0], _baskets.Transpose());
    }

    [Fact]
    public void RejectsTransposingAList()
    {
        Assert.Throws<ArgumentException>(() => new Tensor([3], 1, 2, 3).Transpose());
    }
}
