namespace Tensors.Tests;

public class TensorTests
{
    private readonly Tensor _table = new([2, 3], 1, 2, 3, 4, 5, 6);

    [Fact]
    public void ASingleNumberHasNoDimensions()
    {
        TensorAssert.Equal([], [21.5], new Tensor([], 21.5));
    }

    [Fact]
    public void ATableIsFilledRowByRow()
    {
        Assert.Equal(1, _table[0, 0]);
        Assert.Equal(3, _table[0, 2]);
        Assert.Equal(4, _table[1, 0]);
        Assert.Equal(6, _table[1, 2]);
    }

    [Fact]
    public void ShowsTheShapeAsText()
    {
        Assert.Equal("[2, 3]", _table.ToString());
    }

    [Fact]
    public void StoresFourDimensionsInReadingOrder()
    {
        // Counting through all indexes must give the positions 0, 1, 2, ...
        var box = Tensor.Zeros(2, 3, 4, 5);
        var positions = from a in Enumerable.Range(0, 2)
                        from b in Enumerable.Range(0, 3)
                        from c in Enumerable.Range(0, 4)
                        from d in Enumerable.Range(0, 5)
                        select box.Position(a, b, c, d);

        Assert.Equal(Enumerable.Range(0, 120), positions);
    }

    [Fact]
    public void SettingANumberChangesOnlyThatNumber()
    {
        _table[1, 1] = 50;

        TensorAssert.Equal([2, 3], [1, 2, 3, 4, 50, 6], _table);
    }

    [Fact]
    public void KeepsItsOwnCopyOfTheNumbers()
    {
        double[] numbers = [1, 2];
        var list = new Tensor([2], numbers);

        numbers[0] = 99;

        TensorAssert.Equal([2], [1, 2], list);
    }

    [Fact]
    public void RejectsAWrongAmountOfNumbers()
    {
        Assert.Throws<ArgumentException>(() => new Tensor([2, 3], 1, 2));
    }

    [Theory]
    [InlineData(2, 0)]
    [InlineData(-1, -1)]
    [InlineData(65536, 65536)] // more numbers than an int can count
    public void RejectsAnImpossibleShape(int rows, int columns)
    {
        Assert.Throws<ArgumentException>(() => Tensor.Zeros(rows, columns));
    }

    [Fact]
    public void RejectsAWrongNumberOfIndexes()
    {
        Assert.Throws<ArgumentException>(() => _table[0]);
    }

    [Theory]
    [InlineData(0, 3)]
    [InlineData(2, 0)]
    [InlineData(-1, 0)]
    public void RejectsAnIndexOutsideOfTheShape(int row, int column)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => _table[row, column]);
    }

    [Fact]
    public void APartOfATableIsARow()
    {
        TensorAssert.Equal([3], [4, 5, 6], _table.Part(1));
    }

    [Fact]
    public void APartOfARowIsANumber()
    {
        TensorAssert.Equal([], [6], _table.Part(1).Part(2));
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(2)]
    public void RejectsAPartThatDoesNotExist(int index)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => _table.Part(index));
    }

    [Fact]
    public void ChangingAPartLeavesTheOriginalAlone()
    {
        Tensor row = _table.Part(0);

        row[0] = 99;

        Assert.Equal(1, _table[0, 0]);
    }

    [Fact]
    public void StackedTensorsCanBeTakenOutAgain()
    {
        Tensor stack = Tensor.Stack(_table, _table + 10);

        Assert.Equal([2, 2, 3], stack.Shape);
        TensorAssert.Equal([2, 3], [11, 12, 13, 14, 15, 16], stack.Part(1));
    }

    [Fact]
    public void RejectsStackingDifferentShapes()
    {
        Assert.Throws<ArgumentException>(() => Tensor.Stack(_table, Tensor.Zeros(3, 2)));
    }

    [Fact]
    public void RejectsStackingNothing()
    {
        Assert.Throws<ArgumentException>(() => Tensor.Stack());
    }

    [Fact]
    public void ReshapingKeepsTheOrder()
    {
        TensorAssert.Equal([3, 2], [1, 2, 3, 4, 5, 6], _table.Reshape(3, 2));
    }

    [Fact]
    public void RejectsReshapingToAnotherSize()
    {
        Assert.Throws<ArgumentException>(() => _table.Reshape(4, 2));
    }

    [Fact]
    public void AppliesANumberToEveryElement()
    {
        TensorAssert.Equal([2, 3], [2, 3, 4, 5, 6, 7], _table + 1);
        TensorAssert.Equal([2, 3], [0, 1, 2, 3, 4, 5], _table - 1);
        TensorAssert.Equal([2, 3], [2, 4, 6, 8, 10, 12], _table * 2);
        TensorAssert.Equal([2, 3], [1, 2, 3, 4, 5, 6], _table);
    }

    [Fact]
    public void CombinesTwoTensorsPlaceByPlace()
    {
        var a = new Tensor([2, 2], 1, 2, 3, 4);
        var b = new Tensor([2, 2], 10, 20, 30, 40);

        TensorAssert.Equal([2, 2], [11, 22, 33, 44], a + b);
        TensorAssert.Equal([2, 2], [9, 18, 27, 36], b - a);
        TensorAssert.Equal([2, 2], [10, 40, 90, 160], a * b);
    }

    [Fact]
    public void RejectsCombiningDifferentShapes()
    {
        Assert.Throws<ArgumentException>(() => _table + new Tensor([6], 1, 2, 3, 4, 5, 6));
    }

    [Fact]
    public void FindsTheLargestNumber()
    {
        Assert.Equal(2, new Tensor([4], -3, 1, 7, 2).PositionOfLargest());
    }
}
