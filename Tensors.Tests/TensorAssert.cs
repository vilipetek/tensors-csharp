namespace Tensors.Tests;

internal static class TensorAssert
{
    public static void Equal(int[] shape, double[] values, Tensor actual, double tolerance = 0)
    {
        Assert.Equal(shape, actual.Shape);
        Assert.Equal(values.Length, actual.Values.Count);
        for (int i = 0; i < values.Length; i++)
        {
            Assert.Equal(values[i], actual.Values[i], tolerance);
        }
    }
}
