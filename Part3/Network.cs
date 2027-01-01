using Tensors;

namespace Part3;

/// <summary>
/// A network with one hidden layer. It only describes the way forward. There
/// is no code for the corrections, because the tensors find them by themselves.
/// </summary>
internal sealed class Network
{
    private readonly Tracked _weights1, _bias1, _weights2, _bias2;

    public Network(int inputs, int hidden, int outputs, Random random)
    {
        _weights1 = Start(random, inputs, hidden);
        _bias1 = Start(random, hidden);
        _weights2 = Start(random, hidden, outputs);
        _bias2 = Start(random, outputs);
    }

    /// <summary>Calculates the outputs for all examples at once, one per row.</summary>
    public Tracked Calculate(Tracked inputs)
    {
        Tracked hidden = inputs.MatMul(_weights1).AddToRows(_bias1).Sigmoid();
        return hidden.MatMul(_weights2).AddToRows(_bias2).Sigmoid();
    }

    /// <summary>One round of learning. Returns the error before it.</summary>
    public double Train(Tracked inputs, Tracked targets, double rate)
    {
        Tracked difference = Calculate(inputs) - targets;
        Tracked error = (difference * difference).Mean();

        error.Backward();
        foreach (Tracked numbers in new[] { _weights1, _bias1, _weights2, _bias2 })
        {
            numbers.Learn(rate);
        }
        return error.Value.Values[0];
    }

    // Random numbers between -1 and 1.
    private static Tracked Start(Random random, params int[] shape)
    {
        return new Tracked(Tensor.Zeros(shape).Map(_ => random.NextDouble() * 2 - 1));
    }
}
