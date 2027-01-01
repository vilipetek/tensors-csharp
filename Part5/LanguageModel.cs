using Tensors;

namespace Part5;

/// <summary>
/// A tiny language model. It reads a text and guesses the next letter.
/// </summary>
internal sealed class LanguageModel
{
    // A full stop ends a sentence, so it also stands before the first letter.
    private const char Stop = '.';

    private readonly string _letters;
    private readonly int _longest;
    private readonly int _size;

    private readonly Tracked _letterNumbers;
    private readonly Tracked _placeNumbers;
    private readonly Layer[] _layers;
    private readonly Tracked _output;
    private readonly List<Tensor> _attention = [];

    private sealed record Layer(
        Tracked Query, Tracked Key, Tracked Value, Tracked Think1, Tracked Bias, Tracked Think2);

    /// <param name="letters">Every letter that the model knows.</param>
    /// <param name="longest">The length of the longest text.</param>
    /// <param name="size">How many numbers describe each letter.</param>
    public LanguageModel(string letters, int longest, int size, int layers, Random random)
    {
        _letters = letters;
        _longest = longest;
        _size = size;

        Tracked Start(int rows, int columns) =>
            new(Tensor.Zeros(rows, columns).Map(_ => (random.NextDouble() * 2 - 1) * 0.3));

        _letterNumbers = Start(letters.Length, size);
        _placeNumbers = Start(longest, size);
        _layers = Enumerable.Range(0, layers).Select(_ => new Layer(
            Start(size, size), Start(size, size), Start(size, size),
            Start(size, 2 * size), new Tracked(Tensor.Zeros(2 * size)), Start(2 * size, size))).ToArray();
        _output = Start(size, letters.Length);
    }

    /// <summary>False switches the looking back off, to see what it is good for.</summary>
    public bool UseAttention { get; init; } = true;

    /// <summary>
    /// For every layer of the latest <see cref="Predict"/>: how much each
    /// letter (row) looked at each earlier letter (column).
    /// </summary>
    public IReadOnlyList<Tensor> Attention => _attention;

    /// <summary>How many numbers the model has to learn.</summary>
    public int Count => Learnable().Sum(numbers => numbers.Value.Values.Count);

    /// <summary>
    /// Gives one row for every letter of the text, with a share for every
    /// letter that could come next.
    /// </summary>
    public Tracked Predict(string text)
    {
        // Every letter becomes a list of numbers: what it is, plus where it is.
        Tracked x = Rows(text.Select(letter => _letters.IndexOf(letter)), _letters.Length).MatMul(_letterNumbers)
                  + Rows(Enumerable.Range(0, text.Length), _longest).MatMul(_placeNumbers);

        _attention.Clear();
        foreach (Layer layer in _layers)
        {
            if (UseAttention)
            {
                x += LookBack(x, layer);
            }
            // Think: a small network, the same for every letter.
            x += x.MatMul(layer.Think1).AddToRows(layer.Bias).Relu().MatMul(layer.Think2);
        }
        return x.MatMul(_output).Softmax();
    }

    /// <summary>Learns from one sentence. Returns the error before it.</summary>
    public double Train(string sentence, double rate)
    {
        // The right answer for every letter is simply the letter after it.
        Tracked guesses = Predict(Stop + sentence[..^1]);
        Tracked answers = Rows(sentence.Select(letter => _letters.IndexOf(letter)), _letters.Length);

        // The error is large if the right letter got only a small share.
        Tracked error = (guesses.Log() * answers).Mean() * -_letters.Length;

        error.Backward();
        foreach (Tracked numbers in Learnable())
        {
            numbers.Learn(rate);
        }
        return error.Value.Values[0];
    }

    /// <summary>Writes a sentence, one letter at a time.</summary>
    public string Write(Random random)
    {
        string text = $"{Stop}";
        do
        {
            text += Pick(Predict(text).Value.Part(text.Length - 1), random);
        }
        while (text[^1] != Stop && text.Length <= _longest); // the first stop does not count
        return text[1..];
    }

    // Attention: every letter collects information from the letters before it.
    private Tracked LookBack(Tracked x, Layer layer)
    {
        Tracked queries = x.MatMul(layer.Query); // what is this letter looking for?
        Tracked keys = x.MatMul(layer.Key);      // what does this letter offer?
        Tracked values = x.MatMul(layer.Value);  // what does it pass on?

        Tracked scores = queries.MatMul(keys.Transpose()) * (1 / Math.Sqrt(_size));
        Tracked shares = scores.Softmax(onlyEarlier: true);
        _attention.Add(shares.Value);
        return shares.MatMul(values);
    }

    // Picks a letter by chance. A share of 0.7 wins 7 times out of 10.
    private char Pick(Tensor shares, Random random)
    {
        double rest = random.NextDouble();
        for (int i = 0; i < _letters.Length; i++)
        {
            rest -= shares[i];
            if (rest < 0)
            {
                return _letters[i];
            }
        }
        return _letters[^1];
    }

    // One row per index, with a single 1 in that place. Multiplied by a table,
    // it picks out the rows with these indexes.
    private static Tracked Rows(IEnumerable<int> indexes, int size)
    {
        return new Tracked(Tensor.Stack(indexes.Select(index =>
        {
            Tensor row = Tensor.Zeros(size);
            row[index] = 1;
            return row;
        }).ToArray()));
    }

    private IEnumerable<Tracked> Learnable()
    {
        return [_letterNumbers, _placeNumbers, _output, .. _layers.SelectMany(layer => UseAttention
            ? new[] { layer.Query, layer.Key, layer.Value, layer.Think1, layer.Bias, layer.Think2 }
            : [layer.Think1, layer.Bias, layer.Think2])];
    }
}
