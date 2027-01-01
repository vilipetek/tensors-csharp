using Tensors;

namespace Part4;

/// <summary>
/// Finds the animal in a sentence with nothing but attention. It has a key and
/// a value for every word, and one query for the word "eat", which asks.
/// </summary>
internal sealed class Finder
{
    private readonly Tracked _keys;
    private readonly Tracked _values;
    private readonly Tracked _query;

    public Finder(string[] words, int size, Random random)
    {
        Words = words;
        Tracked Start(int rows, int columns) =>
            new(Tensor.Zeros(rows, columns).Map(_ => random.NextDouble() * 2 - 1));
        _keys = Start(words.Length, size);
        _values = Start(words.Length, 1);
        _query = Start(1, size);
    }

    public string[] Words { get; }

    /// <summary>Close to -1 for one animal, 1 for many and 0 for none.</summary>
    public double Answer(string text) => Look(text).Answer.Value[0, 0];

    /// <summary>How much "eat" looks at each word.</summary>
    public IReadOnlyList<double> Shares(string text) => Look(text).Shares.Value.Values;

    public void Train(string text, double answer, double rate)
    {
        Tracked difference = Look(text).Answer - new Tracked(new Tensor([1, 1], answer));
        (difference * difference).Mean().Backward();
        _keys.Learn(rate);
        _values.Learn(rate);
        _query.Learn(rate);
    }

    /// <summary>How well the key of a word matches the query.</summary>
    public double Score(string word)
    {
        return _query.Value.MatMul(_keys.Value.Transpose())[0, Array.IndexOf(Words, word)];
    }

    public double ValueOf(string word) => _values.Value[Array.IndexOf(Words, word), 0];

    private (Tracked Shares, Tracked Answer) Look(string text)
    {
        // One row per word, with a 1 in its place: this picks the rows of the
        // words in this sentence out of the tables.
        string[] words = text.Split(' ');
        Tensor rows = Tensor.Zeros(words.Length, Words.Length);
        for (int i = 0; i < words.Length; i++)
        {
            rows[i, Array.IndexOf(Words, words[i])] = 1;
        }
        var pick = new Tracked(rows);

        Tracked shares = _query.MatMul(pick.MatMul(_keys).Transpose()).Softmax();
        return (shares, shares.MatMul(pick.MatMul(_values)));
    }
}
