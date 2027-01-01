using Part3;
using Part4;
using Part5;

namespace Tensors.Tests;

/// <summary>Tests the networks from parts 3, 4 and 5.</summary>
public class ModelTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void TheNetworkLearnsXor(int seed)
    {
        var inputs = new Tracked(new Tensor([4, 2], 0, 0,
                                                    0, 1,
                                                    1, 0,
                                                    1, 1));
        var targets = new Tracked(new Tensor([4, 1], 0, 1, 1, 0));
        var network = new Network(2, 4, 1, new Random(seed));

        for (int i = 0; i < 5000; i++)
        {
            network.Train(inputs, targets, 5);
        }

        TensorAssert.Equal([4, 1], [0, 1, 1, 0], network.Calculate(inputs).Value, 0.1);
    }

    [Fact]
    public void TheFinderLearnsToLookAtTheAnimal()
    {
        var random = new Random(2);
        (string Text, double Answer)[] all = Lessons.All();
        random.Shuffle(all);
        string[] words = all.SelectMany(lesson => lesson.Text.Split(' ')).Distinct().ToArray();
        var finder = new Finder(words, 2, random);

        for (int i = 0; i < 6000; i++)
        {
            var (text, answer) = all[random.Next(60)];
            finder.Train(text, answer, 0.2);
        }

        // The other sentences were not in the lessons.
        Assert.All(all[60..], lesson =>
        {
            Assert.Equal(lesson.Answer, finder.Answer(lesson.Text), 0.5);
            IReadOnlyList<double> shares = finder.Shares(lesson.Text);
            Assert.Equal(1, shares.Sum(), 1e-12);
            if (lesson.Answer != 0)
            {
                Assert.Equal(shares.Max(), shares[1]); // the animal is the second word
            }
        });
    }

    [Fact]
    public void TheLanguageModelWritesTheLongestSentenceToTheEnd()
    {
        var model = new LanguageModel(".ab", longest: 5, size: 8, layers: 1, new Random(1));

        for (int i = 0; i < 1000; i++)
        {
            model.Train("abba.", 0.1);
        }

        Assert.Equal("abba.", model.Write(new Random(1)));
    }

    [Fact]
    public void TheLanguageModelStopsAtTheLongestSentence()
    {
        // It has learned that there is always another letter.
        var model = new LanguageModel(".ab", longest: 5, size: 8, layers: 1, new Random(1));

        for (int i = 0; i < 1000; i++)
        {
            model.Train("aaaaa", 0.1);
        }

        Assert.Equal("aaaaa", model.Write(new Random(1)));
    }

    [Fact]
    public void TheLanguageModelCannotSeeLaterLetters()
    {
        var model = new LanguageModel(".ab", longest: 5, size: 8, layers: 2, new Random(1));

        Tensor first = model.Predict(".aa").Value;
        Tensor second = model.Predict(".ab").Value;

        Assert.Equal(first.Part(0).Values, second.Part(0).Values);
        Assert.Equal(first.Part(1).Values, second.Part(1).Values);
        Assert.NotEqual(first.Part(2).Values, second.Part(2).Values);
    }

    [Fact]
    public void TheLanguageModelKnowsThePlaceOfALetter()
    {
        var model = new LanguageModel(".ab", longest: 5, size: 8, layers: 1, new Random(1))
        {
            UseAttention = false,
        };

        // Three times the same letter, so only the place is different.
        Tensor guesses = model.Predict("aaa").Value;

        Assert.NotEqual(guesses.Part(0).Values, guesses.Part(1).Values);
        Assert.NotEqual(guesses.Part(1).Values, guesses.Part(2).Values);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void OnlyAttentionSeesEarlierLetters(bool useAttention)
    {
        var model = new LanguageModel(".ab", longest: 5, size: 8, layers: 1, new Random(1))
        {
            UseAttention = useAttention,
        };

        // The last letter is the same, but the one before it is not.
        IReadOnlyList<double> first = model.Predict(".ab").Value.Part(2).Values;
        IReadOnlyList<double> second = model.Predict(".bb").Value.Part(2).Values;

        Assert.Equal(useAttention, !first.SequenceEqual(second));
        Assert.Equal(useAttention ? 1 : 0, model.Attention.Count);
    }
}
