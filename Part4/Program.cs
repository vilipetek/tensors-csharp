// Part 4: attention. How a word finds out what the other words know.

using Part4;
using Tensors;

ByHand();
ATrap();
LearnIt();

// Who is eating? The word "eat" asks, and the other words answer.
static void ByHand()
{
    Title("1. One question, three words");

    string[] words = ["the", "cats", "eat"];
    // What each word has to offer. Columns: animal, action.
    var keys = new Tensor([3, 2], 0, 0,
                                  1, 0,
                                  0, 1);
    // What it passes on: -1 for one, 1 for many, 0 if it does not know.
    var values = new Tensor([3, 1], 0, 1, 0);
    // What "eat" is looking for: an animal. The 3 says how important that is.
    var query = new Tensor([1, 2], 3, 0);

    Tensor scores = query.MatMul(keys.Transpose());
    Tensor shares = new Tracked(scores).Softmax().Value;
    Tensor answer = shares.MatMul(values);

    Console.WriteLine("word     score    size   share   value");
    double total = scores.Values.Sum(Math.Exp);
    for (int i = 0; i < words.Length; i++)
    {
        Console.WriteLine($"{words[i],-6}{scores[0, i],8:0}{Math.Exp(scores[0, i]),8:0.0}" +
                          $"{shares[0, i],8:0%}{values[i, 0],8:0}");
    }
    Console.WriteLine($"total         {total,8:0.0}{1,8:0%}");
    Console.WriteLine($"\n\"eat\" collects {answer[0, 0]:0.00}, where 1 means many and -1 means one.");
}

// More words, and one of them is a trap.
static void ATrap()
{
    Title("2. A trap");

    string[] words = ["the", "cat", "near", "the", "trees", "eat"];
    // Columns: animal, action. "trees" are many too, but they do not eat.
    var keys = new Tensor([6, 2], 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1);
    var values = new Tensor([6, 1], 0, -1, 0, 0, 1, 0);

    foreach (double importance in new[] { 3.0, 6.0 })
    {
        var query = new Tensor([1, 2], importance, 0);
        Tensor shares = new Tracked(query.MatMul(keys.Transpose())).Softmax().Value;
        Console.WriteLine($"Looking for an animal with importance {importance}:");
        Console.WriteLine("  " + string.Join("   ", words.Select((word, i) => $"{word} {shares[0, i]:0%}")));
        Console.WriteLine($"  collected: {shares.MatMul(values)[0, 0]:0.00}\n");
    }
}

// Now the numbers in the tables start at random and have to be learned.
static void LearnIt()
{
    Title("3. Learning where to look");

    var (finder, lessons, tests) = Prepare(seed: 2);
    Console.WriteLine("Who could eat: one animal (-1), many (1), or nobody (0)?");
    Console.WriteLine($"{lessons.Length} sentences to learn from, {tests.Length} others to test.\n");

    string[] examples = ["the cat near the trees", "the dogs near the house", "the trees near the lake"];
    Console.WriteLine("Before learning, \"eat\" looks everywhere:\n");
    ShowShares(finder, examples);
    Practise(finder, lessons, new Random(2));
    Console.WriteLine("\nAfter learning:\n");
    ShowShares(finder, examples);

    Console.WriteLine("\nSome of the numbers it found:\n");
    Console.WriteLine("word      score   value");
    foreach (string word in new[] { "cat", "cats", "dog", "dogs", "tree", "trees", "near", "the" })
    {
        Console.WriteLine($"{word,-7}{finder.Score(word),8:0.0}{finder.ValueOf(word),8:0.0;-0.0;0.0}");
    }

    // One success could be luck.
    int perfect = 0, onAnimal = 0, withAnimal = 0;
    for (int seed = 1; seed <= 20; seed++)
    {
        (finder, lessons, tests) = Prepare(seed);
        Practise(finder, lessons, new Random(seed));
        perfect += tests.All(t => Math.Round(finder.Answer(t.Text)) == t.Answer) ? 1 : 0;
        foreach (var (text, _) in tests.Where(t => t.Answer != 0))
        {
            // The animal is always the second word.
            IReadOnlyList<double> shares = finder.Shares(text);
            onAnimal += shares[1] == shares.Max() ? 1 : 0;
            withAnimal++;
        }
    }
    Console.WriteLine($"\nFrom 20 random starts, {perfect} answered every new sentence correctly.");
    Console.WriteLine($"In {(double)onAnimal / withAnimal:0%} of the new sentences with an animal, it got the largest share.");
}

static (Finder, (string Text, double Answer)[] Lessons, (string Text, double Answer)[] Tests) Prepare(int seed)
{
    var random = new Random(seed);
    (string Text, double Answer)[] all = Lessons.All();
    random.Shuffle(all);
    string[] words = all.SelectMany(lesson => lesson.Text.Split(' ')).Distinct().Order().ToArray();
    return (new Finder(words, 2, random), all[..60], all[60..]);
}

static void Practise(Finder finder, (string Text, double Answer)[] lessons, Random random)
{
    for (int i = 0; i < 6000; i++)
    {
        var (text, answer) = lessons[random.Next(lessons.Length)];
        finder.Train(text, answer, 0.2);
    }
}

static void ShowShares(Finder finder, string[] texts)
{
    foreach (string text in texts)
    {
        IReadOnlyList<double> shares = finder.Shares(text);
        Console.WriteLine("  " + string.Concat(text.Split(' ').Select((word, i) => $"{word} {shares[i]:0%}".PadRight(12))) +
                          $"answer {finder.Answer(text),4:0.0;-0.0;0.0}");
    }
}

static void Title(string text)
{
    Console.WriteLine($"\n{text}\n{new string('-', text.Length)}");
}
