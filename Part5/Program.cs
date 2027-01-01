// Part 5: a tiny language model that learns to write, one letter at a time.
//
// Learning takes about a minute. To see what happens when the model cannot
// look back at earlier letters:
//
//     dotnet run --project Part5 -- no-attention

using Part5;

const int Steps = 8000;

bool useAttention = !args.Contains("no-attention");
var random = new Random(11);

string[] all = Sentences.All();
random.Shuffle(all);
string[] lessons = all[..500];
string letters = string.Concat(all.SelectMany(sentence => sentence).Distinct().Order());
var model = new LanguageModel(letters, all.Max(sentence => sentence.Length), size: 24, layers: 2, random)
{
    UseAttention = useAttention,
};

ShowLessons();
Learn();
CheckSentences();
OneCatOrTwo();

void ShowLessons()
{
    Title("1. The lessons");
    Console.WriteLine($"{lessons.Length} of {all.Length} possible sentences, for example:\n");
    foreach (string sentence in lessons[..4])
    {
        Console.WriteLine($"  {sentence}");
    }
    Console.WriteLine($"\nThe model has {model.Count} numbers to learn, and knows {letters.Length} characters.");
    if (!useAttention)
    {
        Console.WriteLine("It cannot look back at earlier letters.");
    }
}

void Learn()
{
    Title("2. Learning to write");
    Console.WriteLine("This takes about a minute.\n");
    Console.WriteLine(" step   what it writes");

    var writing = new Random(1);
    for (int step = 0; step <= Steps; step++)
    {
        if (step is 0 or 100 or 300 or 1000 or 3000 or Steps)
        {
            Console.WriteLine($"{step,5}   {model.Write(writing)}");
        }
        // Smaller steps at the end, to settle down.
        double rate = step < Steps * 3 / 4 ? 0.1 : 0.02;
        model.Train(lessons[random.Next(lessons.Length)], rate);
    }
}

void CheckSentences()
{
    Title("3. Are the sentences correct?");

    var correct = all.ToHashSet();
    var known = lessons.ToHashSet();
    var writing = new Random(2);
    string[] written = Enumerable.Range(0, 200).Select(_ => model.Write(writing)).ToArray();

    string Judge(string sentence) =>
        known.Contains(sentence) ? "correct, from the lessons" : correct.Contains(sentence) ? "correct and new" : "wrong";

    foreach (string sentence in written[..10])
    {
        Console.WriteLine($"  {sentence,-34}{Judge(sentence)}");
    }
    Console.WriteLine("\nOf 200 sentences:");
    foreach (string verdict in new[] { "correct and new", "correct, from the lessons", "wrong" })
    {
        Console.WriteLine($"{written.Count(sentence => Judge(sentence) == verdict),5} {verdict}");
    }
}

void OneCatOrTwo()
{
    Title("4. One cat or two?");
    Console.WriteLine("One cat eats, but two cats eat. What comes after \"eat\"?\n");

    foreach (string text in new[] { "the old cat eat", "the old cats eat" })
    {
        Console.WriteLine($"  {text,-18}  \"s\" {NextIs('s', text),4:0%}   space {NextIs(' ', text),4:0%}");
    }

    // The same question for every animal and every verb.
    int right = 0, questions = 0;
    foreach (string animal in Sentences.Animals)
    {
        foreach (string verb in Sentences.Verbs)
        {
            right += NextIs('s', $"the old {animal} {verb}") > 0.5 ? 1 : 0;
            right += NextIs(' ', $"the old {animal}s {verb}") > 0.5 ? 1 : 0;
            questions += 2;
        }
    }
    Console.WriteLine($"\nRight for {right} of {questions} combinations of animal and verb.");

    if (useAttention)
    {
        const string Text = "the old cats eat";
        NextIs('s', Text);
        Console.WriteLine($"\nWhere the last letter of \"{Text}\" looks, in percent:\n");
        Console.WriteLine("        " + string.Concat(Text.Select(letter => $"{letter,4}")));
        for (int layer = 0; layer < model.Attention.Count; layer++)
        {
            // Column 0 is the full stop before the sentence.
            var looks = model.Attention[layer].Part(Text.Length).Values.Skip(1);
            Console.WriteLine($"layer {layer + 1} " + string.Concat(looks.Select(share => $"{share * 100,4:0}")));
        }
    }
}

double NextIs(char letter, string text)
{
    return model.Predict("." + text).Value[text.Length, letters.IndexOf(letter)];
}

static void Title(string text)
{
    Console.WriteLine($"\n{text}\n{new string('-', text.Length)}");
}
