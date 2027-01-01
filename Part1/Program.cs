// Part 1: what is a tensor? From a single number to a picture and a sentence.

using Part1;
using Tensors;

BoxesOfNumbers();
OneLongList();
APictureIsATensor();
ASentenceIsATensor();

static void BoxesOfNumbers()
{
    Title("1. Boxes of numbers");

    var now = new Tensor([], 21.5);
    var today = new Tensor([3], 14, 22, 17);
    var days = new Tensor([2, 3], 14, 22, 17,
                                  12, 19, 15);
    var cities = Tensor.Stack(days, days + 8);

    Console.WriteLine($"Temperature right now              shape {now}");
    Console.WriteLine($"Morning, noon and evening          shape {today}");
    Console.WriteLine($"The same for 2 days                shape {days}");
    Console.WriteLine($"The same for 2 days in 2 cities    shape {cities}");

    Console.WriteLine($"\nSecond city, first day, noon: cities[1, 0, 1] = {cities[1, 0, 1]}");
}

static void OneLongList()
{
    Title("2. Inside, it is one long list");

    var table = new Tensor([2, 3], 14, 22, 17, 12, 19, 15);
    Console.WriteLine($"The table {table} is stored as: {string.Join("  ", table.Values)}\n");
    for (int row = 0; row < 2; row++)
    {
        for (int column = 0; column < 3; column++)
        {
            Console.WriteLine($"  table[{row}, {column}] is at {row} * 3 + {column} = " +
                              $"{table.Position(row, column)}, which holds {table[row, column]}");
        }
    }
}

static void APictureIsATensor()
{
    Title("3. A picture is a tensor");

    Tensor ball = Pictures.Ball();
    Console.WriteLine($"This ball has the shape {ball}: rows and columns of brightness,");
    Console.WriteLine("from 0 for black to 1 for white. Changing it is only arithmetic.\n");
    Pictures.Show(("ball", ball), ("ball + 0.3", ball + 0.3), ("ball * -1 + 1", ball * -1 + 1));

    Tensor mirrored = Pictures.Mirror(ball);
    Console.WriteLine();
    Pictures.Show(("mirrored", mirrored), ("(ball + mirrored) * 0.5", (ball + mirrored) * 0.5));

    Tensor film = Tensor.Stack(ball, ball + 0.3, mirrored);
    Console.WriteLine($"\nThree pictures on top of each other are a short film: {film}");
}

static void ASentenceIsATensor()
{
    Title("4. A sentence is a tensor too");

    // Invented for this demo. A language model learns these numbers itself.
    string[] meanings = ["animal", "food", "action", "water"];
    var words = new Dictionary<string, Tensor>
    {
        ["cats"] = new([4], 0.9, 0.1, 0.0, 0.1),
        ["eat"] = new([4], 0.1, 0.6, 0.9, 0.0),
        ["fish"] = new([4], 0.8, 0.7, 0.1, 0.9),
    };

    string[] sentence = ["cats", "eat", "fish"];
    Tensor numbers = Tensor.Stack(sentence.Select(word => words[word]).ToArray());

    Console.WriteLine($"{"",-8}{string.Concat(meanings.Select(m => $"{m,8}"))}");
    for (int i = 0; i < sentence.Length; i++)
    {
        Console.WriteLine($"{sentence[i],-8}{string.Concat(numbers.Part(i).Values.Select(v => $"{v,8:0.0}"))}");
    }
    Console.WriteLine($"\nShape {numbers}: {numbers.Shape[0]} words with {numbers.Shape[1]} numbers each. ChatGPT and other large");
    Console.WriteLine("language models start in the same way, only with far more numbers per word.");
}

static void Title(string text)
{
    Console.WriteLine($"\n{text}\n{new string('-', text.Length)}");
}
