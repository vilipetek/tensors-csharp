// Part 3: how do tensors learn? From one number to a network.

using Part3;
using Tensors;

OnePrice();
AllPrices();
Xor();

static void OnePrice()
{
    Title("1. One number that learns");
    Console.WriteLine("2 breads cost $6. What does one bread cost? The first guess is $1.\n");

    var breads = new Tracked(new Tensor([], 2));
    var paid = new Tracked(new Tensor([], 6));
    var price = new Tracked(new Tensor([], 1));

    Console.WriteLine("round    price     error   gradient");
    for (int round = 0; round <= 5; round++)
    {
        Tracked difference = breads * price - paid;
        Tracked error = difference * difference;
        error.Backward();
        Console.WriteLine($"{round,5}{price.Value.Values[0],9:0.0000}{error.Value.Values[0],10:0.0000}" +
                          $"{price.Gradient.Values[0],11:0.0000}");
        price.Learn(0.1);
    }
}

static void AllPrices()
{
    Title("2. A price list from four receipts");

    // Columns: bread, milk, apples. Nobody tells the program the prices.
    var baskets = new Tracked(new Tensor([4, 3], 2, 1, 3,    // Anna
                                                 1, 2, 0,    // Ben
                                                 0, 1, 2,    // Carla
                                                 3, 0, 1));  // David
    // What they would pay in the North and the South shop.
    var totals = new Tracked(new Tensor([4, 2], 10, 9,
                                                5, 6,
                                                3, 4,
                                                10, 7));

    var prices = new Tracked(Tensor.Zeros(3, 2));

    Console.WriteLine("            bread          milk         apples");
    Console.WriteLine("round   North  South   North  South   North  South      error");
    for (int round = 0; round <= 100; round++)
    {
        Tracked difference = baskets.MatMul(prices) - totals;
        Tracked error = (difference * difference).Mean();
        error.Backward();
        if (round is 0 or 1 or 10 or 100)
        {
            IReadOnlyList<double> p = prices.Value.Values;
            Console.WriteLine($"{round,5}{p[0],8:0.00}{p[1],7:0.00}{p[2],8:0.00}{p[3],7:0.00}" +
                              $"{p[4],8:0.00}{p[5],7:0.00}{error.Value.Values[0],11:0.0000}");
        }
        prices.Learn(0.1);
    }
}

static void Xor()
{
    Title("3. A network that learns XOR");

    const int HiddenNeurons = 4;
    const int MaxRounds = 5000;

    // All four examples at once: one per row.
    var inputs = new Tracked(new Tensor([4, 2], 0, 0,
                                                0, 1,
                                                1, 0,
                                                1, 1));
    var targets = new Tracked(new Tensor([4, 1], 0, 1, 1, 0));

    Console.WriteLine("The answer should be 1 if exactly one of the two inputs is 1.\n");
    Console.WriteLine("round    0,0    0,1    1,0    1,1     error");

    var network = new Network(2, HiddenNeurons, 1, new Random(1));
    for (int round = 0; round <= MaxRounds; round++)
    {
        Tensor outputs = network.Calculate(inputs).Value;
        bool finished = IsClose(outputs, targets.Value);
        double error = network.Train(inputs, targets, 5);
        if (round % 50 == 0 || finished)
        {
            Console.WriteLine($"{round,5}{string.Concat(outputs.Values.Select(v => $"{v,7:0.00}"))}{error,10:0.0000}");
        }
        if (finished)
        {
            Console.WriteLine($"\nAfter {round} rounds every answer is within 0.1 of the right one.");
            break;
        }
    }

    // The start is random, so one success could be luck.
    var rounds = new List<int>();
    for (int seed = 0; seed < 100; seed++)
    {
        var other = new Network(2, HiddenNeurons, 1, new Random(seed));
        for (int i = 0; i <= MaxRounds; i++)
        {
            if (IsClose(other.Calculate(inputs).Value, targets.Value))
            {
                rounds.Add(i);
                break;
            }
            other.Train(inputs, targets, 5);
        }
    }
    rounds.Sort();
    Console.WriteLine($"From 100 random starts, {rounds.Count} learned it.");
    if (rounds.Count > 0)
    {
        Console.WriteLine($"Half of them needed no more than {rounds[(rounds.Count - 1) / 2]} rounds.");
    }
}

static bool IsClose(Tensor outputs, Tensor targets)
{
    return (outputs - targets).Values.All(difference => Math.Abs(difference) < 0.1);
}

static void Title(string text)
{
    Console.WriteLine($"\n{text}\n{new string('-', text.Length)}");
}
