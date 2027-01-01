// Part 2: what can you do with tensors? Matrix multiplication, from shopping
// to reading digits to choosing a word.

using Part2;
using Tensors;

Shopping();
ReadTenDigits();
ReadManyDigits();
ChooseAWord();

static void Shopping()
{
    Title("1. Two baskets, two shops");

    // Columns: bread, milk, apples.
    var baskets = new Tensor([2, 3], 2, 1, 3,   // Anna
                                     1, 2, 0);  // Ben
    // Columns: North shop, South shop.
    var prices = new Tensor([3, 2], 3, 2,       // bread
                                    1, 2,       // milk
                                    1, 1);      // apples

    Tensor totals = baskets.MatMul(prices);

    Console.WriteLine($"Baskets {baskets} times prices {prices} gives totals {totals}:\n");
    Console.WriteLine("        North   South");
    Console.WriteLine($"Anna  {totals[0, 0],7}{totals[0, 1],8}");
    Console.WriteLine($"Ben   {totals[1, 0],7}{totals[1, 1],8}");
    Console.WriteLine("\nAnna in North: 2 breads * 3 + 1 milk * 1 + 3 apples * 1 = " + totals[0, 0]);
}

static void ReadTenDigits()
{
    Title("2. Ten digits in one multiplication");

    var random = new Random(3);
    Tensor pictures = Tensor.Stack(Enumerable.Range(0, 10)
        .Select(digit => NoisyPicture(digit, 4, random)).ToArray());

    for (int row = 0; row < Digits.Height; row++)
    {
        Console.WriteLine("  " + string.Join("   ", Enumerable.Range(0, 10)
            .Select(i => Digits.Row(pictures.Part(i).Values.ToArray(), row))));
    }

    Tensor scores = pictures.MatMul(Patterns().Transpose());
    Console.WriteLine($"\nPictures {pictures} times patterns {Patterns().Transpose()} gives scores {scores}.");
    Console.WriteLine("Each row is one picture, and its highest score is the answer:\n");

    Console.WriteLine("           " + string.Concat(Enumerable.Range(0, 10).Select(d => $"{d,5}")) + "   answer");
    for (int i = 0; i < 10; i++)
    {
        Tensor row = scores.Part(i);
        Console.WriteLine($"picture {i}  {string.Concat(row.Values.Select(v => $"{v,5}"))}{row.PositionOfLargest(),9}");
    }
}

static void ReadManyDigits()
{
    Title("3. A thousand digits in one multiplication");

    var random = new Random(1);
    Tensor patterns = Patterns().Transpose();
    Console.WriteLine("Pixels flipped   Right answers");
    foreach (int flips in new[] { 0, 2, 4, 6, 8 })
    {
        Tensor pictures = Tensor.Stack(Enumerable.Range(0, 1000)
            .Select(i => NoisyPicture(i % 10, flips, random)).ToArray());
        Tensor scores = pictures.MatMul(patterns);
        int right = Enumerable.Range(0, 1000).Count(i => scores.Part(i).PositionOfLargest() == i % 10);
        Console.WriteLine($"{flips,14}   {right,5} of 1000");
    }
}

static void ChooseAWord()
{
    Title("4. Choosing a word");

    // Invented for this demo. A language model learns these numbers itself.
    // Columns: animal, food, action, water.
    string[] words = ["cats", "eat", "fish", "bread", "swim"];
    var meanings = new Tensor([5, 4], 0.9, 0.1, 0.0, 0.1,
                                      0.1, 0.6, 0.9, 0.0,
                                      0.8, 0.7, 0.1, 0.9,
                                      0.0, 0.9, 0.0, 0.0,
                                      0.1, 0.0, 0.9, 0.9);

    string[] wishes = ["an animal in the water", "something to do in the water", "food, but not an animal"];
    var wanted = new Tensor([3, 4], 1, 0, 0, 1,
                                    0, 0, 1, 1,
                                    -1, 1, 0, 0);

    Tensor scores = wanted.MatMul(meanings.Transpose());
    Console.WriteLine($"{"",-30}{string.Concat(words.Select(w => $"{w,7}"))}   best");
    for (int i = 0; i < wishes.Length; i++)
    {
        Tensor row = scores.Part(i);
        Console.WriteLine($"{wishes[i],-30}{string.Concat(row.Values.Select(v => $"{v,7:0.0}"))}   {words[row.PositionOfLargest()]}");
    }
    Console.WriteLine("\nA language model ends the same way: it compares what should come next");
    Console.WriteLine("with every word it knows, in one multiplication.");
}

// The ten clean digits, one per row: 1 where there should be ink, -1 where not.
static Tensor Patterns()
{
    return Tensor.Stack(Enumerable.Range(0, 10).Select(digit => Picture(Digits.Pixels(digit))).ToArray());
}

static Tensor NoisyPicture(int digit, int flips, Random random)
{
    return Picture(Digits.Flip(Digits.Pixels(digit), flips, random));
}

// With 1 and -1, a pixel that agrees adds 1 to the score and one that does not
// takes 1 away, because 1 * 1 and -1 * -1 are both 1.
static Tensor Picture(double[] pixels) => new Tensor([Digits.PixelCount], pixels) * 2 - 1;

static void Title(string text)
{
    Console.WriteLine($"\n{text}\n{new string('-', text.Length)}");
}
