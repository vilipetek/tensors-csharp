# Part 2: matrix multiplication

In [part 1](../Part1/README.md) we put temperatures, pictures and sentences into
tensors. Now we calculate with them.

One operation does most of the work in neural networks and in large language
models (LLMs) such as ChatGPT: matrix multiplication. A matrix is another word
for a table, a tensor with two dimensions.

To run the demo, go to [Try it yourself](#try-it-yourself).

## Two baskets, two shops

Anna wants to buy 2 breads, 1 milk and 3 apples. Ben wants 1 bread and 2 milks.
There are two shops with different prices. Who pays how much, and where?

![Baskets times prices gives totals](../docs/matmul.svg)

Take a row from the first table and a column from the second, multiply the
numbers in pairs, and add them up. For Anna in the North shop that is 2 × 3 + 1
× 1 + 3 × 1 = 10. Do this for every row with every column, and you have a matrix
multiplication:

```csharp
Tensor totals = baskets.MatMul(prices);
```

```
1. Two baskets, two shops
-------------------------
Baskets [2, 3] times prices [3, 2] gives totals [2, 2]:

        North   South
Anna       10       9
Ben         5       6

Anna in North: 2 breads * 3 + 1 milk * 1 + 3 apples * 1 = 10
```

## The shapes have to fit

A basket lists three things, so there must be three prices. You can see this in
the shapes: `[2, 3]` times `[3, 2]` gives `[2, 2]`. The two numbers in the
middle must be the same, and they disappear. The two on the outside remain: 2
people and 2 shops.

## Reading ten digits at once

The same operation can read digits. Here are 0 to 9 as pictures with 5 × 7
pixels. In each one I flipped 4 pixels at random, which is why they look
damaged:

```
2. Ten digits in one multiplication
-----------------------------------
  .###.   ..#..   .###.   #.##.   ...#.   #####   ..##.   #####   .###.   .###.
  #....   .##..   #.#.#   #..##   ..##.   #....   .#...   ...##   #...#   #...#
  ...##   ..#..   .#...   ..#..   .#.#.   #.##.   #....   #..#.   ....#   #...#
  #.#.#   .##.#   ...#.   ...#.   #..##   .#..#   #.#..   .....   .##..   .##.#
  ##...   ..#.#   ..#..   ....#   ####.   ....#   #...#   .#.#.   ....#   .....
  #...#   ..#..   ##...   #...#   ...##   ##.##   #.#.#   .#...   #...#   #.##.
  ####.   ..##.   #####   .###.   #..#.   .###.   ####.   .#...   ####.   .##..
```

A picture is a row of 35 pixels, like a basket with 35 things. The "prices" are
the ten clean digits, one per column. Ink counts as 1 and no ink as -1. So a
pixel that is the same in both adds 1, and a pixel that is different takes 1
away. The sum is a score that says how similar the two pictures are.

![Pictures times patterns gives scores](../docs/digits.svg)

One multiplication compares all ten pictures with all ten digits:

```
Pictures [10, 35] times patterns [35, 10] gives scores [10, 10].
Each row is one picture, and its highest score is the answer:

               0    1    2    3    4    5    6    7    8    9   answer
picture 0     27    1    9    5   -3   11   11    7   15    7        0
picture 1     -3   27   -1    3   -1    1    9   -3    1    5        1
picture 2      1    7   27    7   -1    5    1    5    9    5        2
picture 3      9    7   11   27   -1   17   13    5   17    9        3
picture 4     -3   -5   -5   -5   27   -7   -3   -7  -11  -11        4
picture 5     11   -3    1   17  -11   27    7    7   11   11        5
picture 6     15   13    1    9   -3    7   27   -1   15    3        6
picture 7      3   -3    5    9    1    7   -5   27   -1    3        7
picture 8     19    5   17   13  -11   11   15    7   27   19        8
picture 9     15    5    9    1  -15    7    7    7   19   27        9
```

The right digit always gets 27 points, because 31 pixels agree and 4 do not. In
the last row the 8 gets 19 points, because an 8 and a 9 look similar.

A thousand pictures are a tensor with the shape `[1000, 35]`, and it is still
one multiplication:

```
3. A thousand digits in one multiplication
------------------------------------------
Pixels flipped   Right answers
             0    1000 of 1000
             2    1000 of 1000
             4     995 of 1000
             6     985 of 1000
             8     949 of 1000
```

In my [perceptrons project](https://github.com/vilipetek/perceptrons-csharp),
each neuron multiplies its inputs by its weights and adds them up. That is one
row times one column. A matrix multiplication does this for a whole layer of
neurons and for many pictures in one step. The sums do not depend on each other,
so a graphics card can calculate thousands of them at the same time.

## Choosing a word

In part 1 every word got four numbers, for animal, food, action and water. With
matrix multiplication we can search through them. I describe what I am looking
for with the same four properties, and compare it with every word:

```
4. Choosing a word
------------------
                                 cats    eat   fish  bread   swim   best
an animal in the water            1.0    0.1    1.7    0.0    1.0   fish
something to do in the water      0.1    0.9    1.0    0.0    1.8   swim
food, but not an animal          -0.8    0.5   -0.1    0.9   -0.1   bread

A language model ends the same way: it compares what should come next
with every word it knows, in one multiplication.
```

For "an animal in the water" I asked for 1 in animal and 1 in water. The fish
has a lot of both, so it wins. For "food, but not an animal" I gave animal a -1,
so the answer is bread and not fish.

After reading your text, a language model has a list of numbers that describes
what should come next. It compares this list with every token it knows, picks
one with a high score, and starts again for the next one. The numbers in this
example are made up. A real model learns them, and its lists are much longer.

## Try it yourself

In VS Code, open the `tensors-csharp` folder, choose "Part 2" in **Run and
Debug** and press **F5**. The [main page](../README.md#try-it-yourself) explains
the first start step by step. In the terminal, run this in the `tensors-csharp`
folder:

```bash
dotnet run --project Part2
```

You should see the outputs from this page, one after the other. The
multiplication itself is `MatMul` in `Tensors/Tensor.cs`, three loops inside
each other.

A few things to try in `Part2/Program.cs`:

1. Add a third person to the baskets. Which shape do the totals have now?
2. Flip 12 pixels instead of 4 in `ReadTenDigits`. Can you still read the
   digits?
3. Look for "food from the water". Which numbers do you need?

The answer to the first one is `[3, 2]`: 3 people and 2 shops.

## Next

For the digits, the clean patterns were given. In
[part 3: how tensors learn](../Part3/README.md) the program finds the right
numbers by itself.
