# Part 1: what is a tensor?

If you read about AI, sooner or later you meet the word "tensor". In this series
it means a box of numbers. That can be a single number, a list, a table, or a
stack of tables.

Large language models (LLMs) such as ChatGPT work with tensors all the time. The
text you type is turned into tensors, everything the model has learned is stored
in tensors, and the answer is calculated with tensors.

This part is for complete beginners. You need to know what a table is, and that
is all. There is some C# code, but you can follow the idea without it. The
program outputs come from the demo. To run it, go to
[Try it yourself](#try-it-yourself).

## From one number to a stack of tables

Let us start with the weather.

![A number, a list, a table and a stack of tables](../docs/shapes.svg)

- **A number.** It is 21.5 degrees right now.
- **A list.** Today it was 14 degrees in the morning, 22 at noon and 17 in the
  evening. That is a list of 3 numbers.
- **A table.** The same for two days: 2 rows with 3 numbers each.
- **A stack of tables.** The same for two cities: 2 tables, each with 2 rows of
  3 numbers.

All four are tensors. The same for several years would be a tensor with one more
dimension.

## The shape

The numbers in square brackets are the shape. It says how large the box is in
each dimension, from the outside in. `[2, 2, 3]` means 2 cities, with 2 days
each, with 3 temperatures each. A single number has no dimensions, so its shape
is empty.

To find one number, you give its place in every dimension, 0-indexed:

```
1. Boxes of numbers
-------------------
Temperature right now              shape []
Morning, noon and evening          shape [3]
The same for 2 days                shape [2, 3]
The same for 2 days in 2 cities    shape [2, 2, 3]

Second city, first day, noon: cities[1, 0, 1] = 30
```

The shape does not say what the numbers mean, for example that the 3 stands for
morning, noon and evening.

## Inside, it is one long list

A tensor stores all its numbers in one long list and uses the shape to find
them:

![The table and the list it is stored in](../docs/memory.svg)

To get to row 1, column 1, skip one complete row of 3 numbers, and then take one
more step. That is position 1 × 3 + 1 = 4. The demo does this for every number
in the table:

```
2. Inside, it is one long list
------------------------------
The table [2, 3] is stored as: 14  22  17  12  19  15

  table[0, 0] is at 0 * 3 + 0 = 0, which holds 14
  table[0, 1] is at 0 * 3 + 1 = 1, which holds 22
  table[0, 2] is at 0 * 3 + 2 = 2, which holds 17
  table[1, 0] is at 1 * 3 + 0 = 3, which holds 12
  table[1, 1] is at 1 * 3 + 1 = 4, which holds 19
  table[1, 2] is at 1 * 3 + 2 = 5, which holds 15
```

In the `Tensor` class, one line does this work. For every dimension it knows how
many steps to take, and it adds them up:

```csharp
position += index[d] * _steps[d];
```

## A picture is a tensor

A black and white picture is a table that says how bright each point is, from 0
for black to 1 for white. My demo draws a ball this way, with a light shining on
it from the top left. Its shape is `[11, 23]`: 11 rows with 23 points each.

Because the picture is made of numbers, you can calculate with it:

```
3. A picture is a tensor
------------------------
This ball has the shape [11, 23]: rows and columns of brightness,
from 0 for black to 1 for white. Changing it is only arithmetic.

  ball                      ball + 0.3                ball * -1 + 1
         ####**+=-          -------@@@@@@%#*-------   @@@@@@@::::--=+*@@@@@@@
      %%%%%%##**++=-:       ----@@@@@@@@@@%#**=----   @@@@......::--==+*#@@@@
    %@@@@%%%##**++=-:..     --@@@@@@@@@@@@%##*+==--   @@.    ...::--==+*#%%@@
   %@@@@%%%%##**+==-:...    -@@@@@@@@@@@@%%#**+===-   @.    ....::--=++*#%%%@
  #%%%%%%%###**++=--:....   @@@@@@@@@@@@%%##*+=====   :.......:::--==+**#%%%%
  ##%%%####**++==--:.....   @@@@@@@@@@@%%##*+======   ::...::::--==++**#%%%%%
  **####***++==--::......   %@@@@@@@%%%##**+=======   --::::---==++**##%%%%%%
   ++++++++==--::.......    -%%%%%%%###**+========-   @========++**##%%%%%%%@
    -=====---::........     --*###****++=========--   @@*+++++***##%%%%%%%%@@
      :::::..........       ----=+++===========----   @@@@#####%%%%%%%%%%@@@@
         .........          -------=========-------   @@@@@@@%%%%%%%%%@@@@@@@
```

- **Plus 0.3** adds a little light to every point, so the picture gets brighter.
- **Times -1, plus 1** turns 0 into 1 and 1 into 0. That is a negative, like on
  old film.

`ball + 0.3` changes all 253 numbers at once, so you can think about the whole
picture and not about single points.

You can also calculate with two pictures. Here the ball is mirrored, so that the
light comes from the top right. Adding both pictures and multiplying by 0.5
gives the average, which looks as if the light came from straight above:

```
  mirrored                  (ball + mirrored) * 0.5
         -=+**####                 +*******+
      :-=++**##%%%%%%           +***#######***+
    ..:-=++**##%%%@@@@%       ++***#########***++
   ...:-==+**##%%%%@@@@%     ++++****#####****++++
  ....:--=++**###%%%%%%%#   ==++++***********++++==
  .....:--==++**####%%%##   =====+++++++++++++=====
  ......::--==++***####**   -=====================-
   .......::--==++++++++     ---------------------
    ........::---=====-       :::::::::::::::::::
      ..........:::::           ...............
         .........                 .........

Three pictures on top of each other are a short film: [3, 11, 23]
```

The last line puts three pictures on top of each other: the ball, the brighter
one and the mirrored one. The first number in the shape says how many there are.

## A sentence is a tensor too

Language models work with text, but a computer cannot calculate with the word
"cats". So every word gets a list of numbers that describes it. In this example,
each word has four properties with values between 0 and 1:

```
4. A sentence is a tensor too
-----------------------------
          animal    food  action   water
cats         0.9     0.1     0.0     0.1
eat          0.1     0.6     0.9     0.0
fish         0.8     0.7     0.1     0.9

Shape [3, 4]: 3 words with 4 numbers each. ChatGPT and other large
language models start in the same way, only with far more numbers per word.
```

Look at "fish". It is an animal and also food, and the numbers can say both.

A real language model differs in three ways:

- **It finds the numbers itself.** Nobody writes down that a cat is an animal.
  The model starts with random numbers and improves them while it reads large
  amounts of text.
- **It uses far more of them.** The smallest version of GPT-2 has 768 numbers
  for every word, and the largest GPT-3 has 12,288. Usually nobody can say what
  a single one of them means.
- **It works with pieces of words,** called tokens. A long word can consist of
  several.

But the shape is the same idea: one row per word, and one column per number.

## Try it yourself

In VS Code, open the `tensors-csharp` folder, choose "Part 1" in **Run and
Debug** and press **F5**. The [main page](../README.md#try-it-yourself) explains
the first start step by step. In the terminal, run this in the `tensors-csharp`
folder:

```bash
dotnet run --project Part1
```

You should see the outputs from this page, one after the other.

A few things to try in `Part1/Program.cs`:

1. Make the ball darker instead of brighter.
2. Add the word "dogs" to the sentence. Which numbers would you give it?
3. What is the shape of a colour picture with 11 rows and 23 columns, if every
   point has a value for red, green and blue?

The answer to the last one is `[11, 23, 3]`.

## Next

So far our tensors only hold numbers. In
[part 2: matrix multiplication](../Part2/README.md) we calculate with them, and
use a single operation to read small pictures of digits and to choose a word.

*A note for mathematicians: in mathematics and physics, "tensor" has a stricter
meaning. In programming and AI, the word is used for any box of numbers like the
ones shown here.*
