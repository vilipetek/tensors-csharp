# Part 3: how tensors learn

In [part 2](../Part2/README.md) we multiplied tensors to read digits, but the
right numbers were given. A large language model (LLM) such as ChatGPT contains
billions of numbers and finds them by itself. It guesses, measures how wrong the
guess is, and corrects it a little. Then it does the same again.

This part starts with a single number and ends with a small neural network. To
run the demo, go to [Try it yourself](#try-it-yourself).

## The price of bread

2 breads cost $6. What does one bread cost? The program does not know the
answer, so it starts with a guess of $1.

At that price, 2 breads cost $2 instead of $6. The difference is -4, and squared
that gives an error of 16. Squaring makes every error positive, and makes large
errors count more.

This is the error for every possible price:

![The error for every possible price of bread](../docs/valley.svg)

The orange points are the first three guesses. Only the first one is made up.
The program calculates the others from the slope, as the next section shows.

The right price is at the bottom of the valley, where the error is 0. The
program does not see the whole valley, but it can find out which way is down.

## The gradient

Try a slightly higher price, $1.01 instead of $1. The error falls from 16 to
15.84. It falls by 0.16 when the price grows by 0.01, so the slope is about -16.

This slope is called the **gradient**. A negative gradient means that the number
should grow, and a positive one that it should shrink. Far away from the bottom
the gradient is large, and near the bottom it is small.

To correct the price, take a step against the gradient:
1 - 0.1 × (-16) = 2.6. The 0.1 is the **learning rate**, which decides how large
the steps are.

At $2.60 the gradient is only -3.2, so the next step is smaller:
2.6 - 0.1 × (-3.2) = 2.92. The demo repeats this five times:

```
1. One number that learns
-------------------------
2 breads cost $6. What does one bread cost? The first guess is $1.

round    price     error   gradient
    0   1.0000   16.0000   -16.0000
    1   2.6000    0.6400    -3.2000
    2   2.9200    0.0256    -0.6400
    3   2.9840    0.0010    -0.1280
    4   2.9968    0.0000    -0.0256
    5   2.9994    0.0000    -0.0051
```

After five rounds the price is 2.9994.

## Going backwards

Trying a slightly higher price works for one number. With billions of numbers,
you would have to calculate everything again for each of them.

There is a faster way. The program gets from the price to the error in three
small steps. This is what happens in each step when the price goes up by 0.01:

| Step | At $1 | At $1.01 | Change | Factor |
|---|---:|---:|---:|---:|
| Price | 1 | 1.01 | +0.01 | |
| Cost = 2 × price | 2 | 2.02 | +0.02 | 2 |
| Difference = cost - 6 | -4 | -3.98 | +0.02 | 1 |
| Error = difference squared | 16 | 15.84 | -0.16 | -8 |

The factor compares the change with the one in the line above. Multiply all
factors, and you get the gradient: 2 × 1 × (-8) = -16.

The program does not have to try $1.01 to know the factors. Every kind of step
has a simple rule:

- **Multiply by 2:** the factor is 2.
- **Subtract 6:** the factor is 1, because the change stays the same.
- **Square:** the factor is 2 times the number, here 2 × (-4) = -8.

The program starts at the error and multiplies the factors on the way back to
the price:

![Forward from the price to the error, and back with the factors](../docs/backward.svg)

This is called **backpropagation**. The result is used as before: the price
takes a step against its gradient, 1 - 0.1 × (-16) = 2.6, and the next round
starts with the new price.

For a single price this saves almost nothing. It helps when there are many
numbers, because they all lead to the same error. Going back once gives the
gradients of all of them. This is the work for one round of learning:

| What learns | Numbers | Trying each number | Going backwards |
|---|---:|---:|---|
| The price of bread | 1 | 2 calculations | 1 forward, 1 back |
| The XOR network below | 17 | 18 calculations | 1 forward, 1 back |
| The language model in part 5 | 9984 | 9985 calculations | 1 forward, 1 back |

On my computer, the language model learns in about half a minute in a release
build. Trying each number would take more than 15 hours.

## Tensors that remember

The second class in this project is `Tracked`, a tensor that remembers how it
was calculated. Every operation knows how to calculate its result and how to
pass a gradient back. This is the complete subtraction:

```csharp
public static Tracked operator -(Tracked a, Tracked b)
{
    return new Tracked(a.Value - b.Value, [a, b], gradient =>
    {
        a.Gradient += gradient;
        b.Gradient -= gradient;
    });
}
```

`a` gets the gradient unchanged, because its factor is 1. The factor of `b` is
-1, because the result gets smaller when `b` grows.

With that, learning takes four lines:

```csharp
Tracked difference = breads * price - paid;
Tracked error = difference * difference;
error.Backward();
price.Learn(0.1);
```

`Backward` goes from the end to the beginning, and `Learn` takes the step.
Libraries for AI such as PyTorch are built around the same idea.

## A price list from four receipts

In part 2 we knew the baskets and the prices, and calculated the totals. Now we
know the baskets of four people and what they pay in two shops, but not the
prices. The multiplication becomes a matrix multiplication, and the error is the
average over all receipts:

```csharp
Tracked difference = baskets.MatMul(prices) - totals;
Tracked error = (difference * difference).Mean();
```

All six prices start at 0 and learn at the same time:

```
2. A price list from four receipts
----------------------------------
            bread          milk         apples
round   North  South   North  South   North  South      error
    0    0.00   0.00    0.00   0.00    0.00   0.00    52.0000
    1    1.38   1.13    0.58   0.63    1.15   1.05     8.6394
   10    2.74   1.92    0.90   1.53    1.30   1.30     0.2343
  100    3.00   2.00    1.00   2.00    1.00   1.00     0.0000
```

These are the prices from part 2. The program found them, because they are the
only ones that fit all receipts.

## What is a neuron?

A neural network consists of **neurons**, and a neuron works like a shopping
bill:

- It multiplies every input by a number, its **weight**, as we multiplied
  amounts by prices.
- It adds up the results.
- It adds one more number that does not depend on the inputs, the **bias**, like
  a delivery fee.

Then the total is turned into an answer. The simplest way is 1 for "yes" if the
total is above 0, and 0 for "no" otherwise.

A neuron that answers yes or no in this way is called a **perceptron**. My
[perceptrons project](https://github.com/vilipetek/perceptrons-csharp#one-neuron)
shows how a single one learns.

## Why one neuron is not enough

XOR is a simple rule with two inputs, A and B, and each is 0 or 1. The answer
should be 1 if exactly one of them is 1.

One neuron cannot do this. If A alone is enough for a yes, and B alone is too,
then both together push the total up even more. But for both together the answer
should be no.

The solution is to ask two easier questions first:

![A small network that solves XOR](../docs/hidden.svg)

| A | B | At least one is 1? | Both are 1? | First, but not both? |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 1 | 0 | 1 |
| 1 | 0 | 1 | 0 | 1 |
| 1 | 1 | 1 | 1 | 0 |

In the last row, the first neuron gets 1 + 1 - 0.5 = 1.5, so it says 1. The
second gets 1 + 1 - 1.5 = 0.5, so it also says 1. The last neuron gets
1 - 1 - 0.5 = -0.5, so the answer is 0.

The neurons in the middle are called the **hidden layer**, because you see them
neither in the inputs nor in the answer.

## A network that learns XOR

The weights above were precalculated. Now the network finds its own, in the same
way as the program found the prices.

A hard step from 0 to 1 has no slope, so there would be no gradient to follow.
The network uses a soft step instead, the **sigmoid**. A total far below 0 gives
almost 0, a total far above 0 gives almost 1, and a total of 0 gives 0.5.

All neurons of a layer are one matrix multiplication. Every column of the
weights is one neuron, as every column of the price list was one shop:

```csharp
Tracked hidden = inputs.MatMul(_weights1).AddToRows(_bias1).Sigmoid();
return hidden.MatMul(_weights2).AddToRows(_bias2).Sigmoid();
```

The first line is the hidden layer, and the second is the answer. `AddToRows`
adds the bias. I use four hidden neurons instead of two, which makes learning
easier. That is 12 weights and 5 biases, so 17 numbers to learn, and they start
at random:

```
3. A network that learns XOR
----------------------------
The answer should be 1 if exactly one of the two inputs is 1.

round    0,0    0,1    1,0    1,1     error
    0   0.56   0.56   0.53   0.53    0.2522
   50   0.48   0.52   0.50   0.52    0.2452
  100   0.31   0.59   0.58   0.59    0.1962
  150   0.23   0.71   0.71   0.38    0.0915
  200   0.14   0.86   0.85   0.17    0.0224
  250   0.10   0.91   0.91   0.11    0.0095
  259   0.09   0.91   0.91   0.10    0.0085

After 259 rounds every answer is within 0.1 of the right one.
From 100 random starts, 100 learned it.
Half of them needed no more than 232 rounds.
```

At first every answer is about 0.5, which means "no idea". Not much happens in
the first 50 rounds, and then it goes quickly. One success could be luck, so the
demo also tries 100 different random starts.

The four neurons do not have to ask the two questions from above, and it is often
hard to say what they do. The perceptrons project also has a network with a
hidden layer, where the
[formulas for learning](https://github.com/vilipetek/perceptrons-csharp#how-the-hidden-layer-learns)
are written by hand.

## From here to a language model

A language model learns in the same three steps:

1. **Guess.** It reads a piece of text and guesses the next token.
2. **Measure.** The text itself shows what really came next, so nobody has to
   write down the right answers.
3. **Correct.** It goes backwards through the calculation and changes every
   number a little.

The XOR network has 17 numbers, and GPT-3 has 175 billion. That takes a lot of
text and computing power, but the method is the same.

## Try it yourself

In VS Code, open the `tensors-csharp` folder, choose "Part 3" in **Run and
Debug** and press **F5**. The [main page](../README.md#try-it-yourself) explains
the first start step by step. In the terminal, run this in the `tensors-csharp`
folder:

```bash
dotnet run --project Part3
```

You should see the outputs from this page, one after the other. The class that
does the learning is in `Tensors/Tracked.cs`, and the network is in
`Part3/Network.cs`.

A few things to try in `Part3/Program.cs`:

1. Change the learning rate for the bread price from 0.1 to 0.25. What happens,
   and can you explain it with the picture of the valley?
2. What happens with 0.3?
3. Give the XOR network two hidden neurons instead of four. Does it still learn
   from every random start?

For the first one, the price jumps between $1 and $5 forever. Each step is so
large that it lands on the other side of the valley, at the same height. With
0.3 the error even grows.

## Next

[Part 4: attention](../Part4/README.md) shows how a word finds out what the
other words in a sentence say.
