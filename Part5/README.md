# Part 5: a tiny language model

This is the last part. We know [what a tensor is](../Part1/README.md),
[how to multiply them](../Part2/README.md),
[how they learn](../Part3/README.md) and
[how words look at each other](../Part4/README.md). Now we put this together and
build a language model that learns to write in about a minute.

It is not a small ChatGPT. My model cannot answer questions. It knows 40 words,
with "cat" and "cats" counted as two, and writes sentences like "the big cat
eats fish." But the main idea inside is the same.

To run the demo, go to [Try it yourself](#try-it-yourself).

## Guess the next letter

A language model reads a text and guesses what comes next. To write a sentence,
it guesses the first letter, adds it to the text, guesses the next one, and so
on.

Every text already contains the right answers. "the cat" says that after "t"
comes "h", after "th" comes "e", and after "the ca" comes "t".

Large models work with tokens, which are pieces of words. I use single letters,
because then there are only 22 different characters, counting the space and the
full stop.

## The lessons

The model learns from simple sentences:

```
1. The lessons
--------------
500 of 3072 possible sentences, for example:

  the small goat eats the ball.
  the dog likes grass.
  the small frog finds the ball.
  the old cows smell the tree.

The model has 9984 numbers to learn, and knows 22 characters.
```

It sees only 500 of the 3072 sentences that I can make from the 40 words. So we
can check later whether it only repeats what it has read.

One thing in these sentences is difficult. One cat eat**s**, but two cat**s**
eat. The "s" moves from one word to the other.

## How the model works

![How the model writes](../docs/model.svg)

**Numbers.** Every letter becomes a list of 24 numbers, as the words did in
part 1. A second list for its place in the text is added, because it matters
where a letter stands. All these numbers start at random and are learned.

**Look back.** This is the attention from part 4. After "the old cats eat", the
current letter is "t". To know what comes next, it needs to know which word it
is in, and whether there is one cat or more. So every letter asks the letters
before it.

In part 4 every word had a fixed key and value. Here query, key and value are
calculated from the numbers of the letter, with one matrix multiplication each.
The rest is the same:

```csharp
Tracked scores = queries.MatMul(keys.Transpose()) * (1 / Math.Sqrt(_size));
Tracked shares = scores.Softmax(onlyEarlier: true);
_attention.Add(shares.Value);
return shares.MatMul(values);
```

The factor in the first line keeps the scores from getting too large. With
`onlyEarlier`, a letter can only look at itself and at what came before. The
third line keeps the shares, so that we can look at them later.

**Think.** Then a small network with a hidden layer works on what was collected,
like the one that learned XOR in part 3. Looking back and thinking form one
layer, and my model has two of them.

**Shares.** At the end there is a score for every possible next letter, and
softmax turns the scores into shares. The model picks by chance, so a letter
with a share of 0.7 wins 7 times out of 10. That is why it writes a different
sentence every time.

## Learning to write

Learning works as in part 3: guess, measure, correct. The error is large if the
right letter got only a small share. After every sentence, all 9984 numbers are
changed a little:

```
2. Learning to write
--------------------
This takes about a minute.

 step   what it writes
    0   dahrnhew.
  100   the wnoee mt behat tsehe wnt ikc
  300   the hig doant duatead d ingull.
 1000   the dog frds figrese as.
 3000   the big frogs seeeshe tre.
 8000   the big birds see fish.
```

First it writes random letters, then "the", then things that look like words,
and in the end complete sentences.

## Does it only repeat what it has read?

The demo lets the model write 200 sentences, checks every one, and shows the
first ten:

```
3. Are the sentences correct?
-----------------------------
  the big cat eats fish.            correct and new
  the old horses smell milk.        correct and new
  the big birds like water.         correct and new
  the small dogs find fish.         correct, from the lessons
  the duck likes the tree.          correct and new
  the dogs find water.              correct, from the lessons
  the old goat wants the ball.      correct and new
  the old frog likes the ball.      correct and new
  the small birds smell water.      correct and new
  the big frogs smell fish.         correct, from the lessons

Of 200 sentences:
  114 correct and new
   53 correct, from the lessons
   33 wrong
```

More than half of the sentences are correct and were not in the lessons. So the
model did not just learn them by heart. It found out how the sentences are
built.

About one sentence in six is wrong. I trained the same model from 12 different
random starts, and between 82% and 89% of the sentences were correct.

## One cat or two?

Now I give the model the beginning of a sentence and look at the shares for the
next letter:

```
4. One cat or two?
------------------
One cat eats, but two cats eat. What comes after "eat"?

  the old cat eat     "s" 100%   space   0%
  the old cats eat    "s"   0%   space 100%

Right for 96 of 96 combinations of animal and verb.

Where the last letter of "the old cats eat" looks, in percent:

           t   h   e       o   l   d       c   a   t   s       e   a   t
layer 1    4   4   7   5   7   7   6   6   4   8   5   7   6   7   7   4
layer 2    0   1   1   1   0   0   0   1   0   0   0  68   6   7   9   3
```

It puts the "s" in the right place for every animal and verb. To do that, it has
to look back past several letters. The table shows where the last letter looks,
and this is the second layer as a picture:

![Which letters the model looks at](../docs/attention.svg)

It looks at the "s" of "cats", the one letter that decides the question. Nobody
told it to.

It is not always this easy to see. I chose this model because the picture is so
clear. All 12 models gave the right answer for every animal and verb. But in
half of them the last letter looks more at other letters than at this "s", and
it is hard to say what they are doing.

## What if it cannot look back?

To see how much attention matters, switch it off:

```bash
dotnet run --project Part5 -- no-attention
```

The model then knows only the current letter and its place:

```
 step   what it writes
    0   dahrnhew.
  100   tae wll.
  300   the bigs thes th.
 1000   the dogs gogrkeand.
 3000   the big bikeeatses alk.
 8000   the hoall dorsmeads the bal.
```

Of 200 sentences, none was correct. After "the old cat eat" and "the old cats
eat", it now gives the "s" about 50% in both cases, because it does not know how
many cats there are.

## How far is it to ChatGPT?

The main parts are the same: lists of numbers for each piece of text, layers
that look back and think, and shares for what comes next. These are the biggest
differences:

- **Size.** My model has 9984 numbers and two layers. GPT-3 has 175 billion
  numbers and 96 layers.
- **Text.** Mine has read 500 short sentences. Large models read a good part of
  the internet, and many books.
- **More attention.** In large models, every layer looks back in many ways at
  the same time, and some additional steps keep the learning stable.
- **Training for conversation.** A model that has only learned to continue a
  text is not yet a helpful assistant. It gets additional training for that,
  with examples and with feedback from people.

Both pick what is likely to come next, and that is not always what is true. When
my model writes "the big frogs seeeshe tre", it does not know that this is
wrong.

## Try it yourself

In VS Code, open the `tensors-csharp` folder, choose "Part 5" in **Run and
Debug** and press **F5**. The [main page](../README.md#try-it-yourself) explains
the first start step by step. In the terminal, run this in the `tensors-csharp`
folder. The release build takes about half as long:

```bash
dotnet run -c Release --project Part5
```

You should see the outputs from this page, one after the other. The model is in
`Part5/LanguageModel.cs`, in about 150 lines.

A few things to try:

1. Add your own animals and verbs in `Part5/Sentences.cs`. The program adds an
   "s" for many, so choose animals where this is right.
2. Let the model learn from only 100 sentences instead of 500, in
   `Part5/Program.cs`. Does it still write new ones that are correct?

This was the last part. The [main page](../README.md) has an overview of all
parts and of the two classes behind them.
