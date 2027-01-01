# Part 4: attention

In [part 3](../Part3/README.md) a small network learned a simple rule: the answer
is 1 if exactly one of two inputs is 1. Language is more difficult. Look at these
two beginnings:

- The cat near the trees eat...
- The cats near the tree eat...

The first one needs an "s", because one cat eat**s**. The second one does not.
To get this right, you have to find out who is eating, and that word can be
anywhere in the sentence.

The solution is called **attention**: a word asks a question, and the other
words answer. A paper from 2017,
[Attention Is All You Need](https://arxiv.org/abs/1706.03762), built a whole
network around it, and large language models (LLMs) such as ChatGPT still work
this way.

To run the demo, go to [Try it yourself](#try-it-yourself).

## One question, three words

Take the short sentence "the cats eat". Should the last word be "eat" or "eats"?
That depends on how many are eating, but the word "eat" does not contain this
information. It has to get it from "cats".

The result should be one number: 1 if many are eating, and -1 if it is only one.

To get there, "eat" has to find the word that is eating, and then ask it for its
number. This takes three things, and all of them are only numbers:

- The **query** is what "eat" is looking for: an animal.
- The **key** says what a word is. "cats" is an animal, "eat" is an action, and
  "the" is neither.
- The **value** is the answer that a word gives: 1 for many, -1 for one, and 0 if
  it does not know.

A key has two numbers, one for "animal" and one for "action", so "cats" has
(1, 0). The query has the same two. It is (3, 0), because an animal is important
and an action is not:

![How the word eat collects information](../docs/query.svg)

> **Note:** The query, keys and values are made up in this example. A real model
> calculates them with numbers that it learned from a lot of text.
> [Further down](#who-fills-in-the-tables), the program learns them from 60
> sentences. The shares are not learned. They are calculated again for every
> sentence.

**1. Find the animal.** Compare the query with every key: multiply the numbers in
pairs and add them up. For "cats" that is 3 × 1 + 0 × 0 = 3, and for the other
two words it is 0. This is a matrix multiplication as in
[part 2](../Part2/README.md), and it gives a score for every word.

**2. Decide how much each word counts.** The scores are turned into shares. Each
score first becomes a size, which is 2.718 to the power of the score. This is
`Math.Exp` in C#, and it is always positive. A score of 3 gives 20.1, and a score
of 0 gives 1. Then each size is divided by the total. This step is called
**softmax**. The highest score gets by far the largest share, but the others are
not completely ignored.

**3. Collect the answer.** Every word passes on its value, but only as much as
its share allows: 5% × 0 + 91% × 1 + 5% × 0 = 0.91.

In code, each step is one line:

```csharp
Tensor scores = query.MatMul(keys.Transpose());
Tensor shares = new Tracked(scores).Softmax().Value;
Tensor answer = shares.MatMul(values);
```

```
1. One question, three words
----------------------------
word     score    size   share   value
the          0     1.0      5%       0
cats         3    20.1     91%       1
eat          0     1.0      5%       0
total             22.1    100%

"eat" collects 0.91, where 1 means many and -1 means one.
```

0.91 is close to 1, so many are eating, and "eat" is right without an "s".

## A trap

In "the cat near the trees eat", only one cat is eating, so the result should be
-1. The trap is the word "trees". Its value is 1, because the trees are many, and
it is closer to "eat" than "cat" is:

```
2. A trap
---------
Looking for an animal with importance 3:
  the 4%   cat 80%   near 4%   the 4%   trees 4%   eat 4%
  collected: -0.76

Looking for an animal with importance 6:
  the 0%   cat 99%   near 0%   the 0%   trees 0%   eat 0%
  collected: -0.99
```

Both results are negative, so one is eating, and "eat" needs an "s". "trees" is
not an animal, so it gets only a small share. The distance does not matter.

With an importance of 3, the small shares of the other words add up, and "cat"
gets only 80%. With 6, the answer is clearer.

## Who fills in the tables?

So far all the numbers were made up. As in part 3, the program can find them by
itself. Every word starts with a random key and a random value, and "eat" with a
random query. The program learns from 60 sentences with the right answer: -1 for
one animal, 1 for many, and 0 if there is no animal.

```
3. Learning where to look
-------------------------
Who could eat: one animal (-1), many (1), or nobody (0)?
60 sentences to learn from, 52 others to test.

Before learning, "eat" looks everywhere:

  the 19%     cat 17%     near 21%    the 19%     trees 23%   answer  0.2
  the 19%     dogs 14%    near 21%    the 19%     house 28%   answer  0.0
  the 18%     trees 21%   near 19%    the 18%     lake 24%    answer -0.2

After learning:

  the 5%      cat 76%     near 7%     the 5%      trees 8%    answer -1.0
  the 4%      dogs 77%    near 7%     the 4%      house 7%    answer  1.0
  the 15%     trees 24%   near 23%    the 15%     lake 23%    answer  0.0

Some of the numbers it found:

word      score   value
cat         1.3    -1.3
cats        1.0     1.4
dog         1.7    -1.2
dogs        1.3     1.3
tree       -1.0     0.1
trees      -1.0     0.1
near       -1.1     0.0
the        -1.5    -0.2

From 20 random starts, 18 answered every new sentence correctly.
In 98% of the new sentences with an animal, it got the largest share.
```

After learning, "eat" looks at the animal, if there is one. In the third
sentence there is none, so no word gets a large share.

Nobody told the program what an animal is, or that it should look for one. It
only knew the right answers. In the table, animals have a high score and
everything else has a low one. The value is negative for one animal and positive
for many. These are the same two tables as before, only with other numbers.

It does not always work so well. The last lines show 20 random starts, and two
of them made mistakes with new sentences.

## What a language model adds

A real model uses the same three steps, with four additions:

- **Every word asks.** Every word has a query, not only "eat", and all questions
  are answered in one matrix multiplication.
- **The numbers are calculated.** The model calculates query, key and value from
  the numbers that describe the word, so they can depend on what it has read so
  far.
- **Only looking back.** A word may look only at itself and at the words before
  it. Otherwise the model could look up what comes next.
- **The order counts.** For my program, "the cat near the trees" and "the trees
  near the cat" are the same. A language model also gets the place of every
  word.

## Try it yourself

In VS Code, open the `tensors-csharp` folder, choose "Part 4" in **Run and
Debug** and press **F5**. The [main page](../README.md#try-it-yourself) explains
the first start step by step. In the terminal, run this in the `tensors-csharp`
folder:

```bash
dotnet run --project Part4
```

You should see the outputs from this page, one after the other. The 20 random
starts at the end take a few seconds.

A few things to try:

1. Change the query in `ByHand` in `Part4/Program.cs` from (3, 0) to (1, 0). How
   large is the share of "cats" now?
2. What happens with (0, 3)? Which word does "eat" look at?
3. Add another animal in `Part4/Lessons.cs`, and add it to the words that
   `LearnIt` shows at the end. There are more sentences now, so let the program
   learn from 100 instead of 60 in `Prepare`. Does it find out that the new word
   is an animal?

For the first one, the sizes are 1, 2.7 and 1, so "cats" gets only 58%.

## Next

In [part 5: a tiny language model](../Part5/README.md) we put everything
together and build a model that writes sentences.
