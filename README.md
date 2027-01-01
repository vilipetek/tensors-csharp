# Tensors for complete beginners, in C#

This is a series in five parts about tensors, the boxes of numbers that neural
networks and large language models (LLMs) such as ChatGPT work with. It starts
with a single number and ends with a tiny language model that learns to write.

To start, you only need to know adding and multiplying. Everything else is
explained when it comes up. The code is written from scratch in C#, without any
libraries, and every part has a demo that you can run and change. You can also
just read the texts.

| Part | Question | What the demo does |
|---|---|---|
| [1](Part1/README.md) | What is a tensor? | Puts temperatures, a picture and a sentence into tensors |
| [2](Part2/README.md) | What can you do with it? | Adds up shopping, reads digits and chooses a word |
| [3](Part3/README.md) | How does it learn? | Finds the price of bread, a price list, and the answers to XOR |
| [4](Part4/README.md) | How does a word know about the other words? | Finds out who is eating, first by hand and then learned |
| [5](Part5/README.md) | How does this become a language model? | Learns to write sentences, letter by letter |

Each part builds on the one before, so start with [part 1](Part1/README.md).

![A number, a list, a table and a stack of tables](docs/shapes.svg)

In the code, the table from this picture looks like this:

```csharp
using Tensors;

var table = new Tensor([2, 3], 14, 22, 17,
                               12, 19, 15);

Console.WriteLine(table);          // [2, 3]
Console.WriteLine(table[1, 1]);    // 19

Tensor warmer = table + 8;         // adds 8 to every number
Tensor both = Tensor.Stack(table, warmer);
Console.WriteLine(both);           // [2, 2, 3]
```

## Try it yourself

You need the .NET 10 SDK. The demos use no packages. Only the tests do: they are
written with [xUnit](https://xunit.net), which is downloaded the first time you
build.

### In VS Code

1. Choose **File > Open Folder** and open the `tensors-csharp` folder.
2. Install the recommended C# extension when VS Code offers it. You can also
   find it by typing `@recommended` in the Extensions view.
3. Open **Run and Debug** with **Ctrl+Shift+D**.
4. Choose what to run in the list at the top: "Part 1" to "Part 5", or "Tests".
5. Press **F5**. VS Code builds the program and starts it in the debugger. The
   output appears in the **Terminal** panel.

To run something without the debugger, choose **Terminal > Run Task** and then
"run part 1" to "run part 5", or "run tests".

### In the terminal

Run a part by its number, or all tests:

```bash
dotnet run --project Part1
dotnet test
```

Parts 1 to 4 take a few seconds. Part 5 learns for about a minute. This is
faster in a release build, which takes about half as long:

```bash
dotnet run -c Release --project Part5
```

### Tests

`dotnet test` ends with this summary. Only the duration changes:

```
Test run summary: Passed!
  total: 70
  failed: 0
  succeeded: 70
  skipped: 0
  duration: 2s 801ms
```

To see the name of every test, use `dotnet test --output Detailed`. This is also
what you get in VS Code. There is one file per topic in `Tensors.Tests`:

| File | What it tests |
|---|---|
| `TensorTests.cs` | Shapes, indexes, and calculating with every number |
| `MatMulTests.cs` | Matrix multiplication, with an example worked by hand |
| `GradientTests.cs` | Changes every number a tiny bit, measures the result, and compares that with the calculated gradient |
| `TrackedTests.cs` | Learning a price, and turning scores into shares |
| `ModelTests.cs` | The networks of parts 3, 4 and 5 |

## What the classes can do

The two classes are in the `Tensors` folder. `Tensor` holds the numbers:

| Code | Meaning |
|---|---|
| `new Tensor([2, 3], ...)` | A tensor with this shape, filled row by row |
| `Tensor.Zeros(2, 3)` | A tensor filled with zeros |
| `t[1, 2]` | Read or change one number |
| `t.Part(0)` | One part of the first dimension, for example a row |
| `Tensor.Stack(a, b)` | Put tensors of the same shape on top of each other |
| `t.Reshape(3, 2)` | The same numbers in another shape |
| `t + 1`, `t - 1`, `t * 2` | Calculate with every number |
| `a + b`, `a - b`, `a * b` | Calculate place by place with two tensors |
| `t.Map(Math.Sqrt)` | Apply any function to every number |
| `a.MatMul(b)` | Matrix multiplication |
| `t.Transpose()` | Swap rows and columns of a table |
| `t.PositionOfLargest()` | Where the largest number is |

`Tracked` wraps a tensor that can learn, which is explained in
[part 3](Part3/README.md). It has `+`, `-`, `*`, `MatMul`, `Transpose`,
`AddToRows`, `Sigmoid`, `Relu`, `Softmax`, `Log` and `Mean`, and:

| Code | Meaning |
|---|---|
| `error.Backward()` | Work out the gradients of everything that led to `error` |
| `weights.Gradient` | How the error changes when these numbers grow |
| `weights.Learn(0.1)` | Take a small step that makes the error smaller |

This is teaching code, written to be read and not to be fast. Every calculation
makes a new tensor and leaves the old one alone.

I develop and test it on Linux with .NET 10.

## License

[MIT](LICENSE)
