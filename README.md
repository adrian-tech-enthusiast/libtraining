# libtraining

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/libtraining/actions/workflows/unit-tests.yml) |

A C library that trains a model. Your program has the model, the examples and the loss. The library
has the rest of a training: the order of the examples, the batches with their mean gradient, a step
of AdamW after each one ([Loshchilov and Hutter, 2019](https://arxiv.org/abs/1711.05101)), the count
of the epochs, and a copy of the best parameters. It stops when the epochs get no better, as in
algorithm 7.1 of [Goodfellow, Bengio and Courville
(2016)](https://www.deeplearningbook.org/contents/regularization.html), section 7.8. The same start
gives the same parameters, bit for bit.

## Features

- **Three functions are enough:** `training_create()`, `training_run()` and `training_destroy()`.
  Your program gives them a function that does the forward and the backward pass of one example, and
  one that calculates the loss.
- **The model fills its list once:** the training gets the parameters and their gradients as the
  list of [libparameter](https://github.com/adrian-tech-enthusiast/libparameter). A backward pass
  writes its gradient into the model, and the training adds it up. Every number of the gradient is
  0 before an example, so a part of the model that it doesn't touch needs no work.
- **The library shuffles:** with the generator of your program, before each epoch. A program that
  wants no shuffle says `keeps_order`, so nobody forgets it.
- **Early stopping:** the training keeps a copy of the parameters with the best loss, stops after
  `patience` epochs without a better one, and gives the model the best parameters back.
- **It says what went wrong, and where:** each answer is a status with a sentence, and
  `struct training_error` has the epoch, the example, or the value that the optimizer refused. A
  training in which no epoch had a loss says that too.
- **A failed step moves nothing:** a program can lower the learning rate and run the training again.
- **Your own loop, when you need one:** [`training_steps.h`](include/training_steps.h) has single
  epochs and batches. A loop that asks `training_has_epoch_left()` always ends, also when it looks
  at no status.
- **A training can stop and go on:** a snapshot has the parameters, the best ones, the optimizer,
  the order and the generator. The next epochs are the same, bit for bit.
- **A gradient that can be checked:** `training_average_batch()` gives the mean gradient of a batch
  without a step, so a program can compare it with differences of its loss.
- **No memory after the start:** `training_create()` asks for all of it.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| Ilya Loshchilov and Frank Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (ICLR, 2019), algorithm 2 | the step, with the weight decay apart from the gradient, and four of the five settings to begin with | each step |
| Diederik P. Kingma and Jimmy Ba, [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) (ICLR, 2015), algorithm 1 | the two averages, and their bias correction | each step |
| Ian Goodfellow, Yoshua Bengio and Aaron Courville, [Deep Learning](https://www.deeplearningbook.org/contents/regularization.html) (MIT Press, 2016), section 7.8, algorithm 7.1 | the strict improvement test, the patience count, the best-parameters copy and its restore at the end | `training_run()`, `training_has_epoch_left()`, `training_finish_with_best()` |

What is different:

- **The weight decay is for some blocks:** the list of the model says for each one whether it takes
  it, because a bias isn't decayed the way weights are.
- **A largest number of epochs:** the book stops only on patience. The settings add `max_epochs`.
- **No best parameters before the first epoch:** the book begins with the parameters of the start.
  Here only an epoch counts.
- **Epochs, not steps:** the book calculates the loss after every `n` steps. Here it comes after
  each epoch.
- **A limit for the gradient:** neither paper has one. It is a setting, and `PARAMETER_NO_LIMIT`
  leaves each gradient as it is.

## Requirements

You need a C compiler, such as `gcc` or `clang`. These libraries come first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [4.0.0](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v4.0.0) or later | gives the memory, lets your program replace where it comes from, and tells whether two arrays share memory |
| [libparameter](https://github.com/adrian-tech-enthusiast/libparameter#installation) | [1.0.0](https://github.com/adrian-tech-enthusiast/libparameter/releases/tag/v1.0.0) or later | has the type of the list of parameters, and limits the gradient |
| [libprng](https://github.com/adrian-tech-enthusiast/libprng#installation) | [4.0.0](https://github.com/adrian-tech-enthusiast/libprng/releases/tag/v4.0.0) or later | shuffles the examples |
| [libadamw](https://github.com/adrian-tech-enthusiast/libadamw#installation) | [4.0.0](https://github.com/adrian-tech-enthusiast/libadamw/releases/tag/v4.0.0) or later | takes the steps |

The build also needs this one, which is only a header. `.github/build.sh` fetches it. A program that
uses libtraining doesn't need it:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [2.0.0](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v2.0.0) or later | copies and adds numbers, and answers small questions about them |

Only the tests need [libtest](https://github.com/adrian-tech-enthusiast/libtest), and
`.github/build.sh` fetches it.

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/libtraining/releases).
Install the four libraries above first. These commands then install version 3.0.0:

1. Download the library and its three headers:

   ```bash
   VERSION=v3.0.0
   sudo curl -fL https://github.com/adrian-tech-enthusiast/libtraining/releases/download/$VERSION/libtraining.so.3 -o /usr/local/lib/libtraining.so.3
   sudo ln -sf libtraining.so.3 /usr/local/lib/libtraining.so
   for header in training training_steps training_status_codes; do
     sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/libtraining/$VERSION/include/$header.h -o /usr/local/include/$header.h
   done
   ```

2. Tell the system where the library is. The second command prints the path
   when it is found:

   ```bash
   sudo ldconfig
   ldconfig -p | grep libtraining.so
   ```

To put the library into your program instead, download `libtraining.a` from the same release, and
those of the four libraries that it needs, and link them in this order:

```bash
gcc -o my_program my_program.c libtraining.a libadamw.a libparameter.a libprng.a liballocator.a -lm
```

To build the library yourself, clone the repository, run `.github/build.sh`, and then
`sudo .github/build.sh install`, which writes to `/usr/local`, or to the folder in `PREFIX`. With a
folder of your own, the compiler, the linker and the program that starts have to know it:

```bash
gcc -o my_program my_program.c -I"$PREFIX/include" -L"$PREFIX/lib" -Wl,-rpath,"$PREFIX/lib" -ltraining -ladamw -lparameter -lprng -lallocator -lm
```

## Usage

### Example

It finds the straight line `y = 2x + 1` from four examples. The weight and the bias are two blocks,
because only the weight takes the weight decay. The loss is half the squared error, so the gradient
of one example is the error times `x` for the weight, and the error for the bias.

Each epoch is one batch with all four examples, so their order doesn't matter, and the program keeps
it. The loss on four other examples says which epoch is the best. It swings for many epochs before
it settles, so the training waits for 20 epochs without a better loss before it stops.

```c
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <training.h>

// The line that the training looks for, and the gradient of an example.
struct line {
  double weight;
  double bias;
  double d_weight;
  double d_bias;
};

// Points of y = 2x + 1: four to learn from, and four others to measure the loss.
static const double xs[] = {0.0, 1.0, 2.0, 3.0};
static const double ys[] = {1.0, 3.0, 5.0, 7.0};
static const double held_out_xs[] = {0.5, 1.5, 2.5, 3.5};
static const double held_out_ys[] = {2.0, 4.0, 6.0, 8.0};

static double line_error(const struct line *line, double x, double y) {
  return line->weight * x + line->bias - y;
}

// The forward and the backward pass of one example.
static enum training_answer run_example(size_t example, size_t *loss_count_out, void *context) {
  struct line *line = context;
  double error = line_error(line, xs[example], ys[example]);
  line->d_weight = error * xs[example];
  line->d_bias = error;
  *loss_count_out = 1;
  return TRAINING_ANSWER_ADD;
}

static double compute_loss(void *context) {
  const struct line *line = context;
  double sum = 0.0;
  for (int i = 0; i < 4; i++) {
    double error = line_error(line, held_out_xs[i], held_out_ys[i]);
    sum = sum + 0.5 * error * error;
  }
  return sum / 4.0;
}

int main(void) {
  struct line line = {.weight = 0.0, .bias = 0.0};

  // The list of the model. A library with a model has a function that fills it.
  const struct parameter_block blocks[] = {
    {.name = "weight", .values = &line.weight, .gradient = &line.d_weight, .count = 1, .takes_decay = true},
    {.name = "bias", .values = &line.bias, .gradient = &line.d_bias, .count = 1, .takes_decay = false},
  };
  struct training_settings settings = {
    .optimizer = adamw_default_settings(),
    .gradient_limit = PARAMETER_NO_LIMIT,
    .batch_size = 4,
    .patience = 20,
    .max_epochs = 5000,
  };
  settings.optimizer.learning_rate = 0.05;
  const struct training_examples examples = {
    .count = 4,
    .run_example = run_example,
    .compute_loss = compute_loss,
    .context = &line,
    .keeps_order = true,
  };
  struct training *training = NULL;
  enum training_status status = training_create(blocks, 2, &settings, &examples, &training);
  if (status == TRAINING_OK) {
    status = training_run(training, NULL);
  }
  training_destroy(&training);
  if (status != TRAINING_OK) {
    const char *reason = training_status_text(status);
    fprintf(stderr, "Error: %s\n", reason);
    return EXIT_FAILURE;
  }
  printf("weight: %.6f, bias: %.6f\n", line.weight, line.bias);
  return EXIT_SUCCESS;
}
```

It prints:

```text
weight: 1.998740, bias: 1.001891
```

With smaller batches, the order matters. Then the program starts a generator, such as
`struct prng prng = prng_start(7);`, and writes `.prng = &prng` in place of `.keeps_order = true`.

### Compiling

Save an example as `my_program.c`, and link it with the libraries:

```bash
gcc -o my_program my_program.c -ltraining -ladamw -lparameter -lprng -lallocator -lm
```

## API

[`include/training.h`](include/training.h) has all that a simple program needs:

| Function | What it does |
|---|---|
| `enum training_status training_check_settings(const struct training_settings *settings)` | tells whether a training takes some settings, and if not, why |
| `enum training_status training_create(const struct parameter_block *blocks, size_t block_count, const struct training_settings *settings, const struct training_examples *examples, struct training **training_out)` | makes a training for the parameters of a model. It keeps a copy of the list, of the settings and of the examples |
| `void training_destroy(struct training **training)` | frees a training, and sets your pointer to `NULL`. The parameters stay as they are |
| `enum training_status training_run(struct training *training, struct training_error *error_out)` | runs the epochs until none is left, and ends with the parameters of the best one. `error_out` receives where it stopped, or is `NULL` |
| `struct training_progress training_measure_progress(const struct training *training)` | tells how many epochs there were, which one was the best, and its loss |

[`include/training_steps.h`](include/training_steps.h) is for a program that does more:

| Function | What it does |
|---|---|
| `bool training_has_epoch_left(const struct training *training)` | tells whether another epoch comes |
| `enum training_status training_run_epoch(struct training *training, struct training_error *error_out)` | runs one epoch: all examples, with a step after each batch, and the loss |
| `enum training_status training_finish_with_best(struct training *training)` | gives the model the best parameters back, and ends the training |
| `enum training_status training_run_batch(struct training *training, size_t first, size_t count, struct training_error *error_out)` | takes some examples as one batch, with its step. No epoch is counted |
| `enum training_status training_average_batch(struct training *training, size_t first, size_t count, struct training_error *error_out)` | puts the mean gradient of some examples into the model, and takes no step |
| `enum training_status training_set_learning_rate(struct training *training, double learning_rate)` | changes the learning rate, from the next step on |
| `enum training_status training_take_snapshot(const struct training *training, struct training_snapshot *snapshot)` | copies everything that a training knows into arrays of yours |
| `enum training_status training_restore_snapshot(struct training *training, const struct training_snapshot *snapshot)` | puts a snapshot back |

The settings, which `struct training_settings` has:

| Field | What it is | Limits |
|---|---|---|
| `optimizer` | the settings of AdamW. Begin with `adamw_default_settings()` | those of `adamw_check_settings()` |
| `gradient_limit` | the largest length of the mean gradient of a batch. A longer one is made shorter | above 0, or `PARAMETER_NO_LIMIT` |
| `batch_size` | how many examples a batch has. The last one of an epoch has what is left | at least 1 |
| `patience` | after how many epochs without a better loss the training stops | at least 1, or `TRAINING_NO_LIMIT` |
| `max_epochs` | how many epochs there are at most | at least 1 |

What the program gives in `struct training_examples`:

| Field | What it is |
|---|---|
| `count` | how many examples there are |
| `run_example` | your function for one example. It writes the gradient into the model, tells how many losses the gradient belongs to, and says `TRAINING_ANSWER_ADD`, `TRAINING_ANSWER_LEAVE_OUT` or `TRAINING_ANSWER_STOP` |
| `compute_loss` | your function for the loss after each epoch, on examples that the training doesn't learn from |
| `context` | your own data, which both functions get |
| `prng` | the generator that shuffles the examples |
| `keeps_order` | `true` when the examples keep their order, and there is no generator |

[`include/training_status_codes.h`](include/training_status_codes.h) has every status, and
`training_status_text()`, which gives the sentence for one:

| Status | When |
|---|---|
| `TRAINING_OK` | it is done |
| `TRAINING_BAD_ARGUMENT` | a pointer is `NULL`, a count or a limit is 0, or two arrays share memory |
| `TRAINING_NO_MEMORY` | there isn't enough memory |
| `TRAINING_BAD_OPTIMIZER` | the optimizer doesn't take its settings |
| `TRAINING_BAD_LIST` | the list of the parameters isn't complete, or a block has no gradient |
| `TRAINING_BUSY` | one of your functions called the training that is at work |
| `TRAINING_EXAMPLE_FAILED` | `run_example` said so, or it told no number of losses |
| `TRAINING_NO_EXAMPLE` | your program left every example out |
| `TRAINING_STEP_FAILED` | a parameter or a value of the gradient is outside the limits of `adamw_step()` |
| `TRAINING_NO_BEST_EPOCH` | no epoch had a finite loss, so there are no best parameters |
| `TRAINING_NO_EPOCH_LEFT` | the training has ended, or its last epoch was there |
| `TRAINING_WRONG_FORM`, `TRAINING_NOT_FINITE` | a snapshot is of another training, or its numbers can't be right |

The parameters and their gradients belong to the model, and have to stay where they are as long as
the training is used. Several threads can work at the same time, each with a training and a model of
its own.

## How it is built

Each file of `src/` is one part:

| File | Its part |
|---|---|
| `status_codes.c` | the sentence for each status |
| `setup.c` | the life of a training: its settings, its memory and its end |
| `progress.c` | how far a training is: whether another epoch comes, and which one is the best |
| `batch.c` | one batch: the gradients of its examples, their mean, and the step |
| `epoch.c` | the epochs: their order, their batches and their loss |
| `single_batch.c` | the batches that a program takes itself |
| `snapshot.c` | a training that is stopped, and goes on later |

`state.h` has what a training keeps, and what the files call of each other.

This is the way of `training_run()`:

1. While an epoch is left, it shuffles the examples and takes them in batches.
2. For each example of a batch, it sets the gradient of the model to 0, calls `run_example`, and
   adds the gradient to a sum.
3. It writes the sum, divided by the number of losses, back into the model. libparameter limits it,
   and libadamw takes the step.
4. After the last batch, it calls `compute_loss`. When the loss is the best one so far, it copies
   the parameters.
5. At the end, the model gets that copy back.

An epoch that fails counts as one that isn't better. So a mistake that repeats in each epoch uses up
the patience, and a loop that looks at no status ends.

## Upgrading

[UPGRADING.md](UPGRADING.md) says what a program has to change for each new major version.

## Contributing

Bug reports and pull requests are welcome.

1. Fork the repository, and create a branch for your change.
2. Make the change with a test for it, and run `.github/build.sh`, which builds the library and runs
   the tests.
3. Open a pull request that says what you changed and why.

What you send in comes under Apache-2.0 too, as section 5 of the license says.

## License

[Apache License 2.0](LICENSE), from version 2.3.0 on. You may use, change and pass on the library,
also in a program that is closed or sold. The license, the copyright lines and [NOTICE](NOTICE) have
to stay with it, and a file that you change has to say so. The versions before stay under the GNU
General Public License v3.0.

To credit the library, name it with its author and its address:

> libtraining by Adrián Morelos,
> https://github.com/adrian-tech-enthusiast/libtraining

[CITATION.cff](CITATION.cff) has the same for a program that writes a list of references.

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
