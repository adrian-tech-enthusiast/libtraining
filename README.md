# libtraining

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/libtraining/actions/workflows/unit-tests.yml) |

A C library that trains a model group by group with [Loshchilov and Hutter
(2019)](https://arxiv.org/abs/1711.05101): it sums the gradients of a batch, divides them, and takes
one AdamW step on each group. It also keeps the parameters of the best epoch on held-out examples
and stops when no epoch has improved for a while, as in algorithm 7.1 of [Goodfellow, Bengio and
Courville (2016)](https://www.deeplearningbook.org/contents/regularization.html), section 7.8. A
group is a flat array of parameters that stands on its own, such as the weights of a layer or its
bias. The caller owns the model, the data, the loss and its gradients, the order of the examples and
the size of a batch; the library knows numbers only. Nothing is allocated between `training_start()`
and `training_destroy()`, and the same input gives the same parameters bit for bit.

## Features

- **Groups that don't touch each other:** each group has its own gradient sum,
  its own buffer for the gradient of one example, and its own AdamW state.
- **A wrong call is refused, with its reason:** two groups that share a
  parameter, a step while a group has fewer gradients than another one, a
  gradient that is added twice or never, an epoch in the middle of a batch, a
  step after the finish, and more. The return value says that the call was
  refused, and the reason goes to liblogger, which stays silent until your
  program asks for messages.
- **A failed step ends the training:** when a gradient isn't a number, or is too
  large for a step, `training_goes_on()` says no from then on. So your loop ends,
  and `training_finish_with_best()` still brings the best parameters back.
- **Your loop always ends:** an epoch that is refused in the middle of a batch
  counts as one that isn't better. So a mistake that repeats in each epoch uses
  up the patience, also when your program looks at no return value.
- **Repeatable:** groups step in the order they were added and examples are
  summed in the order they come, so two runs over the same input give the
  same bits.
- **Early stopping:** `training_add_epoch()` counts each epoch with its
  loss on held-out examples and keeps a copy of the parameters when the
  loss is the best so far, `training_goes_on()` stops after `patience`
  epochs without a better loss or after `max_epochs` epochs, and
  `training_finish_with_best()` then gives the model the best parameters back.
- **A gradient that can be checked:** `training_last_step_gradient()` gives the
  gradient that the last step took, the divided sum of its batch, so a
  program can compare it with finite differences of its loss.
- **Flat arrays:** the parameters stay the caller's, and the library only
  writes into them in `training_step()` and in `training_finish_with_best()`.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| Ilya Loshchilov and Frank Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (ICLR, 2019), algorithm 2 | the step, with the weight decay apart from the gradient, and the three constants | `training_step()` |
| Diederik P. Kingma and Jimmy Ba, [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) (ICLR, 2015), algorithm 1 | the two averages, and their bias correction | `training_step()` |
| Ian Goodfellow, Yoshua Bengio and Aaron Courville, [Deep Learning](https://www.deeplearningbook.org/contents/regularization.html) (MIT Press, 2016), section 7.8, algorithm 7.1 | the strict improvement test, the patience count, the best-parameters copy and its restore at the end | `training_add_epoch()`, `training_goes_on()`, `training_finish_with_best()` |

What is different:

- **The weight decay is per group:** `training_add_group()` chooses for each
  group whether it takes the settings' weight decay or steps with 0, because a
  bias is not decayed the way weights are.
- **The divisor is a `double`:** `training_step()` divides each sum by the
  divisor the caller passes, so a batch size, a weighted mean or any other
  positive finite divisor all work.
- **The sums are the library's:** the caller writes one example's gradient
  into the buffer `training_begin_gradient()` gives, which is 0 everywhere, and
  `training_add_gradient()` adds it. The library knows which gradients were
  added, so it refuses one that is added twice.
- **A maximum number of epochs:** the book stops only on patience; the
  settings add `max_epochs`, which ends the training first when it is
  reached sooner.
- **No best parameters before the first epoch:** the book starts from the
  initial parameters; here only an epoch counts, and a finish with no best
  epoch is refused and leaves the parameters as they are.
- **The restore is a separate call:** the book returns the best parameters
  when its loop ends; here the loop ends on `training_goes_on()`, and
  `training_finish_with_best()` then copies them back.
- **Epochs, not steps:** the book evaluates every `n` steps; here the
  caller calls `training_add_epoch()` once per epoch, after the epoch's
  batches, so one epoch is the unit.

## Requirements

You need a C compiler, such as `gcc` or `clang`. These libraries come first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [3.1.0](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v3.1.0) or later | gives the memory, and lets your program replace where it comes from |
| [libadamw](https://github.com/adrian-tech-enthusiast/libadamw#installation) | [3.0.2](https://github.com/adrian-tech-enthusiast/libadamw/releases/tag/v3.0.2) or later | takes one AdamW step on each group |
| [liblogger](https://github.com/adrian-tech-enthusiast/liblogger#installation) | [2.0.1](https://github.com/adrian-tech-enthusiast/liblogger/releases/tag/v2.0.1) or later | logs why a call was refused, through the message interface |

The build also needs this one, which is only a header. `.github/build.sh` fetches it. A program that
uses libtraining doesn't need it:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [1.0.0](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v1.0.0) or later | answers small questions about numbers |

The tests also need libtest and libprng.

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/libtraining/releases).
Install the three libraries above first. These commands then install
version 2.0.2:

1. Download the library and its header:

   ```bash
   VERSION=v2.0.2
   sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/libtraining/$VERSION/include/training.h -o /usr/local/include/training.h
   sudo curl -fL https://github.com/adrian-tech-enthusiast/libtraining/releases/download/$VERSION/libtraining.so -o /usr/local/lib/libtraining.so
   ```

2. Tell the system where the library is. The second command prints the path
   when it is found:

   ```bash
   sudo ldconfig
   ldconfig -p | grep libtraining.so
   ```

To put the library into your program instead, download `libtraining.a` from the
same release, and link it as shown under [Compiling](#compiling). To build the
library yourself, clone the repository, run `.github/build.sh`, and then
`sudo .github/build.sh install`, which writes to `/usr/local`, or to the
folder in `PREFIX`.

## Usage

### Example

It finds the straight line `y = 2x + 1` from four examples. The weight and the
bias are two groups, because only the weight takes the weight decay. The loss is
half the squared error, so the gradient of one example is the error times `x` for
the weight, and the error for the bias.

Each epoch is one batch with all four examples. The loss on four other examples
says which epoch is the best. It swings for many epochs before it settles, so the
training waits for 20 epochs without a better loss before it stops.

```c
#include <stdio.h>
#include <stdlib.h>
#include <training.h>

// The line that the training looks for.
struct line {
  double weight;
  double bias;
};

// Points of y = 2x + 1: four to learn from, and four others to measure the loss.
static const double xs[] = {0.0, 1.0, 2.0, 3.0};
static const double ys[] = {1.0, 3.0, 5.0, 7.0};
static const double held_out_xs[] = {0.5, 1.5, 2.5, 3.5};
static const double held_out_ys[] = {2.0, 4.0, 6.0, 8.0};

static double line_error(const struct line *line, double x, double y) {
  return line->weight * x + line->bias - y;
}

// Add one example's gradient to a group with one parameter.
static int add_gradient(struct training *training, int group_index, double value) {
  double *gradient = training_begin_gradient(training, group_index);
  if (gradient == NULL) {
    return 1;
  }
  gradient[0] = value;
  return training_add_gradient(training, group_index);
}

static int train_one_epoch(struct training *training, const struct line *line) {
  int status = 0;
  for (int i = 0; i < 4; i++) {
    double error = line_error(line, xs[i], ys[i]);
    status += add_gradient(training, 0, error * xs[i]);
    status += add_gradient(training, 1, error);
  }
  if (status != 0) {
    return 1;
  }
  return training_step(training, 4.0);
}

static double held_out_loss(const struct line *line) {
  double sum = 0.0;
  for (int i = 0; i < 4; i++) {
    double error = line_error(line, held_out_xs[i], held_out_ys[i]);
    sum = sum + 0.5 * error * error;
  }
  return sum / 4.0;
}

static int train(struct training *training, struct line *line) {
  int status = training_add_group(training, &line->weight, 1, 1);
  status += training_add_group(training, &line->bias, 1, 0);
  status += training_start(training);
  while (status == 0 && training_goes_on(training) != 0) {
    status += train_one_epoch(training, line);
    double loss = held_out_loss(line);
    status += training_add_epoch(training, loss);
  }
  status += training_finish_with_best(training);
  return status;
}

int main(void) {
  const struct training_settings settings = {
    .learning_rate = 0.05,
    .weight_decay = 0.01,
    .patience = 20,
    .max_epochs = 5000
  };
  struct line line = {.weight = 0.0, .bias = 0.0};
  struct training *training = training_create(&settings);
  int status = train(training, &line);
  training_destroy(training);
  if (status != 0) {
    fprintf(stderr, "The training failed.\n");
    return EXIT_FAILURE;
  }
  printf("weight: %.6f, bias: %.6f\n", line.weight, line.bias);
  return EXIT_SUCCESS;
}
```

`main()` doesn't ask whether `training_create()` gave a training: every other call
refuses NULL, so `train()` fails then.

It prints:

```text
weight: 1.998740, bias: 1.001891
```

### Compiling

Save an example as `my_program.c`, and link it with the libraries:

```bash
gcc -o my_program my_program.c -ltraining -ladamw -lallocator -llogger -lm
```

With the static library, its file comes before the libraries that it needs:

```bash
gcc -o my_program my_program.c libtraining.a -ladamw -lallocator -llogger -lm
```

## API

Each function is described in [`include/training.h`](include/training.h).

| Function | What it does |
|---|---|
| `struct training* training_create(const struct training_settings *settings)` | Creates a training with no groups, copying the settings; NULL for bad settings or when the memory is missing. |
| `void training_destroy(struct training *training)` | Frees the training; NULL does nothing. The parameters stay the caller's. |
| `int training_add_group(struct training *training, double *parameters, int parameter_count, int use_weight_decay)` | Adds a group of `parameter_count` parameters; 1 means it takes the settings' weight decay, 0 means it steps with 0. |
| `int training_start(struct training *training)` | Completes the list and allocates everything the training needs; after it, no group can be added. |
| `double* training_begin_gradient(struct training *training, int group_index)` | Begins the gradient of one example for the group, counted from 0 in the order the groups were added, and gives the buffer to write it into. Every value of it is 0, so you write only the others. NULL while the group's last gradient isn't added yet. |
| `int training_add_gradient(struct training *training, int group_index)` | Adds the gradient that was begun to the group's sum. |
| `int training_step(struct training *training, double divisor)` | Divides each sum by `divisor`, and takes one AdamW step on each group. Every group needs the same number of gradients. The next batch starts at 0. A step that fails, because `adamw_step()` refuses a gradient or a parameter, ends the training. |
| `const double* training_last_step_gradient(const struct training *training, int group_index)` | Gives the gradient that the last step took for the group, until the next batch begins; NULL without one. |
| `int training_goes_on(const struct training *training)` | Whether another epoch comes: 1 from the start on, and 0 once there were `max_epochs` epochs, or `patience` epochs without a better loss, or a failed step, or the finish. |
| `int training_add_epoch(struct training *training, double loss)` | Counts one epoch with its held-out loss and keeps a copy of the parameters when the loss is strictly below every earlier one; 0 on success, 1 on a refusal. In the middle of a batch it is refused, and counts as an epoch that isn't better. An epoch without a step is counted like every other. |
| `int training_finish_with_best(struct training *training)` | Gives the model the best epoch's parameters back, bit for bit, and ends the training: gradients, steps and epochs are refused then; 0 on success, 1 when no epoch was the best or the call is refused. |
| `int training_count_parameters(const struct training *training)` | How many parameters all groups have; 0 for NULL or no groups. |

`struct training_settings` has four fields: `learning_rate`, above 0 and at most
1e100; `weight_decay`, 0 or more, and below 1 when it is multiplied by the
learning rate; `patience` and `max_epochs`, each at least 1. `struct training` is
opaque:
the library keeps the groups, the sums, the gradient buffers and the AdamW
states, and frees them all in `training_destroy()`.

## How it is built

Each file of `src/` is one part, and each one calls only those above it:

| File | What it does |
|---|---|
| `refusal.c` | logs why a call is refused |
| `arguments.c` | looks at what a caller gives: the settings, a group, the divisor of a step |
| `group.c` | has one group: its memory, the sum of its gradients, its step and its best parameters |
| `state.c` | knows which calls a training allows now |
| `setup.c` | makes a training: creates it, adds its groups, starts it and frees it |
| `batch.c` | takes the gradients of a batch, and its step |
| `epoch.c` | counts the epochs, says when to stop, and brings the best parameters back |

So `training_step()` in `batch.c` asks `state.c` if the training still takes a step, and
`arguments.c` if the divisor is a right one. It looks itself if each group has the same number of
gradients, and if none is waiting. Then `group.c` divides the sum of each group and lets libadamw
take the step. When one of the answers is no, `refusal.c` logs why, and the call returns 1.

## From version 1 to version 2

A training whose calls were all right gives the same bits as before. Five
functions have a new name, and the compiler finds each place:

| Version 1 | Version 2 |
|---|---|
| `training_add()` | `training_add_group()` |
| `training_gradient()` | `training_begin_gradient()` |
| `training_add_gradients()` | `training_add_gradient()` |
| `training_step_gradient()` | `training_last_step_gradient()` |
| `training_finish()` | `training_finish_with_best()` |

These calls succeeded in version 1 and gave a wrong result. Version 2 refuses
them, so look at the return values:

- **`training_create()`** when the learning rate times the weight decay is 1 or
  above: each step forgot the parameters, or turned their sign. A learning rate
  above 1e100 is refused too, because a parameter could become infinite.
- **`training_add_group()`** when the group shares a parameter with another one: it
  took two steps each time.
- **`training_begin_gradient()`** when the group's last gradient isn't added yet: that
  one was lost. If you don't want it, fill its buffer with zeros, and add it.
- **`training_step()`** when two groups have different numbers of gradients: one of
  them was divided by the wrong number. A group that an example doesn't touch gets
  a gradient of zeros.
- **`training_step()`** when a gradient isn't a number, or is larger than 1e154 in
  size: the parameters became NaN, or never moved again. The training ends now, as
  the features above say. The groups before that one have had their step.
- **`training_add_epoch()`** in the middle of a batch: the rest of the batch counted
  for the next epoch. The refused epoch counts as one that isn't better.
- **Gradients and steps after the finish:** they changed the best parameters.

`training_begin_gradient()` gives a buffer with zeros each time. Version 1 gave the
values of the example before, so a program that wrote only a part of them added the
others a second time.

## Contributing

Bug reports and pull requests are welcome.

1. Fork the repository, and create a branch for your change.
2. Make the change with a test for it, and run `.github/build.sh`, which builds the library and runs
   the tests.
3. Open a pull request that says what you changed and why.

## License

[GNU General Public License v3.0](LICENSE).

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
