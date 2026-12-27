# libtraining

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/libtraining/actions/workflows/unit-tests.yml) |

A C library that trains a model group by group with
[Loshchilov and Hutter (2019)](https://arxiv.org/abs/1711.05101): it sums the
gradients of a batch, divides them, and takes one AdamW step on each group.
It also keeps the parameters of the best epoch on held-out examples and
stops when no epoch has improved for a while, as in algorithm 7.1 of
[Goodfellow, Bengio and Courville (2016)](https://www.deeplearningbook.org/contents/regularization.html),
section 7.8.
A group is a flat array of parameters that stands on its own, such as the
weights of a layer or its bias. The caller owns the model, the data, the
loss and its gradients, the order of the examples and the size of a batch;
the library knows numbers only. Nothing is allocated between
`training_start()` and `training_destroy()`, and the same input gives the
same parameters bit for bit.

## Features

- **One frame for every group:** each group gets its own gradient sum, its
  own one-example gradient buffer and its own AdamW state, cleared, added,
  divided and stepped in the same order, every batch.
- **Refusals with their reason logged:** a group without parameters, a
  second start, a step without a gradient, a gradient begun but not added, a
  gradient added twice, a gradient that is not finite, an epoch whose last
  batch was not stepped, a divisor that is 0, negative or not finite, and a
  step after the finish are all refused. Each refusal is logged through
  liblogger, and the return value only says that it happened; the logger
  stays silent until a program asks for messages.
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
  into the buffer `training_begin_gradient()` gives, and
  `training_add_gradient()` adds it, so a sum that is not cleared or a gradient used twice is refused
  by the state of the group, not by the caller's memory.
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
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [1.4.1](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v1.4.1) or later | gives the memory, and lets your program replace where it comes from |
| [libadamw](https://github.com/adrian-tech-enthusiast/libadamw#installation) | [2.0.1](https://github.com/adrian-tech-enthusiast/libadamw/releases/tag/v2.0.1) or later | takes one AdamW step on each group |
| [liblogger](https://github.com/adrian-tech-enthusiast/liblogger#installation) | [1.0.1](https://github.com/adrian-tech-enthusiast/liblogger/releases/tag/v1.0.1) or later | logs why a call was refused, through the message interface |

The tests also need libtest and libprng.

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/libtraining/releases).
Install the three libraries above first. These commands then install
version 1.1.0:

1. Download the library and its header:

   ```bash
   VERSION=v1.1.0
   sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/libtraining/$VERSION/include/training.h -o /usr/local/include/training.h
   sudo curl -fL https://github.com/adrian-tech-enthusiast/libtraining/releases/download/$VERSION/libtraining.so -o /usr/local/lib/libtraining.so
   ```

2. Tell the system where the library is. The second command prints the path
   when it is found:

   ```bash
   sudo ldconfig
   ldconfig -p | grep libtraining.so
   ```

To put the library into your program instead, link `libtraining.a` from the
same release, and the three other libraries after it. To build the library
yourself, clone the repository, run `.github/build.sh`, and then
`sudo .github/build.sh install`, which writes to `/usr/local`, or to the
folder in `PREFIX`.

## Usage

### Example

It trains a straight line, `y = 2x + 1`, on four examples. The weights and
the bias are two groups: the weights take the weight decay and the bias does
not. Each batch is all four examples, and the loss is half the squared
error, so the gradient of one example is the error times `x` for the weight
and the error for the bias. Each epoch is one batch, the loss on the
held-out examples is counted with `training_add_epoch()`, and the loop
ends on `training_goes_on()`, after which `training_finish_with_best()` restores
the best epoch's parameters. The patience is 50 because the held-out
loss swings for many epochs before it settles near the line, so a
smaller patience would stop on a swing far from it:

```c
#include <stdio.h>
#include <stdlib.h>
#include <training.h>

int main(void) {
  const struct training_settings settings = {.learning_rate = 0.05, .weight_decay = 0.01, .patience = 50, .max_epochs = 5000};
  double weight = 0.0;
  double bias = 0.0;
  struct training *training = training_create(&settings);
  if (training == NULL) {
    fprintf(stderr, "Failed to create the training.\n");
    return EXIT_FAILURE;
  }
  int status = training_add_group(training, &weight, 1, 1);
  status += training_add_group(training, &bias, 1, 0);
  status += training_start(training);
  if (status != 0) {
    fprintf(stderr, "Failed to set up the training.\n");
    training_destroy(training);
    return EXIT_FAILURE;
  }

  // The four examples: x and the true y = 2x + 1.
  const double xs[] = {0.0, 1.0, 2.0, 3.0};
  const double ys[] = {1.0, 3.0, 5.0, 7.0};
  // The held-out examples: the model never learns from them.
  const double held_out_xs[] = {0.5, 1.5, 2.5, 3.5};
  const double held_out_ys[] = {2.0, 4.0, 6.0, 8.0};
  while (training_goes_on(training) != 0) {
    // One epoch: one batch over all four examples.
    for (int example = 0; example < 4; example++) {
      double prediction = weight * xs[example] + bias;
      double error = prediction - ys[example];
      double *gradient = training_begin_gradient(training, 0);
      if (gradient == NULL) {
        fprintf(stderr, "Failed to get the weight gradient.\n");
        training_destroy(training);
        return EXIT_FAILURE;
      }
      gradient[0] = error * xs[example];
      status = training_add_gradient(training, 0);
      gradient = training_begin_gradient(training, 1);
      if (gradient == NULL) {
        fprintf(stderr, "Failed to get the bias gradient.\n");
        training_destroy(training);
        return EXIT_FAILURE;
      }
      gradient[0] = error;
      status += training_add_gradient(training, 1);
      if (status != 0) {
        fprintf(stderr, "Failed to add a gradient.\n");
        training_destroy(training);
        return EXIT_FAILURE;
      }
    }
    status = training_step(training, 4.0);
    if (status != 0) {
      fprintf(stderr, "Failed to step the training.\n");
      training_destroy(training);
      return EXIT_FAILURE;
    }
    // The loss on the held-out examples: half the squared error, averaged.
    double held_out_loss = 0.0;
    for (int held_out = 0; held_out < 4; held_out++) {
      double held_out_prediction = weight * held_out_xs[held_out] + bias;
      double held_out_error = held_out_prediction - held_out_ys[held_out];
      held_out_loss = held_out_loss + 0.5 * held_out_error * held_out_error;
    }
    held_out_loss = held_out_loss / 4.0;
    status = training_add_epoch(training, held_out_loss);
    if (status != 0) {
      fprintf(stderr, "Failed to count the epoch.\n");
      training_destroy(training);
      return EXIT_FAILURE;
    }
  }
  status = training_finish_with_best(training);
  if (status != 0) {
    fprintf(stderr, "Failed to finish the training.\n");
    training_destroy(training);
    return EXIT_FAILURE;
  }
  printf("weight: %.6f, bias: %.6f\n", weight, bias);
  training_destroy(training);
  return EXIT_SUCCESS;
}
```

It prints:

```text
weight: 1.998740, bias: 1.001891
```

### Compiling

Save an example as `my_program.c`, and link it with the libraries:

```bash
gcc -o my_program my_program.c -ltraining -ladamw -lallocator -llogger -lm
```

## API

Each function is described in [`include/training.h`](include/training.h).

| Function | What it does |
|---|---|
| `struct training *training_create(const struct training_settings *settings)` | Creates a training with no groups, copying the settings; NULL for bad settings or when the memory is missing. |
| `void training_destroy(struct training *training)` | Frees the training; NULL does nothing. The parameters stay the caller's. |
| `int training_add_group(struct training *training, double *parameters, int parameter_count, int use_weight_decay)` | Adds a group of `parameter_count` parameters; 1 means it takes the settings' weight decay, 0 means it steps with 0. |
| `int training_start(struct training *training)` | Completes the list and allocates everything the training needs; after it, no group can be added. |
| `double *training_begin_gradient(struct training *training, int group_index)` | Begins the gradient of one example for the group, counted from 0 in the order the groups were added, and gives the buffer to write it into. |
| `int training_add_gradient(struct training *training, int group_index)` | Adds the gradient that was begun to the group's sum. |
| `int training_step(struct training *training, double divisor)` | Divides each sum by `divisor`, and takes one AdamW step on each group. The next batch starts at 0. |
| `const double *training_last_step_gradient(const struct training *training, int group_index)` | Gives the gradient that the last step took for the group, until the next batch begins; NULL without one. |
| `int training_goes_on(const struct training *training)` | Whether another epoch comes: 1 while the training is started, not finished, fewer than `max_epochs` epochs have been counted and fewer than `patience` epochs since the best loss have been counted, otherwise 0. |
| `int training_add_epoch(struct training *training, double loss)` | Counts one epoch with its held-out loss and keeps a copy of the parameters when the loss is strictly below every earlier one; 0 on success, 1 on a refusal. |
| `int training_finish_with_best(struct training *training)` | Gives the model the best epoch's parameters back, bit for bit, and ends the training: gradients, steps and epochs are refused then; 0 on success, 1 when no epoch was the best or the call is refused. |
| `int training_count_parameters(const struct training *training)` | How many parameters all groups have; 0 for NULL or no groups. |

`struct training_settings` holds `double learning_rate` and `double
weight_decay`, validated at create as in `adamw_state_create()`, and
`int patience` and `int max_epochs`, each at least 1. The
structure `struct training` is opaque: the library keeps the groups, the
sums, the gradient buffers and the AdamW states, and frees them all in
`training_destroy()`.

## License

[GNU General Public License v3.0](LICENSE).

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
