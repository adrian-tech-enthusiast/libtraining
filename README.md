# libtraining

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/libtraining/actions/workflows/unit-tests.yml) |

A C library that trains a model group by group with
[Loshchilov and Hutter (2019)](https://arxiv.org/abs/1711.05101): it sums the
gradients of a batch, divides them, and takes one AdamW step on each group.
A group is a flat array of parameters that stands on its own, such as the
weights of a layer and its bias. The caller owns the model, the data, the
loss and its gradients, the order of the examples and the size of a batch;
the library knows numbers only. Nothing is allocated between
`training_start()` and `training_destroy()`, and the same input gives the
same parameters bit for bit. In development, with no release yet.

## Features

- **One frame for every group:** each group gets its own gradient sum, its
  own one-example gradient buffer and its own AdamW state, cleared, added,
  divided and stepped in the same order, every batch.
- **Refusals with their reason logged:** a group without parameters, a
  second start, a step without a gradient, a gradient asked for but not
  added, a gradient added twice, and a divisor that is 0, negative or not
  finite are all refused, and a refused step changes nothing. Each
  refusal is logged through liblogger, and the return value only says
  that it happened; the logger stays silent until a program asks for
  messages.
- **Repeatable:** groups step in the order they were added and examples are
  summed in the order they come, so two runs over the same input give the
  same bits.
- **Flat arrays:** the parameters stay the caller's, and the library only
  writes into them in `training_step()`.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| Ilya Loshchilov and Frank Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (ICLR, 2019), algorithm 2 | the step, with the weight decay apart from the gradient, and the three constants | `training_step()` |
| Diederik P. Kingma and Jimmy Ba, [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) (ICLR, 2015), algorithm 1 | the two averages, and their bias correction | `training_step()` |

What is different:

- **The weight decay is per group:** `training_add()` chooses for each group
  whether it takes the settings' weight decay or steps with 0, because a
  bias is not decayed the way weights are.
- **The divisor is a `double`:** `training_step()` divides each sum by the
  divisor the caller passes, so a batch size, a weighted mean or any other
  positive finite divisor all work.
- **The sums are the library's:** the caller writes one example's gradient
  into the buffer `training_gradient()` gives, and `training_add_gradients()`
  adds it, so a sum that is not cleared or a gradient used twice is refused
  by the state of the group, not by the caller's memory.

## Requirements

You need a C compiler, such as `gcc` or `clang`. This library comes first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [1.2.0](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v1.2.0) or later | gives the memory, and lets your program replace where it comes from |
| [libadamw](https://github.com/adrian-tech-enthusiast/libadamw#installation) | [2.0.0](https://github.com/adrian-tech-enthusiast/libadamw/releases/tag/v2.0.0) or later | takes one AdamW step on each group |
| [liblogger](https://github.com/adrian-tech-enthusiast/liblogger#installation) | [1.0.0](https://github.com/adrian-tech-enthusiast/liblogger/releases/tag/v1.0.0) or later | logs why a call was refused, through the message interface |

The tests also need libtest and libprng.

## Installation

There is no release yet. To build the library and its tests, clone the
repository and run `.github/build.sh`. To install the built files into a
local prefix, run `.github/build.sh install` with `PREFIX` set to that
folder; it writes the shared and static libraries and the header there.

## Usage

### Example

It trains a straight line, `y = 2x + 1`, on four examples. The weights and
the bias are two groups: the weights take the weight decay and the bias does
not. Each batch is all four examples, and the loss is half the squared
error, so the gradient of one example is the error times `x` for the weight
and the error for the bias:

```c
#include <stdio.h>
#include <stdlib.h>
#include <training.h>

int main(void) {
  const struct training_settings settings = {.learning_rate = 0.05, .weight_decay = 0.01};
  double weight = 0.0;
  double bias = 0.0;
  struct training *training = training_create(&settings);
  if (training == NULL) {
    fprintf(stderr, "Failed to create the training.\n");
    return EXIT_FAILURE;
  }
  int status = training_add(training, &weight, 1, 1);
  status += training_add(training, &bias, 1, 0);
  status += training_start(training);
  if (status != 0) {
    fprintf(stderr, "Failed to set up the training.\n");
    training_destroy(training);
    return EXIT_FAILURE;
  }

  // The four examples: x and the true y = 2x + 1.
  const double xs[] = {0.0, 1.0, 2.0, 3.0};
  const double ys[] = {1.0, 3.0, 5.0, 7.0};
  for (int batch = 0; batch < 2000; batch++) {
    for (int example = 0; example < 4; example++) {
      double prediction = weight * xs[example] + bias;
      double error = prediction - ys[example];
      double *gradient = training_gradient(training, 0);
      if (gradient == NULL) {
        fprintf(stderr, "Failed to get the weight gradient.\n");
        training_destroy(training);
        return EXIT_FAILURE;
      }
      gradient[0] = error * xs[example];
      status = training_add_gradients(training, 0);
      gradient = training_gradient(training, 1);
      if (gradient == NULL) {
        fprintf(stderr, "Failed to get the bias gradient.\n");
        training_destroy(training);
        return EXIT_FAILURE;
      }
      gradient[0] = error;
      status += training_add_gradients(training, 1);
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
  }
  printf("weight: %.6f, bias: %.6f\n", weight, bias);
  training_destroy(training);
  return EXIT_SUCCESS;
}
```

It prints:

```text
weight: 1.993931, bias: 1.009122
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
| `int training_add(struct training *training, double *parameters, int parameter_count, int use_weight_decay)` | Adds a group of `parameter_count` parameters; 1 means it takes the settings' weight decay, 0 means it steps with 0. |
| `int training_start(struct training *training)` | Completes the list and allocates everything the training needs; after it, no group can be added. |
| `double *training_gradient(struct training *training, int group_index)` | Gives the group's gradient buffer for one example, counted from 0 in the order the groups were added. |
| `int training_add_gradients(struct training *training, int group_index)` | Adds the buffer's gradient to the group's sum. |
| `int training_step(struct training *training, double divisor)` | Divides each sum by `divisor`, takes one AdamW step on each group, and sets the sums to 0. |
| `int training_count_parameters(const struct training *training)` | How many parameters all groups have; 0 for NULL or no groups. |

`struct training_settings` holds `double learning_rate` and `double
weight_decay`, validated at create as in `adamw_state_create()`. The
structure `struct training` is opaque: the library keeps the groups, the
sums, the gradient buffers and the AdamW states, and frees them all in
`training_destroy()`.

## License

[GNU General Public License v3.0](LICENSE).

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
