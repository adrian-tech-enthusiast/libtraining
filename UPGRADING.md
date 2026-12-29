# Upgrading libtraining

What a program has to change for each new major version of libtraining, with the newest first.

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
  the [features](README.md#features) say, and no group has moved. Before version 2.2.0, the groups
  before that one had their step.
- **`training_add_epoch()`** in the middle of a batch: the rest of the batch counted
  for the next epoch. The refused epoch counts as one that isn't better.
- **Gradients and steps after the finish:** they changed the best parameters.

`training_begin_gradient()` gives a buffer with zeros each time. Version 1 gave the
values of the example before, so a program that wrote only a part of them added the
others a second time.
