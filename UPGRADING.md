# Upgrading libtraining

What a program has to change for each new major version of libtraining, with the newest first.

## From version 2 to version 3

The compiler reports each call that has to change. A training with the same examples in the same
order gives the same bits as before.

| Version 2 | Version 3 |
|---|---|
| `training_create(&settings)`, `training_add_group()` for each group, and `training_start()` | `training_create(blocks, block_count, &settings, &examples, &training)`, with the list of the model's parameters |
| `learning_rate` and `weight_decay` in the settings | `.optimizer = adamw_default_settings()`, and then `settings.optimizer.learning_rate = 0.05;` |
| `struct training_loop`, and an array with the order | `struct training_examples`, which goes to `training_create()`. The library has the order |
| a function that shuffles | the generator itself: `.prng = &prng`. Or `.keeps_order = true` |
| `add_example(context, example, &divisor)`, with `training_begin_gradient()` and `training_add_gradient()` for each group | `run_example(example, &loss_count, context)`, which writes the gradient into the model. It gives an `enum training_answer` |
| `compute_loss(context, epoch, &loss)` | `compute_loss(context)`, which gives the loss itself. `training_measure_progress()` has the epoch |
| `training_goes_on()` | `training_has_epoch_left()` |
| a loop with `training_step()` and `training_add_epoch()` | a loop with `training_run_epoch()` |
| `training_run_batch(training, &loop, first, count)` | `training_run_batch(training, first, count, &error)` |
| `training_last_step_gradient()` | the gradient stands in the model after `training_run_batch()`, and `training_average_batch()` gives it without a step |
| `training_has_failed()` | the status of the call |
| `training_count_parameters()` | `parameter_count_values()` of libparameter |
| `enum training_end` | `enum training_status` |
| `training_destroy(training);` | `training_destroy(&training);`, which sets `training` to `NULL` |

**Look at these yourself,** because the compiler says nothing:

| What | Version 2 | Version 3 |
|---|---|---|
| a comparison of an answer with 1 | found each refusal | finds only `TRAINING_BAD_ARGUMENT`. Compare with `TRAINING_OK` |
| a failed step | ended the training for good | the training can go on, and the epoch counts as one that isn't better |
| a loss that can't be calculated | stopped the training | is NaN: the epoch is never the best one, and the training goes on |
| the number of losses of an example | was a divisor, and could be 0.5 | is a whole number, at least 1 |
| a learning rate of 0 | was refused | is taken: no parameter moves |
| the reason of a refusal | went to liblogger | is the status, and `struct training_error`. Nothing is logged |
| the gradient in the model | belonged to the program | is set to 0 before each example, and has the mean of the batch afterwards |

Build your program again, also when it calls nothing that has changed: it asks for the file
`libtraining.so.3` then, and one that was built with version 3 never starts with another main
version.

Version 3 needs version 4 of [liballocator](https://github.com/adrian-tech-enthusiast/liballocator),
of [libprng](https://github.com/adrian-tech-enthusiast/libprng) and of
[libadamw](https://github.com/adrian-tech-enthusiast/libadamw), and version 1 of
[libparameter](https://github.com/adrian-tech-enthusiast/libparameter). It doesn't need liblogger
any more.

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
