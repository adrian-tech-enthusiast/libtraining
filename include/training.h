/*
  +----------------------------------------------------------------------+
  | Copyright 2026 Adrián Morelos                                        |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file training.h
 * @brief Train groups of parameters: take one AdamW step for each batch, stop when
 *   the epochs get no better, and give the best parameters back.
 *
 * A group is a flat array of parameters that stands on its own, such as the
 * weights of a layer or its bias. The caller owns the model, the data, the
 * loss and its gradients, the order of the examples and the size of a batch;
 * the library knows numbers only. The caller writes the gradient of one
 * example into the buffer `training_begin_gradient()` gives, and adds it with
 * `training_add_gradient()`. There are two ways from there:
 *
 * - `training_run()` has the loop over the epochs and their batches. The caller
 *   gives it a function that adds one example, and one that computes the loss on
 *   examples that the training doesn't learn from.
 * - The caller writes the loop: `training_step()` once after the last example of
 *   a batch, and `training_add_epoch()` with the held-out loss after the last
 *   batch of an epoch. `training_goes_on()` says if another epoch comes, and
 *   `training_finish_with_best()` is the end.
 *
 * Both give the same parameters.
 *
 * Every refusal is logged with `logger_log(LOGGER_ERROR, "training", ...)`
 * and returns 1 or NULL, so the reason is the message and the return value
 * only says that it happened. After a refused step, `training_has_failed()` tells
 * whether the training is over. `training_run()` and `training_run_batch()`
 * say what failed, with a value of `enum training_end`. The logger stays silent
 * until a program adds a destination, so a program that never asks for messages
 * sees nothing.
 *
 * The groups are stepped in the order in which they were added, and the
 * examples are summed in the order in which they come, and no function draws
 * a random number or reads a clock, so the same input gives the same
 * parameters bit for bit. Nothing is allocated between `training_start()` and
 * `training_destroy()`.
 *
 * @see https://arxiv.org/abs/1711.05101
 *   Loshchilov, I. and Hutter, F. (2019). Decoupled Weight Decay
 *   Regularization. International Conference on Learning Representations.
 * @see https://arxiv.org/abs/1412.6980
 *   Kingma, D. P. and Ba, J. (2015). Adam: A Method for Stochastic
 *   Optimization. International Conference on Learning Representations.
 * @see https://www.deeplearningbook.org/contents/regularization.html
 *   Goodfellow, I., Bengio, Y. and Courville, A. (2016). Deep Learning.
 *   MIT Press, section 7.8, algorithm 7.1.
 */

#ifndef TRAINING_H
#define TRAINING_H

#include <stddef.h>

/**
 * The settings of one training: the learning rate of every group, the weight
 * decay of each group that takes it, and the two limits of the early stopping:
 * how many epochs without a better loss are allowed, and how many epochs there
 * are at most.
 *
 * `training_create()` copies this value, so the caller keeps its own copy.
 */
struct training_settings {

  /**
   * The learning rate of every AdamW step, set at create: above 0, and at most
   * 1e100, which is `ADAMW_LARGEST_LEARNING_RATE` of libadamw.
   *
   * @var double learning_rate.
   */
  double learning_rate;

  /**
   * The weight decay of every group that takes it, set at create: finite and
   * not negative. A group that does not take the weight decay steps with 0
   * instead, as `training_add_group()` chooses.
   *
   * The learning rate times the weight decay is below 1. A step multiplies a
   * parameter by 1 minus this product: at 1 it would forget the parameter, and
   * above 1 it would turn its sign.
   *
   * @var double weight_decay.
   */
  double weight_decay;

  /**
   * How many epochs without a better held-out loss are allowed before
   * `training_goes_on()` stops the training, set at create: at least 1.
   * It may exceed `max_epochs`, in which case `max_epochs` ends the
   * training first.
   *
   * @var int patience.
   */
  int patience;

  /**
   * How many epochs there are at most, set at create: at least 1.
   *
   * @var int max_epochs.
   */
  int max_epochs;
};

/**
 * One training over a list of groups of parameters.
 *
 * The struct is opaque: callers hold the pointer only. The library keeps the
 * list of groups, one gradient sum and one gradient buffer per group, and one
 * AdamW state per group, and frees them all in `training_destroy()`. The
 * parameters themselves stay the caller's.
 */
struct training;

/**
 * Create a training with no groups.
 *
 * The settings are copied, so the caller may change or free its own copy
 * after the call. The training is not started: groups are added with
 * `training_add_group()`, and `training_start()` allocates everything the training
 * needs.
 *
 * @param const struct training_settings *settings
 *   The learning rate, the weight decay and the early-stopping limits of
 *   the training.
 *
 * @return struct training*
 *   The new training, which `training_destroy()` frees. NULL when `settings`
 *   is NULL, when the learning rate is not finite, is 0 or negative or is above
 *   1e100, when the weight decay is not finite or is negative, when their product
 *   is 1 or above, when `patience` or `max_epochs` is below 1, or when the memory
 *   is missing.
 */
struct training* training_create(const struct training_settings *settings);

/**
 * Free the memory associated to a training.
 *
 * NULL-safe: destroying a NULL pointer does nothing. The groups' parameters
 * stay the caller's and are not freed. The training may be destroyed before
 * or after `training_start()`, and after a failed `training_start()`.
 *
 * @param struct training *training
 *   The training to free; NULL is allowed.
 */
void training_destroy(struct training *training);

/**
 * Add one group of parameters to a training that is not started yet.
 *
 * The parameters stay the caller's. The library keeps the pointer, so the array
 * has to stay in its place until the training is destroyed. The training writes
 * into it only in `training_step()` and in `training_finish_with_best()`. The groups step
 * in the order they were added.
 *
 * Two groups must not share values, because a shared value would be stepped
 * twice.
 *
 * @param struct training *training
 *   The training, not started yet.
 * @param double *parameters
 *   The group's parameters, `parameter_count` values.
 * @param int parameter_count
 *   The number of parameter values in the group; at least 1. The total over
 *   all groups must fit into an `int`.
 * @param int use_weight_decay
 *   1 when the group takes the settings' weight decay, 0 when it steps with a
 *   weight decay of 0. Any other value is refused.
 *
 * @return int
 *   0 on success, 1 when `training` or `parameters` is NULL, when the count
 *   is below 1 or the total would pass `INT_MAX`, when `use_weight_decay` is
 *   neither 0 nor 1, when the training is already started, when the
 *   parameters overlap a group that was added before, or when the memory is
 *   missing. Nothing changes on a refusal.
 */
int training_add_group(struct training *training, double *parameters, int parameter_count, int use_weight_decay);

/**
 * Complete the list of groups and allocate everything the training needs.
 *
 * After this call, no group can be added, and nothing is allocated again
 * until `training_destroy()`. Each group gets one gradient sum, one
 * gradient buffer for one example, one best-parameters array, and one AdamW
 * state with the settings' learning rate and with the settings' weight decay,
 * or 0 for a group that does not take the weight decay.
 *
 * @param struct training *training
 *   The training, not started yet, with at least one group.
 *
 * @return int
 *   0 on success, 1 when `training` is NULL, when the training is already
 *   started, when it has no groups, or when the memory is missing. On a
 *   memory failure, everything this call allocated is freed and the training
 *   is left not started, with its groups kept, so the call may be retried.
 */
int training_start(struct training *training);

/**
 * Begin the gradient of one example for one group, and give the buffer for it.
 *
 * Every value of the buffer is 0, so the caller writes only the others, and then
 * calls `training_add_gradient()` for the group, once. Until then, another begin for
 * this group is refused, and so is `training_step()`: the first gradient would be
 * lost. A caller who has no gradient after all still has the buffer. They fill it
 * with zeros again, and add it.
 *
 * A group that an example doesn't touch gets a gradient of zeros too, because
 * `training_step()` wants the same number of gradients for each group: the caller
 * begins it, and adds it as it is.
 *
 * @param struct training *training
 *   The training, started and not finished.
 * @param int group_index
 *   The group, counted from 0 in the order the groups were added.
 *
 * @return double*
 *   The group's gradient buffer, `parameter_count` values, which stays the
 *   library's. NULL when `training` is NULL, the training is not started, is
 *   already finished or was ended by a failed step, the index is outside the
 *   list, or the group has a gradient that was begun and not added yet. Nothing
 *   changes on a refusal.
 */
double* training_begin_gradient(struct training *training, int group_index);

/**
 * Add one example's gradient of a group to the group's sum.
 *
 * The gradient is the one the caller wrote into the buffer from
 * `training_begin_gradient()` for this group, in the order the examples come. The
 * first example of a batch sets the sum to zero before it is added, so the
 * array of `training_last_step_gradient()` ends here. `training_step()` divides
 * the sum.
 *
 * @param struct training *training
 *   The training, started and not finished.
 * @param int group_index
 *   The group, counted from 0 in the order the groups were added.
 *
 * @return int
 *   0 on success, 1 when `training` is NULL, the training is not started, is
 *   already finished or was ended by a failed step, the index is outside the
 *   list, or the group has no gradient that `training_begin_gradient()` began
 *   and that was not added yet. Nothing changes on a refusal.
 */
int training_add_gradient(struct training *training, int group_index);

/**
 * Divide each group's sum and take one AdamW step on each group.
 *
 * For each group the sum is divided by `divisor` in place. Then `adamw_step()` takes
 * one step on the parameters of each group with it, in the order the groups were
 * added. `training_last_step_gradient()` gives the divided sum until the
 * next batch begins. Every group must have the same number of gradients in the
 * current batch, and at least one.
 *
 * A step is whole, or it doesn't happen: every group is asked with `adamw_can_step()`
 * before the first one steps. The step fails when a value of a divided sum is not a
 * number or is larger than 1e154 in size, or when a parameter is not finite. Then no
 * parameter has moved, and `training_last_step_gradient()` gives NULL for every group.
 * A failed step ends the training: `training_goes_on()` returns 0, `training_has_failed()`
 * returns 1, and gradients, steps and epochs are refused. `training_finish_with_best()`
 * still gives the best parameters back.
 *
 * @param struct training *training
 *   The training, started and not finished.
 * @param double divisor
 *   What each sum is divided by: the batch size, as a double. It must be
 *   finite and positive.
 *
 * @return int
 *   0 on success, 1 when `training` is NULL, the training is not started or is
 *   already finished, `divisor` is not finite or is 0 or negative, a group has
 *   no gradient in the current batch, a group has a gradient that
 *   `training_begin_gradient()` began and that was not added yet, or two groups
 *   have different numbers of gradients. Nothing changes on these refusals, and
 *   the caller can add what is missing and step again. It is also 1 when the step
 *   fails, or when one has failed before.
 *
 * @see https://arxiv.org/abs/1711.05101
 *   Loshchilov and Hutter, 2019, algorithm 2.
 */
int training_step(struct training *training, double divisor);

/**
 * Tell whether a step has failed, which ends a training.
 *
 * `training_step()` returns 1 for two kinds of reasons, and this tells them apart. After a
 * refusal the answer is 0: the caller can complete the batch, and step again. After a
 * failed step it is 1, and it stays 1: no gradient, no step and no epoch comes any more.
 *
 * @param const struct training *training
 *   The training, or NULL.
 *
 * @return int
 *   1 when a step has failed, otherwise 0, including for a NULL training. Nothing is
 *   logged.
 */
int training_has_failed(const struct training *training);

/**
 * Give the gradient that the last step took for one group.
 *
 * It is the sum of the batch, divided by the divisor of `training_step()`,
 * so a program can compare it with finite differences of its loss. The step
 * has changed the parameters already: keep a copy of them before it, because
 * the gradient belongs to the parameters from before the step.
 *
 * @param const struct training *training
 *   The training, started.
 * @param int group_index
 *   The group, counted from 0 in the order the groups were added.
 *
 * @return const double*
 *   The group's `parameter_count` values, which stay the library's and as they
 *   are until the group's next `training_add_gradient()`. NULL when the group
 *   has had no step since its last gradient, or none at all: that is an answer,
 *   and nothing is logged. NULL also when `training` is NULL, the training is not
 *   started, or the index is outside the list, which are refusals.
 */
const double* training_last_step_gradient(const struct training *training, int group_index);

/**
 * Tell whether another epoch comes.
 *
 * The training goes on while it is started, not finished, no step has failed,
 * fewer than `max_epochs` epochs have been counted, and fewer than `patience`
 * epochs since the best loss have been counted.
 *
 * After the last epoch, gradients and steps are still taken. They move the model, but no
 * epoch can keep what they do, and `training_finish_with_best()` takes it back.
 *
 * A loop that asks this before each epoch, and calls `training_add_epoch()` after
 * it, always ends, also when the caller looks at no return value: an epoch that is
 * refused in the middle of a batch counts too.
 *
 * @param const struct training *training
 *   The training.
 *
 * @return int
 *   1 when another epoch comes, otherwise 0, including for a NULL
 *   training. Nothing is logged.
 *
 * @see https://www.deeplearningbook.org/contents/regularization.html
 *   Goodfellow, Bengio and Courville, 2016, section 7.8, algorithm 7.1.
 */
int training_goes_on(const struct training *training);

/**
 * Count one epoch with its held-out loss, and keep the parameters when
 * the loss is the best so far.
 *
 * The caller calls this once per epoch, after the epoch's steps, with
 * the loss on the held-out examples. A loss is the best when it is
 * finite and strictly below every earlier one: an equal loss is not
 * better, and neither is one that is not a number or is infinite, of
 * either sign. A better loss copies every group's parameters into its
 * best-parameters array and resets the count of epochs since the best; any
 * other loss increases that count by one.
 *
 * An epoch in the middle of a batch is refused, because a gradient that waits to be
 * added or stepped would count for the next epoch. So complete the batch first. The
 * refused epoch is counted as one whose loss is not better, and nothing else changes:
 * a loop that makes this mistake each time ends, also when nobody looks at the status.
 *
 * An epoch needs no step. One without any counts like every other, with the
 * parameters as they are: so the first parameters can be the best ones too.
 *
 * @param struct training *training
 *   The training, started and not finished.
 * @param double loss
 *   The epoch's loss on the held-out examples.
 *
 * @return int
 *   0 on success, 1 when `training` is NULL, the training is not
 *   started, is already finished or was ended by a failed step, or no epoch is
 *   left, because `max_epochs` epochs or `patience` epochs since the best loss
 *   have been counted. Nothing changes on these refusals. It is also 1 for an
 *   epoch in the middle of a batch, which is counted. After either of them,
 *   `training_goes_on()` tells whether another epoch comes.
 *
 * @see https://www.deeplearningbook.org/contents/regularization.html
 *   Goodfellow, Bengio and Courville, 2016, section 7.8, algorithm 7.1.
 */
int training_add_epoch(struct training *training, double loss);

/**
 * Give the model the parameters of the best epoch back.
 *
 * Every group's best-parameters array is copied back into the caller's
 * parameters, bit for bit, and the training is marked finished:
 * `training_goes_on()` then returns 0, and gradients, steps and epochs are
 * refused, so the best parameters stay. `training_last_step_gradient()` still
 * gives the gradient of the last step for each group that has no gradient of a
 * later batch.
 *
 * It works in the middle of a batch too: the best parameters come from an epoch that
 * is complete, and the gradients of the batch are lost.
 *
 * A refusal changes nothing. When no epoch was the best, the parameters stay as
 * they are and the training isn't finished, so a later epoch can still become
 * the best. After a failed step no later epoch comes: `training_destroy()` is
 * all that is left then.
 *
 * @param struct training *training
 *   The training, started and not finished.
 *
 * @return int
 *   0 on success, 1 when `training` is NULL, the training is not
 *   started, the training is already finished, or no epoch was the
 *   best.
 *
 * @see https://www.deeplearningbook.org/contents/regularization.html
 *   Goodfellow, Bengio and Courville, 2016, section 7.8, algorithm 7.1.
 */
int training_finish_with_best(struct training *training);

/**
 * How a batch or a whole training ended.
 */
enum training_end {

  /**
   * Everything was done: the batch has had its step, or the parameters are those of the best
   * epoch.
   */
  TRAINING_END_COMPLETE = 0,

  /**
   * The call was refused. No function of the program was called, and nothing changed.
   */
  TRAINING_END_REFUSED = 1,

  /**
   * An example failed: its function said so, or it gave a divisor that is not finite, or is
   * 0 or negative.
   */
  TRAINING_END_EXAMPLE_FAILED = 2,

  /**
   * The step failed, because a gradient or a parameter is outside the limits of
   * `adamw_step()`. No parameter has moved by it, and the training is over.
   */
  TRAINING_END_STEP_FAILED = 3,

  /**
   * The held-out loss of an epoch failed: its function said so, or it left the training in
   * the middle of a batch.
   */
  TRAINING_END_LOSS_FAILED = 4,

  /**
   * Every epoch is over, and none had a finite loss, so there are no best parameters. The
   * parameters stay as the last step left them.
   */
  TRAINING_END_NO_BEST_EPOCH = 5,

  /**
   * `training_step()` refused the batch: the examples left a group without a gradient, with
   * another number of them, or with one that was begun and not added, or their divisors have
   * an infinite sum. The training isn't over, and it stands in the middle of the batch.
   */
  TRAINING_END_STEP_REFUSED = 6,
};

/**
 * Add the gradient of one example to every group.
 *
 * The function of the program calls `training_begin_gradient()` and
 * `training_add_gradient()` once for each group. It must not call another function that
 * changes the training.
 *
 * @param void *context
 *   The program's own data, from the loop.
 * @param size_t example
 *   The example: a value of the loop's `order`.
 * @param double *divisor_out
 *   Receives what this example adds to the divisor of `training_step()`: 1.0 for the mean
 *   over the examples, or how much the example counts. It must be finite and positive, and
 *   it is 0 at the call.
 *
 * @return int
 *   0 on success. Every other value ends the training.
 */
typedef int (*training_example_function)(void *context, size_t example, double *divisor_out);

/**
 * Compute the loss on the held-out examples, with the parameters as they are.
 *
 * @param void *context
 *   The program's own data, from the loop.
 * @param int epoch
 *   How many epochs were counted before this one: 0 for the first one of a training.
 * @param double *loss_out
 *   Receives the loss, as `training_add_epoch()` takes it: a loss that is not a number or is
 *   infinite is never the best. It is not a number at the call.
 *
 * @return int
 *   0 on success. Every other value ends the training.
 */
typedef int (*training_loss_function)(void *context, int epoch, double *loss_out);

/**
 * Put the examples of the next epoch in a new order.
 *
 * @param void *context
 *   The program's own data, from the loop.
 * @param size_t *order
 *   The order of the epoch before, or the program's own one before the first epoch. The new
 *   one goes to the same place.
 * @param size_t example_count
 *   The number of examples.
 */
typedef void (*training_shuffle_function)(void *context, size_t *order, size_t example_count);

/**
 * What `training_run()` and `training_run_batch()` need to know: the examples, how they come,
 * and the program's functions.
 */
struct training_loop {

  /**
   * The number of examples in an epoch, at least 1.
   *
   * @var size_t example_count.
   */
  size_t example_count;

  /**
   * The number of examples in a batch, at least 1. The last batch of an epoch has what is
   * left. `training_run_batch()` doesn't read it.
   *
   * @var size_t batch_size.
   */
  size_t batch_size;

  /**
   * The examples in the order in which they come: `example_count` values, which stay the
   * program's. The program fills them before the first call, for instance with 0, 1, 2 and so
   * on. Only `shuffle` changes them, and each epoch goes on from the order of the one before.
   *
   * The library gives a value to `add_example` and knows nothing else about it. So it can be
   * any number by which the program finds the example.
   *
   * @var size_t *order.
   */
  size_t *order;

  /**
   * Adds the gradient of one example.
   *
   * @var training_example_function add_example.
   */
  training_example_function add_example;

  /**
   * Computes the held-out loss after each epoch. `training_run_batch()` doesn't call it.
   *
   * @var training_loss_function compute_loss.
   */
  training_loss_function compute_loss;

  /**
   * Shuffles the order before each epoch. NULL leaves it as it is. `training_run_batch()`
   * doesn't call it.
   *
   * @var training_shuffle_function shuffle.
   */
  training_shuffle_function shuffle;

  /**
   * The program's own data, which each of its functions gets. It may be NULL.
   *
   * @var void *context.
   */
  void *context;
};

/**
 * Take some of the examples as one batch, with its step.
 *
 * Each example is added by the program's function, in the order of the loop. The step
 * divides by the sum of what the examples gave for the divisor. No epoch is counted, so a
 * program can check the gradient of one batch with it, or write its own loop.
 *
 * When an example fails, the gradients that the batch has so far stay. The training stands in
 * the middle of the batch then: another one would be mixed with it, and is refused. Only when
 * the batch has no gradient yet, another one can follow. A program that gives up ends the
 * training with `training_finish_with_best()`, or with `training_destroy()` when no epoch was
 * the best.
 *
 * @param struct training *training
 *   The training, started and not finished, and not in the middle of a batch.
 * @param const struct training_loop *loop
 *   The examples and the function that adds one.
 * @param size_t first
 *   The place of the batch's first example in the order, counted from 0.
 * @param size_t count
 *   The number of examples in the batch, at least 1.
 *
 * @return enum training_end
 *   `TRAINING_END_COMPLETE` when the step was taken. `TRAINING_END_REFUSED` when `training`
 *   is NULL, is not started, is already finished, was ended by a failed step or has a
 *   gradient that was not stepped yet; when `loop`, its `order` or its `add_example` is NULL,
 *   or it has no example; or when the batch is empty or runs past the last example. Otherwise
 *   what failed.
 */
enum training_end training_run_batch(struct training *training, const struct training_loop *loop, size_t first, size_t count);

/**
 * Run a whole training: the epochs with their batches, until no epoch is left, and then the
 * best parameters.
 *
 * Before each epoch, `shuffle` puts the examples in a new order. The epoch takes them in
 * batches, each with its step, as `training_run_batch()` does. Then `training_add_epoch()`
 * counts the epoch with the loss of `compute_loss`. When `training_goes_on()` says that no
 * epoch is left, `training_finish_with_best()` ends the training. The same calls written out
 * by hand give the same parameters bit for bit.
 *
 * A training that has counted epochs before goes on behind them. When something fails, the
 * parameters are those of the last step, and `training_finish_with_best()` still gives the
 * best ones back, if an epoch was the best.
 *
 * @param struct training *training
 *   The training, started and not finished, and not in the middle of a batch.
 * @param const struct training_loop *loop
 *   The examples, the size of a batch, and the program's functions.
 *
 * @return enum training_end
 *   `TRAINING_END_COMPLETE` when the parameters are those of the best epoch.
 *   `TRAINING_END_REFUSED` for the reasons of `training_run_batch()`, and when `compute_loss`
 *   is NULL or the batch size is 0. Otherwise what failed.
 *
 * @see https://www.deeplearningbook.org/contents/regularization.html
 *   Goodfellow, Bengio and Courville, 2016, section 7.8, algorithm 7.1.
 */
enum training_end training_run(struct training *training, const struct training_loop *loop);

/**
 * Give the number of parameters of all groups of a training.
 *
 * @param const struct training *training
 *   The training, started or not.
 *
 * @return int
 *   The sum of the groups' counts, or 0 for a NULL training or a training
 *   with no groups. Nothing is logged.
 */
int training_count_parameters(const struct training *training);

#endif // TRAINING_H
