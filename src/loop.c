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
 * @file loop.c
 * @brief Run a batch, and a whole training: its epochs, their batches, and the best parameters
 *   at the end.
 *
 * It steps, counts and finishes with the functions of training.h, in the order in which a program
 * would call them. Two things it asks state.h itself: whether a batch can begin, and the number
 * of the epoch, which the program's loss gets.
 */

#include <math.h>
#include <stddef.h>
#include <num.h>
#include "../include/training.h"
#include "arguments.h"
#include "state.h"

/**
 * Tell whether a training can begin a batch now, and log why not.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 *
 * @return int
 *   1 when it can, otherwise 0.
 */
static int new_batch_is_allowed(const struct training *training) {
  if (!training_internal_learning_is_allowed(training)) {
    return 0;
  }
  return training_internal_leaving_batch_is_allowed(training);
}

/**
 * Take one example: let the program add its gradient, and add its part to the divisor.
 *
 * @param const struct training_loop *loop
 *   The loop.
 * @param size_t place
 *   The place of the example in the order.
 * @param double *divisor
 *   The divisor of the batch, which grows by the example's part.
 *
 * @return int
 *   0 on success, 1 when the example failed.
 */
static int take_example(const struct training_loop *loop, size_t place, double *divisor) {
  double example_divisor = 0.0;
  if (loop->add_example(loop->context, loop->order[place], &example_divisor) != 0) {
    return 1;
  }
  if (!training_internal_example_divisor_is_valid(example_divisor)) {
    return 1;
  }
  *divisor += example_divisor;
  return 0;
}

/**
 * Add the examples of one batch, and take its step.
 *
 * @param struct training *training
 *   The training, between two batches.
 * @param const struct training_loop *loop
 *   The loop.
 * @param size_t first
 *   The place of the first example in the order.
 * @param size_t count
 *   The number of examples, all of them inside the order.
 *
 * @return enum training_end
 *   `TRAINING_END_COMPLETE`, or what failed.
 */
static enum training_end run_batch(struct training *training, const struct training_loop *loop, size_t first, size_t count) {
  double divisor = 0.0;
  for (size_t place = first; place < first + count; place++) {
    if (take_example(loop, place, &divisor) != 0) {
      return TRAINING_END_EXAMPLE_FAILED;
    }
  }
  if (training_step(training, divisor) == 0) {
    return TRAINING_END_COMPLETE;
  }
  if (training_has_failed(training)) {
    return TRAINING_END_STEP_FAILED;
  }
  return TRAINING_END_STEP_REFUSED;
}

/** {@inheritdoc} */
enum training_end training_run_batch(struct training *training, const struct training_loop *loop, size_t first, size_t count) {
  if (!new_batch_is_allowed(training)) {
    return TRAINING_END_REFUSED;
  }
  if (!training_internal_examples_are_valid(loop)) {
    return TRAINING_END_REFUSED;
  }
  if (!training_internal_batch_is_valid(loop, first, count)) {
    return TRAINING_END_REFUSED;
  }
  return run_batch(training, loop, first, count);
}

/**
 * Take every example once, in batches. The last one has what is left.
 *
 * @param struct training *training
 *   The training, between two batches.
 * @param const struct training_loop *loop
 *   The loop.
 *
 * @return enum training_end
 *   `TRAINING_END_COMPLETE`, or what failed.
 */
static enum training_end run_batches(struct training *training, const struct training_loop *loop) {
  size_t first = 0;
  while (first < loop->example_count) {
    size_t count = num_smaller_size(loop->batch_size, loop->example_count - first);
    enum training_end end = run_batch(training, loop, first, count);
    if (end != TRAINING_END_COMPLETE) {
      return end;
    }
    first += count;
  }
  return TRAINING_END_COMPLETE;
}

/**
 * Let the program compute the loss of an epoch, and count the epoch with it.
 *
 * @param struct training *training
 *   The training, with an epoch left.
 * @param const struct training_loop *loop
 *   The loop.
 *
 * @return enum training_end
 *   `TRAINING_END_COMPLETE`, or that the loss failed.
 */
static enum training_end count_epoch(struct training *training, const struct training_loop *loop) {
  double loss = NAN;
  if (loop->compute_loss(loop->context, training->epoch_count, &loss) != 0) {
    return TRAINING_END_LOSS_FAILED;
  }

  // The epoch is refused when the function has begun a gradient, or has ended the training.
  if (training_add_epoch(training, loss) != 0) {
    return TRAINING_END_LOSS_FAILED;
  }
  return TRAINING_END_COMPLETE;
}

/**
 * Run one epoch: a new order, every batch, and the loss.
 *
 * @param struct training *training
 *   The training, with an epoch left.
 * @param const struct training_loop *loop
 *   The loop.
 *
 * @return enum training_end
 *   `TRAINING_END_COMPLETE`, or what failed.
 */
static enum training_end run_epoch(struct training *training, const struct training_loop *loop) {
  if (loop->shuffle != NULL) {
    loop->shuffle(loop->context, loop->order, loop->example_count);
  }
  enum training_end end = run_batches(training, loop);
  if (end != TRAINING_END_COMPLETE) {
    return end;
  }
  return count_epoch(training, loop);
}

/** {@inheritdoc} */
enum training_end training_run(struct training *training, const struct training_loop *loop) {
  if (!new_batch_is_allowed(training)) {
    return TRAINING_END_REFUSED;
  }
  if (!training_internal_loop_is_valid(loop)) {
    return TRAINING_END_REFUSED;
  }
  while (training_goes_on(training) != 0) {
    enum training_end end = run_epoch(training, loop);
    if (end != TRAINING_END_COMPLETE) {
      return end;
    }
  }
  if (training_finish_with_best(training) != 0) {
    return TRAINING_END_NO_BEST_EPOCH;
  }
  return TRAINING_END_COMPLETE;
}
