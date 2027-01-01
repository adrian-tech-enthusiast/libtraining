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
 * @file batch.c
 * @brief One batch: the gradients of its examples, their mean, and the step.
 */

#include <stddef.h>
#include <stdint.h>
#include <adamw.h>
#include <num.h>
#include <parameter.h>
#include "../include/training.h"
#include "state.h"

/**
 * Add the gradient of the model to the sum of the batch.
 *
 * @param const struct training *training
 *   The training.
 */
static void add_gradient(const struct training *training) {
  double *sum = training->gradient_sum;
  for (size_t i = 0; i < training->block_count; i++) {
    const struct parameter_block *block = &training->blocks[i];
    num_add(sum, block->gradient, sum, block->count);
    sum += block->count;
  }
}

/**
 * Write the mean gradient of the batch into the model.
 *
 * @param const struct training *training
 *   The training.
 * @param size_t loss_count
 *   How many losses the sum belongs to, at least 1.
 */
static void write_mean_gradient(const struct training *training, size_t loss_count) {
  const double *sum = training->gradient_sum;
  for (size_t i = 0; i < training->block_count; i++) {
    const struct parameter_block *block = &training->blocks[i];
    num_divide((double)loss_count, sum, block->gradient, block->count);
    sum += block->count;
  }
}

/**
 * Let the program run one example, and add its gradient to the batch.
 *
 * @param const struct training *training
 *   The training.
 * @param size_t example
 *   The example.
 * @param size_t *loss_count
 *   The number of losses of the batch, which grows.
 *
 * @return enum training_status
 *   TRAINING_OK, also for an example that the program left out, or TRAINING_EXAMPLE_FAILED.
 */
static enum training_status take_example(const struct training *training, size_t example, size_t *loss_count) {
  (void)parameter_clear_gradient(training->blocks, training->block_count); // Each block has a gradient, which adamw_create() has checked.
  size_t example_loss_count = 0;
  enum training_answer answer = training->examples.run_example(example, &example_loss_count, training->examples.context);
  if (answer == TRAINING_ANSWER_LEAVE_OUT) {
    return TRAINING_OK;
  }
  if (answer != TRAINING_ANSWER_ADD || example_loss_count == 0) {
    return TRAINING_EXAMPLE_FAILED;
  }
  if (example_loss_count > SIZE_MAX - *loss_count) {
    return TRAINING_EXAMPLE_FAILED;
  }
  add_gradient(training);
  *loss_count += example_loss_count;
  return TRAINING_OK;
}

/** {@inheritdoc} */
enum training_status training_internal_average(struct training *training, size_t first, size_t count, struct training_error *error) {
  num_clear(training->gradient_sum, training->value_count);
  size_t loss_count = 0;
  for (size_t i = 0; i < count; i++) {
    size_t example = training->order[first + i];
    if (take_example(training, example, &loss_count) != TRAINING_OK) {
      error->example = example;
      return TRAINING_EXAMPLE_FAILED;
    }
  }
  if (loss_count == 0) {
    return TRAINING_NO_EXAMPLE;
  }
  write_mean_gradient(training, loss_count);
  return TRAINING_OK;
}

/** {@inheritdoc} */
enum training_status training_internal_step(struct training *training, struct training_error *error) {
  if (training->settings.gradient_limit < PARAMETER_NO_LIMIT) {
    // It refuses only NaN and the infinities, and leaves them. The optimizer says where they are.
    (void)parameter_limit_gradient(training->blocks, training->block_count, training->settings.gradient_limit, NULL);
  }
  enum adamw_status status = adamw_step(training->optimizer, &error->step);
  return (status == ADAMW_OK) ? TRAINING_OK : TRAINING_STEP_FAILED;
}
