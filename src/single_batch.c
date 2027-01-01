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
 * @file single_batch.c
 * @brief The batches that a program takes itself, and the learning rate of their steps.
 */

#include <stdbool.h>
#include <stddef.h>
#include <adamw.h>
#include "../include/training.h"
#include "../include/training_steps.h"
#include "state.h"

/**
 * Tell whether a batch can be taken now.
 *
 * @param const struct training *training
 *   The training, or NULL.
 * @param size_t first
 *   The place of its first example.
 * @param size_t count
 *   How many examples it has.
 *
 * @return enum training_status
 *   TRAINING_OK, or why not.
 */
static enum training_status check_batch(const struct training *training, size_t first, size_t count) {
  enum training_status status = training_internal_check_turn(training);
  if (status != TRAINING_OK) {
    return status;
  }
  size_t example_count = training->examples.count;
  if (count == 0 || first >= example_count) {
    return TRAINING_BAD_ARGUMENT;
  }
  return (count <= example_count - first) ? TRAINING_OK : TRAINING_BAD_ARGUMENT;
}

/** {@inheritdoc} */
enum training_status training_average_batch(struct training *training, size_t first, size_t count, struct training_error *error_out) {
  struct training_error error = training_internal_no_error(training);
  enum training_status status = check_batch(training, first, count);
  if (status == TRAINING_OK) {
    training->is_at_work = true;
    status = training_internal_average(training, first, count, &error);
    training->is_at_work = false;
  }
  if (error_out != NULL) {
    *error_out = error;
  }
  return status;
}

/** {@inheritdoc} */
enum training_status training_run_batch(struct training *training, size_t first, size_t count, struct training_error *error_out) {
  struct training_error error = training_internal_no_error(training);
  enum training_status status = training_average_batch(training, first, count, &error);
  if (status == TRAINING_OK) {
    status = training_internal_step(training, &error);
  }
  if (error_out != NULL) {
    *error_out = error;
  }
  return status;
}

/** {@inheritdoc} */
enum training_status training_set_learning_rate(struct training *training, double learning_rate) {
  enum training_status status = training_internal_check_turn(training);
  if (status != TRAINING_OK) {
    return status;
  }
  bool is_taken = (adamw_set_learning_rate(training->optimizer, learning_rate) == ADAMW_OK);
  return is_taken ? TRAINING_OK : TRAINING_BAD_OPTIMIZER;
}
