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
 * @file epoch.c
 * @brief The epochs: their order, their batches and their loss.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <num.h>
#include <prng.h>
#include "../include/training.h"
#include "../include/training_steps.h"
#include "state.h"

/**
 * Go over all examples once, with a step after each batch. A batch without an example has no step.
 *
 * @param struct training *training
 *   The training.
 * @param struct training_error *error
 *   Receives where it stopped.
 *
 * @return enum training_status
 *   TRAINING_OK, or what failed. TRAINING_NO_EXAMPLE when there was no step at all.
 */
static enum training_status run_batches(struct training *training, struct training_error *error) {
  size_t example_count = training->examples.count;
  enum training_status epoch_status = TRAINING_NO_EXAMPLE;
  size_t first = 0;
  while (first < example_count) {
    size_t count = num_smaller_size(training->settings.batch_size, example_count - first);
    enum training_status status = training_internal_average(training, first, count, error);
    if (status == TRAINING_OK) {
      status = training_internal_step(training, error);
      epoch_status = status;
    }
    if (status != TRAINING_OK && status != TRAINING_NO_EXAMPLE) {
      return status;
    }
    first += count;
  }
  return epoch_status;
}

/**
 * Run one epoch, and count it.
 *
 * @param struct training *training
 *   The training, which is at work.
 * @param struct training_error *error
 *   Receives where it stopped.
 *
 * @return enum training_status
 *   TRAINING_OK, or what failed.
 */
static enum training_status run_epoch(struct training *training, struct training_error *error) {
  enum training_status status = TRAINING_OK;
  if (!training->examples.keeps_order && prng_shuffle_sizes(training->examples.prng, training->order, training->examples.count) != PRNG_OK) {
    status = TRAINING_BAD_ARGUMENT;
  }
  if (status == TRAINING_OK) {
    status = run_batches(training, error);
  }

  // An epoch that failed counts too, without a loss. So the loop of a program that looks at no
  // status has an end.
  double loss = NAN;
  if (status == TRAINING_OK) {
    loss = training->examples.compute_loss(training->examples.context);
  }
  training_internal_count_epoch(training, loss);
  return status;
}

/** {@inheritdoc} */
enum training_status training_run_epoch(struct training *training, struct training_error *error_out) {
  struct training_error error = training_internal_no_error(training);
  enum training_status status = training_internal_check_turn(training);
  if (status == TRAINING_OK && !training_has_epoch_left(training)) {
    status = TRAINING_NO_EPOCH_LEFT;
  }
  if (status == TRAINING_OK) {
    training->is_at_work = true;
    status = run_epoch(training, &error);
    training->is_at_work = false;
  }
  if (error_out != NULL) {
    *error_out = error;
  }
  return status;
}

/** {@inheritdoc} */
enum training_status training_run(struct training *training, struct training_error *error_out) {
  struct training_error error = training_internal_no_error(training);
  enum training_status status = training_internal_check_turn(training);
  while (status == TRAINING_OK && training_has_epoch_left(training)) {
    status = training_run_epoch(training, &error);
  }
  if (status == TRAINING_OK) {
    status = training_finish_with_best(training);
  }
  if (error_out != NULL) {
    *error_out = error;
  }
  return status;
}
