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
 * @file progress.c
 * @brief How far a training is: whether a call has its turn, whether another epoch comes, and which
 * epoch is the best one.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <adamw.h>
#include <parameter.h>
#include "../include/training.h"
#include "../include/training_steps.h"
#include "state.h"

/** {@inheritdoc} */
struct training_error training_internal_no_error(const struct training *training) {
  struct adamw_error no_value = {.block = SIZE_MAX, .place = SIZE_MAX, .is_in_gradient = false, .value = NAN};
  size_t epoch = (training == NULL) ? SIZE_MAX : training->progress.epoch_count;
  return (struct training_error){.epoch = epoch, .example = SIZE_MAX, .step = no_value};
}

/** {@inheritdoc} */
enum training_status training_internal_check_turn(const struct training *training) {
  if (training == NULL) {
    return TRAINING_BAD_ARGUMENT;
  }
  if (training->is_at_work) {
    return TRAINING_BUSY;
  }
  return training->has_ended ? TRAINING_NO_EPOCH_LEFT : TRAINING_OK;
}

/** {@inheritdoc} */
struct training_progress training_measure_progress(const struct training *training) {
  if (training == NULL) {
    return (struct training_progress){.epoch_count = 0, .best_epoch = SIZE_MAX, .best_loss = NAN};
  }
  return training->progress;
}

/**
 * Count the epochs since the best one. Without a best one, that is all of them.
 *
 * @param const struct training_progress *progress
 *   The progress.
 *
 * @return size_t
 *   The number.
 */
static size_t count_epochs_since_best(const struct training_progress *progress) {
  if (progress->best_epoch == SIZE_MAX) {
    return progress->epoch_count;
  }
  return progress->epoch_count - progress->best_epoch - 1;
}

/** {@inheritdoc} */
bool training_has_epoch_left(const struct training *training) {
  if (training == NULL || training->has_ended) {
    return false;
  }
  if (training->progress.epoch_count >= training->settings.max_epochs) {
    return false;
  }
  return count_epochs_since_best(&training->progress) < training->settings.patience;
}

/** {@inheritdoc} */
void training_internal_count_epoch(struct training *training, double loss) {
  struct training_progress *progress = &training->progress;
  bool is_first = (progress->best_epoch == SIZE_MAX);
  if (isfinite(loss) && (is_first || loss < progress->best_loss)) {
    progress->best_epoch = progress->epoch_count;
    progress->best_loss = loss;
    (void)parameter_copy_to_array(training->blocks, training->block_count, training->best_parameters, training->value_count); // The array was made for this list.
  }
  progress->epoch_count++;
}

/** {@inheritdoc} */
enum training_status training_finish_with_best(struct training *training) {
  enum training_status status = training_internal_check_turn(training);
  if (status != TRAINING_OK) {
    return status;
  }
  if (training->progress.best_epoch == SIZE_MAX) {
    return TRAINING_NO_BEST_EPOCH;
  }
  (void)parameter_copy_from_array(training->blocks, training->block_count, training->best_parameters, training->value_count); // The array was made for this list.
  training->has_ended = true;
  return TRAINING_OK;
}
