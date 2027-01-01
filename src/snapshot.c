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
 * @file snapshot.c
 * @brief Stop a training, and go on later.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <adamw.h>
#include <allocator.h>
#include <allocator_overlap.h>
#include <num.h>
#include <parameter.h>
#include <prng.h>
#include "../include/training.h"
#include "../include/training_steps.h"
#include "state.h"

/**
 * How many arrays a snapshot has: the parameters, the best ones, the two moments and the order.
 */
#define SNAPSHOT_ARRAY_COUNT 5

/**
 * Tell whether a snapshot has its five arrays.
 *
 * @param const struct training_snapshot *snapshot
 *   The snapshot, or NULL.
 *
 * @return bool
 *   true when it has; otherwise false.
 */
static bool has_arrays(const struct training_snapshot *snapshot) {
  if (snapshot == NULL || snapshot->parameters == NULL || snapshot->best_parameters == NULL) {
    return false;
  }
  return snapshot->order != NULL && snapshot->optimizer.first_moments != NULL && snapshot->optimizer.second_moments != NULL;
}

/**
 * List the five arrays of a snapshot.
 *
 * @param const struct training_snapshot *snapshot
 *   The snapshot, with its sizes checked.
 * @param struct allocator_block arrays_out[static SNAPSHOT_ARRAY_COUNT]
 *   Receives the SNAPSHOT_ARRAY_COUNT arrays.
 */
static void list_arrays(const struct training_snapshot *snapshot, struct allocator_block arrays_out[static SNAPSHOT_ARRAY_COUNT]) {
  size_t count = snapshot->optimizer.value_count;
  arrays_out[0] = allocator_written_doubles(snapshot->parameters, count);
  arrays_out[1] = allocator_written_doubles(snapshot->best_parameters, count);
  arrays_out[2] = allocator_written_doubles(snapshot->optimizer.first_moments, count);
  arrays_out[3] = allocator_written_doubles(snapshot->optimizer.second_moments, count);
  arrays_out[4] = (struct allocator_block){.start = snapshot->order, .size = snapshot->example_count * sizeof(*snapshot->order), .is_written = true};
}

/**
 * Tell whether one of a snapshot's arrays shares memory with a parameter of the model or with its
 * gradient. Taking such a snapshot would write over the model, and the next step over the snapshot.
 *
 * @param const struct training *training
 *   The training.
 * @param const struct allocator_block *arrays
 *   The SNAPSHOT_ARRAY_COUNT arrays of the snapshot.
 *
 * @return bool
 *   true when one does; otherwise false.
 */
static bool has_model_arrays(const struct training *training, const struct allocator_block *arrays) {
  for (size_t i = 0; i < training->block_count; i++) {
    const struct parameter_block *block = &training->blocks[i];
    size_t size = block->count * sizeof(double);
    for (size_t j = 0; j < SNAPSHOT_ARRAY_COUNT; j++) {
      bool is_shared = allocator_are_overlapping(arrays[j].start, arrays[j].size, block->values, size);
      if (is_shared || allocator_are_overlapping(arrays[j].start, arrays[j].size, block->gradient, size)) {
        return true;
      }
    }
  }
  return false;
}

/**
 * Tell whether a training can write its numbers into a snapshot, or read them from it.
 *
 * @param const struct training *training
 *   The training.
 * @param const struct training_snapshot *snapshot
 *   The snapshot, or NULL.
 *
 * @return enum training_status
 *   TRAINING_OK, TRAINING_BAD_ARGUMENT or TRAINING_WRONG_FORM.
 */
static enum training_status check_arrays(const struct training *training, const struct training_snapshot *snapshot) {
  if (!has_arrays(snapshot)) {
    return TRAINING_BAD_ARGUMENT;
  }
  if (snapshot->example_count != training->examples.count || snapshot->optimizer.value_count != training->value_count) {
    return TRAINING_WRONG_FORM;
  }
  struct allocator_block arrays[SNAPSHOT_ARRAY_COUNT];
  list_arrays(snapshot, arrays);
  bool has_own_arrays = (allocator_are_apart(arrays, SNAPSHOT_ARRAY_COUNT) && !has_model_arrays(training, arrays));
  return has_own_arrays ? TRAINING_OK : TRAINING_BAD_ARGUMENT;
}

/** {@inheritdoc} */
enum training_status training_take_snapshot(const struct training *training, struct training_snapshot *snapshot) {
  enum training_status status = training_internal_check_turn(training);
  if (status == TRAINING_OK) {
    status = check_arrays(training, snapshot);
  }
  if (status != TRAINING_OK) {
    return status;
  }
  (void)adamw_take_snapshot(training->optimizer, &snapshot->optimizer); // Its arrays were checked.
  (void)parameter_copy_to_array(training->blocks, training->block_count, snapshot->parameters, training->value_count); // The array was checked.
  num_copy(training->best_parameters, snapshot->best_parameters, training->value_count);
  memcpy(snapshot->order, training->order, training->examples.count * sizeof(*training->order));
  snapshot->progress = training->progress;
  if (training->examples.prng != NULL) {
    snapshot->prng = *training->examples.prng;
  }
  return TRAINING_OK;
}

/**
 * Tell whether a training can have come to this progress.
 *
 * @param const struct training_progress *progress
 *   The progress.
 *
 * @return bool
 *   true when it can; otherwise false.
 */
static bool is_progress_possible(const struct training_progress *progress) {
  if (progress->best_epoch == SIZE_MAX) {
    return isnan(progress->best_loss);
  }
  return progress->best_epoch < progress->epoch_count && isfinite(progress->best_loss);
}

/**
 * Tell whether an order has each example once.
 *
 * @param const struct training_snapshot *snapshot
 *   The snapshot, with its order.
 *
 * @return enum training_status
 *   TRAINING_OK, TRAINING_WRONG_FORM or TRAINING_NO_MEMORY.
 */
static enum training_status check_order(const struct training_snapshot *snapshot) {
  bool *was_seen = allocator_allocate_zeroed(snapshot->example_count, sizeof(*was_seen));
  if (was_seen == NULL) {
    return TRAINING_NO_MEMORY;
  }
  enum training_status status = TRAINING_OK;
  for (size_t i = 0; i < snapshot->example_count; i++) {
    size_t example = snapshot->order[i];
    if (example >= snapshot->example_count || was_seen[example]) {
      status = TRAINING_WRONG_FORM;
      break;
    }
    was_seen[example] = true;
  }
  allocator_free(was_seen);
  return status;
}

/**
 * Tell whether a snapshot has a generator that a training can go on with.
 *
 * @param const struct training *training
 *   The training.
 * @param const struct training_snapshot *snapshot
 *   The snapshot.
 *
 * @return bool
 *   true when it has, or when the training needs none; otherwise false.
 */
static bool is_generator_usable(const struct training *training, const struct training_snapshot *snapshot) {
  if (training->examples.prng == NULL) {
    return true;
  }
  struct prng copy = snapshot->prng;
  size_t entry = 0;
  return prng_shuffle_sizes(&copy, &entry, 1) == PRNG_OK;
}

/**
 * Tell whether a training takes what a snapshot has beside the optimizer.
 *
 * @param const struct training *training
 *   The training.
 * @param const struct training_snapshot *snapshot
 *   The snapshot, with its sizes checked.
 *
 * @return enum training_status
 *   TRAINING_OK, or what is wrong with it.
 */
static enum training_status check_content(const struct training *training, const struct training_snapshot *snapshot) {
  if (!is_progress_possible(&snapshot->progress) || !is_generator_usable(training, snapshot)) {
    return TRAINING_WRONG_FORM;
  }
  if (!num_are_finite(snapshot->parameters, training->value_count) || !num_are_finite(snapshot->best_parameters, training->value_count)) {
    return TRAINING_NOT_FINITE;
  }
  return check_order(snapshot);
}

/**
 * Tell what the optimizer's answer to a snapshot means for a training.
 *
 * @param enum adamw_status status
 *   The answer of the optimizer.
 *
 * @return enum training_status
 *   The answer of the training.
 */
static enum training_status translate_answer(enum adamw_status status) {
  if (status == ADAMW_OK) {
    return TRAINING_OK;
  }
  if (status == ADAMW_NOT_FINITE) {
    return TRAINING_NOT_FINITE;
  }
  return (status == ADAMW_WRONG_FORM) ? TRAINING_WRONG_FORM : TRAINING_BAD_OPTIMIZER;
}

/**
 * Copy everything but the optimizer's part of a snapshot into a training and its model.
 *
 * @param struct training *training
 *   The training.
 * @param const struct training_snapshot *snapshot
 *   The snapshot, which was checked.
 */
static void copy_content(struct training *training, const struct training_snapshot *snapshot) {
  (void)parameter_copy_from_array(training->blocks, training->block_count, snapshot->parameters, training->value_count); // The array was checked.
  num_copy(snapshot->best_parameters, training->best_parameters, training->value_count);
  memcpy(training->order, snapshot->order, training->examples.count * sizeof(*training->order));
  training->progress = snapshot->progress;
  training->has_ended = false;
  if (training->examples.prng != NULL) {
    *training->examples.prng = snapshot->prng;
  }
}

/** {@inheritdoc} */
enum training_status training_restore_snapshot(struct training *training, const struct training_snapshot *snapshot) {
  enum training_status status = training_internal_check_turn(training);

  // A training that has ended takes a snapshot too: it begins again from there.
  if (status == TRAINING_OK || status == TRAINING_NO_EPOCH_LEFT) {
    status = check_arrays(training, snapshot);
  }
  if (status == TRAINING_OK) {
    status = check_content(training, snapshot);
  }
  if (status != TRAINING_OK) {
    return status;
  }
  enum adamw_status optimizer_status = adamw_restore_snapshot(training->optimizer, &snapshot->optimizer);
  if (optimizer_status == ADAMW_OK) {
    copy_content(training, snapshot);
  }
  return translate_answer(optimizer_status);
}
