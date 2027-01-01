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
 * @file setup.c
 * @brief The life of a training: its settings, its memory and its end.
 */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <adamw.h>
#include <allocator.h>
#include <allocator_arrays.h>
#include <num.h>
#include <parameter.h>
#include <prng.h>
#include "../include/training.h"
#include "state.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise stops here with the
 * message.
 */
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libtraining needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/** {@inheritdoc} */
enum training_status training_check_settings(const struct training_settings *settings) {
  if (settings == NULL) {
    return TRAINING_BAD_ARGUMENT;
  }
  if (adamw_check_settings(&settings->optimizer) != ADAMW_OK) {
    return TRAINING_BAD_OPTIMIZER;
  }

  if (isnan(settings->gradient_limit) || settings->gradient_limit <= 0.0) {
    return TRAINING_BAD_ARGUMENT;
  }
  bool has_counts = (settings->batch_size > 0 && settings->patience > 0 && settings->max_epochs > 0);
  return has_counts ? TRAINING_OK : TRAINING_BAD_ARGUMENT;
}

/**
 * Tell whether a training can work with these examples.
 *
 * @param const struct training_examples *examples
 *   The examples, or NULL.
 *
 * @return bool
 *   true when it can; otherwise false.
 */
static bool are_examples_complete(const struct training_examples *examples) {
  if (examples == NULL || examples->count == 0) {
    return false;
  }
  if (examples->run_example == NULL || examples->compute_loss == NULL) {
    return false;
  }
  if (examples->prng == NULL) {
    return examples->keeps_order;
  }

  // The shuffle of one entry draws nothing. It is refused for a generator that nobody started.
  size_t entry = 0;
  return !examples->keeps_order && prng_shuffle_sizes(examples->prng, &entry, 1) == PRNG_OK;
}

/**
 * How many arrays of numbers a training has.
 */
#define ARRAY_COUNT 3

/**
 * List the arrays of numbers of a training with their sizes. They are made and freed with this
 * list, so another array needs one line here. The copy of the program's list holds no numbers, and
 * stands beside it.
 *
 * @param struct training *training
 *   The training, whose numbers of examples and values are set.
 * @param struct allocator_array arrays_out[static ARRAY_COUNT]
 *   Receives the list.
 */
static void list_arrays(struct training *training, struct allocator_array arrays_out[static ARRAY_COUNT]) {
  arrays_out[0] = (struct allocator_array){.sizes = &training->order, .count = training->examples.count};
  arrays_out[1] = (struct allocator_array){.doubles = &training->gradient_sum, .count = training->value_count};
  arrays_out[2] = (struct allocator_array){.doubles = &training->best_parameters, .count = training->value_count};
}

/**
 * Ask for the arrays of a training, and fill the ones that have a first value.
 *
 * @param struct training *training
 *   The training, with its sizes.
 * @param const struct parameter_block *blocks
 *   The list of the program.
 *
 * @return enum training_status
 *   TRAINING_OK or TRAINING_NO_MEMORY. training_destroy() frees what there was.
 */
static enum training_status create_arrays(struct training *training, const struct parameter_block *blocks) {
  training->blocks = allocator_allocate_zeroed(training->block_count, sizeof(*training->blocks));
  struct allocator_array arrays[ARRAY_COUNT];
  list_arrays(training, arrays);
  enum allocator_status status = allocator_create_arrays(arrays, ARRAY_COUNT);
  if (training->blocks == NULL || status != ALLOCATOR_OK) {
    return TRAINING_NO_MEMORY;
  }
  memcpy(training->blocks, blocks, training->block_count * sizeof(*blocks));
  num_fill_places(training->order, training->examples.count);
  return TRAINING_OK;
}

/**
 * Give a training its optimizer and its arrays.
 *
 * @param struct training *training
 *   The training, with its settings and examples, which were checked.
 * @param const struct parameter_block *blocks
 *   The list of the program.
 * @param size_t block_count
 *   How many blocks it has.
 *
 * @return enum training_status
 *   TRAINING_OK, TRAINING_BAD_LIST or TRAINING_NO_MEMORY. The training keeps what there was.
 */
static enum training_status start(struct training *training, const struct parameter_block *blocks, size_t block_count) {
  training->block_count = block_count;
  if (parameter_count_values(blocks, block_count, &training->value_count) != PARAMETER_OK) {
    return TRAINING_BAD_LIST;
  }
  enum adamw_status status = adamw_create(blocks, block_count, &training->settings.optimizer, &training->optimizer);
  if (status == ADAMW_NO_MEMORY) {
    return TRAINING_NO_MEMORY;
  }

  // The settings were checked before, so the optimizer can refuse only the list.
  if (status != ADAMW_OK) {
    return TRAINING_BAD_LIST;
  }
  return create_arrays(training, blocks);
}

/**
 * Make a training from what the program chose, which was checked.
 *
 * @param const struct parameter_block *blocks
 *   The list of the program.
 * @param size_t block_count
 *   How many blocks it has.
 * @param const struct training_settings *settings
 *   The settings.
 * @param const struct training_examples *examples
 *   The examples.
 * @param struct training **training_out
 *   Receives the training, or NULL when it can't be made.
 *
 * @return enum training_status
 *   TRAINING_OK, TRAINING_BAD_LIST or TRAINING_NO_MEMORY.
 */
static enum training_status make_training(const struct parameter_block *blocks, size_t block_count, const struct training_settings *settings, const struct training_examples *examples, struct training **training_out) {
  struct training *training = allocator_allocate_zeroed(1, sizeof(*training));
  if (training == NULL) {
    return TRAINING_NO_MEMORY;
  }
  training->settings = *settings;
  training->examples = *examples;
  training->progress = (struct training_progress){.epoch_count = 0, .best_epoch = SIZE_MAX, .best_loss = NAN};
  enum training_status status = start(training, blocks, block_count);
  if (status != TRAINING_OK) {
    training_destroy(&training);
  }
  *training_out = training;
  return status;
}

/** {@inheritdoc} */
enum training_status training_create(const struct parameter_block *blocks, size_t block_count, const struct training_settings *settings, const struct training_examples *examples, struct training **training_out) {
  if (training_out == NULL) {
    return TRAINING_BAD_ARGUMENT;
  }
  *training_out = NULL;
  enum training_status status = training_check_settings(settings);
  if (status != TRAINING_OK) {
    return status;
  }
  if (blocks == NULL || !are_examples_complete(examples)) {
    return TRAINING_BAD_ARGUMENT;
  }
  return make_training(blocks, block_count, settings, examples, training_out);
}

/** {@inheritdoc} */
void training_destroy(struct training **training) {
  if (training == NULL || *training == NULL || (*training)->is_at_work) {
    return;
  }
  adamw_destroy(&(*training)->optimizer);
  struct allocator_array arrays[ARRAY_COUNT];
  list_arrays(*training, arrays);
  allocator_free_arrays(arrays, ARRAY_COUNT);
  allocator_free((*training)->blocks);
  allocator_free(*training);
  *training = NULL;
}
