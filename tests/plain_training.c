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
 * @file plain_training.c
 * @brief A whole training as a program would write it without this library.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <adamw.h>
#include <parameter.h>
#include <prng.h>
#include "../include/training.h"
#include "plain_training.h"
#include "test_program.h"

/**
 * Take one batch with its step.
 *
 * @param struct test_program *program
 *   The program.
 * @param struct adamw *optimizer
 *   Its optimizer.
 * @param const struct training_settings *settings
 *   The settings.
 * @param const size_t *examples
 *   The examples of the batch.
 * @param size_t count
 *   How many there are.
 *
 * @return bool
 *   true when the step was taken; otherwise false.
 */
static bool take_batch(struct test_program *program, struct adamw *optimizer, const struct training_settings *settings, const size_t *examples, size_t count) {
  double sum[PROGRAM_VALUES] = {0.0};
  double loss_count = 0.0;
  for (size_t i = 0; i < count; i++) {
    memset(program->gradient, 0, sizeof(program->gradient));
    size_t example_losses = 0;
    enum training_answer answer = run_program_example(examples[i], &example_losses, program);
    if (answer != TRAINING_ANSWER_ADD) {
      return false;
    }
    for (size_t j = 0; j < PROGRAM_VALUES; j++) {
      sum[j] += program->gradient[j];
    }
    loss_count += (double)example_losses;
  }
  for (size_t j = 0; j < PROGRAM_VALUES; j++) {
    program->gradient[j] = sum[j] / loss_count;
  }
  enum parameter_status limit_status = parameter_limit_gradient(program->blocks, PROGRAM_BLOCKS, settings->gradient_limit, NULL);
  enum adamw_status step_status = adamw_step(optimizer, NULL);
  return limit_status == PARAMETER_OK && step_status == ADAMW_OK;
}

/** {@inheritdoc} */
bool train_plainly(struct test_program *program, const struct training_settings *settings, bool keeps_order, struct training_progress *progress_out) {
  struct adamw *optimizer = NULL;
  enum adamw_status status = adamw_create(program->blocks, PROGRAM_BLOCKS, &settings->optimizer, &optimizer);
  bool is_right = (status == ADAMW_OK);
  size_t order[PROGRAM_EXAMPLES] = {0, 1, 2, 3, 4};
  double best_values[PROGRAM_VALUES] = {0.0};
  struct training_progress progress = {.epoch_count = 0, .best_epoch = SIZE_MAX, .best_loss = NAN};
  size_t epochs_since_best = 0;
  while (is_right && progress.epoch_count < settings->max_epochs && epochs_since_best < settings->patience) {
    if (!keeps_order) {
      enum prng_status shuffle_status = prng_shuffle_sizes(&program->prng, order, PROGRAM_EXAMPLES);
      is_right = (shuffle_status == PRNG_OK);
    }
    for (size_t first = 0; is_right && first < PROGRAM_EXAMPLES; first += settings->batch_size) {
      size_t left_count = PROGRAM_EXAMPLES - first;
      size_t count = (left_count < settings->batch_size) ? left_count : settings->batch_size;
      is_right = take_batch(program, optimizer, settings, &order[first], count);
    }
    double loss = compute_program_loss(program);
    epochs_since_best++;
    if (progress.best_epoch == SIZE_MAX || loss < progress.best_loss) {
      progress.best_epoch = progress.epoch_count;
      progress.best_loss = loss;
      memcpy(best_values, program->values, sizeof(best_values));
      epochs_since_best = 0;
    }
    progress.epoch_count++;
  }
  memcpy(program->values, best_values, sizeof(best_values));
  *progress_out = progress;
  adamw_destroy(&optimizer);
  return is_right;
}
