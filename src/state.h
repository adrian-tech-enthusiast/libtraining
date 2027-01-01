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
 * @file state.h
 * @brief What a training consists of, and what its files share.
 */

#ifndef STATE_H
#define STATE_H

#include <stdbool.h>
#include <stddef.h>
#include <adamw.h>
#include <parameter.h>
#include "../include/training.h"

/**
 * A training. It owns its arrays and its optimizer. The model and the generator belong to the
 * program.
 */
struct training {

  /**
   * The settings, which were checked. Those of the optimizer are its own from the start on, so
   * nobody reads them here.
   *
   * @var struct training_settings settings.
   */
  struct training_settings settings;

  /**
   * The examples, which were checked.
   *
   * @var struct training_examples examples.
   */
  struct training_examples examples;

  /**
   * A copy of the list of the parameters.
   *
   * @var struct parameter_block *blocks.
   */
  struct parameter_block *blocks;

  /**
   * How many blocks it has.
   *
   * @var size_t block_count.
   */
  size_t block_count;

  /**
   * How many parameters all blocks have together.
   *
   * @var size_t value_count.
   */
  size_t value_count;

  /**
   * The optimizer, for the same list.
   *
   * @var struct adamw *optimizer.
   */
  struct adamw *optimizer;

  /**
   * The sum of the gradients of a batch, block after block.
   *
   * @var double *gradient_sum.
   */
  double *gradient_sum;

  /**
   * The parameters of the best epoch, block after block.
   *
   * @var double *best_parameters.
   */
  double *best_parameters;

  /**
   * The examples in the order in which they come.
   *
   * @var size_t *order.
   */
  size_t *order;

  /**
   * How many epochs there were, and which one was the best.
   *
   * @var struct training_progress progress.
   */
  struct training_progress progress;

  /**
   * True when the model has the best parameters back.
   *
   * @var bool has_ended.
   */
  bool has_ended;

  /**
   * True while the functions of the program may be called.
   *
   * @var bool is_at_work.
   */
  bool is_at_work;
};

/**
 * Give the error of a run that hasn't failed.
 *
 * @param const struct training *training
 *   The training, or NULL.
 *
 * @return struct training_error
 *   Its epoch, and nothing else: SIZE_MAX and NaN. Without a training, the epoch is SIZE_MAX too.
 */
struct training_error training_internal_no_error(const struct training *training);

/**
 * Tell whether a call may change a training now.
 *
 * @param const struct training *training
 *   The training, or NULL.
 *
 * @return enum training_status
 *   TRAINING_OK, TRAINING_BAD_ARGUMENT without a training, TRAINING_BUSY, or
 *   TRAINING_NO_EPOCH_LEFT when it has ended.
 */
enum training_status training_internal_check_turn(const struct training *training);

/**
 * Take some examples as one batch: the mean of their gradients stands in the model then.
 *
 * @param struct training *training
 *   The training.
 * @param size_t first
 *   The place of the first example in the order.
 * @param size_t count
 *   How many there are. They are all there.
 * @param struct training_error *error
 *   Receives the example that failed.
 *
 * @return enum training_status
 *   TRAINING_OK, TRAINING_EXAMPLE_FAILED, or TRAINING_NO_EXAMPLE when the program left all of them
 *   out.
 */
enum training_status training_internal_average(struct training *training, size_t first, size_t count, struct training_error *error);

/**
 * Take one step with the gradient that stands in the model.
 *
 * @param struct training *training
 *   The training.
 * @param struct training_error *error
 *   Receives the value that the optimizer refused.
 *
 * @return enum training_status
 *   TRAINING_OK or TRAINING_STEP_FAILED.
 */
enum training_status training_internal_step(struct training *training, struct training_error *error);

/**
 * Count an epoch, and keep a copy of the parameters when it is the best one so far.
 *
 * @param struct training *training
 *   The training.
 * @param double loss
 *   The loss of the epoch. NaN and the infinities are never the best.
 */
void training_internal_count_epoch(struct training *training, double loss);

#endif // STATE_H
