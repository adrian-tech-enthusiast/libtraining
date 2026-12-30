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
 * @brief What a training holds, and how far it is: started, finished, ended by a failed step,
 *   or in the middle of a batch.
 *
 * Only the library's own files use it.
 */

#ifndef STATE_H
#define STATE_H

#include <stddef.h>
#include "../include/training.h"
#include "group.h"

/**
 * The training: its settings and its groups, in the order they were added.
 */
struct training {

  /**
   * The settings, copied at create.
   *
   * @var struct training_settings settings.
   */
  struct training_settings settings;

  /**
   * The groups, in the order `training_add_group()` took them; NULL with no groups.
   *
   * @var struct training_group *groups.
   */
  struct training_group *groups;

  /**
   * How many groups there are.
   *
   * @var size_t group_count.
   */
  size_t group_count;

  /**
   * How many groups the array holds room for.
   *
   * @var size_t group_capacity.
   */
  size_t group_capacity;

  /**
   * 1 once `training_start()` has allocated everything.
   *
   * @var int is_started.
   */
  int is_started;

  /**
   * How many epochs `training_add_epoch()` has counted.
   *
   * @var int epoch_count.
   */
  int epoch_count;

  /**
   * How many epochs since the best loss have been counted.
   *
   * @var int epochs_since_best.
   */
  int epochs_since_best;

  /**
   * The best held-out loss so far, +infinity before the first epoch.
   *
   * @var double best_loss.
   */
  double best_loss;

  /**
   * 1 once an epoch has been the best.
   *
   * @var int has_best.
   */
  int has_best;

  /**
   * 1 once `training_finish_with_best()` has restored the best parameters.
   *
   * @var int is_finished.
   */
  int is_finished;

  /**
   * 1 once a step has failed, which ends the training.
   *
   * @var int has_failed_step.
   */
  int has_failed_step;
};

/**
 * Tell whether a call may read what the start allocated, and log why not: the training is
 * started. This is the first of three questions. Each one asks the one before it, and then for
 * one thing more.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 *
 * @return int
 *   1 when it may, otherwise 0.
 */
int training_internal_reading_is_allowed(const struct training *training);

/**
 * Tell whether a call may bring the best parameters back, and log why not: the training is
 * started, and not finished.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 *
 * @return int
 *   1 when it may, otherwise 0.
 */
int training_internal_restoring_is_allowed(const struct training *training);

/**
 * Tell whether a training still takes gradients, steps and epochs, and log why not: it is
 * started, not finished, and no step has failed. This is the strictest of the three.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 *
 * @return int
 *   1 when it does, otherwise 0.
 */
int training_internal_learning_is_allowed(const struct training *training);

/**
 * Tell the same as `training_internal_learning_is_allowed()`, and log nothing.
 *
 * @param const struct training *training
 *   The training, or NULL.
 *
 * @return int
 *   1 when it still learns, otherwise 0.
 */
int training_internal_still_learns(const struct training *training);

/**
 * Tell whether a group has a gradient that was begun and not added yet.
 *
 * @param const struct training *training
 *   The training.
 *
 * @return int
 *   1 when a gradient is waiting, otherwise 0.
 */
int training_internal_has_waiting_gradient(const struct training *training);

/**
 * Tell whether no batch is open, and log why one is: a gradient has had no step yet. It would
 * count for the next batch.
 *
 * @param const struct training *training
 *   The training, started.
 *
 * @return int
 *   1 when none is open, otherwise 0.
 */
int training_internal_leaving_batch_is_allowed(const struct training *training);

#endif // STATE_H
