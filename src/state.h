/**
 * @file state.h
 * @brief What a training holds, and which calls it allows now.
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
 * Tell whether a call may use what the start allocated, and log why not.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 *
 * @return int
 *   1 when it may, otherwise 0.
 */
int training_internal_use_is_allowed(const struct training *training);

/**
 * Tell whether a call may still change the parameters, and log why not. The finish
 * is the last one that does.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 *
 * @return int
 *   1 when it may, otherwise 0.
 */
int training_internal_change_is_allowed(const struct training *training);

/**
 * Tell whether a training still takes gradients, steps and epochs, and log why not.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 *
 * @return int
 *   1 when it does, otherwise 0.
 */
int training_internal_learning_is_allowed(const struct training *training);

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
 * Tell whether every gradient has had its step, and log why not. One without its step would
 * count for the next batch.
 *
 * @param const struct training *training
 *   The training, started.
 *
 * @return int
 *   1 when each has, otherwise 0.
 */
int training_internal_end_of_batch_is_valid(const struct training *training);

#endif // STATE_H
