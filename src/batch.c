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
 * @brief Take the gradients of one batch, and its step.
 */

#include <stddef.h>
#include "../include/training.h"
#include "arguments.h"
#include "group.h"
#include "refusal.h"
#include "state.h"

/**
 * Tell whether a training has a group with this index, and log why not.
 *
 * @param const struct training *training
 *   The training.
 * @param int group_index
 *   The index to check, counted from 0.
 *
 * @return int
 *   1 when it has, otherwise 0.
 */
static int group_index_is_valid(const struct training *training, int group_index) {
  if (group_index < 0 || (size_t)group_index >= training->group_count) {
    return training_internal_answer_no("group index out of range");
  }
  return 1;
}

/** {@inheritdoc} */
double* training_begin_gradient(struct training *training, int group_index) {
  if (!training_internal_learning_is_allowed(training)) {
    return NULL;
  }
  if (!group_index_is_valid(training, group_index)) {
    return NULL;
  }
  struct training_group *group = &training->groups[group_index];
  if (group->has_waiting_gradient != 0) {
    training_internal_log_refusal(TRAINING_INTERNAL_WAITING_GRADIENT);
    return NULL;
  }
  return training_internal_group_begin_gradient(group);
}

/** {@inheritdoc} */
int training_add_gradient(struct training *training, int group_index) {
  if (!training_internal_learning_is_allowed(training)) {
    return 1;
  }
  if (!group_index_is_valid(training, group_index)) {
    return 1;
  }
  struct training_group *group = &training->groups[group_index];
  if (group->has_waiting_gradient == 0) {
    return training_internal_refuse("no gradient was begun");
  }
  training_internal_group_add_gradient(group);
  return 0;
}

/**
 * Tell whether every group has a gradient in the current batch.
 *
 * @param const struct training *training
 *   The training.
 *
 * @return int
 *   1 when every group has a gradient, otherwise 0.
 */
static int all_groups_have_gradient(const struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    if (training->groups[i].gradient_count == 0) {
      return 0;
    }
  }
  return 1;
}

/**
 * Tell whether every group has the same number of gradients in the current batch.
 *
 * @param const struct training *training
 *   The training, with at least one group.
 *
 * @return int
 *   1 when they have, otherwise 0.
 */
static int groups_have_equal_counts(const struct training *training) {
  size_t first_count = training->groups[0].gradient_count;
  for (size_t i = 1; i < training->group_count; i++) {
    if (training->groups[i].gradient_count != first_count) {
      return 0;
    }
  }
  return 1;
}

/**
 * Tell whether `training_step()` may step every group, and log why not.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 * @param double divisor
 *   What each sum is divided by.
 *
 * @return int
 *   1 when it may, otherwise 0.
 */
static int step_is_allowed(const struct training *training, double divisor) {
  if (!training_internal_learning_is_allowed(training)) {
    return 0;
  }
  if (!training_internal_step_divisor_is_valid(divisor)) {
    return 0;
  }
  if (!all_groups_have_gradient(training)) {
    return training_internal_answer_no("a group has no gradient");
  }
  if (training_internal_has_waiting_gradient(training)) {
    return training_internal_answer_no(TRAINING_INTERNAL_WAITING_GRADIENT);
  }
  if (!groups_have_equal_counts(training)) {
    return training_internal_answer_no("the groups have different numbers of gradients");
  }
  return 1;
}

/**
 * Divide the sum of every group.
 *
 * @param struct training *training
 *   The training, where every group has a gradient.
 * @param double divisor
 *   What each sum is divided by, finite and positive.
 */
static void divide_sums(struct training *training, double divisor) {
  for (size_t i = 0; i < training->group_count; i++) {
    training_internal_group_divide_sum(&training->groups[i], divisor);
  }
}

/**
 * Tell whether `adamw_step()` takes every group as it is now.
 *
 * @param const struct training *training
 *   The training, with its divided sums.
 *
 * @return int
 *   1 when it does, otherwise 0.
 */
static int all_groups_can_step(const struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    if (!training_internal_group_can_step(&training->groups[i])) {
      return 0;
    }
  }
  return 1;
}

/**
 * Take one step on every group, in the order they were added.
 *
 * @param struct training *training
 *   The training, where every group can step.
 */
static void step_groups(struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    training_internal_group_step(&training->groups[i]);
  }
}

/** {@inheritdoc} */
int training_step(struct training *training, double divisor) {
  if (!step_is_allowed(training, divisor)) {
    return 1;
  }
  divide_sums(training, divisor);

  // Every group is asked before the first one moves. So a step moves all of them or none.
  if (!all_groups_can_step(training)) {
    training->has_failed_step = 1;
    return training_internal_refuse("adamw_step() refuses a gradient or a parameter");
  }
  step_groups(training);
  return 0;
}

/** {@inheritdoc} */
int training_has_failed(const struct training *training) {
  return training != NULL && training->has_failed_step != 0;
}

/** {@inheritdoc} */
const double* training_last_step_gradient(const struct training *training, int group_index) {
  if (!training_internal_reading_is_allowed(training)) {
    return NULL;
  }
  if (!group_index_is_valid(training, group_index)) {
    return NULL;
  }
  const struct training_group *group = &training->groups[group_index];
  if (group->has_step_gradient == 0) {
    return NULL;
  }
  return group->gradient_sum;
}
