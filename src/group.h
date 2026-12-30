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
 * @file group.h
 * @brief One group of parameters: its workspace, its gradient, its step and the
 *   copy of its best parameters.
 *
 * Only the library's own files use it. The public functions check every argument, and the
 * functions here rely on that.
 */

#ifndef GROUP_H
#define GROUP_H

#include <stddef.h>
#include <adamw.h>
#include "../include/training.h"

/**
 * One group of parameters and everything the training needs for it.
 */
struct training_group {

  /**
   * The group's parameters, the caller's array.
   *
   * @var double *parameters.
   */
  double *parameters;

  /**
   * The number of parameter values in the group.
   *
   * @var int parameter_count.
   */
  int parameter_count;

  /**
   * 1 when the group takes the settings' weight decay, otherwise 0.
   *
   * @var int use_weight_decay.
   */
  int use_weight_decay;

  /**
   * The sum of the batch's gradients, one value per parameter, which the step
   * divides; NULL until `training_start()`.
   *
   * @var double *gradient_sum.
   */
  double *gradient_sum;

  /**
   * The gradient buffer of one example, one value per parameter; NULL until
   * `training_start()`.
   *
   * @var double *gradient.
   */
  double *gradient;

  /**
   * A copy of the parameters of the best epoch so far, one value per
   * parameter; NULL until `training_start()`.
   *
   * @var double *best_parameters.
   */
  double *best_parameters;

  /**
   * The group's AdamW state; NULL until `training_start()`.
   *
   * @var struct adamw_state *state.
   */
  struct adamw_state *state;

  /**
   * How many gradients were added for this group in the current batch.
   *
   * @var size_t gradient_count.
   */
  size_t gradient_count;

  /**
   * 1 from `training_begin_gradient()` to the `training_add_gradient()` that
   * adds the gradient.
   *
   * @var int has_waiting_gradient.
   */
  int has_waiting_gradient;

  /**
   * 1 when the sum holds the gradient of the last step: from the step to the
   * first gradient of the next batch.
   *
   * @var int has_step_gradient.
   */
  int has_step_gradient;
};

/**
 * Set the first state of a group: no workspace and no gradient.
 *
 * @param struct training_group *group
 *   The group.
 * @param double *parameters
 *   The group's parameters.
 * @param int parameter_count
 *   The number of parameter values in the group.
 * @param int use_weight_decay
 *   The decay flag of the group.
 */
void training_internal_group_initialize(struct training_group *group, double *parameters, int parameter_count, int use_weight_decay);

/**
 * Tell whether an array shares a value with a group.
 *
 * @param const struct training_group *group
 *   The group.
 * @param const double *parameters
 *   The array.
 * @param int parameter_count
 *   How many values it holds.
 *
 * @return int
 *   1 when it does, otherwise 0.
 */
int training_internal_group_overlaps(const struct training_group *group, const double *parameters, int parameter_count);

/**
 * Allocate the workspace of one group: its arrays and its AdamW state.
 *
 * @param struct training_group *group
 *   The group.
 * @param const struct training_settings *settings
 *   The settings of the training.
 *
 * @return int
 *   0 on success, 1 when the memory is missing. What was allocated stays with
 *   the group then, and `training_internal_group_free_workspace()` frees it.
 */
int training_internal_group_allocate_workspace(struct training_group *group, const struct training_settings *settings);

/**
 * Free the workspace of one group and set its pointers to NULL. A group without
 * a workspace, or with a part of one, is allowed.
 *
 * @param struct training_group *group
 *   The group.
 */
void training_internal_group_free_workspace(struct training_group *group);

/**
 * Begin the gradient of one example: clear the buffer, which still holds the example
 * before, and give it.
 *
 * @param struct training_group *group
 *   The group, with its workspace and without a gradient that waits.
 *
 * @return double*
 *   The buffer, `parameter_count` values, which stays the group's.
 */
double* training_internal_group_begin_gradient(struct training_group *group);

/**
 * Add the gradient in one group's buffer to the group's sum. None waits then.
 *
 * @param struct training_group *group
 *   The group.
 */
void training_internal_group_add_gradient(struct training_group *group);

/**
 * Divide the sum of one group's gradients, which gives the mean gradient of its batch.
 *
 * @param struct training_group *group
 *   The group, with a gradient in the current batch, and none that waits to be
 *   added.
 * @param double divisor
 *   What the sum is divided by, finite and positive.
 */
void training_internal_group_divide_sum(struct training_group *group, double divisor);

/**
 * Tell whether `adamw_step()` takes one group as it is now.
 *
 * @param const struct training_group *group
 *   The group, with its divided sum.
 *
 * @return int
 *   1 when it does. 0 when a parameter isn't finite, or a value of the divided sum is
 *   outside the limits of a gradient.
 */
int training_internal_group_can_step(const struct training_group *group);

/**
 * Take one AdamW step on one group, with the mean gradient of its batch.
 *
 * @param struct training_group *group
 *   The group, for which `training_internal_group_can_step()` has said yes.
 */
void training_internal_group_step(struct training_group *group);

/**
 * Keep a copy of one group's parameters as its best ones.
 *
 * @param struct training_group *group
 *   The group, with a workspace.
 */
void training_internal_group_save_parameters(struct training_group *group);

/**
 * Give one group the copy of its best parameters back.
 *
 * @param struct training_group *group
 *   The group, with a copy that `training_internal_group_save_parameters()` made.
 */
void training_internal_group_restore_parameters(struct training_group *group);

#endif // GROUP_H
