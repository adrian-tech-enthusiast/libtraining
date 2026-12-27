/**
 * @file training_group.h
 * @brief One group of parameters: its workspace, its gradient, its step and the
 *   copy of its best parameters.
 *
 * Only the library's own files use it. `training.c` checks every argument, and
 * the functions here rely on that.
 */

#ifndef TRAINING_GROUP_H
#define TRAINING_GROUP_H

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
   * 1 when a gradient was added for this group in the current batch.
   *
   * @var int has_gradient.
   */
  int has_gradient;

  /**
   * 1 when `training_gradient()` made the buffer fresh and the next
   * `training_add_gradients()` may consume it.
   *
   * @var int gradient_ready.
   */
  int gradient_ready;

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
void training_initialize_group(struct training_group *group, double *parameters, int parameter_count, int use_weight_decay);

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
 *   the group then, and `training_free_group_workspace()` frees it.
 */
int training_allocate_group_workspace(struct training_group *group, const struct training_settings *settings);

/**
 * Free the workspace of one group and set its pointers to NULL. A group without
 * a workspace, or with a part of one, is allowed.
 *
 * @param struct training_group *group
 *   The group.
 */
void training_free_group_workspace(struct training_group *group);

/**
 * Add the gradient in one group's buffer to the group's sum. The buffer has to
 * be made fresh before it is added again.
 *
 * @param struct training_group *group
 *   The group.
 */
void training_add_group_gradient(struct training_group *group);

/**
 * Take one AdamW step on one group, with the mean gradient of its batch.
 *
 * @param struct training_group *group
 *   The group, with a gradient in the current batch, and none that waits to be
 *   added.
 * @param double divisor
 *   What the sum is divided by, finite and positive.
 *
 * @return int
 *   0 on success, 1 when `adamw_step()` refuses.
 */
int training_step_group(struct training_group *group, double divisor);

/**
 * Keep a copy of one group's parameters as its best ones.
 *
 * @param struct training_group *group
 *   The group, with a workspace.
 */
void training_save_group_parameters(struct training_group *group);

/**
 * Give one group the copy of its best parameters back.
 *
 * @param struct training_group *group
 *   The group, with a copy that `training_save_group_parameters()` made.
 */
void training_restore_group_parameters(struct training_group *group);

#endif // TRAINING_GROUP_H
