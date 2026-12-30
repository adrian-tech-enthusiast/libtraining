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
 * @file group.c
 * @brief One group of parameters: its memory, the sum of its gradients, its step,
 *   and the copy of its best parameters.
 */

#include <float.h>
#include <stddef.h>
#include <adamw.h>
#include <allocator.h>
#include <num.h>
#include "group.h"

/**
 * What this file assumes about the machine. A compiler that has it otherwise stops here
 * with the message.
 */
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libtraining needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/** {@inheritdoc} */
void training_internal_group_initialize(struct training_group *group, double *parameters, int parameter_count, int use_weight_decay) {
  group->parameters = parameters;
  group->parameter_count = parameter_count;
  group->use_weight_decay = use_weight_decay;
  group->gradient_sum = NULL;
  group->gradient = NULL;
  group->best_parameters = NULL;
  group->state = NULL;
  group->gradient_count = 0;
  group->has_waiting_gradient = 0;
  group->has_step_gradient = 0;
}

/** {@inheritdoc} */
int training_internal_group_overlaps(const struct training_group *group, const double *parameters, int parameter_count) {
  size_t group_size = (size_t)group->parameter_count * sizeof(double);
  size_t size = (size_t)parameter_count * sizeof(double);
  return allocator_blocks_overlap(group->parameters, group_size, parameters, size);
}

/**
 * Allocate the arrays of one group's workspace, all at zero.
 *
 * @param struct training_group *group
 *   The group.
 *
 * @return int
 *   0 on success, 1 when the memory is missing. The arrays that were allocated
 *   stay with the group then.
 */
static int allocate_group_arrays(struct training_group *group) {
  size_t count = (size_t)group->parameter_count;
  group->gradient_sum = allocator_allocate_zeroed(count, sizeof(double));
  group->gradient = allocator_allocate_zeroed(count, sizeof(double));
  group->best_parameters = allocator_allocate_zeroed(count, sizeof(double));
  if (group->gradient_sum == NULL || group->gradient == NULL || group->best_parameters == NULL) {
    return 1;
  }
  return 0;
}

/**
 * Create the AdamW state of one group, with the weight decay that the group
 * takes: the settings' value or 0.
 *
 * @param const struct training_group *group
 *   The group.
 * @param const struct training_settings *settings
 *   The settings of the training.
 *
 * @return struct adamw_state*
 *   The state, which `adamw_state_destroy()` frees, or NULL when the memory is
 *   missing.
 */
static struct adamw_state* create_group_state(const struct training_group *group, const struct training_settings *settings) {
  struct adamw_settings group_settings = {.learning_rate = settings->learning_rate, .weight_decay = 0.0};
  if (group->use_weight_decay != 0) {
    group_settings.weight_decay = settings->weight_decay;
  }
  return adamw_state_create(group->parameter_count, &group_settings);
}

/** {@inheritdoc} */
int training_internal_group_allocate_workspace(struct training_group *group, const struct training_settings *settings) {
  if (allocate_group_arrays(group) != 0) {
    return 1;
  }
  group->state = create_group_state(group, settings);
  if (group->state == NULL) {
    return 1;
  }
  return 0;
}

/** {@inheritdoc} */
void training_internal_group_free_workspace(struct training_group *group) {
  allocator_free(group->gradient_sum);
  group->gradient_sum = NULL;
  allocator_free(group->gradient);
  group->gradient = NULL;
  allocator_free(group->best_parameters);
  group->best_parameters = NULL;
  adamw_state_destroy(group->state);
  group->state = NULL;
}

/**
 * Begin a batch for one group: clear its sum, which still holds the gradient of
 * the last step.
 *
 * @param struct training_group *group
 *   The group.
 */
static void begin_group_batch(struct training_group *group) {
  num_fill(0.0, group->gradient_sum, (size_t)group->parameter_count);
  group->has_step_gradient = 0;
}

/** {@inheritdoc} */
double* training_internal_group_begin_gradient(struct training_group *group) {
  num_fill(0.0, group->gradient, (size_t)group->parameter_count);
  group->has_waiting_gradient = 1;
  return group->gradient;
}

/** {@inheritdoc} */
void training_internal_group_add_gradient(struct training_group *group) {
  if (group->gradient_count == 0) {
    begin_group_batch(group);
  }
  num_add(group->gradient_sum, group->gradient, group->gradient_sum, (size_t)group->parameter_count);
  group->gradient_count = group->gradient_count + 1;
  group->has_waiting_gradient = 0;
}

/** {@inheritdoc} */
void training_internal_group_divide_sum(struct training_group *group, double divisor) {
  num_divide(divisor, group->gradient_sum, group->gradient_sum, (size_t)group->parameter_count);
}

/** {@inheritdoc} */
int training_internal_group_can_step(const struct training_group *group) {
  return adamw_can_step(group->state, group->parameters, group->gradient_sum);
}

/** {@inheritdoc} */
void training_internal_group_step(struct training_group *group) {
  // It can't refuse: training_internal_group_can_step() has asked the same question before.
  (void)adamw_step(group->state, group->parameters, group->gradient_sum);
  group->gradient_count = 0;
  group->has_step_gradient = 1;
}

/** {@inheritdoc} */
void training_internal_group_save_parameters(struct training_group *group) {
  num_copy(group->parameters, group->best_parameters, (size_t)group->parameter_count);
}

/** {@inheritdoc} */
void training_internal_group_restore_parameters(struct training_group *group) {
  num_copy(group->best_parameters, group->parameters, (size_t)group->parameter_count);
}
