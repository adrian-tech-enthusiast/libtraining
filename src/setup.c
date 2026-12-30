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
 * @brief Make a training: create it, add its groups, start it, and free it.
 */

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <allocator.h>
#include "../include/training.h"
#include "arguments.h"
#include "group.h"
#include "refusal.h"
#include "state.h"

/**
 * What this file assumes about the machine. A compiler that has it otherwise stops here
 * with the message.
 */
_Static_assert(INT_MAX == 2147483647, "libtraining needs an int of 32 bits: it counts the values of a group");

/**
 * Set the first state of a training: no groups, not started, no epoch counted.
 *
 * @param struct training *training
 *   The training.
 * @param const struct training_settings *settings
 *   The settings to copy, valid.
 */
static void initialize(struct training *training, const struct training_settings *settings) {
  training->settings = *settings;
  training->groups = NULL;
  training->group_count = 0;
  training->group_capacity = 0;
  training->is_started = 0;
  training->epoch_count = 0;
  training->epochs_since_best = 0;
  training->best_loss = INFINITY;
  training->has_best = 0;
  training->is_finished = 0;
  training->has_failed_step = 0;
}

/**
 * Allocate a training in its first state.
 *
 * @param const struct training_settings *settings
 *   The settings, valid.
 *
 * @return struct training*
 *   The training, or NULL when the memory is missing, which is logged.
 */
static struct training* create_initialized(const struct training_settings *settings) {
  struct training *training = allocator_allocate(1, sizeof(*training));
  if (training == NULL) {
    training_internal_log_refusal(TRAINING_INTERNAL_NO_MEMORY);
    return NULL;
  }
  initialize(training, settings);
  return training;
}

/** {@inheritdoc} */
struct training* training_create(const struct training_settings *settings) {
  if (!training_internal_settings_are_valid(settings)) {
    return NULL;
  }
  return create_initialized(settings);
}

/**
 * Free the workspace of every group. The groups stay in the list.
 *
 * @param struct training *training
 *   The training.
 */
static void free_workspaces(struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    training_internal_group_free_workspace(&training->groups[i]);
  }
}

/** {@inheritdoc} */
void training_destroy(struct training *training) {
  if (training == NULL) {
    return;
  }
  free_workspaces(training);
  allocator_free(training->groups);
  allocator_free(training);
}

/** {@inheritdoc} */
int training_count_parameters(const struct training *training) {
  // NULL and a training with no groups both count as 0.
  if (training == NULL) {
    return 0;
  }
  int total = 0;
  for (size_t i = 0; i < training->group_count; i++) {
    total = total + training->groups[i].parameter_count;
  }
  return total;
}

/**
 * Tell whether an int still holds the number of all parameters when a group
 * joins.
 *
 * @param const struct training *training
 *   The training.
 * @param int parameter_count
 *   The number of parameter values in the new group, at least 1.
 *
 * @return int
 *   1 when it does, otherwise 0.
 */
static int parameters_fit_an_int(const struct training *training, int parameter_count) {
  int remaining_count = INT_MAX - training_count_parameters(training);
  return parameter_count <= remaining_count;
}

/**
 * Tell whether an array shares a value with a group that was added before.
 *
 * @param const struct training *training
 *   The training.
 * @param const double *parameters
 *   The array.
 * @param int parameter_count
 *   How many values it holds.
 *
 * @return int
 *   1 when it does, otherwise 0.
 */
static int has_group_that_overlaps(const struct training *training, const double *parameters, int parameter_count) {
  for (size_t i = 0; i < training->group_count; i++) {
    if (training_internal_group_overlaps(&training->groups[i], parameters, parameter_count)) {
      return 1;
    }
  }
  return 0;
}

/**
 * Tell whether `training_add_group()` may add this group, and log why not.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 * @param const double *parameters
 *   The group's parameters.
 * @param int parameter_count
 *   The number of parameter values in the group.
 * @param int use_weight_decay
 *   The decay flag of the group.
 *
 * @return int
 *   1 when it may, otherwise 0.
 */
static int add_group_is_allowed(const struct training *training, const double *parameters, int parameter_count, int use_weight_decay) {
  if (training == NULL) {
    return training_internal_answer_no(TRAINING_INTERNAL_NO_TRAINING);
  }
  if (!training_internal_group_values_are_valid(parameters, parameter_count, use_weight_decay)) {
    return 0;
  }
  if (training->is_started != 0) {
    return training_internal_answer_no(TRAINING_INTERNAL_ALREADY_STARTED);
  }
  if (!parameters_fit_an_int(training, parameter_count)) {
    return training_internal_answer_no("total would pass INT_MAX");
  }
  if (has_group_that_overlaps(training, parameters, parameter_count)) {
    return training_internal_answer_no("parameters overlap a group");
  }
  return 1;
}

/**
 * Append a group to the list, which has room for it.
 *
 * @param struct training *training
 *   The training.
 * @param double *parameters
 *   The group's parameters.
 * @param int parameter_count
 *   The number of parameter values in the group.
 * @param int use_weight_decay
 *   The decay flag of the group.
 */
static void append_group(struct training *training, double *parameters, int parameter_count, int use_weight_decay) {
  struct training_group *new_group = &training->groups[training->group_count];
  training_internal_group_initialize(new_group, parameters, parameter_count, use_weight_decay);
  training->group_count = training->group_count + 1;
}

/** {@inheritdoc} */
int training_add_group(struct training *training, double *parameters, int parameter_count, int use_weight_decay) {
  if (!add_group_is_allowed(training, parameters, parameter_count, use_weight_decay)) {
    return 1;
  }
  struct training_group *groups = allocator_make_room(training->groups, training->group_count, &training->group_capacity, sizeof(*groups));
  if (groups == NULL) {
    return training_internal_refuse(TRAINING_INTERNAL_NO_MEMORY);
  }
  training->groups = groups;
  append_group(training, parameters, parameter_count, use_weight_decay);
  return 0;
}

/**
 * Tell whether `training_start()` may start this training, and log why not.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 *
 * @return int
 *   1 when it may, otherwise 0.
 */
static int start_is_allowed(const struct training *training) {
  if (training == NULL) {
    return training_internal_answer_no(TRAINING_INTERNAL_NO_TRAINING);
  }
  if (training->is_started != 0) {
    return training_internal_answer_no(TRAINING_INTERNAL_ALREADY_STARTED);
  }
  if (training->group_count == 0) {
    return training_internal_answer_no("no groups");
  }
  return 1;
}

/**
 * Allocate the workspace of every group, or of none.
 *
 * @param struct training *training
 *   The training.
 *
 * @return int
 *   0 on success, 1 when the memory is missing. No group has a workspace then.
 */
static int allocate_workspaces(struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    if (training_internal_group_allocate_workspace(&training->groups[i], &training->settings) != 0) {
      free_workspaces(training);
      return 1;
    }
  }
  return 0;
}

/** {@inheritdoc} */
int training_start(struct training *training) {
  if (!start_is_allowed(training)) {
    return 1;
  }
  if (allocate_workspaces(training) != 0) {
    return training_internal_refuse(TRAINING_INTERNAL_NO_MEMORY);
  }
  training->is_started = 1;
  return 0;
}
