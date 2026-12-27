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
static int training_group_index_is_valid(const struct training *training, int group_index) {
  if (group_index < 0 || (size_t)group_index >= training->group_count) {
    return training_internal_answer_no("group index out of range");
  }
  return 1;
}

/**
 * Find one group, and log why there is none.
 *
 * @param struct training *training
 *   The training.
 * @param int group_index
 *   The group, counted from 0.
 *
 * @return struct training_group*
 *   The group, which stays the training's, or NULL when the index is outside
 *   the list.
 */
static struct training_group* training_find_group(struct training *training, int group_index) {
  if (!training_group_index_is_valid(training, group_index)) {
    return NULL;
  }
  return &training->groups[group_index];
}

/** {@inheritdoc} */
double* training_begin_gradient(struct training *training, int group_index) {
  if (!training_internal_learning_is_allowed(training)) {
    return NULL;
  }
  struct training_group *group = training_find_group(training, group_index);
  if (group == NULL) {
    return NULL;
  }
  if (group->has_waiting_gradient != 0) {
    training_internal_log_refusal("a gradient was begun and not added");
    return NULL;
  }
  return training_internal_group_begin_gradient(group);
}

/** {@inheritdoc} */
int training_add_gradient(struct training *training, int group_index) {
  if (!training_internal_learning_is_allowed(training)) {
    return 1;
  }
  struct training_group *group = training_find_group(training, group_index);
  if (group == NULL) {
    return 1;
  }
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
static int training_all_groups_have_gradient(const struct training *training) {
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
static int training_groups_have_equal_counts(const struct training *training) {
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
static int training_step_is_allowed(const struct training *training, double divisor) {
  if (!training_internal_learning_is_allowed(training)) {
    return 0;
  }
  if (!training_internal_divisor_is_valid(divisor)) {
    return 0;
  }
  if (!training_all_groups_have_gradient(training)) {
    return training_internal_answer_no("a group has no gradient");
  }
  if (training_internal_has_waiting_gradient(training)) {
    return training_internal_answer_no("a gradient was begun and not added");
  }
  if (!training_groups_have_equal_counts(training)) {
    return training_internal_answer_no("the groups have different numbers of gradients");
  }
  return 1;
}

/**
 * Take one step on every group, in the order they were added, until one is refused.
 *
 * @param struct training *training
 *   The training, where every group has a gradient.
 * @param double divisor
 *   What each sum is divided by, finite and positive.
 *
 * @return int
 *   0 on success, 1 when `adamw_step()` refuses a group. The groups before it have
 *   stepped then, and the groups after it haven't.
 */
static int training_step_groups(struct training *training, double divisor) {
  for (size_t i = 0; i < training->group_count; i++) {
    if (training_internal_group_step(&training->groups[i], divisor) != 0) {
      return 1;
    }
  }
  return 0;
}

/** {@inheritdoc} */
int training_step(struct training *training, double divisor) {
  if (!training_step_is_allowed(training, divisor)) {
    return 1;
  }
  if (training_step_groups(training, divisor) != 0) {
    training->has_failed_step = 1;
    return training_internal_refuse("adamw_step() refused a gradient or a parameter");
  }
  return 0;
}

/** {@inheritdoc} */
const double* training_last_step_gradient(const struct training *training, int group_index) {
  if (!training_internal_use_is_allowed(training)) {
    return NULL;
  }
  if (!training_group_index_is_valid(training, group_index)) {
    return NULL;
  }
  const struct training_group *group = &training->groups[group_index];
  if (group->has_step_gradient == 0) {
    training_internal_log_refusal("no step since the last gradient");
    return NULL;
  }
  return group->gradient_sum;
}
