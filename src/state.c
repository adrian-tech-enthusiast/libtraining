/**
 * @file state.c
 * @brief Tell which calls a training allows now: after its start, before its finish, until a
 *   step fails, and between two batches.
 */

#include <stddef.h>
#include "refusal.h"
#include "state.h"

/** {@inheritdoc} */
int training_internal_use_is_allowed(const struct training *training) {
  if (training == NULL) {
    return training_internal_answer_no("no training");
  }
  if (training->is_started == 0) {
    return training_internal_answer_no("training not started");
  }
  return 1;
}

/** {@inheritdoc} */
int training_internal_change_is_allowed(const struct training *training) {
  if (!training_internal_use_is_allowed(training)) {
    return 0;
  }
  if (training->is_finished != 0) {
    return training_internal_answer_no("training already finished");
  }
  return 1;
}

/** {@inheritdoc} */
int training_internal_learning_is_allowed(const struct training *training) {
  if (!training_internal_change_is_allowed(training)) {
    return 0;
  }
  if (training->has_failed_step != 0) {
    return training_internal_answer_no("training ended by a failed step");
  }
  return 1;
}

/** {@inheritdoc} */
int training_internal_has_waiting_gradient(const struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    if (training->groups[i].has_waiting_gradient != 0) {
      return 1;
    }
  }
  return 0;
}

/**
 * Tell whether a group has a gradient that was added and not stepped yet.
 *
 * @param const struct training *training
 *   The training.
 *
 * @return int
 *   1 when a group has one, otherwise 0.
 */
static int has_unstepped_gradient(const struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    if (training->groups[i].gradient_count != 0) {
      return 1;
    }
  }
  return 0;
}

/** {@inheritdoc} */
int training_internal_end_of_batch_is_valid(const struct training *training) {
  if (training_internal_has_waiting_gradient(training)) {
    return training_internal_answer_no("a gradient was begun and not added");
  }
  if (has_unstepped_gradient(training)) {
    return training_internal_answer_no("a gradient was added and not stepped");
  }
  return 1;
}
