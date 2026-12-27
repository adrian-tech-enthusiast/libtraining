/**
 * @file state.c
 * @brief Tell which calls a training allows now: after its start, before its finish, and
 *   until a step fails.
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
