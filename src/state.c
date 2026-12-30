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
 * @file state.c
 * @brief Tell how far a training is: after its start, before its finish, until a step fails,
 *   and between two batches.
 */

#include <stddef.h>
#include "refusal.h"
#include "state.h"

/**
 * Give the reason why a call can't read what the start allocated.
 *
 * @param const struct training *training
 *   The training, or NULL.
 *
 * @return const char*
 *   The reason, or NULL when it can.
 */
static const char* reason_against_reading(const struct training *training) {
  if (training == NULL) {
    return TRAINING_INTERNAL_NO_TRAINING;
  }
  if (training->is_started == 0) {
    return "training not started";
  }
  return NULL;
}

/**
 * Give the reason why a call can't bring the best parameters back.
 *
 * @param const struct training *training
 *   The training, or NULL.
 *
 * @return const char*
 *   The reason, or NULL when it can.
 */
static const char* reason_against_restoring(const struct training *training) {
  const char *reason = reason_against_reading(training);
  if (reason != NULL) {
    return reason;
  }
  if (training->is_finished != 0) {
    return "training already finished";
  }
  return NULL;
}

/**
 * Give the reason why a training takes no gradient, no step and no epoch any more.
 *
 * @param const struct training *training
 *   The training, or NULL.
 *
 * @return const char*
 *   The reason, or NULL when it does.
 */
static const char* reason_against_learning(const struct training *training) {
  const char *reason = reason_against_restoring(training);
  if (reason != NULL) {
    return reason;
  }
  if (training->has_failed_step != 0) {
    return "training ended by a failed step";
  }
  return NULL;
}

/**
 * Answer a question by the reason against it, and log the reason.
 *
 * @param const char *reason
 *   The reason, or NULL when there is none.
 *
 * @return int
 *   1 without a reason, otherwise 0.
 */
static int answer_by_reason(const char *reason) {
  if (reason != NULL) {
    return training_internal_answer_no(reason);
  }
  return 1;
}

/** {@inheritdoc} */
int training_internal_reading_is_allowed(const struct training *training) {
  const char *reason = reason_against_reading(training);
  return answer_by_reason(reason);
}

/** {@inheritdoc} */
int training_internal_restoring_is_allowed(const struct training *training) {
  const char *reason = reason_against_restoring(training);
  return answer_by_reason(reason);
}

/** {@inheritdoc} */
int training_internal_learning_is_allowed(const struct training *training) {
  const char *reason = reason_against_learning(training);
  return answer_by_reason(reason);
}

/** {@inheritdoc} */
int training_internal_still_learns(const struct training *training) {
  const char *reason = reason_against_learning(training);
  return reason == NULL;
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
int training_internal_leaving_batch_is_allowed(const struct training *training) {
  if (training_internal_has_waiting_gradient(training)) {
    return training_internal_answer_no(TRAINING_INTERNAL_WAITING_GRADIENT);
  }
  if (has_unstepped_gradient(training)) {
    return training_internal_answer_no("a gradient was added and not stepped");
  }
  return 1;
}
