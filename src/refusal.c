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
 * @file refusal.c
 * @brief Log why a call is refused, and give the answer of the refused call.
 */

#include <logger.h>
#include "refusal.h"

/** {@inheritdoc} */
void training_internal_log_refusal(const char *reason) {
  logger_log(LOGGER_ERROR, "training", reason);
}

/** {@inheritdoc} */
int training_internal_refuse(const char *reason) {
  training_internal_log_refusal(reason);
  return 1;
}

/** {@inheritdoc} */
int training_internal_answer_no(const char *reason) {
  training_internal_log_refusal(reason);
  return 0;
}
