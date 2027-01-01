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
 * @file plain_training.h
 * @brief A whole training as a program would write it without this library.
 */

#ifndef PLAIN_TRAINING_H
#define PLAIN_TRAINING_H

#include <stdbool.h>
#include "../include/training.h"
#include "test_program.h"

/**
 * Train the model of a program with plain loops, and give it the best parameters back.
 *
 * @param struct test_program *program
 *   The program, without a mistake.
 * @param const struct training_settings *settings
 *   The settings.
 * @param bool keeps_order
 *   true when the examples come in the order 0, 1, 2 and so on.
 * @param struct training_progress *progress_out
 *   Receives the epochs and the best one.
 *
 * @return bool
 *   true when each step was taken; otherwise false.
 */
bool train_plainly(struct test_program *program, const struct training_settings *settings, bool keeps_order, struct training_progress *progress_out);

#endif // PLAIN_TRAINING_H
