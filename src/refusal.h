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
 * @file refusal.h
 * @brief Log why a call is refused, and give the answer of the refused call.
 *
 * In every file, a question whose name ends in `_is_allowed`, `_is_valid` or `_are_valid`
 * logs why the answer is no. Every other question only answers.
 */

#ifndef REFUSAL_H
#define REFUSAL_H

/**
 * The reason of a call without a training. It and the three below stand here, because more than
 * one place gives them.
 */
#define TRAINING_INTERNAL_NO_TRAINING "no training"

/**
 * The reason of a call that couldn't get its memory.
 */
#define TRAINING_INTERNAL_NO_MEMORY "no memory"

/**
 * The reason of a call that has to come before the start.
 */
#define TRAINING_INTERNAL_ALREADY_STARTED "training already started"

/**
 * The reason of a call that has to wait for `training_add_gradient()`.
 */
#define TRAINING_INTERNAL_WAITING_GRADIENT "a gradient was begun and not added"

/**
 * Log a refusal. The text says which reason it was. The logger stays
 * silent until a program adds a destination, so a program that never
 * asks for messages sees nothing.
 *
 * @param const char *reason
 *   One short text for the reason.
 */
void training_internal_log_refusal(const char *reason);

/**
 * Log a refusal and give the status that every refused call returns.
 *
 * @param const char *reason
 *   One short text for the reason.
 *
 * @return int
 *   Always 1.
 */
int training_internal_refuse(const char *reason);

/**
 * Log a refusal and give the answer "no" of a function that answers yes or no.
 *
 * @param const char *reason
 *   One short text for the reason.
 *
 * @return int
 *   Always 0.
 */
int training_internal_answer_no(const char *reason);

#endif // REFUSAL_H
