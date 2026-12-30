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
 * @file refusal_log.h
 * @brief Checks the reason that the library logs for a refusal, and not only that there
 *   was one.
 */

#ifndef REFUSAL_LOG_H
#define REFUSAL_LOG_H

/**
 * Listen to everything that is logged from here on.
 *
 * @return int
 *   0 on success, 1 when the logger takes no more destinations.
 */
int refusal_log_start(void);

/**
 * Forget what was logged, before a test whose messages nobody looks at.
 */
void refusal_log_clear(void);

/**
 * Check that a call was refused, and that it logged this reason and nothing else
 * since the last check. So a message of a call in between, which should have
 * succeeded in silence, shows too.
 *
 * @param const char *call
 *   The name of the call, such as "training_add_group()".
 * @param int is_refused
 *   1 when the call returned what a refusal returns, otherwise 0.
 * @param const char *reason
 *   The text that it has to log.
 * @param const char *name
 *   What is wrong with the call, for the pass or fail line.
 *
 * @return int
 *   The number of failures: 0 to 2.
 */
int check_refusal(const char *call, int is_refused, const char *reason, const char *name);

/**
 * Check that nothing was logged since the last check.
 *
 * @param const char *name
 *   What has just happened, for the pass or fail line.
 *
 * @return int
 *   The number of failures: 0 or 1.
 */
int check_silence(const char *name);

#endif // REFUSAL_LOG_H
