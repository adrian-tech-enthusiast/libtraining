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
 * @file arguments.h
 * @brief Tell whether the values that a caller gives are right, each call on its own. Whether
 *   the call comes at the right time is a question for state.h.
 */

#ifndef ARGUMENTS_H
#define ARGUMENTS_H

#include <stddef.h>
#include "../include/training.h"

/**
 * Tell whether a training can be created with these settings, and log why not.
 *
 * @param const struct training_settings *settings
 *   The settings; NULL is refused.
 *
 * @return int
 *   1 when they are valid, otherwise 0.
 */
int training_internal_settings_are_valid(const struct training_settings *settings);

/**
 * Tell whether three values describe a group, and log why not.
 *
 * @param const double *parameters
 *   The group's parameters.
 * @param int parameter_count
 *   The number of parameter values in the group.
 * @param int use_weight_decay
 *   The decay flag of the group.
 *
 * @return int
 *   1 when they do, otherwise 0.
 */
int training_internal_group_values_are_valid(const double *parameters, int parameter_count, int use_weight_decay);

/**
 * Tell whether `training_step()` can divide the sums by a number, and log why not.
 *
 * @param double divisor
 *   The number.
 *
 * @return int
 *   1 when it can, otherwise 0.
 */
int training_internal_step_divisor_is_valid(double divisor);

/**
 * Tell whether an example of a loop gave a right part of the divisor, and log why not.
 *
 * @param double divisor
 *   The part.
 *
 * @return int
 *   1 when it did, otherwise 0.
 */
int training_internal_example_divisor_is_valid(double divisor);

/**
 * Tell whether a loop has examples that can be added, and log why not.
 *
 * @param const struct training_loop *loop
 *   The loop; NULL is refused.
 *
 * @return int
 *   1 when it has, otherwise 0.
 */
int training_internal_examples_are_valid(const struct training_loop *loop);

/**
 * Tell whether a batch lies inside the examples of a loop, and log why not.
 *
 * @param const struct training_loop *loop
 *   The loop, with its examples.
 * @param size_t first
 *   The place of the first example in the order.
 * @param size_t count
 *   The number of examples in the batch.
 *
 * @return int
 *   1 when it does, otherwise 0.
 */
int training_internal_batch_is_valid(const struct training_loop *loop, size_t first, size_t count);

/**
 * Tell whether a loop has everything for whole epochs, and log why not.
 *
 * @param const struct training_loop *loop
 *   The loop; NULL is refused.
 *
 * @return int
 *   1 when it has, otherwise 0.
 */
int training_internal_loop_is_valid(const struct training_loop *loop);

#endif // ARGUMENTS_H
