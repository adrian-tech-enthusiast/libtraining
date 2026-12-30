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
 * @file adamw_reference.h
 * @brief AdamW written down a second time, straight from the paper, so that the
 *   tests compare the training with something else than its own libraries.
 */

#ifndef ADAMW_REFERENCE_H
#define ADAMW_REFERENCE_H

#include "training_fixture.h"

/**
 * The parameters that the fixture has to have, and what AdamW remembers of them.
 */
struct adamw_reference {

  /**
   * The expected parameters.
   *
   * @var struct fixture_values parameters.
   */
  struct fixture_values parameters;

  /**
   * The moving mean of the gradients.
   *
   * @var struct fixture_values first_moment.
   */
  struct fixture_values first_moment;

  /**
   * The moving mean of the squared gradients.
   *
   * @var struct fixture_values second_moment.
   */
  struct fixture_values second_moment;

  /**
   * The number of steps that were taken.
   *
   * @var int step_count.
   */
  int step_count;
};

/**
 * Start with the first parameters of the fixture, before any step.
 *
 * @param struct adamw_reference *reference
 *   The reference.
 */
void adamw_reference_start(struct adamw_reference *reference);

/**
 * Take one step, with the rates of the shared settings.
 *
 * @param struct adamw_reference *reference
 *   The reference.
 * @param const struct fixture_values *mean_gradients
 *   The mean gradient of the batch.
 *
 * @see https://arxiv.org/abs/1711.05101
 *   Loshchilov and Hutter, 2019, algorithm 2.
 */
void adamw_reference_step(struct adamw_reference *reference, const struct fixture_values *mean_gradients);

#endif // ADAMW_REFERENCE_H
