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
 * @file arguments.c
 * @brief Look at what a caller gives: the settings, the values of a group, the divisor of a
 *   step, and a loop with its batches.
 */

#include <stddef.h>
#include <adamw.h>
#include <num.h>
#include "arguments.h"
#include "refusal.h"

/**
 * Tell whether each step keeps a part of a parameter. It multiplies a parameter by
 * 1 - learning_rate * weight_decay, and that is 0 or negative when the product is
 * 1 or above.
 *
 * @param const struct training_settings *settings
 *   The settings, whose two rates are valid each on its own.
 *
 * @return int
 *   1 when it does, otherwise 0.
 */
static int decay_keeps_a_part(const struct training_settings *settings) {
  double decay_share = settings->learning_rate * settings->weight_decay;
  return decay_share < 1.0;
}

/**
 * Tell whether `adamw_state_create()` takes the learning rate and the weight decay,
 * and log why not.
 *
 * @param const struct training_settings *settings
 *   The settings.
 *
 * @return int
 *   1 when it does, otherwise 0.
 */
static int rates_are_valid(const struct training_settings *settings) {
  if (!num_is_finite_positive(settings->learning_rate)) {
    return training_internal_answer_no("learning rate is not finite or not positive");
  }
  if (settings->learning_rate > ADAMW_LARGEST_LEARNING_RATE) {
    return training_internal_answer_no("learning rate is above ADAMW_LARGEST_LEARNING_RATE");
  }
  if (!num_is_finite_non_negative(settings->weight_decay)) {
    return training_internal_answer_no("weight decay is not finite or negative");
  }
  if (!decay_keeps_a_part(settings)) {
    return training_internal_answer_no("learning rate times weight decay is 1 or above");
  }
  return 1;
}

/** {@inheritdoc} */
int training_internal_settings_are_valid(const struct training_settings *settings) {
  if (settings == NULL) {
    return training_internal_answer_no("no settings");
  }
  if (!rates_are_valid(settings)) {
    return 0;
  }
  if (settings->patience < 1) {
    return training_internal_answer_no("patience below 1");
  }
  if (settings->max_epochs < 1) {
    return training_internal_answer_no("max epochs below 1");
  }
  return 1;
}

/** {@inheritdoc} */
int training_internal_group_values_are_valid(const double *parameters, int parameter_count, int use_weight_decay) {
  if (parameters == NULL) {
    return training_internal_answer_no("no parameters");
  }
  if (parameter_count <= 0) {
    return training_internal_answer_no("parameter count below 1");
  }
  if (use_weight_decay != 0 && use_weight_decay != 1) {
    return training_internal_answer_no("use_weight_decay is neither 0 nor 1");
  }
  return 1;
}

/** {@inheritdoc} */
int training_internal_step_divisor_is_valid(double divisor) {
  if (!num_is_finite_positive(divisor)) {
    return training_internal_answer_no("the divisor of the step is not finite or not positive");
  }
  return 1;
}

/** {@inheritdoc} */
int training_internal_example_divisor_is_valid(double divisor) {
  if (!num_is_finite_positive(divisor)) {
    return training_internal_answer_no("the divisor of an example is not finite or not positive");
  }
  return 1;
}

/** {@inheritdoc} */
int training_internal_examples_are_valid(const struct training_loop *loop) {
  if (loop == NULL) {
    return training_internal_answer_no("no loop");
  }
  if (loop->example_count == 0) {
    return training_internal_answer_no("a loop without an example");
  }
  if (loop->order == NULL) {
    return training_internal_answer_no("no order of the examples");
  }
  if (loop->add_example == NULL) {
    return training_internal_answer_no("no function that adds an example");
  }
  return 1;
}

/** {@inheritdoc} */
int training_internal_batch_is_valid(const struct training_loop *loop, size_t first, size_t count) {
  if (count == 0) {
    return training_internal_answer_no("a batch without an example");
  }
  if (first >= loop->example_count || count > loop->example_count - first) {
    return training_internal_answer_no("the batch runs past the last example");
  }
  return 1;
}

/** {@inheritdoc} */
int training_internal_loop_is_valid(const struct training_loop *loop) {
  if (!training_internal_examples_are_valid(loop)) {
    return 0;
  }
  if (loop->batch_size == 0) {
    return training_internal_answer_no("a batch size of 0");
  }
  if (loop->compute_loss == NULL) {
    return training_internal_answer_no("no function that computes the loss");
  }
  return 1;
}
