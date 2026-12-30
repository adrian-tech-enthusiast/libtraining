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
 * @file adamw_reference.c
 * @brief AdamW straight from the paper, one parameter at a time.
 */

#include <math.h>
#include <adamw.h>
#include "adamw_reference.h"

/** {@inheritdoc} */
void adamw_reference_start(struct adamw_reference *reference) {
  *reference = (struct adamw_reference){.parameters = fixture_first_parameters};
}

/**
 * Take the step of one parameter.
 *
 * @param struct adamw_reference *reference
 *   The reference, whose step count has this step already.
 * @param int group_index
 *   The group of the parameter.
 * @param int i
 *   Its place in the group.
 * @param double gradient
 *   Its mean gradient.
 */
static void step_parameter(struct adamw_reference *reference, int group_index, int i, double gradient) {
  double *parameter = &reference->parameters.rows[group_index][i];
  double *first_moment = &reference->first_moment.rows[group_index][i];
  double *second_moment = &reference->second_moment.rows[group_index][i];
  *first_moment = ADAMW_BETA1 * *first_moment + (1.0 - ADAMW_BETA1) * gradient;
  *second_moment = ADAMW_BETA2 * *second_moment + (1.0 - ADAMW_BETA2) * gradient * gradient;

  // Both means start at 0. The first steps correct them for that.
  double corrected_first = *first_moment / (1.0 - pow(ADAMW_BETA1, reference->step_count));
  double corrected_second = *second_moment / (1.0 - pow(ADAMW_BETA2, reference->step_count));

  double weight_decay = (fixture_group_takes_decay(group_index) != 0) ? FIXTURE_WEIGHT_DECAY : 0.0;
  double decayed = *parameter * (1.0 - FIXTURE_LEARNING_RATE * weight_decay);
  *parameter = decayed - FIXTURE_LEARNING_RATE * corrected_first / (sqrt(corrected_second) + ADAMW_EPSILON);
}

/** {@inheritdoc} */
void adamw_reference_step(struct adamw_reference *reference, const struct fixture_values *mean_gradients) {
  reference->step_count = reference->step_count + 1;
  for (int group_index = 0; group_index < FIXTURE_GROUPS; group_index++) {
    for (int i = 0; i < fixture_group_size(group_index); i++) {
      step_parameter(reference, group_index, i, mean_gradients->rows[group_index][i]);
    }
  }
}
