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
 * @file training_fixture.c
 * @brief Create the training that the tests share, and give it gradients.
 */

#include <stddef.h>
#include <test.h>
#include "case_name.h"
#include "training_fixture.h"

/** {@inheritdoc} */
const struct training_settings fixture_settings = {.learning_rate = FIXTURE_LEARNING_RATE, .weight_decay = FIXTURE_WEIGHT_DECAY, .patience = 10, .max_epochs = 200};

/** {@inheritdoc} */
const struct fixture_values fixture_first_parameters = {{{1.0, -2.0, 0.5}, {3.0, -1.0}, {4.0, -3.0, 0.25}}};

/** {@inheritdoc} */
const struct fixture_values fixture_gradients = {{{0.5, -0.25, 1.0}, {0.25, -1.0}, {-0.5, 1.0, 0.75}}};

/** {@inheritdoc} */
int fixture_group_size(int group_index) {
  static const int sizes[FIXTURE_GROUPS] = {3, 2, 3};
  return sizes[group_index];
}

/** {@inheritdoc} */
int fixture_group_takes_decay(int group_index) {
  return (group_index == 1) ? 0 : 1;
}

/**
 * Add the three groups to a training.
 *
 * @param struct training_fixture *fixture
 *   The fixture with its training, which may be NULL.
 *
 * @return int
 *   0 on success, 1 when a call was refused.
 */
static int add_groups(struct training_fixture *fixture) {
  for (int i = 0; i < FIXTURE_GROUPS; i++) {
    int size = fixture_group_size(i);
    int takes_decay = fixture_group_takes_decay(i);
    if (training_add_group(fixture->training, fixture->parameters.rows[i], size, takes_decay) != 0) {
      return 1;
    }
  }
  return 0;
}

/** {@inheritdoc} */
int fixture_create(struct training_fixture *fixture, const struct training_settings *settings) {
  fixture->parameters = fixture_first_parameters;
  fixture->training = training_create(settings);
  if (fixture->training == NULL) {
    return 1;
  }
  if (add_groups(fixture) != 0) {
    fixture_destroy(fixture);
    return 1;
  }
  return 0;
}

/** {@inheritdoc} */
int fixture_start(struct training_fixture *fixture, const struct training_settings *settings) {
  if (fixture_create(fixture, settings) != 0) {
    return 1;
  }
  if (training_start(fixture->training) != 0) {
    fixture_destroy(fixture);
    return 1;
  }
  return 0;
}

/** {@inheritdoc} */
int fixture_report_failure(void) {
  return unit_test_report("the training of the test", 0, "it can be made");
}

/** {@inheritdoc} */
void fixture_destroy(struct training_fixture *fixture) {
  training_destroy(fixture->training);
  fixture->training = NULL;
}

/** {@inheritdoc} */
void fixture_write_gradient(double *buffer, int group_index, const struct fixture_values *gradients) {
  for (int i = 0; i < fixture_group_size(group_index); i++) {
    buffer[i] = gradients->rows[group_index][i];
  }
}

/** {@inheritdoc} */
int fixture_add_gradient(struct training_fixture *fixture, int group_index, const struct fixture_values *gradients) {
  double *buffer = training_begin_gradient(fixture->training, group_index);
  if (buffer == NULL) {
    return 1;
  }
  fixture_write_gradient(buffer, group_index, gradients);
  return training_add_gradient(fixture->training, group_index);
}

/** {@inheritdoc} */
int fixture_add_example(struct training_fixture *fixture, const struct fixture_values *gradients) {
  for (int i = 0; i < FIXTURE_GROUPS; i++) {
    if (fixture_add_gradient(fixture, i, gradients) != 0) {
      return 1;
    }
  }
  return 0;
}

/** {@inheritdoc} */
int fixture_step(struct training_fixture *fixture, const struct fixture_values *gradients) {
  if (fixture_add_example(fixture, gradients) != 0) {
    return 1;
  }
  return training_step(fixture->training, 1.0);
}

/** {@inheritdoc} */
int fixture_check_parameters(const char *name, const struct training_fixture *fixture, const struct fixture_values *expected) {
  int failures = 0;
  for (int i = 0; i < FIXTURE_GROUPS; i++) {
    size_t size = (size_t)fixture_group_size(i);
    struct case_name group_name = case_name_with_group(name, i);
    failures += unit_test_identical(group_name.text, fixture->parameters.rows[i], expected->rows[i], size);
  }
  return failures;
}
