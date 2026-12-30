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
 * @file training_fixture.h
 * @brief The training that the tests share: three groups with 3, 2 and 3 values.
 *
 * Two groups have the same size, so a group that is stepped with another one's
 * size or buffer gives wrong numbers. The second group takes no weight decay.
 */

#ifndef TRAINING_FIXTURE_H
#define TRAINING_FIXTURE_H

#include "../include/training.h"

/**
 * The number of groups.
 */
#define FIXTURE_GROUPS 3

/**
 * The number of values of the largest group.
 */
#define FIXTURE_LARGEST_GROUP 3

/**
 * The two rates of the shared settings.
 */
#define FIXTURE_LEARNING_RATE 0.1
#define FIXTURE_WEIGHT_DECAY 0.01

/**
 * One number for each parameter: the parameters themselves, or their gradients.
 */
struct fixture_values {

  /**
   * A row for each group. A group with fewer values leaves the end of its row.
   *
   * @var double rows[FIXTURE_GROUPS][FIXTURE_LARGEST_GROUP].
   */
  double rows[FIXTURE_GROUPS][FIXTURE_LARGEST_GROUP];
};

/**
 * A training with its parameters. It has to stay in its place until
 * `fixture_destroy()`, because the training keeps the addresses of the rows.
 */
struct training_fixture {

  /**
   * The training under test.
   *
   * @var struct training *training.
   */
  struct training *training;

  /**
   * The parameters that it trains.
   *
   * @var struct fixture_values parameters.
   */
  struct fixture_values parameters;
};

/**
 * The settings of a test that needs no others.
 */
extern const struct training_settings fixture_settings;

/**
 * The parameters that every fixture starts with.
 */
extern const struct fixture_values fixture_first_parameters;

/**
 * The gradients of a test that needs no others.
 */
extern const struct fixture_values fixture_gradients;

/**
 * Give the number of values of a group.
 *
 * @param int group_index
 *   The group, counted from 0.
 *
 * @return int
 *   The number of values.
 */
int fixture_group_size(int group_index);

/**
 * Tell whether a group takes the weight decay.
 *
 * @param int group_index
 *   The group, counted from 0.
 *
 * @return int
 *   1 when it does, 0 when its weight decay is 0.
 */
int fixture_group_takes_decay(int group_index);

/**
 * Create the training and add its groups, without starting it.
 *
 * @param struct training_fixture *fixture
 *   Receives the training and its first parameters.
 * @param const struct training_settings *settings
 *   The settings.
 *
 * @return int
 *   0 on success. 1 when a call was refused, and nothing is left to free then.
 */
int fixture_create(struct training_fixture *fixture, const struct training_settings *settings);

/**
 * Create the training, add its groups, and start it.
 *
 * @param struct training_fixture *fixture
 *   Receives the training and its first parameters.
 * @param const struct training_settings *settings
 *   The settings.
 *
 * @return int
 *   0 on success. 1 when a call was refused, and nothing is left to free then.
 */
int fixture_start(struct training_fixture *fixture, const struct training_settings *settings);

/**
 * Report that a fixture couldn't be made, which fails the test.
 *
 * @return int
 *   Always 1.
 */
int fixture_report_failure(void);

/**
 * Free the training.
 *
 * @param struct training_fixture *fixture
 *   The fixture.
 */
void fixture_destroy(struct training_fixture *fixture);

/**
 * Write the gradient of one group into its buffer.
 *
 * @param double *buffer
 *   The buffer that `training_begin_gradient()` gave.
 * @param int group_index
 *   The group, counted from 0.
 * @param const struct fixture_values *gradients
 *   The gradients of all groups, of which this group takes its row.
 */
void fixture_write_gradient(double *buffer, int group_index, const struct fixture_values *gradients);

/**
 * Add the gradient of one example to one group.
 *
 * @param struct training_fixture *fixture
 *   The fixture, started.
 * @param int group_index
 *   The group, counted from 0.
 * @param const struct fixture_values *gradients
 *   The gradients of all groups, of which this group takes its row.
 *
 * @return int
 *   0 on success, 1 when a call was refused.
 */
int fixture_add_gradient(struct training_fixture *fixture, int group_index, const struct fixture_values *gradients);

/**
 * Add the gradients of one example to every group.
 *
 * @param struct training_fixture *fixture
 *   The fixture, started.
 * @param const struct fixture_values *gradients
 *   The gradients.
 *
 * @return int
 *   0 on success, 1 when a call was refused.
 */
int fixture_add_example(struct training_fixture *fixture, const struct fixture_values *gradients);

/**
 * Take one step with a batch of one example.
 *
 * @param struct training_fixture *fixture
 *   The fixture, started.
 * @param const struct fixture_values *gradients
 *   The gradients of the example.
 *
 * @return int
 *   0 on success, 1 when a call was refused.
 */
int fixture_step(struct training_fixture *fixture, const struct fixture_values *gradients);

/**
 * Check that every group has exactly these parameters, bit for bit.
 *
 * @param const char *name
 *   What has just happened, for the pass or fail lines: each group has one.
 * @param const struct training_fixture *fixture
 *   The fixture.
 * @param const struct fixture_values *expected
 *   The parameters that it has to have.
 *
 * @return int
 *   The number of groups with another value.
 */
int fixture_check_parameters(const char *name, const struct training_fixture *fixture, const struct fixture_values *expected);

#endif // TRAINING_FIXTURE_H
