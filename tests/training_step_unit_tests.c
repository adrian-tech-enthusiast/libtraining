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
 * @file training_step_unit_tests.c
 * @brief The tests of the gradients and the step.
 */

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <prng.h>
#include <test.h>
#include "../include/training.h"
#include "adamw_reference.h"
#include "case_name.h"
#include "refusal_log.h"
#include "training_fixture.h"
#include "training_step_unit_tests.h"

/**
 * How far a parameter may be from the reference, which rounds in another order.
 */
#define REFERENCE_TOLERANCE 1e-12

/**
 * The seed of the random gradients, so that a failure comes back.
 */
#define GRADIENT_SEED 20261224ULL

/**
 * Give the mean of two examples.
 *
 * @param const struct fixture_values *first
 *   The gradients of the first example.
 * @param const struct fixture_values *second
 *   The gradients of the second example.
 * @param double divisor
 *   What their sum is divided by.
 *
 * @return struct fixture_values
 *   The mean.
 */
static struct fixture_values mean_of_two(const struct fixture_values *first, const struct fixture_values *second, double divisor) {
  struct fixture_values mean;
  for (int group_index = 0; group_index < FIXTURE_GROUPS; group_index++) {
    for (int i = 0; i < FIXTURE_LARGEST_GROUP; i++) {
      mean.rows[group_index][i] = (first->rows[group_index][i] + second->rows[group_index][i]) / divisor;
    }
  }
  return mean;
}

/**
 * Check the gradient of the last step, for every group and bit for bit.
 *
 * @param const char *name
 *   What has just happened, for the pass or fail lines: each group has one.
 * @param const struct training_fixture *fixture
 *   The fixture.
 * @param const struct fixture_values *expected
 *   The gradient that it has to give.
 *
 * @return int
 *   The number of groups with another gradient, or with none.
 */
static int check_last_gradient(const char *name, const struct training_fixture *fixture, const struct fixture_values *expected) {
  int failures = 0;
  for (int i = 0; i < FIXTURE_GROUPS; i++) {
    const double *gradient = training_last_step_gradient(fixture->training, i);
    size_t size = (size_t)fixture_group_size(i);
    struct case_name group_name = case_name_with_group(name, i);
    failures += unit_test_identical(group_name.text, gradient, expected->rows[i], size);
  }
  return failures;
}

/**
 * An index that no group has.
 */
struct index_row {

  /**
   * What is wrong with it.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The index.
   *
   * @var int index.
   */
  int index;
};

/**
 * Check that the calls which take a group refuse one that isn't there.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_group_index(void) {
  static const struct index_row rows[] = {
    {"a negative index", -1},
    {"an index behind the last group", FIXTURE_GROUPS},
  };
  const char *reason = "group index out of range";
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    const double *buffer = training_begin_gradient(fixture.training, rows[i].index);
    failures += check_refusal("training_begin_gradient() refuses", buffer == NULL, reason, rows[i].name);
    int status = training_add_gradient(fixture.training, rows[i].index);
    failures += check_refusal("training_add_gradient() refuses", status == 1, reason, rows[i].name);
    const double *gradient = training_last_step_gradient(fixture.training, rows[i].index);
    failures += check_refusal("training_last_step_gradient() refuses", gradient == NULL, reason, rows[i].name);
  }
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that each group has a buffer of its own, that a gradient which waits isn't
 * lost by a second begin, and that a group gets the same buffer for the next example.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_buffers(void) {
  const char *call = "training_begin_gradient()";
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  const double *first = training_begin_gradient(fixture.training, 0);
  const double *second = training_begin_gradient(fixture.training, 1);
  int failures = unit_test_report(call, first != NULL && second != NULL, "it gives the buffers of two groups");
  failures += unit_test_report(call, first != second, "each group has its own buffer");
  const double *early = training_begin_gradient(fixture.training, 0);
  failures += check_refusal("training_begin_gradient() refuses", early == NULL, "a gradient was begun and not added", "a second gradient while the first one waits");

  int status = training_add_gradient(fixture.training, 0);
  failures += unit_test_report("training_add_gradient()", status == 0, "it adds the gradient that waited");
  const double *next = training_begin_gradient(fixture.training, 0);
  failures += unit_test_report(call, next != NULL && next == first, "the group gets the same buffer for the next example");
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that each value of a buffer is 0 again for the next example. The first example
 * writes all of them, and the second one touches no group: it adds each buffer as it is.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_sparse_gradients(void) {
  static const struct fixture_values ones = {{{1.0, 1.0, 1.0}, {1.0, 1.0}, {1.0, 1.0, 1.0}}};
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int status = fixture_add_example(&fixture, &ones);
  int missing_count = 0;
  for (int group_index = 0; group_index < FIXTURE_GROUPS; group_index++) {
    missing_count += (training_begin_gradient(fixture.training, group_index) == NULL);
    status += training_add_gradient(fixture.training, group_index);
  }
  status += training_step(fixture.training, 1.0);
  int failures = unit_test_report("training_step()", status == 0 && missing_count == 0, "it steps with an example that touches no group");
  failures += check_last_gradient("nothing of the example before is in the buffer", &fixture, &ones);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that a gradient is added once for each time that it is begun, and that a
 * step needs new gradients.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_single_use(void) {
  const char *reason = "no gradient was begun";
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int status = training_add_gradient(fixture.training, 0);
  int failures = check_refusal("training_add_gradient() refuses", status == 1, reason, "a gradient that was never begun");
  status = fixture_add_example(&fixture, &fixture_gradients);
  failures += unit_test_report("training_add_gradient()", status == 0, "it adds an example");
  status = training_add_gradient(fixture.training, 0);
  failures += check_refusal("training_add_gradient() refuses", status == 1, reason, "the same gradient twice");
  status = training_step(fixture.training, 1.0);
  failures += unit_test_report("training_step()", status == 0, "it steps with the example");
  status = training_step(fixture.training, 1.0);
  failures += check_refusal("training_step() refuses", status == 1, "a group has no gradient", "a second step with the same example");
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Other gradients than the shared ones. All values and their sums are exact, so a
 * mean can be compared bit for bit.
 */
static const struct fixture_values other_gradients = {{{1.5, 0.75, -2.0}, {-3.0, 1.0}, {0.25, -0.5, 1.25}}};

/**
 * Add a gradient to every group except one.
 *
 * @param struct training_fixture *fixture
 *   The fixture, started.
 * @param int left_out_group
 *   The group that gets none.
 * @param const struct fixture_values *gradients
 *   The gradients.
 *
 * @return int
 *   0 on success, otherwise the number of calls that were refused.
 */
static int add_to_other_groups(struct training_fixture *fixture, int left_out_group, const struct fixture_values *gradients) {
  int status = 0;
  for (int i = 0; i < FIXTURE_GROUPS; i++) {
    if (i != left_out_group) {
      status += fixture_add_gradient(fixture, i, gradients);
    }
  }
  return status;
}

/**
 * Check that a step is refused, and that it changes no parameter.
 *
 * @param struct training_fixture *fixture
 *   The fixture, before its first step.
 * @param const char *reason
 *   The reason that has to be logged.
 * @param const char *name
 *   What is wrong with the batch, for the pass or fail lines.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_step(struct training_fixture *fixture, const char *reason, const char *name) {
  int status = training_step(fixture->training, 2.0);
  int failures = check_refusal("training_step() refuses", status == 1, reason, name);
  struct case_name parameter_name = case_name_with_part("the refused step changes no parameter", name);
  return failures + fixture_check_parameters(parameter_name.text, fixture, &fixture_first_parameters);
}

/**
 * Check that a step waits until every group has the same number of gradients. Each
 * refused step changes nothing, so the whole batch is right at the end.
 *
 * @param int late_group
 *   The group whose gradients come later than those of the others.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_late_group(int late_group) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int status = add_to_other_groups(&fixture, late_group, &fixture_gradients);
  struct case_name missing_name = case_name_with_number("a step before the first gradient of group", late_group);
  int failures = check_refused_step(&fixture, "a group has no gradient", missing_name.text);
  status += fixture_add_gradient(&fixture, late_group, &fixture_gradients);
  status += add_to_other_groups(&fixture, late_group, &other_gradients);
  struct case_name fewer_name = case_name_with_number("a step with one gradient less in group", late_group);
  failures += check_refused_step(&fixture, "the groups have different numbers of gradients", fewer_name.text);

  status += fixture_add_gradient(&fixture, late_group, &other_gradients);
  status += training_step(fixture.training, 2.0);
  struct case_name step_name = case_name_with_number("it steps once both gradients are there, the last one in group", late_group);
  failures += unit_test_report("training_step()", status == 0, step_name.text);
  const struct fixture_values mean = mean_of_two(&fixture_gradients, &other_gradients, 2.0);
  struct case_name gradient_name = case_name_with_number("the refused steps change no gradient, with the late group", late_group);
  failures += check_last_gradient(gradient_name.text, &fixture, &mean);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that one group with more gradients than the others stops the step too.
 *
 * @param int early_group
 *   The group with one gradient more.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_early_group(int early_group) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int status = fixture_add_example(&fixture, &fixture_gradients);
  status += fixture_add_gradient(&fixture, early_group, &other_gradients);
  struct case_name add_name = case_name_with_number("it adds one gradient more to group", early_group);
  int failures = unit_test_report("training_add_gradient()", status == 0, add_name.text);
  struct case_name more_name = case_name_with_number("a step with one gradient more in group", early_group);
  failures += check_refused_step(&fixture, "the groups have different numbers of gradients", more_name.text);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that a step waits for a gradient that was begun and not added, and that it
 * has this gradient afterwards.
 *
 * @param int waiting_group
 *   The group with the gradient.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_waiting_gradient(int waiting_group) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int status = fixture_add_example(&fixture, &fixture_gradients);
  status += add_to_other_groups(&fixture, waiting_group, &other_gradients);
  double *buffer = training_begin_gradient(fixture.training, waiting_group);
  struct case_name waiting_name = case_name_with_number("a step while a gradient waits in group", waiting_group);
  int failures = check_refused_step(&fixture, "a gradient was begun and not added", waiting_name.text);
  if (buffer != NULL) {
    fixture_write_gradient(buffer, waiting_group, &other_gradients);
  }
  status += training_add_gradient(fixture.training, waiting_group);
  status += training_step(fixture.training, 2.0);
  struct case_name step_name = case_name_with_number("it steps once the gradient is added to group", waiting_group);
  failures += unit_test_report("training_step()", status == 0, step_name.text);
  const struct fixture_values mean = mean_of_two(&fixture_gradients, &other_gradients, 2.0);
  struct case_name gradient_name = case_name_with_number("the step has the gradient that waited in group", waiting_group);
  failures += check_last_gradient(gradient_name.text, &fixture, &mean);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check a batch with two mistakes: the first group has a gradient that waits, and the others
 * have none. The missing one is named.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_waiting_and_missing_gradient(void) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int status = fixture_add_gradient(&fixture, 0, &fixture_gradients);
  const double *buffer = training_begin_gradient(fixture.training, 0);
  int failures = unit_test_report("training_begin_gradient()", status == 0 && buffer != NULL, "it begins a second gradient while other groups have none");
  failures += check_refused_step(&fixture, "a group has no gradient", "a gradient that waits, and groups without one");
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check the batches that aren't complete, for each group.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_incomplete_batches(void) {
  int failures = check_waiting_and_missing_gradient();
  for (int i = 0; i < FIXTURE_GROUPS; i++) {
    failures += check_late_group(i);
    failures += check_early_group(i);
    failures += check_waiting_gradient(i);
  }
  return failures;
}

/**
 * A divisor that a step refuses.
 */
struct divisor_row {

  /**
   * What is wrong with it.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The divisor.
   *
   * @var double divisor.
   */
  double divisor;
};

/**
 * Check that a divisor has to be finite and positive, and that a refused one
 * changes nothing.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_divisors(void) {
  static const struct divisor_row rows[] = {
    {"a divisor of 0", 0.0},
    {"a negative divisor", -1.0},
    {"a divisor that is not a number", NAN},
    {"an infinite divisor", INFINITY},
    {"a divisor of minus infinity", -INFINITY},
  };
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int status = fixture_add_example(&fixture, &fixture_gradients);
  int failures = unit_test_report("training_add_gradient()", status == 0, "it adds the example for the wrong divisors");
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    status = training_step(fixture.training, rows[i].divisor);
    failures += check_refusal("training_step() refuses", status == 1, "the divisor of the step is not finite or not positive", rows[i].name);
  }
  failures += fixture_check_parameters("a refused divisor changes no parameter", &fixture, &fixture_first_parameters);
  status = training_step(fixture.training, 1.0);
  failures += unit_test_report("training_step()", status == 0, "it steps with a right divisor afterwards");
  failures += check_last_gradient("a refused divisor changes no gradient", &fixture, &fixture_gradients);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * A mean gradient near the limit of `adamw_step()`, or beyond it.
 */
struct mean_row {

  /**
   * What is special about it.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The group with the special value.
   *
   * @var int group_index.
   */
  int group_index;

  /**
   * The place of the value in its group.
   *
   * @var int value_index.
   */
  int value_index;

  /**
   * The value.
   *
   * @var double value.
   */
  double value;

  /**
   * What the sum is divided by.
   *
   * @var double divisor.
   */
  double divisor;
};

/**
 * Check that no group has a gradient of a last step, and that asking for it logs nothing.
 *
 * @param const char *call
 *   What has just happened, for the pass or fail lines.
 * @param const struct training_fixture *fixture
 *   The fixture.
 * @param const char *name
 *   The case.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_no_last_gradient(const char *call, const struct training_fixture *fixture, const char *name) {
  int given_count = 0;
  for (int i = 0; i < FIXTURE_GROUPS; i++) {
    given_count += (training_last_step_gradient(fixture->training, i) != NULL);
  }
  int failures = unit_test_report(call, given_count == 0, name);
  struct case_name silence_name = case_name_with_part("a missing gradient of the last step is no error", name);
  return failures + check_silence(silence_name.text);
}

/**
 * Check that a step moves no group when the mean of one is refused, and that it fails. The step
 * before it has moved every group.
 *
 * @param const struct mean_row *row
 *   The mean.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_mean_row(const struct mean_row *row) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int status = fixture_step(&fixture, &fixture_gradients);
  const struct fixture_values before = fixture.parameters;
  struct fixture_values gradients = fixture_gradients;
  gradients.rows[row->group_index][row->value_index] = row->value;
  status += fixture_add_example(&fixture, &gradients);
  int failures = unit_test_report("training_add_gradient() adds the bad gradient", status == 0, row->name);
  status = training_step(fixture.training, row->divisor);
  failures += check_refusal("training_step() refuses", status == 1, "adamw_step() refuses a gradient or a parameter", row->name);
  int has_failed = training_has_failed(fixture.training);
  failures += unit_test_report("training_has_failed() says yes", has_failed != 0, row->name);
  struct case_name stay_name = case_name_with_part("no group has moved", row->name);
  failures += fixture_check_parameters(stay_name.text, &fixture, &before);
  failures += check_no_last_gradient("a failed step leaves no last gradient", &fixture, row->name);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check the means that `adamw_step()` refuses, in each of the groups.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_means(void) {
  static const struct mean_row rows[] = {
    {"a first value that is not a number", 0, 0, NAN, 1.0},
    {"a value of the middle group that is not a number", 1, 1, NAN, 1.0},
    {"a last value that is not a number", 2, 2, NAN, 1.0},
    {"a last value that is infinite", 2, 2, INFINITY, 1.0},
    {"a last value of minus infinity", 2, 2, -INFINITY, 1.0},
    {"a last value a little above 1e154", 2, 2, 1.0000000000000002e154, 1.0},
    {"a value that the divisor makes infinite", 0, 2, 1e10, 1e-300},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    failures += check_refused_mean_row(&rows[i]);
  }
  return failures;
}

/**
 * Check that a step takes a mean, and that the parameter is finite after it.
 *
 * @param const struct mean_row *row
 *   The mean.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_accepted_mean_row(const struct mean_row *row) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  struct fixture_values gradients = fixture_gradients;
  gradients.rows[row->group_index][row->value_index] = row->value;
  int status = fixture_add_example(&fixture, &gradients);
  status += training_step(fixture.training, row->divisor);
  int is_finite = isfinite(fixture.parameters.rows[row->group_index][row->value_index]) ? 1 : 0;
  int failures = unit_test_report("training_step() accepts", status == 0, row->name);
  failures += unit_test_report("the parameter is finite after", is_finite, row->name);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check the largest means that a step takes.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_largest_means(void) {
  static const struct mean_row rows[] = {
    {"a mean of 1e154", 0, 0, 1e154, 1.0},
    {"a mean of -1e154", 2, 2, -1e154, 1.0},
    {"a sum above 1e154 with a mean below it", 1, 1, 1.5e154, 2.0},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    failures += check_accepted_mean_row(&rows[i]);
  }
  return failures;
}

/**
 * Check from when to when the gradient of the last step can be read: from the step to
 * the first gradient of the group's next batch, also after the finish.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_last_gradient_ends(void) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int failures = check_no_last_gradient("training_last_step_gradient() gives NULL", &fixture, "before the first step");
  int status = fixture_step(&fixture, &fixture_gradients);
  status += training_add_epoch(fixture.training, 1.0);
  double *buffer = training_begin_gradient(fixture.training, 0);
  failures += unit_test_report("training_begin_gradient()", status == 0 && buffer != NULL, "it begins the second batch");
  if (buffer != NULL) {
    fixture_write_gradient(buffer, 0, &other_gradients);
  }
  failures += check_last_gradient("the gradient stays while the next one is written", &fixture, &fixture_gradients);

  status = training_add_gradient(fixture.training, 0);
  const double *gradient = training_last_step_gradient(fixture.training, 0);
  failures += unit_test_report("training_last_step_gradient()", status == 0 && gradient == NULL, "it gives NULL for a group that has begun the next batch");
  failures += check_silence("the gradient of a group that has begun the next batch is no error");
  gradient = training_last_step_gradient(fixture.training, 1);
  failures += unit_test_identical("the gradient of another group stays", gradient, fixture_gradients.rows[1], 2);

  // The finish changes nothing in this.
  status = training_finish_with_best(fixture.training);
  gradient = training_last_step_gradient(fixture.training, 0);
  failures += unit_test_report("training_last_step_gradient()", status == 0 && gradient == NULL, "it gives NULL for this group after the finish too");
  gradient = training_last_step_gradient(fixture.training, 2);
  failures += unit_test_identical("the gradient of another group stays after the finish", gradient, fixture_gradients.rows[2], 3);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that the last gradient is the mean of its batch, that nothing of the first
 * batch is left in the second one, and that it can be read after the finish.
 *
 * No divisor is 1, so a sum that isn't divided is another number. The second one is 3: the
 * product with a third is rounded twice, and gives other last digits.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_two_batches(void) {
  const struct fixture_values nothing = {{{0.0}}};
  const struct fixture_values first_mean = mean_of_two(&fixture_gradients, &other_gradients, 4.0);
  const struct fixture_values second_mean = mean_of_two(&other_gradients, &nothing, 3.0);
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int status = fixture_add_example(&fixture, &fixture_gradients);
  status += fixture_add_example(&fixture, &other_gradients);
  status += training_step(fixture.training, 4.0);
  int failures = unit_test_report("training_step()", status == 0, "it steps with two examples");
  failures += check_last_gradient("the mean of the first batch", &fixture, &first_mean);

  status = fixture_add_example(&fixture, &other_gradients);
  status += training_step(fixture.training, 3.0);
  status += training_add_epoch(fixture.training, 1.0);
  status += training_finish_with_best(fixture.training);
  failures += unit_test_report("training_finish_with_best()", status == 0, "it finishes after the second batch");
  failures += check_last_gradient("the mean of the second batch, after the finish", &fixture, &second_mean);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Draw the gradients of one example, between -2 and 2.
 *
 * @param struct prng *prng
 *   The generator.
 *
 * @return struct fixture_values
 *   The gradients.
 */
static struct fixture_values draw_gradients(struct prng *prng) {
  struct fixture_values gradients;
  for (int group_index = 0; group_index < FIXTURE_GROUPS; group_index++) {
    for (int i = 0; i < FIXTURE_LARGEST_GROUP; i++) {
      gradients.rows[group_index][i] = prng_next_double(prng) * 4.0 - 2.0;
    }
  }
  return gradients;
}

/**
 * Take a step with a batch of two random examples, and the same step in the reference.
 *
 * @param struct training_fixture *fixture
 *   The fixture, started.
 * @param struct adamw_reference *reference
 *   The reference.
 * @param struct prng *prng
 *   The generator.
 * @param int step
 *   The number of the step, for the pass or fail lines.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_random_batch(struct training_fixture *fixture, struct adamw_reference *reference, struct prng *prng, int step) {
  struct fixture_values first = draw_gradients(prng);
  struct fixture_values second = draw_gradients(prng);
  int status = fixture_add_example(fixture, &first);
  status += fixture_add_example(fixture, &second);
  status += training_step(fixture->training, 2.0);
  struct case_name step_name = case_name_with_number("it steps with two random examples, step", step);
  int failures = unit_test_report("training_step()", status == 0, step_name.text);

  struct fixture_values mean = mean_of_two(&first, &second, 2.0);
  adamw_reference_step(reference, &mean);
  struct case_name place_name = case_name_with_number("the training is where the reference is after step", step);
  for (int i = 0; i < FIXTURE_GROUPS; i++) {
    size_t size = (size_t)fixture_group_size(i);
    struct case_name group_name = case_name_with_group(place_name.text, i);
    failures += unit_test_array(group_name.text, fixture->parameters.rows[i], reference->parameters.rows[i], size, REFERENCE_TOLERANCE);
  }
  return failures;
}

/**
 * Check five steps against the reference.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_against_reference(void) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  struct adamw_reference reference;
  adamw_reference_start(&reference);
  struct prng *prng = prng_create(GRADIENT_SEED);
  int failures = unit_test_report("prng_create()", prng != NULL, "it makes the random gradients");
  for (int step = 1; step <= 5; step++) {
    failures += check_random_batch(&fixture, &reference, prng, step);
  }
  prng_destroy(prng);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that two trainings with the same gradients have the same bits after each step.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_same_bits(void) {
  struct training_fixture fixture;
  struct training_fixture other;
  int fixture_status = fixture_start(&fixture, &fixture_settings);
  int other_status = fixture_start(&other, &fixture_settings);
  if (fixture_status != 0 || other_status != 0) {
    fixture_destroy(&fixture);
    fixture_destroy(&other);
    return fixture_report_failure();
  }
  struct prng *prng = prng_create(GRADIENT_SEED);
  int failures = unit_test_report("prng_create()", prng != NULL, "it makes the same gradients for both");
  for (int step = 1; step <= 3; step++) {
    struct fixture_values gradients = draw_gradients(prng);
    int status = fixture_step(&fixture, &gradients);
    status += fixture_step(&other, &gradients);
    struct case_name step_name = case_name_with_number("it steps in both trainings, step", step);
    failures += unit_test_report("training_step()", status == 0, step_name.text);
    struct case_name bits_name = case_name_with_number("the same gradients give the same bits after step", step);
    failures += fixture_check_parameters(bits_name.text, &fixture, &other.parameters);
  }
  prng_destroy(prng);
  fixture_destroy(&fixture);
  fixture_destroy(&other);
  return failures;
}

/** {@inheritdoc} */
int run_training_step_unit_tests(void) {
  int failures = check_group_index();
  failures += check_buffers();
  failures += check_sparse_gradients();
  failures += check_single_use();
  failures += check_incomplete_batches();
  failures += check_divisors();
  failures += check_refused_means();
  failures += check_largest_means();
  failures += check_last_gradient_ends();
  failures += check_two_batches();
  failures += check_against_reference();
  failures += check_same_bits();
  failures += check_silence("nothing else was logged by the gradients and the steps");
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
