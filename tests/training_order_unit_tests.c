/**
 * @file training_order_unit_tests.c
 * @brief The tests of calls in a wrong order, and of the loops that have to end.
 */

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../include/training.h"
#include "case_name.h"
#include "refusal_log.h"
#include "training_fixture.h"
#include "training_order_unit_tests.h"

/**
 * Check that a training which isn't running takes no gradient, no step and no
 * epoch, and doesn't go on.
 *
 * @param struct training *training
 *   The training, or NULL.
 * @param const char *reason
 *   The reason that each call has to log.
 * @param const char *state
 *   Why it isn't running, for the pass or fail lines.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_is_not_running(struct training *training, const char *reason, const char *state) {
  int goes_on = training_goes_on(training);
  int failures = unit_test_report("training_goes_on() says no", goes_on == 0, state);
  const double *buffer = training_begin_gradient(training, 0);
  failures += check_refusal("training_begin_gradient() refuses", buffer == NULL, reason, state);
  int status = training_add_gradient(training, 0);
  failures += check_refusal("training_add_gradient() refuses", status == 1, reason, state);
  status = training_step(training, 1.0);
  failures += check_refusal("training_step() refuses", status == 1, reason, state);
  status = training_add_epoch(training, 1.0);
  failures += check_refusal("training_add_epoch() refuses", status == 1, reason, state);
  return failures;
}

/**
 * Check that a training which was never started refuses every call after the start.
 *
 * @param struct training *training
 *   The training, or NULL.
 * @param const char *reason
 *   The reason that each call has to log.
 * @param const char *state
 *   What is missing, for the pass or fail lines.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_is_not_started(struct training *training, const char *reason, const char *state) {
  int failures = check_is_not_running(training, reason, state);
  const double *gradient = training_last_step_gradient(training, 0);
  failures += check_refusal("training_last_step_gradient() refuses", gradient == NULL, reason, state);
  int status = training_finish_with_best(training);
  failures += check_refusal("training_finish_with_best() refuses", status == 1, reason, state);
  return failures;
}

/**
 * Check the calls without a training, and before the start.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_before_the_start(void) {
  int failures = check_is_not_started(NULL, "no training", "without a training");
  struct training_fixture fixture;
  if (fixture_create(&fixture, &fixture_settings) != 0) {
    return failures + fixture_report_failure();
  }
  failures += check_is_not_started(fixture.training, "training not started", "before the start");
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that nothing changes the best parameters after the finish.
 *
 * The batch isn't complete then: every group has a gradient, and the first one waits
 * for another. The reason of each refusal has to be the finish all the same.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_after_the_finish(void) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int status = training_add_epoch(fixture.training, 1.0);
  status += fixture_add_example(&fixture, &fixture_gradients);
  const double *waiting = training_begin_gradient(fixture.training, 0);
  status += training_finish_with_best(fixture.training);
  int failures = unit_test_report("training_finish_with_best()", status == 0 && waiting != NULL, "it finishes while a gradient waits");

  const char *reason = "training already finished";
  failures += check_is_not_running(fixture.training, reason, "after the finish");
  status = training_finish_with_best(fixture.training);
  failures += check_refusal("training_finish_with_best() refuses", status == 1, reason, "after the finish");
  failures += fixture_check_parameters("the best parameters stay after the finish", &fixture, &fixture_first_parameters);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Let a step fail because a gradient of the second group isn't a number, after the
 * first group has changed.
 *
 * @param struct training_fixture *fixture
 *   The fixture, started.
 *
 * @return int
 *   What `training_step()` returned.
 */
static int step_with_bad_gradient(struct training_fixture *fixture) {
  struct fixture_values gradients = fixture_gradients;
  gradients.rows[1][0] = NAN;
  return fixture_step(fixture, &gradients);
}

/**
 * Let a step fail because the program has made a parameter infinite.
 *
 * @param struct training_fixture *fixture
 *   The fixture, started.
 *
 * @return int
 *   What `training_step()` returned.
 */
static int step_with_bad_parameter(struct training_fixture *fixture) {
  fixture->parameters.rows[1][0] = INFINITY;
  return fixture_step(fixture, &fixture_gradients);
}

/**
 * One way in which a step can fail.
 */
struct failed_step_row {

  /**
   * Why it fails.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * Takes the step.
   *
   * @var int (*take_step)(struct training_fixture *fixture).
   */
  int (*take_step)(struct training_fixture *fixture);
};

/**
 * Check that a failed step ends the training, and that the best parameters can
 * still be brought back.
 *
 * @param const struct failed_step_row *row
 *   How the step fails.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_failed_step_row(const struct failed_step_row *row) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int status = fixture_step(&fixture, &fixture_gradients);
  status += training_add_epoch(fixture.training, 1.0);
  const struct fixture_values best = fixture.parameters;
  status += fixture_step(&fixture, &fixture_gradients);
  int failures = unit_test_report("training_step() takes the two good steps before", status == 0, row->name);

  status = row->take_step(&fixture);
  failures += unit_test_report("training_step() fails", status == 1, row->name);
  refusal_log_clear();
  failures += check_is_not_running(fixture.training, "training ended by a failed step", row->name);
  status = training_finish_with_best(fixture.training);
  failures += unit_test_report("training_finish_with_best() accepts", status == 0, row->name);
  struct case_name best_name = case_name_with_part("the best parameters come back", row->name);
  failures += fixture_check_parameters(best_name.text, &fixture, &best);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check both ways in which a step can fail.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_after_a_failed_step(void) {
  static const struct failed_step_row rows[] = {
    {"after a gradient that is not a number", step_with_bad_gradient},
    {"after a parameter that is infinite", step_with_bad_parameter},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    failures += check_failed_step_row(&rows[i]);
  }
  return failures;
}

/**
 * Check that a training whose step failed before any epoch was the best has nothing
 * to bring back.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_failed_step_without_best(void) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int status = step_with_bad_gradient(&fixture);
  int failures = check_refusal("training_step() refuses", status == 1, "adamw_step() refused a gradient or a parameter", "a bad gradient in the first epoch");
  const struct fixture_values left = fixture.parameters;
  status = training_finish_with_best(fixture.training);
  failures += check_refusal("training_finish_with_best() refuses", status == 1, "no best epoch", "a finish without a best epoch");
  failures += fixture_check_parameters("the refused finish without a best epoch changes no parameter", &fixture, &left);
  failures += check_is_not_running(fixture.training, "training ended by a failed step", "after both");
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Play an epoch with a gradient that isn't a number.
 *
 * @param struct training_fixture *fixture
 *   The fixture, started.
 */
static void play_epoch_with_bad_gradient(struct training_fixture *fixture) {
  // The caller looks at no status here, and in the three functions below.
  (void)step_with_bad_gradient(fixture);
}

/**
 * Play an epoch whose step has a divisor of 0.
 *
 * @param struct training_fixture *fixture
 *   The fixture, started.
 */
static void play_epoch_with_divisor_0(struct training_fixture *fixture) {
  (void)fixture_add_example(fixture, &fixture_gradients);
  (void)training_step(fixture->training, 0.0);
}

/**
 * Play an epoch that begins a gradient, and forgets to add it.
 *
 * @param struct training_fixture *fixture
 *   The fixture, started.
 */
static void play_epoch_without_add(struct training_fixture *fixture) {
  (void)training_begin_gradient(fixture->training, 0);
  (void)training_step(fixture->training, 1.0);
}

/**
 * Play an epoch that forgets the last group.
 *
 * @param struct training_fixture *fixture
 *   The fixture, started.
 */
static void play_epoch_without_a_group(struct training_fixture *fixture) {
  (void)fixture_add_gradient(fixture, 0, &fixture_gradients);
  (void)fixture_add_gradient(fixture, 1, &fixture_gradients);
  (void)training_step(fixture->training, 1.0);
}

/**
 * An epoch that is wrong each time.
 */
struct wrong_epoch_row {

  /**
   * What is wrong with it.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * Plays the epoch.
   *
   * @var void (*play_epoch)(struct training_fixture *fixture).
   */
  void (*play_epoch)(struct training_fixture *fixture);

  /**
   * How many of them the loop has to play until it ends.
   *
   * @var int expected_epochs.
   */
  int expected_epochs;
};

/**
 * Check that the usual loop ends though each of its epochs is refused, and that the
 * best parameters can still be brought back. The patience is 10.
 *
 * @param const struct wrong_epoch_row *row
 *   The epoch that the loop repeats.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_wrong_epoch_row(const struct wrong_epoch_row *row) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int status = fixture_step(&fixture, &fixture_gradients);
  status += training_add_epoch(fixture.training, 1.0);
  const struct fixture_values best = fixture.parameters;
  int wrong_epochs = 0;
  int refused_epochs = 0;
  while (training_goes_on(fixture.training) != 0 && wrong_epochs < 100) {
    row->play_epoch(&fixture);

    // The loss is better than the best one. It must not count.
    refused_epochs += training_add_epoch(fixture.training, 0.5);
    wrong_epochs = wrong_epochs + 1;
  }
  refusal_log_clear();
  int failures = unit_test_report("the loop ends in time", wrong_epochs == row->expected_epochs, row->name);
  failures += unit_test_report("training_add_epoch() refuses each time", refused_epochs == wrong_epochs, row->name);
  status += training_finish_with_best(fixture.training);
  failures += unit_test_report("training_finish_with_best() accepts", status == 0, row->name);
  struct case_name best_name = case_name_with_part("the best parameters come back after the loop", row->name);
  failures += fixture_check_parameters(best_name.text, &fixture, &best);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that a loop ends for a caller who looks at no status.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_loops_with_wrong_epochs(void) {
  static const struct wrong_epoch_row rows[] = {
    {"a gradient that is not a number", play_epoch_with_bad_gradient, 1},
    {"a divisor of 0", play_epoch_with_divisor_0, 10},
    {"a gradient that is never added", play_epoch_without_add, 10},
    {"a group without a gradient", play_epoch_without_a_group, 10},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    failures += check_wrong_epoch_row(&rows[i]);
  }
  return failures;
}

/**
 * Refuse an epoch in the middle of a batch twice: after a gradient that was begun,
 * and after one that was added.
 *
 * @param struct training_fixture *fixture
 *   The fixture, before its first gradient. Its second group has one afterwards.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_epochs(struct training_fixture *fixture) {
  const char *call = "training_add_epoch() refuses";
  double *buffer = training_begin_gradient(fixture->training, 1);
  if (buffer == NULL) {
    return unit_test_report("training_begin_gradient()", 0, "it begins a gradient of the second group");
  }
  int status = training_add_epoch(fixture->training, 1.0);
  int failures = check_refusal(call, status == 1, "a gradient was begun and not added", "an epoch after a gradient that was begun");
  fixture_write_gradient(buffer, 1, &fixture_gradients);
  status = training_add_gradient(fixture->training, 1);
  failures += unit_test_report("training_add_gradient()", status == 0, "it adds the gradient");
  status = training_add_epoch(fixture->training, 1.0);
  failures += check_refusal(call, status == 1, "a gradient was added and not stepped", "an epoch after a gradient that was added");
  return failures;
}

/**
 * Check that a caller who completes the batch after a refused epoch goes on, that the
 * refused epochs were counted, and that none of them became the best one.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_epoch_in_a_batch(void) {
  struct training_settings settings = fixture_settings;
  settings.max_epochs = 3;
  struct training_fixture fixture;
  if (fixture_start(&fixture, &settings) != 0) {
    return fixture_report_failure();
  }
  int failures = check_refused_epochs(&fixture);
  int status = fixture_add_gradient(&fixture, 0, &fixture_gradients);
  status += fixture_add_gradient(&fixture, 2, &fixture_gradients);
  status += training_step(fixture.training, 1.0);
  const struct fixture_values best = fixture.parameters;
  status += training_add_epoch(fixture.training, 2.0);
  failures += unit_test_report("training_add_epoch()", status == 0, "it takes the epoch after the step");

  int goes_on = training_goes_on(fixture.training);
  failures += unit_test_report("training_goes_on()", goes_on == 0, "the two refused epochs count for the most epochs");
  status = training_finish_with_best(fixture.training);
  failures += unit_test_report("training_finish_with_best()", status == 0, "it finishes with the third epoch");
  failures += fixture_check_parameters("no refused epoch is the best", &fixture, &best);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Limits that leave no epoch after the first one that isn't the best.
 */
struct last_epoch_row {

  /**
   * What the row shows.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * How many epochs without a better loss are allowed.
   *
   * @var int patience.
   */
  int patience;

  /**
   * How many epochs there are at most.
   *
   * @var int max_epochs.
   */
  int max_epochs;
};

/**
 * Check that the last epoch can't be added again after it was refused in the middle of
 * its batch.
 *
 * @param const struct last_epoch_row *row
 *   The limits.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_last_epoch_row(const struct last_epoch_row *row) {
  struct training_settings settings = fixture_settings;
  settings.patience = row->patience;
  settings.max_epochs = row->max_epochs;
  struct training_fixture fixture;
  if (fixture_start(&fixture, &settings) != 0) {
    return fixture_report_failure();
  }
  int status = fixture_add_example(&fixture, &fixture_gradients);
  int refusal = training_add_epoch(fixture.training, 1.0);
  int failures = check_refusal("training_add_epoch() refuses", refusal == 1, "a gradient was added and not stepped", row->name);
  status += training_step(fixture.training, 1.0);
  failures += unit_test_report("training_step() completes the batch", status == 0, row->name);
  refusal = training_add_epoch(fixture.training, 1.0);
  failures += check_refusal("training_add_epoch() refuses again", refusal == 1, "no epochs left", row->name);
  refusal = training_finish_with_best(fixture.training);
  failures += check_refusal("training_finish_with_best() refuses", refusal == 1, "no best epoch", row->name);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check both limits that can end a training with a refused epoch.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_last_epoch_in_a_batch(void) {
  static const struct last_epoch_row rows[] = {
    {"the only epoch that the patience allows", 1, 9},
    {"the only epoch that there is", 5, 1},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    failures += check_last_epoch_row(&rows[i]);
  }
  return failures;
}

/** {@inheritdoc} */
int run_training_order_unit_tests(void) {
  int failures = check_before_the_start();
  failures += check_after_the_finish();
  failures += check_after_a_failed_step();
  failures += check_failed_step_without_best();
  failures += check_loops_with_wrong_epochs();
  failures += check_epoch_in_a_batch();
  failures += check_last_epoch_in_a_batch();
  failures += check_silence("nothing else was logged by the calls in a wrong order");
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
