#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../include/training.h"
#include "adamw_step_wrapper.h"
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
 * Every group has a gradient then, and the first one waits for another. So each
 * call would succeed if the finish didn't end the training.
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
 * Let a step fail because a gradient isn't a number.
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
 * Let a step fail because `adamw_step()` refuses the second group, after the first
 * one has changed.
 *
 * @param struct training_fixture *fixture
 *   The fixture, started.
 *
 * @return int
 *   What `training_step()` returned.
 */
static int step_with_refusing_adamw(struct training_fixture *fixture) {
  adamw_step_refuse_call(2);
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
  int failures = unit_test_report("training_step()", status == 0, "it takes two good steps");

  status = row->take_step(&fixture);
  failures += unit_test_report("training_step() refuses", status == 1, row->name);
  refusal_log_clear();
  failures += check_is_not_running(fixture.training, "training ended by a failed step", row->name);
  status = training_finish_with_best(fixture.training);
  failures += unit_test_report("training_finish_with_best() accepts", status == 0, row->name);
  failures += fixture_check_parameters("the best parameters come back after a failed step", &fixture, &best);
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
    {"after a refusal of adamw_step()", step_with_refusing_adamw},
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
  int failures = check_refusal("training_step() refuses", status == 1, "a gradient is not finite", "a bad gradient in the first epoch");
  status = training_finish_with_best(fixture.training);
  failures += check_refusal("training_finish_with_best() refuses", status == 1, "no best epoch", "a finish without a best epoch");
  failures += fixture_check_parameters("the first parameters stay", &fixture, &fixture_first_parameters);
  failures += check_is_not_running(fixture.training, "training ended by a failed step", "after both");
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that the usual loop ends when the gradients are no numbers any more, for a
 * caller who looks at no status.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_loop_with_bad_gradients(void) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }

  // Each epoch is better than the one before. From the third on, a gradient is bad.
  struct fixture_values best = fixture_first_parameters;
  int epoch = 0;
  while (training_goes_on(fixture.training) != 0 && epoch < 100) {
    epoch = epoch + 1;
    if (epoch < 3) {
      (void)fixture_step(&fixture, &fixture_gradients);
      best = fixture.parameters;
    } else {
      (void)step_with_bad_gradient(&fixture);
    }
    (void)training_add_epoch(fixture.training, 1.0 / (double)epoch);
  }
  refusal_log_clear();
  int failures = unit_test_report("training_goes_on()", epoch == 3, "the loop ends with the failed step");
  int status = training_finish_with_best(fixture.training);
  failures += unit_test_report("training_finish_with_best()", status == 0, "it finishes after the loop");
  failures += fixture_check_parameters("the second epoch's parameters come back", &fixture, &best);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that an epoch isn't counted in the middle of a batch.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_epoch_in_a_batch(void) {
  const char *call = "training_add_epoch() refuses";
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  struct training *training = fixture.training;
  const double *buffer = training_begin_gradient(training, 1);
  int failures = unit_test_report("training_begin_gradient()", buffer != NULL, "it begins a gradient of the second group");
  int status = training_add_epoch(training, 1.0);
  failures += check_refusal(call, status == 1, "a gradient was begun and not added", "an epoch after a gradient that was begun");

  status = fixture_add_gradient(&fixture, 1, &fixture_gradients);
  failures += unit_test_report("training_add_gradient()", status == 0, "it adds the gradient");
  status = training_add_epoch(training, 1.0);
  failures += check_refusal(call, status == 1, "a gradient was added and not stepped", "an epoch after a gradient that was added");

  status = fixture_step(&fixture, &fixture_gradients);
  status += training_add_epoch(training, 1.0);
  failures += unit_test_report("training_add_epoch()", status == 0, "it counts the epoch after the step");
  fixture_destroy(&fixture);
  return failures;
}

/** {@inheritdoc} */
int run_training_order_unit_tests(void) {
  int failures = check_before_the_start();
  failures += check_after_the_finish();
  failures += check_after_a_failed_step();
  failures += check_failed_step_without_best();
  failures += check_loop_with_bad_gradients();
  failures += check_epoch_in_a_batch();
  failures += check_silence("nothing else was logged");
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
