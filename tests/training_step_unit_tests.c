#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <prng.h>
#include <test.h>
#include "../include/training.h"
#include "adamw_reference.h"
#include "adamw_step_wrapper.h"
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
 *   What has just happened, for the pass or fail line.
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
    failures += unit_test_identical(name, gradient, expected->rows[i], size);
  }
  return failures;
}

/**
 * Check that the calls which take a group refuse one that isn't there.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_group_index(void) {
  static const int wrong_indexes[] = {-1, FIXTURE_GROUPS};
  static const char *names[] = {"a negative index", "an index behind the last group"};
  const char *reason = "group index out of range";
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int failures = 0;
  for (int i = 0; i < 2; i++) {
    int index = wrong_indexes[i];
    const double *buffer = training_begin_gradient(fixture.training, index);
    failures += check_refusal("training_begin_gradient() refuses", buffer == NULL, reason, names[i]);
    int status = training_add_gradient(fixture.training, index);
    failures += check_refusal("training_add_gradient() refuses", status == 1, reason, names[i]);
    const double *gradient = training_last_step_gradient(fixture.training, index);
    failures += check_refusal("training_last_step_gradient() refuses", gradient == NULL, reason, names[i]);
  }
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that each group has a buffer of its own, and the same one each time.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_buffers(void) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  const double *first = training_begin_gradient(fixture.training, 0);
  const double *second = training_begin_gradient(fixture.training, 1);
  const double *first_again = training_begin_gradient(fixture.training, 0);
  int failures = unit_test_report("training_begin_gradient()", first != NULL && second != NULL, "it gives the buffers of two groups");
  failures += unit_test_report("training_begin_gradient()", first != second, "each group has its own buffer");
  failures += unit_test_report("training_begin_gradient()", first == first_again, "a group gets the same buffer again");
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
 * Check that a step waits for the gradient of one group: it is refused, changes
 * nothing, and is right once the gradient is there.
 *
 * @param int missing_group
 *   The group whose gradient comes last.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_missing_gradient(int missing_group) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int status = 0;
  for (int i = 0; i < FIXTURE_GROUPS; i++) {
    if (i != missing_group) {
      status += fixture_add_gradient(&fixture, i, &fixture_gradients);
    }
  }
  int failures = unit_test_report("training_add_gradient()", status == 0, "it adds the gradients of the other groups");
  status = training_step(fixture.training, 2.0);
  failures += check_refusal("training_step() refuses", status == 1, "a group has no gradient", "a step while a group has no gradient");
  failures += fixture_check_parameters("the refused step changes no parameter", &fixture, &fixture_first_parameters);

  status = fixture_add_gradient(&fixture, missing_group, &fixture_gradients);
  status += training_step(fixture.training, 1.0);
  failures += unit_test_report("training_step()", status == 0, "it steps once the gradient is there");
  failures += check_last_gradient("the refused step changes no gradient", &fixture, &fixture_gradients);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that a step waits for a second gradient of one group, which was begun and
 * not added: it is refused, changes nothing, and has the gradient afterwards.
 *
 * @param int waiting_group
 *   The group with the second gradient.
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
  double *buffer = training_begin_gradient(fixture.training, waiting_group);
  int failures = unit_test_report("training_begin_gradient()", status == 0 && buffer != NULL, "it begins a second gradient");
  status = training_step(fixture.training, 2.0);
  failures += check_refusal("training_step() refuses", status == 1, "a gradient was begun and not added", "a step while a gradient waits");
  failures += fixture_check_parameters("the refused step changes no parameter", &fixture, &fixture_first_parameters);

  // Only this group has two examples, so its sum is another one.
  struct fixture_values expected = fixture_gradients;
  for (int i = 0; buffer != NULL && i < fixture_group_size(waiting_group); i++) {
    buffer[i] = 0.25;
    expected.rows[waiting_group][i] = expected.rows[waiting_group][i] + 0.25;
  }
  status = training_add_gradient(fixture.training, waiting_group);
  status += training_step(fixture.training, 1.0);
  failures += unit_test_report("training_step()", status == 0, "it steps once the gradient is added");
  failures += check_last_gradient("the step has the gradient that waited", &fixture, &expected);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check both kinds of a gradient that isn't there yet, for each group.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_incomplete_batches(void) {
  int failures = 0;
  for (int i = 0; i < FIXTURE_GROUPS; i++) {
    failures += check_missing_gradient(i);
    failures += check_waiting_gradient(i);
  }
  return failures;
}

/**
 * Check that a divisor has to be finite and positive, and that a refused one
 * changes nothing.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_divisors(void) {
  static const double divisors[] = {0.0, -1.0, NAN, INFINITY, -INFINITY};
  static const char *names[] = {"a divisor of 0", "a negative divisor", "a divisor that is not a number", "an infinite divisor", "a divisor of minus infinity"};
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  int status = fixture_add_example(&fixture, &fixture_gradients);
  int failures = unit_test_report("training_add_gradient()", status == 0, "it adds an example");
  for (size_t i = 0; i < sizeof(divisors) / sizeof(divisors[0]); i++) {
    status = training_step(fixture.training, divisors[i]);
    failures += check_refusal("training_step() refuses", status == 1, "divisor is not finite or not positive", names[i]);
  }
  failures += fixture_check_parameters("a refused divisor changes no parameter", &fixture, &fixture_first_parameters);
  status = training_step(fixture.training, 1.0);
  failures += unit_test_report("training_step()", status == 0, "it steps with a right divisor afterwards");
  failures += check_last_gradient("a refused divisor changes no gradient", &fixture, &fixture_gradients);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * One gradient whose mean isn't finite.
 */
struct bad_mean_row {

  /**
   * What is wrong with it.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The group with the bad value.
   *
   * @var int group_index.
   */
  int group_index;

  /**
   * The place of the bad value in its group.
   *
   * @var int value_index.
   */
  int value_index;

  /**
   * The bad value.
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
 * Check that a mean which isn't finite is found before any group changes.
 *
 * @param const struct bad_mean_row *row
 *   The gradient.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_bad_mean_row(const struct bad_mean_row *row) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  struct fixture_values gradients = fixture_gradients;
  gradients.rows[row->group_index][row->value_index] = row->value;
  int status = fixture_add_example(&fixture, &gradients);
  int failures = unit_test_report("training_add_gradient()", status == 0, "it adds the bad gradient");
  status = training_step(fixture.training, row->divisor);
  failures += check_refusal("training_step() refuses", status == 1, "a gradient is not finite", row->name);
  failures += fixture_check_parameters("a bad gradient changes no parameter", &fixture, &fixture_first_parameters);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check the gradients whose mean isn't finite.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_bad_means(void) {
  static const struct bad_mean_row rows[] = {
    {"a first value that is not a number", 0, 0, NAN, 1.0},
    {"a value of the middle group that is not a number", 1, 1, NAN, 1.0},
    {"a last value that is not a number", 2, 2, NAN, 1.0},
    {"a last value that is infinite", 2, 2, INFINITY, 1.0},
    {"a last value of minus infinity", 2, 2, -INFINITY, 1.0},
    {"a last value that the divisor makes infinite", 2, 2, 1e10, 1e-300},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    failures += check_bad_mean_row(&rows[i]);
  }
  return failures;
}

/**
 * Check what a refusal of `adamw_step()` for the second group leaves: the first group
 * has changed already, and the others haven't.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refusing_adamw(void) {
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  struct adamw_reference reference;
  adamw_reference_start(&reference);
  adamw_reference_step(&reference, &fixture_gradients);

  adamw_step_refuse_call(2);
  int status = fixture_step(&fixture, &fixture_gradients);
  int failures = check_refusal("training_step() refuses", status == 1, "adamw_step() refused", "a step that adamw_step() refuses");
  failures += unit_test_array("the first group has its step", fixture.parameters.rows[0], reference.parameters.rows[0], 3, REFERENCE_TOLERANCE);
  failures += unit_test_identical("the second group stays", fixture.parameters.rows[1], fixture_first_parameters.rows[1], 2);
  failures += unit_test_identical("the third group stays", fixture.parameters.rows[2], fixture_first_parameters.rows[2], 3);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Other gradients than the shared ones. All values and their sums are exact, so a
 * mean can be compared bit for bit.
 */
static const struct fixture_values other_gradients = {{{1.5, 0.75, -2.0}, {-3.0, 1.0}, {0.25, -0.5, 1.25}}};

/**
 * Check from when to when the gradient of the last step can be read: from the step to
 * the first gradient of the group's next batch.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_last_gradient_ends(void) {
  const char *call = "training_last_step_gradient() refuses";
  const char *reason = "no step since the last gradient";
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  const double *gradient = training_last_step_gradient(fixture.training, 0);
  int failures = check_refusal(call, gradient == NULL, reason, "a gradient before the first step");
  int status = fixture_step(&fixture, &fixture_gradients);
  const double *buffer = training_begin_gradient(fixture.training, 0);
  failures += unit_test_report("training_begin_gradient()", status == 0 && buffer != NULL, "it begins the second batch");
  failures += check_last_gradient("the gradient stays while the next one is written", &fixture, &fixture_gradients);

  status = fixture_add_gradient(&fixture, 0, &other_gradients);
  gradient = training_last_step_gradient(fixture.training, 0);
  failures += check_refusal(call, status == 0 && gradient == NULL, reason, "a gradient whose group has begun the next batch");
  gradient = training_last_step_gradient(fixture.training, 1);
  failures += unit_test_identical("the gradient of another group stays", gradient, fixture_gradients.rows[1], 2);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that the last gradient is the mean of its batch, that nothing of the first
 * batch is left in the second one, and that it can be read after the finish.
 *
 * No divisor is 1, so a sum that isn't divided is another number.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_two_batches(void) {
  const struct fixture_values nothing = {{{0.0}}};
  const struct fixture_values first_mean = mean_of_two(&fixture_gradients, &other_gradients, 4.0);
  const struct fixture_values second_mean = mean_of_two(&other_gradients, &nothing, 2.0);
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
  status += training_step(fixture.training, 2.0);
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
 *
 * @return int
 *   The number of failed checks.
 */
static int check_random_batch(struct training_fixture *fixture, struct adamw_reference *reference, struct prng *prng) {
  struct fixture_values first = draw_gradients(prng);
  struct fixture_values second = draw_gradients(prng);
  int status = fixture_add_example(fixture, &first);
  status += fixture_add_example(fixture, &second);
  status += training_step(fixture->training, 2.0);
  int failures = unit_test_report("training_step()", status == 0, "it steps with two random examples");

  struct fixture_values mean = mean_of_two(&first, &second, 2.0);
  adamw_reference_step(reference, &mean);
  for (int i = 0; i < FIXTURE_GROUPS; i++) {
    size_t size = (size_t)fixture_group_size(i);
    failures += unit_test_array("the group is where the reference is", fixture->parameters.rows[i], reference->parameters.rows[i], size, REFERENCE_TOLERANCE);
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
  struct prng prng;
  prng_seed(&prng, GRADIENT_SEED);
  int failures = 0;
  for (int step = 0; step < 5; step++) {
    failures += check_random_batch(&fixture, &reference, &prng);
  }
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
  struct prng prng;
  prng_seed(&prng, GRADIENT_SEED);
  int failures = 0;
  for (int step = 0; step < 3; step++) {
    struct fixture_values gradients = draw_gradients(&prng);
    int status = fixture_step(&fixture, &gradients);
    status += fixture_step(&other, &gradients);
    failures += unit_test_report("training_step()", status == 0, "it steps in both trainings");
    failures += fixture_check_parameters("the same gradients give the same bits", &fixture, &other.parameters);
  }
  fixture_destroy(&fixture);
  fixture_destroy(&other);
  return failures;
}

/** {@inheritdoc} */
int run_training_step_unit_tests(void) {
  int failures = check_group_index();
  failures += check_buffers();
  failures += check_single_use();
  failures += check_incomplete_batches();
  failures += check_divisors();
  failures += check_bad_means();
  failures += check_refusing_adamw();
  failures += check_last_gradient_ends();
  failures += check_two_batches();
  failures += check_against_reference();
  failures += check_same_bits();
  failures += check_silence("nothing else was logged");
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
