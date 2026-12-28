/**
 * @file allocation_unit_tests.c
 * @brief The tests of a training without memory, and of how often it asks for some.
 */

#include <stddef.h>
#include <stdlib.h>
#include <allocator_counter.h>
#include <test.h>
#include "../include/training.h"
#include "allocation_unit_tests.h"
#include "case_name.h"
#include "refusal_log.h"
#include "training_fixture.h"

/**
 * How often a fixture asks for memory: once for the training, once for the list of
 * groups, and six times for each group at the start.
 */
#define SETUP_REQUESTS 2
#define START_REQUESTS 18

/**
 * The most rounds of a job, which is more than its requests.
 */
#define MOST_ROUNDS 30

/**
 * How many groups the list has room for at first.
 */
#define FIRST_ROOM 16

/**
 * Check how often a training asks for memory, and that a step and an epoch never do.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_request_count(void) {
  const struct allocator_counter *counter = allocator_counter_of_program();
  size_t first_count = allocator_counter_calls(counter);
  struct training_fixture fixture;
  if (fixture_create(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  size_t setup_count = allocator_counter_calls(counter);
  int failures = unit_test_report("creating a training with three groups", setup_count - first_count == SETUP_REQUESTS, "it asks for memory 2 times");

  int status = training_start(fixture.training);
  size_t start_count = allocator_counter_calls(counter);
  failures += unit_test_report("training_start()", status == 0 && start_count - setup_count == START_REQUESTS, "it asks for memory 18 times");

  status = fixture_step(&fixture, &fixture_gradients);
  status += training_add_epoch(fixture.training, 1.0);
  status += training_finish_with_best(fixture.training);
  size_t end_count = allocator_counter_calls(counter);
  failures += unit_test_report("a step, an epoch and the finish", status == 0 && end_count == start_count, "they ask for no memory");
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Check that a fourth group takes the room that the list of groups has already.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_room_for_a_group(void) {
  const struct allocator_counter *counter = allocator_counter_of_program();
  struct training_fixture fixture;
  if (fixture_create(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  double values[1] = {5.0};
  size_t first_count = allocator_counter_calls(counter);
  int status = training_add_group(fixture.training, values, 1, 1);
  size_t last_count = allocator_counter_calls(counter);
  int parameter_count = training_count_parameters(fixture.training);
  int failures = unit_test_report("training_add_group()", status == 0 && parameter_count == 9, "it takes a fourth group");
  failures += unit_test_report("training_add_group()", last_count == first_count, "it asks for no memory while there is room");
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Add groups with one value each, until a training has a number of them.
 *
 * @param struct training *training
 *   The training, which may be NULL.
 * @param double *values
 *   The value of each group.
 * @param int group_count
 *   The number.
 *
 * @return int
 *   0 on success, otherwise the number of calls that were refused.
 */
static int add_single_values(struct training *training, double *values, int group_count) {
  int status = 0;
  for (int i = training_count_parameters(training); i < group_count; i++) {
    status += training_add_group(training, &values[i], 1, 1);
  }
  return status;
}

/**
 * Take a step in which the gradient of each group is its index, and count the groups
 * that don't give it back.
 *
 * @param struct training *training
 *   The training, with groups of one value, not started.
 *
 * @return int
 *   The number of wrong groups, and of refused calls.
 */
static int count_wrong_groups(struct training *training) {
  int group_count = training_count_parameters(training);
  int wrong_count = training_start(training);
  for (int i = 0; i < group_count; i++) {
    double *buffer = training_begin_gradient(training, i);
    if (buffer != NULL) {
      buffer[0] = i;
    }
    wrong_count += training_add_gradient(training, i);
  }
  wrong_count += training_step(training, 1.0);
  for (int i = 0; i < group_count; i++) {
    const double *gradient = training_last_step_gradient(training, i);
    if (gradient == NULL || gradient[0] != i) {
      wrong_count++;
    }
  }
  return wrong_count;
}

/**
 * Check a list of groups that has to grow: without memory it stays as it was, and with
 * memory every group is in its place.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_many_groups(void) {
  struct allocator_counter *counter = allocator_counter_of_program();
  double values[FIRST_ROOM + 1] = {0.0};
  struct training *training = training_create(&fixture_settings);
  int status = add_single_values(training, values, FIRST_ROOM);
  int failures = unit_test_report("training_add_group()", status == 0, "it takes 16 groups");
  allocator_counter_fail_once(counter, 1);
  status = add_single_values(training, values, FIRST_ROOM + 1);
  failures += check_refusal("training_add_group() refuses", status == 1, "no memory", "a list that can't grow");
  int parameter_count = training_count_parameters(training);
  failures += unit_test_report("training_count_parameters()", parameter_count == FIRST_ROOM, "the 16 groups are still there");
  status = add_single_values(training, values, FIRST_ROOM + 1);
  failures += unit_test_report("training_add_group()", status == 0, "it takes the next one when there is memory again");
  int wrong_count = count_wrong_groups(training);
  failures += unit_test_report("a training with 17 groups", wrong_count == 0, "each group gives its own gradient back");
  training_destroy(training);
  return failures;
}

/**
 * Check that a training and a group without memory are refused, and that the same
 * group is taken when there is memory again.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_setup_without_memory(void) {
  struct allocator_counter *counter = allocator_counter_of_program();
  allocator_counter_fail_once(counter, 1);
  struct training *training = training_create(&fixture_settings);
  int failures = check_refusal("training_create() refuses", training == NULL, "no memory", "a training without memory");

  double values[2] = {1.0, -2.0};
  training = training_create(&fixture_settings);
  allocator_counter_fail_once(counter, 1);
  int status = training_add_group(training, values, 2, 1);
  failures += check_refusal("training_add_group() refuses", status == 1, "no memory", "a group without memory");
  int parameter_count = training_count_parameters(training);
  failures += unit_test_report("training_count_parameters()", parameter_count == 0, "it doesn't count the refused group");
  status = training_add_group(training, values, 2, 1);
  failures += unit_test_report("training_add_group()", status == 0, "it takes the group when there is memory again");
  training_destroy(training);
  return failures;
}

/**
 * Let one request of `training_start()` fail. The start gives everything back, and
 * the same training starts and steps when there is memory again.
 *
 * @param size_t request
 *   The request that fails, counted from 1.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_start_without_memory(size_t request) {
  struct training_fixture fixture;
  if (fixture_create(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  struct allocator_counter *counter = allocator_counter_of_program();
  size_t block_count = allocator_counter_blocks(counter);
  allocator_counter_fail_once(counter, request);
  int status = training_start(fixture.training);
  struct case_name refusal_name = case_name_with_number("no memory for request", (int)request);
  int failures = check_refusal("training_start() refuses", status == 1, "no memory", refusal_name.text);
  size_t left_count = allocator_counter_blocks(counter);
  struct case_name return_name = case_name_with_number("it gives back what it had before request", (int)request);
  failures += unit_test_report("training_start()", left_count == block_count, return_name.text);

  status = training_start(fixture.training);
  status += fixture_step(&fixture, &fixture_gradients);
  struct case_name retry_name = case_name_with_number("it starts and steps when there is memory again for request", (int)request);
  failures += unit_test_report("training_start()", status == 0, retry_name.text);
  fixture_destroy(&fixture);
  return failures;
}

/**
 * Let one request of `training_start()` fail, and destroy the training right after
 * it. Nothing may be left, or freed twice.
 *
 * @param size_t request
 *   The request that fails, counted from 1.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_end_without_memory(size_t request) {
  struct allocator_counter *counter = allocator_counter_of_program();
  size_t block_count = allocator_counter_blocks(counter);
  struct training_fixture fixture;
  if (fixture_create(&fixture, &fixture_settings) != 0) {
    return fixture_report_failure();
  }
  allocator_counter_fail_once(counter, request);
  int status = training_start(fixture.training);
  struct case_name refusal_name = case_name_with_number("no memory before the end, for request", (int)request);
  int failures = check_refusal("training_start() refuses", status == 1, "no memory", refusal_name.text);
  fixture_destroy(&fixture);
  size_t left_count = allocator_counter_blocks(counter);
  struct case_name rest_name = case_name_with_number("it frees the rest after the failed request", (int)request);
  return failures + unit_test_report("training_destroy()", left_count == block_count, rest_name.text);
}

/**
 * Create a training, start it, take one step, and destroy it.
 *
 * @param void *context
 *   Nothing.
 *
 * @return enum allocator_job_result
 *   What became of it.
 */
static enum allocator_job_result run_short_training(void *context) {
  (void)context;
  struct training_fixture fixture;
  if (fixture_start(&fixture, &fixture_settings) != 0) {
    return ALLOCATOR_JOB_FAILED;
  }
  int status = fixture_step(&fixture, &fixture_gradients);
  fixture_destroy(&fixture);
  return (status == 0) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/**
 * Let each request of a short training fail, and all requests after it too.
 *
 * @return int
 *   The number of failures.
 */
static int check_memory_that_stays_away(void) {
  struct allocator_counter *counter = allocator_counter_of_program();
  struct allocator_counter_report report = allocator_counter_fail_from_each(counter, run_short_training, NULL, MOST_ROUNDS);
  // The checks above have looked at each message already.
  refusal_log_clear();
  char text[ALLOCATOR_COUNTER_TEXT_SIZE];
  int is_right = allocator_counter_describe(&report, SETUP_REQUESTS + START_REQUESTS, text, sizeof(text));
  return unit_test_report("a short training, with no memory after the first failure", is_right, text);
}

/** {@inheritdoc} */
int run_allocation_unit_tests(void) {
  int failures = check_request_count();
  failures += check_room_for_a_group();
  failures += check_many_groups();
  failures += check_setup_without_memory();
  for (size_t request = 1; request <= START_REQUESTS; request++) {
    failures += check_start_without_memory(request);
    failures += check_end_without_memory(request);
  }
  failures += check_silence("nothing else was logged without memory");
  failures += check_memory_that_stays_away();
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
