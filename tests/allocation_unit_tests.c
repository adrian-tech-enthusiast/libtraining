#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/training.h"
#include "allocation_unit_tests.h"

/**
 * Room for the name of a check: its text, and two numbers of up to 20 digits.
 */
#define NAME_SIZE 128

/**
 * How a job can end.
 */
enum job_result {
  JOB_DONE,
  JOB_REFUSED,
  JOB_WRONG
};

/**
 * One job that allocates.
 */
struct allocating_job {

  /**
   * What the job is, for the pass or fail line.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * Does the job, and frees everything. JOB_REFUSED says that memory was missing
   * and that the library reported it as its header says.
   *
   * @var enum job_result (*run)(void).
   */
  enum job_result (*run)(void);

  /**
   * How often the job asks for memory.
   *
   * @var size_t call_count.
   */
  size_t call_count;
};

/**
 * Makes one training with two groups, starts it and takes one step.
 *
 * The job reports a refusal when any call it makes is refused, and the
 * harness only injects a memory failure when it expects one.
 *
 * @return enum job_result
 *   How the job ended.
 */
static enum job_result make_started_training(void) {
  const struct training_settings settings = {.learning_rate = 0.1, .weight_decay = 0.01};
  struct training *training = training_create(&settings);
  if (training == NULL) {
    return JOB_REFUSED;
  }
  double first_parameters[] = {1.0, -2.0, 0.5};
  double second_parameters[] = {3.0, -1.0};
  int status = training_add(training, first_parameters, 3, 1);
  status += training_add(training, second_parameters, 2, 0);
  if (status != 0) {
    training_destroy(training);
    return JOB_REFUSED;
  }
  status = training_start(training);
  if (status != 0) {
    training_destroy(training);
    return JOB_REFUSED;
  }
  double *gradient = training_gradient(training, 0);
  if (gradient == NULL) {
    training_destroy(training);
    return JOB_REFUSED;
  }
  gradient[0] = 0.5;
  gradient[1] = -0.25;
  gradient[2] = 1.0;
  gradient = training_gradient(training, 1);
  if (gradient == NULL) {
    training_destroy(training);
    return JOB_REFUSED;
  }
  gradient[0] = 0.25;
  gradient[1] = -1.0;
  status = training_add_gradients(training, 0);
  status += training_add_gradients(training, 1);
  status += training_step(training, 1.0);
  training_destroy(training);
  return (status == 0) ? JOB_DONE : JOB_REFUSED;
}

/**
 * Makes one training and adds three groups, without starting it.
 *
 * @return enum job_result
 *   How the job ended.
 */
static enum job_result add_three_groups(void) {
  const struct training_settings settings = {.learning_rate = 0.1, .weight_decay = 0.01};
  struct training *training = training_create(&settings);
  if (training == NULL) {
    return JOB_REFUSED;
  }
  double first_parameters[] = {1.0};
  double second_parameters[] = {2.0, -1.0};
  double third_parameters[] = {3.0, -2.0, 1.0};
  int status = training_add(training, first_parameters, 1, 1);
  status += training_add(training, second_parameters, 2, 0);
  status += training_add(training, third_parameters, 3, 1);
  training_destroy(training);
  return (status == 0) ? JOB_DONE : JOB_REFUSED;
}

/**
 * Does one job with enough memory, and then with each of its allocations failing:
 * first only that one, and then all from that one on.
 *
 * @param const struct allocating_job *job
 *   The job.
 * @param struct allocator_counter *counter
 *   The counter behind the allocator. It has no block now.
 *
 * @return int
 *   The number of failures: 0 or 1.
 */
static int check_job(const struct allocating_job *job, struct allocator_counter *counter) {
  const size_t earlier_call_count = allocator_counter_calls(counter);
  const enum job_result result = job->run();
  const size_t call_count = allocator_counter_calls(counter) - earlier_call_count;
  int is_right = (result == JOB_DONE && call_count == job->call_count);
  for (size_t i = 1; i <= call_count; i++) {
    allocator_counter_fail_once(counter, i);
    const enum job_result result_of_one = job->run();
    allocator_counter_fail_from(counter, i);
    const enum job_result result_of_all = job->run();
    allocator_counter_fail_none(counter);
    const size_t block_count = allocator_counter_blocks(counter);
    if (result_of_one != JOB_REFUSED || result_of_all != JOB_REFUSED || block_count != 0) {
      printf("  Allocation %zu fails: results %d and %d, and %zu blocks are left.\n", i, (int)result_of_one, (int)result_of_all, block_count);
      is_right = 0;
    }
  }
  char name[NAME_SIZE];
  snprintf(name, sizeof(name), "it asks for memory %zu times (%zu), and reports each failure", job->call_count, call_count);
  return unit_test_report(job->name, is_right, name);
}

/** {@inheritdoc} */
int run_allocation_unit_tests(struct allocator_counter *counter) {
  const struct allocating_job jobs[] = {
    {"training_create(), two adds, training_start() and one step", make_started_training, 13},
    {"training_create() and three adds", add_three_groups, 4}
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(jobs) / sizeof(jobs[0]); i++) {
    failure_count += check_job(&jobs[i], counter);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
