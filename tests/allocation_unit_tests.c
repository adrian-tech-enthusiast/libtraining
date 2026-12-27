#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <logger.h>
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
  const struct training_settings settings = {.learning_rate = 0.1, .weight_decay = 0.01, .patience = 10, .max_epochs = 200};
  struct training *training = training_create(&settings);
  if (training == NULL) {
    return JOB_REFUSED;
  }
  double first_parameters[] = {1.0, -2.0, 0.5};
  double second_parameters[] = {3.0, -1.0};
  int status = training_add_group(training, first_parameters, 3, 1);
  status += training_add_group(training, second_parameters, 2, 0);
  if (status != 0) {
    training_destroy(training);
    return JOB_REFUSED;
  }
  status = training_start(training);
  if (status != 0) {
    training_destroy(training);
    return JOB_REFUSED;
  }
  double *gradient = training_begin_gradient(training, 0);
  if (gradient == NULL) {
    training_destroy(training);
    return JOB_REFUSED;
  }
  gradient[0] = 0.5;
  gradient[1] = -0.25;
  gradient[2] = 1.0;
  gradient = training_begin_gradient(training, 1);
  if (gradient == NULL) {
    training_destroy(training);
    return JOB_REFUSED;
  }
  gradient[0] = 0.25;
  gradient[1] = -1.0;
  status = training_add_gradient(training, 0);
  status += training_add_gradient(training, 1);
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
  const struct training_settings settings = {.learning_rate = 0.1, .weight_decay = 0.01, .patience = 10, .max_epochs = 200};
  struct training *training = training_create(&settings);
  if (training == NULL) {
    return JOB_REFUSED;
  }
  double first_parameters[] = {1.0};
  double second_parameters[] = {2.0, -1.0};
  double third_parameters[] = {3.0, -2.0, 1.0};
  int status = training_add_group(training, first_parameters, 1, 1);
  status += training_add_group(training, second_parameters, 2, 0);
  status += training_add_group(training, third_parameters, 3, 1);
  training_destroy(training);
  return (status == 0) ? JOB_DONE : JOB_REFUSED;
}

/**
 * Room for the text of one logged refusal.
 */
#define MEMORY_RECORDER_TEXT_SIZE 64

/**
 * A destination that keeps the last refusal it was given.
 */
struct allocation_recorder {

  /**
   * How many messages came since the recorder was cleared.
   *
   * @var int message_count.
   */
  int message_count;

  /**
   * The text of the last message.
   *
   * @var char text[MEMORY_RECORDER_TEXT_SIZE].
   */
  char text[MEMORY_RECORDER_TEXT_SIZE];

  /**
   * The destination, kept at its address until it is removed.
   *
   * @var struct logger_destination destination.
   */
  struct logger_destination destination;
};

/**
 * Keep one message in the allocation recorder.
 *
 * @param const struct logger_message *message
 *   The message.
 * @param void *context
 *   The allocation recorder.
 *
 * @return int
 *   Always 0.
 */
static int record_memory_log(const struct logger_message *message, void *context) {
  struct allocation_recorder *recorder = context;
  recorder->message_count = recorder->message_count + 1;
  (void)snprintf(recorder->text, sizeof(recorder->text), "%s", message->text);
  return 0;
}

/**
 * Start an allocation recorder: clear it and give it a destination for errors.
 *
 * @param struct allocation_recorder *recorder
 *   The recorder to start.
 */
static void allocation_recorder_start(struct allocation_recorder *recorder) {
  recorder->message_count = 0;
  recorder->text[0] = '\0';
  recorder->destination = (struct logger_destination){record_memory_log, recorder, LOGGER_ERROR};
  (void)logger_add(&recorder->destination);
}

/**
 * Stop an allocation recorder: take its destination away again.
 *
 * @param struct allocation_recorder *recorder
 *   The recorder to stop.
 */
static void allocation_recorder_stop(struct allocation_recorder *recorder) {
  (void)logger_remove(&recorder->destination);
}

/**
 * Check that a run with enough memory logged nothing, or that one with a
 * failed allocation logged exactly one "no memory".
 *
 * @param struct allocation_recorder *recorder
 *   The recorder, started before the run.
 * @param int is_memory_failed
 *   1 when an allocation was made to fail, otherwise 0.
 *
 * @return int
 *   1 when the log is as expected, otherwise 0.
 */
static int check_memory_log(struct allocation_recorder *recorder, int is_memory_failed) {
  if (is_memory_failed != 0) {
    // A failure from one call on can refuse the same call twice, so the
    // count may be more than one; every text is "no memory".
    return recorder->message_count >= 1 && strcmp(recorder->text, "no memory") == 0;
  }
  return recorder->message_count == 0;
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
  struct allocation_recorder recorder;
  allocation_recorder_start(&recorder);
  const size_t earlier_call_count = allocator_counter_calls(counter);
  const enum job_result result = job->run();
  const size_t call_count = allocator_counter_calls(counter) - earlier_call_count;
  int is_right = (result == JOB_DONE && call_count == job->call_count && check_memory_log(&recorder, 0));
  for (size_t i = 1; i <= call_count; i++) {
    allocator_counter_fail_once(counter, i);
    allocation_recorder_start(&recorder);
    const enum job_result result_of_one = job->run();
    const int log_of_one = check_memory_log(&recorder, 1);
    allocator_counter_fail_from(counter, i);
    allocation_recorder_start(&recorder);
    const enum job_result result_of_all = job->run();
    const int log_of_all = check_memory_log(&recorder, 1);
    allocation_recorder_stop(&recorder);
    allocator_counter_fail_none(counter);
    const size_t block_count = allocator_counter_blocks(counter);
    const int refused = result_of_one == JOB_REFUSED && result_of_all == JOB_REFUSED;
    const int logged = log_of_one != 0 && log_of_all != 0;
    if (refused == 0 || logged == 0 || block_count != 0) {
      printf("  Allocation %zu fails: results %d and %d, logs %d and %d, and %zu blocks are left.\n", i, (int)result_of_one, (int)result_of_all, log_of_one, log_of_all, block_count);
      is_right = 0;
    }
  }
  allocation_recorder_stop(&recorder);
  char name[NAME_SIZE];
  snprintf(name, sizeof(name), "it asks for memory %zu times (%zu), and reports each failure", job->call_count, call_count);
  return unit_test_report(job->name, is_right, name);
}

/**
 * Make one training with two groups of 3 and 2 values, not started.
 *
 * @param double *first_parameters
 *   The first group's parameters.
 * @param double *second_parameters
 *   The second group's parameters.
 *
 * @return struct training*
 *   The training, or NULL when a call was refused.
 */
static struct training *make_two_group_training(double *first_parameters, double *second_parameters) {
  const struct training_settings settings = {.learning_rate = 0.1, .weight_decay = 0.01, .patience = 10, .max_epochs = 200};
  struct training *training = training_create(&settings);
  if (training == NULL) {
    return NULL;
  }
  int status = training_add_group(training, first_parameters, 3, 1);
  status += training_add_group(training, second_parameters, 2, 0);
  if (status != 0) {
    training_destroy(training);
    return NULL;
  }
  return training;
}

/**
 * Take one step of one example per group.
 *
 * @param struct training *training
 *   The training, started.
 *
 * @return int
 *   0 on success, 1 otherwise.
 */
static int take_one_step(struct training *training) {
  double *gradient = training_begin_gradient(training, 0);
  if (gradient == NULL) {
    return 1;
  }
  gradient[0] = 0.5;
  gradient[1] = -0.25;
  gradient[2] = 1.0;
  gradient = training_begin_gradient(training, 1);
  if (gradient == NULL) {
    return 1;
  }
  gradient[0] = 0.25;
  gradient[1] = -1.0;
  int status = training_add_gradient(training, 0);
  status += training_add_gradient(training, 1);
  status += training_step(training, 1.0);
  return status;
}

/**
 * Count how often `training_start()` asks for memory, with memory enough.
 *
 * @param struct allocator_counter *counter
 *   The counter behind the allocator.
 *
 * @return int
 *   The number of calls, or -1 when the start was refused.
 */
static int count_start_allocations(struct allocator_counter *counter) {
  double first_parameters[] = {1.0, -2.0, 0.5};
  double second_parameters[] = {3.0, -1.0};
  struct training *training = make_two_group_training(first_parameters, second_parameters);
  if (training == NULL) {
    return -1;
  }
  const size_t before = allocator_counter_calls(counter);
  const int status = training_start(training);
  const size_t calls = allocator_counter_calls(counter) - before;
  training_destroy(training);
  return (status == 0) ? (int)calls : -1;
}

/**
 * Let each allocation of `training_start()` fail once, then start again.
 *
 * A failed start must give everything back: the blocks are as many as
 * before the call. The start is then repeated with memory enough, one
 * step is taken, and the training is destroyed, with no block left.
 *
 * @param struct allocator_counter *counter
 *   The counter behind the allocator. It has no block now.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_start_retry(struct allocator_counter *counter) {
  const int start_calls = count_start_allocations(counter);
  int failures = unit_test_report("training_start()", start_calls > 0, "it counts its allocations");
  char name[NAME_SIZE];
  for (size_t i = 1; i <= (size_t)start_calls; i++) {
    double first_parameters[] = {1.0, -2.0, 0.5};
    double second_parameters[] = {3.0, -1.0};
    struct training *training = make_two_group_training(first_parameters, second_parameters);
    if (training == NULL) {
      failures += unit_test_report("training_start()", 0, "it makes the training for the retry");
      break;
    }
    const size_t before_blocks = allocator_counter_blocks(counter);
    allocator_counter_fail_once(counter, i);
    const int first_result = training_start(training);
    allocator_counter_fail_none(counter);
    snprintf(name, sizeof(name), "it refuses when allocation %zu of the start fails", i);
    failures += unit_test_report("training_start()", first_result == 1, name);
    snprintf(name, sizeof(name), "it gives back everything when allocation %zu of the start fails", i);
    const size_t after_blocks = allocator_counter_blocks(counter);
    failures += unit_test_report("training_start()", after_blocks == before_blocks, name);
    snprintf(name, sizeof(name), "it starts again with memory after allocation %zu fails", i);
    const int retry_result = training_start(training);
    failures += unit_test_report("training_start()", retry_result == 0, name);
    snprintf(name, sizeof(name), "it steps after the retry of allocation %zu", i);
    const int step_result = take_one_step(training);
    failures += unit_test_report("training_step()", step_result == 0, name);
    training_destroy(training);
    snprintf(name, sizeof(name), "no block is left after the retry of allocation %zu", i);
    const size_t left_blocks = allocator_counter_blocks(counter);
    failures += unit_test_report("allocator_counter_blocks()", left_blocks == 0, name);
  }
  return failures;
}

/** {@inheritdoc} */
int run_allocation_unit_tests(struct allocator_counter *counter) {
  const struct allocating_job jobs[] = {
    {"training_create(), two adds, training_start() and one step", make_started_training, 15},
    {"training_create() and three adds", add_three_groups, 4}
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(jobs) / sizeof(jobs[0]); i++) {
    failure_count += check_job(&jobs[i], counter);
  }
  failure_count += check_start_retry(counter);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
