#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <adamw.h>
#include <logger.h>
#include <prng.h>
#include <test.h>
#include "../include/training.h"
#include "adamw_step_wrapper.h"
#include "training_unit_tests.h"

/**
 * The tolerance of the known-answer checks: the reference computes the AdamW
 * update in its own order, so it agrees within this, and no looser.
 */
#define TRAINING_TEST_TOLERANCE 1e-12

/**
 * The learning rate of the checks.
 */
#define TRAINING_TEST_LEARNING_RATE 0.1

/**
 * The weight decay of the checks.
 */
#define TRAINING_TEST_WEIGHT_DECAY 0.01

/**
 * The patience of the checks: how many epochs without a better loss.
 */
#define TRAINING_TEST_PATIENCE 10

/**
 * The maximum number of epochs of the checks.
 */
#define TRAINING_TEST_MAX_EPOCHS 200

/**
 * A value no expected result holds: buffers the code writes start with it, so
 * a write that goes to the wrong place leaves it behind and fails the check.
 */
#define TRAINING_TEST_SENTINEL 99.0

/**
 * The fixed seed of the random checks, so a failure comes back when re-run.
 */
#define TRAINING_TEST_SEED 20261224ULL

/**
 * The settings of a check that needs no other value.
 */
static const struct training_settings training_test_settings = {.learning_rate = TRAINING_TEST_LEARNING_RATE, .weight_decay = TRAINING_TEST_WEIGHT_DECAY, .patience = TRAINING_TEST_PATIENCE, .max_epochs = TRAINING_TEST_MAX_EPOCHS};

/**
 * One group of the independent reference: its own moments, sum and expected
 * parameters, worked out from the AdamW formulas without calling the
 * libraries under test.
 */
struct reference_group {

  /**
   * The expected parameters, stepped in place by the reference only.
   *
   * @var double *parameters.
   */
  double *parameters;

  /**
   * The first moment, one value per parameter.
   *
   * @var double *first_moment.
   */
  double *first_moment;

  /**
   * The second moment, one value per parameter.
   *
   * @var double *second_moment.
   */
  double *second_moment;

  /**
   * The gradient sum of the current batch, divided by the step.
   *
   * @var double *sum.
   */
  double *sum;

  /**
   * The number of parameter values.
   *
   * @var int parameter_count.
   */
  int parameter_count;

  /**
   * The weight decay of the group: the settings' value, or 0.
   *
   * @var double weight_decay.
   */
  double weight_decay;

  /**
   * The number of steps taken, counted from one at the first step.
   *
   * @var int64_t step_count.
   */
  int64_t step_count;
};

/**
 * Fill an array with the sentinel value.
 *
 * @param double *values
 *   The array to fill.
 * @param int count
 *   How many values it holds.
 */
static void fill_with_sentinel(double *values, int count) {
  // The sentinel holds no expected result, so an untouched value shows.
  for (int i = 0; i < count; i++) {
    values[i] = TRAINING_TEST_SENTINEL;
  }
}

/**
 * Save both groups' parameters, filling the saved arrays with the sentinel
 * first so a copy that misses a value shows instead of passing by luck.
 *
 * @param double *first_parameters
 *   The first group's parameters.
 * @param double *first_saved
 *   Where the first group's parameters are saved.
 * @param double *second_parameters
 *   The second group's parameters.
 * @param double *second_saved
 *   Where the second group's parameters are saved.
 */
static void save_epoch_parameters(double *first_parameters, double *first_saved, double *second_parameters, double *second_saved) {
  fill_with_sentinel(first_saved, 2);
  fill_with_sentinel(second_saved, 3);
  for (int i = 0; i < 2; i++) {
    first_saved[i] = first_parameters[i];
  }
  for (int i = 0; i < 3; i++) {
    second_saved[i] = second_parameters[i];
  }
}

/**
 * Set every value of an array to zero.
 *
 * @param double *values
 *   The array to clear.
 * @param int count
 *   How many values it holds.
 */
static void zero_array(double *values, int count) {
  for (int i = 0; i < count; i++) {
    values[i] = 0.0;
  }
}

/**
 * Take one AdamW step of the reference over one group.
 *
 * The sum is divided by `divisor` first, then the two moments join the mean
 * gradient, the bias correction divides them back to the gradient's scale,
 * and the decay and the Adam step move the parameters, in the order of
 * algorithm 2 of Loshchilov and Hutter.
 *
 * @param struct reference_group *group
 *   The group to step.
 * @param double learning_rate
 *   The learning rate of the step.
 * @param double divisor
 *   What the group's sum is divided by.
 */
static void reference_step_group(struct reference_group *group, double learning_rate, double divisor) {
  // Divide the batch sum, then count this step from one.
  for (int i = 0; i < group->parameter_count; i++) {
    group->sum[i] = group->sum[i] / divisor;
  }
  group->step_count = group->step_count + 1;
  double step_number = (double)group->step_count;
  double first_correction = 1.0 - pow(ADAMW_BETA1, step_number);
  double second_correction = 1.0 - pow(ADAMW_BETA2, step_number);
  double decay_factor = 1.0 - learning_rate * group->weight_decay;

  // Update every parameter from its mean gradient.
  for (int i = 0; i < group->parameter_count; i++) {
    double gradient = group->sum[i];
    group->first_moment[i] = ADAMW_BETA1 * group->first_moment[i] + (1.0 - ADAMW_BETA1) * gradient;
    group->second_moment[i] = ADAMW_BETA2 * group->second_moment[i] + (1.0 - ADAMW_BETA2) * gradient * gradient;
    double corrected_first = group->first_moment[i] / first_correction;
    double corrected_second = group->second_moment[i] / second_correction;
    double adam_step = learning_rate * corrected_first / (sqrt(corrected_second) + ADAMW_EPSILON);
    group->parameters[i] = group->parameters[i] * decay_factor - adam_step;
  }

  // The sum is spent: zero it for the next batch, as the training does.
  zero_array(group->sum, group->parameter_count);
}

/**
 * Write one example's gradient into a group's buffer and add it.
 *
 * The buffer is filled with the sentinel first, so a value the caller forgot
 * would show up in the sum instead of passing by luck.
 *
 * @param struct training *training
 *   The training, started.
 * @param int group_index
 *   The group, counted from 0.
 * @param const double *values
 *   The gradient of one example.
 * @param int count
 *   How many values the group holds.
 *
 * @return int
 *   0 on success, 1 when the buffer is NULL or the add is refused.
 */
static int write_gradient(struct training *training, int group_index, const double *values, int count) {
  double *gradient = training_begin_gradient(training, group_index);
  if (gradient == NULL) {
    return 1;
  }
  fill_with_sentinel(gradient, count);
  for (int i = 0; i < count; i++) {
    gradient[i] = values[i];
  }
  return training_add_gradient(training, group_index);
}

/**
 * Room for the text of one logged refusal.
 */
#define LOG_RECORDER_TEXT_SIZE 128

/**
 * A destination that keeps the last refusal it was given.
 */
struct log_recorder {

  /**
   * How many messages came since the recorder was cleared.
   *
   * @var int message_count.
   */
  int message_count;

  /**
   * The level of the last message.
   *
   * @var enum logger_level level.
   */
  enum logger_level level;

  /**
   * The source of the last message.
   *
   * @var const char *source.
   */
  const char *source;

  /**
   * The text of the last message.
   *
   * @var char text[LOG_RECORDER_TEXT_SIZE].
   */
  char text[LOG_RECORDER_TEXT_SIZE];

  /**
   * The destination, kept at its address until it is removed.
   *
   * @var struct logger_destination destination.
   */
  struct logger_destination destination;
};

/**
 * Keep one message in the recorder: its level, source and text.
 *
 * @param const struct logger_message *message
 *   The message.
 * @param void *context
 *   The recorder.
 *
 * @return int
 *   Always 0.
 */
static int record_log_message(const struct logger_message *message, void *context) {
  struct log_recorder *recorder = context;
  recorder->message_count = recorder->message_count + 1;
  recorder->level = message->level;
  recorder->source = message->source;
  (void)snprintf(recorder->text, sizeof(recorder->text), "%s", message->text);
  return 0;
}

/**
 * Clear a recorder, so the next refusal is the only one it holds.
 *
 * @param struct log_recorder *recorder
 *   The recorder to clear.
 */
static void log_recorder_clear(struct log_recorder *recorder) {
  recorder->message_count = 0;
  recorder->level = LOGGER_EMERGENCY;
  recorder->source = NULL;
  recorder->text[0] = '\0';
}

/**
 * Start a recorder: clear it and give it a destination for errors.
 *
 * @param struct log_recorder *recorder
 *   The recorder to start.
 */
static void log_recorder_start(struct log_recorder *recorder) {
  log_recorder_clear(recorder);
  recorder->destination = (struct logger_destination){record_log_message, recorder, LOGGER_ERROR};
  (void)logger_add(&recorder->destination);
}

/**
 * Stop a recorder: take its destination away again.
 *
 * @param struct log_recorder *recorder
 *   The recorder to stop.
 */
static void log_recorder_stop(struct log_recorder *recorder) {
  (void)logger_remove(&recorder->destination);
}

/**
 * Check that a refusal logged exactly one error from "training", with the text.
 *
 * @param struct log_recorder *recorder
 *   The recorder, cleared before the call under test.
 * @param const char *expected_text
 *   The text the refusal should have logged.
 *
 * @return int
 *   The number of failed checks: 0 or 2.
 */
static int check_logged_refusal(struct log_recorder *recorder, const char *expected_text) {
  int failures = unit_test_text("training: the refusal is logged", recorder->text, expected_text);
  const int is_one_error = recorder->message_count == 1 && recorder->level == LOGGER_ERROR;
  failures += unit_test_report("training: the refusal is logged", is_one_error, expected_text);
  const int is_training = recorder->source != NULL && strcmp(recorder->source, "training") == 0;
  failures += unit_test_report("training: the refusal is logged", is_training, expected_text);
  return failures;
}

/**
 * One settings value that `training_create()` must refuse.
 */
struct refused_settings_row {

  /**
   * What is wrong with the call, said in plain words.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The learning rate of the call.
   *
   * @var double learning_rate.
   */
  double learning_rate;

  /**
   * The weight decay of the call.
   *
   * @var double weight_decay.
   */
  double weight_decay;
};

/**
 * Checks that `training_create()` refuses bad settings and accepts good ones.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_create_validation(void) {
  int failures = 0;
  struct training *refused = training_create(NULL);
  failures += unit_test_report("training_create()", refused == NULL, "it refuses no settings");
  training_destroy(refused);
  const struct refused_settings_row rows[] = {
    {"a learning rate of 0", 0.0, TRAINING_TEST_WEIGHT_DECAY},
    {"a negative learning rate", -0.1, TRAINING_TEST_WEIGHT_DECAY},
    {"a negative weight decay", TRAINING_TEST_LEARNING_RATE, -0.01},
    {"a weight decay of minus infinity", TRAINING_TEST_LEARNING_RATE, -INFINITY},
    {"a learning rate that is not a number", NAN, TRAINING_TEST_WEIGHT_DECAY},
    {"a weight decay that is not a number", TRAINING_TEST_LEARNING_RATE, NAN},
    {"an infinite learning rate", INFINITY, TRAINING_TEST_WEIGHT_DECAY},
    {"an infinite weight decay", TRAINING_TEST_LEARNING_RATE, INFINITY},
    {"a learning rate times a weight decay a little above 1", 0.5, 2.0000000000000004},
    {"a learning rate times a weight decay that is infinite", DBL_MAX, 2.0},
  };
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    const struct training_settings settings = {.learning_rate = rows[i].learning_rate, .weight_decay = rows[i].weight_decay, .patience = TRAINING_TEST_PATIENCE, .max_epochs = TRAINING_TEST_MAX_EPOCHS};
    struct training *training = training_create(&settings);
    const int is_refused = (training == NULL);
    training_destroy(training);
    failures += unit_test_report("training_create() refuses", is_refused, rows[i].name);
  }
  const struct training_settings no_patience = {.learning_rate = TRAINING_TEST_LEARNING_RATE, .weight_decay = TRAINING_TEST_WEIGHT_DECAY, .patience = 0, .max_epochs = TRAINING_TEST_MAX_EPOCHS};
  struct training *limited = training_create(&no_patience);
  failures += unit_test_report("training_create() refuses", limited == NULL, "it refuses a patience of 0");
  training_destroy(limited);
  const struct training_settings negative_patience = {.learning_rate = TRAINING_TEST_LEARNING_RATE, .weight_decay = TRAINING_TEST_WEIGHT_DECAY, .patience = -1, .max_epochs = TRAINING_TEST_MAX_EPOCHS};
  limited = training_create(&negative_patience);
  failures += unit_test_report("training_create() refuses", limited == NULL, "it refuses a negative patience");
  training_destroy(limited);
  const struct training_settings no_max_epochs = {.learning_rate = TRAINING_TEST_LEARNING_RATE, .weight_decay = TRAINING_TEST_WEIGHT_DECAY, .patience = TRAINING_TEST_PATIENCE, .max_epochs = 0};
  limited = training_create(&no_max_epochs);
  failures += unit_test_report("training_create() refuses", limited == NULL, "it refuses a max_epochs of 0");
  training_destroy(limited);
  const struct training_settings negative_max_epochs = {.learning_rate = TRAINING_TEST_LEARNING_RATE, .weight_decay = TRAINING_TEST_WEIGHT_DECAY, .patience = TRAINING_TEST_PATIENCE, .max_epochs = -3};
  limited = training_create(&negative_max_epochs);
  failures += unit_test_report("training_create() refuses", limited == NULL, "it refuses a negative max_epochs");
  training_destroy(limited);
  struct training *training = training_create(&training_test_settings);
  failures += unit_test_report("training_create()", training != NULL, "it accepts finite, positive values");
  training_destroy(training);
  training_destroy(NULL);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks that `training_create()` accepts a learning rate times a weight decay of
 * exactly 1, the largest product that doesn't turn a parameter's sign.
 *
 * @return int
 *   Returns EXIT_SUCCESS if the check passes, otherwise EXIT_FAILURE.
 */
static int check_create_full_decay(void) {
  const struct training_settings settings = {.learning_rate = 0.5, .weight_decay = 2.0, .patience = TRAINING_TEST_PATIENCE, .max_epochs = TRAINING_TEST_MAX_EPOCHS};
  struct training *training = training_create(&settings);
  const int is_accepted = (training != NULL);
  training_destroy(training);
  return unit_test_report("training_create()", is_accepted, "it accepts a learning rate times a weight decay of exactly 1");
}

/**
 * Checks the refusals of `training_add_group()` and the order after a start.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_add_validation(void) {
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return unit_test_report("training_create()", 0, "it accepts the settings");
  }
  double first_parameters[] = {1.0, -2.0};
  double second_parameters[] = {3.0};
  int failures = 0;
  int status = training_add_group(NULL, first_parameters, 2, 1);
  failures += unit_test_report("training_add_group()", status == 1, "it refuses no training");
  status = training_add_group(training, NULL, 2, 1);
  failures += unit_test_report("training_add_group()", status == 1, "it refuses no parameters");
  status = training_add_group(training, first_parameters, 0, 1);
  failures += unit_test_report("training_add_group()", status == 1, "it refuses a count of 0");
  status = training_add_group(training, first_parameters, -2, 1);
  failures += unit_test_report("training_add_group()", status == 1, "it refuses a negative count");
  status = training_add_group(training, first_parameters, 2, 2);
  failures += unit_test_report("training_add_group()", status == 1, "it refuses a decay flag of 2");
  status = training_add_group(training, first_parameters, 2, -1);
  failures += unit_test_report("training_add_group()", status == 1, "it refuses a decay flag of -1");
  status = training_add_group(training, first_parameters, 2, 1);
  failures += unit_test_report("training_add_group()", status == 0, "it accepts a first group");
  status = training_add_group(training, first_parameters, 2, 1);
  failures += unit_test_report("training_add_group()", status == 1, "it refuses the same parameters twice");
  status = training_add_group(training, second_parameters, 1, 0);
  failures += unit_test_report("training_add_group()", status == 0, "it accepts a second group");
  status = training_start(training);
  failures += unit_test_report("training_start()", status == 0, "it starts with two groups");
  double late_parameters[] = {4.0};
  status = training_add_group(training, late_parameters, 1, 1);
  failures += unit_test_report("training_add_group()", status == 1, "it refuses a group after the start");
  training_destroy(training);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks that a total past `INT_MAX` is refused.
 *
 * `training_add_group()` only stores the descriptor, so a group of `INT_MAX`
 * values needs no such array: the check works out the total only.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_add_total_overflow(void) {
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return unit_test_report("training_create()", 0, "it accepts the settings");
  }
  double parameters[] = {1.0};
  double other_parameters[] = {2.0};
  int status = training_add_group(training, parameters, INT_MAX, 1);
  int failures = unit_test_report("training_add_group()", status == 0, "it accepts a group of INT_MAX values");
  status = training_add_group(training, other_parameters, 1, 1);
  failures += unit_test_report("training_add_group()", status == 1, "it refuses a total past INT_MAX");
  const int total = training_count_parameters(training);
  failures += unit_test_value("training_count_parameters()", (double)total, (double)INT_MAX, 0.0);
  training_destroy(training);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the count of parameters, before and after the start.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_count_parameters(void) {
  int parameter_count = training_count_parameters(NULL);
  int failures = unit_test_value("training_count_parameters()", (double)parameter_count, 0.0, 0.0);
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return unit_test_report("training_create()", 0, "it accepts the settings");
  }
  parameter_count = training_count_parameters(training);
  failures += unit_test_value("training_count_parameters()", (double)parameter_count, 0.0, 0.0);
  double first_parameters[] = {1.0, -2.0};
  double second_parameters[] = {3.0, -1.0, 0.5};
  double third_parameters[] = {4.0};
  double fourth_parameters[] = {5.0, -3.0};
  int status = training_add_group(training, first_parameters, 2, 1);
  status += training_add_group(training, second_parameters, 3, 0);
  status += training_add_group(training, third_parameters, 1, 1);
  status += training_add_group(training, fourth_parameters, 2, 1);
  failures += unit_test_report("training_add_group()", status == 0, "it accepts four groups");
  parameter_count = training_count_parameters(training);
  failures += unit_test_value("training_count_parameters()", (double)parameter_count, 8.0, 0.0);
  status = training_start(training);
  failures += unit_test_report("training_start()", status == 0, "it starts");
  parameter_count = training_count_parameters(training);
  failures += unit_test_value("training_count_parameters()", (double)parameter_count, 8.0, 0.0);
  training_destroy(training);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the refusals of `training_start()`.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_start_validation(void) {
  int training_start_result = training_start(NULL);
  int failures = unit_test_report("training_start()", training_start_result == 1, "it refuses no training");
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return unit_test_report("training_create()", 0, "it accepts the settings");
  }
  training_start_result = training_start(training);
  failures += unit_test_report("training_start()", training_start_result == 1, "it refuses a training with no groups");
  double parameters[] = {1.0};
  const int status = training_add_group(training, parameters, 1, 1);
  failures += unit_test_report("training_add_group()", status == 0, "it accepts one group");
  training_start_result = training_start(training);
  failures += unit_test_report("training_start()", training_start_result == 0, "it starts with one group");
  training_start_result = training_start(training);
  failures += unit_test_report("training_start()", training_start_result == 1, "it refuses a second start");
  training_destroy(training);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks that the batch calls are refused before the start.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_before_start(void) {
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return unit_test_report("training_create()", 0, "it accepts the settings");
  }
  double parameters[] = {1.0, -2.0};
  const int status = training_add_group(training, parameters, 2, 1);
  if (status != 0) {
    training_destroy(training);
    return unit_test_report("training_add_group()", 0, "it accepts one group");
  }
  int failures = 0;
  double *gradient_buffer = training_begin_gradient(training, 0);
  failures += unit_test_report("training_begin_gradient()", gradient_buffer == NULL, "it gives no buffer before the start");
  gradient_buffer = training_begin_gradient(NULL, 0);
  failures += unit_test_report("training_begin_gradient()", gradient_buffer == NULL, "it gives no buffer for no training");
  int training_add_gradient_result = training_add_gradient(training, 0);
  failures += unit_test_report("training_add_gradient()", training_add_gradient_result == 1, "it refuses a gradient before the start");
  training_add_gradient_result = training_add_gradient(NULL, 0);
  failures += unit_test_report("training_add_gradient()", training_add_gradient_result == 1, "it refuses a gradient for no training");
  int training_step_result = training_step(training, 1.0);
  failures += unit_test_report("training_step()", training_step_result == 1, "it refuses a step before the start");
  training_destroy(training);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the indexes of `training_begin_gradient()` after the start.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_gradient_index(void) {
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return unit_test_report("training_create()", 0, "it accepts the settings");
  }
  double first_parameters[] = {1.0, -2.0};
  double second_parameters[] = {3.0};
  int status = training_add_group(training, first_parameters, 2, 1);
  status += training_add_group(training, second_parameters, 1, 0);
  status += training_start(training);
  if (status != 0) {
    training_destroy(training);
    return unit_test_report("training_start()", 0, "it accepts two groups");
  }
  int failures = 0;
  double *gradient_buffer = training_begin_gradient(training, -1);
  failures += unit_test_report("training_begin_gradient()", gradient_buffer == NULL, "it refuses a negative index");
  gradient_buffer = training_begin_gradient(training, 2);
  failures += unit_test_report("training_begin_gradient()", gradient_buffer == NULL, "it refuses an index past the list");
  double *first_buffer = training_begin_gradient(training, 0);
  failures += unit_test_report("training_begin_gradient()", first_buffer != NULL, "it gives the first group's buffer");
  double *second_buffer = training_begin_gradient(training, 1);
  failures += unit_test_report("training_begin_gradient()", second_buffer != NULL, "it gives the second group's buffer");
  failures += unit_test_report("training_begin_gradient()", first_buffer != second_buffer, "each group has its own buffer");
  double *again_buffer = training_begin_gradient(training, 0);
  failures += unit_test_report("training_begin_gradient()", again_buffer == first_buffer, "the same group gives the same buffer");
  training_destroy(training);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks that one gradient can be added only once, until it is begun again.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_gradient_single_use(void) {
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return unit_test_report("training_create()", 0, "it accepts the settings");
  }
  double parameters[] = {1.0, -2.0};
  int status = training_add_group(training, parameters, 2, 1);
  status += training_start(training);
  if (status != 0) {
    training_destroy(training);
    return unit_test_report("training_start()", 0, "it accepts one group");
  }
  int failures = 0;
  int training_add_gradient_result = training_add_gradient(training, 0);
  failures += unit_test_report("training_add_gradient()", training_add_gradient_result == 1, "it refuses a gradient that was not begun");
  training_add_gradient_result = training_add_gradient(training, -1);
  failures += unit_test_report("training_add_gradient()", training_add_gradient_result == 1, "it refuses a negative index");
  training_add_gradient_result = training_add_gradient(training, 1);
  failures += unit_test_report("training_add_gradient()", training_add_gradient_result == 1, "it refuses an index past the list");
  const double gradient[] = {0.5, -0.25};
  status = write_gradient(training, 0, gradient, 2);
  failures += unit_test_report("training_add_gradient()", status == 0, "it adds a begun gradient");
  training_add_gradient_result = training_add_gradient(training, 0);
  failures += unit_test_report("training_add_gradient()", training_add_gradient_result == 1, "it refuses the same gradient twice");
  double *buffer = training_begin_gradient(training, 0);
  failures += unit_test_report("training_begin_gradient()", buffer != NULL, "it begins the gradient again");
  if (buffer != NULL) {
    buffer[0] = 0.5;
    buffer[1] = -0.25;
  }
  training_add_gradient_result = training_add_gradient(training, 0);
  failures += unit_test_report("training_add_gradient()", training_add_gradient_result == 0, "it adds the gradient begun again");
  int training_step_result = training_step(training, 1.0);
  failures += unit_test_report("training_step()", training_step_result == 0, "it steps after a gradient");
  training_step_result = training_step(training, 1.0);
  failures += unit_test_report("training_step()", training_step_result == 1, "it refuses a step without a new gradient");
  training_destroy(training);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks that a refused step leaves the parameters untouched.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_step_without_gradient(void) {
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return unit_test_report("training_create()", 0, "it accepts the settings");
  }
  double first_parameters[] = {1.0, -2.0};
  double second_parameters[] = {3.0, -1.0, 0.5};
  const double first_original[] = {1.0, -2.0};
  const double second_original[] = {3.0, -1.0, 0.5};
  int status = training_add_group(training, first_parameters, 2, 1);
  status += training_add_group(training, second_parameters, 3, 0);
  status += training_start(training);
  if (status != 0) {
    training_destroy(training);
    return unit_test_report("training_start()", 0, "it accepts two groups");
  }
  int failures = 0;
  int training_step_result = training_step(training, 1.0);
  failures += unit_test_report("training_step()", training_step_result == 1, "it refuses a step with no gradient");
  failures += unit_test_identical("training_step()", first_parameters, first_original, 2);
  failures += unit_test_identical("training_step()", second_parameters, second_original, 3);
  const double first_gradient[] = {0.5, -0.25};
  status = write_gradient(training, 0, first_gradient, 2);
  failures += unit_test_report("training_add_gradient()", status == 0, "it adds the first group's gradient");
  training_step_result = training_step(training, 1.0);
  failures += unit_test_report("training_step()", training_step_result == 1, "it refuses a step while a group has no gradient");
  failures += unit_test_identical("training_step()", first_parameters, first_original, 2);
  const double second_gradient[] = {0.25, -1.0, 0.75};
  status = write_gradient(training, 1, second_gradient, 3);
  failures += unit_test_report("training_add_gradient()", status == 0, "it adds the second group's gradient");
  training_step_result = training_step(training, 1.0);
  failures += unit_test_report("training_step()", training_step_result == 0, "it steps once every group has a gradient");
  training_destroy(training);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks that a step with a gradient asked for but not added is refused.
 *
 * The second example's gradient is written into the buffer and left there.
 * The step is refused and the parameters keep their bits, the gradient is
 * then added, and the step gives the result of both examples together.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_step_with_unadded_gradient(void) {
  double parameters[] = {1.0, -2.0};
  const double original[] = {1.0, -2.0};
  double expected[] = {1.0, -2.0};
  double first_moment[] = {0.0, 0.0};
  double second_moment[] = {0.0, 0.0};
  double sum[] = {0.0, 0.0};
  struct reference_group group = {.parameters = expected, .first_moment = first_moment, .second_moment = second_moment, .sum = sum, .parameter_count = 2, .weight_decay = TRAINING_TEST_WEIGHT_DECAY, .step_count = 0};
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return unit_test_report("training_create()", 0, "it accepts the settings");
  }
  int status = training_add_group(training, parameters, 2, 1);
  status += training_start(training);
  if (status != 0) {
    training_destroy(training);
    return unit_test_report("training_start()", 0, "it accepts one group");
  }
  const double first_gradient[] = {0.5, -0.25};
  const double second_gradient[] = {-1.0, 0.75};
  status = write_gradient(training, 0, first_gradient, 2);
  int failures = unit_test_report("training_add_gradient()", status == 0, "it adds the first example");
  double *buffer = training_begin_gradient(training, 0);
  failures += unit_test_report("training_begin_gradient()", buffer != NULL, "it gives the buffer for the second example");
  if (buffer != NULL) {
    buffer[0] = second_gradient[0];
    buffer[1] = second_gradient[1];
  }
  int training_step_result = training_step(training, 2.0);
  failures += unit_test_report("training_step()", training_step_result == 1, "it refuses a step with a gradient asked for but not added");
  failures += unit_test_identical("training_step()", parameters, original, 2);
  int training_add_gradient_result = training_add_gradient(training, 0);
  failures += unit_test_report("training_add_gradient()", training_add_gradient_result == 0, "it adds the waiting gradient");
  training_step_result = training_step(training, 2.0);
  failures += unit_test_report("training_step()", training_step_result == 0, "it steps once the gradient is added");
  sum[0] = first_gradient[0] + second_gradient[0];
  sum[1] = first_gradient[1] + second_gradient[1];
  reference_step_group(&group, TRAINING_TEST_LEARNING_RATE, 2.0);
  failures += unit_test_array("training: the step uses both examples", parameters, expected, 2, TRAINING_TEST_TOLERANCE);
  training_destroy(training);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Check the gradient of the last step: it is the batch's divided sum, for each
 * group its own, also after the training is finished, and the next batch
 * starts at 0 again.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_step_gradient(void) {
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return unit_test_report("training_create()", 0, "it accepts the settings");
  }
  double first_parameters[] = {1.0, -2.0};
  double second_parameters[] = {3.0};
  int status = training_add_group(training, first_parameters, 2, 1);
  status += training_add_group(training, second_parameters, 1, 0);
  status += training_start(training);
  if (status != 0) {
    training_destroy(training);
    return unit_test_report("training_start()", 0, "it accepts two groups");
  }

  // The values and their sums are exact in a double. The divisors aren't 1, so a
  // sum that isn't divided is another number.
  const double first_gradients[][2] = {{0.5, -0.25}, {1.5, 0.75}};
  const double second_gradients[][1] = {{-3.0}, {1.0}};
  const double first_batch_first[] = {0.5, 0.125};
  const double first_batch_second[] = {-0.5};
  const double second_batch_first[] = {0.25, -0.125};
  const double second_batch_second[] = {-1.5};
  int failures = 0;
  for (int example = 0; example < 2; example++) {
    status = write_gradient(training, 0, first_gradients[example], 2);
    status += write_gradient(training, 1, second_gradients[example], 1);
    failures += unit_test_report("training_add_gradient()", status == 0, "it adds the example");
  }
  status = training_step(training, 4.0);
  failures += unit_test_report("training_step()", status == 0, "it steps the first batch");
  const double *first_step = training_last_step_gradient(training, 0);
  const double *second_step = training_last_step_gradient(training, 1);
  failures += unit_test_identical("training_last_step_gradient(): the first group", first_step, first_batch_first, 2);
  failures += unit_test_identical("training_last_step_gradient(): the second group", second_step, first_batch_second, 1);

  // A buffer that is asked for doesn't end it; a gradient that is added does, for its
  // own group only.
  double *buffer = training_begin_gradient(training, 0);
  first_step = training_last_step_gradient(training, 0);
  failures += unit_test_report("training_last_step_gradient()", (buffer != NULL) && (first_step != NULL), "it stays while the next example is written");
  status = write_gradient(training, 0, first_gradients[0], 2);
  first_step = training_last_step_gradient(training, 0);
  second_step = training_last_step_gradient(training, 1);
  failures += unit_test_report("training_last_step_gradient()", (status == 0) && (first_step == NULL), "it ends with the group's next gradient");
  failures += unit_test_identical("training_last_step_gradient(): the group without a new gradient", second_step, first_batch_second, 1);

  // The second batch has only one example, and nothing of the first batch.
  status = write_gradient(training, 1, second_gradients[0], 1);
  status += training_step(training, 2.0);
  status += training_add_epoch(training, 1.0);
  status += training_finish_with_best(training);
  failures += unit_test_report("training_step()", status == 0, "it steps the second batch, and the training ends");
  first_step = training_last_step_gradient(training, 0);
  second_step = training_last_step_gradient(training, 1);
  failures += unit_test_identical("training_last_step_gradient(): the first group's second batch", first_step, second_batch_first, 2);
  failures += unit_test_identical("training_last_step_gradient(): the second group's second batch", second_step, second_batch_second, 1);
  training_destroy(training);
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}

/**
 * One divisor that `training_step()` must refuse.
 */
struct refused_divisor_row {

  /**
   * What is wrong with the divisor, said in plain words.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The divisor of the call.
   *
   * @var double divisor.
   */
  double divisor;
};

/**
 * Checks the refusals of the divisor of `training_step()`.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_step_divisor(void) {
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return unit_test_report("training_create()", 0, "it accepts the settings");
  }
  double parameters[] = {1.0, -2.0};
  const double original[] = {1.0, -2.0};
  int status = training_add_group(training, parameters, 2, 1);
  status += training_start(training);
  if (status != 0) {
    training_destroy(training);
    return unit_test_report("training_start()", 0, "it accepts one group");
  }
  const double gradient[] = {0.5, -0.25};
  status = write_gradient(training, 0, gradient, 2);
  if (status != 0) {
    training_destroy(training);
    return unit_test_report("write_gradient()", 0, "it adds the gradient");
  }
  const struct refused_divisor_row rows[] = {
    {"a divisor of 0", 0.0},
    {"a negative divisor", -1.0},
    {"a divisor that is not a number", NAN},
    {"an infinite divisor", INFINITY},
    {"a divisor of minus infinity", -INFINITY},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    int training_step_result = training_step(training, rows[i].divisor);
    failures += unit_test_report("training_step() refuses", training_step_result == 1, rows[i].name);
    failures += unit_test_identical("training_step()", parameters, original, 2);
  }
  int null_result = training_step(NULL, 1.0);
  failures += unit_test_report("training_step()", null_result == 1, "it refuses no training");
  int training_step_result = training_step(training, 1.0);
  failures += unit_test_report("training_step()", training_step_result == 0, "it steps with a divisor of 1");
  training_destroy(training);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Adds one batch of the known-answer check to both the training and the reference.
 *
 * The training gets each example's gradient through its buffer, and the
 * reference sums the same gradients, so both see the same batch.
 *
 * @param struct training *training
 *   The training, started.
 * @param struct reference_group *groups
 *   The reference groups, in the same order as the training's groups.
 * @param const double *first_gradients
 *   The gradients of the batch for the first group, one row per example.
 * @param const double *second_gradients
 *   The gradients of the batch for the second group, one row per example.
 * @param int example_count
 *   How many examples the batch has.
 * @param int first_count
 *   How many values the first group holds.
 * @param int second_count
 *   How many values the second group holds.
 *
 * @return int
 *   0 when every add went through, 1 otherwise.
 */
static int add_known_answer_batch(struct training *training, struct reference_group *groups, const double *first_gradients, const double *second_gradients, int example_count, int first_count, int second_count) {
  for (int example = 0; example < example_count; example++) {
    double first_row[3];
    double second_row[3];
    for (int i = 0; i < first_count; i++) {
      first_row[i] = first_gradients[example * first_count + i];
    }
    for (int i = 0; i < second_count; i++) {
      second_row[i] = second_gradients[example * second_count + i];
    }
    int status = write_gradient(training, 0, first_row, first_count);
    status += write_gradient(training, 1, second_row, second_count);
    if (status != 0) {
      return 1;
    }
    for (int i = 0; i < first_count; i++) {
      groups[0].sum[i] = groups[0].sum[i] + first_row[i];
    }
    for (int i = 0; i < second_count; i++) {
      groups[1].sum[i] = groups[1].sum[i] + second_row[i];
    }
  }
  return 0;
}

/**
 * The state of the known-answer check: the training and its reference.
 */
struct known_answer_fixture {

  /**
   * The training under test.
   *
   * @var struct training *training.
   */
  struct training *training;

  /**
   * The first group's parameters of the training.
   *
   * @var double *first_parameters.
   */
  double *first_parameters;

  /**
   * The second group's parameters of the training.
   *
   * @var double *second_parameters.
   */
  double *second_parameters;

  /**
   * The reference groups, in the same order as the training's groups.
   *
   * @var struct reference_group *groups.
   */
  struct reference_group *groups;
};

/**
 * Create and start the known-answer fixture: sizes 2 with decay and 3 without.
 *
 * @param struct known_answer_fixture *fixture
 *   Receives the training and keeps the caller's arrays.
 * @param double *first_parameters
 *   The first group's parameters, already at their initial values.
 * @param double *second_parameters
 *   The second group's parameters, already at their initial values.
 * @param struct reference_group *groups
 *   The reference groups, already pointing at the expected arrays.
 *
 * @return int
 *   0 when the training is started, 1 otherwise.
 */
static int make_known_answer_fixture(struct known_answer_fixture *fixture, double *first_parameters, double *second_parameters, struct reference_group *groups) {
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return 1;
  }
  int status = training_add_group(training, first_parameters, 2, 1);
  status += training_add_group(training, second_parameters, 3, 0);
  status += training_start(training);
  if (status != 0) {
    training_destroy(training);
    return 1;
  }
  fixture->training = training;
  fixture->first_parameters = first_parameters;
  fixture->second_parameters = second_parameters;
  fixture->groups = groups;
  return 0;
}

/**
 * Add one known-answer batch, step both sides, and compare the parameters.
 *
 * @param struct known_answer_fixture *fixture
 *   The training and its reference.
 * @param const double *first_gradients
 *   The batch's gradients for the first group, one row per example.
 * @param const double *second_gradients
 *   The batch's gradients for the second group, one row per example.
 * @param int example_count
 *   How many examples the batch has.
 * @param double divisor
 *   What each sum is divided by.
 *
 * @return int
 *   The number of failed checks in this batch: 0 or 1.
 */
static int run_known_answer_batch(struct known_answer_fixture *fixture, const double *first_gradients, const double *second_gradients, int example_count, double divisor) {
  int status = add_known_answer_batch(fixture->training, fixture->groups, first_gradients, second_gradients, example_count, 2, 3);
  int failures = unit_test_report("add_known_answer_batch()", status == 0, "it adds the batch");
  if (failures != 0) {
    return failures;
  }
  status = training_step(fixture->training, divisor);
  failures += unit_test_report("training_step()", status == 0, "it steps the batch");
  reference_step_group(&fixture->groups[0], TRAINING_TEST_LEARNING_RATE, divisor);
  reference_step_group(&fixture->groups[1], TRAINING_TEST_LEARNING_RATE, divisor);
  failures += unit_test_array("training: the batch's first group matches the reference", fixture->first_parameters, fixture->groups[0].parameters, 2, TRAINING_TEST_TOLERANCE);
  failures += unit_test_array("training: the batch's second group matches the reference", fixture->second_parameters, fixture->groups[1].parameters, 3, TRAINING_TEST_TOLERANCE);
  return failures;
}

/**
 * Checks two batches against the reference: sizes 2 with decay and 3 without.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_known_answer(void) {
  double first_parameters[] = {1.0, -2.0};
  double second_parameters[] = {3.0, -1.0, 0.5};
  double first_expected[] = {1.0, -2.0};
  double second_expected[] = {3.0, -1.0, 0.5};
  double first_first_moment[] = {0.0, 0.0};
  double first_second_moment[] = {0.0, 0.0};
  double first_sum[] = {0.0, 0.0};
  double second_first_moment[] = {0.0, 0.0, 0.0};
  double second_second_moment[] = {0.0, 0.0, 0.0};
  double second_sum[] = {0.0, 0.0, 0.0};
  struct reference_group groups[] = {
    {.parameters = first_expected, .first_moment = first_first_moment, .second_moment = first_second_moment, .sum = first_sum, .parameter_count = 2, .weight_decay = TRAINING_TEST_WEIGHT_DECAY, .step_count = 0},
    {.parameters = second_expected, .first_moment = second_first_moment, .second_moment = second_second_moment, .sum = second_sum, .parameter_count = 3, .weight_decay = 0.0, .step_count = 0},
  };
  struct known_answer_fixture fixture;
  int status = make_known_answer_fixture(&fixture, first_parameters, second_parameters, groups);
  if (status != 0) {
    return unit_test_report("make_known_answer_fixture()", 0, "it starts the fixture");
  }
  const double first_batch_first[] = {0.5, -0.25, -1.0, 0.75};
  const double first_batch_second[] = {0.25, -1.0, 0.75, 1.0, 0.5, -0.5};
  int failures = run_known_answer_batch(&fixture, first_batch_first, first_batch_second, 2, 2.0);
  const double second_batch_first[] = {-0.5, 0.25};
  const double second_batch_second[] = {-0.75, 0.5, 1.0};
  failures += run_known_answer_batch(&fixture, second_batch_first, second_batch_second, 1, 1.0);
  training_destroy(fixture.training);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Adds one batch drawn from the generator to both the training and the reference.
 *
 * Each example draws one gradient per group, scaled into [-2, 2). The
 * training gets it through its buffer, and the reference sums the same
 * values, so both see the same batch in the same order.
 *
 * @param struct training *training
 *   The training, started.
 * @param struct prng *generator
 *   The generator, seeded once by the caller.
 * @param int example_count
 *   How many examples the batch has.
 * @param struct reference_group *groups
 *   The reference groups, in the same order as the training's groups.
 * @param int group_count
 *   How many groups there are.
 *
 * @return int
 *   0 when every add went through, 1 otherwise.
 */
static int add_prng_batch(struct training *training, struct prng *generator, int example_count, struct reference_group *groups, int group_count) {
  for (int example = 0; example < example_count; example++) {
    for (int group_index = 0; group_index < group_count; group_index++) {
      double gradient[3];
      for (int i = 0; i < groups[group_index].parameter_count; i++) {
        gradient[i] = prng_next_double(generator) * 4.0 - 2.0;
      }
      int status = write_gradient(training, group_index, gradient, groups[group_index].parameter_count);
      if (status != 0) {
        return 1;
      }
      for (int i = 0; i < groups[group_index].parameter_count; i++) {
        groups[group_index].sum[i] = groups[group_index].sum[i] + gradient[i];
      }
    }
  }
  return 0;
}

/**
 * The state of the random check: the training, its generator and reference.
 */
struct prng_fixture {

  /**
   * The training under test.
   *
   * @var struct training *training.
   */
  struct training *training;

  /**
   * The generator, seeded once with TRAINING_TEST_SEED.
   *
   * @var struct prng *generator.
   */
  struct prng *generator;

  /**
   * The first group's parameters of the training.
   *
   * @var double *first_parameters.
   */
  double *first_parameters;

  /**
   * The second group's parameters of the training.
   *
   * @var double *second_parameters.
   */
  double *second_parameters;

  /**
   * The third group's parameters of the training.
   *
   * @var double *third_parameters.
   */
  double *third_parameters;

  /**
   * The reference groups, in the same order as the training's groups.
   *
   * @var struct reference_group *groups.
   */
  struct reference_group *groups;
};

/**
 * Draw the initial parameters of one set of arrays from the seed.
 *
 * The arrays are filled with the sentinel first, so a draw that misses a
 * value leaves the sentinel behind instead of passing by luck.
 *
 * @param double *first_parameters
 *   The first group's parameters.
 * @param double *second_parameters
 *   The second group's parameters.
 * @param double *third_parameters
 *   The third group's parameters.
 *
 * @return int
 *   0 when the generator was made, 1 otherwise.
 */
static int draw_initial_parameters(double *first_parameters, double *second_parameters, double *third_parameters) {
  fill_with_sentinel(first_parameters, 3);
  fill_with_sentinel(second_parameters, 2);
  fill_with_sentinel(third_parameters, 3);
  struct prng *generator = prng_create(TRAINING_TEST_SEED);
  if (generator == NULL) {
    return 1;
  }
  for (int i = 0; i < 3; i++) {
    first_parameters[i] = prng_next_double(generator) * 4.0 - 2.0;
    third_parameters[i] = prng_next_double(generator) * 4.0 - 2.0;
  }
  for (int i = 0; i < 2; i++) {
    second_parameters[i] = prng_next_double(generator) * 4.0 - 2.0;
  }
  prng_destroy(generator);
  return 0;
}

/**
 * Create and start the random fixture: sizes 3, 2 and 3, drawn from the seed.
 *
 * The training's parameters and the reference's expected parameters are
 * drawn twice from the same seed, so both start from the same values.
 *
 * @param struct prng_fixture *fixture
 *   Receives the training and the generator, and keeps the caller's arrays.
 * @param double *first_parameters
 *   The first group's parameters of the training.
 * @param double *second_parameters
 *   The second group's parameters of the training.
 * @param double *third_parameters
 *   The third group's parameters of the training.
 * @param struct reference_group *groups
 *   The reference groups, already pointing at the expected arrays.
 *
 * @return int
 *   0 when the training is started, 1 otherwise.
 */
static int make_prng_fixture(struct prng_fixture *fixture, double *first_parameters, double *second_parameters, double *third_parameters, struct reference_group *groups) {
  int status = draw_initial_parameters(first_parameters, second_parameters, third_parameters);
  status += draw_initial_parameters(groups[0].parameters, groups[1].parameters, groups[2].parameters);
  if (status != 0) {
    return 1;
  }
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return 1;
  }
  status = training_add_group(training, first_parameters, 3, 1);
  status += training_add_group(training, second_parameters, 2, 0);
  status += training_add_group(training, third_parameters, 3, 1);
  status += training_start(training);
  if (status != 0) {
    training_destroy(training);
    return 1;
  }
  struct prng *generator = prng_create(TRAINING_TEST_SEED);
  if (generator == NULL) {
    training_destroy(training);
    return 1;
  }
  fixture->training = training;
  fixture->generator = generator;
  fixture->first_parameters = first_parameters;
  fixture->second_parameters = second_parameters;
  fixture->third_parameters = third_parameters;
  fixture->groups = groups;
  return 0;
}

/**
 * Run three batches of 2, 1 and 3 examples on both sides and compare.
 *
 * @param struct prng_fixture *fixture
 *   The training, its generator and its reference.
 *
 * @return int
 *   The number of failed checks: 0 when every batch and comparison passed.
 */
static int run_prng_batches(struct prng_fixture *fixture) {
  const int example_counts[] = {2, 1, 3};
  int failures = 0;
  for (int batch = 0; batch < 3; batch++) {
    for (int group_index = 0; group_index < 3; group_index++) {
      zero_array(fixture->groups[group_index].sum, fixture->groups[group_index].parameter_count);
    }
    int status = add_prng_batch(fixture->training, fixture->generator, example_counts[batch], fixture->groups, 3);
    failures += unit_test_report("add_prng_batch()", status == 0, "it adds the batch");
    if (failures != 0) {
      break;
    }
    status = training_step(fixture->training, (double)example_counts[batch]);
    failures += unit_test_report("training_step()", status == 0, "it steps the batch");
    reference_step_group(&fixture->groups[0], TRAINING_TEST_LEARNING_RATE, (double)example_counts[batch]);
    reference_step_group(&fixture->groups[1], TRAINING_TEST_LEARNING_RATE, (double)example_counts[batch]);
    reference_step_group(&fixture->groups[2], TRAINING_TEST_LEARNING_RATE, (double)example_counts[batch]);
  }
  if (failures == 0) {
    failures += unit_test_array("training: three steps match the reference, first group", fixture->first_parameters, fixture->groups[0].parameters, 3, TRAINING_TEST_TOLERANCE);
    failures += unit_test_array("training: three steps match the reference, second group", fixture->second_parameters, fixture->groups[1].parameters, 2, TRAINING_TEST_TOLERANCE);
    failures += unit_test_array("training: three steps match the reference, third group", fixture->third_parameters, fixture->groups[2].parameters, 3, TRAINING_TEST_TOLERANCE);
  }
  return failures;
}

/**
 * Checks three batches over groups of sizes 3, 2 and 3 against the reference.
 *
 * Two groups share the size 3, so a group stepped with another group's size
 * or buffer shows in the comparison. The batches have 2, 1 and 3 examples.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_prng_three_steps(void) {
  double first_parameters[] = {0.0, 0.0, 0.0};
  double second_parameters[] = {0.0, 0.0};
  double third_parameters[] = {0.0, 0.0, 0.0};
  double first_expected[] = {0.0, 0.0, 0.0};
  double second_expected[] = {0.0, 0.0};
  double third_expected[] = {0.0, 0.0, 0.0};
  double first_first_moment[] = {0.0, 0.0, 0.0};
  double first_second_moment[] = {0.0, 0.0, 0.0};
  double first_sum[] = {0.0, 0.0, 0.0};
  double second_first_moment[] = {0.0, 0.0};
  double second_second_moment[] = {0.0, 0.0};
  double second_sum[] = {0.0, 0.0};
  double third_first_moment[] = {0.0, 0.0, 0.0};
  double third_second_moment[] = {0.0, 0.0, 0.0};
  double third_sum[] = {0.0, 0.0, 0.0};
  struct reference_group groups[] = {
    {.parameters = first_expected, .first_moment = first_first_moment, .second_moment = first_second_moment, .sum = first_sum, .parameter_count = 3, .weight_decay = TRAINING_TEST_WEIGHT_DECAY, .step_count = 0},
    {.parameters = second_expected, .first_moment = second_first_moment, .second_moment = second_second_moment, .sum = second_sum, .parameter_count = 2, .weight_decay = 0.0, .step_count = 0},
    {.parameters = third_expected, .first_moment = third_first_moment, .second_moment = third_second_moment, .sum = third_sum, .parameter_count = 3, .weight_decay = TRAINING_TEST_WEIGHT_DECAY, .step_count = 0},
  };
  struct prng_fixture fixture;
  int status = make_prng_fixture(&fixture, first_parameters, second_parameters, third_parameters, groups);
  if (status != 0) {
    return unit_test_report("make_prng_fixture()", 0, "it starts the fixture");
  }
  int failures = run_prng_batches(&fixture);
  prng_destroy(fixture.generator);
  training_destroy(fixture.training);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Takes one scripted step of one example over two groups.
 *
 * @param struct training *training
 *   The training, started.
 * @param const double *first_gradient
 *   The gradient of the first group.
 * @param const double *second_gradient
 *   The gradient of the second group.
 *
 * @return int
 *   0 on success, 1 otherwise.
 */
static int take_scripted_step(struct training *training, const double *first_gradient, const double *second_gradient) {
  int status = write_gradient(training, 0, first_gradient, 2);
  status += write_gradient(training, 1, second_gradient, 3);
  status += training_step(training, 1.0);
  return status;
}

/**
 * Checks that two runs over the same input give bit-identical parameters.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_determinism(void) {
  double first_parameters[] = {1.0, -2.0};
  double second_parameters[] = {3.0, -1.0, 0.5};
  double first_parameters_again[] = {1.0, -2.0};
  double second_parameters_again[] = {3.0, -1.0, 0.5};
  struct training *first_training = training_create(&training_test_settings);
  struct training *second_training = training_create(&training_test_settings);
  if (first_training == NULL || second_training == NULL) {
    training_destroy(first_training);
    training_destroy(second_training);
    return unit_test_report("training_create()", 0, "it accepts the settings");
  }
  int status = training_add_group(first_training, first_parameters, 2, 1);
  status += training_add_group(first_training, second_parameters, 3, 0);
  status += training_add_group(second_training, first_parameters_again, 2, 1);
  status += training_add_group(second_training, second_parameters_again, 3, 0);
  status += training_start(first_training);
  status += training_start(second_training);
  if (status != 0) {
    training_destroy(first_training);
    training_destroy(second_training);
    return unit_test_report("training_start()", 0, "it accepts two groups");
  }
  const double first_gradients[][3] = {{0.5, -0.25, 0.0}, {-1.0, 0.75, 0.0}, {0.125, 2.0, 0.0}};
  const double second_gradients[][3] = {{0.25, -1.0, 0.75}, {-0.5, 1.5, -0.25}, {1.0, -0.5, 0.125}};
  int failures = 0;
  for (int step = 0; step < 3; step++) {
    status = take_scripted_step(first_training, first_gradients[step], second_gradients[step]);
    status += take_scripted_step(second_training, first_gradients[step], second_gradients[step]);
    if (status != 0) {
      failures = failures + 1;
      break;
    }
  }
  failures += unit_test_identical("training: the same input gives the same first group", first_parameters, first_parameters_again, 2);
  failures += unit_test_identical("training: the same input gives the same second group", second_parameters, second_parameters_again, 3);
  training_destroy(first_training);
  training_destroy(second_training);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}


/**
 * Checks the logged reasons of `training_create()`.
 *
 * @param struct log_recorder *recorder
 *   The recorder, started.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_create_refusal_reasons(struct log_recorder *recorder) {
  int failures = 0;
  log_recorder_clear(recorder);
  struct training *refused = training_create(NULL);
  failures += unit_test_report("training_create()", refused == NULL, "it refuses no settings");
  failures += check_logged_refusal(recorder, "no settings");
  training_destroy(refused);

  const struct training_settings bad_rate = {.learning_rate = 0.0, .weight_decay = TRAINING_TEST_WEIGHT_DECAY, .patience = TRAINING_TEST_PATIENCE, .max_epochs = TRAINING_TEST_MAX_EPOCHS};
  log_recorder_clear(recorder);
  refused = training_create(&bad_rate);
  failures += unit_test_report("training_create()", refused == NULL, "it refuses a learning rate of 0");
  failures += check_logged_refusal(recorder, "learning rate is not finite or not positive");
  training_destroy(refused);

  const struct training_settings bad_decay = {.learning_rate = TRAINING_TEST_LEARNING_RATE, .weight_decay = -0.01, .patience = TRAINING_TEST_PATIENCE, .max_epochs = TRAINING_TEST_MAX_EPOCHS};
  log_recorder_clear(recorder);
  refused = training_create(&bad_decay);
  failures += unit_test_report("training_create()", refused == NULL, "it refuses a negative weight decay");
  failures += check_logged_refusal(recorder, "weight decay is not finite or negative");
  training_destroy(refused);
  return failures;
}

/**
 * Checks the logged reasons of `training_add_group()`.
 *
 * @param struct log_recorder *recorder
 *   The recorder, started.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_add_refusal_reasons(struct log_recorder *recorder) {
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return unit_test_report("training_create()", 0, "it accepts the settings");
  }
  double parameters[] = {1.0, -2.0};
  int failures = 0;
  int status = 0;
  log_recorder_clear(recorder);
  status = training_add_group(NULL, parameters, 2, 1);
  failures += unit_test_report("training_add_group()", status == 1, "it refuses no training");
  failures += check_logged_refusal(recorder, "no training");

  log_recorder_clear(recorder);
  status = training_add_group(training, NULL, 2, 1);
  failures += unit_test_report("training_add_group()", status == 1, "it refuses no parameters");
  failures += check_logged_refusal(recorder, "no parameters");

  log_recorder_clear(recorder);
  status = training_add_group(training, parameters, 0, 1);
  failures += unit_test_report("training_add_group()", status == 1, "it refuses a count of 0");
  failures += check_logged_refusal(recorder, "parameter count below 1");

  log_recorder_clear(recorder);
  status = training_add_group(training, parameters, 2, 2);
  failures += unit_test_report("training_add_group()", status == 1, "it refuses a decay flag of 2");
  failures += check_logged_refusal(recorder, "use_weight_decay is neither 0 nor 1");

  status = training_add_group(training, parameters, 2, 1);
  failures += unit_test_report("training_add_group()", status == 0, "it accepts a first group");

  log_recorder_clear(recorder);
  status = training_add_group(training, parameters, 2, 1);
  failures += unit_test_report("training_add_group()", status == 1, "it refuses the same parameters twice");
  failures += check_logged_refusal(recorder, "parameters overlap a group");
  training_destroy(training);

  struct training *huge = training_create(&training_test_settings);
  if (huge == NULL) {
    return failures + unit_test_report("training_create()", 0, "it accepts the settings for the total check");
  }
  double huge_parameters[] = {1.0};
  double extra_parameters[] = {2.0};
  status = training_add_group(huge, huge_parameters, INT_MAX, 1);
  failures += unit_test_report("training_add_group()", status == 0, "it accepts a group of INT_MAX values");
  log_recorder_clear(recorder);
  status = training_add_group(huge, extra_parameters, 1, 1);
  failures += unit_test_report("training_add_group()", status == 1, "it refuses a total past INT_MAX");
  failures += check_logged_refusal(recorder, "total would pass INT_MAX");
  training_destroy(huge);
  return failures;
}

/**
 * Checks the logged reasons of `training_start()`, and of adding after it.
 *
 * @param struct log_recorder *recorder
 *   The recorder, started.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_start_refusal_reasons(struct log_recorder *recorder) {
  int failures = 0;
  log_recorder_clear(recorder);
  int status = training_start(NULL);
  failures += unit_test_report("training_start()", status == 1, "it refuses no training");
  failures += check_logged_refusal(recorder, "no training");

  struct training *empty = training_create(&training_test_settings);
  if (empty == NULL) {
    return failures + unit_test_report("training_create()", 0, "it accepts the settings for the empty start");
  }
  log_recorder_clear(recorder);
  status = training_start(empty);
  failures += unit_test_report("training_start()", status == 1, "it refuses a training with no groups");
  failures += check_logged_refusal(recorder, "no groups");
  training_destroy(empty);

  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return failures + unit_test_report("training_create()", 0, "it accepts the settings");
  }
  double parameters[] = {1.0, -2.0};
  double late_parameters[] = {3.0};
  status = training_add_group(training, parameters, 2, 1);
  failures += unit_test_report("training_add_group()", status == 0, "it accepts one group");
  status = training_start(training);
  failures += unit_test_report("training_start()", status == 0, "it starts with one group");

  log_recorder_clear(recorder);
  status = training_start(training);
  failures += unit_test_report("training_start()", status == 1, "it refuses a second start");
  failures += check_logged_refusal(recorder, "training already started");

  log_recorder_clear(recorder);
  status = training_add_group(training, late_parameters, 1, 1);
  failures += unit_test_report("training_add_group()", status == 1, "it refuses a group after the start");
  failures += check_logged_refusal(recorder, "training already started");
  training_destroy(training);
  return failures;
}

/**
 * Checks the logged reasons of the batch calls before the start.
 *
 * @param struct log_recorder *recorder
 *   The recorder, started.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_unstarted_refusal_reasons(struct log_recorder *recorder) {
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return unit_test_report("training_create()", 0, "it accepts the settings for the unstarted checks");
  }
  double parameters[] = {1.0, -2.0};
  int failures = 0;
  int status = training_add_group(training, parameters, 2, 1);
  failures += unit_test_report("training_add_group()", status == 0, "it accepts one group before the start");

  log_recorder_clear(recorder);
  double *buffer = training_begin_gradient(training, 0);
  failures += unit_test_report("training_begin_gradient()", buffer == NULL, "it gives no buffer before the start");
  failures += check_logged_refusal(recorder, "training not started");

  log_recorder_clear(recorder);
  buffer = training_begin_gradient(NULL, 0);
  failures += unit_test_report("training_begin_gradient()", buffer == NULL, "it gives no buffer for no training");
  failures += check_logged_refusal(recorder, "no training");

  log_recorder_clear(recorder);
  status = training_add_gradient(training, 0);
  failures += unit_test_report("training_add_gradient()", status == 1, "it refuses a gradient before the start");
  failures += check_logged_refusal(recorder, "training not started");

  log_recorder_clear(recorder);
  status = training_add_gradient(NULL, 0);
  failures += unit_test_report("training_add_gradient()", status == 1, "it refuses a gradient for no training");
  failures += check_logged_refusal(recorder, "no training");

  log_recorder_clear(recorder);
  status = training_step(training, 1.0);
  failures += unit_test_report("training_step()", status == 1, "it refuses a step before the start");
  failures += check_logged_refusal(recorder, "training not started");

  log_recorder_clear(recorder);
  status = training_step(NULL, 1.0);
  failures += unit_test_report("training_step()", status == 1, "it refuses a step for no training");
  failures += check_logged_refusal(recorder, "no training");

  log_recorder_clear(recorder);
  const double *step_gradient = training_last_step_gradient(training, 0);
  failures += unit_test_report("training_last_step_gradient()", step_gradient == NULL, "it gives none before the start");
  failures += check_logged_refusal(recorder, "training not started");

  log_recorder_clear(recorder);
  step_gradient = training_last_step_gradient(NULL, 0);
  failures += unit_test_report("training_last_step_gradient()", step_gradient == NULL, "it gives none for no training");
  failures += check_logged_refusal(recorder, "no training");
  training_destroy(training);
  return failures;
}

/**
 * Checks the logged reasons of `training_step()` after the start.
 *
 * @param struct log_recorder *recorder
 *   The recorder, started.
 * @param struct training *training
 *   The training, started, with one group of two parameters.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_step_refusal_reasons(struct log_recorder *recorder, struct training *training) {
  int failures = 0;
  int status = 0;
  log_recorder_clear(recorder);
  status = training_step(training, 0.0);
  failures += unit_test_report("training_step()", status == 1, "it refuses a divisor of 0");
  failures += check_logged_refusal(recorder, "divisor is not finite or not positive");

  log_recorder_clear(recorder);
  status = training_step(training, 1.0);
  failures += unit_test_report("training_step()", status == 1, "it refuses a step with no gradient");
  failures += check_logged_refusal(recorder, "a group has no gradient");

  const double gradient[] = {0.5, -0.25};
  status = write_gradient(training, 0, gradient, 2);
  failures += unit_test_report("training_add_gradient()", status == 0, "it adds the first example");
  double *buffer = training_begin_gradient(training, 0);
  failures += unit_test_report("training_begin_gradient()", buffer != NULL, "it gives the buffer for the second example");
  if (buffer != NULL) {
    buffer[0] = gradient[0];
    buffer[1] = gradient[1];
  }
  log_recorder_clear(recorder);
  status = training_step(training, 1.0);
  failures += unit_test_report("training_step()", status == 1, "it refuses a step with a gradient asked for but not added");
  failures += check_logged_refusal(recorder, "a gradient was begun and not added");

  status = training_add_gradient(training, 0);
  failures += unit_test_report("training_add_gradient()", status == 0, "it adds the waiting gradient");
  status = training_step(training, 1.0);
  failures += unit_test_report("training_step()", status == 0, "it steps once the gradient is added");
  return failures;
}

/**
 * Checks that a gradient begun for the last of three groups, after
 * its own gradient was already added, stops the step.
 *
 * @param struct log_recorder *recorder
 *   The recorder, started.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_last_group_waiting(struct log_recorder *recorder) {
  double first_parameters[] = {1.0, -2.0};
  double second_parameters[] = {3.0, -1.0, 0.5};
  double third_parameters[] = {4.0, -3.0};
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return unit_test_report("training_create()", 0, "it accepts the settings for the last-group checks");
  }
  int failures = 0;
  int status = training_add_group(training, first_parameters, 2, 1);
  status += training_add_group(training, second_parameters, 3, 0);
  status += training_add_group(training, third_parameters, 2, 1);
  status += training_start(training);
  if (status != 0) {
    training_destroy(training);
    return unit_test_report("training_start()", 0, "it accepts three groups");
  }
  const double first_gradient[] = {0.5, -0.25};
  const double second_gradient[] = {0.25, -1.0, 0.75};
  const double third_gradient[] = {-0.5, 1.0};
  status = write_gradient(training, 0, first_gradient, 2);
  status += write_gradient(training, 1, second_gradient, 3);
  status += write_gradient(training, 2, third_gradient, 2);
  failures += unit_test_report("write_gradient()", status == 0, "it adds every group's gradient");
  double *buffer = training_begin_gradient(training, 2);
  failures += unit_test_report("training_begin_gradient()", buffer != NULL, "it begins the last group's gradient again");
  log_recorder_clear(recorder);
  status = training_step(training, 1.0);
  failures += unit_test_report("training_step()", status == 1, "it refuses a step with the last group's gradient waiting");
  failures += check_logged_refusal(recorder, "a gradient was begun and not added");
  status = training_add_gradient(training, 2);
  failures += unit_test_report("training_add_gradient()", status == 0, "it adds the last group's waiting gradient");
  status = training_step(training, 1.0);
  failures += unit_test_report("training_step()", status == 0, "it steps once the last group's gradient is added");
  training_destroy(training);
  return failures;
}

/**
 * Checks the logged reasons of the batch calls after the start.
 *
 * @param struct log_recorder *recorder
 *   The recorder, started.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_started_refusal_reasons(struct log_recorder *recorder) {
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return unit_test_report("training_create()", 0, "it accepts the settings for the started checks");
  }
  double parameters[] = {1.0, -2.0};
  int failures = 0;
  int status = training_add_group(training, parameters, 2, 1);
  status += training_start(training);
  if (status != 0) {
    training_destroy(training);
    return unit_test_report("training_start()", 0, "it accepts one group");
  }

  log_recorder_clear(recorder);
  double *buffer = training_begin_gradient(training, -1);
  failures += unit_test_report("training_begin_gradient()", buffer == NULL, "it refuses a negative index");
  failures += check_logged_refusal(recorder, "group index out of range");

  log_recorder_clear(recorder);
  buffer = training_begin_gradient(training, 1);
  failures += unit_test_report("training_begin_gradient()", buffer == NULL, "it refuses an index past the list");
  failures += check_logged_refusal(recorder, "group index out of range");

  log_recorder_clear(recorder);
  status = training_add_gradient(training, 0);
  failures += unit_test_report("training_add_gradient()", status == 1, "it refuses a gradient that was not begun");
  failures += check_logged_refusal(recorder, "no gradient was begun");

  log_recorder_clear(recorder);
  status = training_add_gradient(training, -1);
  failures += unit_test_report("training_add_gradient()", status == 1, "it refuses a negative index");
  failures += check_logged_refusal(recorder, "group index out of range");

  log_recorder_clear(recorder);
  const double *step_gradient = training_last_step_gradient(training, -1);
  failures += unit_test_report("training_last_step_gradient()", step_gradient == NULL, "it refuses a negative index");
  failures += check_logged_refusal(recorder, "group index out of range");

  log_recorder_clear(recorder);
  step_gradient = training_last_step_gradient(training, 1);
  failures += unit_test_report("training_last_step_gradient()", step_gradient == NULL, "it refuses an index past the list");
  failures += check_logged_refusal(recorder, "group index out of range");

  log_recorder_clear(recorder);
  step_gradient = training_last_step_gradient(training, 0);
  failures += unit_test_report("training_last_step_gradient()", step_gradient == NULL, "it gives none before the first step");
  failures += check_logged_refusal(recorder, "no step since the last gradient");

  failures += check_step_refusal_reasons(recorder, training);
  training_destroy(training);
  return failures;
}

/**
 * Create and start a training for the epoch checks: sizes 2 and 3.
 *
 * The caller keeps the parameter arrays and destroys the training.
 *
 * @param double *first_parameters
 *   The first group's parameters, already at their initial values.
 * @param double *second_parameters
 *   The second group's parameters, already at their initial values.
 * @param int patience
 *   The patience of the settings.
 * @param int max_epochs
 *   The maximum number of epochs of the settings.
 *
 * @return struct training*
 *   The started training, or NULL when a call was refused.
 */
static struct training *make_epoch_training(double *first_parameters, double *second_parameters, int patience, int max_epochs) {
  const struct training_settings settings = {.learning_rate = TRAINING_TEST_LEARNING_RATE, .weight_decay = TRAINING_TEST_WEIGHT_DECAY, .patience = patience, .max_epochs = max_epochs};
  struct training *training = training_create(&settings);
  if (training == NULL) {
    return NULL;
  }
  int status = training_add_group(training, first_parameters, 2, 1);
  status += training_add_group(training, second_parameters, 3, 0);
  status += training_start(training);
  if (status != 0) {
    training_destroy(training);
    return NULL;
  }
  return training;
}

/**
 * One group that may share values with another, which has the values 2 to 5 of an
 * array of 8.
 */
struct overlap_row {

  /**
   * What the call has to do, said in plain words.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The first value of the new group, counted from 0.
   *
   * @var int start.
   */
  int start;

  /**
   * How many values the new group has.
   *
   * @var int count.
   */
  int count;

  /**
   * What `training_add_group()` has to return.
   *
   * @var int expected_status.
   */
  int expected_status;
};

/**
 * One gradient value and divisor whose mean is not finite.
 */
struct bad_mean_row {

  /**
   * What is wrong with the mean, said in plain words.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The value of the gradient.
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
 * One table of losses and the epochs it has to run.
 */
struct epoch_limit_row {

  /**
   * What the row checks, said in plain words.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The patience of the row's training.
   *
   * @var int patience.
   */
  int patience;

  /**
   * The maximum number of epochs of the row's training.
   *
   * @var int max_epochs.
   */
  int max_epochs;

  /**
   * How many losses the row holds.
   *
   * @var int loss_count.
   */
  int loss_count;

  /**
   * The losses of the row, one per epoch, up to eight.
   *
   * @var double losses[8].
   */
  double losses[8];

  /**
   * How many epochs the loop has to count before it stops.
   *
   * @var int expected_run.
   */
  int expected_run;

  /**
   * Whether `training_goes_on()` still says yes after the loop.
   *
   * @var int expected_goes_on.
   */
  int expected_goes_on;
};

/**
 * Run one row of losses through `training_goes_on()` and `training_add_epoch()`.
 *
 * @param const struct epoch_limit_row *row
 *   The row to run.
 *
 * @return int
 *   The number of failed checks: 0, 1 or 2.
 */
static int run_epoch_limit_row(const struct epoch_limit_row *row) {
  double first_parameters[] = {1.0, -2.0};
  double second_parameters[] = {3.0, -1.0, 0.5};
  struct training *training = make_epoch_training(first_parameters, second_parameters, row->patience, row->max_epochs);
  if (training == NULL) {
    return unit_test_report("make_epoch_training()", 0, row->name);
  }
  int failures = 0;
  int epoch = 0;
  int goes_on = training_goes_on(training);
  while (goes_on != 0 && epoch < row->loss_count) {
    int status = training_add_epoch(training, row->losses[epoch]);
    if (status != 0) {
      failures += unit_test_report("training_add_epoch()", 0, row->name);
      break;
    }
    epoch = epoch + 1;
    goes_on = training_goes_on(training);
  }
  int final_goes_on = training_goes_on(training);
  failures += unit_test_report("training: the epoch count", epoch == row->expected_run, row->name);
  failures += unit_test_report("training: the training goes on", final_goes_on == row->expected_goes_on, row->name);
  training_destroy(training);
  return failures;
}

/**
 * Checks tables of losses: falling, rising, equal, not a number, and the
 * maximum number of epochs, against the epoch after which the loop ends.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_epoch_limits(void) {
  const struct epoch_limit_row rows[] = {
    {"a falling loss runs every epoch", 2, 10, 5, {4.0, 3.0, 2.0, 1.0, 0.5}, 5, 1},
    {"a rising loss stops after patience epochs", 2, 10, 4, {1.0, 2.0, 3.0, 4.0}, 3, 0},
    {"an equal loss is not better", 2, 10, 4, {2.0, 2.0, 2.0, 2.0}, 3, 0},
    {"a loss that is not a number counts against patience", 2, 10, 4, {NAN, 3.0, 4.0, 5.0}, 4, 0},
    {"a loss that is not a number in the middle counts against patience", 2, 10, 5, {3.0, NAN, 2.0, 3.0, 4.0}, 5, 0},
    {"an infinite loss is never the best", 1, 10, 3, {INFINITY, 2.0, 3.0}, 1, 0},
    {"a loss of minus infinity is never the best", 1, 10, 3, {-INFINITY, -5.0, -4.0}, 1, 0},
    {"the maximum number of epochs ends the training", 10, 3, 3, {3.0, 2.0, 1.0}, 3, 0},
    {"patience past the maximum ends at the maximum", 10, 2, 3, {2.0, 1.0, 0.0}, 2, 0},
    {"patience of 1 stops at the first worse loss", 1, 10, 4, {3.0, 2.0, 1.0, 2.0}, 4, 0},
    {"a loss that is not a number at the end counts against patience", 2, 10, 4, {2.0, NAN, NAN, 1.0}, 3, 0},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    failures += run_epoch_limit_row(&rows[i]);
  }
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}

/**
 * Checks the refusals of `training_add_epoch()` past the patience and past
 * the maximum number of epochs.
 *
 * @param struct log_recorder *recorder
 *   The recorder, started.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_epoch_limit_refusal_reasons(struct log_recorder *recorder) {
  int failures = 0;
  double patience_parameters[] = {1.0, -2.0};
  double patience_second[] = {3.0, -1.0, 0.5};
  struct training *patient = make_epoch_training(patience_parameters, patience_second, 1, 10);
  if (patient == NULL) {
    return unit_test_report("make_epoch_training()", 0, "it starts the patience training");
  }
  int status = training_add_epoch(patient, 2.0);
  failures += unit_test_report("training_add_epoch()", status == 0, "it counts the first epoch");
  status = training_add_epoch(patient, 3.0);
  failures += unit_test_report("training_add_epoch()", status == 0, "it counts the worse epoch");
  int goes_on = training_goes_on(patient);
  failures += unit_test_report("training_goes_on()", goes_on == 0, "it stops after patience epochs");
  log_recorder_clear(recorder);
  status = training_add_epoch(patient, 1.0);
  failures += unit_test_report("training_add_epoch()", status == 1, "it refuses an epoch past the patience");
  failures += check_logged_refusal(recorder, "no epochs left");
  training_destroy(patient);
  double max_parameters[] = {1.0, -2.0};
  double max_second[] = {3.0, -1.0, 0.5};
  struct training *limited = make_epoch_training(max_parameters, max_second, 10, 2);
  if (limited == NULL) {
    return failures + unit_test_report("make_epoch_training()", 0, "it starts the limited training");
  }
  status = training_add_epoch(limited, 2.0);
  status += training_add_epoch(limited, 1.0);
  failures += unit_test_report("training_add_epoch()", status == 0, "it counts two epochs");
  goes_on = training_goes_on(limited);
  failures += unit_test_report("training_goes_on()", goes_on == 0, "it stops at the maximum number of epochs");
  log_recorder_clear(recorder);
  status = training_add_epoch(limited, 0.5);
  failures += unit_test_report("training_add_epoch()", status == 1, "it refuses an epoch past the maximum");
  failures += check_logged_refusal(recorder, "no epochs left");
  training_destroy(limited);
  return failures;
}

/**
 * Checks a finish with no best epoch, and the calls after a finish.
 *
 * @param struct log_recorder *recorder
 *   The recorder, started.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_epoch_no_best_refusal_reasons(struct log_recorder *recorder) {
  int failures = 0;
  double no_best_parameters[] = {1.0, -2.0};
  double no_best_second[] = {3.0, -1.0, 0.5};
  const double no_best_first_original[] = {1.0, -2.0};
  const double no_best_second_original[] = {3.0, -1.0, 0.5};
  struct training *no_best = make_epoch_training(no_best_parameters, no_best_second, 3, 10);
  if (no_best == NULL) {
    return unit_test_report("make_epoch_training()", 0, "it starts the no-best training");
  }
  int status = training_add_epoch(no_best, NAN);
  status += training_add_epoch(no_best, INFINITY);
  failures += unit_test_report("training_add_epoch()", status == 0, "it counts a loss that is not a number and an infinite one");
  log_recorder_clear(recorder);
  status = training_finish_with_best(no_best);
  failures += unit_test_report("training_finish_with_best()", status == 1, "it refuses a finish with no best epoch");
  failures += check_logged_refusal(recorder, "no best epoch");
  failures += unit_test_identical("training_finish_with_best()", no_best_parameters, no_best_first_original, 2);
  failures += unit_test_identical("training_finish_with_best()", no_best_second, no_best_second_original, 3);
  int goes_on = training_goes_on(no_best);
  failures += unit_test_report("training_goes_on()", goes_on == 1, "it is not finished when no epoch was the best");
  status = training_add_epoch(no_best, 2.0);
  failures += unit_test_report("training_add_epoch()", status == 0, "it counts a better epoch after the refused finish");
  status = training_finish_with_best(no_best);
  failures += unit_test_report("training_finish_with_best()", status == 0, "it finishes once an epoch was the best");
  goes_on = training_goes_on(no_best);
  failures += unit_test_report("training_goes_on()", goes_on == 0, "it does not go on after the finish");
  log_recorder_clear(recorder);
  status = training_finish_with_best(no_best);
  failures += unit_test_report("training_finish_with_best()", status == 1, "it refuses a second finish");
  failures += check_logged_refusal(recorder, "training already finished");
  log_recorder_clear(recorder);
  status = training_add_epoch(no_best, 1.0);
  failures += unit_test_report("training_add_epoch()", status == 1, "it refuses an epoch after the finish");
  failures += check_logged_refusal(recorder, "training already finished");
  training_destroy(no_best);
  return failures;
}

/**
 * Checks the refusals of the epoch calls and the text each one logs.
 *
 * @param struct log_recorder *recorder
 *   The recorder, started.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_epoch_refusal_reasons(struct log_recorder *recorder) {
  const struct training_settings bad_patience = {.learning_rate = TRAINING_TEST_LEARNING_RATE, .weight_decay = TRAINING_TEST_WEIGHT_DECAY, .patience = 0, .max_epochs = TRAINING_TEST_MAX_EPOCHS};
  log_recorder_clear(recorder);
  struct training *refused = training_create(&bad_patience);
  int failures = unit_test_report("training_create()", refused == NULL, "it refuses a patience of 0");
  failures += check_logged_refusal(recorder, "patience below 1");
  training_destroy(refused);
  const struct training_settings bad_max_epochs = {.learning_rate = TRAINING_TEST_LEARNING_RATE, .weight_decay = TRAINING_TEST_WEIGHT_DECAY, .patience = TRAINING_TEST_PATIENCE, .max_epochs = 0};
  log_recorder_clear(recorder);
  refused = training_create(&bad_max_epochs);
  failures += unit_test_report("training_create()", refused == NULL, "it refuses a max_epochs of 0");
  failures += check_logged_refusal(recorder, "max epochs below 1");
  training_destroy(refused);
  log_recorder_clear(recorder);
  int status = training_add_epoch(NULL, 1.0);
  failures += unit_test_report("training_add_epoch()", status == 1, "it refuses no training");
  failures += check_logged_refusal(recorder, "no training");
  log_recorder_clear(recorder);
  status = training_finish_with_best(NULL);
  failures += unit_test_report("training_finish_with_best()", status == 1, "it refuses no training");
  failures += check_logged_refusal(recorder, "no training");
  int goes_on = training_goes_on(NULL);
  failures += unit_test_report("training_goes_on()", goes_on == 0, "it does not go on for no training");
  struct training *unstarted = training_create(&training_test_settings);
  if (unstarted == NULL) {
    return failures + unit_test_report("training_create()", 0, "it accepts the settings for the unstarted epoch checks");
  }
  double unstarted_parameters[] = {1.0, -2.0};
  status = training_add_group(unstarted, unstarted_parameters, 2, 1);
  failures += unit_test_report("training_add_group()", status == 0, "it accepts one group before the start");
  goes_on = training_goes_on(unstarted);
  failures += unit_test_report("training_goes_on()", goes_on == 0, "it does not go on before the start");
  log_recorder_clear(recorder);
  status = training_add_epoch(unstarted, 1.0);
  failures += unit_test_report("training_add_epoch()", status == 1, "it refuses an epoch before the start");
  failures += check_logged_refusal(recorder, "training not started");
  log_recorder_clear(recorder);
  status = training_finish_with_best(unstarted);
  failures += unit_test_report("training_finish_with_best()", status == 1, "it refuses a finish before the start");
  failures += check_logged_refusal(recorder, "training not started");
  training_destroy(unstarted);
  failures += check_epoch_limit_refusal_reasons(recorder);
  failures += check_epoch_no_best_refusal_reasons(recorder);
  return failures;
}

/**
 * Checks that a finished training refuses gradients and steps, so that the best
 * parameters stay.
 *
 * Before the finish, both groups have a gradient, and one more waits for the
 * first group: without the refusals, each of the calls would succeed.
 *
 * @param struct log_recorder *recorder
 *   The recorder, started.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_finished_refusal_reasons(struct log_recorder *recorder) {
  double first_parameters[] = {1.0, -2.0};
  double second_parameters[] = {3.0, -1.0, 0.5};
  const double first_best[] = {1.0, -2.0};
  const double second_best[] = {3.0, -1.0, 0.5};
  const double first_gradient[] = {0.5, -0.25};
  const double second_gradient[] = {0.25, -1.0, 0.75};
  struct training *training = make_epoch_training(first_parameters, second_parameters, 2, 10);
  if (training == NULL) {
    return unit_test_report("make_epoch_training()", 0, "it starts the training");
  }
  int status = training_add_epoch(training, 1.0);
  status += write_gradient(training, 0, first_gradient, 2);
  status += write_gradient(training, 1, second_gradient, 3);
  const double *waiting = training_begin_gradient(training, 0);
  status += training_finish_with_best(training);
  int failures = unit_test_report("training_finish_with_best()", status == 0 && waiting != NULL, "it finishes while a gradient waits");
  log_recorder_clear(recorder);
  status = training_add_gradient(training, 0);
  failures += unit_test_report("training_add_gradient()", status == 1, "it refuses a gradient after the finish");
  failures += check_logged_refusal(recorder, "training already finished");
  log_recorder_clear(recorder);
  status = training_step(training, 1.0);
  failures += unit_test_report("training_step()", status == 1, "it refuses a step after the finish");
  failures += check_logged_refusal(recorder, "training already finished");
  failures += unit_test_identical("training_step(): the first group keeps its best parameters", first_parameters, first_best, 2);
  failures += unit_test_identical("training_step(): the second group keeps its best parameters", second_parameters, second_best, 3);
  log_recorder_clear(recorder);
  const double *late = training_begin_gradient(training, 1);
  failures += unit_test_report("training_begin_gradient()", late == NULL, "it refuses to begin a gradient after the finish");
  failures += check_logged_refusal(recorder, "training already finished");
  training_destroy(training);
  return failures;
}

/**
 * Checks that groups which share a value are refused, and that groups which only
 * touch are not.
 *
 * @param struct log_recorder *recorder
 *   The recorder, started.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_overlap_refusal_reasons(struct log_recorder *recorder) {
  const struct overlap_row rows[] = {
    {"it refuses a group that starts at the last value of another", 5, 2, 1},
    {"it refuses a group that ends at the first value of another", 1, 2, 1},
    {"it refuses a group inside of another", 3, 1, 1},
    {"it refuses a group around another", 1, 6, 1},
    {"it accepts a group right before another", 0, 2, 0},
    {"it accepts a group right after another", 6, 2, 0},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    double values[8] = {0.0};
    double other_values[1] = {0.0};
    struct training *training = training_create(&training_test_settings);
    int status = training_add_group(training, other_values, 1, 1);
    status += training_add_group(training, &values[2], 4, 1);
    failures += unit_test_report("training_add_group()", status == 0, "it accepts two groups apart from each other");
    log_recorder_clear(recorder);
    status = training_add_group(training, &values[rows[i].start], rows[i].count, 1);
    failures += unit_test_report("training_add_group()", status == rows[i].expected_status, rows[i].name);
    if (rows[i].expected_status != 0) {
      failures += check_logged_refusal(recorder, "parameters overlap a group");
    }
    training_destroy(training);
  }
  return failures;
}

/**
 * Checks that an epoch is refused while a gradient waits: its batch would run
 * into the next epoch.
 *
 * @param struct log_recorder *recorder
 *   The recorder, started.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_open_batch_refusal_reasons(struct log_recorder *recorder) {
  double first_parameters[] = {1.0, -2.0};
  double second_parameters[] = {3.0, -1.0, 0.5};
  const double first_gradient[] = {0.5, -0.25};
  const double second_gradient[] = {0.25, -1.0, 0.75};
  struct training *training = make_epoch_training(first_parameters, second_parameters, 2, 10);
  if (training == NULL) {
    return unit_test_report("make_epoch_training()", 0, "it starts the training");
  }
  const double *buffer = training_begin_gradient(training, 1);
  int failures = unit_test_report("training_begin_gradient()", buffer != NULL, "it begins a gradient of the second group");
  log_recorder_clear(recorder);
  int status = training_add_epoch(training, 1.0);
  failures += unit_test_report("training_add_epoch()", status == 1, "it refuses an epoch while a gradient is begun and not added");
  failures += check_logged_refusal(recorder, "a gradient was begun and not added");
  status = write_gradient(training, 1, second_gradient, 3);
  failures += unit_test_report("training_add_gradient()", status == 0, "it adds the gradient of the second group");
  log_recorder_clear(recorder);
  status = training_add_epoch(training, 1.0);
  failures += unit_test_report("training_add_epoch()", status == 1, "it refuses an epoch while a gradient is added and not stepped");
  failures += check_logged_refusal(recorder, "a gradient was added and not stepped");
  status = write_gradient(training, 0, first_gradient, 2);
  status += training_step(training, 1.0);
  status += training_add_epoch(training, 1.0);
  failures += unit_test_report("training_add_epoch()", status == 0, "it counts the epoch after the step");
  training_destroy(training);
  return failures;
}

/**
 * Checks that a training whose step has failed doesn't go on, and refuses
 * gradients, steps and epochs.
 *
 * @param struct log_recorder *recorder
 *   The recorder, started.
 * @param struct training *training
 *   The training, whose last step has failed.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_failed_training(struct log_recorder *recorder, struct training *training) {
  const int goes_on = training_goes_on(training);
  int failures = unit_test_report("training_goes_on()", goes_on == 0, "it doesn't go on after a failed step");
  log_recorder_clear(recorder);
  const double *buffer = training_begin_gradient(training, 0);
  failures += unit_test_report("training_begin_gradient()", buffer == NULL, "it refuses to begin a gradient after a failed step");
  failures += check_logged_refusal(recorder, "training ended by a failed step");
  log_recorder_clear(recorder);
  int status = training_add_gradient(training, 0);
  failures += unit_test_report("training_add_gradient()", status == 1, "it refuses a gradient after a failed step");
  failures += check_logged_refusal(recorder, "training ended by a failed step");
  log_recorder_clear(recorder);
  status = training_step(training, 1.0);
  failures += unit_test_report("training_step()", status == 1, "it refuses a step after a failed one");
  failures += check_logged_refusal(recorder, "training ended by a failed step");
  log_recorder_clear(recorder);
  status = training_add_epoch(training, 0.5);
  failures += unit_test_report("training_add_epoch()", status == 1, "it refuses an epoch after a failed step");
  failures += check_logged_refusal(recorder, "training ended by a failed step");
  return failures;
}

/**
 * Checks one gradient whose mean is not finite: the step is refused before any
 * group has changed, and the finish still gives the best parameters back.
 *
 * The bad value is the last one of the last group, so every other value of every
 * group is looked at before it.
 *
 * @param struct log_recorder *recorder
 *   The recorder, started.
 * @param const struct bad_mean_row *row
 *   The value and the divisor.
 *
 * @return int
 *   The number of failed checks.
 */
static int run_bad_mean_row(struct log_recorder *recorder, const struct bad_mean_row *row) {
  double first_parameters[] = {1.0, -2.0};
  double second_parameters[] = {3.0, -1.0, 0.5};
  const double first_gradient[] = {0.5, -0.25};
  const double good_gradient[] = {0.25, -1.0, 0.75};
  const double bad_gradient[] = {0.25, -1.0, row->value};
  double first_best[2];
  double second_best[3];
  double first_last[2];
  double second_last[3];
  struct training *training = make_epoch_training(first_parameters, second_parameters, 2, 10);
  if (training == NULL) {
    return unit_test_report("make_epoch_training()", 0, "it starts the training");
  }
  int status = take_scripted_step(training, first_gradient, good_gradient);
  status += training_add_epoch(training, 1.0);
  save_epoch_parameters(first_parameters, first_best, second_parameters, second_best);
  status += take_scripted_step(training, first_gradient, good_gradient);
  save_epoch_parameters(first_parameters, first_last, second_parameters, second_last);
  status += write_gradient(training, 0, first_gradient, 2);
  status += write_gradient(training, 1, bad_gradient, 3);
  int failures = unit_test_report("training_add_gradient()", status == 0, "it takes two good steps and adds the bad gradient");
  log_recorder_clear(recorder);
  status = training_step(training, row->divisor);
  failures += unit_test_report("training_step() refuses", status == 1, row->name);
  failures += check_logged_refusal(recorder, "a gradient is not finite");
  failures += unit_test_identical("training_step(): the first group stays as it was", first_parameters, first_last, 2);
  failures += unit_test_identical("training_step(): the second group stays as it was", second_parameters, second_last, 3);
  failures += check_failed_training(recorder, training);
  status = training_finish_with_best(training);
  failures += unit_test_report("training_finish_with_best()", status == 0, "it finishes after the refused step");
  failures += unit_test_identical("training_finish_with_best(): the first group has its best parameters", first_parameters, first_best, 2);
  failures += unit_test_identical("training_finish_with_best(): the second group has its best parameters", second_parameters, second_best, 3);
  training_destroy(training);
  return failures;
}

/**
 * Checks that `training_step()` refuses every gradient whose mean is not finite.
 *
 * @param struct log_recorder *recorder
 *   The recorder, started.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_bad_mean_refusal_reasons(struct log_recorder *recorder) {
  const struct bad_mean_row rows[] = {
    {"a gradient that is not a number", NAN, 1.0},
    {"an infinite gradient", INFINITY, 1.0},
    {"a gradient of minus infinity", -INFINITY, 1.0},
    {"a sum that the divisor makes infinite", 1e10, 1e-300},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
    failures += run_bad_mean_row(recorder, &rows[i]);
  }
  return failures;
}

/**
 * Checks that the usual loop ends when the gradients are no numbers any more, for
 * a caller who looks at no status.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_loop_ends_after_failed_step(void) {
  double first_parameters[] = {1.0, -2.0};
  double second_parameters[] = {3.0, -1.0, 0.5};
  const double good_first[] = {0.5, -0.25};
  const double good_second[] = {0.25, -1.0, 0.75};
  const double bad_second[] = {0.25, NAN, 0.75};
  double first_best[2];
  double second_best[3];
  struct training *training = make_epoch_training(first_parameters, second_parameters, 10, 20);
  if (training == NULL) {
    return unit_test_report("make_epoch_training()", 0, "it starts the training");
  }

  // The second epoch is the best. From the third on, no gradient is a number.
  int epoch = 0;
  while (training_goes_on(training) != 0 && epoch < 100) {
    epoch = epoch + 1;
    const double *second_gradient = (epoch < 3) ? good_second : bad_second;
    take_scripted_step(training, good_first, second_gradient);
    if (epoch == 2) {
      save_epoch_parameters(first_parameters, first_best, second_parameters, second_best);
    }
    training_add_epoch(training, 1.0 / (double)epoch);
  }
  int failures = unit_test_value("training_goes_on(): the epochs of the loop", (double)epoch, 3.0, 0.0);
  const int status = training_finish_with_best(training);
  failures += unit_test_report("training_finish_with_best()", status == 0, "it finishes after the loop");
  failures += unit_test_identical("training_finish_with_best(): the first group has its best parameters", first_parameters, first_best, 2);
  failures += unit_test_identical("training_finish_with_best(): the second group has its best parameters", second_parameters, second_best, 3);
  training_destroy(training);
  return failures;
}

/**
 * Checks that every refusal logs one short text saying its reason.
 *
 * The status alone cannot tell a refusal for the wrong reason from the
 * right one, so each call above is cleared in the recorder first, and
 * the text, the level and the source are checked as well. The "no
 * memory" text is checked in the allocation tests, where the counter
 * can let an allocation fail.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_refusal_reasons(void) {
  struct log_recorder recorder;
  log_recorder_start(&recorder);
  int failures = check_create_refusal_reasons(&recorder);
  failures += check_add_refusal_reasons(&recorder);
  failures += check_start_refusal_reasons(&recorder);
  failures += check_unstarted_refusal_reasons(&recorder);
  failures += check_started_refusal_reasons(&recorder);
  failures += check_last_group_waiting(&recorder);
  failures += check_epoch_refusal_reasons(&recorder);
  failures += check_finished_refusal_reasons(&recorder);
  failures += check_overlap_refusal_reasons(&recorder);
  failures += check_open_batch_refusal_reasons(&recorder);
  failures += check_bad_mean_refusal_reasons(&recorder);
  failures += check_loop_ends_after_failed_step();
  log_recorder_stop(&recorder);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks what a refusal of `adamw_step()` does to a step.
 *
 * The second of three groups is refused: the first group is already
 * stepped, the refusing group and the third keep their parameters, the
 * step returns 1 and logs the refusal, and the training is destroyed
 * rather than stepped again.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_adamw_step_refusal(void) {
  double first_parameters[] = {1.0, -2.0};
  double second_parameters[] = {3.0, -1.0, 0.5};
  double third_parameters[] = {4.0, -3.0};
  const double second_original[] = {3.0, -1.0, 0.5};
  const double third_original[] = {4.0, -3.0};
  struct training *training = training_create(&training_test_settings);
  if (training == NULL) {
    return unit_test_report("training_create()", 0, "it accepts the settings");
  }
  int status = training_add_group(training, first_parameters, 2, 1);
  status += training_add_group(training, second_parameters, 3, 0);
  status += training_add_group(training, third_parameters, 2, 1);
  status += training_start(training);
  if (status != 0) {
    training_destroy(training);
    return unit_test_report("training_start()", 0, "it accepts three groups");
  }
  const double first_gradient[] = {0.5, -0.25};
  const double second_gradient[] = {0.25, -1.0, 0.75};
  const double third_gradient[] = {-0.5, 1.0};
  status = write_gradient(training, 0, first_gradient, 2);
  status += write_gradient(training, 1, second_gradient, 3);
  status += write_gradient(training, 2, third_gradient, 2);
  if (status != 0) {
    training_destroy(training);
    return unit_test_report("write_gradient()", 0, "it adds the gradients");
  }
  struct log_recorder recorder;
  log_recorder_start(&recorder);
  adamw_step_refuse_call(2);
  log_recorder_clear(&recorder);
  const int step_result = training_step(training, 1.0);
  int failures = unit_test_report("training_step()", step_result == 1, "it refuses when adamw_step() refuses");
  failures += check_logged_refusal(&recorder, "adamw_step() refused");
  failures += check_failed_training(&recorder, training);
  log_recorder_stop(&recorder);
  failures += unit_test_report("training_step()", first_parameters[0] != 1.0, "the first group is already stepped");
  failures += unit_test_identical("training_step()", second_parameters, second_original, 3);
  failures += unit_test_identical("training_step()", third_parameters, third_original, 2);
  training_destroy(training);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks that `training_finish_with_best()` restores the best epoch's parameters,
 * bit for bit, after worse and equal epochs.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_best_parameters_restored(void) {
  double first_parameters[] = {1.0, -2.0};
  double second_parameters[] = {3.0, -1.0, 0.5};
  double first_best[] = {0.0, 0.0};
  double second_best[] = {0.0, 0.0, 0.0};
  struct training *training = make_epoch_training(first_parameters, second_parameters, 2, 10);
  if (training == NULL) {
    return unit_test_report("make_epoch_training()", 0, "it starts the training");
  }
  const double first_gradients[][2] = {{0.5, -0.25}, {-1.0, 0.75}, {2.0, -1.0}, {-0.5, 2.0}};
  const double second_gradients[][3] = {{0.25, -1.0, 0.75}, {-0.5, 1.0, -0.25}, {1.0, 0.5, -1.0}, {0.75, -0.25, 1.0}};
  const double losses[] = {2.0, 1.0, 1.5, 1.0};
  int failures = 0;
  for (int epoch = 0; epoch < 4; epoch++) {
    int status = take_scripted_step(training, first_gradients[epoch], second_gradients[epoch]);
    failures += unit_test_report("take_scripted_step()", status == 0, "it takes the epoch's step");
    if (epoch == 1) {
      save_epoch_parameters(first_parameters, first_best, second_parameters, second_best);
    }
    status = training_add_epoch(training, losses[epoch]);
    failures += unit_test_report("training_add_epoch()", status == 0, "it counts the epoch");
  }
  int goes_on = training_goes_on(training);
  failures += unit_test_report("training_goes_on()", goes_on == 0, "it stops after the equal epoch reaches the patience");
  const int finish_status = training_finish_with_best(training);
  failures += unit_test_report("training_finish_with_best()", finish_status == 0, "it finishes");
  failures += unit_test_identical("training_finish_with_best()", first_parameters, first_best, 2);
  failures += unit_test_identical("training_finish_with_best()", second_parameters, second_best, 3);
  training_destroy(training);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Run three epochs of one training with the given losses, saving the
 * parameters at one epoch, and check that the finish restores them.
 *
 * @param const double losses[]
 *   The three epochs' losses.
 * @param int save_epoch
 *   The epoch whose parameters the finish has to restore.
 * @param const double first_gradients[][2]
 *   The first group's gradient of each epoch.
 * @param const double second_gradients[][3]
 *   The second group's gradient of each epoch.
 *
 * @return int
 *   The number of failed checks.
 */
static int run_limit_epoch_training(const double losses[], int save_epoch, const double first_gradients[][2], const double second_gradients[][3]) {
  double first_parameters[] = {1.0, -2.0};
  double second_parameters[] = {3.0, -1.0, 0.5};
  double first_saved[] = {0.0, 0.0};
  double second_saved[] = {0.0, 0.0, 0.0};
  struct training *training = make_epoch_training(first_parameters, second_parameters, 10, 3);
  if (training == NULL) {
    return unit_test_report("make_epoch_training()", 0, "it starts the training");
  }
  int failures = 0;
  for (int epoch = 0; epoch < 3; epoch++) {
    int status = take_scripted_step(training, first_gradients[epoch], second_gradients[epoch]);
    if (epoch == save_epoch) {
      save_epoch_parameters(first_parameters, first_saved, second_parameters, second_saved);
    }
    status += training_add_epoch(training, losses[epoch]);
    failures += unit_test_report("training_add_epoch()", status == 0, "it counts the epoch");
  }
  int goes_on = training_goes_on(training);
  failures += unit_test_report("training_goes_on()", goes_on == 0, "it stops at the maximum number of epochs");
  int finish_status = training_finish_with_best(training);
  failures += unit_test_report("training_finish_with_best()", finish_status == 0, "it finishes and restores the saved epoch");
  failures += unit_test_identical("training_finish_with_best()", first_parameters, first_saved, 2);
  failures += unit_test_identical("training_finish_with_best()", second_parameters, second_saved, 3);
  training_destroy(training);
  return failures;
}

/**
 * Checks the best epoch when it is the last allowed one, when a later
 * epoch is worse than the best one, and when a loss of minus infinity is
 * followed by a finite one, which is then the best one restored.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_best_epoch_at_the_limit(void) {
  const double first_gradients[][2] = {{0.5, -0.25}, {-1.0, 0.75}, {2.0, -1.0}};
  const double second_gradients[][3] = {{0.25, -1.0, 0.75}, {-0.5, 1.0, -0.25}, {1.0, 0.5, -1.0}};
  const double last_losses[] = {3.0, 2.0, 1.0};
  const double worse_losses[] = {3.0, 2.0, 4.0};
  const double minus_infinity_losses[] = {-INFINITY, -5.0, -4.0};
  int failures = run_limit_epoch_training(last_losses, 2, first_gradients, second_gradients);
  failures += run_limit_epoch_training(worse_losses, 1, first_gradients, second_gradients);
  failures += run_limit_epoch_training(minus_infinity_losses, 1, first_gradients, second_gradients);
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}

/** {@inheritdoc} */
int run_training_unit_tests(void) {
  // Show friendly message.
  printf("------------------- Training -------------------\n");

  // Run every check; one failure does not stop the rest.
  int (*checks[])(void) = {
    check_create_validation,
    check_create_full_decay,
    check_add_validation,
    check_add_total_overflow,
    check_count_parameters,
    check_start_validation,
    check_before_start,
    check_gradient_index,
    check_gradient_single_use,
    check_step_without_gradient,
    check_step_with_unadded_gradient,
    check_step_gradient,
    check_refusal_reasons,
    check_adamw_step_refusal,
    check_step_divisor,
    check_known_answer,
    check_prng_three_steps,
    check_determinism,
    check_epoch_limits,
    check_best_parameters_restored,
    check_best_epoch_at_the_limit,
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(checks) / sizeof(checks[0]); i++) {
    if (checks[i]() == EXIT_FAILURE) {
      failures = failures + 1;
    }
  }

  // The tests failed or succeeded.
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
