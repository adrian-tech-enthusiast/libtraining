/**
 * @file training.c
 * @brief The training as a whole: its settings, its groups, the order of the calls,
 *   the epochs, and the best one of them.
 *
 * A question whose name ends in `_is_allowed`, `_is_valid` or `_are_valid` logs why
 * the answer is no. Every other question only answers.
 */

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <adamw.h>
#include <allocator.h>
#include <logger.h>
#include "../include/training.h"
#include "training_group.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(INT_MAX == 2147483647, "libtraining needs an int of 32 bits: it counts the values of a group");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libtraining needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/**
 * The training: its settings and its groups, in the order they were added.
 */
struct training {

  /**
   * The settings, copied at create.
   *
   * @var struct training_settings settings.
   */
  struct training_settings settings;

  /**
   * The groups, in the order `training_add_group()` took them; NULL with no groups.
   *
   * @var struct training_group *groups.
   */
  struct training_group *groups;

  /**
   * How many groups there are.
   *
   * @var size_t group_count.
   */
  size_t group_count;

  /**
   * How many groups the array holds room for.
   *
   * @var size_t group_capacity.
   */
  size_t group_capacity;

  /**
   * 1 once `training_start()` has allocated everything.
   *
   * @var int is_started.
   */
  int is_started;

  /**
   * How many epochs `training_add_epoch()` has counted.
   *
   * @var int epoch_count.
   */
  int epoch_count;

  /**
   * How many epochs since the best loss have been counted.
   *
   * @var int epochs_since_best.
   */
  int epochs_since_best;

  /**
   * The best held-out loss so far, +infinity before the first epoch.
   *
   * @var double best_loss.
   */
  double best_loss;

  /**
   * 1 once an epoch has been the best.
   *
   * @var int has_best.
   */
  int has_best;

  /**
   * 1 once `training_finish_with_best()` has restored the best parameters.
   *
   * @var int is_finished.
   */
  int is_finished;

  /**
   * 1 once a step has failed, which ends the training.
   *
   * @var int has_failed_step.
   */
  int has_failed_step;
};

/**
 * Log a refusal. The text says which reason it was. The logger stays
 * silent until a program adds a destination, so a program that never
 * asks for messages sees nothing.
 *
 * @param const char *reason
 *   One short text for the reason.
 */
static void training_log_refusal(const char *reason) {
  logger_log(LOGGER_ERROR, "training", reason, 0);
}

/**
 * Log a refusal and give the status that every refused call returns.
 *
 * @param const char *reason
 *   One short text for the reason.
 *
 * @return int
 *   Always 1.
 */
static int training_refuse(const char *reason) {
  training_log_refusal(reason);
  return 1;
}

/**
 * Log a refusal and give the answer "no" of a function that answers yes or no.
 *
 * @param const char *reason
 *   One short text for the reason.
 *
 * @return int
 *   Always 0.
 */
static int training_answer_no(const char *reason) {
  training_log_refusal(reason);
  return 0;
}

/**
 * Tell whether a value is finite and above 0. A comparison alone would let
 * infinity through.
 *
 * @param double value
 *   The value.
 *
 * @return int
 *   1 when it is, otherwise 0.
 */
static int is_finite_positive(double value) {
  return isfinite(value) && value > 0.0;
}

/**
 * Tell whether a value is finite, and 0 or above. A comparison alone would
 * let infinity through.
 *
 * @param double value
 *   The value.
 *
 * @return int
 *   1 when it is, otherwise 0.
 */
static int is_finite_non_negative(double value) {
  return isfinite(value) && value >= 0.0;
}

/**
 * Tell whether each step keeps a part of a parameter. It multiplies a parameter by
 * 1 - learning_rate * weight_decay, and that is 0 or negative when the product is
 * 1 or above.
 *
 * @param const struct training_settings *settings
 *   The settings, whose two rates are valid each on its own.
 *
 * @return int
 *   1 when it does, otherwise 0.
 */
static int training_decay_keeps_a_part(const struct training_settings *settings) {
  double decay_share = settings->learning_rate * settings->weight_decay;
  return decay_share < 1.0;
}

/**
 * Tell whether `adamw_state_create()` takes the learning rate and the weight decay,
 * and log why not.
 *
 * @param const struct training_settings *settings
 *   The settings.
 *
 * @return int
 *   1 when it does, otherwise 0.
 */
static int training_rates_are_valid(const struct training_settings *settings) {
  if (!is_finite_positive(settings->learning_rate)) {
    return training_answer_no("learning rate is not finite or not positive");
  }
  if (settings->learning_rate > ADAMW_LARGEST_LEARNING_RATE) {
    return training_answer_no("learning rate is above ADAMW_LARGEST_LEARNING_RATE");
  }
  if (!is_finite_non_negative(settings->weight_decay)) {
    return training_answer_no("weight decay is not finite or negative");
  }
  if (!training_decay_keeps_a_part(settings)) {
    return training_answer_no("learning rate times weight decay is 1 or above");
  }
  return 1;
}

/**
 * Tell whether a training can be created with these settings, and log why not.
 *
 * @param const struct training_settings *settings
 *   The settings; NULL is refused.
 *
 * @return int
 *   1 when they are valid, otherwise 0.
 */
static int training_settings_are_valid(const struct training_settings *settings) {
  if (settings == NULL) {
    return training_answer_no("no settings");
  }
  if (!training_rates_are_valid(settings)) {
    return 0;
  }
  if (settings->patience < 1) {
    return training_answer_no("patience below 1");
  }
  if (settings->max_epochs < 1) {
    return training_answer_no("max epochs below 1");
  }
  return 1;
}

/**
 * Set the first state of a training: no groups, not started, no epoch counted.
 *
 * @param struct training *training
 *   The training.
 * @param const struct training_settings *settings
 *   The settings to copy, valid.
 */
static void training_initialize(struct training *training, const struct training_settings *settings) {
  training->settings = *settings;
  training->groups = NULL;
  training->group_count = 0;
  training->group_capacity = 0;
  training->is_started = 0;
  training->epoch_count = 0;
  training->epochs_since_best = 0;
  training->best_loss = INFINITY;
  training->has_best = 0;
  training->is_finished = 0;
  training->has_failed_step = 0;
}

/**
 * Allocate a training in its first state.
 *
 * @param const struct training_settings *settings
 *   The settings, valid.
 *
 * @return struct training*
 *   The training, or NULL when the memory is missing, which is logged.
 */
static struct training *training_create_initialized(const struct training_settings *settings) {
  struct training *training = allocator_allocate(1, sizeof(*training));
  if (training == NULL) {
    training_log_refusal("no memory");
    return NULL;
  }
  training_initialize(training, settings);
  return training;
}

/** {@inheritdoc} */
struct training *training_create(const struct training_settings *settings) {
  if (!training_settings_are_valid(settings)) {
    return NULL;
  }
  return training_create_initialized(settings);
}

/**
 * Free the workspace of every group. The groups stay in the list.
 *
 * @param struct training *training
 *   The training.
 */
static void training_free_workspaces(struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    training_group_free_workspace(&training->groups[i]);
  }
}

/** {@inheritdoc} */
void training_destroy(struct training *training) {
  if (training == NULL) {
    return;
  }
  training_free_workspaces(training);
  allocator_free(training->groups);
  allocator_free(training);
}

/**
 * Tell whether three values describe a group, and log why not.
 *
 * @param const double *parameters
 *   The group's parameters.
 * @param int parameter_count
 *   The number of parameter values in the group.
 * @param int use_weight_decay
 *   The decay flag of the group.
 *
 * @return int
 *   1 when they do, otherwise 0.
 */
static int training_group_is_valid(const double *parameters, int parameter_count, int use_weight_decay) {
  if (parameters == NULL) {
    return training_answer_no("no parameters");
  }
  if (parameter_count <= 0) {
    return training_answer_no("parameter count below 1");
  }
  if (use_weight_decay != 0 && use_weight_decay != 1) {
    return training_answer_no("use_weight_decay is neither 0 nor 1");
  }
  return 1;
}

/**
 * Tell whether an int still holds the number of all parameters when a group
 * joins.
 *
 * @param const struct training *training
 *   The training.
 * @param int parameter_count
 *   The number of parameter values in the new group, at least 1.
 *
 * @return int
 *   1 when it does, otherwise 0.
 */
static int training_total_fits_an_int(const struct training *training, int parameter_count) {
  int remaining_count = INT_MAX - training_count_parameters(training);
  return parameter_count <= remaining_count;
}

/**
 * Tell whether an array shares a value with a group that was added before.
 *
 * @param const struct training *training
 *   The training.
 * @param const double *parameters
 *   The array.
 * @param int parameter_count
 *   How many values it holds.
 *
 * @return int
 *   1 when it does, otherwise 0.
 */
static int training_has_group_that_overlaps(const struct training *training, const double *parameters, int parameter_count) {
  for (size_t i = 0; i < training->group_count; i++) {
    if (training_group_overlaps(&training->groups[i], parameters, parameter_count)) {
      return 1;
    }
  }
  return 0;
}

/**
 * Tell whether `training_add_group()` may add this group, and log why not.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 * @param const double *parameters
 *   The group's parameters.
 * @param int parameter_count
 *   The number of parameter values in the group.
 * @param int use_weight_decay
 *   The decay flag of the group.
 *
 * @return int
 *   1 when it may, otherwise 0.
 */
static int training_add_group_is_allowed(const struct training *training, const double *parameters, int parameter_count, int use_weight_decay) {
  if (training == NULL) {
    return training_answer_no("no training");
  }
  if (!training_group_is_valid(parameters, parameter_count, use_weight_decay)) {
    return 0;
  }
  if (training->is_started != 0) {
    return training_answer_no("training already started");
  }
  if (!training_total_fits_an_int(training, parameter_count)) {
    return training_answer_no("total would pass INT_MAX");
  }
  if (training_has_group_that_overlaps(training, parameters, parameter_count)) {
    return training_answer_no("parameters overlap a group");
  }
  return 1;
}

/**
 * Give the capacity that follows when the list of groups is full.
 *
 * Doubling cannot wrap: each group has at least one value and the total fits
 * into an int, so the list cannot get that long.
 *
 * @param size_t capacity
 *   The capacity now, 0 for a list without memory.
 *
 * @return size_t
 *   The next capacity.
 */
static size_t training_next_capacity(size_t capacity) {
  if (capacity == 0) {
    return 1;
  }
  return capacity * 2;
}

/**
 * Make sure that the list has room for one more group.
 *
 * @param struct training *training
 *   The training.
 *
 * @return int
 *   0 on success, 1 when the memory is missing, which is logged. The list stays
 *   as it was then.
 */
static int training_make_room_for_group(struct training *training) {
  if (training->group_count < training->group_capacity) {
    return 0;
  }
  size_t new_capacity = training_next_capacity(training->group_capacity);
  struct training_group *new_groups = allocator_resize(training->groups, new_capacity, sizeof(*new_groups));
  if (new_groups == NULL) {
    return training_refuse("no memory");
  }
  training->groups = new_groups;
  training->group_capacity = new_capacity;
  return 0;
}

/**
 * Append a group to the list, which has room for it.
 *
 * @param struct training *training
 *   The training.
 * @param double *parameters
 *   The group's parameters.
 * @param int parameter_count
 *   The number of parameter values in the group.
 * @param int use_weight_decay
 *   The decay flag of the group.
 */
static void training_append_group(struct training *training, double *parameters, int parameter_count, int use_weight_decay) {
  struct training_group *new_group = &training->groups[training->group_count];
  training_group_initialize(new_group, parameters, parameter_count, use_weight_decay);
  training->group_count = training->group_count + 1;
}

/** {@inheritdoc} */
int training_add_group(struct training *training, double *parameters, int parameter_count, int use_weight_decay) {
  if (!training_add_group_is_allowed(training, parameters, parameter_count, use_weight_decay)) {
    return 1;
  }
  if (training_make_room_for_group(training) != 0) {
    return 1;
  }
  training_append_group(training, parameters, parameter_count, use_weight_decay);
  return 0;
}

/**
 * Tell whether `training_start()` may start this training, and log why not.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 *
 * @return int
 *   1 when it may, otherwise 0.
 */
static int training_start_is_allowed(const struct training *training) {
  if (training == NULL) {
    return training_answer_no("no training");
  }
  if (training->is_started != 0) {
    return training_answer_no("training already started");
  }
  if (training->group_count == 0) {
    return training_answer_no("no groups");
  }
  return 1;
}

/**
 * Allocate the workspace of every group, or of none.
 *
 * @param struct training *training
 *   The training.
 *
 * @return int
 *   0 on success, 1 when the memory is missing. No group has a workspace then.
 */
static int training_allocate_workspaces(struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    if (training_group_allocate_workspace(&training->groups[i], &training->settings) != 0) {
      training_free_workspaces(training);
      return 1;
    }
  }
  return 0;
}

/** {@inheritdoc} */
int training_start(struct training *training) {
  if (!training_start_is_allowed(training)) {
    return 1;
  }
  if (training_allocate_workspaces(training) != 0) {
    return training_refuse("no memory");
  }
  training->is_started = 1;
  return 0;
}

/**
 * Tell whether a call may use what the start allocated, and log why not.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 *
 * @return int
 *   1 when it is, otherwise 0.
 */
static int training_use_is_allowed(const struct training *training) {
  if (training == NULL) {
    return training_answer_no("no training");
  }
  if (training->is_started == 0) {
    return training_answer_no("training not started");
  }
  return 1;
}

/**
 * Tell whether a call may still change the parameters, and log why not. The finish
 * is the last one that does.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 *
 * @return int
 *   1 when it is, otherwise 0.
 */
static int training_change_is_allowed(const struct training *training) {
  if (!training_use_is_allowed(training)) {
    return 0;
  }
  if (training->is_finished != 0) {
    return training_answer_no("training already finished");
  }
  return 1;
}

/**
 * Tell whether a training still takes gradients, steps and epochs, and log why not.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 *
 * @return int
 *   1 when it does, otherwise 0.
 */
static int training_learning_is_allowed(const struct training *training) {
  if (!training_change_is_allowed(training)) {
    return 0;
  }
  if (training->has_failed_step != 0) {
    return training_answer_no("training ended by a failed step");
  }
  return 1;
}

/**
 * Tell whether a training has a group with this index.
 *
 * @param const struct training *training
 *   The training.
 * @param int group_index
 *   The index to check, counted from 0.
 *
 * @return int
 *   1 when it has, otherwise 0.
 */
static int training_has_group(const struct training *training, int group_index) {
  if (group_index < 0) {
    return 0;
  }
  if ((size_t)group_index >= training->group_count) {
    return 0;
  }
  return 1;
}

/**
 * Find one group, and log why there is none.
 *
 * @param const struct training *training
 *   The training.
 * @param int group_index
 *   The group, counted from 0.
 *
 * @return struct training_group*
 *   The group, which stays the training's, or NULL when the index is outside
 *   the list.
 */
static struct training_group *training_find_group(const struct training *training, int group_index) {
  if (!training_has_group(training, group_index)) {
    training_log_refusal("group index out of range");
    return NULL;
  }
  return &training->groups[group_index];
}

/** {@inheritdoc} */
double *training_begin_gradient(struct training *training, int group_index) {
  if (!training_learning_is_allowed(training)) {
    return NULL;
  }
  struct training_group *group = training_find_group(training, group_index);
  if (group == NULL) {
    return NULL;
  }
  if (group->has_waiting_gradient != 0) {
    training_log_refusal("a gradient was begun and not added");
    return NULL;
  }
  group->has_waiting_gradient = 1;
  return group->gradient;
}

/** {@inheritdoc} */
int training_add_gradient(struct training *training, int group_index) {
  if (!training_learning_is_allowed(training)) {
    return 1;
  }
  struct training_group *group = training_find_group(training, group_index);
  if (group == NULL) {
    return 1;
  }
  if (group->has_waiting_gradient == 0) {
    return training_refuse("no gradient was begun");
  }
  training_group_add_gradient(group);
  return 0;
}

/**
 * Tell whether every group has a gradient in the current batch.
 *
 * @param const struct training *training
 *   The training.
 *
 * @return int
 *   1 when every group has a gradient, otherwise 0.
 */
static int training_all_groups_have_gradient(const struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    if (training->groups[i].gradient_count == 0) {
      return 0;
    }
  }
  return 1;
}

/**
 * Tell whether a group has a gradient that was begun and not added yet.
 *
 * @param const struct training *training
 *   The training.
 *
 * @return int
 *   1 when a gradient is waiting, otherwise 0.
 */
static int training_has_waiting_gradient(const struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    if (training->groups[i].has_waiting_gradient != 0) {
      return 1;
    }
  }
  return 0;
}

/**
 * Tell whether a group has a gradient that was added and not stepped yet.
 *
 * @param const struct training *training
 *   The training.
 *
 * @return int
 *   1 when a group has one, otherwise 0.
 */
static int training_has_unstepped_gradient(const struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    if (training->groups[i].gradient_count != 0) {
      return 1;
    }
  }
  return 0;
}

/**
 * Tell whether every group has the same number of gradients in the current batch.
 *
 * @param const struct training *training
 *   The training, with at least one group.
 *
 * @return int
 *   1 when they have, otherwise 0.
 */
static int training_groups_have_equal_counts(const struct training *training) {
  size_t first_count = training->groups[0].gradient_count;
  for (size_t i = 1; i < training->group_count; i++) {
    if (training->groups[i].gradient_count != first_count) {
      return 0;
    }
  }
  return 1;
}

/**
 * Tell whether `training_step()` may step every group, and log why not.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 * @param double divisor
 *   What each sum is divided by.
 *
 * @return int
 *   1 when it may, otherwise 0.
 */
static int training_step_is_allowed(const struct training *training, double divisor) {
  if (!training_learning_is_allowed(training)) {
    return 0;
  }
  if (!is_finite_positive(divisor)) {
    return training_answer_no("divisor is not finite or not positive");
  }
  if (!training_all_groups_have_gradient(training)) {
    return training_answer_no("a group has no gradient");
  }
  if (training_has_waiting_gradient(training)) {
    return training_answer_no("a gradient was begun and not added");
  }
  if (!training_groups_have_equal_counts(training)) {
    return training_answer_no("the groups have different numbers of gradients");
  }
  return 1;
}

/**
 * Take one step on every group, in the order they were added, until one is refused.
 *
 * @param struct training *training
 *   The training, where every group has a gradient.
 * @param double divisor
 *   What each sum is divided by, finite and positive.
 *
 * @return int
 *   0 on success, 1 when `adamw_step()` refuses a group. The groups before it have
 *   stepped then, and the groups after it haven't.
 */
static int training_step_groups(struct training *training, double divisor) {
  for (size_t i = 0; i < training->group_count; i++) {
    if (training_group_step(&training->groups[i], divisor) != 0) {
      return 1;
    }
  }
  return 0;
}

/** {@inheritdoc} */
int training_step(struct training *training, double divisor) {
  if (!training_step_is_allowed(training, divisor)) {
    return 1;
  }
  if (training_step_groups(training, divisor) != 0) {
    training->has_failed_step = 1;
    return training_refuse("adamw_step() refused a gradient or a parameter");
  }
  return 0;
}

/** {@inheritdoc} */
const double *training_last_step_gradient(const struct training *training, int group_index) {
  if (!training_use_is_allowed(training)) {
    return NULL;
  }
  const struct training_group *group = training_find_group(training, group_index);
  if (group == NULL) {
    return NULL;
  }
  if (group->has_step_gradient == 0) {
    training_log_refusal("no step since the last gradient");
    return NULL;
  }
  return group->gradient_sum;
}

/**
 * Tell whether an epoch is left: fewer than `max_epochs` epochs have been
 * counted, and fewer than `patience` epochs since the best loss.
 *
 * @param const struct training *training
 *   The training.
 *
 * @return int
 *   1 when an epoch is left, otherwise 0.
 */
static int training_has_epoch_left(const struct training *training) {
  if (training->epoch_count >= training->settings.max_epochs) {
    return 0;
  }
  if (training->epochs_since_best >= training->settings.patience) {
    return 0;
  }
  return 1;
}

/** {@inheritdoc} */
int training_goes_on(const struct training *training) {
  if (training == NULL) {
    return 0;
  }
  if (training->is_started == 0) {
    return 0;
  }
  if (training->is_finished != 0) {
    return 0;
  }
  if (training->has_failed_step != 0) {
    return 0;
  }
  return training_has_epoch_left(training);
}

/**
 * Tell whether a training takes another epoch, and log why not.
 *
 * @param const struct training *training
 *   The training; NULL is refused.
 *
 * @return int
 *   1 when it does, otherwise 0.
 */
static int training_add_epoch_is_allowed(const struct training *training) {
  if (!training_learning_is_allowed(training)) {
    return 0;
  }
  if (!training_has_epoch_left(training)) {
    return training_answer_no("no epochs left");
  }
  return 1;
}

/**
 * Tell whether every gradient of an epoch has had its step, and log why not. One
 * without its step would count for the next epoch.
 *
 * @param const struct training *training
 *   The training, started.
 *
 * @return int
 *   1 when each has, otherwise 0.
 */
static int training_end_of_epoch_is_valid(const struct training *training) {
  if (training_has_waiting_gradient(training)) {
    return training_answer_no("a gradient was begun and not added");
  }
  if (training_has_unstepped_gradient(training)) {
    return training_answer_no("a gradient was added and not stepped");
  }
  return 1;
}

/**
 * Tell whether a loss is the best so far.
 *
 * An infinite loss and one that is not a number never are, and an equal loss is
 * not better.
 *
 * @param const struct training *training
 *   The training.
 * @param double loss
 *   The loss of the epoch.
 *
 * @return int
 *   1 when it is, otherwise 0.
 */
static int training_loss_is_best(const struct training *training, double loss) {
  return isfinite(loss) && loss < training->best_loss;
}

/**
 * Keep a copy of every group's parameters as the best ones.
 *
 * @param struct training *training
 *   The training, started.
 */
static void training_save_best_parameters(struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    training_group_save_parameters(&training->groups[i]);
  }
}

/**
 * Give every group the copy of its best parameters back.
 *
 * @param struct training *training
 *   The training, with a best epoch.
 */
static void training_restore_best_parameters(struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    training_group_restore_parameters(&training->groups[i]);
  }
}

/**
 * Count an epoch that is the best so far, and keep its parameters.
 *
 * @param struct training *training
 *   The training, started, with an epoch left.
 * @param double loss
 *   The loss of the epoch.
 */
static void training_count_best_epoch(struct training *training, double loss) {
  training->epoch_count = training->epoch_count + 1;
  training->epochs_since_best = 0;
  training->best_loss = loss;
  training->has_best = 1;
  training_save_best_parameters(training);
}

/**
 * Count an epoch that isn't better than the best one.
 *
 * @param struct training *training
 *   The training, started, with an epoch left. So no count passes its limit.
 */
static void training_count_other_epoch(struct training *training) {
  training->epoch_count = training->epoch_count + 1;
  training->epochs_since_best = training->epochs_since_best + 1;
}

/** {@inheritdoc} */
int training_add_epoch(struct training *training, double loss) {
  if (!training_add_epoch_is_allowed(training)) {
    return 1;
  }
  if (!training_end_of_epoch_is_valid(training)) {
    // It counts, so that the loop of a caller who looks at no status ends.
    training_count_other_epoch(training);
    return 1;
  }
  if (training_loss_is_best(training, loss)) {
    training_count_best_epoch(training, loss);
  } else {
    training_count_other_epoch(training);
  }
  return 0;
}

/** {@inheritdoc} */
int training_finish_with_best(struct training *training) {
  if (!training_change_is_allowed(training)) {
    return 1;
  }
  if (training->has_best == 0) {
    return training_refuse("no best epoch");
  }
  training_restore_best_parameters(training);
  training->is_finished = 1;
  return 0;
}

/** {@inheritdoc} */
int training_count_parameters(const struct training *training) {
  // NULL and a training with no groups both count as 0.
  if (training == NULL) {
    return 0;
  }
  int total = 0;
  for (size_t i = 0; i < training->group_count; i++) {
    total = total + training->groups[i].parameter_count;
  }
  return total;
}
