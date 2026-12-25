#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <string.h>
#include <adamw.h>
#include <allocator.h>
#include <logger.h>
#include "../include/training.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(INT_MAX == 2147483647, "libtraining needs an int of 32 bits: it counts the values of a group");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libtraining needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/**
 * One group of parameters and everything the training needs for it.
 */
struct training_group {

  /**
   * The group's parameters, the caller's array.
   *
   * @var double *parameters.
   */
  double *parameters;

  /**
   * The number of parameter values in the group.
   *
   * @var int parameter_count.
   */
  int parameter_count;

  /**
   * 1 when the group takes the settings' weight decay, otherwise 0.
   *
   * @var int use_weight_decay.
   */
  int use_weight_decay;

  /**
   * The sum of the batch's gradients, one value per parameter, which the step
   * divides; NULL until `training_start()`.
   *
   * @var double *gradient_sum.
   */
  double *gradient_sum;

  /**
   * The gradient buffer of one example, one value per parameter; NULL until
   * `training_start()`.
   *
   * @var double *gradient.
   */
  double *gradient;

  /**
   * A copy of the parameters of the best epoch so far, one value per
   * parameter; NULL until `training_start()`.
   *
   * @var double *best_parameters.
   */
  double *best_parameters;

  /**
   * The group's AdamW state; NULL until `training_start()`.
   *
   * @var struct adamw_state *state.
   */
  struct adamw_state *state;

  /**
   * 1 when a gradient was added for this group in the current batch.
   *
   * @var int has_gradient.
   */
  int has_gradient;

  /**
   * 1 when `training_gradient()` made the buffer fresh and the next
   * `training_add_gradients()` may consume it.
   *
   * @var int gradient_ready.
   */
  int gradient_ready;

  /**
   * 1 when the sum holds the gradient of the last step: from the step to the
   * first gradient of the next batch.
   *
   * @var int has_step_gradient.
   */
  int has_step_gradient;
};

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
   * The groups, in the order `training_add()` took them; NULL with no groups.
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
   * 1 once `training_finish()` has restored the best parameters.
   *
   * @var int is_finished.
   */
  int is_finished;
};

/**
 * Set every value of an array to zero.
 *
 * @param double *values
 *   The array to clear.
 * @param int count
 *   How many values it holds.
 */
static void training_zero_array(double *values, int count) {
  for (int i = 0; i < count; i++) {
    values[i] = 0.0;
  }
}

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
 * Log a refusal and return 1, the value every refusal gives.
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
 * Free the workspace of one group and set its pointers to NULL.
 *
 * Safe for a group that has no workspace yet: the memory library frees NULL
 * as nothing, and `adamw_state_destroy()` is NULL-safe.
 *
 * @param struct training_group *group
 *   The group whose workspace is freed.
 */
static void training_free_group_workspace(struct training_group *group) {
  // Free the children first, then set the pointers to NULL.
  allocator_free(group->gradient_sum);
  group->gradient_sum = NULL;
  allocator_free(group->gradient);
  group->gradient = NULL;
  allocator_free(group->best_parameters);
  group->best_parameters = NULL;
  adamw_state_destroy(group->state);
  group->state = NULL;
  group->has_gradient = 0;
  group->gradient_ready = 0;
}

/**
 * Tell whether a group index is inside the list of groups.
 *
 * @param const struct training *training
 *   The training.
 * @param int group_index
 *   The index to check, counted from 0.
 *
 * @return int
 *   1 when the index is in range, otherwise 0.
 */
static int training_group_index_is_valid(const struct training *training, int group_index) {
  if (group_index < 0) {
    return 0;
  }
  if ((size_t)group_index >= training->group_count) {
    return 0;
  }
  return 1;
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
    if (training->groups[i].has_gradient == 0) {
      return 0;
    }
  }
  return 1;
}

/**
 * Tell whether any group's gradient was made fresh and not added yet.
 *
 * @param const struct training *training
 *   The training.
 *
 * @return int
 *   1 when a gradient is waiting, otherwise 0.
 */
static int training_any_gradient_waiting(const struct training *training) {
  for (size_t i = 0; i < training->group_count; i++) {
    if (training->groups[i].gradient_ready != 0) {
      return 1;
    }
  }
  return 0;
}

/**
 * Allocate the workspace of one group: its sum, its gradient buffer, and its
 * AdamW state, all at their start values.
 *
 * @param struct training *training
 *   The training, whose settings give the learning rate and the weight decay.
 * @param struct training_group *group
 *   The group to allocate for.
 *
 * @return int
 *   0 on success, 1 when the memory is missing. On a failure, what this call
 *   allocated is freed and the group's workspace pointers are NULL, and
 *   `training_start()` logs the refusal.
 */
static int training_start_group(struct training *training, struct training_group *group) {
  // Allocate the sum, the gradient buffer and the best-parameters copy. The
  // first gradient of a batch sets the sum to zero. The copy is written on the
  // first better epoch, and read only after one has been counted.
  size_t value_count = (size_t)group->parameter_count;
  group->gradient_sum = allocator_allocate(value_count, sizeof(double));
  group->gradient = allocator_allocate(value_count, sizeof(double));
  group->best_parameters = allocator_allocate(value_count, sizeof(double));
  if (group->gradient_sum == NULL || group->gradient == NULL || group->best_parameters == NULL) {
    training_free_group_workspace(group);
    return 1;
  }
  training_zero_array(group->gradient, group->parameter_count);
  training_zero_array(group->best_parameters, group->parameter_count);

  // Allocate the AdamW state with the group's decay: the settings' value, or
  // 0 for a group that does not take the weight decay.
  double weight_decay = 0.0;
  if (group->use_weight_decay == 1) {
    weight_decay = training->settings.weight_decay;
  }
  group->state = adamw_state_create(group->parameter_count, training->settings.learning_rate, weight_decay);
  if (group->state == NULL) {
    training_free_group_workspace(group);
    return 1;
  }
  return 0;
}

/** {@inheritdoc} */
struct training *training_create(const struct training_settings *settings) {
  // Validate the settings: a comparison lets "not a number" through, so
  // isfinite() is asked first.
  if (settings == NULL) {
    training_log_refusal("no settings");
    return NULL;
  }
  if (!isfinite(settings->learning_rate) || settings->learning_rate <= 0.0) {
    training_log_refusal("learning rate is not finite or not positive");
    return NULL;
  }
  if (!isfinite(settings->weight_decay) || settings->weight_decay < 0.0) {
    training_log_refusal("weight decay is not finite or negative");
    return NULL;
  }
  if (settings->patience < 1) {
    training_log_refusal("patience below 1");
    return NULL;
  }
  if (settings->max_epochs < 1) {
    training_log_refusal("max epochs below 1");
    return NULL;
  }

  // Allocate the training object.
  struct training *training = allocator_allocate(1, sizeof(*training));
  if (training == NULL) {
    training_log_refusal("no memory");
    return NULL;
  }

  // Init the training: copy the settings, and no groups yet.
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
  return training;
}

/** {@inheritdoc} */
void training_destroy(struct training *training) {
  // Nothing to free for a NULL pointer.
  if (training == NULL) {
    return;
  }

  // Free the workspace of each group, then the group array, then the struct.
  for (size_t i = 0; i < training->group_count; i++) {
    training_free_group_workspace(&training->groups[i]);
  }
  allocator_free(training->groups);
  training->groups = NULL;
  allocator_free(training);
}

/**
 * Validate the arguments of `training_add()`, logging the reason of a refusal.
 *
 * @param struct training *training
 *   The training.
 * @param double *parameters
 *   The group's parameters.
 * @param int parameter_count
 *   The number of parameter values in the group.
 * @param int use_weight_decay
 *   The decay flag of the group.
 *
 * @return int
 *   0 when the arguments are valid, 1 when one is refused.
 */
static int training_check_add_arguments(struct training *training, double *parameters, int parameter_count, int use_weight_decay) {
  if (training == NULL) {
    return training_refuse("no training");
  }
  if (parameters == NULL) {
    return training_refuse("no parameters");
  }
  if (parameter_count <= 0) {
    return training_refuse("parameter count below 1");
  }
  if (use_weight_decay != 0 && use_weight_decay != 1) {
    return training_refuse("use_weight_decay is neither 0 nor 1");
  }
  if (training->is_started != 0) {
    return training_refuse("training already started");
  }
  return 0;
}

/** {@inheritdoc} */
int training_add(struct training *training, double *parameters, int parameter_count, int use_weight_decay) {
  // Validate the arguments: pointers, count, decay flag, and the start.
  if (training_check_add_arguments(training, parameters, parameter_count, use_weight_decay) != 0) {
    return 1;
  }

  // Refuse the same parameters twice, and a total past INT_MAX.
  size_t total = 0;
  for (size_t i = 0; i < training->group_count; i++) {
    if (training->groups[i].parameters == parameters) {
      return training_refuse("parameters added before");
    }
    total = total + (size_t)training->groups[i].parameter_count;
  }
  if (total > (size_t)INT_MAX - (size_t)parameter_count) {
    return training_refuse("total would pass INT_MAX");
  }

  // Grow the group array when it is full. The result goes into a new
  // variable first, so a failed resize keeps the old array. Doubling the
  // capacity cannot wrap: each group has at least one value and the total
  // fits into an int, so the list cannot get that long.
  if (training->group_count == training->group_capacity) {
    size_t new_capacity = 1;
    if (training->group_capacity != 0) {
      new_capacity = training->group_capacity * 2;
    }
    struct training_group *new_groups = allocator_resize(training->groups, new_capacity, sizeof(*new_groups));
    if (new_groups == NULL) {
      return training_refuse("no memory");
    }
    training->groups = new_groups;
    training->group_capacity = new_capacity;
  }

  // Append the descriptor, with no workspace yet.
  struct training_group *group = &training->groups[training->group_count];
  group->parameters = parameters;
  group->parameter_count = parameter_count;
  group->use_weight_decay = use_weight_decay;
  group->gradient_sum = NULL;
  group->gradient = NULL;
  group->best_parameters = NULL;
  group->state = NULL;
  group->has_gradient = 0;
  group->gradient_ready = 0;
  group->has_step_gradient = 0;
  training->group_count = training->group_count + 1;
  return 0;
}

/** {@inheritdoc} */
int training_start(struct training *training) {
  // Validate: the training, the start, and at least one group.
  if (training == NULL) {
    return training_refuse("no training");
  }
  if (training->is_started != 0) {
    return training_refuse("training already started");
  }
  if (training->group_count == 0) {
    return training_refuse("no groups");
  }

  // Allocate the workspace of every group, in the order added.
  for (size_t i = 0; i < training->group_count; i++) {
    if (training_start_group(training, &training->groups[i]) != 0) {
      // Free what this call allocated for the earlier groups; the groups
      // stay, and the training is not started, so the call may be retried.
      for (size_t j = 0; j < i; j++) {
        training_free_group_workspace(&training->groups[j]);
      }
      return training_refuse("no memory");
    }
  }
  training->is_started = 1;
  return 0;
}

/** {@inheritdoc} */
double *training_gradient(struct training *training, int group_index) {
  // Validate the training, the start, and the index.
  if (training == NULL) {
    training_log_refusal("no training");
    return NULL;
  }
  if (training->is_started == 0) {
    training_log_refusal("training not started");
    return NULL;
  }
  if (training_group_index_is_valid(training, group_index) == 0) {
    training_log_refusal("group index out of range");
    return NULL;
  }

  // Make the buffer fresh: the next add may consume it once.
  struct training_group *group = &training->groups[group_index];
  group->gradient_ready = 1;
  return group->gradient;
}

/** {@inheritdoc} */
int training_add_gradients(struct training *training, int group_index) {
  // Validate the training, the start, the index, and a fresh gradient.
  if (training == NULL) {
    return training_refuse("no training");
  }
  if (training->is_started == 0) {
    return training_refuse("training not started");
  }
  if (training_group_index_is_valid(training, group_index) == 0) {
    return training_refuse("group index out of range");
  }
  struct training_group *group = &training->groups[group_index];
  if (group->gradient_ready == 0) {
    return training_refuse("gradient not made fresh");
  }

  // The first gradient of a batch finds the last step's in the sum.
  if (group->has_gradient == 0) {
    training_zero_array(group->gradient_sum, group->parameter_count);
    group->has_step_gradient = 0;
  }

  // Add the gradient into the sum, in index order, and consume the buffer.
  for (int i = 0; i < group->parameter_count; i++) {
    group->gradient_sum[i] = group->gradient_sum[i] + group->gradient[i];
  }
  group->has_gradient = 1;
  group->gradient_ready = 0;
  return 0;
}

/** {@inheritdoc} */
int training_step(struct training *training, double divisor) {
  // Validate everything before any group is stepped, so a refusal changes
  // nothing.
  if (training == NULL) {
    return training_refuse("no training");
  }
  if (training->is_started == 0) {
    return training_refuse("training not started");
  }
  if (!isfinite(divisor) || divisor <= 0.0) {
    return training_refuse("divisor is not finite or not positive");
  }
  if (training_all_groups_have_gradient(training) == 0) {
    return training_refuse("a group has no gradient");
  }
  if (training_any_gradient_waiting(training) != 0) {
    return training_refuse("a gradient was made fresh and not added");
  }

  // Step the groups in the order added: divide the sum, and take the AdamW
  // step. Every gradient_ready flag is already 0: a fresh gradient would have
  // been refused above.
  for (size_t i = 0; i < training->group_count; i++) {
    struct training_group *group = &training->groups[i];
    for (int j = 0; j < group->parameter_count; j++) {
      group->gradient_sum[j] = group->gradient_sum[j] / divisor;
    }
    const int status = adamw_step(group->state, group->parameters, group->gradient_sum);
    if (status != 0) {
      return training_refuse("adamw_step() refused");
    }
    group->has_gradient = 0;
    group->has_step_gradient = 1;
  }
  return 0;
}

/** {@inheritdoc} */
const double *training_step_gradient(const struct training *training, int group_index) {
  // Validate the training, the start, the index, and a step of the group.
  if (training == NULL) {
    training_log_refusal("no training");
    return NULL;
  }
  if (training->is_started == 0) {
    training_log_refusal("training not started");
    return NULL;
  }
  if (training_group_index_is_valid(training, group_index) == 0) {
    training_log_refusal("group index out of range");
    return NULL;
  }
  const struct training_group *group = &training->groups[group_index];
  if (group->has_step_gradient == 0) {
    training_log_refusal("no step since the last gradient");
    return NULL;
  }
  return group->gradient_sum;
}

/**
 * Tell whether no epoch is left: the maximum number of epochs has been
 * counted, or `patience` epochs since the best loss have been counted.
 *
 * @param const struct training *training
 *   The training.
 *
 * @return int
 *   1 when no epoch is left, otherwise 0.
 */
static int training_epoch_limit_reached(const struct training *training) {
  if (training->epoch_count >= training->settings.max_epochs) {
    return 1;
  }
  if (training->epochs_since_best >= training->settings.patience) {
    return 1;
  }
  return 0;
}

/**
 * Copy one group's parameters from one array to another, bit for bit.
 *
 * @param struct training_group *group
 *   The group, whose parameter count sizes the copy.
 * @param const double *from
 *   The array to copy from, `parameter_count` values.
 * @param double *to
 *   The array to copy into, `parameter_count` values.
 */
static void training_copy_group_parameters(struct training_group *group, const double *from, double *to) {
  // Copy the whole array at once, so the bits come over unchanged.
  size_t byte_count = (size_t)group->parameter_count * sizeof(double);
  memcpy(to, from, byte_count);
}

/** {@inheritdoc} */
int training_goes_on(const struct training *training) {
  // A training that is not started, or is finished, does not go on.
  if (training == NULL) {
    return 0;
  }
  if (training->is_started == 0) {
    return 0;
  }
  if (training->is_finished != 0) {
    return 0;
  }
  if (training_epoch_limit_reached(training) != 0) {
    return 0;
  }
  return 1;
}

/** {@inheritdoc} */
int training_add_epoch(struct training *training, double loss) {
  // Validate the training, the start, the finish, and that an epoch is left.
  if (training == NULL) {
    return training_refuse("no training");
  }
  if (training->is_started == 0) {
    return training_refuse("training not started");
  }
  if (training->is_finished != 0) {
    return training_refuse("training already finished");
  }
  if (training_epoch_limit_reached(training) != 0) {
    return training_refuse("no epochs left");
  }

  // Count the epoch. The limit check above leaves room for both counts, so
  // neither can pass its limit here.
  training->epoch_count = training->epoch_count + 1;
  if (isfinite(loss) != 0 && loss < training->best_loss) {
    // A strictly better loss: snapshot every group's parameters, bit for
    // bit, and reset the count of epochs since the best.
    training->best_loss = loss;
    training->epochs_since_best = 0;
    training->has_best = 1;
    for (size_t i = 0; i < training->group_count; i++) {
      struct training_group *group = &training->groups[i];
      training_copy_group_parameters(group, group->parameters, group->best_parameters);
    }
    return 0;
  }
  // An equal, worse, not-a-number or infinite loss is not better: the
  // finiteness test keeps not-a-number and both infinities out, and the
  // best loss starts at +infinity, so an equal loss is out too; each one
  // counts against the patience.
  training->epochs_since_best = training->epochs_since_best + 1;
  return 0;
}

/** {@inheritdoc} */
int training_finish(struct training *training) {
  // Validate the training, the start, the finish, and that an epoch was best.
  if (training == NULL) {
    return training_refuse("no training");
  }
  if (training->is_started == 0) {
    return training_refuse("training not started");
  }
  if (training->is_finished != 0) {
    return training_refuse("training already finished");
  }
  if (training->has_best == 0) {
    return training_refuse("no best epoch");
  }

  // Restore every group's best parameters, bit for bit, then finish.
  for (size_t i = 0; i < training->group_count; i++) {
    struct training_group *group = &training->groups[i];
    training_copy_group_parameters(group, group->best_parameters, group->parameters);
  }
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
