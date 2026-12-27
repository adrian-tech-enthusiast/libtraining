#include <stddef.h>
#include <string.h>
#include <adamw.h>
#include <allocator.h>
#include "training_group.h"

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
 * Add an array to another one, value by value.
 *
 * @param double *sums
 *   The array that takes the sums.
 * @param const double *values
 *   The array to add.
 * @param int count
 *   How many values each of them holds.
 */
static void training_add_array(double *sums, const double *values, int count) {
  for (int i = 0; i < count; i++) {
    sums[i] = sums[i] + values[i];
  }
}

/**
 * Divide every value of an array.
 *
 * @param double *values
 *   The array to divide.
 * @param int count
 *   How many values it holds.
 * @param double divisor
 *   What each value is divided by.
 */
static void training_divide_array(double *values, int count, double divisor) {
  for (int i = 0; i < count; i++) {
    values[i] = values[i] / divisor;
  }
}

/**
 * Copy an array into another one, bit for bit.
 *
 * @param double *destination
 *   The array to copy into.
 * @param const double *values
 *   The array to copy.
 * @param int count
 *   How many values each of them holds.
 */
static void training_copy_array(double *destination, const double *values, int count) {
  size_t byte_count = (size_t)count * sizeof(double);
  memcpy(destination, values, byte_count);
}

/**
 * Allocate an array of zeros.
 *
 * @param int count
 *   How many values it holds, at least 1.
 *
 * @return double*
 *   The array, which `allocator_free()` frees, or NULL when the memory is
 *   missing.
 */
static double *training_allocate_zeros(int count) {
  double *values = allocator_allocate((size_t)count, sizeof(double));
  if (values == NULL) {
    return NULL;
  }
  training_zero_array(values, count);
  return values;
}

/** {@inheritdoc} */
void training_initialize_group(struct training_group *group, double *parameters, int parameter_count, int use_weight_decay) {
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
}

/**
 * Allocate the arrays of one group's workspace, all at zero.
 *
 * @param struct training_group *group
 *   The group.
 *
 * @return int
 *   0 on success, 1 when the memory is missing. The arrays that were allocated
 *   stay with the group then.
 */
static int training_allocate_group_arrays(struct training_group *group) {
  group->gradient_sum = training_allocate_zeros(group->parameter_count);
  group->gradient = training_allocate_zeros(group->parameter_count);
  group->best_parameters = training_allocate_zeros(group->parameter_count);
  if (group->gradient_sum == NULL || group->gradient == NULL || group->best_parameters == NULL) {
    return 1;
  }
  return 0;
}

/**
 * Create the AdamW state of one group, with the weight decay that the group
 * takes: the settings' value or 0.
 *
 * @param const struct training_group *group
 *   The group.
 * @param const struct training_settings *settings
 *   The settings of the training.
 *
 * @return struct adamw_state*
 *   The state, which `adamw_state_destroy()` frees, or NULL when the memory is
 *   missing.
 */
static struct adamw_state *training_create_group_state(const struct training_group *group, const struct training_settings *settings) {
  double weight_decay = 0.0;
  if (group->use_weight_decay != 0) {
    weight_decay = settings->weight_decay;
  }
  return adamw_state_create(group->parameter_count, settings->learning_rate, weight_decay);
}

/** {@inheritdoc} */
int training_allocate_group_workspace(struct training_group *group, const struct training_settings *settings) {
  if (training_allocate_group_arrays(group) != 0) {
    return 1;
  }
  group->state = training_create_group_state(group, settings);
  if (group->state == NULL) {
    return 1;
  }
  return 0;
}

/** {@inheritdoc} */
void training_free_group_workspace(struct training_group *group) {
  allocator_free(group->gradient_sum);
  group->gradient_sum = NULL;
  allocator_free(group->gradient);
  group->gradient = NULL;
  allocator_free(group->best_parameters);
  group->best_parameters = NULL;
  adamw_state_destroy(group->state);
  group->state = NULL;
}

/**
 * Begin a batch for one group: clear its sum, which still holds the gradient of
 * the last step.
 *
 * @param struct training_group *group
 *   The group.
 */
static void training_begin_group_batch(struct training_group *group) {
  training_zero_array(group->gradient_sum, group->parameter_count);
  group->has_step_gradient = 0;
}

/** {@inheritdoc} */
void training_add_group_gradient(struct training_group *group) {
  if (group->has_gradient == 0) {
    training_begin_group_batch(group);
  }
  training_add_array(group->gradient_sum, group->gradient, group->parameter_count);
  group->has_gradient = 1;
  group->gradient_ready = 0;
}

/** {@inheritdoc} */
int training_step_group(struct training_group *group, double divisor) {
  training_divide_array(group->gradient_sum, group->parameter_count, divisor);
  if (adamw_step(group->state, group->parameters, group->gradient_sum) != 0) {
    return 1;
  }
  group->has_gradient = 0;
  group->has_step_gradient = 1;
  return 0;
}

/** {@inheritdoc} */
void training_save_group_parameters(struct training_group *group) {
  training_copy_array(group->best_parameters, group->parameters, group->parameter_count);
}

/** {@inheritdoc} */
void training_restore_group_parameters(struct training_group *group) {
  training_copy_array(group->parameters, group->best_parameters, group->parameter_count);
}
