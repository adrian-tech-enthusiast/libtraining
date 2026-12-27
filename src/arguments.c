/**
 * @file arguments.c
 * @brief Look at what a caller gives: the settings, the values of a group, and the divisor of
 *   a step.
 */

#include <math.h>
#include <stddef.h>
#include <adamw.h>
#include "arguments.h"
#include "refusal.h"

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
    return training_internal_answer_no("learning rate is not finite or not positive");
  }
  if (settings->learning_rate > ADAMW_LARGEST_LEARNING_RATE) {
    return training_internal_answer_no("learning rate is above ADAMW_LARGEST_LEARNING_RATE");
  }
  if (!is_finite_non_negative(settings->weight_decay)) {
    return training_internal_answer_no("weight decay is not finite or negative");
  }
  if (!training_decay_keeps_a_part(settings)) {
    return training_internal_answer_no("learning rate times weight decay is 1 or above");
  }
  return 1;
}

/** {@inheritdoc} */
int training_internal_settings_are_valid(const struct training_settings *settings) {
  if (settings == NULL) {
    return training_internal_answer_no("no settings");
  }
  if (!training_rates_are_valid(settings)) {
    return 0;
  }
  if (settings->patience < 1) {
    return training_internal_answer_no("patience below 1");
  }
  if (settings->max_epochs < 1) {
    return training_internal_answer_no("max epochs below 1");
  }
  return 1;
}

/** {@inheritdoc} */
int training_internal_group_values_are_valid(const double *parameters, int parameter_count, int use_weight_decay) {
  if (parameters == NULL) {
    return training_internal_answer_no("no parameters");
  }
  if (parameter_count <= 0) {
    return training_internal_answer_no("parameter count below 1");
  }
  if (use_weight_decay != 0 && use_weight_decay != 1) {
    return training_internal_answer_no("use_weight_decay is neither 0 nor 1");
  }
  return 1;
}

/** {@inheritdoc} */
int training_internal_divisor_is_valid(double divisor) {
  if (!is_finite_positive(divisor)) {
    return training_internal_answer_no("divisor is not finite or not positive");
  }
  return 1;
}
