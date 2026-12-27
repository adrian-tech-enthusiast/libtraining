/**
 * @file arguments.h
 * @brief Tell whether the values that a caller gives are right, each call on its own. Whether
 *   the call comes at the right time is a question for state.h.
 */

#ifndef ARGUMENTS_H
#define ARGUMENTS_H

#include "../include/training.h"

/**
 * Tell whether a training can be created with these settings, and log why not.
 *
 * @param const struct training_settings *settings
 *   The settings; NULL is refused.
 *
 * @return int
 *   1 when they are valid, otherwise 0.
 */
int training_internal_settings_are_valid(const struct training_settings *settings);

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
int training_internal_group_values_are_valid(const double *parameters, int parameter_count, int use_weight_decay);

/**
 * Tell whether `training_step()` can divide by a number, and log why not.
 *
 * @param double divisor
 *   The number.
 *
 * @return int
 *   1 when it can, otherwise 0.
 */
int training_internal_divisor_is_valid(double divisor);

#endif // ARGUMENTS_H
