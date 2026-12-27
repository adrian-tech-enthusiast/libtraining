/**
 * @file training_step_unit_tests.h
 * @brief The tests of the gradients and the step, for the test program.
 */

#ifndef TRAINING_STEP_UNIT_TESTS_H
#define TRAINING_STEP_UNIT_TESTS_H

/**
 * Run the tests of a running training: the gradients, the step and its results, and
 * the gradient of the last step.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_training_step_unit_tests(void);

#endif // TRAINING_STEP_UNIT_TESTS_H
