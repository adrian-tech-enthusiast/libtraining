/**
 * @file training_setup_unit_tests.h
 * @brief The tests of the setup, for the test program.
 */

#ifndef TRAINING_SETUP_UNIT_TESTS_H
#define TRAINING_SETUP_UNIT_TESTS_H

/**
 * Run the tests of what comes before the first gradient: the settings, the groups,
 * the count of the parameters, and the start.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_training_setup_unit_tests(void);

#endif // TRAINING_SETUP_UNIT_TESTS_H
