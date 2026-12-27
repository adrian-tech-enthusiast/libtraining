/**
 * @file training_order_unit_tests.h
 * @brief The tests of the order of the calls, for the test program.
 */

#ifndef TRAINING_ORDER_UNIT_TESTS_H
#define TRAINING_ORDER_UNIT_TESTS_H

/**
 * Run the tests of the order of the calls: what is refused before the start, after
 * the finish, after a failed step, and between two steps.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_training_order_unit_tests(void);

#endif // TRAINING_ORDER_UNIT_TESTS_H
