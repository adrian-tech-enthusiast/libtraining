/**
 * @file allocation_unit_tests.h
 * @brief The tests of a training without memory, for the test program.
 */

#ifndef ALLOCATION_UNIT_TESTS_H
#define ALLOCATION_UNIT_TESTS_H

/**
 * Run the tests of missing memory: each request of the library fails in turn.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_allocation_unit_tests(void);

#endif // ALLOCATION_UNIT_TESTS_H
