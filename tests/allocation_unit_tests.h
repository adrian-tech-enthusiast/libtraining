#ifndef ALLOCATION_UNIT_TESTS_H
#define ALLOCATION_UNIT_TESTS_H

#include <allocator_counter.h>

/**
 * Runs each job that allocates, and lets each of its allocations fail in turn.
 *
 * A job passes when it asks for memory as often as expected, when it reports
 * each failure as its header says, and when no block is left.
 *
 * @param struct allocator_counter *counter
 *   The counter that the program has set as its allocator. It has no block now.
 *
 * @return int
 *   EXIT_SUCCESS when every test passed, otherwise EXIT_FAILURE.
 */
int run_allocation_unit_tests(struct allocator_counter *counter);

#endif // ALLOCATION_UNIT_TESTS_H
