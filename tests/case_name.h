/*
  +----------------------------------------------------------------------+
  | Copyright 2026 Adrián Morelos                                        |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file case_name.h
 * @brief The names of checks that are made for several cases, so that each line says which
 *   case it was.
 */

#ifndef CASE_NAME_H
#define CASE_NAME_H

/**
 * The room for a name. One that is cut shows it in its line.
 */
#define CASE_NAME_SIZE 200

/**
 * The name of a check.
 */
struct case_name {

  /**
   * The name.
   *
   * @var char text[CASE_NAME_SIZE].
   */
  char text[CASE_NAME_SIZE];
};

/**
 * Name a check and the case that it is made for.
 *
 * @param const char *check
 *   What is checked.
 * @param const char *name
 *   The case.
 *
 * @return struct case_name
 *   Both, such as "the best parameters come back: a divisor of 0".
 */
struct case_name case_name_with_part(const char *check, const char *name);

/**
 * Name a check whose case is a number.
 *
 * @param const char *check
 *   What is checked, with the word for the number at its end.
 * @param int number
 *   The number.
 *
 * @return struct case_name
 *   Both, such as "a step while a gradient waits in group 1".
 */
struct case_name case_name_with_number(const char *check, int number);

/**
 * Name a check of the values of one group.
 *
 * @param const char *check
 *   What is checked.
 * @param int group_index
 *   The group, counted from 0.
 *
 * @return struct case_name
 *   Both, such as "the last epoch is the best, the values of group 2".
 */
struct case_name case_name_with_group(const char *check, int group_index);

#endif // CASE_NAME_H
