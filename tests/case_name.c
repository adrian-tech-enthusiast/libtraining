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
 * @file case_name.c
 * @brief The names of checks that are made for several cases.
 */

#include <stdio.h>
#include "case_name.h"

/** {@inheritdoc} */
struct case_name case_name_with_part(const char *check, const char *name) {
  struct case_name case_name;
  (void)snprintf(case_name.text, sizeof(case_name.text), "%s: %s", check, name);
  return case_name;
}

/** {@inheritdoc} */
struct case_name case_name_with_number(const char *check, int number) {
  struct case_name case_name;
  (void)snprintf(case_name.text, sizeof(case_name.text), "%s %d", check, number);
  return case_name;
}

/** {@inheritdoc} */
struct case_name case_name_with_group(const char *check, int group_index) {
  struct case_name case_name;
  (void)snprintf(case_name.text, sizeof(case_name.text), "%s, the values of group %d", check, group_index);
  return case_name;
}
