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
