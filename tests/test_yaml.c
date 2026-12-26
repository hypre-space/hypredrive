/******************************************************************************
 * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifndef _MSC_VER
#include <unistd.h>
#endif
#include "internal/containers.h"
#include "internal/error.h"
#include "internal/field.h"
#include "internal/yaml.h"
#include "test_helpers.h"

static char *
yaml_test_dir(char *buf, size_t size, const char *name)
{
   test_scratch_path(buf, size, name);
   ASSERT_EQ(mkdir(buf, 0775), 0);
   return buf;
}

static void
yaml_write_file(const char *dir, const char *name, const char *content)
{
   char path[512];
   if (dir) snprintf(path, sizeof(path), "%s/%s", dir, name);
   else test_scratch_path(path, sizeof(path), name);
   FILE *fp = fopen(path, "w");
   ASSERT_NOT_NULL(fp);
   fputs(content, fp);
   fclose(fp);
}

static YAMLnode *
yaml_find_by_key(YAMLnode *node, const char *key)
{
   if (!strcmp(node->key, key)) return node;
   YAML_NODE_ITERATE(node, child)
   {
      YAMLnode *found = yaml_find_by_key(child, key);
      if (found) return found;
   }
   return NULL;
}

static char *
yaml_child_val(YAMLnode *parent, const char *key)
{
   YAMLnode *child = hypredrv_YAMLnodeFindChildByKey(parent, key);
   return child ? child->val : NULL;
}

static void
test_YAML_node_and_tree_basics(void)
{
   /* Basic node/tree creation, case handling, quote stripping, and lookups */
   YAMLnode *quoted = hypredrv_YAMLnodeCreate("solver", "\"HeLLo\"", 0);
   ASSERT_NOT_NULL(quoted);
   ASSERT_STREQ(quoted->key, "solver");
   ASSERT_STREQ(quoted->val, "hello");
   hypredrv_YAMLnodeDestroy(quoted);

   const char *preserve_keys[] = {"foo_name", "output_prefix", "output_dir"};
   for (size_t i = 0; i < sizeof(preserve_keys) / sizeof(preserve_keys[0]); i++)
   {
      YAMLtree *t = hypredrv_YAMLtreeCreate(2);
      YAMLnode *n = hypredrv_YAMLnodeCreate(preserve_keys[i], "\"AbC\"", 0);
      ASSERT_STREQ(n->val, "AbC");
      hypredrv_YAMLnodeAddChild(t->root, n);
      char option[32];
      snprintf(option, sizeof(option), "--%s", preserve_keys[i]);
      char *argv[] = {option, "Mixed/Case"};
      hypredrv_YAMLtreeUpdate(2, argv, t);
      ASSERT_STREQ(n->val, "Mixed/Case");
      hypredrv_YAMLtreeDestroy(&t);
   }

   YAMLtree *tree = hypredrv_YAMLtreeCreate(10);
   ASSERT_NOT_NULL(tree);
   ASSERT_NOT_NULL(tree->root);
   hypredrv_YAMLnodeAddChild(tree->root, hypredrv_YAMLnodeCreate("child1", "value1", 1));
   hypredrv_YAMLnodeAddChild(tree->root, hypredrv_YAMLnodeCreate("child2", "value2", 1));

   ASSERT_NOT_NULL(yaml_find_by_key(tree->root, "child1"));
   ASSERT_NULL(yaml_find_by_key(tree->root, "nonexistent"));
   ASSERT_STREQ(hypredrv_YAMLnodeFindChildByKey(tree->root, "child2")->key, "child2");
   ASSERT_NULL(hypredrv_YAMLnodeFindChildByKey(tree->root, "nonexistent"));
   ASSERT_STREQ(yaml_child_val(tree->root, "child1"), "value1");
   ASSERT_NULL(yaml_child_val(tree->root, "nonexistent"));
   hypredrv_YAMLtreeDestroy(&tree);
   ASSERT_NULL(tree);

   /* Null-safe APIs */
   hypredrv_YAMLnodeDestroy(NULL);
   hypredrv_ErrorStateReset();
   hypredrv_YAMLnodeValidate(NULL);
   hypredrv_YAMLnodePrint(NULL, YAML_PRINT_MODE_ANY);
   hypredrv_YAMLtreePrint(NULL, YAML_PRINT_MODE_ANY);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_YAML_TREE_NULL);
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeValidate(NULL);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_YAML_TREE_NULL);
   hypredrv_ErrorStateReset();
}

static void
test_YAMLtreeBuild_structures_and_indents(void)
{
   /* Preserves caller buffer, handles deep nesting, siblings, and key/val distinction */
   const char *src  = "solver:\n  gmres:\n    max_iter: 10\n"
                      "coarsest_level:\n  ilu:\n    type: bj-ilut\n    droptol: 1e-4\n"
                      "key1: val1\nkey2: val2\nkey3: val3\n";
   char       *buf  = strdup(src);
   YAMLtree   *tree = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeBuild(2, buf, &tree);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_STREQ(buf, src);
   YAMLnode *coarsest = hypredrv_YAMLnodeFindChildByKey(tree->root, "coarsest_level");
   ASSERT_NOT_NULL(coarsest);
   ASSERT_STREQ(coarsest->val, "");
   YAMLnode *ilu = hypredrv_YAMLnodeFindChildByKey(coarsest, "ilu");
   ASSERT_NOT_NULL(ilu);
   ASSERT_STREQ(ilu->val, "");
   ASSERT_STREQ(yaml_child_val(ilu, "type"), "bj-ilut");
   ASSERT_STREQ(yaml_child_val(ilu, "droptol"), "1e-4");
   YAMLnode *k1 = hypredrv_YAMLnodeFindChildByKey(tree->root, "key1");
   YAMLnode *k2 = hypredrv_YAMLnodeFindChildByKey(tree->root, "key2");
   YAMLnode *k3 = hypredrv_YAMLnodeFindChildByKey(tree->root, "key3");
   ASSERT_TRUE(k1 && k2 && k3 && k1->next == k2 && k2->next == k3 && k3->next == NULL);
   free(buf);
   hypredrv_YAMLtreeDestroy(&tree);

   /* 3-space & 4-space indentation + blank lines & comments */
   const char *valid_indents[] = {
      "key:\n   child: value\n",
      "key:\n    child: value\n",
      "\n  \n# c\n   \nkey:\n  child: value\n",
   };
   for (size_t i = 0; i < sizeof(valid_indents) / sizeof(valid_indents[0]); i++)
   {
      hypredrv_ErrorStateReset();
      hypredrv_YAMLtreeBuild(0, valid_indents[i], &tree);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      YAMLnode *k = hypredrv_YAMLnodeFindChildByKey(tree->root, "key");
      ASSERT_NOT_NULL(k);
      ASSERT_STREQ(yaml_child_val(k, "child"), "value");
      hypredrv_YAMLtreeDestroy(&tree);
   }

   /* Many keys exercise token reserve growth */
   char   many[2048];
   char  *p    = many;
   size_t left = sizeof(many);
   for (int i = 0; i < 40; i++)
   {
      int w = snprintf(p, left, "k%02d: %d\n", i, i);
      ASSERT_TRUE(w > 0 && (size_t)w < left);
      p += w;
      left -= (size_t)w;
   }
   hypredrv_YAMLtreeBuild(2, many, &tree);
   ASSERT_NOT_NULL(hypredrv_YAMLnodeFindChildByKey(tree->root, "k00"));
   hypredrv_YAMLtreeDestroy(&tree);

   /* Block sequences (mapping items, scalar items, bare minus) */
   const char *seq_yaml = "preconditioner:\n"
                          "  amg:\n"
                          "    - print_level: 1\n"
                          "      coarsening:\n"
                          "        type: HMIS\n"
                          "    - print_level: 2\n"
                          "      coarsening:\n"
                          "        type: PMIS\n"
                          "list:\n"
                          "  -\n"
                          "  - one\n"
                          "  - tag: a\n"
                          "  - tag: b\n";
   hypredrv_YAMLtreeBuild(2, seq_yaml, &tree);
   YAMLnode *amg = hypredrv_YAMLnodeFindChildByKey(
      hypredrv_YAMLnodeFindChildByKey(tree->root, "preconditioner"), "amg");
   ASSERT_NOT_NULL(amg);
   ASSERT_STREQ(amg->children->key, "-");
   ASSERT_STREQ(yaml_child_val(
                   hypredrv_YAMLnodeFindChildByKey(amg->children, "coarsening"), "type"),
                "hmis");
   ASSERT_STREQ(
      yaml_child_val(hypredrv_YAMLnodeFindChildByKey(amg->children->next, "coarsening"),
                     "type"),
      "pmis");
   hypredrv_YAMLtreeDestroy(&tree);

   /* Flow mappings (valid + malformed) */
   const char *flow_yaml =
      "root: { first: one, nested: { second: two }, values: [1, 2], "
      "quoted: \"Comma,Colon:Value\", display_name: MixedCase, } # trailing comment\n"
      "list:\n"
      "  - { tag: a, options: { mode: Fast } }\n"
      "  - wrapper: { inner: Yes }\n";
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeBuild(2, flow_yaml, &tree);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   YAMLnode *root = hypredrv_YAMLnodeFindChildByKey(tree->root, "root");
   ASSERT_STREQ(yaml_child_val(root, "first"), "one");
   ASSERT_STREQ(yaml_child_val(root, "values"), "[1, 2]");
   ASSERT_STREQ(yaml_child_val(root, "quoted"), "comma,colon:value");
   ASSERT_STREQ(yaml_child_val(root, "display_name"), "MixedCase");
   ASSERT_STREQ(yaml_child_val(hypredrv_YAMLnodeFindChildByKey(root, "nested"), "second"),
                "two");
   YAMLnode *dash = hypredrv_YAMLnodeFindChildByKey(tree->root, "list")->children;
   ASSERT_STREQ(yaml_child_val(hypredrv_YAMLnodeFindChildByKey(dash, "options"), "mode"),
                "fast");
   ASSERT_STREQ(
      yaml_child_val(hypredrv_YAMLnodeFindChildByKey(dash->next, "wrapper"), "inner"),
      "yes");
   hypredrv_YAMLtreeDestroy(&tree);

   const char *bad_flow[] = {
      "root: { first }\n",
      "root: { first: [1, 2 }\n",
      "root: { first: value } trailing\n",
      "root: { first: \"unterminated }\n",
   };
   for (size_t i = 0; i < sizeof(bad_flow) / sizeof(bad_flow[0]); i++)
   {
      hypredrv_ErrorStateReset();
      hypredrv_YAMLtreeBuild(2, bad_flow[i], &tree);
      ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL) != 0);
      hypredrv_YAMLtreeDestroy(&tree);
   }

   /* Build errors: scalar with children, invalid indent, invalid divisor, tab indent */
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeBuild(2, "f_relaxation: amg\n  coarsening:\n    type: pmis\n", &tree);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_UNEXPECTED_VAL) != 0);
   ASSERT_EQ(hypredrv_YAMLnodeFindChildByKey(tree->root, "f_relaxation")->valid,
             YAML_NODE_UNEXPECTED_VAL);
   hypredrv_YAMLtreeDestroy(&tree);

   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeBuild(0, "key:\ninvalid_indent: value\n", &tree);
   hypredrv_YAMLtreeValidate(tree);
   hypredrv_YAMLtreeDestroy(&tree);

   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeBuild(2, "root:\n   child: value\n", &tree);
   hypredrv_YAMLtreeValidate(tree);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_YAML_INVALID_INDENT) != 0);
   hypredrv_YAMLtreeDestroy(&tree);

   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeBuild(2, "not_a_key_without_colon\n", &tree);
   hypredrv_YAMLtreeValidate(tree);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_YAMLtreeDestroy(&tree);

   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeBuild(8, "\tkey: value\n", &tree);
   ASSERT_NULL(tree);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_ErrorStateReset();
}

static char *
yaml_read_text(const char *dir, const char *name, int *base_indent)
{
   size_t len   = 0;
   char  *text  = NULL;
   *base_indent = -1;
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtextRead(dir, name, 0, base_indent, &len, &text);
   return text;
}

static void
test_YAML_comments_respect_quotes(void)
{
   /* '#' starts a comment only after whitespace and outside quoted scalars */
   const char *src  = "linear_system:\n"
                      "  matrix_filename: \"/data/run#3/A\" # trailing comment\n"
                      "  rhs_filename: /data/b#1/b\n"
                      "  dirname: 'q # kept'   # dropped\n"
                      "  precmat_filename: 'it''s # kept' # dropped\n"
                      "  xref_filename:\"/data/no#space\" # dropped\n"
                      "  sol_filename: don't # dropped\n"
                      "  x0_filename: \"esc\\\"#kept\" # dropped\n";
   YAMLtree   *tree = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeBuild(2, src, &tree);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   YAMLnode *ls = hypredrv_YAMLnodeFindChildByKey(tree->root, "linear_system");
   ASSERT_NOT_NULL(ls);
   ASSERT_STREQ(yaml_child_val(ls, "matrix_filename"), "/data/run#3/A");
   ASSERT_STREQ(yaml_child_val(ls, "rhs_filename"), "/data/b#1/b");
   ASSERT_STREQ(yaml_child_val(ls, "dirname"), "q # kept");
   ASSERT_STREQ(yaml_child_val(ls, "precmat_filename"), "it's # kept");
   ASSERT_STREQ(yaml_child_val(ls, "xref_filename"), "/data/no#space");
   ASSERT_STREQ(yaml_child_val(ls, "sol_filename"), "don't");
   ASSERT_STREQ(yaml_child_val(ls, "x0_filename"), "esc\"#kept");
   hypredrv_YAMLtreeDestroy(&tree);

   /* Same through the file reader, which strips comments before the tree is built */
   char dir[256];
   int  base = -1;
   yaml_test_dir(dir, sizeof(dir), "hypredrv_test_yaml_hash");
   yaml_write_file(dir, "hash.yml", src);
   char *text = yaml_read_text(dir, "hash.yml", &base);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(text);
   ASSERT_NOT_NULL(strstr(text, "\"/data/run#3/A\""));
   ASSERT_NULL(strstr(text, "trailing comment"));
   ASSERT_NULL(strstr(text, "dropped"));
   free(text);
   hypredrv_ErrorStateReset();
}

static void
test_YAML_long_lines(void)
{
   /* Lines longer than the initial read buffer are read whole, not split */
   enum
   {
      VAL_LEN = 3000
   };
   char *val = (char *)malloc(VAL_LEN + 1);
   ASSERT_NOT_NULL(val);
   for (int i = 0; i < VAL_LEN; i++) val[i] = (i % 100 == 99) ? '/' : 'd';
   memcpy(val + 1500, "x:y", 3); /* a ':' in the tail must not start a new key */
   val[VAL_LEN] = '\0';

   size_t size    = 2 * VAL_LEN;
   char  *content = (char *)malloc(size);
   ASSERT_NOT_NULL(content);
   snprintf(content, size, "linear_system:\n  matrix_filename: %s\n  rhs_mode: ones\n",
            val);
   char dir[256];
   int  base = -1;
   yaml_test_dir(dir, sizeof(dir), "hypredrv_test_yaml_long");
   yaml_write_file(dir, "long.yml", content);
   char *text = yaml_read_text(dir, "long.yml", &base);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(text);

   YAMLtree *tree = NULL;
   hypredrv_YAMLtreeBuild(base, text, &tree);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   YAMLnode *ls = hypredrv_YAMLnodeFindChildByKey(tree->root, "linear_system");
   ASSERT_NOT_NULL(ls);
   ASSERT_STREQ(yaml_child_val(ls, "matrix_filename"), val);
   ASSERT_STREQ(yaml_child_val(ls, "rhs_mode"), "ones");
   size_t nkeys = 0;
   YAML_NODE_ITERATE(tree->root, child) nkeys++;
   ASSERT_EQ(nkeys, 1);
   hypredrv_YAMLtreeDestroy(&tree);
   free(text);
   free(content);
   free(val);
   hypredrv_ErrorStateReset();
}

/* Reads content from a file, builds the tree and returns the AMG level list node */
static YAMLnode *
yaml_amg_levels(const char *dir, const char *content, YAMLtree **tree)
{
   int base = -1;
   yaml_write_file(dir, "levels.yml", content);
   char *text = yaml_read_text(dir, "levels.yml", &base);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(text);
   ASSERT_EQ(base, 4);
   *tree = NULL;
   hypredrv_YAMLtreeBuild(base, text, tree);
   free(text);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   YAMLnode *precon = hypredrv_YAMLnodeFindChildByKey((*tree)->root, "preconditioner");
   ASSERT_NOT_NULL(precon);
   YAMLnode *amg = hypredrv_YAMLnodeFindChildByKey(precon, "amg");
   ASSERT_NOT_NULL(amg);
   return amg;
}

static void
test_YAML_compact_sequence_items_with_wide_indent(void)
{
   /* With 4-space indentation, "- key:" puts the item's keys at dash + 2. Entries nested
    * under them may be a whole number of steps from the keys, or on the absolute grid. */
   const char *layouts[] = {
      /* keys of the item at column 10, their children at 14 */
      "preconditioner:\n"
      "    amg:\n"
      "        - coarsening:\n"
      "              strong_th: 0.25\n"
      "          relaxation:\n"
      "              down_sweeps: 1\n"
      "        - coarsening:\n"
      "              strong_th: 0.5\n",
      /* children on the absolute 4-column grid (16), as accepted before */
      "preconditioner:\n"
      "    amg:\n"
      "        - coarsening:\n"
      "                strong_th: 0.25\n"
      "          relaxation:\n"
      "                down_sweeps: 1\n"
      "        - coarsening:\n"
      "                strong_th: 0.5\n",
      /* block form */
      "preconditioner:\n"
      "    amg:\n"
      "        -\n"
      "            coarsening:\n"
      "                strong_th: 0.25\n"
      "            relaxation:\n"
      "                down_sweeps: 1\n"
      "        -\n"
      "            coarsening:\n"
      "                strong_th: 0.5\n",
   };
   char dir[256];
   yaml_test_dir(dir, sizeof(dir), "hypredrv_test_yaml_compact");
   for (size_t i = 0; i < sizeof(layouts) / sizeof(layouts[0]); i++)
   {
      YAMLtree *tree  = NULL;
      YAMLnode *amg   = yaml_amg_levels(dir, layouts[i], &tree);
      YAMLnode *item1 = amg->children;
      ASSERT_NOT_NULL(item1);
      ASSERT_STREQ(item1->key, "-");
      YAMLnode *coarsening = hypredrv_YAMLnodeFindChildByKey(item1, "coarsening");
      YAMLnode *relaxation = hypredrv_YAMLnodeFindChildByKey(item1, "relaxation");
      ASSERT_NOT_NULL(coarsening);
      ASSERT_NOT_NULL(relaxation);
      ASSERT_STREQ(yaml_child_val(coarsening, "strong_th"), "0.25");
      ASSERT_STREQ(yaml_child_val(relaxation, "down_sweeps"), "1");
      ASSERT_TRUE(coarsening->valid != YAML_NODE_INVALID_INDENT);
      ASSERT_TRUE(relaxation->valid != YAML_NODE_INVALID_INDENT);
      YAMLnode *item2 = item1->next;
      ASSERT_NOT_NULL(item2);
      ASSERT_STREQ(item2->key, "-");
      ASSERT_STREQ(yaml_child_val(hypredrv_YAMLnodeFindChildByKey(item2, "coarsening"),
                                  "strong_th"),
                   "0.5");
      ASSERT_NULL(item2->next);
      hypredrv_YAMLtreeDestroy(&tree);
   }

   /* Nested compact items, and extra spaces after the dash */
   YAMLtree   *tree   = NULL;
   const char *nested = "preconditioner:\n"
                        "    amg:\n"
                        "        -   coarsening:\n"
                        "                strong_th: 0.25\n"
                        "            relaxation:\n"
                        "                - down_sweeps: 1\n"
                        "                  up_sweeps: 2\n";
   YAMLnode   *amg    = yaml_amg_levels(dir, nested, &tree);
   YAMLnode   *relax  = hypredrv_YAMLnodeFindChildByKey(amg->children, "relaxation");
   ASSERT_NOT_NULL(relax);
   ASSERT_STREQ(
      yaml_child_val(hypredrv_YAMLnodeFindChildByKey(amg->children, "coarsening"),
                     "strong_th"),
      "0.25");
   ASSERT_STREQ(relax->children->key, "-");
   ASSERT_STREQ(yaml_child_val(relax->children, "down_sweeps"), "1");
   ASSERT_STREQ(yaml_child_val(relax->children, "up_sweeps"), "2");
   hypredrv_YAMLtreeDestroy(&tree);

   /* Columns that fit neither layout are still rejected, with a hint about the form */
   const char *bad[] = {
      "preconditioner:\n    amg:\n        - coarsening:\n             strong_th: 0.25\n",
      "preconditioner:\n    amg:\n        - coarsening:\n            strong_th: 0.25\n"
      "         relaxation:\n",
   };
   for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++)
   {
      int base = -1;
      yaml_write_file(dir, "bad_levels.yml", bad[i]);
      char *text = yaml_read_text(dir, "bad_levels.yml", &base);
      ASSERT_NULL(text);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet() & ERROR_YAML_INCONSISTENT_INDENT,
                    ERROR_YAML_INCONSISTENT_INDENT);
   }
   hypredrv_ErrorStateReset();
}

static void
test_YAMLtreePrint_and_validate_modes(void)
{
   YAMLtree *tree    = hypredrv_YAMLtreeCreate(2);
   tree->root->valid = YAML_NODE_VALID;
   static const struct
   {
      const char  *key;
      YAMLvalidity v;
   } states[] = {
      {"v1", YAML_NODE_VALID},           {"i1", YAML_NODE_INVALID_INDENT},
      {"d1", YAML_NODE_INVALID_DIVISOR}, {"k1", YAML_NODE_INVALID_KEY},
      {"val1", YAML_NODE_INVALID_VAL},   {"u1", YAML_NODE_UNEXPECTED_VAL},
      {"def1", YAML_NODE_UNKNOWN},
   };
   for (size_t i = 0; i < sizeof(states) / sizeof(states[0]); i++)
   {
      YAMLnode *n = hypredrv_YAMLnodeCreate(states[i].key, "x", 1);
      n->valid    = states[i].v;
      hypredrv_YAMLnodeAddChild(tree->root, n);
   }
   hypredrv_YAMLtreePrint(tree, YAML_PRINT_MODE_NO_CHECKING);
   hypredrv_YAMLtreePrint(tree, YAML_PRINT_MODE_ONLY_VALID);
   hypredrv_YAMLtreePrint(tree, YAML_PRINT_MODE_ANY);
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeValidate(tree);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_YAMLtreeDestroy(&tree);

   /* Sequence print variants: scalar-only dash + inline child with nested child & sibling
    */
   tree             = hypredrv_YAMLtreeCreate(2);
   YAMLnode *dash_s = hypredrv_YAMLnodeCreate("-", "hello", 1);
   YAMLnode *dash_m = hypredrv_YAMLnodeCreate("-", "", 1);
   YAMLnode *kid    = hypredrv_YAMLnodeCreate("tag", "value", 2);
   YAMLnode *grand  = hypredrv_YAMLnodeCreate("g", "1", 3);
   YAMLnode *sib    = hypredrv_YAMLnodeCreate("sib", "2", 2);
   hypredrv_YAMLnodeAddChild(kid, grand);
   hypredrv_YAMLnodeAddChild(dash_m, kid);
   kid->next = sib;
   hypredrv_YAMLnodeAddChild(tree->root, dash_s);
   hypredrv_YAMLnodeAddChild(tree->root, dash_m);
   hypredrv_YAMLnodePrint(tree->root, YAML_PRINT_MODE_NO_CHECKING);
   hypredrv_YAMLtreeDestroy(&tree);
   hypredrv_ErrorStateReset();
}

static void
test_YAMLtextRead_parsing_and_error_guards(void)
{
   char   tmpdir[256];
   int    base_indent = -1;
   size_t len         = 0;
   char  *text        = NULL;

   /* Valid scalar include, comments, blanks, inline hash, orphan line, append to prebuf
    */
   yaml_test_dir(tmpdir, sizeof(tmpdir), "hypredrv_test_yaml_read");
   yaml_write_file(tmpdir, "child.yml", "solver: pcg\n");
   yaml_write_file(
      tmpdir, "main.yml",
      "# top comment\n\norphan_without_colon\nkey: val # inline\ninclude: child.yml\n");
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtextRead(tmpdir, "main.yml", 0, &base_indent, &len, &text);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(text);
   ASSERT_NOT_NULL(strstr(text, "solver"));
   ASSERT_NOT_NULL(strstr(text, "key:"));
   free(text);

   yaml_write_file(tmpdir, "more.yml", "  child: 2\n");
   char  *prebuf = (char *)malloc(4096);
   size_t prelen = (size_t)snprintf(prebuf, 4096, "root: 1\n");
   base_indent   = -1;
   len           = prelen;
   text          = prebuf;
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtextRead(tmpdir, "more.yml", 0, &base_indent, &len, &text);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_TRUE(len > prelen && strstr(text, "root: 1") != NULL);
   free(text);

   /* Space-only and indented comment lines are skipped before any indentation check */
   yaml_write_file(tmpdir, "spaces.yml",
                   "a:\n   \n  b: 1\n        # deep comment\n   \n  c: 2\n");
   base_indent = -1;
   len         = 0;
   text        = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtextRead(tmpdir, "spaces.yml", 0, &base_indent, &len, &text);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(base_indent, 2);
   ASSERT_NOT_NULL(text);
   ASSERT_NOT_NULL(strstr(text, "c: 2"));
   free(text);

   /* Nested includes keep the indentation of every include line on the way down */
   yaml_write_file(tmpdir, "nest_a.yml", "a:\n  include: nest_b.yml\nz: 0\n");
   yaml_write_file(tmpdir, "nest_b.yml", "b:\n  include: nest_c.yml\n");
   yaml_write_file(tmpdir, "nest_c.yml", "c: 1\nd: 2\n");
   base_indent = -1;
   len         = 0;
   text        = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtextRead(tmpdir, "nest_a.yml", 0, &base_indent, &len, &text);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(text);
   {
      YAMLtree *tree = NULL;
      hypredrv_YAMLtreeBuild(base_indent, text, &tree);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      YAMLnode *b = hypredrv_YAMLnodeFindChildByKey(
         hypredrv_YAMLnodeFindChildByKey(tree->root, "a"), "b");
      ASSERT_NOT_NULL(b);
      ASSERT_NOT_NULL(yaml_child_val(b, "c"));
      ASSERT_STREQ(yaml_child_val(b, "c"), "1");
      ASSERT_STREQ(yaml_child_val(b, "d"), "2");
      ASSERT_STREQ(yaml_child_val(tree->root, "z"), "0");
      hypredrv_YAMLtreeDestroy(&tree);
   }
   free(text);

   /* Include inside a 4-space compact sequence item preserves the item's key column */
   yaml_write_file(tmpdir, "compact_inc_main.yml",
                   "preconditioner:\n"
                   "    amg:\n"
                   "        - coarsening:\n"
                   "              strong_th: 0.25\n"
                   "          include: compact_inc_relax.yml\n");
   yaml_write_file(tmpdir, "compact_inc_relax.yml",
                   "relaxation:\n"
                   "    down_sweeps: 1\n");
   base_indent = -1;
   len         = 0;
   text        = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtextRead(tmpdir, "compact_inc_main.yml", 0, &base_indent, &len, &text);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_EQ(base_indent, 4);
   ASSERT_NOT_NULL(text);
   {
      YAMLtree *tree = NULL;
      hypredrv_YAMLtreeBuild(base_indent, text, &tree);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      YAMLnode *amg = hypredrv_YAMLnodeFindChildByKey(
         hypredrv_YAMLnodeFindChildByKey(tree->root, "preconditioner"), "amg");
      ASSERT_NOT_NULL(amg);
      ASSERT_NOT_NULL(amg->children);
      YAMLnode *relax = hypredrv_YAMLnodeFindChildByKey(amg->children, "relaxation");
      ASSERT_NOT_NULL(relax);
      ASSERT_STREQ(yaml_child_val(relax, "down_sweeps"), "1");
      hypredrv_YAMLtreeDestroy(&tree);
   }
   free(text);

   /* Reader-time indent & tab errors */
   static const struct
   {
      const char      *content;
      hypredrv_error_t err;
   } indent_cases[] = {
      {"k: v\n\tchild: value\n", ERROR_YAML_MIXED_INDENT},
      {"k: v\n v: x\n", ERROR_YAML_INVALID_BASE_INDENT},
      {"k: v\n  x: 1\n   y: 2\n", ERROR_YAML_INCONSISTENT_INDENT},
      {"k: v\n  x: 1\n            y: 2\n", ERROR_YAML_INVALID_INDENT_JUMP},
   };
   for (size_t i = 0; i < sizeof(indent_cases) / sizeof(indent_cases[0]); i++)
   {
      yaml_write_file(tmpdir, "bad.yml", indent_cases[i].content);
      base_indent = -1;
      len         = 0;
      text        = NULL;
      hypredrv_ErrorStateReset();
      hypredrv_YAMLtextRead(tmpdir, "bad.yml", 0, &base_indent, &len, &text);
      ASSERT_EQ_U32(hypredrv_ErrorCodeGet() & indent_cases[i].err, indent_cases[i].err);
      ASSERT_NULL(text);
   }

   /* Bad root dir + missing file + unreadable file (fopen failure) */
   base_indent = -1;
   len         = 0;
   text        = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtextRead("/nonexistent_hypredrv_root_42", "any.yml", 0, &base_indent,
                         &len, &text);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND) != 0);
   ASSERT_NULL(text);
#ifdef _WIN32
   char missing[PATH_MAX];
   test_scratch_path(missing, sizeof(missing), "unreadable-parent/missing.yml");
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtextRead(NULL, missing, 0, &base_indent, &len, &text);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND) != 0);
#else
   if (geteuid() != 0)
   {
      char locked[300];
      snprintf(locked, sizeof(locked), "%s/locked.yml", tmpdir);
      yaml_write_file(tmpdir, "locked.yml", "k: v\n");
      ASSERT_EQ(chmod(locked, 0000), 0);
      hypredrv_ErrorStateReset();
      hypredrv_YAMLtextRead(tmpdir, "locked.yml", 0, &base_indent, &len, &text);
      ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND) != 0);
      ASSERT_NULL(text);
      ASSERT_EQ(chmod(locked, 0644), 0);
   }
#endif

   /* Security & limits: absolute include, traversal outside root, cycle, depth, huge size
    */
   yaml_write_file(NULL, "hypredrv_test_escape.yml", "solver: pcg\n");
   const char *sec_contents[] = {
      "include: /etc/passwd\n",
      "include: ../hypredrv_test_escape.yml\n",
   };
   for (size_t i = 0; i < 2; i++)
   {
      yaml_write_file(tmpdir, "sec.yml", sec_contents[i]);
      base_indent = -1;
      len         = 0;
      text        = NULL;
      hypredrv_ErrorStateReset();
      hypredrv_YAMLtextRead(tmpdir, "sec.yml", 0, &base_indent, &len, &text);
      ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL) != 0);
      ASSERT_NULL(text);
   }

   yaml_write_file(tmpdir, "a.yml", "include: b.yml\n");
   yaml_write_file(tmpdir, "b.yml", "include: a.yml\n");
   base_indent = -1;
   len         = 0;
   text        = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtextRead(tmpdir, "a.yml", 0, &base_indent, &len, &text);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL) != 0);
   ASSERT_NULL(text);

   for (int i = 0; i < 20; i++)
   {
      char name[16], line[32];
      snprintf(name, sizeof(name), "f%02d.yml", i);
      if (i < 19) snprintf(line, sizeof(line), "include: f%02d.yml\n", i + 1);
      else snprintf(line, sizeof(line), "solver: pcg\n");
      yaml_write_file(tmpdir, name, line);
   }
   base_indent = -1;
   len         = 0;
   text        = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtextRead(tmpdir, "f00.yml", 0, &base_indent, &len, &text);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_OUT_OF_BOUNDS) != 0);
   ASSERT_NULL(text);

   {
      char huge_path[300];
      snprintf(huge_path, sizeof(huge_path), "%s/huge.yml", tmpdir);
      FILE *hf = fopen(huge_path, "w");
      ASSERT_NOT_NULL(hf);
      char row[900];
      memset(row, 'a', 890);
      row[890] = '\0';
      for (int i = 0; i < 9500; i++) fprintf(hf, "k%04d: %s\n", i, row);
      fclose(hf);
      yaml_write_file(tmpdir, "inc_huge.yml", "include: huge.yml\n");
      base_indent = -1;
      len         = 0;
      text        = NULL;
      hypredrv_ErrorStateReset();
      hypredrv_YAMLtextRead(tmpdir, "inc_huge.yml", 0, &base_indent, &len, &text);
      ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_OUT_OF_BOUNDS) != 0);
      ASSERT_NULL(text);
   }
   hypredrv_ErrorStateReset();
}

static void
test_YAML_include_paths_keep_case_and_drop_quotes(void)
{
   char      tmpdir[256];
   int       base_indent = -1;
   size_t    len         = 0;
   char     *text        = NULL;
   YAMLtree *tree        = NULL;

   yaml_test_dir(tmpdir, sizeof(tmpdir), "hypredrv_test_yaml_include_paths");
   yaml_write_file(tmpdir, "Child.yml", "solver: pcg\n");
   /* Scalar includes: trailing blanks, a trailing comment, and quotes of either kind */
   const char *scalar[] = {
      "include: Child.yml   \n",
      "include: Child.yml # pick the child\n",
      "include: \"Child.yml\"\n",
      "include: 'Child.yml'\n",
   };
   for (size_t i = 0; i < sizeof(scalar) / sizeof(scalar[0]); i++)
   {
      yaml_write_file(tmpdir, "main.yml", scalar[i]);
      base_indent = -1;
      len         = 0;
      text        = NULL;
      hypredrv_ErrorStateReset();
      hypredrv_YAMLtextRead(tmpdir, "main.yml", 0, &base_indent, &len, &text);
      ASSERT_FALSE(hypredrv_ErrorCodeActive());
      ASSERT_NOT_NULL(text);
      ASSERT_NOT_NULL(strstr(text, "solver: pcg"));
      free(text);
   }

   /* Sequence includes keep the file name's case and accept single quotes */
   yaml_write_file(tmpdir, "list.yml", "include:\n  - Child.yml\n  - 'Child.yml'\n");
   base_indent = -1;
   len         = 0;
   text        = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtextRead(tmpdir, "list.yml", 0, &base_indent, &len, &text);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(text);
   hypredrv_YAMLtreeBuild(base_indent, text, &tree);
   hypredrv_YAMLtreeExpandIncludes(tree, tmpdir);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(tree);
   ASSERT_NOT_NULL(yaml_find_by_key(tree->root, "solver"));
   hypredrv_YAMLtreeDestroy(&tree);
   free(text);
}

static void
test_YAMLtreeExpandIncludes(void)
{
   char tmpdir[256];
   yaml_test_dir(tmpdir, sizeof(tmpdir), "hypredrv_test_expand");
   yaml_write_file(tmpdir, "v1.yml", "coarsening:\n  type: HMIS\n");
   yaml_write_file(tmpdir, "v2.yml", "coarsening:\n  type: PMIS\n");
   yaml_write_file(tmpdir, "amg.yml", "amg:\n  print_level: 0\n");
   yaml_write_file(tmpdir, "ilu.yml", "ilu:\n  type: bj-iluk\n");
   yaml_write_file(tmpdir, "bad.yml",
                   "f_relaxation: amg\n  coarsening:\n    type: pmis\n");
   yaml_write_file(tmpdir, "inc_bad.yml", "include: bad.yml\n");
   yaml_write_file(NULL, "hypredrv_expand_outside.yml", "amg:\n  print_level: 0\n");

   /* List under type and list under preconditioner */
   YAMLtree *tree = NULL;
   hypredrv_YAMLtreeBuild(
      2, "preconditioner:\n  amg:\n    include:\n      - v1.yml\n      - v2.yml\n",
      &tree);
   hypredrv_YAMLtreeExpandIncludes(tree, tmpdir);
   YAMLnode *amg = hypredrv_YAMLnodeFindChildByKey(
      hypredrv_YAMLnodeFindChildByKey(tree->root, "preconditioner"), "amg");
   ASSERT_STREQ(amg->children->key, "-");
   ASSERT_STREQ(yaml_child_val(
                   hypredrv_YAMLnodeFindChildByKey(amg->children, "coarsening"), "type"),
                "hmis");
   ASSERT_STREQ(
      yaml_child_val(hypredrv_YAMLnodeFindChildByKey(amg->children->next, "coarsening"),
                     "type"),
      "pmis");
   hypredrv_YAMLtreeDestroy(&tree);

   hypredrv_YAMLtreeBuild(
      2, "preconditioner:\n  include:\n    - amg.yml\n    - ilu.yml\n", &tree);
   hypredrv_YAMLtreeExpandIncludes(tree, tmpdir);
   YAMLnode *pre = hypredrv_YAMLnodeFindChildByKey(tree->root, "preconditioner");
   ASSERT_STREQ(pre->children->children->key, "amg");
   ASSERT_STREQ(pre->children->next->children->key, "ilu");
   hypredrv_YAMLtreeDestroy(&tree);

   /* Pure sequence accepted; mixed content rejected at root and nested levels */
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeBuild(2, "preconditioner:\n  - amg:\n      max_iter: 1\n", &tree);
   hypredrv_YAMLtreeExpandIncludes(tree, ".");
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_YAMLtreeDestroy(&tree);

   const char *mixed[] = {
      "linear_system:\n  matrix_filename: IJ.out.A\n  - rhs_filename: IJ.out.b\n",
      "preconditioner:\n  amg:\n    max_iter: 1\n    - coarse: 2\n",
   };
   for (size_t i = 0; i < 2; i++)
   {
      hypredrv_ErrorStateReset();
      hypredrv_YAMLtreeBuild(2, mixed[i], &tree);
      hypredrv_YAMLtreeExpandIncludes(tree, ".");
      ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_YAML_TREE_INVALID) != 0);
      hypredrv_YAMLtreeDestroy(&tree);
   }

   /* List traversal escape, nested bad include, NULL tree, lazy root dir resolution */
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeBuild(
      2, "preconditioner:\n  include:\n    - ../hypredrv_expand_outside.yml\n", &tree);
   hypredrv_YAMLtreeExpandIncludes(tree, tmpdir);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL) != 0);
   hypredrv_YAMLtreeDestroy(&tree);

   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeBuild(2, "top:\n  include: inc_bad.yml\n", &tree);
   hypredrv_YAMLtreeExpandIncludes(tree, tmpdir);
   ASSERT_TRUE(hypredrv_ErrorCodeActive());
   hypredrv_YAMLtreeDestroy(&tree);

   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeExpandIncludes(NULL, ".");
   hypredrv_YAMLtreeBuild(2, "solver: gmres\n", &tree);
   hypredrv_YAMLtreeExpandIncludes(tree, "/nonexistent_hypredrv_expand_root");
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   hypredrv_YAMLtreeDestroy(&tree);

   hypredrv_YAMLtreeBuild(2, "include: missing.yml\n", &tree);
   hypredrv_YAMLtreeExpandIncludes(tree, "/nonexistent_hypredrv_expand_root");
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_FILE_NOT_FOUND) != 0);
   hypredrv_YAMLtreeDestroy(&tree);
   hypredrv_ErrorStateReset();
}

/* Quoting, nesting and malformed text in flow mappings. */
static void
test_YAML_flow_edge_cases(void)
{
   static const struct
   {
      const char *text, *key, *val; /* key NULL: rejected */
   } cases[] = {
      {"m: {a: \"x, \\\" y\", b: 1}\n", "b", "1"},
      {"m: {'a:b': 2}\n", "a:b", "2"},
      {"m: {a: [1, {c: 2}], b: 3}\n", "b", "3"},
      {"m: {a: 'it, is', b: 4}\n", "b", "4"},
      {"m: { a: 5 , }\n", "a", "5"},
      {"m: {a: 1]}\n", NULL, NULL},
      {"m: {a: }1}\n", NULL, NULL},
      {"m: {a: [1}\n", NULL, NULL},
      {"m: {a: {b: 1}\n", NULL, NULL},
      {"m: {'a: 1}\n", NULL, NULL},
      {"m: {a: 'b}\n", NULL, NULL},
      {"m: {a, b: 1}\n", NULL, NULL},
      {"m: {[a]: 1}\n", NULL, NULL},
      {"m: {a}\n", NULL, NULL},
      {"m: {'': 1}\n", NULL, NULL},
      {"m: {\n", NULL, NULL},
      {"m: {a: 1\n", NULL, NULL},
   };
   for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
   {
      YAMLtree *tree = NULL;
      hypredrv_ErrorStateReset();
      hypredrv_YAMLtreeBuild(2, cases[i].text, &tree);
      if (cases[i].key)
      {
         ASSERT_FALSE(hypredrv_ErrorCodeActive());
         ASSERT_STREQ(yaml_child_val(tree->root->children, cases[i].key), cases[i].val);
      }
      else ASSERT_TRUE(hypredrv_ErrorCodeActive());
      hypredrv_YAMLtreeDestroy(&tree);
   }
   hypredrv_ErrorStateReset();
   ASSERT_NULL(hypredrv_YAMLnodeFindChildByKey(NULL, "a"));
}

/* Which arguments count as overrides, and the ones that end them. */
static void
test_YAMLtreeUpdate_argument_ranges(void)
{
   YAMLtree *tree         = hypredrv_YAMLtreeCreate(2);
   char     *null_value[] = {"--a:b", NULL};
   char     *stopped[]    = {"-a", "--a:b", "1", "--info", "--a:b", "2"};
   char     *next_file[]  = {"-a", "--a:c", "3", "next.yml", "--a:c", "4"};
   char     *missing[]    = {"-a", "--a:b", NULL};
   char     *slashes[]    = {"--:::", "1"};
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeUpdate(0, null_value, tree);
   hypredrv_YAMLtreeUpdate(2, null_value, tree);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(tree->root->children);
   hypredrv_YAMLtreeUpdate(6, stopped, tree);
   hypredrv_YAMLtreeUpdate(6, next_file, tree);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   YAMLnode *a = hypredrv_YAMLnodeFindChildByKey(tree->root, "a");
   ASSERT_STREQ(yaml_child_val(a, "b"), "1");
   ASSERT_STREQ(yaml_child_val(a, "c"), "3");
   hypredrv_YAMLtreeUpdate(3, missing, tree);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL);
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeUpdate(2, slashes, tree);
   ASSERT_TRUE(hypredrv_ErrorCodeGet() & ERROR_INVALID_KEY);
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeDestroy(&tree);
}

static void
test_YAMLtreeUpdate_overrides_and_errors(void)
{
   /* Error cases: NULL tree, odd count, missing value, empty "--", flag-like value */
   char *pair[] = {"--a:b", "1"};
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeUpdate(2, pair, NULL);
   ASSERT_EQ_U32(hypredrv_ErrorCodeGet() & ERROR_YAML_TREE_NULL, ERROR_YAML_TREE_NULL);

   YAMLtree *tree    = hypredrv_YAMLtreeCreate(2);
   char     *odd[]   = {"-a", "--a:b", "1", "extra"};
   char     *miss[]  = {"-a", "--a:b:c"};
   char     *empty[] = {"--", "v"};
   char     *flagv[] = {"--a:b", "--bad"};
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeUpdate(4, odd, tree);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL) != 0);
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeUpdate(2, miss, tree);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL) != 0);
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeUpdate(2, empty, tree);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_INVALID_KEY) != 0);
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeUpdate(2, flagv, tree);
   ASSERT_TRUE((hypredrv_ErrorCodeGet() & ERROR_INVALID_VAL) != 0);

   /* No-op cases: non-pair flags, empty after -a, NULL key */
   char *noop1[] = {"-i", "cfg.yml"};
   char *noop2[] = {"-a"};
   char *noop3[] = {"-a", NULL, "x"};
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeUpdate(2, noop1, tree);
   hypredrv_YAMLtreeUpdate(1, noop2, tree);
   hypredrv_YAMLtreeUpdate(3, noop3, tree);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NULL(tree->root->children);

   /* Full-argv --args / -a / colon path without dashes / skip non-override tokens */
   char *full1[] = {"--args", "not_an_override", "1", "--foo:bar", "baz"};
   char *full2[] = {"-a", "--x:y", "1"};
   char *full3[] = {"-a", "block:inner:leaf", "42"};
   hypredrv_YAMLtreeUpdate(5, full1, tree);
   hypredrv_YAMLtreeUpdate(3, full2, tree);
   hypredrv_YAMLtreeUpdate(3, full3, tree);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_STREQ(yaml_child_val(hypredrv_YAMLnodeFindChildByKey(tree->root, "foo"), "bar"),
                "baz");
   ASSERT_STREQ(yaml_child_val(hypredrv_YAMLnodeFindChildByKey(tree->root, "x"), "y"),
                "1");
   ASSERT_STREQ(
      yaml_child_val(hypredrv_YAMLnodeFindChildByKey(
                        hypredrv_YAMLnodeFindChildByKey(tree->root, "block"), "inner"),
                     "leaf"),
      "42");
   hypredrv_YAMLtreeDestroy(&tree);

   /* Leaf replace (drops children & mapped_val) + intermediate scalar->mapping promotion
    */
   tree             = hypredrv_YAMLtreeCreate(2);
   YAMLnode *blk    = hypredrv_YAMLnodeCreate("block", "", 0);
   YAMLnode *leaf   = hypredrv_YAMLnodeCreate("leaf", "old", 1);
   leaf->mapped_val = strdup("0");
   hypredrv_YAMLnodeAddChild(leaf, hypredrv_YAMLnodeCreate("junk", "x", 2));
   hypredrv_YAMLnodeAddChild(blk, leaf);
   hypredrv_YAMLnodeAddChild(tree->root, blk);
   hypredrv_YAMLnodeAddChild(tree->root,
                             hypredrv_YAMLnodeCreate("foo", "scalar_leaf", 0));

   char *rep[] = {"--block:leaf", "new", "--foo:child", "99"};
   hypredrv_YAMLtreeUpdate(4, rep, tree);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_STREQ(leaf->val, "new");
   ASSERT_NULL(leaf->children);
   ASSERT_NULL(leaf->mapped_val);
   YAMLnode *foo = hypredrv_YAMLnodeFindChildByKey(tree->root, "foo");
   ASSERT_STREQ(foo->val, "");
   ASSERT_STREQ(yaml_child_val(foo, "child"), "99");
   hypredrv_YAMLtreeDestroy(&tree);

   /* Duplicate leaves, duplicate intermediate sections, and sequence broadcasts */
   tree          = hypredrv_YAMLtreeCreate(2);
   YAMLnode *ls  = hypredrv_YAMLnodeCreate("linear_system", "", 0);
   YAMLnode *lf1 = hypredrv_YAMLnodeCreate("matrix_filename", "bad1", 1);
   YAMLnode *lf2 = hypredrv_YAMLnodeCreate("matrix_filename", "bad2", 1);
   hypredrv_YAMLnodeAddChild(ls, lf1);
   hypredrv_YAMLnodeAddChild(ls, lf2);
   hypredrv_YAMLnodeAddChild(tree->root, ls);

   YAMLnode *pre  = hypredrv_YAMLnodeCreate("pre", "", 0);
   YAMLnode *amg1 = hypredrv_YAMLnodeCreate("amg", "", 1);
   YAMLnode *amg2 = hypredrv_YAMLnodeCreate("amg", "", 1);
   YAMLnode *it1  = hypredrv_YAMLnodeCreate("max_iter", "1", 2);
   YAMLnode *it2  = hypredrv_YAMLnodeCreate("max_iter", "2", 2);
   hypredrv_YAMLnodeAddChild(amg1, it1);
   hypredrv_YAMLnodeAddChild(amg2, it2);
   hypredrv_YAMLnodeAddChild(pre, amg1);
   hypredrv_YAMLnodeAddChild(pre, amg2);
   hypredrv_YAMLnodeAddChild(tree->root, pre);

   YAMLnode *sp  = hypredrv_YAMLnodeCreate("seqp", "", 0);
   YAMLnode *d1  = hypredrv_YAMLnodeCreate("-", "", 1);
   YAMLnode *d2  = hypredrv_YAMLnodeCreate("-", "", 1);
   YAMLnode *tk1 = hypredrv_YAMLnodeCreate("type", "old1", 2);
   YAMLnode *tk2 = hypredrv_YAMLnodeCreate("type", "old2", 2);
   hypredrv_YAMLnodeAddChild(d1, tk1);
   hypredrv_YAMLnodeAddChild(d1, tk2);
   hypredrv_YAMLnodeAddChild(sp, d1);
   hypredrv_YAMLnodeAddChild(sp, d2);
   hypredrv_YAMLnodeAddChild(tree->root, sp);

   char *upd[] = {
      "--linear_system:matrix_filename",
      "fixed",
      "--pre:amg:max_iter",
      "9",
      "--seqp:type",
      "new",
      "--seqp:foo:bar",
      "99",
      "--seqp:print_level",
      "7",
      "--seqp:print_level",
      "8",
   };
   hypredrv_YAMLtreeUpdate(12, upd, tree);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_STREQ(lf1->val, "fixed");
   ASSERT_STREQ(lf2->val, "fixed");
   ASSERT_STREQ(it1->val, "9");
   ASSERT_STREQ(it2->val, "9");
   ASSERT_STREQ(tk1->val, "new");
   ASSERT_STREQ(tk2->val, "new");
   ASSERT_STREQ(yaml_child_val(hypredrv_YAMLnodeFindChildByKey(d2, "foo"), "bar"), "99");
   ASSERT_STREQ(yaml_child_val(d1, "print_level"), "8");
   ASSERT_STREQ(yaml_child_val(d2, "print_level"), "8");
   hypredrv_YAMLtreeDestroy(&tree);
}

static StrArray
stub_schema_keys(void)
{
   static const char *keys[] = {"solver", "k_empty", "type"};
   return STR_ARRAY_CREATE(keys);
}

static StrIntMapArray
stub_schema_vals(const char *key)
{
   static const StrIntMap onoff_map[] = {{"on", 1}, {"off", 0}};
   return (!strcmp(key, "solver") || !strcmp(key, "type"))
             ? STR_INT_MAP_ARRAY_CREATE(onoff_map)
             : STR_INT_MAP_ARRAY_VOID();
}

static StrArray
stub_keys_without_type(void)
{
   static const char *keys[] = {"solver"};
   return STR_ARRAY_CREATE(keys);
}

static StrIntMapArray
integer_limit_values(const char *key)
{
   static const StrIntMap map[] = {{"minimum", INT_MIN}, {"maximum", INT_MAX}};
   return !strcmp(key, "type") ? STR_INT_MAP_ARRAY_CREATE(map) : STR_INT_MAP_ARRAY_VOID();
}

static void
test_YAML_schema_validation(void)
{
   /* Integer limit mapping (INT_MIN / INT_MAX) */
   const char *names[]  = {"minimum", "maximum"};
   const int   values[] = {INT_MIN, INT_MAX};
   for (size_t i = 0; i < 2; i++)
   {
      char expected[32];
      snprintf(expected, sizeof(expected), "%d", values[i]);
      const char *tokens[] = {names[i], expected};
      for (size_t j = 0; j < 2; j++)
      {
         YAMLnode *n = hypredrv_YAMLnodeCreate("type", tokens[j], 0);
         hypredrv_YAMLnodeValidateSchema(n, stub_schema_keys(), integer_limit_values);
         ASSERT_EQ(n->valid, YAML_NODE_VALID);
         ASSERT_STREQ(n->mapped_val, expected);
         ASSERT_EQ(atoi(n->mapped_val), values[i]);
         hypredrv_YAMLnodeDestroy(n);
      }
   }

   /* Dash key, invalid indent/divisor skip, map/empty/unknown/type-fallback, avail_* */
   YAMLnode *n = hypredrv_YAMLnodeCreate("-", "ignored", 0);
   hypredrv_YAMLnodeValidateSchema(n, stub_schema_keys(), stub_schema_vals);
   ASSERT_EQ(n->valid, YAML_NODE_VALID);
   hypredrv_YAMLnodeDestroy(n);

   n        = hypredrv_YAMLnodeCreate("solver", "on", 0);
   n->valid = YAML_NODE_INVALID_INDENT;
   hypredrv_YAMLnodeValidateSchema(n, stub_schema_keys(), stub_schema_vals);
   ASSERT_EQ(n->valid, YAML_NODE_INVALID_INDENT);
   n->valid = YAML_NODE_INVALID_DIVISOR;
   hypredrv_YAMLnodeValidateSchema(n, stub_schema_keys(), stub_schema_vals);
   ASSERT_EQ(n->valid, YAML_NODE_INVALID_DIVISOR);
   hypredrv_YAMLnodeDestroy(n);

   n = hypredrv_YAMLnodeCreate("type", "on", 0);
   hypredrv_YAMLnodeValidateSchema(n, stub_keys_without_type(), stub_schema_vals);
   ASSERT_EQ(n->valid, YAML_NODE_VALID);
   ASSERT_STREQ(n->mapped_val, "1");
   hypredrv_YAMLnodeDestroy(n);

   n = hypredrv_YAMLnodeCreate("solver", "bogus", 0);
   hypredrv_YAMLnodeValidateSchema(n, stub_schema_keys(), stub_schema_vals);
   ASSERT_EQ(n->valid, YAML_NODE_INVALID_VAL);
   ASSERT_EQ(n->avail_vals.size, 2);
   ASSERT_EQ(n->avail_keys.size, 0);
   hypredrv_YAMLnodeDestroy(n);

   n = hypredrv_YAMLnodeCreate("unknown", "x", 0);
   hypredrv_YAMLnodeValidateSchema(n, stub_schema_keys(), stub_schema_vals);
   ASSERT_EQ(n->valid, YAML_NODE_INVALID_KEY);
   ASSERT_EQ(n->avail_keys.size, 3);
   hypredrv_YAMLnodeDestroy(n);
}

static void
test_YAML_single_and_escaped_quotes(void)
{
   const char *yaml = "linear_system:\n"
                      "  matrix_filename: 'cli smoke.A'\n"
                      "  rhs_filename: 'it''s #1.b' # trailing comment\n"
                      "  output_prefix: \"run \\\"#1\\\"\\\\dir\"\n"
                      "solver: 'GMRES'\n";
   YAMLtree   *tree = NULL;
   hypredrv_ErrorStateReset();
   hypredrv_YAMLtreeBuild(2, yaml, &tree);
   ASSERT_FALSE(hypredrv_ErrorCodeActive());
   ASSERT_NOT_NULL(tree);
   YAMLnode *ls = hypredrv_YAMLnodeFindChildByKey(tree->root, "linear_system");
   ASSERT_NOT_NULL(ls);
   ASSERT_STREQ(yaml_child_val(ls, "matrix_filename"), "cli smoke.A");
   ASSERT_STREQ(yaml_child_val(ls, "rhs_filename"), "it's #1.b");
   ASSERT_STREQ(yaml_child_val(ls, "output_prefix"), "run \"#1\"\\dir");
   ASSERT_STREQ(yaml_child_val(tree->root, "solver"), "gmres");
   hypredrv_YAMLtreeDestroy(&tree);
}

int
main(void)
{
   RUN_TEST(test_YAML_node_and_tree_basics);
   RUN_TEST(test_YAMLtreeBuild_structures_and_indents);
   RUN_TEST(test_YAML_comments_respect_quotes);
   RUN_TEST(test_YAML_single_and_escaped_quotes);
   RUN_TEST(test_YAML_long_lines);
   RUN_TEST(test_YAML_compact_sequence_items_with_wide_indent);
   RUN_TEST(test_YAMLtreePrint_and_validate_modes);
   RUN_TEST(test_YAMLtextRead_parsing_and_error_guards);
   RUN_TEST(test_YAML_include_paths_keep_case_and_drop_quotes);
   RUN_TEST(test_YAMLtreeExpandIncludes);
   RUN_TEST(test_YAML_flow_edge_cases);
   RUN_TEST(test_YAMLtreeUpdate_argument_ranges);
   RUN_TEST(test_YAMLtreeUpdate_overrides_and_errors);
   RUN_TEST(test_YAML_schema_validation);
   return 0;
}
