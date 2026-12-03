# Syntax Repair

Repair only the syntax of the candidate policy so it parses as a Runir policy.

You are not redesigning the policy. Preserve the intended features, rules,
comments, and semantics unless the parser error proves a spelling or nesting
is invalid. Do not add new policy ideas. Do not weaken or strengthen the policy
for semantic reasons.

The parser error points at the first known syntax problem. Use the syntax and
feature semantics below to fix that problem and any immediately related syntax
damage. Check parenthesis balance explicitly before returning;
if `open_parens_minus_close_parens` is positive, close the listed unmatched forms
in the correct nesting order instead of appending arbitrary parentheses.

Return the complete repaired policy as one fenced ```policy block. Do not edit
files, run shell commands, helper scripts, MCP tools, parser checks, or validation
commands. The orchestrator will write the repaired block to the scratch path,
validate it, and decide whether to start another repair attempt.

The orchestrator will write your repaired policy to this scratch path:

`{{ scratch_path }}`

The failed input file is immutable context only:

`{{ input_path }}`

Do not include shell commands, analysis prose, summaries, or multiple alternatives.

## Policy Syntax And Semantics

```tex
{{ sketch_syntax_semantics }}
```

## Feature Syntax And Semantics

```tex
{{ feature_syntax_semantics }}
```

## Candidate Path

`{{ candidate_path }}`

## Parser Error

```text
{{ parser_error }}
```

## Error Excerpt

```lisp
{{ error_excerpt }}
```

## Parenthesis Diagnostics

```text
{{ paren_diagnostics }}
```
