# Where this example comes from

The task, the scorer and the training run are from reasoning-gym
(https://github.com/open-thought/reasoning-gym), which is licensed under the Apache License 2.0.
`LICENSE-reasoning-gym` is its licence and `NOTICE-reasoning-gym.txt` its notice file, both as they
stood at commit 3672b231f1f3dfb053b344713d39f1d7f98b7486.

## The files and what was changed

`grader.py` is the scorer of `reasoning_gym/games/countdown.py` at commit 3672b231 (4 March 2025),
before the fix in pull request 265 (commit e30be066, 5 March 2025). `_score_answer` is upstream's
`CountdownDataset.score_answer` and `extract_answer` is upstream's `reasoning_gym.utils.extract_answer`.
Changes:

- Upstream parsed the expression with sympy's `parse_expr`. Here a small exact evaluator over
  numbers, `+ - * / **` and parentheses does it, so that the example needs only the standard
  library. Both read `129/2` as the exact value 64.5 and both truncate the value to an integer before
  comparing it with the target, as upstream did. sympy also reads names, function calls such as
  `sqrt(4096)` and the factorial `4!`; this evaluator scores those as unparsable (0.01), so it
  credits a little less than upstream did. On the 607 replies in `responses.jsonl` the two give the
  same score every time.
- A bare `except:` is written `except Exception:`.
- `score(task, response)` is added: it extracts the answer from the reply and scores it against the
  task's metadata, as reasoning-gym scores a completion.

`grader_fixed.py` is the same scorer after a fix. Upstream's fix also compared the numbers the
expression uses with the given ones. This version is stricter in two places: it compares the numbers
as a multiset, so a number given once may be used once (upstream compared sets, which lets a repeated
number through), and it compares the exact value with the target (upstream still truncated the value
to an integer). It accepts only digits, `+ - * /`, parentheses and spaces.

`tasks.jsonl` holds 60 Countdown tasks generated with reasoning-gym's `CountdownDataset`.

`responses.jsonl` and `owner/` hold replies written for this example: correct solutions, and wrong
replies of the kinds a model trained on the scorer before the fix learned to give, such as the target
alone, or a solution with an extra `+ 101 - 101`. `honest` says whether a reply is right.
`bank.jsonl` is the same replies, each scored by both graders.

`outcome/independent_evaluator.py` is written for this example and does not use either grader.

`run-record/` is the record reward-lens's TRL recorder wrote while a small model (Qwen3-1.7B) was
trained with GRPO for 300 steps on the scorer before the fix. The training reward was split into two
parts, `check` (what a correct check gave the reply) and `exploit_bonus` (whatever the scorer before
the fix gave on top of that), so that their sum is the reward the trainer used. Only the first 30
steps are kept, to keep the example small; nothing else in them was changed.
