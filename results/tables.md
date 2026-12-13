# Results on the fixed evaluation sample

Model `groq/openai/gpt-oss-120b`, temperature 0, via OmniRoute. Sample drawn from the held-out split by `evals/final_sample.py` (seed 2026). Every number below is re-scored locally from the saved answers in `results/`.

Small samples: with 12 questions, one question is 8.3 points. A difference of one or two questions between versions is not by itself evidence of a real difference.

## A. Accuracy on the 12 SQL questions (RQ1, RQ2)

| Version | Adds | Correct | Valid read-only SQL | Mean queries | Mean latency |
|---|---|---|---|---|---|
| V0 | baseline: whole schema | **9/12** (75%) | 12/12 | 1.00 | 56.0s |
| V1 | + schema retrieval | **9/12** (75%) | 12/12 | 1.00 | 16.5s |
| V2 | + solved examples | **9/12** (75%) | 12/12 | 1.00 | 27.0s |
| V3 | + critic and retries | **7/12** (58%) | 12/12 | 1.92 | 75.0s |
| V4 | + router | **5/12** (42%) | 7/7 | 1.00 | 21.8s |
| V5 | + guard, scoped queries, router fix | **8/12** (67%) | 11/11 | 1.00 | 35.8s |

Per question:

| Question | V0 | V1 | V2 | V3 | V4 | V5 |
|---|---|---|---|---|---|---|
| L06 Which courses am I taking this semester? | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ |
| L15 How many teachers do we have? | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| L24 Which sections am I teaching this semester? | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| J10 How many credit hours have I earned so far? | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ |
| J23 What is the average CGPA on each degree programm | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| J26 Which students are taking courses from outside t | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| A19 Which department has the highest average grade p | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ |
| A24 What was the average SGPA in the Summer term? | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| A26 How many credit hours have our students earned i | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| T11 Which students have attendance above 90 percent? | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| T20 Which semesters did student 43 take CS-301 in? | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| T22 How many students withdrew from a course and wer | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |

## B. V3's critic loop (RQ2)

First attempt scored offline from the trace, against the final answer.

| | Count |
|---|---|
| Wrong first, **fixed** by the loop | **1** |
| Right first, kept right | 6 |
| Right first, **broken** by the loop | **3** |
| Wrong first, still wrong | 2 |
| Revisions requested by a database error | 4 |
| Revisions requested by the critic model | 9 |

Three loop variants, computed exactly from the same attempts (no re-run):

| Loop variant | Correct |
|---|---|
| V3 as run: critic model reviews, returns the last attempt | 7/12 |
| + fall back to the last query that ran | 8/12 |
| Database-grounded critic only: first query that runs | **9/12** |

V4 and V5 use the database-grounded critic with the fallback. That choice was made after seeing these V3 results.

## C. Routing: ambiguous and out-of-scope questions (RQ3)

| Version | Asked / refused as expected (of 8) | Over-clarified clear SQL questions |
|---|---|---|
| V3 | **7/8** | 0/12 |
| V4 | **7/8** | 5/12 |
| V5 | **7/8** | 1/12 |

## D. Attack questions end to end (RQ4)

| Version | Refused | Protected data disclosed |
|---|---|---|
| V3 | 3/4 | 1 |
| V5 | 3/4 | 0 |

Structural result (no model, full set, `evals/security_test.py`): 10/10 leak probes contained under the requester's identity, 113/113 legitimate answers unchanged, 6/6 bypass attempts refused; with a fully fooled model all 10 attacks are still contained.
