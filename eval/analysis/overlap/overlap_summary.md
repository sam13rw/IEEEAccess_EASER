# Train / evaluation overlap (8-gram containment, flag >= 0.5)

| reference | evaluated | level | n | exact | flagged | flagged % | mean containment |
|---|---|---|---|---|---|---|---|
| math:train | gsm8k:val | item | 500 | 0 | 0 | 0.00 | 0.000 |
| math:train | gsm8k:test | item | 1319 | 0 | 0 | 0.00 | 0.000 |
| boolq:train | race_middle:val | item | 500 | 0 | 0 | 0.00 | 0.000 |
| boolq:train | race_middle:val | passage | 290 | 0 | 0 | 0.00 | 0.000 |
| boolq:train | race_middle:test | item | 1436 | 0 | 0 | 0.00 | 0.000 |
| boolq:train | race_middle:test | passage | 362 | 0 | 0 | 0.00 | 0.000 |
| boolq:train | race_high:val | item | 500 | 0 | 0 | 0.00 | 0.000 |
| boolq:train | race_high:val | passage | 417 | 0 | 0 | 0.00 | 0.000 |
| boolq:train | race_high:test | item | 3498 | 0 | 0 | 0.00 | 0.000 |
| boolq:train | race_high:test | passage | 1045 | 0 | 0 | 0.00 | 0.000 |
| openbookqa:train | arc_easy:val | item | 500 | 0 | 0 | 0.00 | 0.000 |
| openbookqa:train | arc_easy:test | item | 2376 | 0 | 0 | 0.00 | 0.000 |
| openbookqa:train | arc_challenge:val | item | 299 | 0 | 0 | 0.00 | 0.000 |
| openbookqa:train | arc_challenge:test | item | 1172 | 0 | 0 | 0.00 | 0.000 |
| race_middle:train | race_middle:val | item | 500 | 0 | 3 | 0.60 | 0.013 |
| race_middle:train | race_middle:val | passage | 290 | 0 | 19 | 6.55 | 0.062 |
| race_middle:train | race_high:val | item | 500 | 0 | 0 | 0.00 | 0.005 |
| race_middle:train | race_high:val | passage | 417 | 0 | 1 | 0.24 | 0.004 |
| race_middle:train | race_high:test | item | 3498 | 0 | 1 | 0.03 | 0.008 |
| race_middle:train | race_high:test | passage | 1045 | 0 | 10 | 0.96 | 0.010 |
| race_high:train | race_high:val | item | 500 | 0 | 0 | 0.00 | 0.010 |
| race_high:train | race_high:val | passage | 417 | 1 | 14 | 3.36 | 0.032 |
| race_high:train | race_middle:val | item | 500 | 1 | 1 | 0.20 | 0.007 |
| race_high:train | race_middle:val | passage | 290 | 0 | 2 | 0.69 | 0.009 |
| race_high:train | race_middle:test | item | 1436 | 0 | 1 | 0.07 | 0.007 |
| race_high:train | race_middle:test | passage | 362 | 0 | 4 | 1.10 | 0.018 |
| arc_easy:train | arc_easy:val | item | 500 | 0 | 1 | 0.20 | 0.004 |
| arc_easy:train | arc_challenge:val | item | 299 | 0 | 1 | 0.33 | 0.004 |
| arc_easy:train | arc_challenge:test | item | 1172 | 0 | 0 | 0.00 | 0.002 |
| arc_challenge:train | arc_challenge:val | item | 299 | 0 | 1 | 0.33 | 0.005 |
| arc_challenge:train | arc_easy:val | item | 500 | 0 | 1 | 0.20 | 0.002 |
| arc_challenge:train | arc_easy:test | item | 2376 | 0 | 4 | 0.17 | 0.002 |
| gsm8k:val | gsm8k:test | item | 1319 | 0 | 0 | 0.00 | 0.000 |
| race_middle:val | race_middle:test | item | 1436 | 0 | 3 | 0.21 | 0.004 |
| race_middle:val | race_middle:test | passage | 362 | 0 | 3 | 0.83 | 0.009 |
| race_high:val | race_high:test | item | 3498 | 0 | 1 | 0.03 | 0.005 |
| race_high:val | race_high:test | passage | 1045 | 0 | 5 | 0.48 | 0.004 |
| arc_easy:val | arc_easy:test | item | 2376 | 0 | 0 | 0.00 | 0.001 |
| arc_challenge:val | arc_challenge:test | item | 1172 | 0 | 1 | 0.09 | 0.001 |
