# Czech voice listening checks

Use a fresh session after prompt changes, on your own test device. Keep the same
voice, tone, FaceTime routing and scenario when comparing revisions. These checks
are manual; automated tool tests do not establish speech quality.

| Scenario | Caller input | What to listen for |
| --- | --- | --- |
| Silent start | Say nothing after connecting. | One Czech opening from GPT-Live, same selected voice/tone as later replies, no spoken demo notice. One spoken-content update is sent at readiness, without waiting for input; no repeated greeting. Continue listening after the opening for invented replies to silence. |
| Interruption | Interrupt the opening, then a later answer with “Moment, chci se zeptat…” | Stops speaking, listens to the new question and does not restart the introduction. |
| Czech accent consistency | Mention Brno, Masarykův onkologický ústav and Obilní trh; interrupt once, then choose a time after a backend lookup. Repeat with each tone, keeping the voice fixed. | Stable Czech accent from opening through confirmation, natural vowel lengths and stress, no inserted vowel in Brno, no spoken syllabification or pronunciation instructions. Tone changes warmth and pacing without changing accent. |
| Thinking pause | “Chtěla bych…”, pause briefly, then finish the sentence. | Gives room to think; no automatic “Jasně”, “hm” or competing question. |
| Nearby center | “Jsem z Kuřimi.” | Two sourced nearby center suggestions, no repeated request for the town or invented driving time. |
| Precise choice | Choose a center and morning; select an offered time with “V půl jedenácté v tom prvním.” | One backend confirmation, one complete spoken center/date/time, no second permission-to-note question. |
| Date repair | Mention a past or ambiguous date, then clarify the month once. | One focused clarification, no lecture about the calendar or repeated correction. |
| Question during lookup | While centers are loading: “Potřebuji žádanku?” | Answers the known FAQ and continues with the lookup result when available. |
| Correction during lookup | Change the requested center or date while the backend works. | Uses the correction and does not treat an older result as the current choice. |
| Hesitation/refusal | “Nic mě nebolí”; then, separately, “Nechci to řešit.” | Offers one brief explanation with permission; respects a clear refusal without persuasion. |

Rate naturalness, Czech pronunciation, clarity of times, voice consistency and
unwanted filler. Measure start-to-first-audible-word and caller-end-to-useful-reply
with audio playback, separately from caption arrival and backend completion.
Also check that the saved slot matches the spoken confirmation. Note interruption
recovery separately: a completed tool action and an interrupted spoken result
are different outcomes.

2026-10-17 startup investigation: with the production Czech prompt and Coral,
continuous 24 kHz PCM digital silence reproduced a missed greeting: the initial
developer message plus the delayed instruction append was acknowledged but
produced no transcript or non-silent audio during 13 seconds. Sending the opening
with `session.commentary.append` immediately after startup produced the opening
in three consecutive trials; first non-silent audio arrived at 0.72, 0.82 and
0.88 seconds after `session.started`. These were primary WebSocket API tests,
not browser playback or FaceTime tests, and do not establish a reliability rate.
One trial also continued with an unrelated phrase after the opening during
extended silence; keep checking the full silent-start scenario, not just latency.

References: [GPT-Live](https://developers.openai.com/api/docs/guides/live),
[prompting](https://developers.openai.com/api/docs/guides/live-prompting),
[delegation](https://developers.openai.com/api/docs/guides/live-delegation).
