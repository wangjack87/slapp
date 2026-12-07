# slapp curriculum: "Biscuit & Me"

Content file: `app/src/content/story.json`. Validator: `node app/scripts/validate-content.mjs`
(checks every scene sign against `data/sign_to_prediction_index_map.json`; exits 1 on any unknown sign).

## Hard constraint

The game can only *check* signs in the Google Isolated Sign Language Recognition dataset (Kaggle `asl-signs`,
250 signs). That vocabulary was collected for toddler/early-childhood language (animals, toys, body parts, home
objects), so many adult conversational staples are missing (see "Gaps" below). The story is written around what
the dataset *does* have: greetings, yes/no/please/thank-you, feelings, food and drink, family, weather, places,
time words, and a dog.

Sign keys in content use the dataset spelling exactly (`thankyou`, `TV`, `callonphone`, `minemy`, ...).

## Audience and tone

Adult beginner who wants everyday conversation. Warm, light, a bit silly; never childish even though the
vocabulary skews young. Deaf culture is presented positively and matter-of-factly: Maya, the main character,
is Deaf; Theo is a hearing café owner who is also learning ASL (a peer for the learner, mistakes are normal).

## Characters

- **You**: just moved into a new apartment.
- **Maya**: Deaf neighbour, energetic, adopts you immediately.
- **Biscuit**: Maya's small, round, overconfident dog. Steals shoes. Running gag and engine of most plots.
- **Theo**: hearing café owner, proud ASL learner, slightly clumsy.
- **Grandpa Lou** (joker) and **Grandma June** (runs the kitchen): Maya's grandparents.
- **The cashier**: knows a little ASL; appears at the store and the party.

## Arc

You move in (1), meet the dog (2), get coffee (3), witness the shoe crime (4), are adopted into Sunday dinner
(5), walk Biscuit in the rain (6), shop for dog food (7), lose and find Biscuit (8), dog-sit on the couch (9),
plan a party (10), and the whole cast comes to your housewarming, where Grandpa Lou gifts Maya new sneakers (11).

## Progression rules

- Scenes unlock linearly (`unlockAfter` = previous scene id; first scene `null`).
- Each scene: 4-8 steps; each step = one sign the learner must perform. An NPC line sets it up; the `gloss`
  is what the learner signs.
- ~3-5 new signs per scene, plus 1-5 reviews of earlier signs (spaced: core signs like HELLO, THANK-YOU,
  HAPPY, LIKE recur across many scenes; others return 2-4 scenes later).
- Ordering: most useful social signs first (greetings, yes/no, please/thank-you), then high-frequency
  needs (drink, hungry, food), feelings, family, then places/time/planning.
- The final scene is mostly review.
- Suggested app behaviour (for the app engineer): a sign seen for the first time shows the demo + hint before
  the attempt; a review sign shows the hint only after a failed attempt.

## Scenes

| # | Scene | Steps | New signs | Review |
|---|-------|------:|-----------|--------|
| 1 | Moving Day | 5 | hello, thankyou, yes, no, bye | - |
| 2 | The Dog Next Door | 7 | dog, cute, please, like | hello, yes, thankyou |
| 3 | Theo's Café | 7 | thirsty, drink, hot, milk, hungry | hello, thankyou |
| 4 | The Shoe Incident | 7 | sad, why, shoe, mad, happy, fine | dog |
| 5 | Family Dinner | 8 | grandpa, grandma, food, yucky, finish | hello, hungry, thankyou |
| 6 | Rainy Walk | 6 | outside, rain, wet, sun | no, happy |
| 7 | The Store | 7 | store, where, find, apple | food, no, thankyou |
| 8 | Where's Biscuit? | 7 | look, see, there | where, outside, find, happy |
| 9 | Lazy Sunday | 6 | home, TV, sleepy, nap | yes, like |
| 10 | Plans for Tomorrow | 7 | tomorrow, morning, go, time, later | store, bye |
| 11 | The Housewarming | 8 | gift, open, dance | hello, thankyou, happy, like, bye |

11 scenes, 76 steps, 48 distinct signs.

## Hint accuracy notes

Hints describe common citation forms (handshape, location, movement). ASL has regional variants; the dataset
signers may use a different one. Hints marked `TODO` in `story.json` are unverified and should be checked
against the dataset demo recordings: **yucky**, **nap**, **open** (dataset variant unknown). LOOK and SEE are
very similar; the recognizer may confuse them.

## Unused dataset signs worth adding later

Useful for adult conversation and present in the dataset: `sick`, `better`, `same`, `think`, `now`,
`yesterday`, `who`, `talk`, `hear`, `listen`, `say`, `wait`, `stay`, `give`, `have`, `haveto`, `can`, `will`,
`not`, `mom`, `dad`, `brother`, `aunt`, `uncle`, `person`, `minemy`, `yourself`, `weus`, `hesheit`, `water`,
`sleep`, `callonphone`, `quiet`, `read`, `book`, `car`, `night`, `pizza`, `snack`. Good material for a second
chapter (e.g. "Theo is sick", "Calling Grandma", "Book club").

## Gaps: everyday signs NOT in the dataset (cannot be checked)

These are among the most important signs for real conversation and the dataset does not contain them. Be
honest with the user about this; plan a "teach-only, not checked" mode (show demo/hint, learner self-confirms).

**Introductions**: NAME, MEET, NICE (NICE-TO-MEET-YOU), I/ME, YOU (pointing; `yourself` exists, plain YOU
does not), FRIEND, NEIGHBOR, WELCOME, DEAF, HEARING, SIGN / ASL, LEARN, TEACHER.

**Questions**: WHAT, HOW (HOW-ARE-YOU), WHEN, WHICH, HOW-MUCH. (WHERE, WHO, WHY exist.)

**Conversation repair**: SORRY, EXCUSE-ME, AGAIN / REPEAT, SLOW, UNDERSTAND, KNOW / DON'T-KNOW, HELP.

**Core verbs and adjectives**: WANT, NEED, LOVE, GOOD, OK, LIVE, WORK, BUY, PAY. (`like`, `have`, `haveto`,
`can`, `will`, `better`, `bad` exist.)

**Everyday nouns**: FAMILY, SISTER, SCHOOL, MONEY, COFFEE, TEA, BATHROOM (only the childish `potty`), PHONE
(only `callonphone`), WEATHER, COLD.

**Time**: TODAY, DAY, WEEK. (TOMORROW, YESTERDAY, MORNING, NIGHT, NOW, LATER exist.)

Workarounds used: EAT is the same sign as FOOD (`food`); HI is HELLO; GOODBYE is BYE; "I'm OK" uses FINE.
