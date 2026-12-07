# Content schema — `app/src/content/scenes.json`

Owned by the content agent. The app loads ONE file from this folder at build time, in this order of preference:
`scenes.json`, `story.json`, any other `*.json`, and finally `scenes.placeholder.json`
(a tiny test file owned by the app agent — do not edit it).

```jsonc
{
  "version": 1,

  // Per-sign metadata. Keys MUST be sign names from the dataset's 250-sign list
  // (data/sign_to_prediction_index_map.json), spelled exactly (e.g. "thankyou", "minemy", "TV").
  // Every sign used by any step must appear here.
  "signs": {
    "hello": {
      "label": "hello",                     // required: English word shown to the player
      "hint": "Flat hand at your forehead, then move it out — like a small salute.", // required, 1 short sentence
      "emoji": "👋"                         // optional
    }
  },

  // Scenes are played (and unlocked) in array order: finishing scene N unlocks scene N+1.
  "scenes": [
    {
      "id": "first-day",                    // required, unique, kebab-case
      "title": "First Day in Town",         // required
      "emoji": "🏡",                        // optional, shown on the map
      "summary": "Meet your new neighbour.",// required, one line for the map card
      "steps": [
        // A step WITHOUT "sign" is plain narration/dialogue: the player just presses Next.
        { "speaker": "Narrator", "text": "You step off the bus into a sunny little town." },
        { "speaker": "Maya", "text": "A woman with a big smile waves at you." },

        // A step WITH "sign" is a turn: the story stops until the player performs that sign.
        {
          "speaker": "Maya",                // optional; omit or "Narrator" for narration
          "text": "Maya signs HELLO and waits for you to answer.", // required: dialogue / narration
          "gloss": "HELLO",                 // optional: ASL gloss of what is being signed (shown as a chip)
          "sign": "hello",                  // the dataset sign name the player must perform
          "prompt": "Say hello back!",      // optional: instruction on the 'Your turn' card
          "after": "Maya laughs. \"Nice to meet you!\"" // optional: line shown after success
        }
      ]
    }
  ]
}
```

Accepted aliases (so either style works)
- top level: optional `"title"` (story name shown on the map page).
- step: `"line"` = `"text"`.
- scene: `"setting"` = `"summary"`; `"intro"` (optional) is shown as an opening narration step;
  `"unlockAfter"`: scene id that must be finished first, `null` = unlocked from the start
  (default when omitted: the previous scene in the array).
- sign entry: `"english"` = `"label"`; extra fields such as `"category"` are ignored.

Rules
- Keep `text` short (≤ 160 characters) — it is shown in a speech bubble.
- Use only one `sign` per step. Single-word dataset signs only (no fingerspelling, no sentences).
- `speaker` is free text; the app shows a coloured avatar with its first letter. "You" is allowed for
  narration of what the player does.
- Plain JSON (no comments) in the real file.
- Demo animations come from `public/demos/<sign>.json` (ML/data agent); a missing demo is shown as
  "No demo recording for this sign yet", so content never breaks because of it.
