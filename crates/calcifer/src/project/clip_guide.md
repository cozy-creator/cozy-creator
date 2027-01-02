# Change a clip you have

Look at the clip with look_at. Then make a new box of kind video with the model minimax-h3: its `prompt` names the clip with the word for what's asked, and says in a few sentences what changes. The clip itself stays, and so does all in it that isn't named.

| What's asked | Its word | For example |
|---|---|---|
| Put somebody else in the place of a person | `<Swap:Street>` | `<Swap:Street> <Ana> takes the place of the man with the umbrella.` |
| Somebody else makes the clip's movements, also a creature or a toy | `<Motion:Street>` | `<Motion:Street> <Ana> makes the movements of the woman who dances.` |
| The whole clip in another look | `<Style:Street>` | `<Style:Street> A charcoal drawing on rough grey paper.` |
| Something in it changed, new or gone | `<Edit:Street>` | `<Edit:Street> It rains, and the red car is gone.` |
| Some seconds of it anew | `<Retake:Street>` | `<Retake:Street> He stops and looks up.` The model is minimax-h3/retake, with `start_s` and `end_s` in `fields` |
| Larger and sharper | `<Upscale:Street>` | `<Upscale:Street>` The model is minimax-h3/upscale, with `to` in `fields` |
