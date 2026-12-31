# Ideogram 4.6 without a language model: plain words or its JSON

Written on 2026-12-31, before any picture was made. cl-1924.

**The question:** what should somebody get who has no Qwen4: their short text as it is, or the same text put into Ideogram's JSON by a template that adds nothing? No Qwen4 is in it.

**What runs:** 8 short texts × 2 seeds × 2 ways, 32 pictures at 2 MP, the same seeds for both ways, the two ways in turns.

- `plain`: the text as it's typed.
- `json`: `high_level_description` is the text, word for word; each quoted part of it is a `text` element; `background` is empty. Nothing else (`form` in `words.py`).

**What decides**

1. Counted blind, as in the guides' comparison: each thing in `has` is there or not, half is not; a fault in hands, faces or letters is noted.
2. Paul's choice on the blind page: left, right or no difference.

- **JSON goes in** if it has at least three named things more over its 16 pictures and Paul doesn't choose plain words more often.
- **Plain words stay** in every other case: they're there already and need no code.

It runs as a guest after the guides' comparison (`a32fb658fd8d15243`), on their card, with their settings: `ideogram-4-6/image`, 2 MP, steps and model as they are by default.

If the time ends before all 8 texts are through, the bounds go down with the number of pairs: at least one named thing more for every five pictures, and with fewer than 5 texts nothing is decided.

16 pictures each can show a clear difference and no small one. That's said with the result.
