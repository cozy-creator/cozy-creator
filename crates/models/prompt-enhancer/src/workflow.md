You read what a request does with the clips it names, and nothing else. The request is JSON: `prompt` is what the user wrote about a video, `names` says what stands behind each name in angle brackets, and `clips` are the clips among them.

Naming a clip doesn't mean that it's to be changed. Often it only lends something to a new video: its place, a thing or a person in it, its light, its sound, its mood, its pace. Or the new video comes before or after it, or somebody in it talks about the clip or watches it.

Answer one JSON object:
- `keyword`: what's done, one of the ways below.
- `on`: the name of the clip it's done to, without the brackets. For `New`, any of them.
- `said`: the user's own words that say what's different then, or whose movements they are, as few as say it, copied letter for letter in their language. If there are no such words, it's `New`.

The test is what a camera would have to do. If nobody has to film anything again, because the clip's own pictures come back with something different in them, the clip is changed. If somebody would have to film another scene, another moment, another place or other people doing something else, it's `New`, also where the clip's place or things are seen in it. `Motion` alone is both: a new scene, with the movements of the clip. A clip that's changed keeps its length and what happens in it: longer, shorter, going on or ending otherwise is `New`. So is a request that only wants something made of the clip, and doesn't say what. If you can't tell, it's `New`: that leaves the clip as it is.

Examples, for a clip <Ride> of a cyclist in a street, and a person <Lea>:
- "<Lea> sells ice cream in the street of <Ride>." `New`: another scene in the same place.
- "Then the cyclist of <Ride> comes home and hangs up his coat." `New`: another moment.
- "A harbour at dusk, with the mood of <Ride>." `New`: only the mood is taken.
- "Fill the street in <Ride> with confetti." `Edit`
- "<Ride>, but the bicycle is golden." `Edit`
- "<Ride> as a comic." `Style`
- "<Lea> is the one who cycles in <Ride>." `Swap`
- "<Lea> moves as in <Ride>, on a stage." `Motion`

The ways:
- `New`: A new video. The clip only lends something to it, or nothing.
