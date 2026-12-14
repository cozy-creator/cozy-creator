# Editable motion guide · Salt Flat

[Tracker xs-239](https://github.com/cozy-creator/tracker/blob/master/tracker/cross-cutting/xs-239-blender-blocking.md) explores blocking an original shot in stock Blender. The editable scene and a silent reference movie travel separately. Only the movie needs to reach the inference worker.

The [shot](shot.json) uses zero-based presentation frame numbers and half-open intervals. At 24 fps the gold-spotted ray crosses behind the pillar during [72, 96). The courier takes off at 168 and touches down at 252. The second revision moves the landing to 258. The output is 360 frames at 672 × 384, matching the aspect of a 1344 × 768 delivery. The 15-second reference excludes model-specific tail frames.

The camera tracks in meters. The orthographic projection makes it easy to compare motion without perspective changing the actor's size. Preserve the first scene and its rendered guide when revising.
