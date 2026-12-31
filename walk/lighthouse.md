# global_layer

context:A wide aerial view of a lighthouse on a rock in a winter storm at dusk.
description:Huge waves break against a lighthouse on a dark rock and white spray climbs its whole height while its lamp turns, in a slow aerial arc with heavy grey-green sea, strong but detailed contrast and deep focus.

## aesthetics

style:cinematic nature documentary
contrast:strong with detail in the dark water
saturation:muted and natural
color_scheme:grey-green sea, white foam, a white tower with a red lamp room, a violet-grey sky
mood_atmosphere:majestic and wild

## audio_baseline

ambience:roaring wind, deep booming surf, hissing spray

## objects_static

### objects_static1

object_id:<object 1>
description:a tall lighthouse on a rock
shape_and_color:a round white tower with a red lamp room and a black gallery
texture:weathered painted stone, wet and shining
relative_size:about half the frame height
position:right of center on a black rock
orientation:upright, its lamp room at the top

### objects_static2

object_id:<object 2>
description:storm waves
shape_and_color:long grey-green swells with white crests
texture:heavy water, streaks of foam
relative_size:the tallest reach the height of the lamp room
position:rolling in from frame left
orientation:moving from left to right

## video_metadata

duration:10.0
aspect_ratio:16:9

## lighting_baseline

conditions:dusk under low storm clouds, a pale band of light at the horizon
direction:soft light from the horizon behind the tower, the turning lamp as a second source
shadows:soft with readable detail in the water
source_consistency:the sky slowly keeps its violet-grey tone, the lamp turns at an even pace

## environment_baseline

background_setting:open sea to the horizon, low torn clouds, rain curtains in the distance

## camera_cinematography

overall_camera_style:one slow continuous aerial arc around the tower
default_depth_of_field:deep, sea and tower both sharp
lens_focal_length:28mm

# dynamic_layer

## timeline_segments

### timeline_segments1

#### segment_basic_info

timestamp_range:00:00.0-00:05.0
segment_description:From the air the camera circles slowly around the lighthouse as a long swell rolls in from the left, rises in front of the rock and breaks, throwing a white fan of spray up the whole height of the tower.
active_background:rows of waves follow each other to the horizon, clouds move quickly

##### camera_delta

focus:the tower and the breaking wave, both sharp
camera_position:at the height of the lamp room, sixty meters away
composition:wide shot, tower right of center, sea filling the left

###### camera_movement

type:arc
direction:clockwise around the tower
intensity:slow and smooth

#### objects

##### objects1

object_id:<object 1>
timestamp:00:00.0-00:05.0
number_of_objects:1

###### dynamic_state

state_change:the tower stands still while water runs down its white wall
motion_detail:sheets of water slide down the stone

###### spatial_position

location:right of center
relative_size:about half the frame height
orientation:upright

##### objects2

object_id:<object 2>
timestamp:00:00.0-00:05.0
number_of_objects:1

###### dynamic_state

state_change:one great wave rises, breaks on the rock and turns into spray
motion_detail:the crest curls, bursts against the rock and climbs as a white fan, then falls back as heavy rain

###### spatial_position

location:from the left edge to the rock
relative_size:as tall as the tower at its peak
orientation:moving left to right

#### causal_events

##### causal_events1

event_id:event 1
timestamp_range:00:02.6-00:05.0
trigger:the wave hits the rock
effect_outcome:spray climbs the tower and falls back

#### audio

##### special_audio_events

###### special_audio_events1

timestamp:00:02.8
sound_description:a deep boom like thunder, followed by hissing spray
visual_sync:the wave hits the rock

### timeline_segments2

#### segment_basic_info

timestamp_range:00:05.0-00:10.0
segment_description:The spray falls away, the red lamp room comes out of the mist and its beam sweeps across the dark water toward the camera, while the arc goes on and a second, even larger wave gathers and breaks behind the tower.
active_background:rain curtains drift along the pale horizon

##### camera_delta

focus:the lamp room and the sea behind it
camera_position:slightly above the lamp room, fifty meters away
composition:wide shot, tower at center against the pale horizon

###### camera_movement

type:arc
direction:clockwise, rising a little
intensity:slow and smooth

#### objects

##### objects1

object_id:<object 1>
timestamp:00:05.0-00:10.0
number_of_objects:1

###### dynamic_state

state_change:the lamp beam sweeps once across the water and over the camera
motion_detail:a soft white cone of light turning through the spray

###### spatial_position

location:center
relative_size:about half the frame height
orientation:upright

##### objects2

object_id:<object 2>
timestamp:00:05.0-00:10.0
number_of_objects:1

###### dynamic_state

state_change:a second larger wave breaks behind the tower
motion_detail:the foam spreads on both sides of the rock and runs off in white streams

###### spatial_position

location:behind the tower
relative_size:wider than the rock
orientation:moving left to right

#### audio

##### special_audio_events

###### special_audio_events1

timestamp:00:08.0
sound_description:a second boom, deeper and longer
visual_sync:the wave breaks behind the tower
