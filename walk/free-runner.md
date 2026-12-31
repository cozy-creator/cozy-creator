# global_layer

context:A single continuous take on the flat roofs of an old town in early morning light.
description:A free runner sprints across a roof, vaults a low wall, leaps a gap between two buildings, rolls on landing and runs on, followed by a fast stabilized camera at waist height, in clear morning light with crisp natural color and deep focus.

## aesthetics

style:realistic action film
contrast:moderate to strong with open shadow detail
saturation:natural and clean
color_scheme:terracotta roofs, pale plaster walls, a teal jacket against a soft gold sky
mood_atmosphere:fast, light-footed and exhilarating

## audio_baseline

ambience:quick footsteps on gravel, steady breathing, wind, distant pigeons

## objects_static

### objects_static1

object_id:<object 1>
description:a low plaster parapet wall
shape_and_color:a knee-high white wall
texture:rough plaster with small cracks
relative_size:as high as his knee
position:across the middle of the roof
orientation:across the running direction

### objects_static2

object_id:<object 2>
description:the gap between the two buildings
shape_and_color:an open space of about three meters above a narrow lane
texture:deep shade below, sunlit edges
relative_size:about twice his height wide
position:after the first roof
orientation:across the running direction

## video_metadata

duration:10.0
aspect_ratio:16:9

## lighting_baseline

conditions:low clear morning sun with a thin haze over the town
direction:key from behind camera right, bright sky fill
shadows:long and crisp with readable detail
source_consistency:the sun keeps the same height and warmth for the full clip

## environment_baseline

background_setting:an old town of terracotta roofs, chimneys, washing lines and a bell tower in the distance

## alive_subjects_static

### alive_subjects_static1

subject_id:<subject 1>
description:a free runner in a teal jacket
position:in the center of the frame, running away from camera and to the right
orientation:three quarter view from behind

#### visual_attributes

gender:male
ethnicity:North African
age_group:late twenties
facial_features:short black curls, lean face, short beard
clothing:a teal windbreaker, dark grey running trousers and white shoes
appearance_details:a thin red wristband on the left arm

## camera_cinematography

overall_camera_style:one continuous stabilized tracking shot at waist height, always at his speed
default_depth_of_field:deep, runner and roofs both sharp
lens_focal_length:24mm

# dynamic_layer

## timeline_segments

### timeline_segments1

#### segment_basic_info

timestamp_range:00:00.0-00:04.0
segment_description:The camera runs beside him at waist height as the free runner sprints over the gravel roof, plants his left hand on the low wall and vaults it with both legs swinging through to the side, landing in full stride.
active_background:chimneys and washing lines slide past, pigeons rise from the roof edge

##### camera_delta

focus:the runner, sharp
camera_position:waist height, two meters to his left
composition:full body, runner in the central third

###### camera_movement

type:tracking
direction:forward and to the right at his speed
intensity:fast and smooth

#### alive_subjects

##### alive_subjects1

subject_id:<subject 1>
timestamp:00:00.0-00:04.0
number_of_subjects:1

###### spatial_position

location:center of the frame
relative_size:full body, about two thirds of the frame height
orientation:in profile, facing right

###### action

primary_action:sprinting and vaulting the low wall in one motion
body_configuration:torso leaning forward, elbows bent, knees high, legs together over the wall
motion_detail:eight quick strides, the left hand presses on the wall, legs swing over it, the right foot lands first
interaction:left palm presses flat on the wall for an instant
facial_expression:focused, breathing through the mouth

#### audio

##### special_audio_events

###### special_audio_events1

timestamp:00:02.6
sound_description:a hand slaps on plaster, then two quick steps on gravel
visual_sync:his palm meets the wall and his feet land

### timeline_segments2

#### segment_basic_info

timestamp_range:00:04.0-00:10.0
segment_description:He speeds up to the edge, leaps high across the gap with his arms spread, lands on the lower roof, rolls once over his right shoulder, comes up running and moves away toward the bell tower as the camera rises over the roofs.
active_background:the narrow lane passes below, the town opens up behind the second roof

##### camera_delta

focus:the runner, sharp
camera_position:waist height at the edge, then rising to three meters
composition:full body, the gap visible below him, then a wide view of the town

###### camera_movement

type:tracking and rising
direction:forward across the gap, then up
intensity:fast, then easing

#### alive_subjects

##### alive_subjects1

subject_id:<subject 1>
timestamp:00:04.0-00:10.0
number_of_subjects:1

###### spatial_position

location:center of the frame
relative_size:full body, getting smaller in the last two seconds
orientation:seen from behind and to the side

###### action

primary_action:leaping the gap, rolling once and running on
body_configuration:arms spread and knees drawn up in the air, then curled over the right shoulder, then upright
motion_detail:one long push off the right foot, a clear moment in the air, both feet land, one round forward roll, then even strides
interaction:his right shoulder and back roll over the gravel
facial_expression:eyes wide in the air, then a quick grin

#### causal_events

##### causal_events1

event_id:event 1
timestamp_range:00:04.6-00:06.6
trigger:he pushes off the roof edge
effect_outcome:he crosses the gap and lands on the lower roof

#### audio

##### special_audio_events

###### special_audio_events1

timestamp:00:05.2
sound_description:a sharp breath and rushing air
visual_sync:he leaves the edge

###### special_audio_events2

timestamp:00:06.4
sound_description:a dull landing and gravel scattering
visual_sync:his feet and shoulder meet the roof
