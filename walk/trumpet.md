# global_layer

context:A 30-second short film at night in four shots joined by hard cuts: a courier brings a forgotten trumpet to a jazz club just in time.
description:A motorcycle courier rides through a rainy neon-lit city, runs through the narrow kitchen of a jazz club, hands a black trumpet case to a nervous musician backstage, and then watches from the crowd as he plays on the small stage; the same courier and the same musician keep their faces and clothes in every shot, with wet reflections, warm club light, natural skin and open shadow detail.

## aesthetics

style:contemporary cinematic drama
contrast:strong lights with readable shadows
saturation:natural with saturated neon reflections
color_scheme:wet black asphalt, red and cyan neon, amber stage light, a red leather jacket, a pale blue suit
mood_atmosphere:urgent, then joyful

## audio_baseline

ambience:steady rain and city traffic, then a busy kitchen, then a murmuring club

### dialogue

language:English

speaker_tags:<subject 1>

## objects_static

### objects_static1

object_id:<object 1>
description:a black trumpet case
shape_and_color:a small rectangular black case with two brass latches and a white sticker
texture:worn leather
relative_size:as long as a forearm and hand
position:strapped to the courier's back, later in her hand, then in his
orientation:upright

### objects_static2

object_id:<object 2>
description:a brass trumpet
shape_and_color:a golden brass trumpet with three valves
texture:polished brass
relative_size:as long as his forearm
position:in the musician's hands in the last shot
orientation:pointing slightly upward toward frame right

## video_metadata

duration:30.0
aspect_ratio:16:9

## lighting_baseline

conditions:neon signs and headlights in the rain, later white kitchen light, a dim bulb backstage, amber spotlights on the stage
direction:side light from signs and lamps, a warm spotlight from above in the last shot
shadows:soft edged with readable detail
source_consistency:each shot keeps its own light from beginning to end

## environment_baseline

background_setting:a rainy city street at night, a narrow restaurant kitchen, a small dressing room with a mirror, and a full jazz club with a low stage

## alive_subjects_static

### alive_subjects_static1

subject_id:<subject 1>
description:a motorcycle courier in a red leather jacket
position:at frame center in shots one and two
orientation:facing the direction she moves

#### visual_attributes

gender:female
ethnicity:Black British
age_group:late twenties
facial_features:short natural black hair, a gap between her front teeth, lively dark eyes
clothing:a red leather jacket, black trousers, black boots
appearance_details:an open-face white helmet in shot one, bare head afterwards

### alive_subjects_static2

subject_id:<subject 2>
description:a trumpet player in a pale blue suit
position:backstage in shot three, on the stage in shot four
orientation:facing camera

#### visual_attributes

gender:male
ethnicity:Korean
age_group:early sixties
facial_features:silver hair combed back, thin moustache, tired kind eyes
clothing:a pale blue suit, a white shirt and a narrow black tie
appearance_details:a white handkerchief in the breast pocket

## camera_cinematography

overall_camera_style:fast stabilized tracking in the first two shots, a still two-shot, then a slow arc on the stage
default_depth_of_field:moderate, faces sharp
lens_focal_length:35mm

# dynamic_layer

## timeline_segments

### timeline_segments1

#### segment_basic_info

timestamp_range:00:00.0-00:07.0
segment_description:Shot 1: the camera races beside the courier as she rides a black motorcycle through a rainy street at night, leans into a curve and speeds past glowing signs while spray flies up from the wheels.
active_background:shop signs in red and cyan streak past, headlights shine on the wet asphalt

##### camera_delta

focus:the courier on her motorcycle
camera_position:waist height, two meters beside her
composition:full shot, rider and motorcycle in the central third

###### camera_movement

type:tracking
direction:forward and to the right at her speed
intensity:fast and smooth

#### objects

##### objects1

object_id:<object 1>
timestamp:00:00.0-00:07.0
number_of_objects:1

###### dynamic_state

state_change:stays strapped to her back
motion_detail:shakes slightly with the ride

###### spatial_position

location:on her back
relative_size:small
orientation:upright

#### alive_subjects

##### alive_subjects1

subject_id:<subject 1>
timestamp:00:00.0-00:07.0
number_of_subjects:1

###### spatial_position

location:center of the frame
relative_size:rider and motorcycle, two thirds of the frame height
orientation:in profile, facing right

###### action

primary_action:riding fast and leaning into a curve
body_configuration:bent low over the handlebar, knees against the tank
motion_detail:the motorcycle tilts to the right, holds the curve and comes upright again
interaction:both hands on the handlebar, boots on the pegs
facial_expression:focused, eyes narrowed against the rain

#### audio

##### special_audio_events

###### special_audio_events1

timestamp:00:03.6
sound_description:the engine rises to a higher pitch and tires hiss through water
visual_sync:she leans into the curve and speeds up

### timeline_segments2

#### segment_basic_info

timestamp_range:00:07.0-00:13.0
segment_description:Shot 2, after a hard cut: the camera runs backward through a narrow bright restaurant kitchen as the courier, now without helmet, runs toward it with the black case in her right hand and slips sideways between two cooks who lift their pans out of her way.
active_background:steel counters and hanging pots on both sides, steam rises, a flame flares in a pan

##### camera_delta

focus:the courier's face
camera_position:chest height, two meters in front of her
composition:medium full shot, courier at center, exactly two cooks, one on each side

###### camera_movement

type:tracking
direction:backward through the kitchen at her speed
intensity:fast and smooth

#### objects

##### objects1

object_id:<object 1>
timestamp:00:07.0-00:13.0
number_of_objects:1

###### dynamic_state

state_change:swings in her right hand
motion_detail:swings back and forth with her steps

###### spatial_position

location:at her right hip
relative_size:small
orientation:horizontal

#### alive_subjects

##### alive_subjects1

subject_id:<subject 1>
timestamp:00:07.0-00:13.0
number_of_subjects:1

###### spatial_position

location:center, running toward the camera
relative_size:from the knees up, most of the frame height
orientation:facing camera

###### action

primary_action:running and turning sideways between two cooks
body_configuration:torso turned to the left for a moment, the case held close
motion_detail:quick strides, one sideways slip between the cooks, then straight on
interaction:right hand around the handle of the black case
facial_expression:out of breath, determined, a flash of a grin

#### audio

##### special_audio_events

###### special_audio_events1

timestamp:00:09.8
sound_description:a pan clatters and a flame hisses
visual_sync:a cook lifts his pan out of the way

### timeline_segments3

#### segment_basic_info

timestamp_range:00:13.0-00:21.0
segment_description:Shot 3, after a hard cut: in a small dressing room exactly two people stand face to face, the courier at frame left and the trumpet player in the pale blue suit at frame right; she holds out the black case, he takes it with both hands, breathes out and they speak one short line each.
active_background:a mirror with a few warm bulbs behind them, a coat on a hook

##### camera_delta

focus:both faces
camera_position:eye level, one and a half meters away
composition:two-shot, courier at left, musician at right, the case between them

###### camera_movement

type:static
direction:none
intensity:none

#### objects

##### objects1

object_id:<object 1>
timestamp:00:13.0-00:21.0
number_of_objects:1

###### dynamic_state

state_change:goes from her hand into his
motion_detail:one short even movement

###### spatial_position

location:center between them
relative_size:small
orientation:horizontal

#### alive_subjects

##### alive_subjects1

subject_id:<subject 1>
timestamp:00:13.0-00:21.0
number_of_subjects:1

###### spatial_position

location:left third
relative_size:from the waist up
orientation:in profile, facing right

###### action

primary_action:holding out the case and speaking
body_configuration:right arm stretched out, shoulders rising and falling with her breath
motion_detail:the case moves from her hand into his, then her arm drops
interaction:right hand gives him the case
facial_expression:breathless, smiling

##### alive_subjects2

subject_id:<subject 2>
timestamp:00:13.0-00:21.0
number_of_subjects:1

###### spatial_position

location:right third
relative_size:from the waist up
orientation:in profile, facing left

###### action

primary_action:taking the case with both hands and answering
body_configuration:leaning forward slightly
motion_detail:both hands close around the case and draw it to his chest
interaction:both hands on the case
facial_expression:relief spreads over his face

#### causal_events

##### causal_events1

event_id:event 1
timestamp_range:00:13.6-00:15.4
trigger:she holds out the case
effect_outcome:he takes it with both hands

#### audio

##### dialogue_lines

###### dialogue_lines1

timestamp:00:14.6-00:16.8
speaker:<subject 1>
text:You left it in the taxi.
delivery:breathless, close to the microphone

###### dialogue_lines2

timestamp:00:17.8-00:20.2
speaker:<subject 2>
text:Then tonight I play for you.
delivery:quiet, deep and grateful

### timeline_segments4

#### segment_basic_info

timestamp_range:00:21.0-00:30.0
segment_description:Shot 4, after a hard cut: on the small stage in amber light the trumpet player in the pale blue suit raises the golden trumpet and plays a bright rising melody with full cheeks, a bassist and a drummer play behind him, and as the camera arcs around him the courier in the red jacket comes into view in the first row, laughing and clapping in time.
active_background:a full dark room with small table lamps, faces turned to the stage

##### camera_delta

focus:the trumpet player, then the courier
camera_position:chest height, two meters from the stage
composition:medium shot, musician at center, audience behind him at the end of the arc

###### camera_movement

type:arc
direction:clockwise around the musician
intensity:slow and smooth

#### objects

##### objects1

object_id:<object 2>
timestamp:00:21.0-00:30.0
number_of_objects:1

###### dynamic_state

state_change:shines in the spotlight
motion_detail:rises and sways with him

###### spatial_position

location:center
relative_size:as long as his forearm
orientation:slightly upward

#### alive_subjects

##### alive_subjects1

subject_id:<subject 2>
timestamp:00:21.0-00:30.0
number_of_subjects:1

###### spatial_position

location:center on the stage
relative_size:from the hips up, most of the frame height
orientation:in three quarter view, facing right

###### action

primary_action:playing the trumpet
body_configuration:upright, elbows lifted, trumpet raised
motion_detail:his fingers press the valves in quick order, his cheeks fill, his upper body sways with the melody
interaction:both hands on the trumpet, lips at the mouthpiece
facial_expression:eyes closed, happy

##### alive_subjects2

subject_id:<subject 1>
timestamp:00:21.0-00:30.0
number_of_subjects:1

###### spatial_position

location:in the first row behind him, right of center in the last three seconds
relative_size:small, head and shoulders
orientation:facing the stage

###### action

primary_action:clapping in time and laughing
body_configuration:standing between seated guests
motion_detail:hands meet on every beat
interaction:her palms clap together
facial_expression:a wide open laugh

#### audio

##### special_audio_events

###### special_audio_events1

timestamp:00:21.4
sound_description:a bright trumpet melody starts over upright bass and brushed drums
visual_sync:he lifts the trumpet and plays

###### special_audio_events2

timestamp:00:27.6
sound_description:clapping in time joins the music
visual_sync:the courier claps in the first row
