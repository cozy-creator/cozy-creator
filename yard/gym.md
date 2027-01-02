# global_layer

context:A single continuous take of 30 seconds in an old brick boxing gym in the evening.
description:A boxer in a grey tank top hits the red pads that her older trainer holds up, first slowly, then in a fast combination, ducks under his swinging arm, hits again, stops out of breath, laughs and taps her gloves against his pads, all in one unbroken shot circling around them with warm lamp light, natural color and open shadow detail.

## aesthetics

style:naturalistic sports documentary
contrast:moderate with open shadow detail
saturation:natural with one strong red
color_scheme:dark brick, worn brown leather, warm lamp light, bright red pads, white hand wraps
mood_atmosphere:focused, sweaty and good-humoured

## audio_baseline

ambience:a low hum of lamps, shoes squeaking on canvas, a heavy bag thudding somewhere behind

### dialogue

language:English

speaker_tags:<subject 1> | <subject 2>

## objects_static

### objects_static1

object_id:<object 1>
description:a pair of boxing gloves
shape_and_color:rounded white leather gloves with black laces
texture:creased matte leather
relative_size:each as large as her face
position:on the boxer's hands
orientation:raised in front of her chin

### objects_static2

object_id:<object 2>
description:a pair of curved trainer pads
shape_and_color:flat oval bright red pads
texture:scuffed leather
relative_size:a little larger than the gloves
position:on the trainer's hands
orientation:facing the boxer

### objects_static3

object_id:<object 3>
description:a boxing ring
shape_and_color:a grey canvas floor inside three white ropes
texture:stained canvas, taped ropes
relative_size:fills the lower half of the frame
position:under and around both
orientation:level

## video_metadata

duration:30.0
aspect_ratio:16:9

## lighting_baseline

conditions:warm hanging lamps above the ring
direction:from above, with a cool window glow at the back
shadows:soft edged with readable faces
source_consistency:the same warm lamps for the whole clip

## environment_baseline

background_setting:a brick hall with hanging heavy bags, a wall clock and a tall dusky window

## alive_subjects_static

### alive_subjects_static1

subject_id:<subject 1>
description:a boxer in a grey tank top
position:inside the ring at frame left
orientation:facing the trainer

#### visual_attributes

gender:female
ethnicity:Brazilian
age_group:early thirties
facial_features:strong cheekbones, dark brown eyes, black curly hair tied in a high bun
clothing:a grey tank top, black shorts with a white stripe, black boxing shoes
appearance_details:a small swallow tattoo on her right shoulder, sweat on her forehead

### alive_subjects_static2

subject_id:<subject 2>
description:an older trainer in a faded blue tracksuit top
position:inside the ring at frame right
orientation:facing the boxer

#### visual_attributes

gender:male
ethnicity:Irish
age_group:mid sixties
facial_features:weathered face, a bent nose, bright blue eyes, cropped white hair
clothing:a faded blue tracksuit top with a zip, grey trousers
appearance_details:a white towel over his left shoulder

## camera_cinematography

overall_camera_style:one unbroken stabilized shot that circles slowly around both at chest height
default_depth_of_field:moderate, both bodies sharp, the hall softer
lens_focal_length:35mm

# dynamic_layer

## timeline_segments

### timeline_segments1

#### segment_basic_info

timestamp_range:00:00.0-00:08.0
segment_description:The camera circles slowly as the boxer bounces on her toes and hits the red pads with a left, a right, a pause, and again a left and a right, while the trainer steps back one pace with each pair and calls out to her.
active_background:a heavy bag sways in the background

##### camera_delta

focus:both faces and the gloves
camera_position:chest height, three meters away
composition:medium wide shot, boxer at left, trainer at right

###### camera_movement

type:arc
direction:from left to right around them
intensity:slow and smooth

#### objects

##### objects1

object_id:<object 1>
timestamp:00:00.0-00:08.0
number_of_objects:1

###### dynamic_state

state_change:left glove, then right glove strike the pads, twice
motion_detail:short straight punches that come back to her chin

###### spatial_position

location:between both
relative_size:small
orientation:toward the pads

#### alive_subjects

##### alive_subjects1

subject_id:<subject 1>
timestamp:00:00.0-00:08.0
number_of_subjects:1

###### spatial_position

location:left
relative_size:the whole body
orientation:in profile, facing right

###### action

primary_action:bouncing and hitting left, right, then left, right
body_configuration:knees soft, chin down, hands high
motion_detail:each arm stretches fully and comes straight back, hips turn with it
interaction:gloves against the pads
facial_expression:concentrated, breathing through the nose

##### alive_subjects2

subject_id:<subject 2>
timestamp:00:00.0-00:08.0
number_of_subjects:1

###### spatial_position

location:right
relative_size:the whole body
orientation:in profile, facing left

###### action

primary_action:holding the pads and stepping back
body_configuration:light on his feet, elbows close
motion_detail:both pads meet each punch halfway
interaction:pads against the gloves
facial_expression:alert, encouraging

#### audio

##### dialogue_lines

###### dialogue_lines1

timestamp:00:04.6-00:06.8
speaker:<subject 2>
text:Hands up. Good. Again!
delivery:rough and loud, short words

##### special_audio_events

###### special_audio_events1

timestamp:00:01.6
sound_description:two sharp slaps of leather
visual_sync:gloves hit the pads

### timeline_segments2

#### segment_basic_info

timestamp_range:00:08.0-00:16.0
segment_description:She speeds up into a fast combination of six punches, left, right, left, right, left, right, the pads jump with every hit, drops of sweat fly from her hair, and the camera keeps circling until it looks over the trainer's shoulder at her face.
active_background:the lamps slide past above them

##### camera_delta

focus:her face between the gloves
camera_position:chest height, two meters away
composition:medium shot over the trainer's right shoulder

###### camera_movement

type:arc
direction:on around them to the trainer's side
intensity:smooth, a little faster

#### objects

##### objects1

object_id:<object 2>
timestamp:00:08.0-00:16.0
number_of_objects:1

###### dynamic_state

state_change:both pads jump back with each hit and return
motion_detail:fast and regular

###### spatial_position

location:foreground right
relative_size:large
orientation:facing her

#### alive_subjects

##### alive_subjects1

subject_id:<subject 1>
timestamp:00:08.0-00:16.0
number_of_subjects:1

###### spatial_position

location:center
relative_size:from the waist up
orientation:facing the camera

###### action

primary_action:hitting six fast straight punches
body_configuration:leaning in, shoulders rolling
motion_detail:fast alternating arms, both gloves return to her chin
interaction:gloves against the pads
facial_expression:fierce, teeth on the mouthguard line

##### alive_subjects2

subject_id:<subject 2>
timestamp:00:08.0-00:16.0
number_of_subjects:1

###### spatial_position

location:right foreground
relative_size:shoulder and back of the head
orientation:with his back to the camera

###### action

primary_action:catching every punch with the pads
body_configuration:braced, one foot behind
motion_detail:the arms give way slightly with each hit
interaction:pads against the gloves
facial_expression:turned away

#### audio

##### special_audio_events

###### special_audio_events1

timestamp:00:09.0
sound_description:six fast slaps of leather in an even rhythm
visual_sync:the combination

### timeline_segments3

#### segment_basic_info

timestamp_range:00:16.0-00:23.0
segment_description:The trainer swings his left pad in a wide slow arc over her head, she ducks low under it with bent knees, comes up on the other side and answers with one hard right that pushes him back a step.
active_background:ropes and brick wall behind them

##### camera_delta

focus:her whole body
camera_position:chest height, three meters away
composition:medium wide shot, both in profile

###### camera_movement

type:arc
direction:on around them, then slowing
intensity:slow and smooth

#### objects

##### objects1

object_id:<object 2>
timestamp:00:16.0-00:20.0
number_of_objects:1

###### dynamic_state

state_change:the left pad passes over her head
motion_detail:one wide arc from right to left

###### spatial_position

location:upper half
relative_size:medium
orientation:flat

#### alive_subjects

##### alive_subjects1

subject_id:<subject 1>
timestamp:00:16.0-00:23.0
number_of_subjects:1

###### spatial_position

location:center left
relative_size:the whole body
orientation:in profile, facing right

###### action

primary_action:ducking under the pad and hitting one hard right
body_configuration:deep in the knees, then rising
motion_detail:she sinks, shifts her weight to the left foot, rises and drives the right arm forward from the hip
interaction:right glove deep into the right pad
facial_expression:quick and playful, then determined

##### alive_subjects2

subject_id:<subject 2>
timestamp:00:16.0-00:23.0
number_of_subjects:1

###### spatial_position

location:center right
relative_size:the whole body
orientation:in profile, facing left

###### action

primary_action:swinging the left pad over her and taking the punch
body_configuration:upright, then pushed back
motion_detail:the left arm sweeps across, then one step back to catch himself
interaction:right pad against her glove
facial_expression:surprised, then impressed

#### audio

##### special_audio_events

###### special_audio_events1

timestamp:00:21.6
sound_description:one deep hard thud
visual_sync:the last punch

### timeline_segments4

#### segment_basic_info

timestamp_range:00:23.0-00:30.0
segment_description:She drops her arms, out of breath, and starts to laugh; the trainer shakes his right hand as if it hurt, grins and speaks; she taps both gloves against his pads and answers in two words.
active_background:the heavy bag behind them has come to rest

##### camera_delta

focus:both faces
camera_position:eye level, two meters away
composition:medium shot, both from the waist up, facing each other

###### camera_movement

type:static
direction:holds still
intensity:still

#### objects

##### objects1

object_id:<object 1>
timestamp:00:27.0-00:29.0
number_of_objects:1

###### dynamic_state

state_change:both gloves tap the pads once
motion_detail:light

###### spatial_position

location:center
relative_size:medium
orientation:toward the pads

#### alive_subjects

##### alive_subjects1

subject_id:<subject 1>
timestamp:00:23.0-00:30.0
number_of_subjects:1

###### spatial_position

location:left
relative_size:from the waist up
orientation:in three quarter view

###### action

primary_action:catching her breath, laughing, tapping the pads and answering
body_configuration:shoulders rising and falling, arms hanging, then raised
motion_detail:the chest heaves, the head tips back, then both gloves tap forward
interaction:both gloves against both pads
facial_expression:a wide open laugh

##### alive_subjects2

subject_id:<subject 2>
timestamp:00:23.0-00:30.0
number_of_subjects:1

###### spatial_position

location:right
relative_size:from the waist up
orientation:in three quarter view

###### action

primary_action:shaking his right hand and speaking
body_configuration:relaxed, weight on one leg
motion_detail:the right pad shakes three times from the wrist
interaction:pads held out to her
facial_expression:a crooked proud grin

#### audio

##### dialogue_lines

###### dialogue_lines1

timestamp:00:24.6-00:27.0
speaker:<subject 2>
text:Easy! I need that hand.
delivery:hoarse and laughing

###### dialogue_lines2

timestamp:00:28.2-00:29.4
speaker:<subject 1>
text:Sorry, coach.
delivery:out of breath, laughing
