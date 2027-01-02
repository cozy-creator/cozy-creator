zeta:root text

# global_layer

description:line one\nline two\ttab

tags:one | two | 3

## numbers

b:10.0
a:3
on:false

## aesthetics

color_scheme:teal

## audio_baseline

### dialogue

speaker_tags:<subject 1>

## nested

### nested1

item1:p
item2:q
### nested2

#### deep

##### deeper

###### deepest

s:1.5

*end*

*end1*

k:v

nested3:loose

## alive_subjects_static

### alive_subjects_static1

subject_id:<subject 1>
orientation:left

#### visual_attributes

clothing:a  red   coat

# dynamic_layer

## timeline_segments

### timeline_segments1

#### segment_basic_info

segment_description:it starts

#### audio

##### dialogue_lines

###### dialogue_lines1

text:Hello there.
timestamp:1-2 s

###### dialogue_lines2

speaker:<subject 1>

#### alive_subjects

##### alive_subjects1

subject_id:<subject 1>

###### action

interaction:waves
primary_action:walks

timeline_segments2:not an object

reference_layer:The first frame refers to <Figure 1>
