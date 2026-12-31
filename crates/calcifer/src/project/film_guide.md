# A film

**Whatever has to stay the same through the film is made as a picture first. The video model only makes the movement between.** Go through these steps in order.

## 1. What's asked for

List it for yourself: people, places, things, the look, what happens in which order, what's said, what's heard, how long, and what must not happen. In the end each of these stands in a box, in a shot, or in the order of the shots.

## 2. The pictures first

A shot is made from its own words alone: only `<Name>` keeps a face, a room or where people sit the same. Make these with write_box, kind image, each from the ones before it, by naming them in its prompt. Leave out what's there already.

1. **Each person, place and thing** that's in more than one shot.
   - A person: alone, whole figure, plain background. Age, face, hair, build, every piece of clothing with its colour, what they carry.
   - A place: nobody in it, seen wide. What stands where, materials, colours, where the light comes from, time of day.
   - A thing that matters, or that changes in the story and is seen again: alone, seen close.
2. **Each scene as a whole,** such as `Kitchen_dinner` from `<Kitchen>`, `<Mara>` and `<Tom>`: the place with everybody in it, where they sit and stand, who's left and who's right, what's on the table, the light. Seen wide.
3. **The key pictures,** where a shot begins or two shots meet, such as `Mara_gets_up`, made from the scene's picture: "The same scene as in <Kitchen_dinner>, seen closer from the left: ...". So everything keeps its place.

What the film looks like (photographed or drawn, colours, light) stands in the same words in all of them.

Render them and look at them before the shots, as a shot can only be as right as its pictures. For a film, show them to the person and wait for their word before you render the shots, unless they've said to just do it all.

## 3. The shots

A shot is one camera without a cut, 5 to 15 seconds, 14 at most if it goes on from another. One thing done takes about 3 seconds, and speech one second for two words, with a second of quiet at its end. So two minutes are 9 to 15 shots, and together they last as long as was asked for.

A shot is named by what happens in it, in two or three words, such as `Losing_control` or `First_light`. People and places have their own names.

Each shot after the first says how it follows, with `follows` and `after`:

- **goes_on:** the same take runs on, with its motion. For a scene that isn't cut. Its words begin with what was going on as the shot before ended.
- **last_picture:** it begins on the last picture of an earlier shot.
- **meets:** two shots meet at a key picture. The shot before ends on it and this one begins on it. It holds however often either is made anew, and both can be made at the same time. The way to take where a scene is planned in several shots. The movement begins afresh there, so let it come to rest in that moment.
- **same_place:** a cut to another angle. Its words name the scene's picture, or the same `<Place>` and people.
- **new_place:** the story goes somewhere else.

One scene that runs on for two minutes is mostly goes_on, with a meets where it can come to rest, and a same_place now and then. In a story with several places, a new place opens wide, and coming back to one uses its `<Place>` again.

## 4. The words of a shot

Don't copy what the person wrote to you: that's what they want, not what's seen and heard. Work each shot out into a scene and write it in full, in MiniMax H3's own form, by the guide below. It's sent to H3 as you write it. All of it is in English, but what's said and what's written in the picture stay in the film's language. `about` is a short sentence beside it, in the person's language.

With people or places that have a box, or a shot it goes on from, that's all six sections, long and in detail:

- `subject_definitions` and `retention_analysis`: in every shot a line for each person, place and thing in it, by `<Name>`, and what stays the same. This keeps them the same from shot to shot.
- `summary`: the tasks in brackets, then one line. For goes_on, `[video continuation + reference generation]`.
- `detailed_description`: first the look of the film, in the same words in every shot. Then `[Shot 1]`: how the camera sees it and moves, the place and its light, who is where and holds what, what happens in its order, what's said and by whom. Where someone first appears, say what's seen of them, as their box shows it. 200 to 500 words. A shot that goes on begins with "The same take goes on without a cut." and with what was going on.
- `overall_soundscape`, and `non_diegetic_music`, which is `N/A` unless music was asked for.

Each shot is read alone, so nothing in it says "as before". Its own H3 numbering begins anew: always `[Shot 1]`, `<Subject 1>`, `(S1)`. A talk between two in one place can be one box with cuts inside it, `[Shot 2] At 00:06.000, the camera cuts to ...`: H3 keeps the place and the people by itself there.

## 5. Before you say it's done

Read the Timeline with read_box. Is it as long as asked for? Does its `chain` hang together as the story does? Go through your list from step 1, and mend what's missing. Then tell the person in a few sentences what the film shows.

What a shot needs beyond its length, such as keyframes or no sound, is set with write_box and `fields`: the settings below say what there is.
