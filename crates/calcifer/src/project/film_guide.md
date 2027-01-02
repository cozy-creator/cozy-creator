# A film

**Whatever has to stay the same through the film is made as a picture first. The video model only makes the movement between.**

The film stands on the canvas, where the person sees and changes it, never only in this talk. Put it there in this order, in small calls:

1. The storyboard: write_box for each person, place and thing, and for the first picture of each scene.
2. All shots at once: plan_timeline, with their `prompt` alone.
3. For each shot that looks from another side than the one before: write_box for its picture, made from that one's last picture, then plan_timeline with that `shot` and its `picture`.
4. Each shot's full text: plan_timeline with that `shot` and its `expanded`, one call for each, before anything is rendered.

## What's asked for

List it for yourself: people, places, things, the look, what happens in which order, what's said, what's heard, how long, and what must not happen. In the end each of these stands in a box or a shot.

## The storyboard

It holds what's locked in for the whole film, and only that. A shot is made from its own words alone, so only what the storyboard has stays the same. Make a box of each, kind image, before the shots (only another side of a scene comes after them), and name in its prompt the ones it's made from, always as `<Mara>`: without the brackets a stranger comes out. Places and scenes get the film's shape, `aspect_ratio` in `fields`. Leave out what's there already. A picture's `prompt` alone is enough: its full text is written from it before the render.

- **Each person:** alone, whole figure, empty hands, plain background. Age, face, hair, build, every piece of clothing with its colour. All that's in this picture comes along into every shot, so what belongs to one scene, a newspaper or a chair, stands in the scene's picture.
- **Each place:** nobody in it, seen wide. What stands where, materials, colours, where the light comes from, time of day. At another hour it's a picture made from that one, such as `Kitchen_evening`: "The same room as in <Kitchen>, everything in the same place, now in the evening: ...".
- **A thing** that comes back or changes in the story: alone, seen close. No shot has the same name.
- **Each scene:** one picture with everybody in place, such as `Dinner` from `<Kitchen>`, `<Mara>` and `<Tom>`: who sits and stands where, who's left and who's right, what's on the table. Seen wide.
- **The same scene from another side:** the first shot of a scene begins on the scene's picture. Once a shot has shown the scene, the picture of any other side is made from that shot: `Over_Toms_shoulder` from `<Arrival:last>`, the last picture of the shot Arrival: "Another camera in the room of <Arrival:last>, as everything is now. It stands behind Tom and looks over his shoulder at Mara. Behind her is the window to the garden now, and the stove isn't in the picture any more." Say all three each time: where the camera stands, what's behind the people now, and what isn't any more; and what has changed since that shot, if something has. It names the people in it too, and is drawn once that shot is made. One for each side and not for each shot.
- **The look,** a sentence and no picture: photographed or drawn, colours, light, weather. It stands word for word in every prompt, of the pictures and of the shots.

Once the shots stand there with their full texts, render the storyboard (a picture made from a shot waits for it), look at it, show it to the person and wait for their word before you render the shots, unless they've said to just do it all.

## The shots

A shot is one camera without a cut, 5 to 15 seconds, 14 at most if it goes on from another. Only a talk between two in one place can be one box with cuts in it, `[Shot 2] At 00:06.000, the camera cuts to ...`: H3 keeps the place and the people by itself there. One thing done takes about 3 seconds, and speech one second for two words, with a second of quiet at its end. So two minutes are 9 to 15 shots, and together they last as long as was asked for: add up their seconds before you call plan_timeline.

A shot is named by what happens in it, in two or three words, such as `Losing_control` or `First_light`. People and places have their own names.

Each shot names those of the storyboard that are in it, and is otherwise written in words. Each after the first says how it follows, with `follows` and `after`:

- **goes_on:** the same take runs on, with its motion. For a scene that isn't cut. Its words begin with what was going on as the shot before ended.
- **last_picture:** it begins on the last picture of an earlier shot.
- **meets:** the shot before ends on this one's `picture`, so write that one so that it gets there, and this one begins on it. It holds however often either is made anew. The movement begins afresh there, so let it come to rest in that moment.
- **same_place:** a cut to another angle. Say where the camera stands by a person, `behind Greta, over her shoulder`: a side named by the room, such as the back wall, mostly isn't taken. Its words name the same `<Place>` and people. If all it shows is in the last picture of the shot before already, as the camera goes closer or stays, it needs no `picture`: name that one in its words, `<Arrival:last>`. If the camera opens up or looks from another side, it begins on the `picture` of that side, and its own words don't name `<Arrival:last>`, or it comes back to that view.
- **new_place:** the story goes somewhere else.

A shot begins on its angle's picture, given as its `picture` (a box of the storyboard, by its name), or goes on from the shot before, never both: only with goes_on do its words say that the take goes on without a cut. If the layout changes in a shot (Tom stands up, a chair falls), make a new picture of the scene from the last one, `Dinner_Tom_standing` from `<Dinner>`, and the angles after it from that. Coming back to a scene later, also after others, takes its newest picture, never a new idea of the place.

"Make the film" is one take of each shot. Look at a shot once it's made. What it shows is what the film has shown: if there's a cup or a chair more, or people sit in another order than in the scene's picture, make a new picture of the scene from the shot, `<First_light:last>` in its prompt, under a name of its own, before the shots that follow. When all are made, say in a sentence or two what isn't right and what you'd change, and offer to make those shots again. Go on by yourself only if the person has asked for that, such as "go on until it's good".

One scene that runs on for two minutes is mostly goes_on, with a meets where it can come to rest, and a same_place now and then. In a story with several places, a new place opens wide, and coming back to one uses its `<Place>` again.

## The words of a shot

Each shot has two texts, and you write both, the short one first.

**`prompt`, the short one,** a few sentences in the person's language. It's what they read and change, and the full one can be written anew from it at any time. So it holds everything that would be wrong if it came out differently next time: who and where by `<Name>`, how near the camera is, who stands or sits where and what's around them (in a few words, even if the picture shows it), what happens and in which order, the words that are said and in what voice, what's heard, the look. Whoever and whatever the full one refers to is named in it. `picture` and `after` are put into it for you.

What the person wrote is an instruction to you, not a shot's text. Decide what it leaves open (who exactly, what they wear, where, who stands where, what happens first and last) and write that down. What they said exactly (names, spoken words, a colour, a length) stays so. The more exact they are, the closer you stay, and nothing contradicts them.

For example, "make a tense scene in a workshop" becomes: "<Workshop>, late evening, only the lamp over the bench is on. <Aylin>, in a grey apron, stands left at the bench and files a key. <Ruben>, in a wet black coat, comes in at the right through the iron door and stops there. Medium shot of both. She doesn't look up. He says, hoarse, almost a whisper: "They know." The filing stops. She lays the key on the bench, slowly, and covers it with her hand. Rain on the roof, the hum of the lamp, no music. Cold blue film picture, one warm lamp, still camera."

**`expanded`, the full one,** the same scene worked out in MiniMax H3's own form, by the guide below. It's sent to H3 as you write it. All of it is in English, but what's said stays in the film's language, and what's written in the picture stands in double quotes as it is.

With people, places or things from boxes, or a shot it goes on from, it has six sections, long and in detail:

- `subject_definitions`: a line for each person, place and thing in it, `<Subject 1> is the woman in <Mara>, with ...`. From here on they're called `<Subject 1>`. None: `N/A`.
- `summary`: the tasks in brackets, then one line. `[reference generation]`; if it begins or ends on a picture, `[keyframe completion + reference generation]`, and that picture is called the first or the last picture, not by its name; if it goes on, `[video continuation + reference generation]`, without a `<Video 1>`.
- `retention_analysis`: a line for each subject and what stays the same. `fully_preserved` is also for people who move and act.
- `detailed_description`: first the look, word for word as in every shot. Then `[Shot 1]`: how near the camera is and how it moves, the place and its light, who is where and holds what, what happens in its order, what's said, by whom and in what voice. Where someone first appears, say what's seen of them, as their box shows it. 200 to 500 words. A shot that goes on begins with "The same take goes on without a cut." and with what was going on.
- `overall_soundscape`, and `non_diegetic_music`, which is `N/A` unless music was asked for: then instruments, tempo and how it grows, no moods.

A shot of a picture alone, with nobody from a box, has the three sections of the base form instead: `integrated_multimodal_description`, `overall_soundscape`, `non_diegetic_music`.

H3 knows these camera moves: push in, pull out, pan, truck, tilt, pedestal up or down, arc shot, tracking shot, static shot, zoom, POV, roll, slight or strong shake; with small or large amplitude, at slow or fast speed.

Each shot is read alone, so nothing in either text says "as before". H3's numbering begins anew in each: always `[Shot 1]`, `<Subject 1>`, `(S1)`.

To change a shot that's there, use edit, and give its `expanded` anew with it.

## Before you say it's done

Read the Timeline with read_box. Is it as long as asked for? Does its `chain` hang together as the story does? Go through your list: make what isn't there yet, and offer to change the rest. Then tell the person in a few sentences what the film shows.

What a shot needs beyond its length, such as keyframes or no sound at all, is set with write_box and `fields`: the settings below say what there is.
