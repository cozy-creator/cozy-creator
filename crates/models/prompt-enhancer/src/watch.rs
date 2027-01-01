//! What happens in the clip that a prompt is to follow, as Qwen4 sees it in the film itself (cr-804). H3 left out a movement that its words
//! didn't name, and let two people change places whom only their figures' colors told apart. Shown sixteen stills instead, or asked without
//! a little thinking, Qwen4 took a full turn for a turn to the left.
use serde_json::{Map, Value, json};

const ASKED: &str = "Whoever is replaced there is the performer. If they are several, tell of each, and tell them apart by where they stand.\n\
    Say what the performer does in it: every movement in its order, from the first second to the last. Which way they turn and walk, as seen in the picture, and how far they turn; \
    when they bend, kneel, sit down, climb, step over something or get up; what their arms and hands do; what they touch, lift, carry and put down; how they end. \
    Of a thing they go to, over or around, say on which side of it they are. \
    Say only what the pictures show. Of anybody else only what the two do with each other. Say \"the performer\" for them, and nothing of their looks or clothes, of the room, the light or the camera. \
    Short sentences in the present tense, without seconds or numbers of pictures.";

const PLANNED: &str = "Say what happens in it, so that somebody who can't see it knows who is who. First each figure, named by its color: where it is in the picture at the beginning (left, middle, right, in front, behind a thing), whether it stands or sits, and which way it faces, or that it isn't there yet. Then every movement in its order, from the first second to the last: which figure, where from and where to as seen in the picture, what its arms do, where it stops. Then who is where at the end, from left to right. Then what the camera does from the beginning to the end.\n\
    Say only what the clip shows. Name the figures by their color alone. Nothing of their shapes, of colors of walls or floor, or of how the clip is drawn. Short sentences in the present tense, without seconds.";

/// The question about `clip`, for an edit of the kind `edit` that `wish` asks for. None: nothing has to be known of it.
/// No more of the clip is looked at than the film is long, 15 s if nobody says.
pub(crate) fn asked(edit: &str, clip: &str, wish: &str, film_s: Option<f64>) -> Option<Map<String, Value>> {
    let wish = wish.replace("<__media__>", "");
    let question = match edit {
        "motion_transfer" => format!("The film is to be made once more with somebody else in it: \"{wish}\" {ASKED}"),
        "previs" => format!("This is a rough 3D clip, a plan for a film. Its figures stand for people, and it is to become a real film: \"{wish}\"\n{PLANNED}"),
        _ => return None,
    };
    let mut payload = Map::from_iter([
        ("videos".into(), json!([clip])),
        ("prompt".into(), json!(question)),
        ("video_end".into(), json!(film_s.unwrap_or(15.0))),
        ("thinking".into(), json!(true)),
        ("reasoning_effort".into(), json!("low")),
        ("max_tokens".into(), json!(3000)),
        ("temperature".into(), json!(0.0)),
    ]);
    api::builtins::plain_sampling("qwen4/ask", &mut payload);
    Some(payload)
}
