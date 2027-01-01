//! What the person in a clip does, as Qwen4 sees it in the film itself (cr-804): H3 left out a movement that its words didn't name. Shown
//! sixteen stills instead, or asked without a little thinking, Qwen4 took a full turn for a turn to the left.
use serde_json::{Map, Value, json};

const ASKED: &str = "The person who is replaced there is the performer.\n\
    Say what the performer does in it: every movement in its order, from the first second to the last. Which way they turn and walk, as seen in the picture, and how far they turn; \
    when they bend, kneel, sit down, climb, step over something or get up; what their arms and hands do; what they touch, lift, carry and put down; how they end. \
    If they come to a thing in their way, say whether they step over it, cross it or go along it, and on which side they pass it. Of a thing they go to, over or around, say on which side of it they are. \
    Say only what the pictures show. Of anybody else only what the two do with each other. Say \"the performer\" for them, and nothing of their looks or clothes, of the room, the light or the camera. \
    Short sentences in the present tense, without seconds or numbers of pictures.";

/// The question about `clip`, for an edit that `wish` asks for.
pub(crate) fn asked(clip: &str, wish: &str) -> Map<String, Value> {
    let mut payload = Map::from_iter([
        ("videos".into(), json!([clip])),
        ("prompt".into(), json!(format!("The film is to be made once more with somebody else in it: \"{}\" {ASKED}", wish.replace("<__media__>", "")))),
        ("thinking".into(), json!(true)),
        ("reasoning_effort".into(), json!("low")),
        ("max_tokens".into(), json!(3000)),
        ("temperature".into(), json!(0.0)),
    ]);
    api::builtins::plain_sampling("qwen4/ask", &mut payload);
    payload
}
