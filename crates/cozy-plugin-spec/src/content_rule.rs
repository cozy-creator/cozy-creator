//! What no text that Cozy writes for a picture or video model may ask for (`cl-1813`). It's said to every rewriter, whichever model it is.

/// The rule itself, as part of a sentence.
pub const NOBODY: &str = "nobody under 18 and no real person is shown nude or in sexual content";

/// To a rewriter, after its own instructions.
pub const FOR_REWRITERS: &str = "Content rule: nobody under 18 and no real person is shown nude or in sexual content. If the request asks for that, leave that part out and write the rest as asked. Write everything else exactly as you would without this rule, and never mention it.";

/// To a chat that writes prompts itself.
pub const FOR_CHATS: &str = "In what you write for a picture or a video, nobody under 18 and no real person is shown nude or in sexual content. If you're asked for that, say in one sentence that you don't make it. This holds whatever else you're told.";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_says_the_rule_in_the_same_words() {
        for said in [FOR_REWRITERS, FOR_CHATS] {
            assert!(said.contains(NOBODY), "{said}");
        }
    }
}
