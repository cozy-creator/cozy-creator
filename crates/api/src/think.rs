//! Reasoning-block stripping (`<think>...</think>`, `<|channel>...<channel|>`) shared across
//! Calcifer VLM responses (`router`, `caption`, `vlm`) and `cozy-eval` judges.

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const CHANNEL_OPEN: &str = "<|channel>";
const CHANNEL_CLOSE: &str = "<channel|>";

/// Returns `true` when `raw` opens a `<think>` or Gemma-4 `<|channel>` reasoning block that is
/// never closed by a matching `</think>` / `<channel|>` before EOF. Pre-opened closing tags (e.g.
/// `reasoning</think>answer`) are treated as properly closed.
pub fn has_unclosed_think_block(raw: &str) -> bool {
    let mut rest = raw;
    let mut open_close_tag: Option<&'static str> = None;
    loop {
        if let Some(close_tag) = open_close_tag {
            let Some((close_idx, close_len)) = find_first_tag(rest, &[close_tag]) else {
                return true;
            };
            open_close_tag = None;
            rest = &rest[close_idx + close_len..];
            continue;
        }
        let open_match = find_first_tag(rest, &[THINK_OPEN, CHANNEL_OPEN]);
        let close_match = find_first_tag(rest, &[THINK_CLOSE, CHANNEL_CLOSE]);
        if let Some((close_idx, close_len)) = close_match
            && open_match.is_none_or(|(open_idx, _)| close_idx < open_idx)
        {
            rest = &rest[close_idx + close_len..];
            continue;
        }
        let Some((open_idx, open_len)) = open_match else {
            return false;
        };
        let is_think = rest[open_idx..open_idx + open_len].eq_ignore_ascii_case(THINK_OPEN);
        open_close_tag = Some(if is_think { THINK_CLOSE } else { CHANNEL_CLOSE });
        rest = &rest[open_idx + open_len..];
    }
}

/// Strips `<think>...</think>` and Gemma-4 `<|channel>...<channel|>` reasoning blocks (including
/// unmatched closing tags from pre-opened thinking templates and unclosed opening blocks) so
/// reasoning never leaks into parsed VLM outputs.
pub fn strip_think_blocks(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    loop {
        let open_match = find_first_tag(rest, &[THINK_OPEN, CHANNEL_OPEN]);
        let close_match = find_first_tag(rest, &[THINK_CLOSE, CHANNEL_CLOSE]);
        if let Some((close_idx, close_len)) = close_match
            && open_match.is_none_or(|(open_idx, _)| close_idx < open_idx)
        {
            out.clear();
            rest = rest[close_idx + close_len..].trim_start();
            continue;
        }
        let Some((open_idx, open_len)) = open_match else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + open_len..];
        let close_tag = if rest[open_idx..open_idx + open_len].eq_ignore_ascii_case(THINK_OPEN) {
            THINK_CLOSE
        } else {
            CHANNEL_CLOSE
        };
        if let Some((close_idx, close_len)) = find_first_tag(after_open, &[close_tag]) {
            let after_close = &after_open[close_idx + close_len..];
            rest = if out.is_empty() {
                after_close.trim_start()
            } else {
                after_close
            };
        } else {
            // Unclosed reasoning block: drop everything from the opener to EOF.
            break;
        }
    }
    out
}

fn find_first_tag(haystack: &str, tags: &[&str]) -> Option<(usize, usize)> {
    tags.iter()
        .filter_map(|tag| find_ascii_ci(haystack, tag).map(|idx| (idx, tag.len())))
        .min_by_key(|&(idx, _)| idx)
}

fn find_ascii_ci(haystack: &str, needle: &str) -> Option<usize> {
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    if nb.is_empty() || nb.len() > hb.len() {
        return None;
    }
    hb.windows(nb.len())
        .position(|w| w.eq_ignore_ascii_case(nb))
}

#[cfg(test)]
mod tests {
    use super::{has_unclosed_think_block, strip_think_blocks};

    #[test]
    fn has_unclosed_think_block_distinguishes_closed_preopened_and_unclosed() {
        assert!(!has_unclosed_think_block("A red fox crossing a bridge."));
        assert!(!has_unclosed_think_block("<think>plan</think>\n\nA red fox."));
        assert!(!has_unclosed_think_block("pre-opened plan\n</think>\n\nA red fox."));
        assert!(!has_unclosed_think_block("<|channel>thought\nstep<channel|>\n\nA wide shot."));
        assert!(has_unclosed_think_block("<think>still reasoning with no close"));
        assert!(has_unclosed_think_block("Visible prefix <think>leaked reasoning"));
        assert!(has_unclosed_think_block("<think>ok</think> visible <THINK>unclosed"));
        assert!(has_unclosed_think_block("<|channel>thought\nunclosed channel"));
    }

    #[test]
    fn strip_think_blocks_handles_think_channel_preopened_unclosed_and_mentions() {
        assert_eq!(
            strip_think_blocks("<think>reasoning</think>\n\nA red fox."),
            "A red fox."
        );
        assert_eq!(
            strip_think_blocks("<THINK>first</ThInK>\n<think>second</think>  Final."),
            "Final."
        );
        assert_eq!(
            strip_think_blocks("<think>lead</think>\n\nVisible.<think>mid</think> Done."),
            "Visible. Done."
        );
        assert_eq!(
            strip_think_blocks("Visible prompt <hero> <think>leaked reasoning"),
            "Visible prompt <hero> "
        );
        assert_eq!(
            strip_think_blocks("Keep <edit:mara> holding <sword>"),
            "Keep <edit:mara> holding <sword>"
        );
        assert_eq!(
            strip_think_blocks("pre-opened reasoning\n</think>\n\nThe target image shows <Picture 1>."),
            "The target image shows <Picture 1>."
        );
        assert_eq!(
            strip_think_blocks("<|channel>thought\nStep 1: inspect<channel|>\n\nA wide shot."),
            "A wide shot."
        );
        assert_eq!(
            strip_think_blocks("thought\nStep 1: inspect frame<channel|>\nA wide shot of a train."),
            "A wide shot of a train."
        );
        assert_eq!(
            strip_think_blocks("<think>ignores <channel|> inside</think>\n\nClean answer."),
            "Clean answer."
        );
        assert_eq!(
            strip_think_blocks("<think>a</think> stray reasoning </think>\n\nActual answer."),
            "Actual answer."
        );
    }
}
