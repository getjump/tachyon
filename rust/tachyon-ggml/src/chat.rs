#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Self {
        Self {
            role: role.to_string(),
            content: content.to_string(),
        }
    }
}

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

fn without_thinking(content: &str) -> (&str, &str) {
    match content.split_once(CLOSE) {
        Some((before, after)) => {
            let reasoning = before.rsplit_once(OPEN).map_or(before, |(_, r)| r);
            (reasoning.trim(), after.trim_start_matches('\n'))
        }
        None => ("", content),
    }
}

/// The prompt a Qwen3.5-style ChatML template renders for a plain chat:
/// earlier answers lose their reasoning, and the assistant turn opens with an
/// empty `<think>` block unless `thinking` is on. With `as_generated`,
/// earlier answers keep that empty block and their exact text, so the prompt
/// extends what the previous turn left in the context instead of differing
/// from it; a model with recurrent layers then only reads the new turn.
pub fn chatml(messages: &[Message], thinking: bool, as_generated: bool) -> String {
    let mut out = String::new();
    let last_user = messages.iter().rposition(|m| m.role == "user");
    for (i, m) in messages.iter().enumerate() {
        let content = m.content.trim();
        match m.role.as_str() {
            "system" if i == 0 => {
                out.push_str("<|im_start|>system\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            "user" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            "assistant" if as_generated => {
                let (_, answer) = without_thinking(&m.content);
                out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
                out.push_str(answer);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let (reasoning, answer) = without_thinking(content);
                out.push_str("<|im_start|>assistant\n");
                if last_user.is_some_and(|u| i > u) {
                    out.push_str("<think>\n");
                    out.push_str(reasoning);
                    out.push_str("\n</think>\n\n");
                }
                out.push_str(answer);
                out.push_str("<|im_end|>\n");
            }
            _ => {}
        }
    }
    out.push_str("<|im_start|>assistant\n");
    out.push_str(if thinking {
        "<think>\n"
    } else {
        "<think>\n\n</think>\n\n"
    });
    out
}

/// Sorts streamed text into reasoning (inside `<think>`) and the answer,
/// including tags that arrive split across pieces.
#[derive(Debug)]
pub struct Split {
    thinking: bool,
    held: String,
    started: bool,
    trim: bool,
}

impl Split {
    /// `thinking`: the prompt already opened a `<think>` block.
    pub fn new(thinking: bool) -> Self {
        Self {
            thinking,
            held: String::new(),
            started: false,
            trim: true,
        }
    }

    /// Returns `(answer, reasoning)` text ready to show.
    pub fn push(&mut self, text: &str) -> (String, String) {
        self.held.push_str(text);
        let mut answer = String::new();
        let mut reasoning = String::new();
        loop {
            if self.thinking {
                if let Some(i) = self.held.find(CLOSE) {
                    reasoning.push_str(&self.held[..i]);
                    self.held.drain(..i + CLOSE.len());
                    self.thinking = false;
                    self.trim = true;
                    continue;
                }
                let keep = partial_tail(&self.held, CLOSE);
                let n = self.held.len() - keep;
                reasoning.push_str(&self.held[..n]);
                self.held.drain(..n);
                break;
            }
            if !self.started {
                let lead = self.held.trim_start();
                if lead.starts_with(OPEN) {
                    let at = self.held.len() - lead.len() + OPEN.len();
                    self.held.drain(..at);
                    self.thinking = true;
                    self.started = true;
                    self.trim = true;
                    continue;
                }
                if lead.is_empty() || OPEN.starts_with(lead) {
                    break;
                }
                self.started = true;
            }
            answer.push_str(&self.held);
            self.held.clear();
            break;
        }
        if self.trim && !answer.is_empty() {
            let t = answer.trim_start_matches('\n').to_string();
            if !t.is_empty() {
                self.trim = false;
            }
            answer = t;
        }
        let reasoning = if reasoning.starts_with('\n') && reasoning.trim().is_empty() {
            String::new()
        } else {
            reasoning
        };
        (answer, reasoning)
    }

    /// Whatever is still held at the end.
    pub fn finish(&mut self) -> (String, String) {
        let rest = std::mem::take(&mut self.held);
        if self.thinking {
            (String::new(), rest)
        } else {
            (rest, String::new())
        }
    }
}

fn partial_tail(s: &str, tag: &str) -> usize {
    (1..tag.len())
        .rev()
        .find(|&k| {
            s.len() >= k && s.is_char_boundary(s.len() - k) && tag.starts_with(&s[s.len() - k..])
        })
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_matches_the_qwen_template_for_a_plain_chat() {
        let m = vec![
            Message::new("system", " Be brief. "),
            Message::new("user", "Hi"),
            Message::new("assistant", "<think>\nhm\n</think>\n\nHello!"),
            Message::new("user", "2+2?"),
        ];
        assert_eq!(
            chatml(&m, false, false),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n\
             <|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert!(chatml(&m[1..2], true, false).ends_with("<|im_start|>assistant\n<think>\n"));
    }

    #[test]
    fn as_generated_history_extends_the_previous_prompt() {
        let first = vec![Message::new("user", "Hi")];
        let before = chatml(&first, false, true) + "Hello! ";
        let next = vec![
            Message::new("user", "Hi"),
            Message::new("assistant", "Hello! "),
            Message::new("user", "More"),
        ];
        let after = chatml(&next, false, true);
        assert!(after.starts_with(&before), "{after:?}");
        assert!(after[before.len()..].starts_with("<|im_end|>\n<|im_start|>user\nMore"));
    }

    fn run(thinking: bool, pieces: &[&str]) -> (String, String) {
        let mut s = Split::new(thinking);
        let (mut a, mut r) = (String::new(), String::new());
        for p in pieces {
            let (x, y) = s.push(p);
            a += &x;
            r += &y;
        }
        let (x, y) = s.finish();
        (a + &x, r + &y)
    }

    #[test]
    fn split_follows_tags_across_pieces() {
        assert_eq!(
            run(true, &["let me", " think</th", "ink>\n\nIt is 4."]),
            ("It is 4.".into(), "let me think".into())
        );
        assert_eq!(
            run(false, &["<thi", "nk>\nx\n</think>\n\n", "4"]),
            ("4".into(), "\nx\n".into())
        );
        assert_eq!(
            run(false, &["It", " is <b>4</b>"]),
            ("It is <b>4</b>".into(), String::new())
        );
        assert_eq!(
            run(true, &["still thinking <"]),
            (String::new(), "still thinking <".into())
        );
    }
}
