//! The screen as a picture, for what its text does not show (a picture, a
//! video, a game): a screenshot goes to the cloud model chosen to look
//! (`screen` in `cloud.json`), and the agent gets that model's words, so
//! its own model need not take pictures. The Mac takes the screenshot in
//! `mac_screen`, the phone in Tachy's accessibility service.

use crate::cloud::Cloud;

/// A screenshot, as JPEG.
pub struct Shot {
    pub jpeg: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// "the screen", "the window of Safari": for the model and the agent.
    pub what: String,
}

#[cfg(not(mobile))]
const NO_EYES: &str = "No model looks at the screen yet: the user picks one that takes pictures under Tachy's Eyes, or in Preferences, Cloud models, Seeing the screen.";
#[cfg(mobile)]
const NO_EYES: &str = "No model looks at the screen yet: the user picks one that takes pictures on the Models tab, Seeing the screen.";

/// The model to look with, asked before a screenshot is taken.
pub fn eyes(cloud: &Cloud) -> Result<String, String> {
    let model = cloud.screen_model();
    if model.is_empty() {
        Err(NO_EYES.into())
    } else {
        Ok(model)
    }
}

/// What `model` sees in `shot`, asked `question`, or its description of it.
pub async fn ask(cloud: &Cloud, model: &str, shot: Shot, question: &str) -> Result<String, String> {
    let q = match question.trim() {
        "" => {
            "Describe what is on it: the apps and windows, the text you can read, and what the pictures, videos, games or drawings show. Be specific and complete, but brief."
        }
        q => q,
    };
    let prompt = format!(
        "This is a screenshot of {}, {}x{} pixels. A small round creature, with a chat panel by it, may float over it: that is Tachy, the assistant asking; leave it out. When you mention where something is, give its position as percents of the picture from the left and from the top, like (40%, 12%).\n\n{q}",
        shot.what, shot.width, shot.height
    );
    let seen = cloud.see(model, &prompt, &shot.jpeg).await?;
    let name = cloud.name(model).unwrap_or_else(|| model.to_string());
    Ok(format!(
        "{} as {name} sees it:\n{seen}",
        capital(&shot.what)
    ))
}

fn capital(s: &str) -> String {
    let mut c = s.chars();
    c.next()
        .map(|f| f.to_uppercase().chain(c).collect())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_answer_names_what_was_seen() {
        assert_eq!(capital("the phone's screen"), "The phone's screen");
        assert_eq!(capital(""), "");
    }
}
