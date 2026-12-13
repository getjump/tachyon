//! Opens a launcher script in a terminal window on macOS, Linux and Windows.
//! The choice (Preferences `terminal`) is empty for automatic, the id of a
//! known terminal, or a command of the user's own in which `{script}` and
//! `{cwd}` stand for the script and the folder; a command without
//! `{script}` gets it as its last argument.
//!
//! Automatic takes, in order: on macOS a known terminal that is running,
//! then one that is installed, then the app the system opens `.command`
//! files with (Terminal unless changed); on Linux `$TERMINAL`, then the
//! first known one on `PATH`; on Windows, Windows Terminal, then `cmd`.

use std::path::Path;

#[derive(serde::Serialize, Clone, Debug, PartialEq)]
pub struct Terminal {
    pub id: &'static str,
    pub name: &'static str,
    pub found: bool,
}

#[derive(serde::Serialize, Clone, Debug)]
pub struct Choices {
    pub terminals: Vec<Terminal>,
    /// What automatic picks now.
    pub auto: Option<&'static str>,
}

/// How a known terminal is found and started. In `argv`, `{script}` and
/// `{cwd}` are replaced.
struct Known {
    id: &'static str,
    name: &'static str,
    /// macOS: the app bundle name; elsewhere: the program on `PATH`.
    find: &'static str,
    argv: &'static [&'static str],
}

#[cfg(target_os = "macos")]
const KNOWN: &[Known] = &[
    Known {
        id: "ghostty",
        name: "Ghostty",
        find: "Ghostty",
        argv: &["open", "-na", "Ghostty", "--args", "-e", "{script}"],
    },
    Known {
        id: "iterm",
        name: "iTerm2",
        find: "iTerm",
        argv: &["open", "-a", "iTerm", "{script}"],
    },
    Known {
        id: "wezterm",
        name: "WezTerm",
        find: "WezTerm",
        argv: &[
            "open", "-na", "WezTerm", "--args", "start", "--cwd", "{cwd}", "--", "{script}",
        ],
    },
    Known {
        id: "kitty",
        name: "kitty",
        find: "kitty",
        argv: &["open", "-na", "kitty", "--args", "{script}"],
    },
    Known {
        id: "alacritty",
        name: "Alacritty",
        find: "Alacritty",
        argv: &["open", "-na", "Alacritty", "--args", "-e", "{script}"],
    },
    Known {
        id: "terminal",
        name: "Terminal",
        find: "Terminal",
        argv: &["open", "-a", "Terminal", "{script}"],
    },
];

#[cfg(all(unix, not(target_os = "macos")))]
const KNOWN: &[Known] = &[
    Known {
        id: "x-terminal-emulator",
        name: "System default (x-terminal-emulator)",
        find: "x-terminal-emulator",
        argv: &["x-terminal-emulator", "-e", "{script}"],
    },
    Known {
        id: "ghostty",
        name: "Ghostty",
        find: "ghostty",
        argv: &["ghostty", "-e", "{script}"],
    },
    Known {
        id: "gnome-terminal",
        name: "GNOME Terminal",
        find: "gnome-terminal",
        argv: &[
            "gnome-terminal",
            "--working-directory={cwd}",
            "--",
            "{script}",
        ],
    },
    Known {
        id: "konsole",
        name: "Konsole",
        find: "konsole",
        argv: &["konsole", "--workdir", "{cwd}", "-e", "{script}"],
    },
    Known {
        id: "xfce4-terminal",
        name: "Xfce Terminal",
        find: "xfce4-terminal",
        argv: &["xfce4-terminal", "-x", "{script}"],
    },
    Known {
        id: "kitty",
        name: "kitty",
        find: "kitty",
        argv: &["kitty", "{script}"],
    },
    Known {
        id: "alacritty",
        name: "Alacritty",
        find: "alacritty",
        argv: &["alacritty", "-e", "{script}"],
    },
    Known {
        id: "wezterm",
        name: "WezTerm",
        find: "wezterm",
        argv: &["wezterm", "start", "--cwd", "{cwd}", "--", "{script}"],
    },
    Known {
        id: "foot",
        name: "foot",
        find: "foot",
        argv: &["foot", "{script}"],
    },
    Known {
        id: "xterm",
        name: "xterm",
        find: "xterm",
        argv: &["xterm", "-e", "{script}"],
    },
];

#[cfg(windows)]
const KNOWN: &[Known] = &[
    Known {
        id: "wt",
        name: "Windows Terminal",
        find: "wt",
        argv: &["wt", "-d", "{cwd}", "cmd", "/K", "{script}"],
    },
    Known {
        id: "cmd",
        name: "Command Prompt",
        find: "cmd",
        argv: &["cmd", "/C", "start", "", "cmd", "/K", "{script}"],
    },
];

#[cfg(target_os = "macos")]
fn installed(k: &Known, _path: &str) -> bool {
    let app = format!("{}.app", k.find);
    let mut dirs = vec![
        std::path::PathBuf::from("/Applications"),
        std::path::PathBuf::from("/System/Applications/Utilities"),
        std::path::PathBuf::from("/Applications/Utilities"),
    ];
    if let Some(h) = std::env::var_os("HOME") {
        dirs.push(Path::new(&h).join("Applications"));
    }
    dirs.iter().any(|d| d.join(&app).is_dir())
}

#[cfg(not(target_os = "macos"))]
fn installed(k: &Known, path: &str) -> bool {
    crate::sys::which(k.find, path).is_some()
}

/// The known terminals of this system, each marked found or not.
pub fn choices(path: &str) -> Choices {
    let terminals: Vec<Terminal> = KNOWN
        .iter()
        .map(|k| Terminal {
            id: k.id,
            name: k.name,
            found: installed(k, path),
        })
        .collect();
    let auto = auto_order(&terminals, &running()).first().copied();
    Choices { terminals, auto }
}

/// Ids of the app bundles running now (macOS), for automatic.
#[cfg(target_os = "macos")]
fn running() -> Vec<&'static str> {
    let out = std::process::Command::new("ps")
        .args(["-axo", "comm="])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    KNOWN
        .iter()
        .filter(|k| out.contains(&format!("/{}.app/Contents/MacOS/", k.find)))
        .map(|k| k.id)
        .collect()
}

#[cfg(not(target_os = "macos"))]
fn running() -> Vec<&'static str> {
    Vec::new()
}

/// Automatic's candidates, best first. macOS: running before installed,
/// Terminal last of both (it is always there, so a running one says less).
fn auto_order(found: &[Terminal], running: &[&str]) -> Vec<&'static str> {
    let mut ids: Vec<&'static str> = found.iter().filter(|t| t.found).map(|t| t.id).collect();
    if cfg!(target_os = "macos") {
        let rank = |id: &str| (id == "terminal", !running.contains(&id));
        ids.sort_by_key(|id| rank(id));
    }
    ids
}

/// Splits a command line into words: whitespace separates, `"..."` and
/// `'...'` group, and `\"` inside double quotes is a quote.
pub fn split_words(line: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut in_word = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                in_word = true;
                loop {
                    match chars.next() {
                        Some('\\') if chars.peek() == Some(&'"') => cur.push(chars.next().unwrap()),
                        Some('"') => break,
                        Some(x) => cur.push(x),
                        None => return Err("a double quote is not closed".into()),
                    }
                }
            }
            '\'' => {
                in_word = true;
                loop {
                    match chars.next() {
                        Some('\'') => break,
                        Some(x) => cur.push(x),
                        None => return Err("a single quote is not closed".into()),
                    }
                }
            }
            c if c.is_whitespace() => {
                if in_word {
                    words.push(std::mem::take(&mut cur));
                    in_word = false;
                }
            }
            c => {
                in_word = true;
                cur.push(c);
            }
        }
    }
    if in_word {
        words.push(cur);
    }
    Ok(words)
}

/// The command words with `{script}` and `{cwd}` filled in; the script is
/// appended when the words do not name it.
pub fn fill(words: &[String], script: &Path, cwd: &Path) -> Vec<String> {
    let s = script.display().to_string();
    let c = cwd.display().to_string();
    let mut out: Vec<String> = words
        .iter()
        .map(|w| w.replace("{script}", &s).replace("{cwd}", &c))
        .collect();
    if !words.iter().any(|w| w.contains("{script}")) {
        out.push(s);
    }
    out
}

fn spawn(argv: &[String], cwd: &Path, path: &str) -> Result<(), String> {
    let (prog, args) = argv.split_first().ok_or("the terminal command is empty")?;
    let resolved = if Path::new(prog).components().count() > 1 {
        Path::new(prog).to_path_buf()
    } else {
        crate::sys::which(prog, path).unwrap_or_else(|| prog.into())
    };
    std::process::Command::new(resolved)
        .args(args)
        .current_dir(cwd)
        .env("PATH", path)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("cannot start {prog}: {e}"))
}

fn words_of(k: &Known) -> Vec<String> {
    k.argv.iter().map(|w| w.to_string()).collect()
}

/// Opens `script` in the chosen terminal. Returns the name of the terminal
/// that opened it.
pub fn open(script: &Path, cwd: &Path, choice: &str, path: &str) -> Result<String, String> {
    let choice = choice.trim();
    if !choice.is_empty() {
        if let Some(k) = KNOWN.iter().find(|k| k.id == choice) {
            if !installed(k, path) {
                return Err(format!(
                    "{} is not installed. Pick another terminal on the Integrations page.",
                    k.name
                ));
            }
            spawn(&fill(&words_of(k), script, cwd), cwd, path)?;
            return Ok(k.name.into());
        }
        let words = split_words(choice).map_err(|e| format!("the terminal command: {e}"))?;
        spawn(&fill(&words, script, cwd), cwd, path)?;
        return Ok(words.first().cloned().unwrap_or_default());
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    if let Ok(t) = std::env::var("TERMINAL") {
        let words = vec![t.clone(), "-e".into(), "{script}".into()];
        if spawn(&fill(&words, script, cwd), cwd, path).is_ok() {
            return Ok(t);
        }
    }
    let c = choices(path);
    let mut last = None;
    for id in auto_order(&c.terminals, &running()) {
        let k = KNOWN.iter().find(|k| k.id == id).expect("known id");
        match spawn(&fill(&words_of(k), script, cwd), cwd, path) {
            Ok(()) => return Ok(k.name.into()),
            Err(e) => last = Some(e),
        }
    }
    #[cfg(target_os = "macos")]
    {
        let words = vec!["open".to_string(), "{script}".into()];
        spawn(&fill(&words, script, cwd), cwd, path).map_err(|e| last.unwrap_or(e))?;
        Ok("the default terminal".into())
    }
    #[cfg(not(target_os = "macos"))]
    Err(last.unwrap_or_else(|| {
        "no terminal found; pick one or enter a command on the Integrations page".into()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_words_groups_quotes() {
        assert_eq!(split_words("a  b").unwrap(), vec!["a", "b"]);
        assert_eq!(
            split_words(r#"open -na "My Term" --args -e {script}"#).unwrap(),
            vec!["open", "-na", "My Term", "--args", "-e", "{script}"]
        );
        assert_eq!(
            split_words(r#"x 'a b' "c \"d\"""#).unwrap(),
            vec!["x", "a b", "c \"d\""]
        );
        assert_eq!(split_words(r#"x """#).unwrap(), vec!["x", ""]);
        assert!(split_words("x \"open").is_err());
    }

    #[test]
    fn fill_places_or_appends_the_script() {
        let s = Path::new("/a b/omp.command");
        let c = Path::new("/w d");
        let w = split_words("wezterm start --cwd {cwd} -- {script}").unwrap();
        assert_eq!(
            fill(&w, s, c),
            vec![
                "wezterm",
                "start",
                "--cwd",
                "/w d",
                "--",
                "/a b/omp.command"
            ]
        );
        assert_eq!(
            fill(&split_words("xterm -e").unwrap(), s, c),
            vec!["xterm", "-e", "/a b/omp.command"]
        );
    }

    #[test]
    fn every_known_terminal_runs_the_script() {
        let mut ids = std::collections::HashSet::new();
        for k in KNOWN {
            assert!(ids.insert(k.id), "duplicate id {}", k.id);
            assert!(
                k.argv.contains(&"{script}"),
                "{} does not pass the script",
                k.id
            );
        }
    }

    #[test]
    fn auto_prefers_running_then_installed_then_terminal() {
        let t = |id: &'static str, found: bool| Terminal {
            id,
            name: id,
            found,
        };
        let found = [
            t("ghostty", true),
            t("iterm", false),
            t("kitty", true),
            t("terminal", true),
        ];
        let order = auto_order(&found, &["kitty", "terminal"]);
        if cfg!(target_os = "macos") {
            assert_eq!(order, vec!["kitty", "ghostty", "terminal"]);
        } else {
            assert_eq!(order, vec!["ghostty", "kitty", "terminal"]);
        }
    }
}
