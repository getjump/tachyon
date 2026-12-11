//! Linux desktop integration. A Wayland compositor shows a window's icon and
//! name from the `.desktop` entry named after the window's app id (KWin has no
//! other way to find it), and X11 desktops match `StartupWMClass` to the
//! window's `WM_CLASS`. The bundles install `Tachyon.desktop`, named after the
//! product, so the app id is set to `Tachyon` before GTK starts.
//!
//! A copy run without a package (a downloaded binary, `cargo run`) writes the
//! same entry and its icons into the user's data folder, so its window gets
//! the icon too. That entry carries `X-Tachyon-Managed=true`: it is rewritten
//! when the binary moves and removed once a package provides the entry. An
//! entry without the mark is the user's and is left alone.

use std::path::{Path, PathBuf};

/// The Wayland app id and the X11 `WM_CLASS` class.
pub const APP_ID: &str = "Tachyon";
const ENTRY: &str = "Tachyon.desktop";
/// The bundles name the icon after the binary.
const ICON: &str = "tachyon-desktop";
const MARK: &str = "X-Tachyon-Managed=true";
const ICONS: [(&str, &[u8]); 3] = [
    ("32x32", include_bytes!("../icons/32x32.png")),
    ("128x128", include_bytes!("../icons/128x128.png")),
    ("256x256", include_bytes!("../icons/128x128@2x.png")),
];

/// Sets the GLib program name, which GTK 3 sends as the Wayland app id of a
/// window outside a registered application and puts in the X11 `WM_CLASS`
/// (else it is the binary's name). Call it before GTK starts.
#[cfg(target_os = "linux")]
pub fn set_app_id() {
    unsafe extern "C" {
        fn g_set_prgname(prgname: *const std::ffi::c_char);
    }
    // SAFETY: GLib copies the string; it is called once, before GTK starts.
    unsafe { g_set_prgname(c"Tachyon".as_ptr()) }
}

/// The user's data folder, where the entry goes, and the folders packages
/// install theirs into.
pub struct Dirs {
    pub home: PathBuf,
    pub system: Vec<PathBuf>,
}

impl Dirs {
    pub fn from_env() -> Option<Self> {
        let home = std::env::var_os("XDG_DATA_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| dirs::home_dir().map(|h| h.join(".local/share")))?;
        let system = std::env::var("XDG_DATA_DIRS")
            .ok()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "/usr/local/share:/usr/share".into())
            .split(':')
            .filter(|d| !d.is_empty())
            .map(PathBuf::from)
            .filter(|d| *d != home)
            .collect();
        Some(Self { home, system })
    }

    fn entry(&self) -> PathBuf {
        self.home.join("applications").join(ENTRY)
    }

    fn icon(&self, size: &str) -> PathBuf {
        self.home
            .join("icons/hicolor")
            .join(size)
            .join("apps")
            .join(format!("{ICON}.png"))
    }

    fn packaged(&self) -> bool {
        self.system
            .iter()
            .any(|d| d.join("applications").join(ENTRY).is_file())
    }
}

/// The entry that starts the binary at `exec`.
pub fn entry(exec: &str) -> String {
    format!(
        "[Desktop Entry]\nType=Application\nName=Tachyon\nComment=Local LLM server control\n\
         Exec={}\nIcon={ICON}\nTerminal=false\nCategories=Development;\nStartupWMClass={APP_ID}\n{MARK}\n",
        exec_arg(exec)
    )
}

/// `exec` as the program of an `Exec` key: quoted when it holds a reserved
/// character, `%` doubled (Desktop Entry Specification, "The Exec key").
fn exec_arg(exec: &str) -> String {
    let exec = exec.replace('%', "%%");
    const RESERVED: &[char] = &[
        ' ', '\t', '"', '\'', '\\', '>', '<', '~', '|', '&', ';', '$', '*', '?', '#', '(', ')', '`',
    ];
    if !exec.contains(RESERVED) {
        return exec;
    }
    let mut out = String::from("\"");
    for c in exec.chars() {
        if matches!(c, '"' | '`' | '$' | '\\') {
            out.push('\\');
        }
        out.push(c);
    }
    out.push('"');
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    /// Our entry is current.
    Keep,
    /// No entry, or ours points at another binary.
    Write,
    /// A package provides the entry now; ours goes.
    Remove,
    /// A package's entry, or the user's own: nothing to do.
    Leave,
}

/// What to do with the user's entry, which holds `current`, when the
/// binary's entry would be `wanted`.
pub fn plan(packaged: bool, current: Option<&str>, wanted: &str) -> Action {
    let ours = current.is_some_and(|c| c.lines().any(|l| l.trim() == MARK));
    match current {
        Some(_) if packaged && ours => Action::Remove,
        _ if packaged => Action::Leave,
        Some(_) if !ours => Action::Leave,
        Some(c) if c == wanted => Action::Keep,
        _ => Action::Write,
    }
}

/// Brings the user's entry and icons in line with the binary at `exec`.
pub fn ensure(dirs: &Dirs, exec: &str) -> std::io::Result<Action> {
    let user = dirs.entry();
    let current = std::fs::read_to_string(&user).ok();
    let wanted = entry(exec);
    let action = plan(dirs.packaged(), current.as_deref(), &wanted);
    match action {
        Action::Write | Action::Keep => {
            for (size, png) in ICONS {
                write_if_changed(&dirs.icon(size), png)?;
            }
            write_if_changed(&user, wanted.as_bytes())?;
        }
        Action::Remove => {
            std::fs::remove_file(&user)?;
            for (size, _) in ICONS {
                let _ = std::fs::remove_file(dirs.icon(size));
            }
        }
        Action::Leave => {}
    }
    Ok(action)
}

/// `ensure` for this process: the AppImage it runs from, else its binary.
/// Sandboxed packages (Flatpak, Snap) bring their own entry.
#[cfg(target_os = "linux")]
pub fn ensure_here() {
    if std::env::var_os("FLATPAK_ID").is_some() || std::env::var_os("SNAP").is_some() {
        return;
    }
    let exec = std::env::var_os("APPIMAGE").map(PathBuf::from).or_else(|| {
        std::env::current_exe()
            .ok()
            .and_then(|p| p.canonicalize().ok())
    });
    let (Some(dirs), Some(exec)) = (Dirs::from_env(), exec) else {
        return;
    };
    if let Err(e) = ensure(&dirs, &exec.to_string_lossy()) {
        eprintln!(
            "tachyon-desktop: cannot write {}: {e}",
            dirs.entry().display()
        );
    }
}

fn write_if_changed(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if std::fs::read(path).is_ok_and(|b| b == bytes) {
        return Ok(());
    }
    let dir = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(
        ".{}.tmp",
        path.file_name().unwrap_or_default().to_string_lossy()
    ));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dirs(name: &str) -> Dirs {
        let root = std::env::temp_dir().join(format!(
            "tachyon-desktop-entry-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        Dirs {
            home: root.join("home"),
            system: vec![root.join("usr")],
        }
    }

    #[test]
    fn exec_is_quoted_only_when_it_must_be() {
        assert_eq!(
            exec_arg("/opt/tachyon/tachyon-desktop"),
            "/opt/tachyon/tachyon-desktop"
        );
        assert_eq!(exec_arg("/opt/a b/t"), "\"/opt/a b/t\"");
        assert_eq!(exec_arg("/x/$HOME`\\\"/t"), "\"/x/\\$HOME\\`\\\\\\\"/t\"");
        assert_eq!(exec_arg("/x/100%/t"), "/x/100%%/t");
    }

    #[test]
    fn entry_names_the_app_id_the_window_carries() {
        let e = entry("/opt/t/tachyon-desktop");
        assert!(e.starts_with("[Desktop Entry]\n"));
        assert!(e.contains("\nStartupWMClass=Tachyon\n") && e.contains("\nIcon=tachyon-desktop\n"));
        assert_eq!(ENTRY, format!("{APP_ID}.desktop"));
    }

    #[test]
    fn plan_writes_keeps_and_yields_to_packages_and_the_user() {
        let wanted = entry("/a/tachyon-desktop");
        let moved = entry("/b/tachyon-desktop");
        assert_eq!(plan(false, None, &wanted), Action::Write);
        assert_eq!(plan(false, Some(&wanted), &wanted), Action::Keep);
        assert_eq!(plan(false, Some(&moved), &wanted), Action::Write);
        let users = "[Desktop Entry]\nName=My Tachyon\nExec=/a/tachyon-desktop --hidden\n";
        assert_eq!(plan(false, Some(users), &wanted), Action::Leave);
        assert_eq!(plan(true, Some(&moved), &wanted), Action::Remove);
        assert_eq!(plan(true, Some(users), &wanted), Action::Leave);
        assert_eq!(plan(true, None, &wanted), Action::Leave);
    }

    #[test]
    fn ensure_writes_the_entry_and_icons_then_steps_aside_for_a_package() {
        let d = dirs("cycle");
        assert_eq!(ensure(&d, "/a/tachyon-desktop").unwrap(), Action::Write);
        assert_eq!(
            std::fs::read_to_string(d.entry()).unwrap(),
            entry("/a/tachyon-desktop")
        );
        assert_eq!(std::fs::read(d.icon("128x128")).unwrap(), ICONS[1].1);
        assert_eq!(ensure(&d, "/a/tachyon-desktop").unwrap(), Action::Keep);
        assert_eq!(ensure(&d, "/b/tachyon-desktop").unwrap(), Action::Write);
        assert!(
            std::fs::read_to_string(d.entry())
                .unwrap()
                .contains("Exec=/b/tachyon-desktop\n")
        );

        let pkg = d.system[0].join("applications");
        std::fs::create_dir_all(&pkg).unwrap();
        std::fs::write(pkg.join(ENTRY), "[Desktop Entry]\nName=Tachyon\n").unwrap();
        assert_eq!(ensure(&d, "/b/tachyon-desktop").unwrap(), Action::Remove);
        assert!(!d.entry().exists() && !d.icon("32x32").exists());
        assert_eq!(ensure(&d, "/b/tachyon-desktop").unwrap(), Action::Leave);
        let _ = std::fs::remove_dir_all(d.home.parent().unwrap());
    }
}
