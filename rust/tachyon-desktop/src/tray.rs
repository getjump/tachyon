use crate::app::{self, App};
use crate::server::Phase;
use crate::watch::Level;
use std::sync::Mutex;
use std::time::Duration;
use tauri::image::Image;
use tauri::menu::{CheckMenuItem, Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::tray::{MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, Wry};

const TRAY_ID: &str = "tachyon";

struct Handles {
    status: MenuItem<Wry>,
    toggle: MenuItem<Wry>,
    restart: MenuItem<Wry>,
    downloads: Option<MenuItem<Wry>>,
}

/// What the tray icon says at a glance. The memory guard's warning outranks
/// the server phase, so a swap climb shows before the status line is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mood {
    Idle,
    Running,
    Warning,
}

fn mood(phase: Phase, level: Level) -> Mood {
    if level != Level::Ok {
        Mood::Warning
    } else if matches!(phase, Phase::Ready | Phase::External) {
        Mood::Running
    } else {
        Mood::Idle
    }
}

pub struct TrayState {
    handles: Mutex<Option<Handles>>,
    shape: Mutex<String>,
    texts: Mutex<(String, String, bool, String, bool)>,
    icon: Mutex<Option<Mood>>,
}

impl TrayState {
    pub fn new() -> Self {
        Self {
            handles: Mutex::new(None),
            shape: Mutex::new(String::new()),
            texts: Mutex::new(Default::default()),
            icon: Mutex::new(None),
        }
    }
}

fn icon_bytes(mood: Mood) -> &'static [u8] {
    let bytes: &'static [u8] = if cfg!(target_os = "macos") {
        match mood {
            Mood::Running => include_bytes!("../icons/tray.png"),
            Mood::Idle => include_bytes!("../icons/tray-idle.png"),
            Mood::Warning => include_bytes!("../icons/tray-warning.png"),
        }
    } else {
        match mood {
            Mood::Running => include_bytes!("../icons/tray-color.png"),
            Mood::Idle => include_bytes!("../icons/tray-color-idle.png"),
            Mood::Warning => include_bytes!("../icons/tray-warning-color.png"),
        }
    };
    bytes
}

fn icon(mood: Mood) -> Image<'static> {
    Image::from_bytes(icon_bytes(mood)).expect("tray icon")
}

pub fn create(app: &AppHandle) -> tauri::Result<()> {
    let (menu, handles) = build_menu(app)?;
    *app.state::<TrayState>().handles.lock().unwrap() = Some(handles);
    let tray = TrayIconBuilder::with_id(TRAY_ID)
        .icon_templated(icon(Mood::Idle))
        .tooltip("Tachyon")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(|app, event| on_menu(app, event.id().as_ref()))
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                crate::show_main(tray.app_handle());
            }
        })
        .build(app)?;
    let _ = tray;
    let app = app.clone();
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(Duration::from_millis(900));
            if app
                .state::<App>()
                .quitting
                .load(std::sync::atomic::Ordering::Relaxed)
            {
                return;
            }
            let handle = app.clone();
            let _ = app.run_on_main_thread(move || refresh(&handle));
        }
    });
    Ok(())
}

fn shape_key(app: &AppHandle) -> String {
    let state = app.state::<App>();
    let cfg = state.store.get();
    let agents: Vec<String> = app::agent_list(&state)
        .into_iter()
        .filter(|a| a.launch.is_some())
        .map(|a| format!("{}{}", a.id, a.installed))
        .collect();
    format!(
        "{:?}|{}|{}|{}",
        cfg.profiles.keys().collect::<Vec<_>>(),
        cfg.active_profile,
        agents.join(","),
        state
            .downloads
            .views()
            .iter()
            .any(|j| j.total > 0 || j.error.is_some())
    )
}

fn build_menu(app: &AppHandle) -> tauri::Result<(Menu<Wry>, Handles)> {
    let state = app.state::<App>();
    let cfg = state.store.get();
    let status = MenuItem::with_id(app, "status", "Server stopped", false, None::<&str>)?;
    let open = MenuItem::with_id(app, "open", "Open Tachyon", true, None::<&str>)?;
    let chat = MenuItem::with_id(app, "chat", "Chat", true, None::<&str>)?;
    let quick = MenuItem::with_id(app, "quick", "Quick prompt", true, None::<&str>)?;
    let tachy = MenuItem::with_id(app, "tachy", "Show or hide Tachy", true, None::<&str>)?;
    let toggle = MenuItem::with_id(app, "toggle", "Start server", true, None::<&str>)?;
    let restart = MenuItem::with_id(app, "restart", "Restart server", false, None::<&str>)?;
    let copy = MenuItem::with_id(app, "copy-url", "Copy API address", true, None::<&str>)?;

    let profiles = Submenu::with_id(app, "profiles", "Profile", true)?;
    for name in cfg.profiles.keys() {
        let item = CheckMenuItem::with_id(
            app,
            format!("profile:{name}"),
            name,
            true,
            *name == cfg.active_profile,
            None::<&str>,
        )?;
        profiles.append(&item)?;
    }

    let agents = Submenu::with_id(app, "agents", "Open coding agent", true)?;
    for a in app::agent_list(&state)
        .into_iter()
        .filter(|a| a.launch.is_some())
    {
        let label = if a.installed {
            a.name.to_string()
        } else {
            format!("{} (not installed)", a.name)
        };
        let item = MenuItem::with_id(
            app,
            format!("agent:{}", a.id),
            label,
            a.installed,
            None::<&str>,
        )?;
        agents.append(&item)?;
    }

    let sep = || PredefinedMenuItem::separator(app);
    let menu = Menu::new(app)?;
    menu.append(&status)?;
    menu.append(&open)?;
    menu.append(&chat)?;
    menu.append(&quick)?;
    menu.append(&tachy)?;
    menu.append(&sep()?)?;
    menu.append(&toggle)?;
    menu.append(&restart)?;
    menu.append(&copy)?;
    menu.append(&profiles)?;
    menu.append(&agents)?;
    let has_downloads = state
        .downloads
        .views()
        .iter()
        .any(|j| j.total > 0 || j.error.is_some());
    let downloads = if has_downloads {
        let d = MenuItem::with_id(app, "downloads", "Downloads", true, None::<&str>)?;
        menu.append(&sep()?)?;
        menu.append(&d)?;
        Some(d)
    } else {
        None
    };
    menu.append(&sep()?)?;
    let quit = MenuItem::with_id(app, "quit", "Quit Tachyon", true, None::<&str>)?;
    menu.append(&quit)?;
    Ok((
        menu,
        Handles {
            status,
            toggle,
            restart,
            downloads,
        },
    ))
}

fn tray(app: &AppHandle) -> Option<TrayIcon<Wry>> {
    app.tray_by_id(TRAY_ID)
}

fn refresh(app: &AppHandle) {
    let ts = app.state::<TrayState>();
    let key = shape_key(app);
    let rebuilt = {
        let mut shape = ts.shape.lock().unwrap();
        if *shape != key {
            *shape = key;
            true
        } else {
            false
        }
    };
    if rebuilt && let (Ok((menu, handles)), Some(t)) = (build_menu(app), tray(app)) {
        let _ = t.set_menu(Some(menu));
        *ts.handles.lock().unwrap() = Some(handles);
        *ts.texts.lock().unwrap() = Default::default();
        // Some platforms drop the icon with the old menu; the previous
        // code re-applied it here too, so forget what was applied.
        *ts.icon.lock().unwrap() = None;
    }
    let state = app.state::<App>();
    let v = state.server.view();
    let addr = v.base_url.trim_start_matches("http://").to_string();
    let (guard_level, guard) = {
        let g = state.guard.lock().unwrap();
        let growth = g.growth();
        (
            g.level,
            (g.level != Level::Ok).then(|| format!(" - swap +{}/min", crate::hf::gb(growth))),
        )
    };
    let status = match v.phase {
        Phase::Ready => format!("Ready: {} at {addr}", v.model_id),
        Phase::Starting => "Loading the model...".to_string(),
        Phase::Stopping => "Stopping...".to_string(),
        Phase::Failed => "Server failed, open for details".to_string(),
        Phase::External => format!("Running at {addr} (started elsewhere)"),
        Phase::Stopped => "Server stopped".to_string(),
    } + guard.as_deref().unwrap_or("");
    let running = matches!(v.phase, Phase::Ready | Phase::Starting | Phase::Stopping);
    let toggle = if running {
        "Stop server"
    } else {
        "Start server"
    };
    let toggle_enabled = v.phase != Phase::Stopping && v.phase != Phase::External;
    let jobs = state.downloads.views();
    let downloads = {
        let active: Vec<_> = jobs.iter().filter(|j| j.total > 0).collect();
        let done: u64 = active.iter().map(|j| j.done).sum();
        let total: u64 = active.iter().map(|j| j.total).sum();
        if jobs.iter().any(|j| j.error.is_some()) {
            "Download failed, open for details".to_string()
        } else if total > 0 && done < total {
            format!(
                "Downloading {:.0}% of {}",
                done as f64 * 100.0 / total as f64,
                crate::hf::gb(total)
            )
        } else {
            "Downloads finished".to_string()
        }
    };
    let current_mood = mood(v.phase, guard_level);
    // Remember the glyph only once the platform took it, so a failed
    // set_icon is retried on the next refresh instead of being cached.
    let applied = *ts.icon.lock().unwrap();
    if applied != Some(current_mood)
        && let Some(t) = tray(app)
        && t.set_icon_templated(Some(icon(current_mood))).is_ok()
    {
        *ts.icon.lock().unwrap() = Some(current_mood);
    }
    let next = (
        status.clone(),
        toggle.to_string(),
        toggle_enabled,
        downloads.clone(),
        v.phase == Phase::Ready,
    );
    let mut last = ts.texts.lock().unwrap();
    if *last == next {
        return;
    }
    *last = next;
    drop(last);
    if let Some(h) = ts.handles.lock().unwrap().as_ref() {
        let _ = h.status.set_text(&status);
        let _ = h.toggle.set_text(toggle);
        let _ = h.toggle.set_enabled(toggle_enabled);
        let _ = h.restart.set_enabled(v.phase == Phase::Ready && v.owned);
        if let Some(d) = &h.downloads {
            let _ = d.set_text(&downloads);
        }
    }
    if let Some(t) = tray(app) {
        let _ = t.set_tooltip(Some(format!("Tachyon: {status}")));
    }
}

fn on_menu(app: &AppHandle, id: &str) {
    let state = app.state::<App>();
    match id {
        "open" | "downloads" | "status" => crate::show_main(app),
        "chat" => {
            use tauri::Emitter;
            crate::show_main(app);
            let _ = app.emit_to("main", "go", "chat");
        }
        "quick" => crate::quick::toggle(app),
        "tachy" => crate::tachy::toggle(app),
        "toggle" => {
            if state.server.owns_process() {
                state.server.stop();
            } else {
                match app::start_server(&state, false) {
                    Ok(out) if !out.started => {
                        state.notify("warn", out.warnings.join(" "), Some("start-force"));
                        crate::show_main(app);
                    }
                    Ok(_) => {}
                    Err(e) => {
                        state.notify("error", e, None);
                        crate::show_main(app);
                    }
                }
            }
        }
        "restart" => {
            let app = app.clone();
            std::thread::spawn(move || {
                let state = app.state::<App>();
                state.server.stop_and_wait(Duration::from_secs(20));
                if let Err(e) = app::start_server(&state, true) {
                    state.notify("error", e, None);
                }
            });
        }
        "copy-url" => {
            let url = format!("{}/v1", state.base_url(&state.store.get()));
            if let Err(e) = crate::sys::copy_to_clipboard(&url) {
                state.notify("error", e, None);
                crate::show_main(app);
            }
        }
        "quit" => crate::request_quit(app),
        other => {
            if let Some(name) = other.strip_prefix("profile:") {
                if let Err(e) = app::select_profile(&state, name) {
                    state.notify("error", e, None);
                }
            } else if let Some(agent) = other.strip_prefix("agent:") {
                match app::launch_agent(app, agent, None, false) {
                    Ok(out) => match out.confirm {
                        None => state.notify("info", out.message, None),
                        Some(_) => {
                            state.notify(
                                "warn",
                                "The running server was not started by Tachyon. Open the agent from the Integrations page to confirm.",
                                None,
                            );
                            crate::show_main(app);
                        }
                    },
                    Err(e) => {
                        state.notify("error", e, None);
                        crate::show_main(app);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warning_outranks_the_server_phase() {
        assert_eq!(mood(Phase::Ready, Level::Warn), Mood::Warning);
        assert_eq!(mood(Phase::Ready, Level::Critical), Mood::Warning);
        assert_eq!(mood(Phase::Starting, Level::Critical), Mood::Warning);
        assert_eq!(mood(Phase::Stopped, Level::Warn), Mood::Warning);
    }

    #[test]
    fn icon_returns_to_normal_once_swap_stops_growing() {
        assert_eq!(mood(Phase::Ready, Level::Ok), Mood::Running);
        assert_eq!(mood(Phase::External, Level::Ok), Mood::Running);
        assert_eq!(mood(Phase::Starting, Level::Ok), Mood::Idle);
        assert_eq!(mood(Phase::Stopped, Level::Ok), Mood::Idle);
    }

    #[test]
    fn each_mood_has_its_own_icon() {
        assert_ne!(icon_bytes(Mood::Warning), icon_bytes(Mood::Running));
        assert_ne!(icon_bytes(Mood::Warning), icon_bytes(Mood::Idle));
        assert_ne!(icon_bytes(Mood::Running), icon_bytes(Mood::Idle));
    }
}
