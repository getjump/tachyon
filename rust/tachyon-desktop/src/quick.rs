//! The quick prompt: a small window a global shortcut shows over any app.

use crate::app::App;
use tauri::{AppHandle, Manager};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};

pub const LABEL: &str = "quick";

/// Replaces the registered shortcut with `accel`; an empty one turns the
/// shortcut off.
pub fn register(app: &AppHandle, accel: &str) -> Result<(), String> {
    let gs = app.global_shortcut();
    let _ = gs.unregister_all();
    if accel.trim().is_empty() {
        return Ok(());
    }
    gs.register(accel.trim()).map_err(|e| {
        format!("cannot use {accel} as the shortcut: {e}. Another app may already use it.")
    })
}

pub fn plugin() -> tauri::plugin::TauriPlugin<tauri::Wry> {
    tauri_plugin_global_shortcut::Builder::new()
        .with_handler(|app, _shortcut, event| {
            if event.state() == ShortcutState::Pressed {
                toggle(app);
            }
        })
        .build()
}

pub fn toggle(app: &AppHandle) {
    let Some(w) = app.get_webview_window(LABEL) else {
        return;
    };
    if w.is_visible().unwrap_or(false) && w.is_focused().unwrap_or(false) {
        hide(app);
    } else {
        let _ = w.center();
        let _ = w.show();
        let _ = w.set_focus();
    }
}

/// Hides the window; with the main window hidden too, the app steps back so
/// the previous app gets the keyboard again.
pub fn hide(app: &AppHandle) {
    if let Some(w) = app.get_webview_window(LABEL) {
        let _ = w.hide();
    }
    let main_visible = app
        .get_webview_window("main")
        .is_some_and(|w| w.is_visible().unwrap_or(false));
    #[cfg(target_os = "macos")]
    if !main_visible {
        let _ = app.hide();
    }
    let _ = main_visible;
}

#[tauri::command]
pub async fn quick_hide(app: AppHandle) -> Result<(), String> {
    hide(&app);
    Ok(())
}

/// Opens the main window on a page: the tray and the quick prompt use it.
#[tauri::command]
pub async fn open_page(app: AppHandle, page: String) -> Result<(), String> {
    use tauri::Emitter;
    if let Some(w) = app.get_webview_window(LABEL) {
        let _ = w.hide();
    }
    crate::show_main(&app);
    app.emit_to("main", "go", page).map_err(|e| e.to_string())
}

pub fn apply_saved(app: &AppHandle) {
    let accel = app.state::<App>().store.get().quick_shortcut;
    if let Err(e) = register(app, &accel) {
        app.state::<App>().notify("warn", e, None);
    }
}
