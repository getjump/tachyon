#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod agents;
mod app;
mod catalog;
mod config;
mod hf;
mod server;
mod settings;
mod sys;
mod tray;

use app::App;
use std::sync::atomic::Ordering;
use std::time::Duration;
use tauri::{AppHandle, Manager, RunEvent, WindowEvent};

pub fn show_main(app: &AppHandle) {
    #[cfg(target_os = "macos")]
    let _ = app.set_activation_policy(tauri::ActivationPolicy::Regular);
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
    }
}

fn hide_main(app: &AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.hide();
    }
    #[cfg(target_os = "macos")]
    let _ = app.set_activation_policy(tauri::ActivationPolicy::Accessory);
}

/// Quits after stopping a server this app started (SIGTERM lets it write
/// its prefix snapshots) and cancelling downloads; partial files stay and
/// resume next time.
pub fn request_quit(app: &AppHandle) {
    let state = app.state::<App>();
    if state.quitting.swap(true, Ordering::SeqCst) {
        return;
    }
    hide_main(app);
    state.downloads.cancel_all();
    let stop = state.store.get().stop_on_quit && state.server.owns_process();
    let app = app.clone();
    std::thread::spawn(move || {
        if stop {
            app.state::<App>()
                .server
                .stop_and_wait(Duration::from_secs(20));
        }
        app.exit(0);
    });
}

fn main() {
    let start_hidden = std::env::args().any(|a| a == "--hidden");
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            show_main(app);
        }))
        .invoke_handler(tauri::generate_handler![
            app::snapshot,
            app::notice_dismiss,
            app::logs,
            app::server_start,
            app::server_stop,
            app::server_restart,
            app::smoke_test,
            app::prefs_get,
            app::prefs_set,
            app::schema,
            app::profile_get,
            app::profile_check,
            app::profile_save,
            app::profile_select,
            app::profile_create,
            app::profile_delete,
            app::models,
            app::model_download,
            app::model_cancel,
            app::model_dismiss,
            app::model_delete,
            app::model_use,
            app::model_locate,
            app::model_add,
            app::model_forget,
            app::agents_list,
            app::agent_launch,
            app::reveal,
            app::open_url,
            app::quit,
        ])
        .setup(move |app| {
            let config_dir = app.path().app_config_dir()?;
            let data_dir = app.path().app_data_dir()?;
            std::fs::create_dir_all(&data_dir)?;
            let state = App::new(config_dir, data_dir);
            app.manage(state);
            app.manage(tray::TrayState::new());
            let handle = app.handle().clone();
            std::thread::spawn(move || handle.state::<App>().resolve_path_env());
            tray::create(app.handle())?;
            tauri::async_runtime::spawn(app::poll(app.handle().clone()));
            if start_hidden {
                hide_main(app.handle());
            } else {
                show_main(app.handle());
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                if window.label() == "main" && !window.app_handle().state::<App>().quitting.load(Ordering::SeqCst) {
                    api.prevent_close();
                    hide_main(window.app_handle());
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("failed to build the app");

    app.run(|app, event| match event {
        RunEvent::ExitRequested { api, .. } => {
            if !app.state::<App>().quitting.load(Ordering::SeqCst) {
                api.prevent_exit();
                request_quit(app);
            }
        }
        RunEvent::Exit => {
            let state = app.state::<App>();
            if state.server.owns_process() {
                state.server.stop_and_wait(Duration::from_secs(5));
            }
        }
        #[cfg(target_os = "macos")]
        RunEvent::Reopen { .. } => show_main(app),
        _ => {}
    });
}
