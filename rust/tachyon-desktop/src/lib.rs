//! tachyon-desktop: on macOS, Windows and Linux a tray app that runs the
//! server; on Android a client for a server another computer shares
//! (`mobile`) and, in builds with the `ondevice` feature, a model on the
//! phone itself (`local`).

#[cfg(desktop)]
mod acp;
#[cfg(desktop)]
mod acp_host;
#[cfg(desktop)]
mod agents;
#[cfg(desktop)]
mod app;
#[cfg(desktop)]
mod bench;
#[cfg(desktop)]
mod board;
#[cfg(desktop)]
mod builtin_agent;
#[cfg(desktop)]
mod caches;
#[cfg(desktop)]
mod catalog;
#[cfg_attr(mobile, allow(dead_code))]
mod chat;
mod cloud;
#[cfg_attr(mobile, allow(dead_code))]
mod config;
#[cfg(desktop)]
mod connect;
#[cfg(desktop)]
mod control;
#[cfg(desktop)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod desktop_entry;
mod device;
#[cfg(desktop)]
mod engine;
#[cfg(desktop)]
mod front;
#[cfg_attr(mobile, allow(dead_code))]
mod gate;
mod gguf_hub;
#[cfg(desktop)]
mod hf;
mod journal;
mod local;
mod look;
#[cfg(desktop)]
mod mac_mcp;
#[cfg(desktop)]
mod mac_screen;
#[cfg_attr(desktop, allow(dead_code))]
mod mcp_client;
#[cfg(desktop)]
mod mesh;
mod mobile;
#[cfg_attr(desktop, allow(dead_code))]
mod pet;
#[cfg_attr(desktop, allow(dead_code))]
mod phone_agent;
#[cfg(desktop)]
mod quick;
#[cfg_attr(desktop, allow(dead_code))]
mod repl;
#[cfg(desktop)]
mod server;
#[cfg(desktop)]
mod settings;
#[cfg_attr(mobile, allow(dead_code))]
mod share;
#[cfg(desktop)]
mod storage;
#[cfg(desktop)]
mod sys;
#[cfg(desktop)]
mod tachy;
#[cfg(desktop)]
mod terminal;
#[cfg(desktop)]
mod tern;
mod text_only;
#[cfg(desktop)]
mod tray;
#[cfg(desktop)]
mod update;
mod voice;
#[cfg(desktop)]
mod voice_engine;
#[cfg(desktop)]
mod watch;
#[cfg_attr(mobile, allow(dead_code))]
mod web;
mod work;

#[cfg(desktop)]
use app::App;
#[cfg(desktop)]
use std::sync::atomic::Ordering;
#[cfg(desktop)]
use std::time::Duration;
#[cfg(desktop)]
use tauri::{AppHandle, Manager, RunEvent, WindowEvent};

#[cfg(desktop)]
pub fn show_main(app: &AppHandle) {
    #[cfg(target_os = "macos")]
    let _ = app.set_activation_policy(tauri::ActivationPolicy::Regular);
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
    }
}

#[cfg(desktop)]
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
#[cfg(desktop)]
pub fn request_quit(app: &AppHandle) {
    let state = app.state::<App>();
    if state.quitting.swap(true, Ordering::SeqCst) {
        return;
    }
    hide_main(app);
    control::forget(app);
    state.downloads.cancel_all();
    if let Some(r) = state.share.lock().unwrap().take() {
        r.stop();
    }
    if let Some((_, Some(a))) = state.worker_advert.lock().unwrap().take() {
        a.stop();
    }
    state.worker.stop();
    let stop = state.store.get().stop_on_quit && state.server.owns_process();
    let app = app.clone();
    std::thread::spawn(move || {
        app.state::<App>()
            .worker
            .stop_and_wait(Duration::from_secs(10));
        if stop {
            app.state::<App>()
                .server
                .stop_and_wait(Duration::from_secs(20));
        }
        app.exit(0);
    });
}

#[cfg(mobile)]
#[tauri::mobile_entry_point]
pub fn run() {
    mobile::run()
}

#[cfg(desktop)]
pub fn run() {
    // `tachyon-desktop status` and the other control commands talk to the
    // running app and exit; they never open a window.
    let argv: Vec<String> = std::env::args().skip(1).collect();
    // The MCP server a coding agent spawns for screen control; it speaks on
    // stdio and never opens a window.
    if argv.first().is_some_and(|c| c == "mac-mcp") {
        mac_mcp::serve(&argv[1..]);
        std::process::exit(0);
    }
    if argv
        .first()
        .is_some_and(|c| control::COMMANDS.contains(&c.as_str()) || c == "help" || c == "--help")
    {
        std::process::exit(control::client(&argv));
    }
    // Before GTK starts: the window's app id, and an entry for it to name.
    #[cfg(target_os = "linux")]
    {
        desktop_entry::set_app_id();
        desktop_entry::ensure_here();
    }
    let start_hidden = std::env::args().any(|a| a == "--hidden");
    control::migrate_legacy_dirs();
    let builder = tauri::Builder::default();
    #[cfg(desktop)]
    let builder = match update::pubkey() {
        Some(key) => builder.plugin(tauri_plugin_updater::Builder::new().pubkey(key).build()),
        None => builder,
    };
    let app = builder
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            show_main(app);
        }))
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_autostart::init(
            tauri_plugin_autostart::MacosLauncher::LaunchAgent,
            Some(vec!["--hidden"]),
        ))
        .plugin(quick::plugin())
        .invoke_handler(tauri::generate_handler![
            app::snapshot,
            app::notice_dismiss,
            app::logs,
            app::diagnostics,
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
            app::model_adopt,
            app::caches_scan,
            app::model_add,
            app::model_forget,
            app::agents_list,
            app::agent_launch,
            app::acp_agents,
            app::acp_open,
            app::acp_prompt,
            app::acp_answer,
            app::acp_cancel,
            app::acp_events,
            app::acp_sessions,
            app::acp_option,
            app::acp_close,
            app::tern_state,
            app::tern_apply,
            app::connect_list,
            app::terminals,
            app::agent_connect,
            app::storage_get,
            app::prefix_clear,
            app::pins_clear,
            app::hub_search,
            app::hub_probe,
            app::board_get,
            app::share_get,
            app::share_set,
            app::clients_get,
            app::client_add,
            app::client_remove,
            app::client_pin,
            app::share_discover,
            app::worker_start,
            app::worker_stop,
            app::worker_forget,
            app::mesh_discover,
            app::update_check,
            update::update_install,
            engine::engine_get,
            engine::engine_install,
            app::history_get,
            app::autostart_set,
            chat::chat_send,
            chat::chat_stop,
            chat::chats_load,
            chat::chats_store,
            chat::clipboard_set,
            bench::bench_run,
            bench::bench_history,
            quick::quick_hide,
            quick::open_page,
            app::reveal,
            app::open_url,
            app::quit,
            cloud::cloud_state,
            cloud::cloud_key,
            cloud::cloud_server,
            cloud::cloud_remove,
            cloud::cloud_list,
            cloud::cloud_pick,
            cloud::cloud_talk_set,
            cloud::cloud_talk_key,
            voice::voice_state,
            voice::voice_download,
            voice::voice_cancel,
            voice::voice_delete,
            voice::voice_use,
            voice::voice_sample,
            tachy::voice_dictate,
            tachy::voice_dictate_stop,
            tachy::tachy_ready,
            tachy::tachy_say,
            tachy::tachy_answer,
            tachy::tachy_stop,
            tachy::tachy_new,
            tachy::tachy_option,
            tachy::tachy_mic,
            tachy::tachy_sound,
            tachy::tachy_listen,
            tachy::tachy_layout,
            tachy::tachy_talk,
            tachy::tachy_ask,
            tachy::tachy_open_app,
            builtin_agent::builtin_choices,
            builtin_agent::builtin_choose,
            cloud::cloud_screen_set,
        ])
        .setup(move |app| {
            let config_dir = app.path().app_config_dir()?;
            let data_dir = app.path().app_data_dir()?;
            std::fs::create_dir_all(&data_dir)?;
            let voices = voice::Voices::new(data_dir.join("voice"), &config_dir);
            app.manage(voices.clone());
            app.manage(cloud::Cloud::new(
                &config_dir,
                cloud::system_keys(&config_dir),
            ));
            app.manage(builtin_agent::agents(app.handle(), &config_dir, &data_dir));
            let state = App::new(config_dir, data_dir);
            app.manage(state);
            app.manage(tray::TrayState::new());
            app.manage(acp_host::Host::default());
            let handle = app.handle().clone();
            std::thread::spawn(move || {
                let state = handle.state::<App>();
                state.resolve_path_env();
                if state.store.get().start_server_on_launch {
                    match app::start_server_quiet(&state, false) {
                        Ok(out) if !out.started => {
                            state.notify("warn", out.warnings.join(" "), Some("start-force"))
                        }
                        Ok(_) => {}
                        Err(e) => state.notify("error", e, None),
                    }
                }
            });
            tray::create(app.handle())?;
            quick::apply_saved(app.handle());
            tachy::start(app.handle(), &voices)?;
            app::reconcile_share(app.handle());
            front::reconcile(app.handle());
            control::serve(app.handle().clone());
            tauri::async_runtime::spawn(app::poll(app.handle().clone()));
            if start_hidden {
                hide_main(app.handle());
            } else {
                show_main(app.handle());
            }
            Ok(())
        })
        .on_window_event(|window, event| match event {
            WindowEvent::CloseRequested { api, .. } => {
                if !window
                    .app_handle()
                    .state::<App>()
                    .quitting
                    .load(Ordering::SeqCst)
                {
                    api.prevent_close();
                    if window.label() == "main" {
                        hide_main(window.app_handle());
                    } else if window.label() == tachy::LABEL {
                        tachy::toggle(window.app_handle());
                    } else {
                        quick::hide(window.app_handle());
                    }
                }
            }
            WindowEvent::Focused(false) if window.label() == quick::LABEL => {
                let _ = window.hide();
            }
            _ => {}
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
                // Past the grace the server is killed; a shorter wait would
                // let the app exit first and leave the server running.
                state
                    .server
                    .stop_and_wait(server::STOP_GRACE + Duration::from_secs(3));
            }
            if state.worker.owns_process() {
                state.worker.stop_and_wait(Duration::from_secs(5));
            }
            app.state::<acp_host::Host>().close_all();
        }
        #[cfg(target_os = "macos")]
        RunEvent::Reopen { .. } => show_main(app),
        _ => {}
    });
}
