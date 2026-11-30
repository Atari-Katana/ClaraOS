//! Entrypoint for the `clara-gpui` Linux-first desktop prototype.

mod app;
mod backend;
mod state;
mod theme;
mod ui_model;

use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use gpui::{px, size, App, AppContext, Bounds, WindowBounds, WindowOptions};
use gpui_component::Root;
use tracing_subscriber::EnvFilter;

use crate::app::ClaraGpuiApp;
use crate::state::load_settings_preserving_malformed;
use crate::theme::{apply_victorian_theme, load_victorian_fonts};

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    if std::env::args().any(|argument| argument == "--throughput-bench") {
        let paths = match clara_core::ClaraPaths::resolve() {
            Ok(paths) => paths,
            Err(error) => {
                eprintln!("failed to resolve ClaraOS paths: {error}");
                return ExitCode::FAILURE;
            }
        };
        let loaded = match load_settings_preserving_malformed(paths) {
            Ok(loaded) => loaded,
            Err(error) => {
                eprintln!("failed to load ClaraOS settings: {error}");
                return ExitCode::FAILURE;
            }
        };
        return match backend::run_headless_throughput_benchmark(loaded.paths, loaded.core_config) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("throughput benchmark failed: {error}");
                ExitCode::FAILURE
            }
        };
    }

    if std::env::args().any(|a| a == "--headless-check") {
        match clara_core::ClaraPaths::resolve().and_then(|p| {
            load_settings_preserving_malformed(p).map_err(clara_core::ClaraError::InvalidConfig)
        }) {
            Ok(loaded) => {
                let malformed = loaded.core_config_malformed || loaded.ui_prefs_malformed;
                if malformed {
                    eprintln!(
                        "FAIL: clara-gpui headless check detected malformed configuration (persona='{}', engine='{}', malformed=true)",
                        loaded.core_config.persona_name,
                        loaded.core_config.inference.engine
                    );
                    return ExitCode::FAILURE;
                }
                println!(
                    "OK: clara-gpui headless check passed (persona='{}', engine='{}', malformed=false)",
                    loaded.core_config.persona_name,
                    loaded.core_config.inference.engine,
                );
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("clara-gpui headless check failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let bench_first_render = std::env::args().any(|a| a == "--bench-first-render");
    if let Ok(paths) = clara_core::ClaraPaths::resolve() {
        if let Ok(loaded) = load_settings_preserving_malformed(paths.clone()) {
            if let Err(err) = clara_core::resolve_and_verify_license(&paths, &loaded.core_config) {
                eprintln!("offline commercial license check failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    }
    let bench_succeeded = Arc::new(AtomicBool::new(false));
    let bench_succeeded_for_window = Arc::clone(&bench_succeeded);

    let app = gpui_platform::application();
    app.run(move |cx: &mut App| {
        load_victorian_fonts(cx);
        gpui_component::init(cx);
        apply_victorian_theme(cx);

        let bounds = Bounds::centered(None, size(px(1200.0), px(800.0)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            window_min_size: Some(size(px(760.0), px(520.0))),
            ..Default::default()
        };

        let bench_flag = bench_succeeded_for_window.clone();
        if let Err(err) = cx.open_window(options, move |window, cx| {
            let view = cx.new(|cx| {
                if bench_first_render {
                    ClaraGpuiApp::new_for_bench(window, cx, bench_flag)
                } else {
                    ClaraGpuiApp::new(window, cx)
                }
            });
            cx.new(|cx| Root::new(view, window, cx))
        }) {
            eprintln!("failed to open clara-gpui window: {err}");
        }
    });

    if bench_first_render && !bench_succeeded.load(Ordering::SeqCst) {
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
