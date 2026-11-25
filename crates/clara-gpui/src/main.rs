//! Entrypoint for the `clara-gpui` Linux-first desktop prototype.

mod app;
mod backend;
mod state;
mod theme;

use std::process::ExitCode;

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
                println!(
                    "OK: clara-gpui headless check passed (persona='{}', engine='{}', malformed={})",
                    loaded.core_config.persona_name,
                    loaded.core_config.inference.engine,
                    loaded.core_config_malformed || loaded.ui_prefs_malformed
                );
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("clara-gpui headless check failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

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

        if let Err(err) = cx.open_window(options, |window, cx| {
            let view = cx.new(|cx| ClaraGpuiApp::new(window, cx));
            cx.new(|cx| Root::new(view, window, cx))
        }) {
            eprintln!("failed to open clara-gpui window: {err}");
        }
    });

    ExitCode::SUCCESS
}
