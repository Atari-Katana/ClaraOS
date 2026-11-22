//! Restrained Victorian color palette, circa-1895 serif fonts, and GPUI Kit theme integration.

use std::borrow::Cow;

use gpui::{hsla, rgb, App, Hsla};
use gpui_component::Theme;

/// 1894–1895 Gilded Age editorial serif (Century / URW C059) for body & UI copy.
pub const GILDED_SERIF_FAMILY: &str = "C059";
/// 19th-century Victorian display titling serif (Girassol) for headings & masthead.
pub const VICTORIAN_TITLE_FAMILY: &str = "Girassol";

/// Load bundled 1895 / Victorian serif fonts from `assets/fonts/` into GPUI's text system.
pub fn load_victorian_fonts(cx: &App) {
    let fonts: Vec<Cow<'static, [u8]>> = vec![
        Cow::Borrowed(include_bytes!("../../../assets/fonts/C059-Roman.otf")),
        Cow::Borrowed(include_bytes!("../../../assets/fonts/C059-Bold.otf")),
        Cow::Borrowed(include_bytes!("../../../assets/fonts/C059-Italic.otf")),
        Cow::Borrowed(include_bytes!("../../../assets/fonts/C059-BdIta.otf")),
        Cow::Borrowed(include_bytes!("../../../assets/fonts/Girassol-Regular.ttf")),
        Cow::Borrowed(include_bytes!("../../../assets/fonts/Ewert-Regular.ttf")),
    ];
    if let Err(err) = cx.text_system().add_fonts(fonts) {
        tracing::warn!(error = %err, "failed to register bundled Victorian fonts");
    }
}

/// Deep green `#20352C` — primary ink on cream/parchment, or deep header surface.
pub const DEEP_GREEN_HEX: u32 = 0x0020_352C;
/// Muted green `#4E6D5A` — secondary text, borders, and subtle controls.
pub const MUTED_GREEN_HEX: u32 = 0x004E_6D5A;
/// Sage `#8FAE93` — focus highlights, active indicators, and soft borders.
pub const SAGE_HEX: u32 = 0x008F_AE93;
/// Parchment `#D3C4A6` — cards, sidebar, and user message surface.
pub const PARCHMENT_HEX: u32 = 0x00D3_C4A6;
/// Cream `#F4F0E4` — main canvas and Clara message surface.
pub const CREAM_HEX: u32 = 0x00F4_F0E4;

/// Sealing-wax crimson for genuine errors and emergency stop states (high contrast on cream).
pub const ERROR_CRIMSON_HEX: u32 = 0x008B_2620;
/// Warm amber for interrupted / cancelling states (high contrast on cream).
pub const WARN_AMBER_HEX: u32 = 0x007A_4E10;

/// Restrained Victorian palette tokens.
#[derive(Debug, Clone, Copy)]
pub struct VictorianPalette {
    pub deep_green: Hsla,
    pub muted_green: Hsla,
    pub sage: Hsla,
    pub parchment: Hsla,
    pub cream: Hsla,
    pub error_crimson: Hsla,
    pub warn_amber: Hsla,
}

impl VictorianPalette {
    #[must_use]
    pub fn light() -> Self {
        Self {
            deep_green: rgb(DEEP_GREEN_HEX).into(),
            muted_green: rgb(MUTED_GREEN_HEX).into(),
            sage: rgb(SAGE_HEX).into(),
            parchment: rgb(PARCHMENT_HEX).into(),
            cream: rgb(CREAM_HEX).into(),
            error_crimson: rgb(ERROR_CRIMSON_HEX).into(),
            warn_amber: rgb(WARN_AMBER_HEX).into(),
        }
    }
}

/// Apply the restrained Victorian palette to `gpui_component::Theme`.
pub fn apply_victorian_theme(cx: &mut App) {
    let p = VictorianPalette::light();
    let theme = Theme::global_mut(cx);
    theme.font_family = GILDED_SERIF_FAMILY.into();
    theme.mono_font_family = GILDED_SERIF_FAMILY.into();
    theme.background = p.cream;
    theme.foreground = p.deep_green;
    theme.muted = p.parchment;
    theme.muted_foreground = p.muted_green;
    theme.border = p.muted_green;
    theme.input = p.cream;
    theme.ring = p.sage;
    theme.primary = p.deep_green;
    theme.primary_foreground = p.cream;
    theme.secondary = p.parchment;
    theme.secondary_foreground = p.deep_green;
    theme.accent = p.sage;
    theme.accent_foreground = p.deep_green;
    theme.danger = p.error_crimson;
    theme.danger_foreground = p.cream;
    theme.warning = p.warn_amber;
    theme.warning_foreground = p.cream;
    theme.scrollbar_thumb = hsla(0.39, 0.16, 0.37, 0.55);
    theme.scrollbar_thumb_hover = p.muted_green;
}
