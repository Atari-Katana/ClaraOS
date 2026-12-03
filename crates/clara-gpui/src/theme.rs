//! `ClaraOS` Aged Parchment & Burgundy-Aubergine color palette and GPUI Kit theme integration.

use std::rc::Rc;

use gpui::{hsla, rgb, App, Hsla};
use gpui_component::{Theme, ThemeConfig, ThemeConfigColors, ThemeMode};

/// Aged parchment / cream paper page background `#F3E9D2`.
pub const CANVAS_HEX: u32 = 0x00F3_E9D2;
/// Slightly darker parchment for cards and sidebars `#E8DCC3`.
pub const SURFACE_HEX: u32 = 0x00E8_DCC3;
/// Elevated warm parchment for inputs and user cards `#EFE4CB`.
pub const SURFACE_ELEVATED_HEX: u32 = 0x00EF_E4CB;
/// Accent gold for borders, rules, icons, and decorative details `#B08D57`.
pub const BORDER_HEX: u32 = 0x00B0_8D57;
/// Sepia-black ink for body copy `#2A211C`.
pub const INK_PRIMARY_HEX: u32 = 0x002A_211C;
/// Muted warm sepia for secondary labels and telemetry `#5E4D42`.
pub const INK_SECONDARY_HEX: u32 = 0x005E_4D42;
/// Aged parchment ink for text on dark burgundy or forest-green surfaces `#F3E9D2`.
pub const INK_ON_DARK_HEX: u32 = 0x00F3_E9D2;
/// Light golden green for headers, nav, primary buttons, and Clara accent bar `#A3B86C`.
pub const ACCENT_HEX: u32 = 0x00A3_B86C;
/// Subtle warm parchment tint for soft highlights `#DFD1B2`.
pub const ACCENT_SOFT_HEX: u32 = 0x00DF_D1B2;
/// Victorian forest green for secondary buttons and tags `#1F3A2E`.
pub const SECONDARY_ACCENT_HEX: u32 = 0x001F_3A2E;
/// Links and hover states on parchment `#6B2A3A`.
pub const LINK_HOVER_HEX: u32 = 0x006B_2A3A;
/// Warm bronze-amber for warnings and interrupted / cancelling states `#9A6324`.
pub const WARN_AMBER_HEX: u32 = 0x009A_6324;
/// Deep burgundy for error, danger, and emergency stop indicators `#8C2F39`.
pub const ERROR_ROSE_HEX: u32 = 0x008C_2F39;

/// `ClaraOS` Aged Parchment & Burgundy-Aubergine palette tokens.
#[derive(Debug, Clone, Copy)]
pub struct ClaraPalette {
    pub canvas: Hsla,
    pub surface: Hsla,
    pub surface_elevated: Hsla,
    pub border: Hsla,
    pub ink_primary: Hsla,
    pub ink_secondary: Hsla,
    pub ink_on_dark: Hsla,
    pub accent: Hsla,
    pub accent_soft: Hsla,
    pub secondary_accent: Hsla,
    pub link_hover: Hsla,
    pub warn_amber: Hsla,
    pub error_rose: Hsla,
}

impl ClaraPalette {
    #[must_use]
    pub fn parchment() -> Self {
        Self {
            canvas: rgb(CANVAS_HEX).into(),
            surface: rgb(SURFACE_HEX).into(),
            surface_elevated: rgb(SURFACE_ELEVATED_HEX).into(),
            border: rgb(BORDER_HEX).into(),
            ink_primary: rgb(INK_PRIMARY_HEX).into(),
            ink_secondary: rgb(INK_SECONDARY_HEX).into(),
            ink_on_dark: rgb(INK_ON_DARK_HEX).into(),
            accent: rgb(ACCENT_HEX).into(),
            accent_soft: rgb(ACCENT_SOFT_HEX).into(),
            secondary_accent: rgb(SECONDARY_ACCENT_HEX).into(),
            link_hover: rgb(LINK_HOVER_HEX).into(),
            warn_amber: rgb(WARN_AMBER_HEX).into(),
            error_rose: rgb(ERROR_ROSE_HEX).into(),
        }
    }
}

/// Apply the `ClaraOS` Aged Parchment & Burgundy-Aubergine palette to `gpui_component::Theme`.
pub fn apply_clara_theme(cx: &mut App) {
    let p = ClaraPalette::parchment();
    let mut colors = ThemeConfigColors::default();
    colors.background = Some("#F3E9D2".into());
    colors.foreground = Some("#2A211C".into());
    colors.muted = Some("#E8DCC3".into());
    colors.muted_foreground = Some("#5E4D42".into());
    colors.border = Some("#B08D57".into());
    colors.input = Some("#EFE4CB".into());
    colors.ring = Some("#A3B86C".into());
    colors.primary = Some("#A3B86C".into());
    colors.primary_hover = Some("#91A65B".into());
    colors.primary_active = Some("#7F944B".into());
    colors.primary_foreground = Some("#2A211C".into());
    colors.secondary = Some("#E8DCC3".into());
    colors.secondary_hover = Some("#DFD1B2".into());
    colors.secondary_active = Some("#D5C4A1".into());
    // Used by Ghost buttons (such as inactive nav tabs) on parchment surfaces.
    colors.secondary_foreground = Some("#2A211C".into());
    colors.button = Some("#E8DCC3".into());
    colors.button_hover = Some("#DFD1B2".into());
    colors.button_active = Some("#D5C4A1".into());
    colors.button_foreground = Some("#2A211C".into());
    colors.button_secondary = Some("#1F3A2E".into());
    colors.button_secondary_hover = Some("#294D3D".into());
    colors.button_secondary_active = Some("#172C23".into());
    colors.button_secondary_foreground = Some("#F3E9D2".into());
    colors.accent = Some("#A3B86C".into());
    colors.accent_foreground = Some("#2A211C".into());
    colors.danger = Some(format!("#{ERROR_ROSE_HEX:06X}").into());
    colors.danger_foreground = Some("#F3E9D2".into());
    colors.warning = Some("#9A6324".into());
    colors.warning_foreground = Some("#F3E9D2".into());
    colors.link = Some("#6B2A3A".into());
    colors.link_hover = Some("#4A1F2B".into());

    let mut config = ThemeConfig::default();
    config.name = "ClaraOS Parchment".into();
    config.mode = ThemeMode::Light;
    config.colors = colors;

    let theme = Theme::global_mut(cx);
    // Preserve gpui_component's resolved system UI and monospace fonts (e.g. Adwaita Sans / Noto Sans Mono).
    theme.apply_config(&Rc::new(config));
    theme.scrollbar_thumb = hsla(0.10, 0.28, 0.52, 0.45);
    theme.scrollbar_thumb_hover = p.border;
}
