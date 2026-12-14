//! Convenience runner for displaying a static [`crate::MultiChart`] in a standalone `iced` window.
//!
//! Ideal for quick scripts, scientific analysis tools, and examples where no external application
//! state or timer subscription is needed.

use iced::widget::container;
use iced::{Element, Length};

use crate::multi_chart::MultiChart;

/// Opens a standalone `iced` window displaying a [`MultiChart`].
///
/// Although no application messages are emitted, both [`crate::SingleChart`] (2D) and
/// [`crate::Chart3D`] (3D) tiles inside `m_chart` remain fully interactive:
///
/// - **2D tiles:** hover crosshair + nearest-point tooltip, drag to pan, `Cmd`/`Ctrl`+drag to box
///   zoom, scroll wheel to zoom (`Shift` = X only, `Alt` = Y only), double-click to reset.
/// - **3D tiles:** left-drag to rotate, right/middle/`Shift`+left-drag to pan, scroll wheel to
///   zoom, double-click to reset.
///
/// # Arguments
///
/// - `title`: Window title shown in the OS title bar.
/// - `m_chart`: The pre-populated [`MultiChart`] grid to display.
///
/// # Examples
///
/// ```no_run
/// use cartesius::{GridItem, MultiChart, SingleChart, run_static};
///
/// fn main() -> iced::Result {
///     let grid = MultiChart::new(vec![GridItem::from(SingleChart::new("Empty Chart"))]);
///     run_static("Cartesius Window", grid)
/// }
/// ```
///
/// # Errors
///
/// Propagates any [`iced::Error`] encountered while starting or running the window event loop.
pub fn run_static(title: impl Into<String>, m_chart: MultiChart) -> iced::Result {
    /// Minimal `iced` application wrapper owning the window title and static [`MultiChart`].
    struct SimpleIcedApp {
        title: String,
        multi_chart: MultiChart,
    }

    impl SimpleIcedApp {
        /// Creates the wrapper state from an owned window title and grid.
        fn new(title: String, m_chart: MultiChart) -> Self {
            Self {
                title,
                multi_chart: m_chart,
            }
        }

        /// Returns the window title for `iced::application`.
        fn title(&self) -> String {
            self.title.clone()
        }

        /// No-op update handler (all 2D/3D interactions are handled locally inside canvas overlays).
        fn update(&mut self, (): ()) {}

        /// Renders the [`MultiChart`] filling the window with a 10 px outer margin.
        fn view(&self) -> Element<'_, ()> {
            container(self.multi_chart.to_element())
                .padding(10)
                .width(Length::Fill)
                .height(Length::Fill)
                .into()
        }
    }

    let title = title.into();
    // `iced::application` requires a repeatable `Fn()` boot closure, while `MultiChart` is not
    // `Clone`. Wrapping it in a `Cell<Option<_>>` moves ownership into the first (and only) boot
    // without requiring interior locks or `.unwrap()`.
    let initial_chart = std::cell::Cell::new(Some(m_chart));
    iced::application(
        move || {
            let chart = initial_chart
                .take()
                .unwrap_or_else(|| MultiChart::new(Vec::new()));
            SimpleIcedApp::new(title.clone(), chart)
        },
        SimpleIcedApp::update,
        SimpleIcedApp::view,
    )
    .title(SimpleIcedApp::title)
    .antialiasing(true)
    .run()
}
