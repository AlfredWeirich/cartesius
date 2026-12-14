//! Convenience runner for displaying a static [`crate::MultiChart`] in a standalone `iced` window.

use iced::widget::container;
use iced::{Element, Length};

use crate::multi_chart::MultiChart;

/// Opens a standalone `iced` window displaying a [`MultiChart`].
///
/// Although no application messages are emitted, any [`crate::Chart3D`] tiles inside `m_chart`
/// remain fully interactive (left-drag to rotate, right/middle/`Shift`+left-drag to pan,
/// scroll wheel to zoom, double-click to reset).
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
    struct SimpleIcedApp {
        title: String,
        multi_chart: MultiChart,
    }

    impl SimpleIcedApp {
        fn new(title: String, m_chart: MultiChart) -> Self {
            Self {
                title,
                multi_chart: m_chart,
            }
        }

        fn title(&self) -> String {
            self.title.clone()
        }

        fn update(&mut self, (): ()) {}

        fn view(&self) -> Element<'_, ()> {
            container(self.multi_chart.to_element())
                .padding(10)
                .width(Length::Fill)
                .height(Length::Fill)
                .into()
        }
    }

    let title = title.into();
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
