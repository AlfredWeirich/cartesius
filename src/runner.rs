//! Convenience runner for displaying a static [`crate::MultiChart`] in a standalone `iced` window.

use iced::widget::container;
use iced::{Element, Length};

use crate::multi_chart::MultiChart;

/// Opens a standalone `iced` window displaying a static [`MultiChart`].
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
    iced::application(SimpleIcedApp::title, SimpleIcedApp::update, SimpleIcedApp::view)
        .antialiasing(true)
        .run_with(move || (SimpleIcedApp::new(title, m_chart), iced::Task::none()))
}
