//! Non-modal multi-window `iced` plot session powered by `iced::daemon` and a bounded worker channel.
//!
//! On macOS (and cross-platform `winit` targets), GUI event loops must execute on the operating
//! system's main thread. [`run_session`] satisfies this constraint without blocking scientific
//! computation: it runs a silent `iced::daemon` on the main thread while executing your Rust
//! closure on a dedicated worker thread with a [`SessionHandle`].
//!
//! From the worker thread, callers can:
//!
//! - Open one or more independent, non-modal native `iced` windows via [`SessionHandle::show`]
//!   (returning immediately so computation continues in parallel).
//! - Push live mutations to any open window via [`SessionHandle::update`].
//! - Close windows programmatically via [`SessionHandle::close`].
//!
//! Once the worker closure finishes (all [`SessionHandle`] clones are dropped) **and** all open
//! windows have been closed by the user (or via [`SessionHandle::close`]), the daemon terminates
//! cleanly via `iced::exit()`.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::future::poll_fn;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Poll, Waker};
use std::thread;

use iced::widget::{Space, container};
use iced::window;
use iced::{Element, Length, Subscription, Task};

use crate::multi_chart::{MultiChart, MultiChartSpec};

/// Bounded capacity of the worker-to-UI command queue, preventing unbounded memory growth under
/// rapid streaming updates while providing backpressure to the worker thread.
const SESSION_CHANNEL_CAPACITY: usize = 64;

/// Opaque identifier for a non-modal window opened within a [`run_session`] session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionWindowId(u64);

impl SessionWindowId {
    /// Returns the underlying numeric window sequence identifier (`1`-based).
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Error returned by [`SessionHandle`] methods when the UI daemon has already shut down.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("plot session has already closed")]
pub struct SessionClosedError;

/// Boxed one-shot [`MultiChart`] mutation closure sent from a worker thread to the UI thread.
type ChartMutation = Box<dyn FnOnce(&mut MultiChart) + Send + 'static>;

/// Cloneable, `Debug`-friendly one-shot mutation wrapper so `DaemonMessage` satisfies
/// `iced`'s `MaybeDebug + MaybeClone` bounds under all downstream `iced` feature flags.
#[derive(Clone)]
struct SharedMutation(Arc<Mutex<Option<ChartMutation>>>);

impl SharedMutation {
    /// Wraps a one-shot [`MultiChart`] mutation closure.
    fn new<F>(f: F) -> Self
    where
        F: FnOnce(&mut MultiChart) + Send + 'static,
    {
        Self(Arc::new(Mutex::new(Some(Box::new(f)))))
    }

    /// Takes and runs the mutation once against `chart`.
    fn apply(&self, chart: &mut MultiChart) {
        let callback = match self.0.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(f) = callback {
            f(chart);
        }
    }
}

impl fmt::Debug for SharedMutation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SharedMutation(..)")
    }
}

/// Internal commands sent from [`SessionHandle`] on worker threads to the main-thread `iced` daemon.
#[derive(Debug, Clone)]
enum SessionCommand {
    /// Opens a new non-modal `iced` window displaying `spec`.
    Open {
        id: SessionWindowId,
        title: String,
        spec: MultiChartSpec,
    },
    /// Mutates the [`MultiChart`] of an existing window on the UI thread.
    Update {
        id: SessionWindowId,
        mutation: SharedMutation,
    },
    /// Closes an existing window programmatically.
    Close { id: SessionWindowId },
}

/// Mutable state inside the bounded sync-to-async command channel.
struct ChannelState<T> {
    queue: VecDeque<T>,
    capacity: usize,
    sender_count: usize,
    receiver_closed: bool,
    recv_waker: Option<Waker>,
}

/// Pure-`std` bounded MPSC queue bridging synchronous worker threads (via `Condvar` backpressure)
/// to the asynchronous `iced` runtime (via [`Waker`]).
struct BoundedBridge<T> {
    state: Mutex<ChannelState<T>>,
    space_available: Condvar,
}

impl<T> BoundedBridge<T> {
    /// Creates a new bounded bridge with `capacity` slots and `sender_count = 1`.
    fn new(capacity: usize) -> Arc<Self> {
        let cap = capacity.max(1);
        Arc::new(Self {
            state: Mutex::new(ChannelState {
                queue: VecDeque::with_capacity(cap),
                capacity: cap,
                sender_count: 1,
                receiver_closed: false,
                recv_waker: None,
            }),
            space_available: Condvar::new(),
        })
    }

    /// Blocks the calling worker thread while the bounded queue is full, then enqueues `item`
    /// and wakes the `iced` async receiver.
    fn send(&self, item: T) -> Result<(), SessionClosedError> {
        let waker = {
            let mut guard = match self.state.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            while guard.queue.len() >= guard.capacity && !guard.receiver_closed {
                guard = match self.space_available.wait(guard) {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
            }
            if guard.receiver_closed {
                return Err(SessionClosedError);
            }
            guard.queue.push_back(item);
            guard.recv_waker.take()
        };

        if let Some(w) = waker {
            w.wake();
        }
        Ok(())
    }

    /// Increments the active sender reference count.
    fn add_sender(&self) {
        let mut guard = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.sender_count = guard.sender_count.saturating_add(1);
    }

    /// Decrements the active sender reference count and wakes the receiver when the last sender drops.
    fn remove_sender(&self) {
        let waker = {
            let mut guard = match self.state.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.sender_count = guard.sender_count.saturating_sub(1);
            if guard.sender_count == 0 {
                guard.recv_waker.take()
            } else {
                None
            }
        };
        if let Some(w) = waker {
            w.wake();
        }
    }

    /// Marks the receiver side as closed and wakes any blocked worker threads so they return
    /// [`SessionClosedError`] immediately instead of hanging.
    fn close_receiver(&self) {
        let mut guard = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.receiver_closed = true;
        guard.recv_waker = None;
        self.space_available.notify_all();
    }
}

/// Asynchronously awaits the next batch of up to `SESSION_CHANNEL_CAPACITY` commands from `bridge`,
/// returning `None` once all [`SessionHandle`] senders have been dropped and the queue is empty.
async fn recv_batch<T>(bridge: Arc<BoundedBridge<T>>) -> Option<Vec<T>> {
    poll_fn(move |cx| {
        let mut guard = match bridge.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };

        if !guard.queue.is_empty() {
            let count = guard.queue.len();
            let mut batch = Vec::with_capacity(count);
            while let Some(item) = guard.queue.pop_front() {
                batch.push(item);
            }
            drop(guard);
            bridge.space_available.notify_all();
            return Poll::Ready(Some(batch));
        }

        if guard.sender_count == 0 {
            return Poll::Ready(None);
        }

        guard.recv_waker = Some(cx.waker().clone());
        Poll::Pending
    })
    .await
}

/// Thread-safe, cloneable handle passed to the worker closure of [`run_session`] for opening,
/// updating, and closing non-modal native `iced` plot windows.
pub struct SessionHandle {
    bridge: Arc<BoundedBridge<SessionCommand>>,
    next_id: Arc<AtomicU64>,
}

impl Clone for SessionHandle {
    fn clone(&self) -> Self {
        self.bridge.add_sender();
        Self {
            bridge: Arc::clone(&self.bridge),
            next_id: Arc::clone(&self.next_id),
        }
    }
}

impl Drop for SessionHandle {
    fn drop(&mut self) {
        self.bridge.remove_sender();
    }
}

impl fmt::Debug for SessionHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionHandle").finish_non_exhaustive()
    }
}

impl SessionHandle {
    /// Creates the initial handle wrapping `bridge`.
    fn new(bridge: Arc<BoundedBridge<SessionCommand>>) -> Self {
        Self {
            bridge,
            next_id: Arc::new(AtomicU64::new(1)),
        }
    }

    /// Opens a new non-modal native `iced` window displaying `chart` and returns its
    /// [`SessionWindowId`] immediately without waiting for the window to close.
    ///
    /// Both 2D and 3D charts inside the opened window remain fully mouse-interactive.
    ///
    /// # Errors
    ///
    /// Returns [`SessionClosedError`] if the UI daemon has already terminated.
    #[tracing::instrument(skip(self, title, chart), err)]
    pub fn show(
        &self,
        title: impl Into<String>,
        chart: MultiChart,
    ) -> Result<SessionWindowId, SessionClosedError> {
        let id = SessionWindowId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let spec = chart.into_spec();
        self.bridge.send(SessionCommand::Open {
            id,
            title: title.into(),
            spec,
        })?;
        Ok(id)
    }

    /// Runs a mutation closure against the [`MultiChart`] displayed in `window` on the UI thread,
    /// automatically triggering a reactive redraw for any invalidated tiles.
    ///
    /// If `window` was already closed by the user, the mutation is silently ignored.
    ///
    /// # Errors
    ///
    /// Returns [`SessionClosedError`] if the UI daemon has already terminated.
    #[tracing::instrument(skip(self, f), err)]
    pub fn update<F>(&self, window: SessionWindowId, f: F) -> Result<(), SessionClosedError>
    where
        F: FnOnce(&mut MultiChart) + Send + 'static,
    {
        self.bridge.send(SessionCommand::Update {
            id: window,
            mutation: SharedMutation::new(f),
        })
    }

    /// Programmatically closes `window` if it is still open.
    ///
    /// # Errors
    ///
    /// Returns [`SessionClosedError`] if the UI daemon has already terminated.
    #[tracing::instrument(skip(self), err)]
    pub fn close(&self, window: SessionWindowId) -> Result<(), SessionClosedError> {
        self.bridge.send(SessionCommand::Close { id: window })
    }
}

/// Active window entry managed on the main UI thread by [`SessionDaemon`].
struct WindowEntry {
    session_id: SessionWindowId,
    title: String,
    chart: MultiChart,
}

/// Messages processed by the `iced::daemon` driving [`run_session`].
#[derive(Debug, Clone)]
enum DaemonMessage {
    /// A batch of commands arrived from [`SessionHandle`], or `None` when all handles dropped.
    BridgeBatch(Option<Vec<SessionCommand>>),
    /// Notification from `iced::window::open` once a window finished opening.
    WindowOpened(window::Id),
    /// Notification from `iced::window::close_events` when the user closed a window.
    WindowClosed(window::Id),
}

/// Main-thread `iced::daemon` state owning all open plot windows.
struct SessionDaemon {
    bridge: Arc<BoundedBridge<SessionCommand>>,
    windows: HashMap<window::Id, WindowEntry>,
    by_session_id: HashMap<SessionWindowId, window::Id>,
    worker_finished: bool,
}

impl Drop for SessionDaemon {
    fn drop(&mut self) {
        self.bridge.close_receiver();
    }
}

impl SessionDaemon {
    /// Initializes the daemon state and arms the first async receive task on `bridge`.
    fn boot(bridge: Arc<BoundedBridge<SessionCommand>>) -> (Self, Task<DaemonMessage>) {
        let task = Task::future(recv_batch(Arc::clone(&bridge))).map(DaemonMessage::BridgeBatch);
        let state = Self {
            bridge,
            windows: HashMap::new(),
            by_session_id: HashMap::new(),
            worker_finished: false,
        };
        (state, task)
    }

    /// Returns the window title for `window_id`.
    fn title(&self, window_id: window::Id) -> String {
        self.windows
            .get(&window_id)
            .map_or_else(|| String::from("Cartesius"), |w| w.title.clone())
    }

    /// Processes worker commands and window lifecycle events, exiting cleanly once the worker has
    /// finished and no windows remain open.
    fn update(&mut self, message: DaemonMessage) -> Task<DaemonMessage> {
        match message {
            DaemonMessage::BridgeBatch(Some(commands)) => {
                let mut tasks: Vec<Task<DaemonMessage>> = Vec::new();

                for cmd in commands {
                    match cmd {
                        SessionCommand::Open { id, title, spec } => {
                            let (iced_id, open_task) = window::open(window::Settings::default());
                            let chart = MultiChart::from_spec(spec);
                            self.windows.insert(
                                iced_id,
                                WindowEntry {
                                    session_id: id,
                                    title,
                                    chart,
                                },
                            );
                            self.by_session_id.insert(id, iced_id);
                            tasks.push(open_task.map(DaemonMessage::WindowOpened));
                        }
                        SessionCommand::Update { id, mutation } => {
                            if let Some(&iced_id) = self.by_session_id.get(&id)
                                && let Some(entry) = self.windows.get_mut(&iced_id)
                            {
                                mutation.apply(&mut entry.chart);
                            }
                        }
                        SessionCommand::Close { id } => {
                            if let Some(iced_id) = self.by_session_id.remove(&id) {
                                self.windows.remove(&iced_id);
                                tasks.push(window::close(iced_id));
                            }
                        }
                    }
                }

                // Re-arm the bounded channel listener for the next batch.
                tasks.push(
                    Task::future(recv_batch(Arc::clone(&self.bridge)))
                        .map(DaemonMessage::BridgeBatch),
                );
                Task::batch(tasks)
            }
            DaemonMessage::BridgeBatch(None) => {
                self.worker_finished = true;
                if self.windows.is_empty() {
                    self.bridge.close_receiver();
                    iced::exit()
                } else {
                    Task::none()
                }
            }
            DaemonMessage::WindowOpened(_id) => Task::none(),
            DaemonMessage::WindowClosed(iced_id) => {
                if let Some(entry) = self.windows.remove(&iced_id) {
                    self.by_session_id.remove(&entry.session_id);
                }
                if self.worker_finished && self.windows.is_empty() {
                    self.bridge.close_receiver();
                    iced::exit()
                } else {
                    Task::none()
                }
            }
        }
    }

    /// Renders the [`MultiChart`] belonging to `window_id`.
    fn view(&self, window_id: window::Id) -> Element<'_, DaemonMessage> {
        match self.windows.get(&window_id) {
            Some(entry) => container(entry.chart.to_element())
                .padding(10)
                .width(Length::Fill)
                .height(Length::Fill)
                .into(),
            None => Space::new().width(Length::Fill).height(Length::Fill).into(),
        }
    }

    /// Subscribes to OS window-close events across all daemon windows.
    fn subscription(&self) -> Subscription<DaemonMessage> {
        window::close_events().map(DaemonMessage::WindowClosed)
    }
}

/// Runs a non-modal multi-window `iced` plot session on the main thread while executing `worker`
/// concurrently on a background thread.
///
/// Inside `worker`, calling [`SessionHandle::show`] opens native `iced` plot windows **without
/// blocking** `worker`, allowing sequential calculations, console logging, multiple side-by-side
/// windows, and live [`SessionHandle::update`] calls.
///
/// The session automatically exits once `worker` finishes (all [`SessionHandle`] clones are
/// dropped) **and** all opened plot windows have been closed.
///
/// # Examples
///
/// ```no_run
/// use cartesius::{GridItem, MultiChart, SingleChart, run_session};
///
/// fn main() -> iced::Result {
///     run_session(|session| {
///         let grid1 = MultiChart::new(vec![GridItem::from(SingleChart::new("Window 1"))]);
///         let _win1 = session.show("First Plot (Non-Modal)", grid1);
///
///         // Computation continues immediately while Window 1 is already interactive!
///         let grid2 = MultiChart::new(vec![GridItem::from(SingleChart::new("Window 2"))]);
///         let _win2 = session.show("Second Plot (Side-by-Side)", grid2);
///     })
/// }
/// ```
///
/// # Errors
///
/// Propagates any [`iced::Error`] encountered while starting or running the OS window event loop,
/// or returns an IO error wrapped in [`iced::Error`] if spawning the worker thread fails.
pub fn run_session<F>(worker: F) -> iced::Result
where
    F: FnOnce(SessionHandle) + Send + 'static,
{
    let bridge = BoundedBridge::new(SESSION_CHANNEL_CAPACITY);
    let handle = SessionHandle::new(Arc::clone(&bridge));

    let _worker_thread = thread::Builder::new()
        .name(String::from("cartesius-session-worker"))
        .spawn(move || {
            worker(handle);
        })
        .map_err(|err| {
            tracing::error!(?err, "failed to spawn cartesius session worker thread");
            iced::Error::WindowCreationFailed(Box::new(err))
        })?;

    iced::daemon(
        move || SessionDaemon::boot(Arc::clone(&bridge)),
        SessionDaemon::update,
        SessionDaemon::view,
    )
    .title(SessionDaemon::title)
    .subscription(SessionDaemon::subscription)
    .antialiasing(true)
    .run()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{GridItem, SingleChart};
    use std::time::Duration;

    #[test]
    fn session_handle_assigns_unique_ids_and_reports_closed_session() {
        let bridge = BoundedBridge::new(4);
        let handle = SessionHandle::new(Arc::clone(&bridge));
        let cloned = handle.clone();

        let id1 = handle
            .show(
                "Plot 1",
                MultiChart::new(vec![GridItem::from(SingleChart::new("A"))]),
            )
            .expect("open 1");
        let id2 = cloned
            .show(
                "Plot 2",
                MultiChart::new(vec![GridItem::from(SingleChart::new("B"))]),
            )
            .expect("open 2");
        assert_ne!(id1, id2);
        assert_eq!(id1.as_u64(), 1);
        assert_eq!(id2.as_u64(), 2);

        bridge.close_receiver();
        assert_eq!(handle.close(id1), Err(SessionClosedError));
    }

    #[test]
    fn bounded_bridge_enforces_backpressure_and_unblocks_on_drain() {
        let bridge = BoundedBridge::new(2);
        let handle = SessionHandle::new(Arc::clone(&bridge));

        // Fill capacity (2 slots)
        let id = handle
            .show("W1", MultiChart::default())
            .expect("slot 1");
        handle
            .update(id, |mc| mc.set_theme(crate::theme::ChartTheme::dark()))
            .expect("slot 2");

        // Spawn a thread that will block on slot 3 until we drain
        let handle_bg = handle.clone();
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
        let join = thread::spawn(move || {
            let res = handle_bg.close(id);
            let _ = done_tx.send(res);
        });

        // Verify the third send blocks while queue is at capacity
        assert!(done_rx.recv_timeout(Duration::from_millis(30)).is_err());

        // Drain one item manually to simulate UI thread popping a batch
        {
            let mut guard = bridge.state.lock().expect("lock");
            let _ = guard.queue.pop_front();
        }
        bridge.space_available.notify_all();

        let res = done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("worker unblocked");
        assert_eq!(res, Ok(()));
        join.join().expect("join worker");
    }
}
