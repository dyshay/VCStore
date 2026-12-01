//! The run's only window is the title's own, as on the console, where presents go to the
//! title's screen.
//!
//! The HLE makes the title's top-level window when the title asks for one, fitted to the
//! screen and captioned `VCStore` (`vcs_hle::modules::lifecycle`), and its window
//! procedure carries everything a window does in a run: keyboard, mouse and pad input,
//! Alt+Enter, and a close (the close button, Alt+F4, or another program's `WM_CLOSE`),
//! which suspends the title the console way, logs the run's summaries and ends the
//! process. `vcstore` makes no window of its own.
//!
//! The swap chain goes on that window ([`Screen`]): made at the first present after the
//! title has made it (a present before then shows nothing), on the submitting thread. Its
//! buffers keep the render size whatever the window's size; the system stretches them to
//! the window, so resizing it needs nothing of ours.

/// The swap chain (`C`) on the title's window, made when the window exists.
pub struct Screen<C> {
    /// The chain, and the window it presents to.
    chain: Option<(isize, C)>,
    /// The window a chain could not be made on (not tried again on it).
    failed_on: Option<isize>,
    /// The run has ended: no chain is made any more.
    closed: bool,
}

impl<C> Default for Screen<C> {
    fn default() -> Self {
        Self {
            chain: None,
            failed_on: None,
            closed: false,
        }
    }
}

impl<C> Screen<C> {
    /// The chain made on a window the title no longer presents to (it made another after
    /// destroying the first), to be closed before one is made on `window`.
    pub fn moved(&mut self, window: Option<isize>) -> Option<C> {
        match (&self.chain, window) {
            (Some((on, _)), Some(now)) if *on != now => self.chain.take().map(|(_, c)| c),
            _ => None,
        }
    }

    /// The chain to present with: made with `make` on `window` the first time it is
    /// there. `None` while the title has no window (or the run has ended, or the chain
    /// cannot be made on this window): the present shows nothing.
    pub fn chain<E: std::fmt::Display>(
        &mut self,
        window: Option<isize>,
        make: impl FnOnce(isize) -> Result<C, E>,
    ) -> Option<&mut C> {
        let window = window?;
        if self.closed {
            return None;
        }
        if self.chain.as_ref().is_some_and(|(on, _)| *on == window) {
            return self.chain.as_mut().map(|(_, c)| c);
        }
        if self.chain.is_some() || self.failed_on == Some(window) {
            return None;
        }
        match make(window) {
            Ok(c) => {
                tracing::info!(window = format_args!("{window:#x}"), "swap chain made on the title's window");
                self.chain = Some((window, c));
                self.chain.as_mut().map(|(_, c)| c)
            }
            Err(e) => {
                tracing::error!(%e, window = format_args!("{window:#x}"), "no swap chain on the title's window: nothing is shown");
                self.failed_on = Some(window);
                None
            }
        }
    }

    /// The run ends: the chain (to be closed), and none is made after.
    pub fn close(&mut self) -> Option<C> {
        self.closed = true;
        self.chain.take().map(|(_, c)| c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Stands in for a swap chain: the window it was made on.
    #[derive(Debug, PartialEq, Eq)]
    struct Chain(isize);

    fn make(made: &mut Vec<isize>) -> impl FnOnce(isize) -> Result<Chain, String> + '_ {
        |w| {
            made.push(w);
            Ok(Chain(w))
        }
    }

    /// The title presents before it has made its window: nothing is made or shown; the
    /// chain is made at the first present after the window exists, once.
    #[test]
    fn a_present_before_the_titles_window_shows_nothing_and_the_chain_comes_with_it() {
        let mut screen = Screen::default();
        let mut made = Vec::new();
        assert!(screen.chain(None, make(&mut made)).is_none());
        assert!(screen.chain(None, make(&mut made)).is_none());
        assert!(made.is_empty(), "no chain without the title's window");
        assert_eq!(screen.chain(Some(0x40), make(&mut made)), Some(&mut Chain(0x40)));
        assert_eq!(screen.chain(Some(0x40), make(&mut made)), Some(&mut Chain(0x40)));
        assert_eq!(made, [0x40], "made once");
    }

    /// A chain that cannot be made on a window is not tried again on it (no attempt every
    /// frame), but is on the next window the title makes.
    #[test]
    fn a_window_refused_is_not_tried_again() {
        let mut screen: Screen<Chain> = Screen::default();
        let mut tries = 0;
        for _ in 0..3 {
            assert!(screen.chain(Some(0x40), |_| { tries += 1; Err("refused") }).is_none());
        }
        assert_eq!(tries, 1);
        let mut made = Vec::new();
        assert_eq!(screen.chain(Some(0x50), make(&mut made)), Some(&mut Chain(0x50)));
    }

    /// The title destroys its window and makes another: the old chain is handed back to be
    /// closed, and the next one is made on the new window. While it has none, nothing shows.
    #[test]
    fn a_new_window_of_the_titles_gets_a_new_chain() {
        let mut screen = Screen::default();
        let mut made = Vec::new();
        let _ = screen.chain(Some(0x40), make(&mut made));
        assert_eq!(screen.moved(None), None);
        assert!(screen.chain(None, make(&mut made)).is_none(), "no window: nothing shown");
        assert_eq!(screen.moved(Some(0x40)), None, "the same window keeps its chain");
        assert_eq!(screen.moved(Some(0x60)), Some(Chain(0x40)));
        assert_eq!(screen.chain(Some(0x60), make(&mut made)), Some(&mut Chain(0x60)));
        assert_eq!(made, [0x40, 0x60]);
    }

    /// The run's end takes the chain to close it (before or after the window came), and no
    /// present makes one after.
    #[test]
    fn the_end_of_the_run_closes_the_chain_and_makes_no_other() {
        let mut screen = Screen::default();
        let mut made = Vec::new();
        let _ = screen.chain(Some(0x40), make(&mut made));
        assert_eq!(screen.close(), Some(Chain(0x40)));
        assert!(screen.chain(Some(0x40), make(&mut made)).is_none());
        assert_eq!(made, [0x40]);

        let mut early: Screen<Chain> = Screen::default();
        assert_eq!(early.close(), None, "the title ended before it made its window");
        assert!(early.chain(Some(0x40), make(&mut made)).is_none());
    }
}
