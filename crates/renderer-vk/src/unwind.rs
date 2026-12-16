//! Scoped cleanup for constructors that create several Vulkan objects in turn.

/// Undo steps run in reverse order on drop, unless [`Unwind::disarm`] is called first.
///
/// Push the destroy call for each object right after creating it; disarm once the
/// owning value is built, so an early `?` frees exactly what already exists.
#[derive(Default)]
pub struct Unwind<'a> {
    steps: Vec<Box<dyn FnOnce() + 'a>>,
}

impl<'a> Unwind<'a> {
    /// An empty guard.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register `step` to run if the guard drops armed.
    pub fn push(&mut self, step: impl FnOnce() + 'a) {
        self.steps.push(Box::new(step));
    }

    /// Keep everything created so far; no step runs.
    pub fn disarm(mut self) {
        self.steps.clear();
    }
}

impl Drop for Unwind<'_> {
    fn drop(&mut self) {
        while let Some(step) = self.steps.pop() {
            step();
        }
    }
}

impl std::fmt::Debug for Unwind<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Unwind").field("steps", &self.steps.len()).finish()
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::Unwind;

    #[test]
    fn an_armed_guard_undoes_in_reverse_order() {
        let log = RefCell::new(Vec::new());
        {
            let mut undo = Unwind::new();
            undo.push(|| log.borrow_mut().push(1));
            undo.push(|| log.borrow_mut().push(2));
        }
        assert_eq!(*log.borrow(), [2, 1], "steps ran out of order");
    }

    #[test]
    fn a_disarmed_guard_undoes_nothing() {
        let log = RefCell::new(Vec::<i32>::new());
        let mut undo = Unwind::new();
        undo.push(|| log.borrow_mut().push(1));
        undo.disarm();
        assert!(log.borrow().is_empty(), "a disarmed step ran: {:?}", log.borrow());
    }
}
