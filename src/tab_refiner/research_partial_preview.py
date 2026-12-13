"""A6b2a internal preview lifecycle: test-first contract only."""


class DraftPreviews:
    def __init__(self, store, *, clock=None):
        self.store = store
        self.clock = clock

    def prepare(self, wav, gp, ledger, name):
        raise NotImplementedError("A6b2a preview not implemented")

    def status(self, preview_id):
        raise NotImplementedError("A6b2a status not implemented")

    def commit(self, preview_id):
        raise NotImplementedError("A6b2a commit not implemented")

    def discard(self, preview_id):
        raise NotImplementedError("A6b2a discard not implemented")
