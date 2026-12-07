"""Lightweight shared exceptions, safe to import before worker bootstrap."""


class Cancelled(Exception):
    pass
