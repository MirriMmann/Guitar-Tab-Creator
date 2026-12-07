"""Simulate expensive imports while deserializing a worker job."""

import multiprocessing
import time

if multiprocessing.current_process().name != "MainProcess":
    time.sleep(5)


def work(value, cancel, progress):
    return len(value)
