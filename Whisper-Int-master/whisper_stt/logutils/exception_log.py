"""
This module should be included first in main. It redefines sys.excepthook
to catch unhandled exceptions.
"""
import logging
import sys
import threading
from logutils import logger, logger_settings

log = logger.getLogger(logger_settings.loggerName)
# handler = logging.StreamHandler(stream=sys.stdout)


def handle_exception(exc_type, exc_value, exc_traceback):
    """
    Logs unhandled exceptions, redirect sys.excepthook to this
    :param exc_type: gets it from excepthook
    :param exc_value: gets it from excepthook
    :param exc_traceback: gets it from excepthook
    :return: no return from this...
    """
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return

    log.critical("Unhandled exception", exc_info=(exc_type, exc_value, exc_traceback))


def handle_thread_exception(args):

    log.critical("Unhandled exception", exc_info=args)


# redefinition for unhandled exceptions
sys.excepthook = handle_exception
threading.excepthook = handle_thread_exception
