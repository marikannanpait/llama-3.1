import os
import gzip
import logging.handlers


class NewRotatingFileHandler(logging.handlers.RotatingFileHandler):
    def __init__(self, filename, **kws):
        logging.handlers.RotatingFileHandler.__init__(self, filename, **kws)

    def emit(self, record):
        if not os.path.exists(self.baseFilename):
            self.doRollover()
        logging.handlers.RotatingFileHandler.emit(self,record)

