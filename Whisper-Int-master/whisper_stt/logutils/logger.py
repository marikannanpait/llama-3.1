import logging
from logging.handlers import RotatingFileHandler
from logutils import RotatingCompressedFileHandler
from logutils import NewRotatingFileHandler

log = None


def isLoggerConfigured(loggerName):
    """
    Determines if the logger is already specified in the list and configured
    :param loggerName: The logger which we are looking for
    :return: True if the log object is already in the list, False if there is no object
    """
    l = logging.Logger.manager.loggerDict
    if (loggerName not in [x for x in l]):
        return False
    else:
        return True


def configureLogger(loggerName, consoleLogging=True, fileName=None, logLevel=logging.INFO,
                    formatter='%(asctime)s %(module)s %(levelname)s %(message)s', rotationEnabled=True,
                    rotationSize=90000000, rotationCount=10, rotationCompressed=True):
    """
    Configures the static logger instance. Every logger can have only 1 Console logger and 1 file logger entity exactly
    :param loggerName: The name the logger is running on, being stored in the logging.loggers array
    :param consoleLogging: Enables or Disables logging (True/False)
    :param fileName: specifies the filename, if None the system does not create a file
    :param logLevel: specifies the minimum log level from logging.loglevel
    :param formatter: default formatter of logging
    :param rotationEnabled: enables / disables log rotation (True/False)
    :param rotationSize: maximum size of log file allowed before log rotation, only valid if rotation enabled is True
    :param rotationCount: number of log files to be kept
    :param rotationCompressed: allows compression of rotated log files
    :return: returns a log instance at the end that can be used in the application
    """
    configured = isLoggerConfigured(loggerName)
    log = logging.getLogger(loggerName)

    formatter = logging.Formatter(formatter)

    if not configured:
        if consoleLogging:
            chdlr = logging.StreamHandler()
            chdlr.name = "ConsoleHandler"
            chdlr.setFormatter(formatter)
            log.addHandler(chdlr)
        if fileName is not None:
            if rotationEnabled:
                if rotationCompressed:
                    fhdlr = RotatingCompressedFileHandler.RotatingCompressedFileHandler(fileName, maxBytes=rotationSize,
                                                                                        backupCount=rotationCount)
                else:
                    fhdlr = NewRotatingFileHandler.NewRotatingFileHandler(fileName, maxBytes=rotationSize, backupCount=rotationCount)
            else:
                fhdlr = NewRotatingFileHandler.NewRotatingFileHandler(fileName)
            fhdlr.setFormatter(formatter)
            fhdlr.name = "FileHandler"
            log.addHandler(fhdlr)
    else:
        chdlr = next((x for x in log.handlers if x.name == "ConsoleHandler"), None)
        if consoleLogging:
            if not chdlr:
                chdlr = logging.StreamHandler()
                chdlr.name = "ConsoleHandler"
                chdlr.setFormatter(formatter)
                log.addHandler(chdlr)
            else:
                chdlr.setFormatter(formatter)
        else:
            if chdlr:
                log.removeHandler(chdlr)

        fhdlr = next((x for x in log.handlers if x.name == "FileHandler"), None)
        if fileName is not None:
            if not fhdlr:
                if rotationEnabled:
                    if rotationCompressed:
                        fhdlr = RotatingCompressedFileHandler.RotatingCompressedFileHandler(fileName,
                                                                                            maxBytes=rotationSize,
                                                                                            backupCount=rotationCount)
                    else:
                        fhdlr = NewRotatingFileHandler.NewRotatingFileHandler(fileName, maxBytes=rotationSize, backupCount=rotationCount)
                else:
                    fhdlr = NewRotatingFileHandler.NewRotatingFileHandler(fileName)
                fhdlr.setFormatter(formatter)
                fhdlr.name = "FileHandler"
                log.addHandler(fhdlr)
            fhdlr.setFormatter(formatter)
        else:
            if fhdlr:
                log.removeHandler(fhdlr)
    log.setLevel(logLevel)
    return log


def getLogger(loggerName):
    """
    Retruns a logger with the name specified. If there is no such logger creates one with the default values. For more detailed configuration use @configureLogger
    :param loggerName: Name of the logger the user would like to use.
    :return: return the log object
    """

    if not isLoggerConfigured(loggerName):
        configureLogger(loggerName)
    return logging.getLogger(loggerName)
