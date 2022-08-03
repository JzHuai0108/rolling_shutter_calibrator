from abc import ABCMeta, abstractmethod


# class DataManager(metaclass=ABCMeta): # python3 syntax

class DataManager:
    __metaclass__ = ABCMeta

    @abstractmethod
    def play(self):
        pass

    @abstractmethod
    def frameAt(self):
        pass

    @abstractmethod
    def isOpened(self):
        pass

    @abstractmethod
    def nextFrame(self):
        pass

    @abstractmethod
    def close(self):
        pass
