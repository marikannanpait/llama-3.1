import cProfile
import functools
import pstats
import sys


def profile(func):

    @functools.wraps(func)
    def inner(*args, **kwargs):
        profiler = cProfile.Profile()
        profiler.enable()
        try:
            retval = func(*args, **kwargs)
        finally:
            profiler.disable()
            # with open('profile.out', 'w') as profile_file:
            #     stats = pstats.Stats(profiler, stream=profile_file)
            #     stats.sort_stats('cumtime').print_stats(20)
            stats = pstats.Stats(profiler, stream=sys.stdout)
            stats.sort_stats('cumtime').print_stats(30)
        return retval

    return inner
