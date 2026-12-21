import math

def last_nonzero_value_and_index(lst):
    """
    find the last non zero element in a list
    """

    for i in range(len(lst) - 1, -1, -1):
        if lst[i] != 0:
            return lst[i], i
    return None, -1

def log_scale(lst,scale):
    """
    apply log-scale to a list
    """

    logindex_lst = []
    max_logindex = math.floor(math.log(len(lst), scale))
    for logindex in range(0, max_logindex+1, 1):
        extract = math.floor(math.pow(scale, logindex))
        logindex_lst.append(lst[extract])
    last_v, last_i = last_nonzero_value_and_index(lst)
    logindex_lst.append(lst[last_i])
    logindex_lst.append(0)
    return logindex_lst

def ten_power_formatter(y, pos):
    # return r"$10^{%d}$" % int(y)
    return fr"$10^{{{y:g}}}$"


def two_power_formatter(y, pos):
    return fr"$2^{{{y:g}}}$"