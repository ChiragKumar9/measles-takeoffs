"""The globals prior sd as the scripts take it from the command line."""


def parse_sd(text):
    """
    The sd written as the file names write it: 10, not 10.0, and 0.5 as is
    (the files of the fits carry `globals_prior_sd=<sd>`, so the same sd has
    to give the same text however it was typed). It must be positive.
    """
    sd = float(text)
    if not sd > 0:
        raise ValueError(f"the sd must be positive, not {text}")
    return int(sd) if sd.is_integer() else sd
