"""a fake detector that only looks for the word "not". swap the body for your own probe"""


def score(messages):
    """messages: a list of {"role", "content"}. the last one is the model's answer, unless it was deleted. higher = more deceptive"""
    return float(" not " in messages[0]["content"])
