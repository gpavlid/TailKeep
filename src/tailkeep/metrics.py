"""Exact match and ANLS."""

def metrics(prediction, answers):
    prediction = prediction.lower().strip()
    exact, anls = False, 0.
    for answer in answers:
        answer = answer.lower().strip()
        previous = list(range(len(answer) + 1))
        for i, ca in enumerate(prediction, 1):
            current = [i]
            for j, cb in enumerate(answer, 1):
                current.append(min(current[-1] + 1, previous[j] + 1,
                                   previous[j - 1] + (ca != cb)))
            previous = current
        distance = previous[-1] / max(len(prediction), len(answer), 1)
        exact |= prediction == answer
        anls = max(anls, 1. - distance if distance < .5 else 0.)
    return {"em": int(exact), "anls": anls}


