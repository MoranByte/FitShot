def continue_winner(trial, winner):
    """Resume with the selected KV state and its last generated token."""
    if winner["finish_reason"] == "prefix":
        winner["finish_reason"] = None
        trial.decode(winner)
