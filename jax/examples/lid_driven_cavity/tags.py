"""Per-run file name tag, shared by the trainer and post.py."""


def run_tag(n_dom: int, n_bc: int, trial: int = 1) -> str:
    base = f"dom{n_dom}_bc{n_bc}"
    return base if trial == 1 else f"{base}_t{trial}"
