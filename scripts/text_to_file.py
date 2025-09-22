# scripts/run_text_to_file.py
from io import StringIO
import sys

from src.config import init_bigframes
from src.walk_single import walk_single_path, print_trace_simple


def run_text_to_file(
    text: str,
    out_path: str = "trace_output.txt",
    **kwargs
):
    """
    Run the full tagging walk on an ad-hoc text string
    and save the debug trace + final tag summary to a local .txt file.
    """
    init_bigframes()
    res = walk_single_path(
        doc_id=kwargs.pop("doc_id", "adhoc"),
        doc_text=text,
        **kwargs
    )

    # capture trace into a buffer
    buf = StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    try:
        print_trace_simple(res)
    finally:
        sys.stdout = old_stdout

    # write buffer to file
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())

    print(f"✅ Trace written to {out_path}")
    return res


if __name__ == "__main__":
    sample_doc = f"""
    We're no strangers to love
You know the rules and so do I
A full commitment's what I'm thinkin' of
You wouldn't get this from any other guy
I just wanna tell you how I'm feeling
Gotta make you understand
Never gonna give you up, never gonna let you down
Never gonna run around and desert you
Never gonna make you cry, never gonna say goodbye
Never gonna tell a lie and hurt you
We've known each other for so long
Your heart's been aching, but you're too shy to say it
Inside, we both know what's been going on
We know the game and we're gonna play it
And if you ask me how I'm feeling
Don't tell me you're too blind to see
Never gonna give you up, never gonna let you down
Never gonna run around and desert you
Never gonna make you cry, never gonna say goodbye
Never gonna tell a lie and hurt you
    """
    run_text_to_file(sample_doc, out_path="election_trace.txt")
