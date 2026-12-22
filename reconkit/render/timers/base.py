"""Timer interface. A timer draws the elapsed time somewhere on the frame.

Add a new style by subclassing Timer and registering it in timers/__init__.py.
"""


class Timer:
    size = (0, 0)            # art size in pixels

    def __init__(self, theme, decimals=3, **options):
        self.theme = theme
        self.decimals = decimals
        self.options = options

    def relief(self):
        """Optional raised part when the timer is laid on the mat in 3D (see mat3d.py):
        (mask over the art, height of its front edge, height of its back edge), or None."""
        return None

    def draw(self, frame, pos, value, running, stopped):
        """Composite the timer showing `value` seconds onto `frame` with its top-left at `pos`."""
        raise NotImplementedError
