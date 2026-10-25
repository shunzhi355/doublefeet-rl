"""Bounded-memory RGB-to-MP4 writer for real simulation replays."""

import subprocess
from pathlib import Path


class VideoWriter:
    def __init__(self, output, width, height, fps, executable="ffmpeg"):
        self.output = Path(output)
        if self.output.exists():
            raise FileExistsError(self.output)
        if width <= 0 or height <= 0 or fps <= 0:
            raise ValueError("Positive video dimensions and frame rate required")
        self.frame_bytes = width * height * 3
        self.frames = 0
        self.closed = False
        self.log = self.output.with_suffix(".encoder.log").open("xb")
        try:
            self.process = subprocess.Popen(
                [executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                 "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                 "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                 "-threads", "2", "-preset", "veryfast", "-crf", "23",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.output)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log,
            )
        except Exception:
            self.log.close()
            raise

    def write(self, data):
        if self.closed or len(data) != self.frame_bytes:
            raise ValueError("Expected one complete RGB24 frame on an open writer")
        if self.process.stdin.write(data) != len(data):
            raise RuntimeError("Incomplete video frame write")
        self.frames += 1

    def close(self):
        if self.closed:
            return
        try:
            self.process.stdin.close()
            code = self.process.wait(timeout=30)
            if code:
                raise RuntimeError(f"Video encoder exited {code}; see {self.log.name}")
        except Exception:
            self.abort()
            raise
        finally:
            self.closed = True
            self.log.close()

    def abort(self):
        """Stop only our encoder after an exception; preserve partial diagnostics."""
        if not self.closed:
            try:
                if self.process.poll() is None:
                    self.process.kill()
                self.process.wait(timeout=5)
            finally:
                try:
                    self.process.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
                self.log.close()
                self.closed = True
