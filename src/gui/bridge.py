"""Connects the training thread to the Tk main thread.

Tk may only be used from the main thread, so the trainer (running in a
worker thread) never touches widgets: it leaves the latest frame and step in
attributes and puts episode/epoch events in a queue that the page polls.

The trainer, agent and environment stay in memory after a stop, so training
can continue (``resume``) in the same run folder; ``close`` releases them.
"""
import queue
import threading
import time
import traceback

from trainer import TrainerCallback
from trainer.session import build_trainer

ATARI_FPS = 60.0


class GuiBridge(TrainerCallback):
    def __init__(self, display_config, frame_skip):
        self.show_screen = display_config.show_screen   # toggled from the GUI
        self.realtime = display_config.realtime         # toggled from the GUI
        self.frame_interval = 1.0 / display_config.display_fps
        self.step_interval = frame_skip / ATARI_FPS     # real game speed
        self.events = queue.Queue()
        self.latest_step = None
        self.trainer = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self._frame = None
        self._last_frame_time = 0.0
        self._next_step_time = 0.0
        self.thread = None
        self.test_steps = None
        self.test_epsilon = 0.0

    # ---------------------------------------------------------- worker thread
    def _run_in_thread(self, target):
        def run():
            try:
                target()
            except Exception:
                self.events.put(('error', traceback.format_exc()))
        self.thread = threading.Thread(target=run, name='trainer', daemon=True)
        self.thread.start()

    def start(self, experiment, test_steps=None, test_epsilon=0.0):
        """Train, or with ``test_steps`` only test the agent of the checkpoint
        (experiment.trainer_config.resume) for that many steps with
        ``test_epsilon`` (0 = always the best action)."""
        self.test_steps = test_steps
        self.test_epsilon = test_epsilon

        def target():
            self.trainer = build_trainer(experiment, callbacks=[self], stop_event=self.stop_event,
                                         test_only=test_steps is not None)
            self.events.put(('started', self.trainer))
            self._run_trainer()
        self._run_in_thread(target)

    def resume(self):
        """Training: continue a stopped run with the next epoch (same agent,
        same folder). Test mode: test once more."""
        if self.is_running() or self.trainer is None:
            return False
        if self.test_steps is None and self.trainer.finished:
            return False
        self.pause_event.clear()
        self._run_in_thread(self._run_trainer)
        return True

    def _run_trainer(self):
        try:
            if self.test_steps is not None:
                self.trainer.run_test(self.test_steps, self.test_epsilon)
            else:
                self.trainer.run()
        finally:
            self.trainer.logger.close()   # files are reopened (append) on resume

    def stop(self):
        self.pause_event.clear()
        self.stop_event.set()

    def set_paused(self, paused):
        if paused:
            self.pause_event.set()
        else:
            self.pause_event.clear()

    def is_running(self):
        return self.thread is not None and self.thread.is_alive()

    def close(self):
        """Release the environment (call after the thread has ended)."""
        if self.trainer is not None:
            self.trainer.logger.close()
            self.trainer.env.close()

    # ------------------------------------------------- callbacks (worker side)
    def on_step(self, trainer, info):
        self.latest_step = info
        now = time.monotonic()
        if self.show_screen and now - self._last_frame_time >= self.frame_interval:
            self._frame = (trainer.env.render_rgb().copy(), info)
            self._last_frame_time = now
        while self.pause_event.is_set() and not self.stop_event.is_set():
            time.sleep(0.05)
            now = time.monotonic()
        if self.realtime:
            if self._next_step_time > now:
                time.sleep(self._next_step_time - now)
            self._next_step_time = max(now, self._next_step_time) + self.step_interval
        else:
            self._next_step_time = 0.0

    def on_run_start(self, trainer):
        self.events.put(('running',))

    def on_episode_end(self, trainer, result):
        self.events.put(('episode', result, trainer.best_episode_reward, trainer.best_game_score))

    def on_epoch_end(self, trainer, result):
        self.events.put(('epoch', result))

    def on_run_end(self, trainer, reason):
        self.events.put(('end', reason))

    # --------------------------------------------------- GUI side (main thread)
    def take_frame(self):
        """(rgb frame, StepInfo of that frame) or None."""
        frame, self._frame = self._frame, None
        return frame
