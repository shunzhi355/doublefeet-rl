"""Opt-in environment restores force callbacks before native resource destruction."""

from isaaclab.envs import ManagerBasedRLEnv


class RealForceEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        self._real_force_controller = None
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)

    def close(self):
        try:
            if self._real_force_controller is not None:
                self._real_force_controller.close()
        finally:
            super().close()
