from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import gymnasium as gym
import numpy as np

from gymnasium import spaces
from gymnasium.utils import seeding

# For other platforms where it's impossible to install the HIL SDK
try:
    from gym_brt.quanser import QubeHardware
except ImportError:
    print("Warning: Can not import QubeHardware in qube_base_env.py")

from gym_brt.envs.rendering import make_default_renderer

MAX_MOTOR_VOLTAGE = 3
ACT_MAX = np.asarray([MAX_MOTOR_VOLTAGE], dtype=np.float64)
# OBS_MAX = [theta, alpha, theta_dot, alpha_dot]
OBS_MAX = np.asarray([np.pi / 2, np.pi, np.inf, np.inf], dtype=np.float64)

DEFAULT_SIZE = 480


class QubeBaseEnv(gym.Env):
    """A base class for all qube-based environments."""

    def __init__(
        self,
        frequency=250,
        batch_size=2048,
        use_simulator=False,
        simulation_mode="ode",
        integration_steps=10,
        encoder_reset_steps=int(1e8),
        width: int = DEFAULT_SIZE,
        height: int = DEFAULT_SIZE,
    ):
        self.observation_space = spaces.Box(-OBS_MAX, OBS_MAX, dtype=np.float64)
        self.action_space = spaces.Box(-ACT_MAX, ACT_MAX, dtype=np.float64)

        self._frequency = frequency
        # Ensures that samples in episode are the same as batch size
        # Reset every batch_size steps (2048 ~= 8.192 seconds)
        self._max_episode_steps = batch_size
        self._episode_steps = 0
        self._episode_reward = None
        self._encoder_reset_steps = encoder_reset_steps
        if not self._encoder_reset_steps:
            self._encoder_reset_steps = int(1e8)
        self._steps_since_encoder_reset = 0
        self._target_angle = 0

        self._theta, self._alpha, self._theta_dot, self._alpha_dot = 0, 0, 0, 0
        self._dtheta, self._dalpha = 0, 0

        self.width = width
        self.height = height

        # Open the Qube: This means create the appropriate interface (simulation or hardware)
        if use_simulator:
            if simulation_mode == "ode" or simulation_mode == "euler":
                # TODO: Check assumption: ODE integration should be ~ once per ms
                from gym_brt.quanser import QubeSimulator

                # integration_steps = int(np.ceil(1000 / self._frequency))
                self.qube = QubeSimulator(
                    forward_model=simulation_mode,
                    frequency=self._frequency,
                    integration_steps=integration_steps,
                    max_voltage=MAX_MOTOR_VOLTAGE,
                )
            else:
                raise ValueError(
                    f"Unsupported simulation type '{simulation_mode}'. "
                    f"Valid ones are 'ode' or 'mujoco'"
                )
        else:
            self.qube = QubeHardware(
                frequency=self._frequency, max_voltage=MAX_MOTOR_VOLTAGE
            )
        self.qube.__enter__()
        self._seed()
        self._viewer = None

    @property
    def frequency(self):
        return self._frequency

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        self.close(exc_type=exc_type, exc_value=exc_value, exc_traceback=exc_traceback)

    def _seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def _step(self, action):
        led = self._led()

        action = np.clip(np.array(action, dtype=np.float64), -ACT_MAX, ACT_MAX)
        state = self.qube.step(action, led=led)

        self._dtheta = state[0] - self._theta
        self._dalpha = state[1] - self._alpha
        self._theta, self._alpha, self._theta_dot, self._alpha_dot = state

    def reset(self, *, seed=None, options=None):
        self._seed(seed=seed)
        self._episode_reward = 0
        self._episode_steps = 0
        # Occasionaly reset the encoders to remove sensor drift
        if self._steps_since_encoder_reset >= self._encoder_reset_steps:
            self.qube.reset_encoders()
            self._steps_since_encoder_reset = 0
        action = np.zeros(shape=self.action_space.shape, dtype=self.action_space.dtype)
        self._step(action)
        return self._get_state(), self._get_info()

    def _reset_up(self):
        self.qube.reset_up()
        action = np.zeros(shape=self.action_space.shape, dtype=self.action_space.dtype)
        self._step(action)
        return self._get_state()

    def _reset_down(self):
        self.qube.reset_down()
        action = np.zeros(shape=self.action_space.shape, dtype=self.action_space.dtype)
        self._step(action)
        return self._get_state()

    def _get_state(self):
        return np.array(
            [self._theta, self._alpha, self._theta_dot, self._alpha_dot],
            dtype=np.float64,
        )

    def _get_info(self):
        info = {
            "theta": self._theta,
            "alpha": self._alpha,
            "theta_dot": self._theta_dot,
            "alpha_dot": self._alpha_dot,
        }
        return info

    def _next_target_angle(self):
        return 0

    def _reward(self):
        raise NotImplementedError

    def _isdone(self):
        raise NotImplementedError

    def _led(self):
        if self._isdone():  # Doing reset
            led = [1.0, 1.0, 0.0]  # Yellow
        else:
            if abs(self._alpha) > (20 * np.pi / 180):
                led = [1.0, 0.0, 0.0]  # Red
            elif abs(self._theta) > (90 * np.pi / 180):
                led = [1.0, 0.0, 0.0]  # Red
            else:
                led = [0.0, 1.0, 0.0]  # Green
        return led

    def step(self, action):
        self._step(action)
        state = self._get_state()
        reward = self._reward()
        terminated = self._isdone()
        truncated = False
        info = self._get_info()
        self._episode_steps += 1
        self._steps_since_encoder_reset += 1
        self._target_angle = self._next_target_angle()
        return state, reward, terminated, truncated, info

    def render(self, mode="human"):
        if self._viewer is None:
            self._viewer = make_default_renderer(
                self._theta, self._alpha, self._frequency
            )
        self._viewer.render(self._theta, self._alpha)

    def close(self, exc_type=None, exc_value=None, exc_traceback=None):
        # Safely close the Qube (important on hardware)
        self.qube.close(
            exc_type=exc_type, exc_value=exc_value, exc_traceback=exc_traceback
        )
        if self._viewer is not None:
            self._viewer.close()
