from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import time
import numpy as np
import atexit

from gym_brt.control.control import flip_and_hold_policy, dampen_policy, PIDController

# For other platforms where it's impossible to install the HIL SDK
try:
    from gym_brt.quanser.quanser_wrapper.quanser_wrapper import QubeServo2
except ImportError:
    print("Warning: Can not import QubeServo2 in qube_interface.py")

from gym_brt.quanser.qube_simulator import forward_model_euler, forward_model_ode
from .velocity_estimator import RLSVelocityEstimator

WHITE = np.array((0.5, 1.0, 0.4))  # to normalize color to white


class QubeHardware(object):
    """Simplify the interface between the environment and"""

    def __init__(
        self, frequency=250, max_voltage=18.0, velocity_estimator=RLSVelocityEstimator
    ):
        self._max_voltage = max_voltage
        self._theta_dot_estimator = velocity_estimator()
        self._alpha_dot_estimator = velocity_estimator()
        self._frequency = frequency

        # Open the Qube
        self.qube = QubeServo2(frequency=frequency)  # TODO: max_voltage=max_voltage
        self.qube.__enter__()

        # register an exit handler to close the board
        self._closed = False
        self._atexit_fn = self._atexit_close
        atexit.register(self._atexit_fn)

        self.state = np.array([0, 0, 0, 0], dtype=np.float64)
        self.controller = flip_and_hold_policy

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        self.close()

    def _atexit_close(self):
        self.close()

    def step(self, action, led=None):
        dt = 1.0 / self._frequency
        theta, alpha, theta_dot, alpha_dot = self.state
        currents, encoders, others, (missed_steps,) = self.qube.action(
            action, led_w=led
        )

        # Calculate alpha, theta, alpha_dot, and theta_dot
        theta = encoders[0] * (-2.0 * np.pi / 2048)
        # Alpha without normalizing
        alpha_un = encoders[1] * (2.0 * np.pi / 2048)
        # Normalized and shifted alpha
        alpha = (alpha_un % (2.0 * np.pi)) - np.pi

        # fmt: off
        delta_t = dt * (1. + missed_steps)
        theta_dot = self._theta_dot_estimator.update(theta, delta_t)
        alpha_dot = self._alpha_dot_estimator.update(alpha, delta_t)
        # fmt: on

        state = np.array([theta, alpha, theta_dot, alpha_dot], dtype=np.float64)
        return state

    def reset_up(self):
        """Run classic control for flip-up until the pendulum is inverted for
        a set amount of time. Assumes that initial state is stationary
        downwards.
        """
        time_hold = 1.0 * self._frequency  # Hold upright 1 second
        sample = 0  # Samples since control system started
        samples_upright = 0  # Consecutive samples pendulum is upright

        action = np.array([1], dtype=np.float64)
        state = self.step([1.0])
        while True:
            action = self.controller(state)
            state = self.step(action)

            # Break if pendulum is inverted
            alpha = state[1]
            if alpha < (10 * np.pi / 180):
                if samples_upright > time_hold:
                    break
                samples_upright += 1
            else:
                samples_upright = 0
            sample += 1

        return state

    def reset_down(self):
        action = np.array([0], dtype=np.float64)
        time_hold = 0.5 * self._frequency  # 0.5 seconds
        samples_downwards = 0  # Consecutive samples pendulum is stationary

        state = self.step([1.0])
        while True:
            action = dampen_policy(state)
            state = self.step(action)

            # Break if pendulum is stationary
            alpha = state[1]
            if abs(alpha) > (178 * np.pi / 180):
                if samples_downwards > time_hold:
                    break
                samples_downwards += 1
            else:
                samples_downwards = 0
        return state

    def reset_encoders(self):
        """Fully stop the pendulum at the bottom. Then reset the alpha encoder"""
        self.reset_down()

        self.step(np.array([0], dtype=np.float64))
        print("Doing a hard reset and, reseting the alpha encoder")
        time.sleep(3)  # Do nothing for 3 seconds to ensure pendulum is stopped

        # This is needed to prevent sensor drift on the alpha/pendulum angle
        # We ONLY reset the alpha channel because the dampen function stops the
        # pendulum from moving but does not perfectly center the pendulum at the
        # bottom (this way alpha is very close to perfect and theta does not
        # drift much)
        print("Pre encoder reset:", self.qube.action(np.array([0], dtype=np.float64)))
        self.qube.reset_encoders(channels=[1])  # Alpha channel only
        print("After encoder reset:", self.qube.action(np.array([0], dtype=np.float64)))

    def calibrate_theta_encoder(self, u_max: float = 1.5, vtol=0.005, tol=0.005):
        try:
            I_u = np.array([1.0])
            # initialize buffers.
            # stabilize buffers for 0.1 seconds
            for i in range(int(0.1 * self._frequency)):
                state = self.step(I_u * 0.0)
            if not np.all(np.abs(state[[2, 3]]) < vtol):
                print(state)
                self.reset_encoders()  # reset alpha encoder
            else:  # appears to not be moving, reset alpha encoder.
                self.qube.reset_encoders(channels=[1])  # reset alpha.
            keep_stable = self._frequency * 0.5  # 1.5 second.

            def update_limits(u_max, lower_limit, upper_limit):
                no_changes = 0
                while True:
                    theta, _, _, _ = self.step(I_u * u_max)
                    old_lower_limit = lower_limit
                    old_upper_limit = upper_limit
                    lower_limit = np.minimum(lower_limit, theta)
                    upper_limit = np.maximum(upper_limit, theta)
                    if old_lower_limit != lower_limit or old_upper_limit != upper_limit:
                        no_changes = 0
                    else:
                        no_changes += 1
                    if no_changes > keep_stable:
                        break
                return lower_limit, upper_limit

            # update limits
            lower_limit = np.inf
            upper_limit = -np.inf
            lower_limit, upper_limit = update_limits(u_max, lower_limit, upper_limit)
            lower_limit, upper_limit = update_limits(-u_max, lower_limit, upper_limit)
            middle = (lower_limit + upper_limit) / 2.0
            # middle found, move to center:
            pid_theta = PIDController(
                self._frequency,
                target=middle,
                tol=tol,
                K=np.array([12.0, 10.0, 8.0]),
                exp_alpha=0.9,
            )
            pid_alpha = PIDController(
                self._frequency,
                target=0.0,
                tol=vtol,
                K=np.array([-5.0, 0, -6.0]),
                exp_alpha=0.9,
            )
            # get initial state
            state = self.step(I_u * 0.0, led=np.array((1.0, 0.0, 0.0)) * WHITE)
            while not (pid_theta.done and pid_alpha.done):
                theta, alpha, theta_dot, alpha_dot = state
                alpha1 = -(np.pi - abs(alpha)) * np.sign(alpha)  # shift zero to -pi/pi
                a_pid = pid_theta([theta, theta_dot]) + pid_alpha([alpha1, alpha_dot])
                a = np.clip(a_pid, -u_max, u_max)
                # print(theta - middle, alpha1, a)
                state = self.step(I_u * a)
            self.qube.reset_encoders(channels=[0])
            state = self.step(I_u * 0.0, led=np.array((0.0, 1.0, 0.0)) * WHITE)
        finally:  # reset actions to zero.
            state = self.step(I_u * 0.0)

    def close(self, exc_type=None, exc_value=None, exc_traceback=None):
        if self._closed:
            return
        self.qube.__exit__(
            exc_type=exc_type, exc_value=exc_value, exc_traceback=exc_traceback
        )
        self._closed = True
        atexit.unregister(self._atexit_fn)


class QubeSimulator(object):
    """Simulator that has the same interface as the hardware wrapper."""

    def __init__(
        self, forward_model="ode", frequency=250, integration_steps=1, max_voltage=18.0
    ):
        if isinstance(forward_model, str):
            if forward_model == "ode":
                self._forward_model = forward_model_ode
            elif forward_model == "euler":
                self._forward_model = forward_model_euler
            else:
                raise ValueError(
                    "'forward_model' must be one of ['ode', 'euler'] or a callable."
                )
        elif callable(forward_model):
            self._forward_model = forward_model
        else:
            raise ValueError(
                "'forward_model' must be one of ['ode', 'euler'] or a callable."
            )

        self._dt = 1.0 / frequency
        self._integration_steps = integration_steps
        self._max_voltage = max_voltage
        self.state = (
            np.array([0, 0, 0, 0], dtype=np.float64) + np.random.randn(4) * 0.01
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        self.close()

    def step(self, action, led=None):
        action = np.clip(action, -self._max_voltage, self._max_voltage)
        self.state = self._forward_model(
            *self.state, action.item(), self._dt, self._integration_steps
        )
        return self.state

    def reset_up(self):
        self.state = (
            np.array([0, 0, 0, 0], dtype=np.float64) + np.random.randn(4) * 0.01
        )
        return self.state

    def reset_down(self):
        self.state = (
            np.array([0, np.pi, 0, 0], dtype=np.float64) + np.random.randn(4) * 0.01
        )
        return self.state

    def reset_encoders(self):
        pass

    def close(self, exc_type=None, exc_value=None, exc_traceback=None):
        pass
