from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import numpy as np


# from gym_brt import configuration as config
class config:
    JP = 3.3282e-5
    LP = 0.129
    LR = 0.085
    MP = 0.024
    MR = 0.095
    RM = 8.4
    G = 9.81
    KT = 0.042
    VOLTAGE_MULTIPLICATOR = 1.0
    FREQUENCY = 120
    QUBE_MAX_VOLTAGE = 6


def _convert_state(state):
    state = np.asarray(state)
    if state.shape == (4,):
        return state
    if state.shape == (5,):
        return state
    elif state.shape == (6,):
        # Get the angles
        theta_x, theta_y = state[0], state[1]
        alpha_x, alpha_y = state[2], state[3]
        theta = np.arctan2(theta_y, theta_x)
        alpha = np.arctan2(alpha_y, alpha_x)
        theta_dot, alpha_dot = state[4], state[5]
        return theta, alpha, theta_dot, alpha_dot
    else:
        raise ValueError(
            "State shape was expected to be one of: (4,1) or (6,1), found: {}".format(
                state.shape
            )
        )


# No input
def zero_policy(state, **kwargs):
    return np.array([0.0])


# Constant input
def constant_policy(state, **kwargs):
    return np.array([3.0])


# Rand input
def random_policy(state, **kwargs):
    return np.asarray([np.random.randn()])


# Square wave, switch every 85 ms
def square_wave_policy(state, step, frequency=config.FREQUENCY, **kwargs):
    steps_until_85ms = int(85 * (frequency / 300))
    state = _convert_state(state)
    # Switch between positive and negative every 85 ms
    mod_170ms = step % (2 * steps_until_85ms)
    if mod_170ms < steps_until_85ms:
        action = 3.0
    else:
        action = -3.0
    return np.array([action])


# Flip policy
def energy_control_policy(state, **kwargs):
    state = _convert_state(state)
    # Run energy-based control to flip up the pendulum
    theta, alpha, theta_dot, alpha_dot = state
    # alpha_dot += alpha_dot + 1e-15

    """Implements a energy based swing-up controller"""
    mu = 50.0  # in m/s/J
    ref_energy = 30.0 / 1000.0  # Er in joules

    max_u = 6  # Max action is 6m/s^2

    # System parameters
    jp = 3.3282e-5
    lp = 0.129
    lr = 0.085
    mp = 0.024
    mr = 0.095
    rm = 8.4
    g = 9.81
    kt = 0.042

    pend_torque = (1 / 2) * mp * g * lp * (1 + np.cos(alpha))
    energy = pend_torque + (jp / 2.0) * alpha_dot * alpha_dot

    u = mu * (energy - ref_energy) * np.sign(-1 * np.cos(alpha) * alpha_dot)
    u = np.clip(u, -max_u, max_u)

    torque = (mr * lr) * u
    voltage = (rm / kt) * torque
    return np.array([-voltage])


# Hold policy
def pd_control_policy(state, **kwargs):
    state = _convert_state(state)
    theta, alpha, theta_dot, alpha_dot = state
    # multiply by proportional and derivative gains
    kp_theta = -2.0
    kp_alpha = 35.0
    kd_theta = -1.5
    kd_alpha = 3.0

    # If pendulum is within 20 degrees of upright, enable balance control, else zero
    if np.abs(alpha) <= (20.0 * np.pi / 180.0):
        action = (
            theta * kp_theta
            + alpha * kp_alpha
            + theta_dot * kd_theta
            + alpha_dot * kd_alpha
        )
    else:
        action = 0.0
    action = np.clip(action, -3.0, 3.0)
    return np.array([action])


# Flip and Hold
def flip_and_hold_policy(state, **kwargs):
    state = _convert_state(state)
    theta, alpha, theta_dot, alpha_dot = state

    # If pendulum is within 20 degrees of upright, enable balance control
    if np.abs(alpha) <= (20.0 * np.pi / 180.0):
        action = pd_control_policy(state)
    else:
        action = energy_control_policy(state)
    return action


# Square wave instead of energy controller flip and hold
def square_wave_flip_and_hold_policy(state, **kwargs):
    state = _convert_state(state)
    theta, alpha, theta_dot, alpha_dot = state

    # If pendulum is within 20 degrees of upright, enable balance control
    if np.abs(alpha) <= (20.0 * np.pi / 180.0):
        action = pd_control_policy(state)
    else:
        action = square_wave_policy(state, **kwargs)
    return action


def dampen_policy(state, **kwargs):
    state = _convert_state(state)
    theta, alpha, theta_dot, alpha_dot = state

    # Alt alpha angle: -pi to +pi, where 0 is the pendulum facing down (at rest)
    alt_alpha = (alpha + 2 * np.pi) % (2 * np.pi) - np.pi
    if np.abs(alt_alpha) < (20.0 * np.pi / 180.0) and np.abs(theta) < (np.pi / 4):
        kp_theta = 0.9
        kp_alpha = -3.6
        kd_theta = 0.7
        kd_alpha = -0.285
        if alpha >= 0:
            action = (
                theta * kp_theta
                + (alpha - np.pi) * kp_alpha
                + theta_dot * kd_theta
                + alpha_dot * kd_alpha
            )
        else:
            action = (
                theta * kp_theta
                + (alpha + np.pi) * kp_alpha
                + theta_dot * kd_theta
                + alpha_dot * kd_alpha
            )
    else:
        action = 0

    action = np.clip(action, -3.0, 3.0)
    return np.array([action], dtype=np.float64)


# Hold policy
def pd_tracking_control_policy(state, **kwargs):
    state = _convert_state(state)
    theta, alpha, theta_dot, alpha_dot, theta_target = state
    # multiply by proportional and derivative gains
    kp_theta = -2.0
    kp_alpha = 35.0
    kd_theta = -1.5
    kd_alpha = 3.0

    # If pendulum is within 20 degrees of upright, enable balance control, else zero
    if np.abs(alpha) <= (20.0 * np.pi / 180.0):
        action = (
            (theta - theta_target) * kp_theta
            + alpha * kp_alpha
            + theta_dot * kd_theta
            + alpha_dot * kd_alpha
        )
    else:
        action = 0.0
    action = np.clip(action, -3.0, 3.0)
    return np.array([action])


class ExponentialAverage:
    def __init__(self, alpha):
        self.alpha = alpha
        self.estimate = None

    def update(self, x):
        if self.estimate is None:
            self.estimate = x  # Initialize with first sample
        else:
            self.estimate = self.alpha * x + (1 - self.alpha) * self.estimate
        return self.estimate


class PIDController:
    """PID controller to move angle to the desired angle `angle_target`.

    It accepts a state vector [angle, alpha, angle_dot, alpha_dot] and drives angle
    to angle_target. The flag `done` is set when the error is within tolerance.

    Includes integral action and derivative on angle.
    """

    def __init__(
        self, frequency, K=None, target=0.0, tol=0.005, vtol=0.1, exp_alpha=0.5
    ):
        """
        Args:
            frequency: Control frequency (Hz).
            K: List or np.array of PID gains [Kp, Ki, Kd], defaults to [2.0, 0.0, 0.5].
            angle_target: Desired angle angle (radians).
            tol: Tolerance for considering the control "done".
        """
        self.done = False
        self.K = np.array(K) if K is not None else np.array([2.0, 0.5, 0.5])
        self.angle_target = target
        self.tol = tol
        self.vtol = vtol
        self._dt = 1.0 / frequency

        self.integrated_err = 0.0
        self.prev_error = None
        self.avg_error = ExponentialAverage(exp_alpha)
        self.avg_error.update(1e5)

    def __call__(self, state):
        """
        Calculate control input u based on the current state.

        Args:
            state (list or np.array): [angle, angle_dot]

        Returns:
            np.array: control input (1D array with single element)
        """
        angle, angle_dot = state
        Kp, Ki, Kd = self.K
        err = self.angle_target - angle
        avg_error = self.avg_error.update(np.abs(err))
        self.integrated_err += err * self._dt
        if self.prev_error is not None:
            derr = (err - self.prev_error) / self._dt
        else:
            derr = 0.0
        # Check if done (error and integrated error below tolerance)
        self.done = (
            abs(err) < self.tol
            and abs(avg_error) < self.tol
            and abs(angle_dot) < self.vtol
        )
        # PID control
        u = Kp * err + Ki * self.integrated_err + Kd * derr
        # Save previous error for next derivative calculation
        self.prev_error = err
        return np.array([-u])
