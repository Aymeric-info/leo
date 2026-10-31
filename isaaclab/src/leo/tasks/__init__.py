"""Gym registrations of the Leo tasks, discovered by the ``isaaclab`` CLI through the package entry point."""

from isaaclab_tasks.utils import import_packages

import_packages(__name__, ["utils", ".mdp"])
