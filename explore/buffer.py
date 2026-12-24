"""A replay buffer for SAC that keeps each camera frame once.

    SAC(..., replay_buffer_class=FrameReplayBuffer)

The camera gives a new image every 5th step, but Stable-Baselines3 stores an
image and a next image at every step: 24.6 GB per million steps. Here a step
keeps two numbers, which say where its image and its next image are in a store of
frames, and a frame is stored only when it differs from the one before it. That
is about 2.5 GB of images per million steps.

What comes out of sample() is exactly what the original buffer would return
(tests/test_buffer.py). One environment only.
"""

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.buffers import DictReplayBuffer

IMAGE = "image"      # the observation key that is stored once per frame
CHUNK = 4096         # frames; memory is taken in pieces of this size (50 MB for 64x64 RGB)


class FrameReplayBuffer(DictReplayBuffer):
    def __init__(self, buffer_size, observation_space, action_space, device="auto", n_envs=1, **kwargs):
        assert n_envs == 1, "FrameReplayBuffer holds the steps of one environment"
        assert buffer_size >= 2
        # The original buffer looks after everything that is not an image.
        rest = spaces.Dict({key: space for key, space in observation_space.spaces.items() if key != IMAGE})
        super().__init__(buffer_size, rest, action_space, device, n_envs, **kwargs)
        self.image_space = observation_space[IMAGE]
        self.reset()

    def reset(self):
        super().reset()
        self.chunks = []        # the frame store: arrays of CHUNK frames
        self.free = []          # places in the store that hold nothing
        self.newest = None      # place of the frame stored last
        self.image_at = np.zeros(self.buffer_size, dtype=np.int64)        # per step: place of its image
        self.next_image_at = np.zeros(self.buffer_size, dtype=np.int64)   # ... and of its next image

    def _frame(self, place):
        return self.chunks[place // CHUNK][place % CHUNK]

    def _store(self, image):
        """Return the place of this image, storing it if it is not the newest frame."""
        if self.newest is not None and np.array_equal(self._frame(self.newest), image):
            return self.newest
        if not self.free:
            start = CHUNK * len(self.chunks)
            self.chunks.append(np.zeros((CHUNK, *self.image_space.shape), dtype=self.image_space.dtype))
            self.free = list(range(start + CHUNK - 1, start - 1, -1))
        self.newest = self.free.pop()
        self._frame(self.newest)[:] = image
        return self.newest

    def _forget_oldest(self):
        """Free the frames of the step about to be overwritten. Frames are used in
        the order they came, so only the step after it can still need one."""
        needed = self.image_at[(self.pos + 1) % self.buffer_size]
        for place in {self.image_at[self.pos], self.next_image_at[self.pos]} - {needed}:
            self.free.append(int(place))

    def add(self, obs, next_obs, action, reward, done, infos):
        if self.full:
            self._forget_oldest()
        self.image_at[self.pos] = self._store(obs[IMAGE][0])
        self.next_image_at[self.pos] = self._store(next_obs[IMAGE][0])
        super().add(obs, next_obs, action, reward, done, infos)

    def _get_samples(self, batch_inds, env=None):
        samples = super()._get_samples(batch_inds, env)
        for observations, places in ((samples.observations, self.image_at), (samples.next_observations, self.next_image_at)):
            observations[IMAGE] = self.to_torch(np.stack([self._frame(place) for place in places[batch_inds]]))
        return samples

    def nbytes(self):
        """Memory in use, in bytes."""
        arrays = [*self.chunks, self.image_at, self.next_image_at, self.actions, self.rewards, self.dones, self.timeouts,
                  *self.observations.values(), *self.next_observations.values()]
        return sum(array.nbytes for array in arrays)
