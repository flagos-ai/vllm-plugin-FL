# SPDX-License-Identifier: Apache-2.0
"""Target-model batch choice shared by all Indexers and target graph replays."""

SHORT_CONTEXT_LIMIT = 18432


class IndexerEntryRoute:
    def __init__(self):
        self.runtime = False
        self.capture = None

    @property
    def long(self):
        return self.runtime if self.capture is None else self.capture
