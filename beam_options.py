"""Beam options for every script in this repo: the command line's, plus one that lets runs last.

Beam 2.78 applies --job_server_timeout (5 minutes by default) also to the connection that
watches a running job, so any longer run on the local runner ends with DEADLINE_EXCEEDED.
Fixed in 2.79 (https://github.com/apache/beam/pull/41531): then this file can go.
"""

from apache_beam.options.pipeline_options import PipelineOptions

A_MONTH = 30 * 24 * 3600


def pipeline_options(beam_args=()):
    return PipelineOptions([f"--job_server_timeout={A_MONTH}", *beam_args])    # the last one wins, so yours does
