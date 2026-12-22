# unmatched_open

[`pdec.concepts.unmatched_open`](../../../../pdec/concepts.py)

From each position, attend to the open brackets that no later closing bracket (up to the query) has matched yet.
Aggregating the bracket type over this set gives the closable types, i.e. what may legally come next.
