# Created by hanjunyi
"""Pure-host chronology audit for the GDN/KV prefill/decode tickets.

Engineering5's fixed-T64 chunk prefill relies on frozen AUX plans; the portable
part is a host generation ticket per layer/chunk proving GDN and KV updates stay
chronological when expert execution is regrouped. This module only inspects
tickets and never changes model arithmetic or device scheduling.
"""
from collections import defaultdict


def audit_tickets(tickets, generation):
    by_layer = defaultdict(list)
    for ticket in tickets:
        by_layer[ticket['layer']].append(ticket)
    problems = []
    for position, ticket in enumerate(tickets):
        if ticket['generation'] != generation:
            problems.append(f"generation mismatch at sequence {ticket['sequence']}")
        if ticket['sequence'] != position:
            problems.append('non-monotonic sequence')
        if ticket['count'] <= 0:
            problems.append('non-positive token count')
    for layer, records in by_layer.items():
        records.sort(key=lambda r: r['sequence'])
        for previous, current in zip(records, records[1:]):
            if previous['start'] + previous['count'] != current['start']:
                problems.append(f'layer {layer} chronology gap at sequence {current["sequence"]}')
        backends = {(r['gdn_backend'], r['attention_backend']) for r in records}
        if len(backends) != 1:
            problems.append(f'layer {layer} backend changed within generation')
    return {'generation': generation, 'tickets': len(tickets), 'layers': len(by_layer),
            'prefill_tickets': sum(1 for t in tickets if t['kind'] == 'prefill_layer'),
            'decode_tickets': sum(1 for t in tickets if t['kind'] == 'decode'),
            'chronology_ok': not problems, 'problems': problems}
