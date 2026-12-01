"""Bounded necessary-condition test; read the adjacent specification first."""
import hashlib
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parent
spec = json.loads((ROOT / 'arcus_bitcoin5_mask_spec.json').read_text())
validation = json.loads((ROOT / 'recording_all_validation.json').read_text())
rows = [r for r in validation['records'] if r['strictly_supported_for_constraint_tests']]
blocks = {b['height']: b for b in json.loads((ROOT / 'arcus_bitcoin5_blocks.json').read_text())['blocks']}


def code(token, mode):
    q = 6 * (int(token[1]) - 1) + ord(token[0]) - ord('A')
    f = 'ROYGBIV'.index(token[2])
    return 7 * q + f if mode == '7*q+f' else 36 * f + q


def pools(b):
    bh = bytes.fromhex(b['id'])
    mr = bytes.fromhex(b['merkle_root'])
    header = struct.pack('<i', b['version']) + bytes.fromhex(b['previousblockhash'])[::-1] + mr[::-1] + struct.pack('<III', b['timestamp'], b['bits'], b['nonce'])
    return {'block_hash': bh, 'merkle_root': mr, 'either_hash': bh + mr, '80byte_serialized_header_plus_32byte_block_hash': header + bh}


results = []
for encoding in spec['encodings']:
    for operation in ['xor', 'difference252', 'difference256']:
        for field in spec['candidate_byte_pools']:
            failures = []
            for r in rows:
                m, v = code(r['morse'], encoding), code(r['visual'], encoding)
                key = m ^ v if operation == 'xor' else (v - m) % (252 if operation == 'difference252' else 256)
                pool = set(pools(blocks[r['video']])[field])
                if operation == 'difference252':
                    pool = {x % 252 for x in pool}
                if key not in pool:
                    failures.append({'video': r['video'], 'position': r['position'], 'morse': r['morse'], 'visual': r['visual'], 'morse_value': m, 'visual_value': v, 'required_key': key, 'available_values': sorted(pool), 'statuses': r['morse_character_statuses']})
            results.append({'encoding': encoding, 'operation': operation, 'pool': field, 'checked_pairs': len(rows), 'incompatible_pairs': len(failures), 'exactly_compatible': not failures, 'first_counterexample': failures[0] if failures else None, 'incompatible_ordinary_P1_to_P5': sum(x['position'] <= 5 for x in failures)})

out = {'specification': spec, 'input_hashes': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in ['recording_all_validation.json', 'arcus_bitcoin5_blocks.json', 'arcus_source.csv']}, 'checks': results, 'summary': {'checks': len(results), 'compatible': sum(x['exactly_compatible'] for x in results), 'all_have_ordinary_P1_to_P5_counterexamples': all(x['incompatible_ordinary_P1_to_P5'] for x in results)}}
(ROOT / 'arcus_bitcoin5_mask_results.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(out['summary'], indent=2))
print(json.dumps([x for x in results if x['encoding']=='7*q+f' and x['operation']=='xor' and x['pool']=='either_hash'], indent=2))
