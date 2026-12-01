"""Reassemble and verify the archived 199-file research checkpoint."""
from pathlib import Path
import hashlib, zipfile, io
root=Path(__file__).resolve().parent
parts=sorted((root/'parts').glob('Arcus.zip.part*'))
assert len(parts)==9, "Missing archive part"
data=b''.join(p.read_bytes() for p in parts)
assert len(data)==9121055
assert hashlib.sha256(data).hexdigest()=='7ac3db7a26b7c7ded487143b3e8e2ff03f6617193bb59e64f72111df6441b9ef'
out=root/'Arcus_Arbeitsstand_2026-11-30.zip'
out.write_bytes(data)
with zipfile.ZipFile(io.BytesIO(data)) as z:
    assert len(z.infolist())==199
    assert z.testzip() is None
    target=root/'extracted'
    for entry in z.infolist():
        assert (target/entry.filename).resolve().is_relative_to(target.resolve())
    z.extractall(target)
print(f"Verified {out} and extracted 199 files to {target}")
