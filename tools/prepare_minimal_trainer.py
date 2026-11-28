"""Build the separate screening trainer from the local original entry point."""
from pathlib import Path

def build(root):
    source = (root / "train.py").read_text(encoding="utf-8")
    changes = [
        ("import csv", "import csv\nimport json\nimport os\nfrom collections import deque"),
        ("from ohr.losses import compute_loss",
         "from tools.minimal_loss import compute_loss, load_config, EpochDiagnostics"),
        ("(load_config,select_device", "(select_device"),
        ("source_hashes['train.py']=sha256(__file__)",
         "source_hashes['train_minimal.py']=sha256(__file__)\n"
         "    source_hashes['tools/minimal_loss.py']=sha256(Path(__file__).parent/'tools/minimal_loss.py')\n"
         "    parent_hash=sha256(args.init) if args.init else None"),
        ("if ck.get('source_hashes')!=source_hashes:",
         "parent_hash=ck.get('parent_sha256')\n        if ck.get('source_hashes')!=source_hashes:"),
        ("if start>=epochs:raise ValueError('Training budget already completed.')",
         "history=run/'history.csv'\n"
         "    diagnostics=run/'loss_diagnostics.jsonl'\n"
         "    if args.resume:\n"
         "        restore_epoch_records(history, diagnostics, ck, run)\n"
         "    if start>=epochs:\n"
         "        write_summary(run, best_epoch, best, start, False)\n"
         "        return"),
        ("'source_hashes':source_hashes,'train_count':len(train),'validation_count':len(val),",
         "'source_hashes':source_hashes,'parent_sha256':parent_hash,'train_count':len(train),'validation_count':len(val),"),
        ("model.train();total_loss=0.;seen=0;qtotal=0.;qcount=0",
         "model.train();total_loss=0.;seen=0;qtotal=0.;qcount=0\n        epoch_diag=EpochDiagnostics()"),
        ("loss,_=compute_loss(y,t,x,aux,cfg['loss'])",
         "loss,diagnostic=compute_loss(y,t,x,aux,cfg['loss'])"),
        ("total_loss+=float(loss.detach())*x.shape[0];seen+=x.shape[0]",
         "epoch_diag.add(diagnostic, x.shape[0], aux, model.config.gain_limit)\n"
         "                total_loss+=float(loss.detach())*x.shape[0];seen+=x.shape[0]"),
        ("model.eval();psnr=[];vb=time.perf_counter()",
         "model.eval();psnr=[];vb=time.perf_counter()"),
        ("'best_psnr':best,'best_epoch':best_epoch,'manifest_hashes':hashes,'source_hashes':source_hashes,",
         "'best_psnr':best,'best_epoch':best_epoch,'manifest_hashes':hashes,'source_hashes':source_hashes,\n"
         "            'parent_sha256':parent_hash,"),
        ("        atomic_save(ck,run/'last.pt')\n        if improved:atomic_save(ck,run/'best.pt')\n", ""),
        ("        with history.open('a',newline='',encoding='utf-8') as f:csv.writer(f).writerow(row)",
         "        diag={'epoch':epoch+1, **epoch_diag.result()}\n"
         "        ck.update(history_row=row, loss_diagnostics=diag)\n"
         "        atomic_save(ck,run/'last.pt')\n"
         "        if improved:atomic_save(ck,run/'best.pt')\n"
         "        append_epoch_records(history,diagnostics,row,diag)"),
        ("f'best={best:.4f}@{best_epoch+1} train={train_seconds:.1f}s q={row[8]:.3f}',flush=True)",
         "f'best={best:.4f}@{best_epoch+1} train={train_seconds:.1f}s q={row[8]:.3f} '\n"
         "              f'pixel={diag[\"pixel\"]:.5f} SSIMloss={diag[\"ssim\"]:.5f} lambda={diag[\"lambda_value\"]:.4f}',flush=True)"),
        ("    write_json(run/'summary.json',{'best_epoch':best_epoch+1,'best_validation_psnr_db':best,\n"
         "                                  'completed_epochs':epoch+1,'smoke_test':bool(args.max_train_batches or args.max_val_images or dc.get('synthetic_smoke_data',False))})",
         "    write_summary(run,best_epoch,best,epoch+1,ck['smoke_test'])"),
    ]
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"Unexpected local trainer anchor: {old}")
        source = source.replace(old, new)
    source = source.replace("import os\nfrom collections import deque\n", "")
    helpers = '''
def append_epoch_records(history, diagnostics, row, diag):
    with history.open('a', newline='', encoding='utf-8') as file:
        csv.writer(file).writerow(row)
    with diagnostics.open('a', encoding='utf-8') as file:
        file.write(json.dumps(diag, allow_nan=False) + '\\n')


def restore_epoch_records(history, diagnostics, checkpoint, run):
    completed = checkpoint["epoch"] + 1
    records = (
        (history, lambda line: int(line.split(",", 1)[0]),
         [",".join(map(str, checkpoint["history_row"])) + "\\n"], 1),
        (diagnostics, lambda line: json.loads(line)["epoch"],
         [json.dumps(checkpoint["loss_diagnostics"], allow_nan=False) + "\\n"], 0),
    )
    for path, read_epoch, final_row, header in records:
        data = path.read_text(encoding="utf-8").splitlines(keepends=True) if path.exists() else []
        stable = data[header:]
        prior = stable[:completed-1]
        if len(prior) != completed-1 or any(read_epoch(line) != i for i, line in enumerate(prior, 1)):
            raise ValueError(f"Invalid prior epoch records in {path}")
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text("".join(data[:header] + prior + final_row), encoding="utf-8")
        temporary.replace(path)
    if checkpoint["epoch"] == checkpoint["best_epoch"]:
        atomic_save(checkpoint, run / "best.pt")


def write_summary(run,best_epoch,best,completed,smoke):
    write_json(run/'summary.json',{'best_epoch':best_epoch+1,'best_validation_psnr_db':best,
                                  'completed_epochs':completed,'smoke_test':smoke})

'''
    source = source.replace("\ndef main():", "\n" + helpers + "\ndef main():", 1)
    destination = root / "train_minimal.py"
    destination.write_text(source, encoding="utf-8")
    compile(source, str(destination), "exec")


if __name__ == "__main__":
    build(Path.cwd())

