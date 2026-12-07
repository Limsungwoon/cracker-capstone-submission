
import argparse, hashlib, json, os, shutil, sys, zipfile, tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from scipy.ndimage import maximum_filter
from skimage.morphology import medial_axis, skeletonize

ARM = 'Geometry-Aware ConvNeXt + Haar Wavelet'
SHORT = 'Full Wavelet'
BINS = ('le_2', '2_to_4', '4_to_8', 'gt_8')
EXPECTED = 1098
TP_RGB = np.array([19, 204, 114], dtype=np.float32)
FP_RGB = np.array([255, 160, 43], dtype=np.float32)
FN_RGB = np.array([253, 74, 94], dtype=np.float32)


def die(s): raise RuntimeError(s)


def save_json(obj, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, p)


def save_csv(rows, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    pd.DataFrame(rows).to_csv(tmp, index=False, encoding='utf-8-sig', lineterminator='\n')  # LF like the Colab reference
    os.replace(tmp, p)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(c)
    return h.hexdigest()


def safe_test_zip(zippath, cache):
    """Only extract the TEST files, nothing from train/validation (same rules as the reference script)."""
    target = cache / 'test'
    tmp = cache / 'test_part'
    if tmp.exists(): shutil.rmtree(tmp)
    for kind in ('img', 'lbl'): (tmp / kind).mkdir(parents=True)
    entries = {'img': {}, 'lbl': {}}
    with zipfile.ZipFile(zippath) as z:
        for member in z.infolist():
            if member.is_dir(): continue
            parts = PurePosixPath(member.filename).parts
            if len(parts) < 3: continue
            split, cat, name = parts[-3:]
            if split.lower() != 'test' or cat not in entries: continue
            if not name.lower().endswith('.jpg' if cat == 'img' else '.png'): continue
            if name in entries[cat]: die(f'Duplicate Test entry: {name}')
            entries[cat][name] = member
        if len(entries['img']) != EXPECTED or len(entries['lbl']) != EXPECTED:
            die(f'Expected {EXPECTED} Test files each, got {len(entries["img"])} and {len(entries["lbl"])}')
        if {Path(n).stem for n in entries['img']} != {Path(n).stem for n in entries['lbl']}:
            die('Test RGB and GT filenames do not match')
        for kind in ('img', 'lbl'):
            for name, item in tqdm(sorted(entries[kind].items()), desc=f'Extract Test {kind}', dynamic_ncols=True):
                with z.open(item) as src, (tmp / kind / name).open('wb') as dst: shutil.copyfileobj(src, dst)
    check_test_pairs(tmp)
    tmp.rename(target)
    return target


def check_test_pairs(test_root):
    test_root = Path(test_root)
    imgs = {p.stem: p for p in (test_root / 'img').glob('*.jpg')}
    lbls = {p.stem: p for p in (test_root / 'lbl').glob('*.png')}
    if len(imgs) != EXPECTED or set(imgs) != set(lbls):
        die(f'Test expected {EXPECTED} matching pairs: img {len(imgs)}, label {len(lbls)}')
    return [(s, imgs[s], lbls[s]) for s in sorted(imgs)]


class BCLTestDataset(Dataset):
    """Same as the reference data.py BCLDataset: RGB/255, no ImageNet normalization, GT > 127, sorted stems."""
    def __init__(self, test_root):
        self.pairs = check_test_pairs(test_root)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        stem, ip, mp = self.pairs[index]
        with Image.open(ip) as im:
            x = np.array(im.convert('RGB'), dtype=np.float32) / 255.0
        with Image.open(mp) as im:
            y = np.array(im.convert('L'), dtype=np.uint8)
        if x.shape != (256, 256, 3) or y.shape != (256, 256):
            raise ValueError(f'Wrong spatial resolution {stem}: image={x.shape}, mask={y.shape}')
        tensor_x = torch.from_numpy(x).permute(2, 0, 1).contiguous()
        return tensor_x, torch.from_numpy((y > 127).astype(np.float32)).unsqueeze(0), stem


def read_rgb(ip):
    with Image.open(ip) as im: rgb = np.asarray(im.convert('RGB'), dtype=np.uint8)
    if rgb.shape != (256, 256, 3): die(f'Wrong RGB size: {ip}: {rgb.shape}')
    return rgb


def read_mask(mp):
    with Image.open(mp) as im: gt = np.asarray(im.convert('L'), dtype=np.uint8)
    if gt.shape != (256, 256): die(f'Wrong GT/pred size: {mp}')
    return gt > 127


def feats_gt(gt):
    sk, dist = medial_axis(gt, return_distance=True, rng=42)
    w = 2.0 * dist
    return {'bins': (sk & (w <= 2), sk & (w > 2) & (w <= 4), sk & (w > 4) & (w <= 8), sk & (w > 8)),
            'gt_skel': skeletonize(gt)}


def scores(pred, gt, feat):
    tp = int(np.count_nonzero(pred & gt)); fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero((~pred) & gt)); tn = int(np.count_nonzero((~pred) & (~gt)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    out = dict(tp=tp, fp=fp, fn=fn, tn=tn, gt_positive_pixels=tp + fn, pred_positive_pixels=tp + fp,
               precision=precision, recall=recall, iou=iou, dice=dice)
    near = maximum_filter(pred.astype(np.uint8), size=3, mode='constant') > 0
    for binname, binmask in zip(BINS, feat['bins']):
        n = int(binmask.sum()); hit = int((binmask & near).sum())
        out[f'skeleton_gt_{binname}'] = n; out[f'skeleton_hit_{binname}'] = hit
        out[f'skeleton_recall_{binname}'] = hit / n if n else np.nan
    out['skeleton_gt_total'] = sum(out[f'skeleton_gt_{k}'] for k in BINS)
    out['skeleton_hit_total'] = sum(out[f'skeleton_hit_{k}'] for k in BINS)
    predsk = skeletonize(pred)
    out['cldice_pred_skel_hits'] = int((predsk & gt).sum())
    out['cldice_pred_skel_total'] = int(predsk.sum())
    out['cldice_gt_skel_hits'] = int((feat['gt_skel'] & pred).sum())
    out['cldice_gt_skel_total'] = int(feat['gt_skel'].sum())
    a = out['cldice_pred_skel_hits'] / out['cldice_pred_skel_total'] if out['cldice_pred_skel_total'] else 0
    b = out['cldice_gt_skel_hits'] / out['cldice_gt_skel_total'] if out['cldice_gt_skel_total'] else 0
    out['cldice'] = 2 * a * b / (a + b) if a + b else (1.0 if out['cldice_pred_skel_total'] == out['cldice_gt_skel_total'] == 0 else 0.0)
    return out


def summarize(frame, arm, meta):
    d = {k: int(frame[k].sum()) for k in ('tp', 'fp', 'fn', 'tn')}
    tp, fp, fn = d['tp'], d['fp'], d['fn']
    den = 2 * tp + fp + fn
    out = dict(model=arm, best_epoch=meta['best_epoch'], best_val_dice=meta['val_dice'], n_images=len(frame),
               **d, precision=tp / (tp + fp) if tp + fp else 0., recall=tp / (tp + fn) if tp + fn else 0.,
               iou=tp / (tp + fp + fn) if tp + fp + fn else 0., dice=2 * tp / den if den else 0.)
    for k in BINS:
        total = int(frame[f'skeleton_gt_{k}'].sum()); hits = int(frame[f'skeleton_hit_{k}'].sum())
        out[f'skeleton_gt_{k}'] = total; out[f'skeleton_hit_{k}'] = hits
        out[f'skeleton_recall_{k}'] = hits / total if total else None
    pt = int(frame['cldice_pred_skel_total'].sum()); ph = int(frame['cldice_pred_skel_hits'].sum())
    st = int(frame['cldice_gt_skel_total'].sum()); sh = int(frame['cldice_gt_skel_hits'].sum())
    a = ph / pt if pt else 0.; b = sh / st if st else 0.
    out.update(cldice=2 * a * b / (a + b) if a + b else 0., cldice_tprec=a, cldice_tsens=b,
               cldice_pred_skel_hits=ph, cldice_pred_skel_total=pt,
               cldice_gt_skel_hits=sh, cldice_gt_skel_total=st)
    return out


def font(px, bold=False):
    # The reference script looks for DejaVu/Liberation under /usr/share/fonts; in its actual Colab output none was found
    # and every panel was drawn with ImageFont.load_default(). Use the same fallback so the panels look the same.
    return ImageFont.load_default()


def overlay(rgb, gt, pred):
    result = rgb.astype(np.float32).copy()
    for mask, c in ((pred & gt, TP_RGB), (pred & ~gt, FP_RGB), ((~pred) & gt, FN_RGB)):
        result[mask] = 0.18 * result[mask] + 0.82 * c
    return np.uint8(np.clip(np.round(result), 0, 255))


def enhance_scores(row):
    total = row['skeleton_gt_total']
    row['skeleton_recall_total'] = row['skeleton_hit_total'] / total if total else np.nan
    row['accuracy'] = (row['tp'] + row['tn']) / (row['tp'] + row['tn'] + row['fp'] + row['fn'])
    return row


def render_all_case(rgb, gt, pred, row, dest, title_suffix):
    """Exact 256px images; four panels, class colors consistent with the reference script."""
    stem = row['filename']
    pix = overlay(rgb, gt, pred)
    canvas = Image.new('RGB', (1064, 362), (250, 250, 250))
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, 0, 1064, 47), fill=(23, 40, 58))
    d.text((12, 8), f'{SHORT} | {stem} | BCL256 Test | {title_suffix}', font=font(22, True), fill='white')
    for i, (labelname, array) in enumerate((('RGB', rgb), ('Ground truth', gt.astype(np.uint8) * 255), ('Prediction', pred.astype(np.uint8) * 255), ('TP / FP / FN', pix))):
        x = 8 + i * 264
        d.text((x, 53), labelname, font=font(15, True), fill=(23, 40, 58))
        canvas.paste(Image.fromarray(array).convert('RGB'), (x, 74))
    for i, (labelname, count, col) in enumerate((('TP', row['tp'], TP_RGB), ('FP', row['fp'], FP_RGB), ('FN', row['fn'], FN_RGB))):
        x = 8 + i * 170
        d.rectangle((x, 338, x + 15, 353), fill=tuple(int(v) for v in col))
        d.text((x + 21, 337), f'{labelname}: {count:,}', font=font(15, True), fill=(23, 40, 58))
    d.text((530, 337), f"Dice {row['dice']:.4f} | Precision {row['precision']:.4f} | Recall {row['recall']:.4f}", font=font(15), fill=(23, 40, 58))
    canvas.save(dest)


def create_charts(stats, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name, labels, keys in [
        ('test_basic_metrics', ['Precision', 'Recall', 'IoU', 'Dice', 'clDice'], ['precision', 'recall', 'iou', 'dice', 'cldice']),
        ('test_skeleton_recall', ['≤2 px', '2–4 px', '4–8 px', '>8 px', 'All'], ['skeleton_recall_' + k for k in BINS] + ['skeleton_recall_total'])]:
        values = [stats[k] for k in keys]
        fig, ax = plt.subplots(figsize=(8, 4.6))
        bars = ax.bar(labels, [v if v is not None else 0 for v in values], color=['#4477aa'] * len(keys))
        ax.set_ylim(0, 1.1); ax.set_ylabel('Score'); ax.set_title(f'{ARM} | BCL256 Test (n=1098)')
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + .025, f'{v:.4f}' if v is not None else 'N/A', ha='center')
        fig.tight_layout(); fig.savefig(out / f'{name}.png', dpi=180); plt.close(fig)


def synthetic_test():
    with tempfile.TemporaryDirectory() as tmp:
        gt = np.zeros((256, 256), bool); gt[40:100, 50] = True
        pred = np.zeros_like(gt); pred[45:90, 50] = True; pred[120:130, 200] = True
        rgb = np.full((256, 256, 3), 100, np.uint8)
        r = enhance_scores(dict(filename='synthetic', **scores(pred, gt, feats_gt(gt))))
        assert (r['tp'], r['fp'], r['fn'], r['tn']) == (45, 10, 15, 65466)
        assert abs(r['dice'] - 90 / 115) < 1e-10
        assert 0 <= r['skeleton_recall_le_2'] <= 1
        dest = Path(tmp) / 'panel.png'
        render_all_case(rgb, gt, pred, r, dest, 'synthetic')
        assert Image.open(dest).size == (1064, 362)
        s = summarize(pd.DataFrame([r]), ARM, {'best_epoch': 'x', 'val_dice': .5})
        assert s['tp'] == 45 and s['fp'] == 10 and s['fn'] == 15
        print('[PASS] synthetic metrics, colors and rendering (NOT actual Test)')


def wavelet_metadata():
    path = Path(WAVELET_CKPT)
    assert path.is_file(), path
    history = path.parent / 'training_history.csv'
    meta = {'path': path, 'best_epoch': None, 'val_dice': None}
    if history.is_file():
        h = pd.read_csv(history)
        best = h.loc[h['val_dice'].idxmax()]
        meta.update(best_epoch=int(best['epoch']), val_dice=float(best['val_dice']))
    return meta


def run_inference(meta, test_root, out, work, args):
    masks_dir = work / 'pred_masks'; masks_dir.mkdir(parents=True, exist_ok=True)
    zipout = out / 'predictions_zip' / 'FullWavelet_test1098_masks.zip'
    manifest = out / 'predictions_zip' / 'prediction_manifest.json'
    ck_hash = sha256(meta['path'])
    expected = {f'{stem}.png' for stem, _, _ in check_test_pairs(test_root)}
    fingerprint = {'model': ARM, 'best_epoch': meta['best_epoch'], 'checkpoint_sha256': ck_hash,
                   'threshold': 0.5, 'test_count': EXPECTED, 'normalization': 'RGB/255, no ImageNet normalization',
                   'architecture': 'GeometryModifiedB + Haar DWT residual, 1-class sigmoid'}
    if not args.device.startswith('cuda') or not torch.cuda.is_available(): die('GPU required')
    device = torch.device(args.device)
    model = build_wavelet()
    state = load_state(meta['path'])
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    print('[MODEL READY] alpha:', model.alpha.item())
    del state
    generator = torch.Generator().manual_seed(42)
    loader = DataLoader(BCLTestDataset(test_root), batch_size=args.batch_size, shuffle=False, generator=generator,
                        num_workers=args.workers, pin_memory=True, drop_last=False, persistent_workers=(args.workers > 0))
    with torch.inference_mode():
        for x, y, stems in tqdm(loader, desc='Full Wavelet TEST inference 1098', dynamic_ncols=True, mininterval=1):
            x = x.to(device, non_blocking=True)
            logits = model(x)
            if logits.ndim != 4 or logits.shape[1] != 1 or logits.shape[-2:] != (256, 256):
                die(f'Bad logit shape: {tuple(logits.shape)}')
            if not torch.isfinite(logits).all(): die('NaN/Inf logits')
            predictions = (torch.sigmoid(logits.float())[:, 0].cpu().numpy() > 0.5)
            for i, stem in enumerate(stems):
                Image.fromarray(predictions[i].astype(np.uint8) * 255, 'L').save(masks_dir / f'{stem}.png')
    if {p.name for p in masks_dir.glob('*.png')} != expected: die('Inference produced incomplete Test predictions')
    zipout.parent.mkdir(parents=True, exist_ok=True)
    tmp = zipout.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for name in tqdm(sorted(expected), desc='Archive all Test predictions', dynamic_ncols=True):
            z.write(masks_dir / name, arcname=name)
    os.replace(tmp, zipout)
    save_json(dict(**fingerprint, zip_sha256=sha256(zipout), timestamp_utc=datetime.now(timezone.utc).isoformat()), manifest)
    del model, loader
    torch.cuda.empty_cache()
    return masks_dir, ck_hash


def main():
    args = argparse.Namespace(device='cuda', batch_size=BATCH_SIZE, workers=WORKERS, work=Path('/content'))
    meta = wavelet_metadata()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    out = meta['path'].parent / f'test_full_wavelet_final_all1098_{stamp}'
    out.mkdir(parents=True, exist_ok=False)
    print('RESULT_PATH=' + str(out), flush=True)
    source_dir = out / 'source_code'; source_dir.mkdir()
    (source_dir / 'evaluate_wavelet_final.py').write_text(EVALUATION_SOURCE, encoding='utf-8')
    save_json(REFERENCE_GT, source_dir / 'reference_gt_counts.json')
    save_json({'checkpoint': str(meta['path']), 'dataset_zip': str(DATA_ZIP), 'batch_size': BATCH_SIZE,
               'workers': WORKERS, 'threshold': 0.5, 'normalization': 'RGB/255', 'skimage_version': __import__('skimage').__version__}, source_dir / 'wavelet_config.json')
    for name in ('convnext_upernet.py', 'convnext_team/models.py', 'convnext_team/geometry_b.py', 'convnext_team/wavelet_geometry.py'):
        shutil.copy2(REPO / 'src/models' / name, source_dir / Path(name).name)
    env = {'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda': torch.version.cuda,
           'gpu': torch.cuda.get_device_name(0), 'os': sys.platform}
    save_json({'model': ARM, 'best_epoch': meta['best_epoch'], 'status': 'running', 'test_count_expected': EXPECTED,
               'checkpoint': str(meta['path']), 'threshold': 0.5, 'dataset': str(DATA_ZIP), 'environment': env}, out / 'run_started.json')
    work = Path(tempfile.mkdtemp(prefix='hires_final_', dir=args.work))
    test = safe_test_zip(DATA_ZIP, work)
    pairs = check_test_pairs(test)
    assert {stem for stem, _, _ in pairs} == set(REFERENCE_GT), 'Test split differs from attached Swin reference'
    masks, checkpoint_sha = run_inference(meta, test, out, work, args)
    panel_dir = out / 'all_images'; panel_dir.mkdir()
    overlay_dir = out / 'pixel_overlays'; overlay_dir.mkdir()
    title_suffix = f"Best epoch {meta['best_epoch']}" if meta['best_epoch'] is not None else 'best.pth'
    rows = []
    for stem, ip, mp in tqdm(pairs, desc='Metrics + TP/FP/FN images (all 1098)', dynamic_ncols=True, mininterval=1):
        rgb = read_rgb(ip); gt = read_mask(mp); pred = read_mask(masks / f'{stem}.png')
        row = enhance_scores(dict(filename=stem, **scores(pred, gt, feats_gt(gt))))
        expected_gt = REFERENCE_GT[stem]
        assert row['gt_positive_pixels'] == expected_gt[0], f'GT pixel mismatch: {stem}'
        assert [row['skeleton_gt_'+k] for k in BINS] == expected_gt[1:], f'Medial-axis GT mismatch: {stem}'
        row['panel_png'] = f'all_images/{stem}.png'
        row['overlay_png'] = f'pixel_overlays/{stem}.png'
        render_all_case(rgb, gt, pred, row, panel_dir / f'{stem}.png', title_suffix)
        Image.fromarray(overlay(rgb, gt, pred)).save(overlay_dir / f'{stem}.png')
        rows.append(row)
    expected = {f'{s}.png' for s, _, _ in pairs}
    assert len(rows) == EXPECTED and len({r['filename'] for r in rows}) == EXPECTED
    for d in (panel_dir, overlay_dir):
        assert {p.name for p in d.glob('*.png')} == expected, f'Incomplete images: {d}'
    frame = pd.DataFrame(rows)
    assert int(frame[['tp', 'fp', 'fn', 'tn']].sum().sum()) == EXPECTED * 256 * 256
    save_csv(rows, out / 'per_image' / 'test_per_image.csv')
    stats = summarize(frame, ARM, meta)
    stats['accuracy'] = (stats['tp'] + stats['tn']) / (EXPECTED * 256 * 256)
    stats['skeleton_gt_total'] = int(frame['skeleton_gt_total'].sum())
    stats['skeleton_hit_total'] = int(frame['skeleton_hit_total'].sum())
    stats['skeleton_recall_total'] = stats['skeleton_hit_total'] / stats['skeleton_gt_total'] if stats['skeleton_gt_total'] else None
    summary = out / 'summary'; summary.mkdir()
    save_csv([stats], summary / 'test_metrics.csv')
    save_csv([{'width_bin': label, 'gt_skeleton_pixels': stats['skeleton_gt_' + key],
               'hit_skeleton_pixels': stats['skeleton_hit_' + key],
               'skeleton_recall': stats['skeleton_recall_' + key]}
              for key, label in zip((*BINS, 'total'), ('<=2px', '>2–4px', '>4–8px', '>8px', 'all'))], summary / 'skeleton_recall_by_width.csv')
    save_json({'model': ARM, 'best_epoch': meta['best_epoch'], 'threshold': 0.5, 'checkpoint_sha256': checkpoint_sha,
               'selection': "Existing best.pth; validation Dice selection in training notebook",
               'split': 'BCL256/test', 'metrics': stats, 'environment': env, 'definitions': {
                   'pixel': 'global micro confusion; no test threshold tuning',
                   'skeleton': 'GT medial_axis, width=2*distance, 3x3 Chebyshev tolerance (±1px); sum hits / sum GT skeleton points',
                   'cldice': 'hard skeletonize; global topology precision/sensitivity aggregation',
                   'overlay': 'TP green, FP orange, FN red; background retains RGB',
                   'best_epoch': 'best validation Dice epoch from training_history.csv, if available'}}, summary / 'test_metrics.json')
    create_charts(stats, summary)
    zpath = out / 'all_images_and_overlays.zip'
    with zipfile.ZipFile(zpath.with_suffix('.partial'), 'w', zipfile.ZIP_STORED) as z:
        for d in (panel_dir, overlay_dir):
            for f in tqdm(sorted(d.glob('*.png')), desc=f'ZIP {d.name}'):
                z.write(f, arcname=str(f.relative_to(out)).replace('\\', '/'))
    os.replace(zpath.with_suffix('.partial'), zpath)
    with zipfile.ZipFile(zpath) as z:
        assert len(z.namelist()) == 2 * EXPECTED
    save_json({'status': 'complete', 'model': ARM, 'count': EXPECTED, 'best_epoch': meta['best_epoch'],
               'checkpoint_sha256': checkpoint_sha, 'panel_count': EXPECTED, 'overlay_count': EXPECTED,
               'prediction_count': EXPECTED, 'summary': str(summary / 'test_metrics.csv')}, out / 'test_complete.json')
    print(pd.DataFrame([stats])[['precision', 'recall', 'iou', 'dice', 'accuracy', 'cldice', 'tp', 'fp', 'fn', 'tn', 'skeleton_recall_le_2', 'skeleton_recall_2_to_4', 'skeleton_recall_4_to_8', 'skeleton_recall_gt_8', 'skeleton_recall_total']].T.to_string(header=False), flush=True)
    print('[COMPLETE] All 1098 test images and results stored:', out, flush=True)
    shutil.rmtree(work)
    return out




