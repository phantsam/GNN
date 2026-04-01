with open("train.py") as f:
    src = f.read()

old = '''def run_epoch_ricci(model, loader, optimizer, device, grad_clip=1.0):
    S2B_NORM = 2e-4
    model.train()
    total, steps, skipped = 0.0, 0, 0
    optimizer.zero_grad()
    for batch in loader:
        batch = batch.to(device)
        try:
            preds = model(batch, T=batch.T_inject.view(-1), n=batch.n_inject.view(-1))
        except Exception:
            skipped += 1; optimizer.zero_grad(); continue
        S_pred = preds.get("S")
        if S_pred is None:
            skipped += 1; optimizer.zero_grad(); continue
        losses = []
        for attr in ('s_n', 's_p'):
            tgt = getattr(batch, attr, None)
            if tgt is None: continue
            tgt  = tgt.to(device).view(-1)
            pred = S_pred.view(-1)
            mask = (torch.isfinite(tgt) & (tgt.abs() < 1500e-6) & torch.isfinite(pred))
            if mask.sum() == 0: continue
            l = F.huber_loss(pred[mask] / S2B_NORM, tgt[mask] / S2B_NORM,
                             delta=1.0, reduction='mean')
            if torch.isfinite(l): losses.append(l)
        if not losses:
            skipped += 1; optimizer.zero_grad(); continue
        loss = sum(losses) / len(losses)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step(); optimizer.zero_grad()
        total += loss.item(); steps += 1
    return total / max(steps, 1)
    print(f"  [ricci_debug] steps={steps} skipped={skipped} total={total:.4f}")'''

new = '''def run_epoch_ricci(model, loader, optimizer, device, grad_clip=1.0):
    S2B_NORM = 2e-4
    model.train()
    total, steps, skipped = 0.0, 0, 0
    fwd_fail, no_s_pred, mask_zero, no_loss, bwd_fail = 0, 0, 0, 0, 0
    optimizer.zero_grad()
    for bi, batch in enumerate(loader):
        batch = batch.to(device)
        try:
            preds = model(batch, T=batch.T_inject.view(-1), n=batch.n_inject.view(-1))
        except Exception as e:
            if fwd_fail == 0: print(f"  [ricci] fwd fail: {e}")
            fwd_fail += 1; skipped += 1; optimizer.zero_grad(); continue
        S_pred = preds.get("S")
        if S_pred is None:
            no_s_pred += 1; skipped += 1; optimizer.zero_grad(); continue
        losses = []
        for attr in ('s_n', 's_p'):
            tgt = getattr(batch, attr, None)
            if tgt is None: continue
            tgt  = tgt.to(device).view(-1)
            pred = S_pred.view(-1)
            mask = (torch.isfinite(tgt) & (tgt.abs() < 1500e-6) & torch.isfinite(pred))
            if mask.sum() == 0:
                if bi == 0: print(f"  [ricci] batch0 {attr}: mask=0  tgt={tgt[:3]}  pred={pred[:3]}")
                mask_zero += 1; continue
            l = F.huber_loss(pred[mask] / S2B_NORM, tgt[mask] / S2B_NORM,
                             delta=1.0, reduction='mean')
            if torch.isfinite(l): losses.append(l)
        if not losses:
            no_loss += 1; skipped += 1; optimizer.zero_grad(); continue
        loss = sum(losses) / len(losses)
        try:
            loss.backward()
        except Exception as e:
            if bwd_fail == 0: print(f"  [ricci] bwd fail: {e}")
            bwd_fail += 1; skipped += 1; optimizer.zero_grad(); continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step(); optimizer.zero_grad()
        total += loss.item(); steps += 1
    print(f"  [ricci] steps={steps} skipped={skipped} | fwd_fail={fwd_fail} no_pred={no_s_pred} mask0={mask_zero} no_loss={no_loss} bwd_fail={bwd_fail}")
    return total / max(steps, 1)'''

if old in src:
    src = src.replace(old, new)
    with open("train.py", "w") as f:
        f.write(src)
    import ast; ast.parse(src)
    print("SUCCESS")
else:
    # find the function and show it
    start = src.find("def run_epoch_ricci")
    end = src.find("\ndef run_epoch_te")
    print("NOT FOUND. Current function:")
    print(src[start:end])