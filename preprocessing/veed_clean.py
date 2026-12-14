import argparse
import json
from pathlib import Path
import time
import warnings

import mne
from mne.preprocessing import ICA, read_ica
from mne_icalabel.iclabel import iclabel_label_components
import numpy as np
from pybv import write_brainvision
from scipy import signal
from threadpoolctl import threadpool_limits

from . import NATIVE_RATES, VEED_HZ
from . import _veed_clean_helpers as old
from .features import MAIN, read_header


def write(p,x):old.write_json(p,x)


def log(*x):print(time.strftime('%H:%M:%S'),*x,flush=True)


def fit_part(job,wd,offset):
    starttime=time.time();h=Path(job['source_header']);names,scales,fs,binary,marker,_=read_header(h);sf=int(fs)
    if fs not in NATIVE_RATES:
        raise ValueError(f"Unsupported VEED sampling rate: {fs} Hz")
    raw=np.memmap(binary,dtype='<f4',mode='r').reshape(-1,len(names));idx=[(names.index(c)+offset)%len(names) for c in MAIN]
    x=raw[:,idx].T.astype(float)*(scales[idx,None]*1e-6);n=x.shape[1];del raw
    log(job['subject'],job['part'],'source',n/fs,'seconds; detecting source artifacts')
    fm,frac=old.flat_masks(x,fs);common=np.sum(fm,axis=0)>=4;independent=np.array([(m&~common).mean() for m in fm])
    bads=set(old.PROTOCOL['manual_confirmed_bad_channels'].get(job['subject'],[]));bads.update(MAIN[i] for i in np.flatnonzero(independent>.01));bads.update(MAIN[i] for i in np.flatnonzero(x.std(1)<.1e-6));good=np.array([i for i,c in enumerate(MAIN) if c not in bads]);assert len(good)>=50
    bad=common.copy()
    for i in good:bad|=fm[i]
    jumps=np.flatnonzero(np.max(np.abs(np.diff(x[good],axis=-1)),axis=0)>300e-6);bad[jumps]=True;bad=old.expanded(bad,2*sf);bad[:2*sf]=True;bad[-2*sf:]=True
    del fm
    y=old.filter_valid(x,~bad,fs);del x;y-=y[good].mean(0,keepdims=True)
    np.save(wd/'filtered_1_100.npy',y.astype(np.float32));np.save(wd/'source_bad.npy',bad)
    z = y[good]
    del y
    if sf != VEED_HZ:
        z = signal.resample_poly(z, VEED_HZ, sf, axis=-1)
    eligible=[a * VEED_HZ // sf for a in range(0,n-4*sf,4*sf) if not bad[a:a+4*sf].any()]
    assert len(eligible)>=20,('insufficient valid independent-block ICA epochs',len(eligible),job)
    chosen=np.array(eligible)[np.unique(np.linspace(0,len(eligible)-1,min(200,len(eligible))).astype(int))]
    data=np.stack([z[:,a:a + 4 * VEED_HZ] for a in chosen]);del z
    info=mne.create_info([MAIN[i] for i in good],VEED_HZ,'eeg');info.set_montage(old.montage())
    with info._unlock():info['highpass']=1.;info['lowpass']=100.;info['custom_ref_applied']=1
    epochs=mne.EpochsArray(data,info,tmin=0,baseline=None,verbose=False);del data
    sv=np.linalg.eigvalsh(np.cov(epochs.get_data(copy=False).transpose(1,0,2).reshape(len(good),-1)));rank=int((sv>sv.max()*1e-8).sum());assert rank>=45
    log('ICA_START',job['subject'],job['part'],'rank',rank,'training_seconds',len(chosen)*4)
    ica=ICA(n_components=rank,method='picard',random_state=20261103,max_iter=500,fit_params=dict(ortho=False,extended=True,tol=1e-6),verbose=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');ica.fit(epochs,verbose=False)
    prob=iclabel_label_components(epochs,ica,inplace=True,backend='onnx')
    comp=ica.get_sources(epochs).get_data(copy=False).transpose(1,0,2).reshape(rank,-1)
    f, power = signal.welch(comp, fs=VEED_HZ, nperseg=2 * VEED_HZ, axis=-1)
    total = power[:, (f >= 1) & (f <= 90)].sum(1)
    high_fraction = power[:, (f >= 30) & (f <= 90)].sum(1) / np.maximum(total, 1e-30)
    exclusions = [
        i for i, pr in enumerate(prob)
        if pr[0] < .10 and (
            pr[2] >= .80 or (pr[1] >= .90 and high_fraction[i] >= .35) or pr[4] >= .95 or pr[5] >= .95
        )
    ]
    ica.exclude = exclusions
    ica.save(wd / 'model-ica.fif', overwrite=True, verbose=False)
    meta=dict(**job,source_sha256=old.sha(binary),source_header_sha256=old.sha(h),source_marker_sha256=old.sha(marker),source_channel_offset=offset,native_fs=fs,bad_channels=sorted(bads),source_bad_fraction=float(bad.mean()),flat_fractions=dict(zip(MAIN,frac)),independent_flat_fractions=dict(zip(MAIN,independent)),ica_components=rank,ica_iterations=ica.n_iter_,training_epochs=len(chosen),training_start_samples_250hz=chosen,exclude=exclusions,
        requires_component_review=len(exclusions)>rank*.25 or ica.n_iter_>=500 or len(chosen)<50,short_block_below_previous_200s_minimum=len(chosen)<50,warnings=[str(w.message) for w in caught],elapsed_s=time.time()-starttime)
    write(wd/'fit_done.json',meta);log('ICA_FIT_COMPLETE',job['subject'],job['part'],'exclude',exclusions,'seconds',meta['elapsed_s'])


def apply_part(job,wd,mappings,output):
    meta=json.loads((wd/'fit_done.json').read_text(encoding='utf-8'));fs=meta['native_fs'];sf=int(fs);ica=read_ica(wd/'model-ica.fif',verbose=False)
    y=np.load(wd/'filtered_1_100.npy',mmap_mode='r');bad=np.load(wd/'source_bad.npy');n=y.shape[1]
    cleaned=np.lib.format.open_memmap(wd/'clean_1_75.npy',mode='w+',dtype=np.float32,shape=y.shape)
    info=old.info(fs,meta['bad_channels'])
    with info._unlock():info['highpass']=1.;info['lowpass']=100.;info['custom_ref_applied']=1
    for a in range(0,n,100000):
        b=min(n,a+100000);raw=mne.io.RawArray(np.array(y[:,a:b],float),info.copy(),verbose=False);ica.apply(raw,exclude=ica.exclude,verbose=False)
        if meta['bad_channels']:raw.interpolate_bads(reset_bads=True,origin=(0.,0.,0.),verbose=False)
        raw.set_eeg_reference('average',projection=False,verbose=False);cleaned[:,a:b]=raw.get_data().astype(np.float32)
    del y
    sos=signal.butter(4,75,btype='lowpass',fs=fs,output='sos')
    for a,b in old.runs(~bad):
        if b-a>=fs:cleaned[:,a:b]=signal.sosfiltfilt(sos,cleaned[:,a:b].astype(float),axis=-1).astype(np.float32)
    cleaned.flush();nw=n//sf;muscle_env=np.zeros((62,nw));sos=signal.butter(4,[30,70],btype='bandpass',fs=fs,output='sos')
    for begin in range(0,62,8):
        z=signal.sosfiltfilt(sos,cleaned[begin:begin+8,:nw*sf].astype(float),axis=-1);env=np.abs(signal.hilbert(z,axis=-1));muscle_env[begin:begin+8]=env.reshape(len(z),nw,sf).mean(-1)
    valid_sec=~bad[:nw*sf].reshape(nw,sf).any(1);assert valid_sec.any();med=np.median(muscle_env[:,valid_sec],axis=1);mad=np.median(np.abs(muscle_env[:,valid_sec]-med[:,None]),axis=1)*1.4826
    muscle=((muscle_env-med[:,None])/np.maximum(mad[:,None],.05e-6)>5).sum(0)>=4;allbad=bad.copy();allbad[:nw*sf]|=np.repeat(muscle,sf);np.save(wd/'clean_bad.npy',allbad)
    export_segments(job,wd,meta,cleaned,allbad,mappings,output)


def resample_trial(x, mask, native_hz):
    if native_hz == VEED_HZ:
        return x, mask
    if native_hz != 2 * VEED_HZ:
        raise ValueError(f"Unsupported VEED sampling rate: {native_hz} Hz")
    bad = np.logical_or.reduceat(mask, np.arange(0, mask.size, 2))
    edges = np.r_[0, np.flatnonzero(bad[1:] != bad[:-1]) + 1, bad.size]
    output = np.empty((x.shape[0], bad.size), dtype=x.dtype)
    for start, stop in zip(edges[:-1], edges[1:]):
        block = x[:, 2 * start:2 * stop]
        if block.shape[1] == 1:
            output[:, start:stop] = block
        else:
            output[:, start:stop] = signal.resample_poly(
                block, 1, 2, axis=-1, padtype="reflect"
            )
    return output, bad


def export_segments(job,wd,meta,cleaned,allbad,mappings,output):
    fs=meta['native_fs'];sf=int(fs)
    maps=mappings;records=[]
    for rec in maps:
        if rec['subject']!=job['subject'] or rec['source_part']!=job['part']:continue
        a,b=rec['source_first'],rec['source_stop'];x=np.array(cleaned[:,a:b],float);mask=allbad[a:b].copy();N=x.shape[1]
        mask[:min(N,2*sf)]=True;mask[max(0,N-2*sf):]=True;nsec=N//sf;ep=x[:,:nsec*sf].reshape(62,nsec,sf)
        residual=(np.ptp(ep,axis=-1)>200e-6).any(0)|(ep.std(-1)<.1e-6).any(0)
        for j in np.flatnonzero(residual):mask[j*sf:(j+1)*sf]=True
        x, mask = resample_trial(x, mask, fs)
        if x.shape[1] != len(mask) or abs(x.shape[1] / VEED_HZ - rec['original_cut_duration']) >= 1 / VEED_HZ:
            raise ValueError("Resampled EEG, mask and trial duration do not match.")
        dest=output/job['subject']/('ses-'+rec['session'])/'eeg';dest.mkdir(parents=True,exist_ok=True);stem=f'{job["subject"]}_ses-{rec["session"]}_task-{rec["task"]}_eeg'
        events=[dict(onset=int(aa),duration=int(bb-aa),description='BAD_invalid_for_DE',type='Comment') for aa,bb in old.runs(mask)]
        write_brainvision(data=x,sfreq=VEED_HZ,ch_names=MAIN,fname_base=stem,folder_out=dest,events=events,unit='µV',resolution=.1,fmt='binary_float32',overwrite=True)
        np.savez_compressed(dest/(stem+'_validity.npz'),valid_samples=~mask,eeg_channels=np.array(MAIN),fs_hz=VEED_HZ,source_start_sample=a,source_stop_sample=b)
        processing=dict(mapping=rec,ica_file=str(wd/'model-ica.fif'),ica_exclude=meta['exclude'],bad_channels=meta['bad_channels'],output_fs=VEED_HZ,output_channels=MAIN,valid_fraction=float((~mask).mean()),review_flag=meta['requires_component_review'],protocol=old.PROTOCOL,reused_clean_cache=meta.get('reused_clean_cache'))
        write(dest/(stem+'_processing.json'),processing);records.append(dict(task=rec['task'],header=str(dest/(stem+'.vhdr')),valid_fraction=processing['valid_fraction'],samples=len(mask)))
    write(wd/'export_done.json',dict(subject=job['subject'],part=job['part'],records=records,model_sha256=old.sha(wd/'model-ica.fif'),review_flag=meta['requires_component_review']));log('EXPORT_COMPLETE',job['subject'],job['part'],records)


def main():
    parser = argparse.ArgumentParser(description="Clean one VEED BrainVision acquisition block and export mapped trials.")
    parser.add_argument("--job", type=Path, required=True, help="Acquisition block JSON")
    parser.add_argument("--mapping", type=Path, required=True, help="Aligned trial mapping JSON")
    parser.add_argument("--cap", type=Path, required=True, help="CURRY cap coordinate file")
    parser.add_argument("--work", type=Path, required=True, help="New ICA intermediate directory")
    parser.add_argument("--output", type=Path, required=True, help="Cleaned VEED root")
    parser.add_argument("--bad-channel", action="append", default=[], choices=MAIN)
    args = parser.parse_args()
    job = json.loads(args.job.read_text(encoding="utf-8-sig"))
    mappings = json.loads(args.mapping.read_text(encoding="utf-8-sig"))
    source = Path(job["source_header"])
    if not source.is_absolute():
        job["source_header"] = str((args.job.parent / source).resolve())
    selected = [
        row for row in mappings
        if row["subject"] == job["subject"] and row["source_part"] == job["part"]
    ]
    offsets = {row["source_channel_offset"] for row in selected}
    if len(offsets) != 1:
        parser.error("The acquisition block must have aligned trials with one channel offset.")
    old.CAP = args.cap.resolve()
    old.PROTOCOL["manual_confirmed_bad_channels"] = {job["subject"]: args.bad_channel}
    args.work.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=4):
        fit_part(job, args.work, offsets.pop())
        apply_part(job, args.work, mappings, args.output.resolve())


if __name__ == "__main__":
    main()
